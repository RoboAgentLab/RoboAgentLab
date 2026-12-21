import assert from "node:assert/strict";
import { spawnSync } from "node:child_process";
import { createHash } from "node:crypto";
import { mkdtempSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import test from "node:test";
import { fileURLToPath } from "node:url";
import { reportRecord } from "../src/infra/eval-report.ts";
import { decide, propose } from "../src/infra/gate.ts";
import { readArtifact, writeArtifact } from "../src/infra/records.ts";
import { rlReport, verdictsOf } from "../src/infra/rl-report.ts";
import { checkpointRecord, rewardRecord, type Training } from "../src/infra/rl-train.ts";

const SCRIPT = fileURLToPath(new URL("../src/scripts/rl-report.mjs", import.meta.url));
const sha = (s: string | Buffer) => createHash("sha256").update(s).digest("hex");
const PROGRAM_A = "def reward(obs, action, next_obs, info):\n    return 1.0\n";
const PROGRAM_B = "def reward(obs, action, next_obs, info):\n    return 2.0 - abs(next_obs[2])\n";
const POLICY = "policy bytes";

function tmp(t: { after: (f: () => void) => void }) {
	const d = mkdtempSync(join(tmpdir(), "rl-report-"));
	t.after(() => rmSync(d, { recursive: true, force: true }));
	return d;
}

const training = (program: string, successes: (boolean | null)[] | undefined, over: Record<string, unknown> = {}) =>
	({
		env: "Reach-v0",
		imports: ["my_envs"],
		gymnasium: "1.2.0",
		spaces: { obs_dim: 4, kind: "box", act_dim: 2 },
		reward_sha256: sha(program),
		trainer: "ppo-numpy",
		config: { steps: 600, lr: 0.0003 },
		seed: 3,
		curve: [],
		evaluation: {
			episodes: 4,
			mean_task_return: 1,
			min_task_return: 0,
			mean_length: 10,
			success_rate: null,
			...(successes ? { task_returns: [1, 1, 1, 1], lengths: [10, 20, 30, 40], successes } : {}),
		},
		policy: { file: "policy.npz", sha256: sha(POLICY) },
		...over,
	}) as Training;

function jobDir(root: string, name: string, t: Training, program: string) {
	const dir = join(root, name);
	spawnSync("mkdir", ["-p", dir]);
	writeFileSync(join(dir, "train.json"), JSON.stringify(t));
	writeFileSync(join(dir, "reward.py"), program);
	writeFileSync(join(dir, "policy.npz"), POLICY);
	return dir;
}

test("a training's evaluation is a report of one scored episode per evaluation episode, judged by its checker or the environment", () => {
	const r = rlReport(training(PROGRAM_A, [true, false, true, true]));
	assert.deepEqual(
		r.episodes.map((e) => [e.id, e.status, e.env_steps]),
		[
			["eval-0", "success", 10],
			["eval-1", "failure", 20],
			["eval-2", "success", 30],
			["eval-3", "success", 40],
		],
	);
	assert.deepEqual([r.totals.scored, r.totals.successes, r.totals.rate, r.totals.env_steps], [4, 3, 0.75, 100]);
	assert.equal(r.composition.robot, "gym:Reach-v0");
	assert.deepEqual(r.composition.modules, ["act/reward", "exec/rl_train"]);
	assert.equal((r.composition.params as any).judge, "env");
	// A training holds its actions to no limits file.
	assert.equal(r.composition.limits, null);
	assert.ok(!JSON.stringify(r.composition).includes(sha(PROGRAM_A)), "the reward program is not in the composition");
	// two rewards trained alike have equal compositions
	assert.deepEqual(rlReport(training(PROGRAM_B, [false, false, false, true])).composition, r.composition);

	const checked = training(PROGRAM_A, [null, null, null, null], {
		checker: { sha256: "c".repeat(64), horizon: 50, verdicts: [true, true, false, false], checker_rate: 0.5 },
	});
	assert.deepEqual(verdictsOf(checked), { verdicts: [true, true, false, false], judge: `checker:${"c".repeat(64)}` });

	assert.throws(
		() => verdictsOf(training(PROGRAM_A, [true, null, true, true])),
		/reported success on 3 of 4 .*--checker/,
	);
	assert.throws(() => verdictsOf(training(PROGRAM_A, undefined)), /no per-episode results/);
	assert.throws(
		() => verdictsOf({ ...checked, checker: { ...checked.checker!, verdicts: [true] } }),
		/the checker judged 1 episodes, the evaluation ran 4/,
	);
});

test("the gate keeps a reward program only when the policy trained under it does better than its parent's", (t) => {
	const d = tmp(t);
	const store = join(d, "store");
	const a = writeArtifact(store, rewardRecord(PROGRAM_A, "Reach-v0")).record;
	const b = writeArtifact(store, rewardRecord(PROGRAM_B, "Reach-v0", [a.id])).record;
	const jobA = jobDir(d, "a", training(PROGRAM_A, [true, false, false, false]), PROGRAM_A);
	const jobB = jobDir(d, "b", training(PROGRAM_B, [true, true, true, false]), PROGRAM_B);
	const run = (...args: string[]) => spawnSync(process.execPath, [SCRIPT, ...args], { encoding: "utf8" });
	const ra = run(jobA, "--parent", a.id, "--store", store);
	assert.equal(ra.status, 0, ra.stderr);
	const rb = run(jobB, "--parent", b.id, "--store", store, "--text");
	assert.equal(rb.status, 0, rb.stderr);
	assert.match(rb.stdout, /^eval_report-[0-9a-f]+: 3\/4 \(0\.750\) judged by env, evaluating reward-/);
	const reportA = ra.stdout.trim();
	const reportB = rb.stdout.split(":")[0];
	assert.deepEqual(readArtifact(store, reportA).parents, [a.id]);
	assert.equal(readArtifact(store, reportA).produced_by.pipeline, "infra/eval");

	const rev = propose(store, {
		kind: "reward",
		parent: a.id,
		candidate: b.id,
		gate: { type: "parent_vs_candidate", episodes: 4, threshold: 0.25 },
	});
	const decided = decide(store, rev.id, [reportA, reportB]);
	assert.equal(decided.decision, "accepted", decided.reason ?? "");

	// a candidate trained with another seed is not comparable: the gate says why
	const jobC = jobDir(d, "c", training(PROGRAM_B, [true, true, true, true], { seed: 4 }), PROGRAM_B);
	const c = writeArtifact(store, rewardRecord(`${PROGRAM_B}# v3\n`, "Reach-v0", [a.id])).record;
	writeFileSync(join(jobC, "reward.py"), `${PROGRAM_B}# v3\n`);
	writeFileSync(
		join(jobC, "train.json"),
		JSON.stringify(training(`${PROGRAM_B}# v3\n`, [true, true, true, true], { seed: 4 })),
	);
	const rc = run(jobC, "--parent", c.id, "--store", store).stdout.trim();
	const rev2 = propose(store, {
		kind: "reward",
		parent: a.id,
		candidate: c.id,
		gate: { type: "parent_vs_candidate", episodes: 4, threshold: 0 },
	});
	assert.throws(() => decide(store, rev2.id, [reportA, rc]), /params/);
});

test("rl-report.mjs refuses a parent that is not the job's reward or checkpoint", (t) => {
	const d = tmp(t);
	const store = join(d, "store");
	const a = writeArtifact(store, rewardRecord(PROGRAM_A, "Reach-v0")).record;
	const b = writeArtifact(store, rewardRecord(PROGRAM_B, "Reach-v0")).record;
	const tA = training(PROGRAM_A, [true, true, false, false]);
	const job = jobDir(d, "a", tA, PROGRAM_A);
	const run = (...args: string[]) => spawnSync(process.execPath, [SCRIPT, ...args], { encoding: "utf8" });
	const wrong = run(job, "--parent", b.id, "--store", store);
	assert.equal(wrong.status, 1);
	assert.match(wrong.stderr, /is not the reward program .* trained under/);
	const ck = writeArtifact(store, checkpointRecord(job, tA, [a.id])).record;
	assert.equal(run(job, "--parent", ck.id, "--store", store).status, 0);
	assert.match(run(job, "--parent", "reward-0000000000000000", "--store", store).stderr, /is not in the store/);
	assert.match(run(job, "--store", store).stderr, /usage/);
	const none = jobDir(d, "n", training(PROGRAM_A, [true, null, true, true]), PROGRAM_A);
	assert.match(run(none, "--parent", a.id, "--store", store).stderr, /--checker/);
});

test("the composition compares the environment's kwargs, and its files by digest and not by path", () => {
	const A = "a".repeat(64);
	const B = "b".repeat(64);
	const at = (file: string, sha256: string) => ({ scene: { file, sha256 } });
	const of = (over: Record<string, unknown>) =>
		rlReport(training(PROGRAM_A, [true, true, false, false], over)).composition;
	const before = of({});
	// A job from before the jobs took kwargs, and one that was given none: the same composition.
	assert.deepEqual([before.assets, "kwargs" in (before.params as object)], [{}, false]);
	assert.deepEqual(of({ kwargs: {}, assets: {} }), before);
	const one = of({ kwargs: { g: 0, mode: "rgb" }, assets: at("/here/scene.xml", A) });
	assert.deepEqual([one.assets, (one.params as any).kwargs], [{ scene: A }, { g: 0, mode: "rgb" }]);
	assert.ok(!JSON.stringify(one).includes("/here/"), "no path is in the composition");
	// The same bytes at another path, on another host: the same composition.
	assert.deepEqual(of({ kwargs: { mode: "rgb", g: 0 }, assets: at("/elsewhere/s.xml", A) }), one);
	assert.notDeepEqual(of({ kwargs: { g: 0, mode: "rgb" }, assets: at("/here/scene.xml", B) }), one);
	assert.notDeepEqual(of({ kwargs: { g: 1, mode: "rgb" }, assets: at("/here/scene.xml", A) }), one);
});

test("two trainings whose kwarg files differ do not compose; the same digests do, and so does a report from before", (t) => {
	const d = tmp(t);
	const store = join(d, "store");
	const A = "a".repeat(64);
	const B = "b".repeat(64);
	const a = writeArtifact(store, rewardRecord(PROGRAM_A, "Reach-v0")).record;
	const b = writeArtifact(store, rewardRecord(PROGRAM_B, "Reach-v0", [a.id])).record;
	const run = (...args: string[]) => spawnSync(process.execPath, [SCRIPT, ...args], { encoding: "utf8" });
	const report = (name: string, program: string, parent: string, wins: boolean[], over: Record<string, unknown>) => {
		const r = run(jobDir(d, name, training(program, wins, over), program), "--parent", parent, "--store", store);
		assert.equal(r.status, 0, r.stderr);
		return r.stdout.trim();
	};
	const at = (file: string, sha256: string) => ({ kwargs: { g: 0 }, assets: { scene: { file, sha256 } } });
	const low = [true, false, false, false];
	const high = [true, true, true, false];
	const parent = report("pa", PROGRAM_A, a.id, low, at("/here/scene.xml", A));
	// A revision is decided once: each comparison proposes its own, told apart by its margin.
	let asked = 0;
	const decided = (evidence: string[]) => {
		const rev = propose(store, {
			kind: "reward",
			parent: a.id,
			candidate: b.id,
			gate: { type: "parent_vs_candidate", episodes: 4, threshold: 0.25 - 0.01 * asked++ },
		});
		return decide(store, rev.id, evidence);
	};
	// The same file by digest, kept at another path: compared, and accepted on the margin.
	assert.equal(
		decided([parent, report("same", PROGRAM_B, b.id, high, at("/other/copy.xml", A))]).decision,
		"accepted",
	);
	// Another file under the same kwarg, at the same path: not the same environment.
	assert.throws(
		() => decided([parent, report("other", PROGRAM_B, b.id, high, at("/here/scene.xml", B))]),
		/ran under different compositions: assets \(scene\); a reward revision may differ in nothing/,
	);
	// No file against a file, and another plain kwarg: each named where it differs.
	assert.throws(
		() => decided([parent, report("none", PROGRAM_B, b.id, high, { kwargs: { g: 0 }, assets: {} })]),
		/different compositions: assets \(scene\);/,
	);
	assert.throws(
		() => decided([parent, report("g", PROGRAM_B, b.id, high, { ...at("/here/scene.xml", A), kwargs: { g: 9.81 } })]),
		/different compositions: params \(kwargs\);/,
	);

	// A report stored before `assets` existed lacks the field, and its params name no kwargs: it ran with none, and
	// composes with a later report of a job given none, though not with one given a file.
	const old = rlReport(training(PROGRAM_A, low));
	const { assets: _, ...composition } = old.composition;
	const stored = { ...old, composition } as unknown as typeof old;
	const earlier = writeArtifact(store, reportRecord(join(d, "pa"), stored, [a.id])).record.id;
	assert.ok(!("assets" in (readArtifact(store, earlier).body as typeof old).composition));
	assert.equal(
		decided([earlier, report("later", PROGRAM_B, b.id, high, { kwargs: {}, assets: {} })]).decision,
		"accepted",
	);
	assert.throws(
		() => decided([earlier, report("file", PROGRAM_B, b.id, high, at("/here/scene.xml", A))]),
		/different compositions: params \(kwargs\); assets \(scene\);/,
	);
});
