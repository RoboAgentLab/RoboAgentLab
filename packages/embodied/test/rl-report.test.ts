import assert from "node:assert/strict";
import { spawnSync } from "node:child_process";
import { createHash } from "node:crypto";
import { mkdtempSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import test from "node:test";
import { fileURLToPath } from "node:url";
import { articulatedAssetRecord, type BodyAsset, bodyAssetRecord } from "../src/infra/asset.ts";
import { type EvalReport, reportRecord } from "../src/infra/eval-report.ts";
import { decide, propose } from "../src/infra/gate.ts";
import { digestOf, makeArtifact, readArtifact, writeArtifact } from "../src/infra/records.ts";
import { environmentTie, rlReport, verdictsOf } from "../src/infra/rl-report.ts";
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

// --- evo/environment: a report that names the task or scene its job trained on

const CHECKER = "c".repeat(64);
const XML = "d".repeat(64);
/** A `task` record as gen-task.mjs stores one (its checker and expert records are not needed here). */
const taskOf = (over: Record<string, unknown> = {}) =>
	makeArtifact(
		"task",
		{
			env: "Reach-v0",
			instruction: "Reach the target.",
			horizon: 50,
			checker_sha256: CHECKER,
			expert_sha256: "e".repeat(64),
			...over,
		},
		{ pipeline: "infra/gen_task" },
	);
/** A `scene` record as gen-scene.mjs stores one, less what no tie reads. */
const sceneOf = (xml = XML) =>
	makeArtifact(
		"scene",
		{ format: 1, name: "table", spec: {}, spec_sha256: "f".repeat(64), xml_sha256: xml, mujoco: "3.3.0" },
		{ pipeline: "infra/gen_scene" },
	);
const judged = (over: Record<string, unknown> = {}) => ({
	checker: { sha256: CHECKER, horizon: 50, verdicts: [true, true, true, false], checker_rate: 0.75, ...over },
});
const onScene = (sha256 = XML, name = "scene") => ({
	env: "PiScene-v0",
	imports: ["pi_embodied_services.scenes.env"],
	kwargs: { target: [0.5, 0] },
	assets: { [name]: { file: "/runs/0/scene/scene.xml", sha256 } },
});

test("a job is a job on a task when its account names the task's environment, checker, horizon, kwargs and files", () => {
	const task = taskOf();
	const tie = (over: Record<string, unknown>, rec = task) =>
		environmentTie(training(PROGRAM_A, [null, null, null, null], over), rec);
	assert.equal(tie(judged()), undefined);
	// A job given no kwargs writes both fields empty: the same environment as a task admitted with none.
	assert.equal(tie({ ...judged(), kwargs: {}, assets: {} }), undefined);
	assert.equal(tie({ ...judged(), env: "Push-v0" }), "the job ran on Push-v0, the task is of Reach-v0");
	assert.match(tie({}) ?? "", /^the job had no checker/);
	assert.match(tie({ checker: null }) ?? "", /^the job had no checker/);
	assert.match(tie(judged({ sha256: "0".repeat(64) })) ?? "", /judged by another checker than the task's/);
	assert.equal(
		tie(judged({ horizon: 500 })),
		"the job's checker judged episodes of 500 steps, the task's horizon is 50",
	);
	// Shorter episodes than the task's are as little the task's as longer ones.
	assert.equal(
		tie(judged({ horizon: 49 })),
		"the job's checker judged episodes of 49 steps, the task's horizon is 50",
	);
	assert.equal(tie(judged({ horizon: 50 })), undefined);
	assert.match(tie({ ...judged(), kwargs: { g: 1 }, assets: {} }) ?? "", /made with other kwargs than the task's/);
	const file = { scene: { file: "/here/s.xml", sha256: XML } };
	assert.match(tie({ ...judged(), kwargs: {}, assets: file }) ?? "", /given other files than the task's/);
	// A task admitted with kwargs and a file: the same values and the same bytes, wherever the file was.
	const made = taskOf({ kwargs: { g: 0 }, assets: { scene: XML } });
	assert.equal(tie({ ...judged(), kwargs: { g: 0 }, assets: file }, made), undefined);
	assert.match(tie(judged(), made) ?? "", /other kwargs/);
	assert.match(
		tie({ ...judged(), kwargs: { g: 0 }, assets: { scene: { file: "/here/s.xml", sha256: CHECKER } } }, made) ?? "",
		/other files/,
	);
	assert.match(tie({ ...judged(), kwargs: { g: 0 }, assets: { model: file.scene } }, made) ?? "", /other files/);
	// The same names with other values are other kwargs, at any depth; the order the names were written in is not.
	assert.match(tie({ ...judged(), kwargs: { g: 1 }, assets: file }, made) ?? "", /other kwargs than the task's/);
	assert.match(tie({ ...judged(), kwargs: { g: "0" }, assets: file }, made) ?? "", /other kwargs than the task's/);
	const deep = taskOf({ kwargs: { goal: { pos: [0.5, 0], tol: 0.1 }, mode: "reach" } });
	const withKwargs = (kwargs: Record<string, unknown>) => tie({ ...judged(), kwargs, assets: {} }, deep);
	assert.equal(withKwargs({ mode: "reach", goal: { tol: 0.1, pos: [0.5, 0] } }), undefined);
	assert.match(withKwargs({ goal: { pos: [0.5, 0], tol: 0.2 }, mode: "reach" }) ?? "", /other kwargs/);
	assert.match(withKwargs({ goal: { pos: [0, 0.5], tol: 0.1 }, mode: "reach" }) ?? "", /other kwargs/);
	assert.match(withKwargs({ goal: { pos: [0.5, 0], tol: 0.1 }, mode: "push" }) ?? "", /other kwargs/);
	assert.match(withKwargs({ goal: { pos: [0.5, 0] }, mode: "reach" }) ?? "", /other kwargs/);
});

test("a job is a job on a scene when it ran PiScene-v0 on the scene's model, judged by the environment", () => {
	const scene = sceneOf();
	const tie = (over: Record<string, unknown>) =>
		environmentTie(training(PROGRAM_A, [true, true, true, false], over), scene);
	assert.equal(tie(onScene()), undefined);
	// The goal is the environment's, not the scene's: any kwargs beside the file.
	assert.equal(tie({ ...onScene(), kwargs: { task: "push", body: "block" } }), undefined);
	assert.equal(tie({ ...onScene(), env: "Reach-v0" }), "the job ran on Reach-v0: a scene is trained on in PiScene-v0");
	assert.match(tie(onScene("0".repeat(64))) ?? "", /assets\.scene\.sha256 is not its xml_sha256/);
	// The model under another kwarg is not what the environment loaded.
	assert.match(tie(onScene(XML, "backdrop")) ?? "", /assets\.scene\.sha256 is not its xml_sha256/);
	assert.match(tie({ env: "PiScene-v0", imports: onScene().imports }) ?? "", /assets\.scene\.sha256/);
	assert.match(tie({ ...onScene(), ...judged() }) ?? "", /judged by a checker: a scene's judge is PiScene-v0's own/);
	// The id says nothing of who registered it: the platform's module is the job's one import, or another module's
	// environment, and its success flag, may have run under the name.
	const imported = (imports: unknown) => tie({ ...onScene(), imports });
	const only = "PiScene-v0 is the platform's only when pi_embodied_services.scenes.env is its one import (--import)";
	assert.equal(imported(["my_envs.scene"]), `the job imported my_envs.scene: ${only}`);
	assert.equal(imported([]), `the job imported nothing: ${only}`);
	assert.equal(imported(undefined), `the job imported nothing: ${only}`);
	for (const more of [["pi_embodied_services.scenes.env", "my_envs.scene"], ["my_envs.scene", "pi_embodied_services.scenes.env"]]) // biome-ignore format: one line
		assert.equal(imported(more), `the job imported ${more.join(", ")}: ${only}`);
	assert.equal(imported(["pi_embodied_services.scenes.env", "pi_embodied_services.scenes.env"]), `the job imported pi_embodied_services.scenes.env, pi_embodied_services.scenes.env: ${only}`); // biome-ignore format: one line
	assert.equal(
		environmentTie(training(PROGRAM_A, [true]), { id: "asset-0", kind: "asset", body: {} }),
		"asset-0 is neither a task, a scene nor a body record",
	);
});

test("a job is a job on a task on a scene when it ran PiTask-v0 on the task's file, judged by the task's goal", () => {
	const body = { env: "PiTask-v0", assets: { task: XML }, instruction: "Lift it.", horizon: 50, scene_sha256: "f".repeat(64) }; // biome-ignore format: one line
	const task = makeArtifact("task", body, { pipeline: "infra/gen_task" });
	const on = (sha256 = XML, name = "task") => ({
		env: "PiTask-v0",
		imports: ["pi_embodied_services.scenes.task_env"],
		kwargs: {},
		assets: { [name]: { file: "/runs/0/admission/task.json", sha256 } },
	});
	const tie = (over: Record<string, unknown>) =>
		environmentTie(training(PROGRAM_A, [true, true, true, false], over), task);
	assert.equal(tie(on()), undefined);
	assert.equal(tie({ ...on(), checker: null }), undefined);
	assert.equal(tie({ ...on(), env: "Reach-v0" }), "the job ran on Reach-v0: a task on a scene is trained on in PiTask-v0"); // biome-ignore format: one line
	const only =
		"PiTask-v0 is the platform's only when pi_embodied_services.scenes.task_env is its one import (--import)";
	for (const [imports, said] of [
		[undefined, "nothing"],
		[[], "nothing"],
		[["my_envs.task"], "my_envs.task"],
		[["pi_embodied_services.scenes.task_env", "my_envs.task"], "pi_embodied_services.scenes.task_env, my_envs.task"],
	] as const)
		assert.equal(tie({ ...on(), imports }), `the job imported ${said}: ${only}`);
	for (const other of [on("0".repeat(64)), on(XML, "scene"), { ...on(), assets: {} }, { ...on(), assets: { ...on().assets, store: on().assets.task } }]) // biome-ignore format: one line
		assert.match(tie(other) ?? "", /task file is not the task's \(assets\.task\.sha256 differs\)/);
	assert.match(tie({ ...on(), kwargs: { store: "/x" } }) ?? "", /made with other kwargs than the task's/);
	assert.match(tie({ ...on(), ...judged() }) ?? "", /judged by a checker: the judge .* is PiTask-v0's own goal/);
	// A task for that id with no scene is one with a checker, as any other environment's.
	assert.match(
		environmentTie(training(PROGRAM_A, [true], on()), taskOf({ env: "PiTask-v0" })) ?? "",
		/had no checker/,
	);
});

const BODY_PARAMS = { version: 1, family: "swimmer", links: [{}, {}, {}], joints: [{}, {}] };
/** An articulated object's record as gen-asset.mjs stores one (`infra/gen_asset`): an asset that is no body. */
const articulated = (name: string) => {
	const spec = { version: 1, name };
	const check = { version: 1, verdict: "verified" as const, thresholds: {}, readings: {}, not_applicable: [] };
	return articulatedAssetRecord(
		{ asset: "articulated", format: 1, name, mount: "standing", links: 2, joints: 1, spec, spec_sha256: digestOf(spec), xml_sha256: "d".repeat(64), compiler: 1, mujoco: "3.3.0", check },
		{ pipeline: "infra/gen_asset" },
	); // biome-ignore format: one call
};
/** A body's `asset` record as morph.mjs stores one. */
const bodyOf = (xml = XML, over: Record<string, unknown> = {}) =>
	bodyAssetRecord(
		{
			asset: "body",
			family: "swimmer",
			format: 1,
			params: BODY_PARAMS,
			params_sha256: digestOf(BODY_PARAMS),
			xml_sha256: xml,
			compiler: 1,
			mujoco: "3.3.0",
			...over,
		} as BodyAsset,
		{ pipeline: "evo/morphology" },
	);
const onBody = (sha256 = XML, name = "body") => ({
	env: "PiSwimmer-v0",
	imports: ["pi_embodied_services.rl.swimmer"],
	kwargs: { min_dx: 0.5 },
	assets: { [name]: { file: "/runs/round-0/0/body/body.xml", sha256 } },
});

test("a job is a job on a body when it ran PiSwimmer-v0 on the body's model, judged by the environment", () => {
	const body = bodyOf();
	const tie = (over: Record<string, unknown>, rec: { id: string; kind: string; body: unknown } = body) =>
		environmentTie(training(PROGRAM_A, [true, true, true, false], over), rec);
	assert.equal(tie(onBody()), undefined);
	// The threshold is the environment's, not the body's: with another, or with the default.
	assert.equal(tie({ ...onBody(), kwargs: { min_dx: 2 } }), undefined);
	assert.equal(tie({ ...onBody(), kwargs: {} }), undefined);
	assert.equal(
		tie({ ...onBody(), env: "Swimmer-v5" }),
		"the job ran on Swimmer-v5: a body is trained in PiSwimmer-v0",
	);
	// A scene's job is not a body's, though its file's bytes were the same.
	assert.equal(tie(onScene()), "the job ran on PiScene-v0: a body is trained in PiSwimmer-v0");
	const model = "the job's body file is not the body's model (assets.body.sha256 is not its xml_sha256)";
	assert.equal(tie(onBody("0".repeat(64))), model);
	// The model under another kwarg is not what the environment loaded, and a job with no file loaded none.
	assert.equal(tie(onBody(XML, "scene")), model);
	assert.equal(tie({ env: "PiSwimmer-v0", imports: onBody().imports }), model);
	assert.equal(tie({ ...onBody(), assets: {} }), model);
	assert.equal(
		tie({ ...onBody(), ...judged() }),
		"the job was judged by a checker: a body's judge is PiSwimmer-v0's own success flag",
	);
	// The platform's module is the job's one import, or another module's environment may have run under the name.
	const only = "PiSwimmer-v0 is the platform's only when pi_embodied_services.rl.swimmer is its one import (--import)";
	const imported = (imports: unknown) => tie({ ...onBody(), imports });
	assert.equal(imported(["my_envs.swimmer"]), `the job imported my_envs.swimmer: ${only}`);
	assert.equal(imported([]), `the job imported nothing: ${only}`);
	assert.equal(imported(undefined), `the job imported nothing: ${only}`);
	// The scene environment's module registers another id: it is not the body's import.
	assert.equal(imported(onScene().imports), `the job imported pi_embodied_services.scenes.env: ${only}`);
	for (const more of [["pi_embodied_services.rl.swimmer", "my_envs.swimmer"], ["my_envs.swimmer", "pi_embodied_services.rl.swimmer"]]) // biome-ignore format: one line
		assert.equal(imported(more), `the job imported ${more.join(", ")}: ${only}`);
	// An asset whose body does not hold as a body is no environment a job trains on, whatever the job says.
	for (const no of [
		{ n: 1 },
		articulated("cabinet").body,
		{ ...body.body, asset: "mesh" },
		{ ...body.body, xml_sha256: "short" },
	])
		assert.equal(
			tie(onBody(), { id: "asset-0", kind: "asset", body: no }),
			"asset-0 is neither a task, a scene nor a body record",
		);
	// The record's kind decides what the job is held to, not the job: a body's job is no scene's.
	assert.equal(
		environmentTie(training(PROGRAM_A, [true], onBody()), sceneOf()),
		"the job ran on PiSwimmer-v0: a scene is trained on in PiScene-v0",
	);
});

test("rl-report.mjs --parent <task or scene>: the report names the environment, and one its job did not run on is refused", (t) => {
	const d = tmp(t);
	const store = join(d, "store");
	const task = writeArtifact(store, taskOf()).record;
	const other = writeArtifact(store, taskOf({ checker_sha256: "0".repeat(64) })).record;
	const scene = writeArtifact(store, sceneOf()).record;
	const moved = writeArtifact(store, sceneOf("0".repeat(64))).record;
	const asset = writeArtifact(store, makeArtifact("asset", { n: 1 }, { pipeline: "infra/gen_asset" })).record;
	const run = (...args: string[]) => spawnSync(process.execPath, [SCRIPT, ...args], { encoding: "utf8" });
	const refused = (job: string, parent: string, why: RegExp) => {
		const r = run(job, "--parent", parent, "--store", store);
		assert.deepEqual([r.status, r.stdout], [1, ""], r.stderr);
		assert.match(r.stderr, why);
	};

	const onTask = jobDir(d, "task", training(PROGRAM_A, [null, null, null, null], judged()), PROGRAM_A);
	const rt = run(onTask, "--parent", task.id, "--store", store, "--text");
	assert.equal(rt.status, 0, rt.stderr);
	assert.match(
		rt.stdout,
		new RegExp(`^eval_report-[0-9a-f]+: 3/4 \\(0\\.750\\) judged by checker:${CHECKER}, evaluating ${task.id}\n$`),
	);
	const report = readArtifact<ReturnType<typeof rlReport>>(store, rt.stdout.split(":")[0]);
	assert.deepEqual(report.parents, [task.id]);
	// The modules are the ones that ran: the gate's own module is in no record.
	assert.deepEqual(report.body.composition.modules, ["act/reward", "exec/rl_train"]);
	refused(onTask, other.id, /is not the task .* trained on: the job was judged by another checker than the task's/);
	refused(onTask, scene.id, /is not the scene .* trained on: the job ran on Reach-v0/);

	const onSceneJob = jobDir(d, "scene", training(PROGRAM_A, [true, true, false, true], onScene()), PROGRAM_A);
	const rs = run(onSceneJob, "--parent", scene.id, "--store", store, "--text");
	assert.equal(rs.status, 0, rs.stderr);
	assert.match(rs.stdout, new RegExp(`: 3/4 \\(0\\.750\\) judged by env, evaluating ${scene.id}\n$`));
	refused(onSceneJob, moved.id, /is not the scene .* trained on: the job's scene file is not the scene's model/);
	refused(onSceneJob, task.id, /is not the task .* trained on: the job ran on PiScene-v0, the task is of Reach-v0/);
	const elsewhere = jobDir(d, "env", training(PROGRAM_A, [true, true, false, true], { ...onScene(), env: "Reach-v0" }), PROGRAM_A); // biome-ignore format: one line
	refused(elsewhere, scene.id, /is not the scene .* trained on: the job ran on Reach-v0/);
	const foreign = jobDir(d, "foreign", training(PROGRAM_A, [true, true, false, true], { ...onScene(), imports: ["my_envs.scene"] }), PROGRAM_A); // biome-ignore format: one line
	refused(
		foreign,
		scene.id,
		/is not the scene .* trained on: the job imported my_envs\.scene: PiScene-v0 is the platform's only when/,
	);
	// A record that is missing, and one of a kind no training is reported for.
	refused(onTask, "task-0000000000000000", /task-0000000000000000 is not in the store/);
	// An asset that is no body, an articulated object of infra/gen_asset among them, is nothing a training evaluates.
	for (const { id } of [asset, writeArtifact(store, articulated("cabinet")).record])
		refused(
			onTask,
			id,
			/is an asset record that is no body: a training's report evaluates a reward, a checkpoint, the task or scene it trained on, or the body it trained/,
		);
	// A body's job names its body, and no other body.
	const body = writeArtifact(store, bodyOf()).record;
	const otherBody = writeArtifact(store, bodyOf("0".repeat(64))).record;
	const onBodyJob = jobDir(d, "body", training(PROGRAM_A, [true, false, false, true], onBody()), PROGRAM_A);
	const rb = run(onBodyJob, "--parent", body.id, "--store", store, "--text");
	assert.equal(rb.status, 0, rb.stderr);
	assert.match(rb.stdout, new RegExp(`: 2/4 \\(0\\.500\\) judged by env, evaluating ${body.id}\n$`));
	const stored = readArtifact<EvalReport>(store, rb.stdout.split(":")[0]);
	assert.deepEqual(stored.parents, [body.id]);
	assert.deepEqual(stored.body.composition.assets, { body: XML });
	assert.deepEqual((stored.body.composition.params as any).kwargs, { min_dx: 0.5 });
	refused(onBodyJob, otherBody.id, /is not the body .* trained: the job's body file is not the body's model/);
	refused(
		onSceneJob,
		body.id,
		/is not the body .* trained: the job ran on PiScene-v0: a body is trained in PiSwimmer-v0/,
	);
	refused(onBodyJob, scene.id, /is not the scene .* trained on: the job ran on PiSwimmer-v0/);
	// Nothing but the three accepted reports was stored.
	assert.equal(
		spawnSync("ls", [join(store, "eval_report")], { encoding: "utf8" })
			.stdout.trim()
			.split("\n").length,
		3,
	);
});

test("a training's report carries each episode's task return, and its displacement only when no episode was unstable", () => {
	const flags = [true, false, true, true];
	const t = (over: Record<string, unknown>) => {
		const base = training(PROGRAM_A, flags);
		return { ...base, evaluation: { ...base.evaluation, task_returns: [4, 3, 2, 1], ...over } } as Training;
	};
	const of = (x: Training) => rlReport(x).episodes.map((e) => e.metrics);
	assert.deepEqual(of(t({})), [{ task_return: 4 }, { task_return: 3 }, { task_return: 2 }, { task_return: 1 }]);
	const moved = { x_displacements: [0.5, 0.25, 0, -1], mean_x_displacement: -0.0625 };
	assert.deepEqual(of(t(moved))[3], { task_return: 1, x_displacement: -1 });
	assert.deepEqual(of(t({ ...moved, unstable_episodes: 0 }))[0], { task_return: 4, x_displacement: 0.5 });
	// An unstable episode's 0 m is no measurement, and the account does not say which episode it was.
	assert.deepEqual(of(t({ ...moved, unstable_episodes: 1 }))[0], { task_return: 4 });
	// Not one value per episode, or not numbers: no metric, as for the lengths.
	assert.deepEqual(of(t({ x_displacements: [1, 2] }))[0], { task_return: 4 });
	assert.deepEqual(of(t({ task_returns: [1, 2, 3, null] })), [undefined, undefined, undefined, undefined]);
	// A job whose account predates per-episode results cannot be a report at all; one without them has no `metrics` key.
	const bare = rlReport(t({ task_returns: undefined }));
	assert.ok(bare.episodes.every((e) => !("metrics" in e)));
});
