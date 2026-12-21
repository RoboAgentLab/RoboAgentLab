import assert from "node:assert/strict";
import { spawnSync } from "node:child_process";
import { chmodSync, mkdirSync, mkdtempSync, readdirSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import test from "node:test";
import { fileURLToPath } from "node:url";
import type { EvalReport } from "../src/infra/eval-report.ts";
import type { Revision } from "../src/infra/gate.ts";
import { type SceneBody, shellLine, trainArgs } from "../src/infra/gen-scene.ts";
import type { TaskBody } from "../src/infra/gen-task.ts";
import { readArtifact } from "../src/infra/records.ts";

/**
 * `evo/environment` end to end, with the scripts as an operator runs them and a stand-in interpreter for the jobs:
 * a generated task or scene, a policy trained on it, the training's report naming the environment, and the gate.
 */
const script = (name: string) => fileURLToPath(new URL(`../src/scripts/${name}.mjs`, import.meta.url));
const CARTPOLE = {
	env: "CartPole-v1",
	observation_space: "Box(-inf, inf, (4,), float32)",
	action_space: "Discrete(2)",
	obs_dim: 4,
	kind: "discrete",
	act_dim: 2,
	action_low: null,
	action_high: null,
	max_episode_steps: 500,
	reward_threshold: 475,
	first_observation: [0.01, -0.02, -0.05, -0.05],
	info_keys: [],
};

/**
 * A stand-in python for the five jobs the flow starts. `rl.describe` prints CartPole. `rl.gen_task` admits the task
 * with the horizon it was given. `scenes.gen` passes the spec with a model made of its name. `rl.isolated --check`
 * passes any checker; `rl.isolated` trains
 * under a program whose `# wins=<n>` says how many of the evaluation's episodes its --checker passes (the
 * environment reports no success, as CartPole does), over --horizon steps or 500. `rl.train` runs an environment
 * that reports success on $WINS of the episodes, and accounts for the file its `scene` kwarg names by digest.
 */
function standIn(work: string) {
	const python = join(work, "python");
	writeFileSync(
		python,
		`#!/usr/bin/env node
const fs = require("node:fs"), path = require("node:path"), crypto = require("node:crypto");
const a = process.argv.slice(2), job = a[1].split(".").slice(1).join(".");
const arg = (n, d) => (a.includes(n) ? a[a.indexOf(n) + 1] : d);
const sha = (b) => crypto.createHash("sha256").update(b).digest("hex");
if (job === "rl.describe") { console.log(JSON.stringify(${JSON.stringify(CARTPOLE)})); process.exit(0); }
if (a.includes("--check")) process.exit(0);
const out = arg("--out"); fs.mkdirSync(out, { recursive: true });
const put = (name, text) => fs.writeFileSync(path.join(out, name), text);
if (job === "rl.gen_task") {
	const check = fs.readFileSync(arg("--checker"), "utf8"), act = fs.readFileSync(arg("--expert"), "utf8");
	put("checker.py", check); put("expert.py", act); put("expert_actions.npz", "actions");
	const side = (r) => ({ verdicts: [r > 0.5, r > 0.5], checker_rate: r, mean_task_return: 9, env_success_rate: null, lengths: [5, 5] });
	put("task.json", JSON.stringify({ env: arg("--env"), kwargs: {}, assets: {}, imports: [], gymnasium: "1.4.0", horizon: Number(arg("--horizon", 500)),
		seed: 0, episodes: 2, checker_sha256: sha(check), expert_sha256: sha(act), actions: { file: "expert_actions.npz", sha256: sha("actions") },
		thresholds: { min_expert: 0.8, max_random: 0.2 }, expert: side(1), random: side(0), admitted: true, reasons: [], isolation: { uid: null, waiver: "W=1" } }));
} else if (job === "scenes.gen") {
	const raw = fs.readFileSync(arg("--spec")), spec = JSON.parse(raw), xml = '<mujoco model="' + spec.name + '"/>\\n';
	put("spec.json", raw); put("scene.xml", xml);
	const bodies = Object.fromEntries(spec.bodies.map((b) => [b.name, { pos: b.pos, quat: [1, 0, 0, 0], moved: 0.0001 }]));
	put("scene.json", JSON.stringify({ format: 1, name: spec.name, bodies: spec.bodies.length, spec: { file: "spec.json", sha256: sha(raw) },
		xml: { file: "scene.xml", sha256: sha(xml) }, mujoco: "3.3.0", audit: { mujoco: "3.3.0", settle_s: 2, penetration_tolerance: 0.001, loads: true,
			error: null, passed: true, reasons: [], steps: 1000, start: { deepest: 0, count: 0 }, non_finite: false, left_world: [], bodies,
			energy: { potential: 0.1, kinetic: 0 }, at_rest: true }, passed: true }));
} else {
	const n = Number(arg("--eval-episodes", 20)), isolated = job === "rl.isolated";
	const src = isolated ? fs.readFileSync(arg("--reward"), "utf8") : null;
	const wins = isolated ? Number(/# wins=(\\d+)/.exec(src)[1]) : Number(process.env.WINS);
	const flags = Array.from({ length: n }, (_, i) => i < wins);
	const kwargs = JSON.parse(arg("--kwargs", "{}")), assets = {};
	for (const [k, v] of Object.entries(kwargs))
		if (typeof v === "string" && v.includes("/") && fs.existsSync(v)) { assets[k] = { file: v, sha256: sha(fs.readFileSync(v)) }; delete kwargs[k]; }
	put("policy.npz", "policy " + wins);
	if (isolated) put("reward.py", src);
	put("train.json", JSON.stringify({ env: arg("--env"), kwargs, assets, imports: a.flatMap((x, i) => (x === "--import" ? [a[i + 1]] : [])),
		gymnasium: "1.4.0", spaces: { obs_dim: 4, kind: "discrete", act_dim: 2 }, reward_sha256: isolated ? sha(src) : null, trainer: "ppo-numpy",
		config: { steps: Number(arg("--steps", 100)) }, seed: 0, curve: [{ steps: 100, episodes: 2, mean_return: 1, mean_task_return: wins }],
		evaluation: { episodes: n, mean_task_return: wins, min_task_return: 0, mean_length: 9, success_rate: isolated ? null : wins / n,
			task_returns: flags.map(Number), lengths: flags.map(() => 9), successes: isolated ? flags.map(() => null) : flags },
		checker: a.includes("--checker") ? { sha256: sha(fs.readFileSync(arg("--checker"))), horizon: Number(arg("--horizon", 500)), verdicts: flags, checker_rate: wins / n } : null,
		policy: { file: "policy.npz", sha256: sha("policy " + wins) } }));
}
`,
	);
	chmodSync(python, 0o755);
	mkdirSync(join(work, "home"));
	return python;
}

/** One of the scripts, with a HOME of its own and no store, interpreter or pi from the environment. */
function flow(work: string, store: string) {
	const run = (name: string, args: string[], env: Record<string, string> = {}) =>
		spawnSync(process.execPath, ["--experimental-strip-types", "--no-warnings", script(name), ...args], {
			encoding: "utf8",
			env: { ...process.env, HOME: join(work, "home"), PI_EMBODIED_DIRS_RECORDS: "", PI_EMBODIED_RL_PYTHON: "", PI_EMBODIED_PI: "", ...env }, // biome-ignore format: one object
		});
	const ok = (name: string, args: string[], env: Record<string, string> = {}) => {
		const r = run(name, args, env);
		assert.equal(r.status, 0, `${name} ${args.join(" ")}\n${r.stderr}`);
		return r.stdout;
	};
	/** Propose the environment to the gate and decide it on the report: the exit status and the stored revision. */
	const gate = (candidate: string, report: string, threshold: string) => {
		const proposed: Revision = JSON.parse(
			ok("gate", ["propose", "--kind", "environment", "--candidate", candidate, "--gate", "train_success",
				"--episodes", "10", "--threshold", threshold, "--store", store]), // biome-ignore format: one call
		);
		assert.deepEqual([proposed.decision, proposed.parent], ["pending", null]);
		const decided = run("gate", ["decide", proposed.id, "--evidence", report, "--store", store]);
		return { status: decided.status, stderr: decided.stderr, id: proposed.id };
	};
	const shown = (id: string): Revision => JSON.parse(ok("gate", ["show", id, "--store", store]));
	return { run, ok, gate, shown };
}

test("a generated task is kept when a policy trained on it passes the task's own checker", () => {
	const work = mkdtempSync(join(tmpdir(), "evo-environment-"));
	try {
		const python = standIn(work);
		const store = join(work, "store");
		const { run, ok, gate, shown } = flow(work, store);
		const check = "def check(observations, actions, infos):\n    return len(actions) >= 200\n";
		const act = "def act(obs, step):\n    return 1 if obs[2] + 0.5 * obs[3] > 0 else 0\n";
		mkdirSync(join(work, "replies"));
		writeFileSync(
			join(work, "replies", "0.md"),
			`\`\`\`json\n{"instruction": "Balance for 200 steps.", "horizon": 200}\n\`\`\`\n\`\`\`python\n${check}\`\`\`\n\`\`\`python\n${act}\`\`\`\n`,
		);
		const gen = JSON.parse(
			ok("gen-task", [join(work, "gen"), "--env", "CartPole-v1", "--proposals", join(work, "replies"), "--samples", "1",
				"--python", python, "--store", store]), // biome-ignore format: one call
		);
		const taskId: string = gen.samples[0].records.task;
		const task = readArtifact<TaskBody>(store, taskId).body;
		assert.deepEqual([task.env, task.horizon, task.instruction], ["CartPole-v1", 200, "Balance for 200 steps."]);

		// Two reward programs, each trained and judged by the task's checker over the task's horizon.
		const checker = join(work, "gen", "0", "admission", "checker.py");
		mkdirSync(join(work, "rewards"));
		for (const [k, wins] of [9, 4].entries())
			writeFileSync(join(work, "rewards", `r0-${k}.py`), `def reward(obs, action, next_obs, info):\n    return 1.0  # wins=${wins}\n`); // biome-ignore format: one line
		const loop = (name: string, more: string[]) =>
			ok("reward-loop", [join(work, name), "--env", "CartPole-v1", "--task", task.instruction, "--proposals", join(work, "rewards"),
				"--rounds", "1", "--samples", "2", "--eval-episodes", "10", "--checker", checker, "--python", python, "--store", store, ...more]); // biome-ignore format: one call
		loop("loop", ["--horizon", String(task.horizon)]);
		const job = (name: string, k: number) => join(work, name, "round-0", String(k), "train");
		const report = ok("rl-report", [job("loop", 0), "--parent", taskId, "--store", store]).trim();
		const stored = readArtifact<EvalReport>(store, report);
		assert.deepEqual(stored.parents, [taskId]);
		assert.deepEqual([stored.body.totals.scored, stored.body.totals.successes], [10, 9]);
		assert.equal(stored.body.composition.params?.judge, `checker:${task.checker_sha256}`);

		const kept = gate(taskId, report, "0.8");
		assert.equal(kept.status, 0, kept.stderr);
		const revision = shown(kept.id);
		assert.deepEqual(
			[revision.kind, revision.candidate, revision.decision, revision.evidence, revision.decided_by],
			["environment", taskId, "accepted", [report], "gate"],
		);
		assert.equal(
			revision.reason,
			`without a suite (train_success): candidate 90.0%, at least the threshold 80.0%; judged by the task's own checker (checker:${task.checker_sha256}): it shows the task can be solved, not that it is a good one`,
		);
		assert.equal(JSON.parse(ok("gate", ["current", "--kind", "environment", "--store", store])).head, taskId);

		// The weaker policy's report is evidence too, and decides against: exit 2, the revision stored as rejected.
		const weak = ok("rl-report", [job("loop", 1), "--parent", taskId, "--store", store]).trim();
		const dropped = gate(taskId, weak, "0.5");
		assert.equal(dropped.status, 2, dropped.stderr);
		assert.match(
			shown(dropped.id).reason ?? "",
			/^without a suite \(train_success\): candidate 40\.0%, below the threshold 50\.0%; judged by/,
		);

		// Trained without the task's horizon (the job's own default): not a job on this task, and no report is stored.
		loop("free", []);
		const refused = run("rl-report", [job("free", 0), "--parent", taskId, "--store", store]);
		assert.deepEqual([refused.status, refused.stdout], [1, ""]);
		assert.match(
			refused.stderr,
			/is not the task .* trained on: the job's checker judged episodes of 500 steps, the task's horizon is 200\n$/,
		);
		assert.equal(readdirSync(join(store, "eval_report")).length, 2);
		assert.deepEqual(readdirSync(join(work, "home")), [], "nothing is written under HOME");
	} finally {
		rmSync(work, { recursive: true, force: true });
	}
});

test("a generated scene is kept when a policy trained on it in PiScene-v0 succeeds", () => {
	const work = mkdtempSync(join(tmpdir(), "evo-environment-"));
	try {
		const python = standIn(work);
		const store = join(work, "store");
		const { run, ok, gate, shown } = flow(work, store);
		const spec = (name: string) => ({
			version: 1,
			name,
			world: { size: [2, 2, 1] },
			bodies: [{ name: "block", pos: [0.3, 0, 0.05], geoms: [{ type: "box", size: [0.1, 0.1, 0.1] }] }],
		});
		mkdirSync(join(work, "specs"));
		for (const name of ["table", "shelf"])
			writeFileSync(join(work, "specs", `${name}.json`), JSON.stringify(spec(name)));
		const gen = JSON.parse(ok("gen-scene", [join(work, "gen"), "--proposals", join(work, "specs"), "--python", python, "--store", store])); // biome-ignore format: one call
		const [shelf, table] = gen.samples as { record: string; train: string; scene: { xml_sha256: string } }[];
		assert.equal(readArtifact<SceneBody>(store, table.record).body.xml_sha256, table.scene.xml_sha256);

		// The training is the command the launcher printed, with the evaluation's size added.
		const xml = join(work, "gen", "1", "scene", "scene.xml");
		const args = trainArgs(join(work, "gen", "1", "train"), xml, python);
		assert.equal(table.train, shellLine(["node", script("rl-train"), ...args]));
		ok("rl-train", [...args, "--eval-episodes", "10"], { WINS: "8" });
		const report = ok("rl-report", [args[0], "--parent", table.record, "--store", store]).trim();
		const stored = readArtifact<EvalReport>(store, report).body;
		assert.deepEqual([stored.composition.robot, stored.composition.params?.judge], ["gym:PiScene-v0", "env"]);
		assert.deepEqual(stored.composition.assets, { scene: table.scene.xml_sha256 });

		const kept = gate(table.record, report, "0.8");
		assert.equal(kept.status, 0, kept.stderr);
		const revision = shown(kept.id);
		assert.deepEqual(
			[revision.candidate, revision.decision, revision.evidence],
			[table.record, "accepted", [report]],
		);
		assert.equal(
			revision.reason,
			"without a suite (train_success): candidate 80.0%, at least the threshold 80.0%; judged by the environment's own success flag (env): it shows the scene can be solved, not that it is a good one",
		);

		// The job ran on the table: it is no report of the shelf, and the table's report is no evidence of the shelf.
		const other = run("rl-report", [args[0], "--parent", shelf.record, "--store", store]);
		assert.deepEqual([other.status, other.stdout], [1, ""]);
		assert.match(other.stderr, /is not the scene .* trained on: the job's scene file is not the scene's model/);
		const undecided = gate(shelf.record, report, "0.8");
		assert.equal(undecided.status, 1);
		assert.match(undecided.stderr, /evaluated neither the parent nor the candidate/);
		assert.equal(shown(undecided.id).decision, "pending");
		assert.deepEqual(readdirSync(join(work, "home")), [], "nothing is written under HOME");
	} finally {
		rmSync(work, { recursive: true, force: true });
	}
});
