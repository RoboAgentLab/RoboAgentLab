import assert from "node:assert/strict";
import { spawnSync } from "node:child_process";
import { createHash } from "node:crypto";
import { chmodSync, existsSync, mkdirSync, mkdtempSync, readFileSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import test from "node:test";
import { fileURLToPath } from "node:url";
import { reportRecord } from "../src/infra/eval-report.ts";
import { decide, propose } from "../src/infra/gate.ts";
import { loadRegistry, moduleOf } from "../src/infra/modules/index.ts";
import {
	jobArgs,
	modelWritten,
	mpcComposition,
	mpcModules,
	mpcReport,
	operatorReward,
	type Planning,
	planningError,
	planningRecord,
	planningText,
	readPlanning,
	WHY_NOT,
} from "../src/infra/mpc.ts";
import { artifactError, listArtifacts, readArtifact, writeArtifact } from "../src/infra/records.ts";
import { checkpointRecord, rewardRecord, type Training } from "../src/infra/rl-train.ts";

const SCRIPT = fileURLToPath(new URL("../src/scripts/mpc.mjs", import.meta.url));
const sha = (s: string | Buffer) => createHash("sha256").update(s).digest("hex");
const PROGRAM = "def reward(obs, action, next_obs, info):\n    return 1.0\n";
const OTHER = "def reward(obs, action, next_obs, info):\n    return 2.0 * next_obs[0]\n";
const ACTIONS = "actions bytes";

/**
 * An account as the job writes one; its composition is the one its fields give unless `over` names another (none
 * where a field under test is too broken to read one from).
 */
const planning = (over: Record<string, unknown> = {}): Planning => {
	const p = fields(over);
	let composition = over.composition;
	if (!("composition" in over))
		try {
			composition = mpcComposition(p);
		} catch {}
	return { ...p, composition } as Planning;
};
const fields = (over: Record<string, unknown>): Omit<Planning, "composition"> =>
	({
		env: "MountainCarContinuous-v0",
		imports: [],
		gymnasium: "1.2.0",
		spaces: { observation: "Box([-1.2 -0.07], [0.6 0.07], (2,), float32)", act_dim: 1, low: [-1], high: [1] },
		model: "true_env",
		reward_sha256: sha(PROGRAM),
		planner: "mppi",
		settings: {
			horizon: 20,
			samples: 64,
			iterations: 2,
			noise: 0.5,
			temperature: 0.5,
			elites: null,
			max_steps: null,
		},
		seed: 3,
		evaluation: {
			episodes: 2,
			mean_task_return: 94.5,
			min_task_return: 94,
			mean_length: 90,
			success_rate: 1,
			task_returns: [95, 94],
			lengths: [88, 92],
			successes: [true, true],
		},
		success_from: "terminated",
		baseline: { policy: "random", mean_task_return: -33.5, task_returns: [-33, -34] },
		timing: { seconds: 1.25, episode_seconds: [0.6, 0.65], model_steps: 460800 },
		actions: { file: "actions.npz", sha256: sha(ACTIONS) },
		...over,
	}) as Omit<Planning, "composition">;
const unjudged = (over: Record<string, unknown> = {}) =>
	planning({
		env: "Pendulum-v1",
		reward_sha256: null,
		evaluation: { ...planning().evaluation, success_rate: null, successes: [null, null] },
		success_from: null,
		...over,
	});

function tmp(t: { after: (f: () => void) => void }) {
	const d = mkdtempSync(join(tmpdir(), "mpc-"));
	t.after(() => rmSync(d, { recursive: true, force: true }));
	return d;
}

/** A planning job's directory as the job leaves it. */
function jobDir(root: string, name: string, p: Planning, program: string | null, actions: string | null = ACTIONS) {
	const dir = join(root, name);
	mkdirSync(dir, { recursive: true });
	writeFileSync(join(dir, "mpc.json"), JSON.stringify(p));
	if (program !== null) writeFileSync(join(dir, "reward.py"), program);
	if (actions !== null) writeFileSync(join(dir, "actions.npz"), actions);
	return dir;
}

test("an mpc.json is checked field by field", () => {
	assert.equal(planningError(planning()), undefined);
	assert.equal(planningError(unjudged()), undefined);
	assert.equal(planningError(planning({ planner: "cem" })), undefined);
	const e = planning().evaluation;
	const a = planning().actions;
	const sp = planning().spaces;
	const b = planning().baseline;
	const tm = planning().timing;
	const c = planning().composition;
	for (const [over, why] of [
		[{ env: "" }, "env is not a name"],
		[{ planner: "ilqr" }, "planner is not one of mppi, cem"],
		[{ planner: undefined }, "planner is not one of mppi, cem"],
		[{ model: "" }, "model is not a name"],
		[{ seed: 1.5 }, "seed is not a whole number from 0 to 2^53 - 1"],
		[{ seed: "3" }, "seed is not a whole number from 0 to 2^53 - 1"],
		[{ seed: -1 }, "seed is not a whole number from 0 to 2^53 - 1"],
		// 2^53: what JSON.parse makes of a seed of 2^53 + 1, which is not the seed that ran.
		[{ seed: 2 ** 53 }, "seed is not a whole number from 0 to 2^53 - 1"],
		[{ reward_sha256: "abc" }, "reward_sha256 is neither null nor a SHA-256"],
		[{ reward_sha256: undefined }, "reward_sha256 is neither null nor a SHA-256"],
		[{ settings: null }, "settings is not a table of numbers"],
		[{ settings: { horizon: "20" } }, "settings is not a table of numbers"],
		[{ actions: null }, "actions.file is not a file name"],
		[{ actions: { ...a, file: "../actions.npz" } }, "actions.file is not a file name"],
		[{ actions: { ...a, sha256: sha("x").toUpperCase() } }, "actions.sha256 is not a SHA-256"],
		[{ evaluation: null }, "evaluation.episodes is not a count"],
		[{ evaluation: { ...e, episodes: 0 } }, "evaluation.episodes is not a count"],
		[{ evaluation: { ...e, mean_task_return: "1" } }, "evaluation.mean_task_return is not a number"],
		[{ evaluation: { ...e, success_rate: 1.5 } }, "evaluation.success_rate is neither null nor a rate"],
		[{ evaluation: { ...e, success_rate: undefined } }, "evaluation.success_rate is neither null nor a rate"],
		[{ evaluation: { ...e, task_returns: [95] } }, "evaluation.task_returns is not one value per episode"],
		[{ evaluation: { ...e, lengths: [88, "92"] } }, "evaluation.lengths is not one value per episode"],
		[{ evaluation: { ...e, successes: [true, 1] } }, "evaluation.successes is not one value per episode"],
		[{ evaluation: { ...e, successes: undefined } }, "evaluation.successes is not one value per episode"],
		[{ baseline: null }, "baseline.mean_task_return is not a number"],
		[{ timing: { seconds: 1 } }, "timing is not seconds and a count of model steps"],
		[{ timing: { seconds: "1", model_steps: 4 } }, "timing is not seconds and a count of model steps"],
		[{ baseline: { ...b, task_returns: undefined } }, "baseline.task_returns is not one value per episode"],
		[{ baseline: { ...b, task_returns: [-33] } }, "baseline.task_returns is not one value per episode"],
		[{ baseline: { ...b, task_returns: [-33, null] } }, "baseline.task_returns is not one value per episode"],
		[{ timing: { ...tm, episode_seconds: undefined } }, "timing.episode_seconds is not one value per episode"],
		[{ timing: { ...tm, episode_seconds: [0.6] } }, "timing.episode_seconds is not one value per episode"],
		[{ timing: { ...tm, episode_seconds: [0.6, "0.65"] } }, "timing.episode_seconds is not one value per episode"],
		[{ imports: undefined }, "imports is not a list of module names"],
		[{ imports: "m1" }, "imports is not a list of module names"],
		[{ imports: ["m1", 2] }, "imports is not a list of module names"],
		[{ imports: [""] }, "imports is not a list of module names"],
		[{ gymnasium: undefined }, "gymnasium is not a version"],
		[{ gymnasium: "" }, "gymnasium is not a version"],
		[{ gymnasium: 1.2 }, "gymnasium is not a version"],
		[{ spaces: undefined }, "spaces.observation is not a description"],
		[{ spaces: { ...sp, observation: "" } }, "spaces.observation is not a description"],
		[{ spaces: { ...sp, observation: 2 } }, "spaces.observation is not a description"],
		[{ spaces: { ...sp, act_dim: 0 } }, "spaces.act_dim is not a count"],
		[{ spaces: { ...sp, act_dim: "1" } }, "spaces.act_dim is not a count"],
		[{ spaces: { ...sp, low: [-1, -1] } }, "spaces.low is not one bound per action dimension"],
		[{ spaces: { ...sp, low: ["-1"] } }, "spaces.low is not one bound per action dimension"],
		[{ spaces: { ...sp, high: undefined } }, "spaces.high is not one bound per action dimension"],
		[{ spaces: { ...sp, high: [null] } }, "spaces.high is not one bound per action dimension"],
		[{ success_from: "checker" }, "success_from is not info, terminated or null"],
		[{ success_from: undefined }, "success_from is not info, terminated or null"],
		[{ success_from: null }, "success_from does not name who judged exactly when an episode has a verdict"],
		[
			{ success_from: "info", evaluation: { ...e, success_rate: null, successes: [null, null] } },
			"success_from does not name who judged exactly when an episode has a verdict",
		],
		// The account's composition is held to its own fields: none, a stale one, or one with a module that did not run.
		[{ composition: undefined }, "composition is not the one the other fields give"],
		[{ composition: { ...c, modules: ["exec/mpc:mppi"] } }, "composition is not the one the other fields give"],
		[{ composition: { ...c, robot: "gym:Pendulum-v1" } }, "composition is not the one the other fields give"],
		[
			{ composition: { ...c, params: { ...c.params, judge: "env" } } },
			"composition is not the one the other fields give",
		],
		[{ composition: { ...c, extra: 1 } }, "composition is not the one the other fields give"],
	] as [Record<string, unknown>, string][])
		assert.equal(planningError(planning(over)), why, JSON.stringify(over));
	// One judged episode is enough for success_from to name its judge.
	const half = { ...e, success_rate: null, successes: [true, null] };
	assert.equal(planningError(planning({ evaluation: half, success_from: "info" })), undefined);
	assert.equal(planningError(planning({ seed: Number.MAX_SAFE_INTEGER })), undefined);
	assert.equal(planningError(planning({ seed: 0 })), undefined);
	for (const not of [null, [], "x", 3]) assert.equal(planningError(not), "not an object");
});

test("a job's directory is read only when its actions and reward program are the ones mpc.json names", (t) => {
	const d = tmp(t);
	assert.deepEqual(readPlanning(jobDir(d, "a", planning(), PROGRAM)), { planning: planning(), reward: PROGRAM });
	// Without a program the file beside it is not the job's, and is not read.
	assert.deepEqual(readPlanning(jobDir(d, "own", unjudged(), "left behind")), { planning: unjudged(), reward: null });
	mkdirSync(join(d, "none"));
	assert.throws(() => readPlanning(join(d, "none")), /mpc\.json: no such file \(the planning job writes it last\)/);
	const garbled = jobDir(d, "g", planning(), PROGRAM);
	writeFileSync(join(garbled, "mpc.json"), "{not json");
	assert.throws(() => readPlanning(garbled), /mpc\.json: .*JSON/);
	assert.throws(() => readPlanning(jobDir(d, "s", planning({ seed: 0.5 }), PROGRAM)), /mpc\.json: seed is not/);
	assert.throws(
		() => readPlanning(jobDir(d, "na", planning(), PROGRAM, null)),
		/actions\.npz: no such file, though .* names it/,
	);
	assert.throws(
		() => readPlanning(jobDir(d, "oa", planning(), PROGRAM, "other bytes")),
		/actions\.npz is not the actions file .*mpc\.json names \(its SHA-256 differs\)/,
	);
	assert.throws(
		() => readPlanning(jobDir(d, "nr", planning(), null)),
		/reward\.py: no such file, though .* planned under a reward program/,
	);
	assert.throws(
		() => readPlanning(jobDir(d, "or", planning(), `${PROGRAM}# edited\n`)),
		/reward\.py is not the reward program .* planned under \(its SHA-256 differs\)/,
	);
});

test("the composition is read from the account's own fields, as the job's Python writes it", () => {
	// The same literal as services/tests/test_mpc.py's: the two sides must give one composition for one account.
	const p = fields({
		env: "MpcLine-v0",
		planner: "cem",
		model: "true_env",
		seed: 7,
		imports: ["my_envs"],
		gymnasium: "9.9.9",
		reward_sha256: null,
		success_from: "terminated",
	});
	const q = { ...p, evaluation: { ...p.evaluation, episodes: 5 } };
	assert.deepEqual(mpcComposition(q), {
		robot: "gym:MpcLine-v0",
		planner: "mpc",
		params: {
			planner: "cem",
			settings: q.settings,
			model: "true_env",
			seed: 7,
			imports: ["my_envs"],
			gymnasium: "9.9.9",
			eval_episodes: 5,
			judge: "env:terminated",
		},
		modules: ["exec/mpc:cem"],
	});
});

test("the episodes are a trajectories record of exec/mpc, and the modules are the ones that ran", () => {
	const p = planning();
	const reward = rewardRecord(PROGRAM, p.env);
	const r = planningRecord("some/dir", p, [reward.id]);
	assert.equal(artifactError(r), undefined);
	assert.deepEqual(r.body, p);
	assert.deepEqual(
		[r.kind, r.produced_by.pipeline, r.produced_by.run, r.parents],
		["trajectories", "exec/mpc", join(process.cwd(), "some/dir"), [reward.id]],
	);
	assert.deepEqual(r.produced_by.params, { planner: "mppi", seed: 3, ...p.settings });
	assert.deepEqual(planningRecord(".", p).parents, []);

	// The record says what ran whether or not the environment judged the episodes: a Pendulum job has no report,
	// and its trajectories record alone names the planner module, the environment and the settings.
	const own = unjudged({ planner: "cem" });
	assert.deepEqual(planningRecord(".", own).body.composition, {
		robot: "gym:Pendulum-v1",
		planner: "mpc",
		params: {
			planner: "cem",
			settings: own.settings,
			model: "true_env",
			seed: 3,
			imports: [],
			gymnasium: "1.2.0",
			eval_episodes: 2,
			judge: null,
		},
		modules: ["exec/mpc:cem"],
	});
	assert.deepEqual(mpcComposition(p).modules, ["act/reward", "exec/mpc:mppi"]);
	assert.equal(mpcComposition(p).params?.judge, "env:terminated");

	// act/reward only when a program steered the plan; the planner is named after the colon.
	assert.deepEqual(mpcModules(p), ["act/reward", "exec/mpc:mppi"]);
	assert.deepEqual(mpcModules(unjudged({ planner: "cem" })), ["exec/mpc:cem"]);
	// What the job records is in the registry and no longer planned: the provider and the state change together.
	const state = new Map(loadRegistry().map((m) => [m.id, m.state]));
	for (const planner of ["mppi", "cem"])
		for (const ref of mpcModules(planning({ planner })))
			assert.ok(["partial", "exists"].includes(state.get(moduleOf(ref)) ?? "missing"), ref);

	assert.equal(
		planningText(p),
		`MountainCarContinuous-v0: mppi, horizon 20, 64 samples, 2 iterations, seed 3, reward program ${sha(PROGRAM).slice(0, 12)}\n2 episodes: mean task return 94.50 (random actions -33.50), success rate 100%, 1.3 s`,
	);
	assert.equal(
		planningText(unjudged()),
		"Pendulum-v1: mppi, horizon 20, 64 samples, 2 iterations, seed 3, the environment's own reward\n2 episodes: mean task return 94.50 (random actions -33.50), 1.3 s",
	);
});

test("judged episodes are a report the gate compares two reward programs by; unjudged ones are none", (t) => {
	const p = planning({ evaluation: { ...planning().evaluation, success_rate: 0.5, successes: [true, false] } });
	const r = mpcReport(p);
	assert.deepEqual(
		r.episodes.map((e) => [e.id, e.status, e.success, e.env_steps]),
		[
			["eval-0", "success", true, 88],
			["eval-1", "failure", false, 92],
		],
	);
	assert.deepEqual([r.totals.scored, r.totals.successes, r.totals.rate, r.totals.env_steps], [2, 1, 0.5, 180]);
	assert.deepEqual(
		[r.composition.robot, r.composition.planner, r.composition.model, r.composition.modules],
		["gym:MountainCarContinuous-v0", "mpc", null, ["act/reward", "exec/mpc:mppi"]],
	);
	// The planning job takes no limits file.
	assert.equal(r.composition.limits, null);
	assert.deepEqual(r.composition.params, {
		planner: "mppi",
		settings: p.settings,
		model: "true_env",
		seed: 3,
		imports: [],
		gymnasium: "1.2.0",
		eval_episodes: 2,
		judge: "env:terminated",
	});
	assert.equal((mpcReport(planning({ success_from: "info" })).composition.params as { judge: string }).judge, "env");
	assert.ok(!JSON.stringify(r.composition).includes(sha(PROGRAM)), "the reward program is not in the composition");
	// The report's composition is the account's own, not one built a second time from its fields.
	const named = { ...p.composition, modules: ["exec/mpc:named-in-the-account"] };
	assert.deepEqual(mpcReport(planning({ composition: named })).composition, { ...r.composition, ...named });
	assert.deepEqual(mpcReport(planning({ reward_sha256: sha(OTHER) })).composition, r.composition);
	assert.deepEqual(mpcReport(planning({ reward_sha256: null })).composition.modules, ["exec/mpc:mppi"]);
	assert.notDeepEqual(mpcReport(planning({ planner: "cem" })).composition, r.composition);

	assert.throws(
		() => mpcReport(unjudged()),
		/^Error: Pendulum-v1 reported success on 0 of 2 planned episodes: only episodes the environment judged can be a report$/,
	);
	const half = { ...planning().evaluation, success_rate: null, successes: [true, null] };
	assert.throws(() => mpcReport(planning({ evaluation: half })), /reported success on 1 of 2 planned episodes/);

	// Two programs planned alike, each report under its own reward record: the gate decides the revision.
	const store = join(tmp(t), "store");
	const a = writeArtifact(store, rewardRecord(PROGRAM, p.env)).record;
	const b = writeArtifact(store, rewardRecord(OTHER, p.env, [a.id])).record;
	const report = (reward: { id: string }, program: string, successes: boolean[], over = {}) => {
		const body = planning({ reward_sha256: sha(program), evaluation: { ...p.evaluation, successes }, ...over });
		const tr = writeArtifact(store, planningRecord("job", body, [reward.id])).record;
		return writeArtifact(store, reportRecord("job", mpcReport(body), [reward.id, tr.id])).record.id;
	};
	const ra = report(a, PROGRAM, [true, false]);
	const rb = report(b, OTHER, [true, true]);
	const gate = { type: "parent_vs_candidate" as const, episodes: 2, threshold: 0.25 };
	const rev = propose(store, { kind: "reward", parent: a.id, candidate: b.id, gate });
	assert.equal(decide(store, rev.id, [ra, rb]).decision, "accepted");
	// A candidate planned with other settings is not comparable, and the gate says where they differ.
	const c = writeArtifact(store, rewardRecord(`${OTHER}# v3\n`, p.env, [a.id])).record;
	const rc = report(c, `${OTHER}# v3\n`, [true, true], { planner: "cem" });
	const rev2 = propose(store, { kind: "reward", parent: a.id, candidate: c.id, gate });
	assert.throws(() => decide(store, rev2.id, [ra, rc]), /different compositions: .*params.*modules/);
});

test("a reward program a model wrote is refused by the marks its jobs leave, and a record is never taken", (t) => {
	const d = tmp(t);
	const put = (path: string, text: string) => {
		mkdirSync(join(d, path, ".."), { recursive: true });
		writeFileSync(join(d, path), text);
		return join(d, path);
	};
	const mine = put("mine/reward.py", PROGRAM);
	assert.equal(modelWritten(mine), undefined);
	assert.equal(operatorReward(mine), PROGRAM);
	// The operator's own training job leaves a train.json too, without the isolated job's mark.
	put("mine/train.json", JSON.stringify({ env: "Pendulum-v1" }));
	assert.equal(modelWritten(mine), undefined);
	put("mine/train.json", "{not json");
	assert.equal(modelWritten(mine), undefined);

	const refused = (file: string, why: string, store?: string) => {
		assert.throws(
			() => operatorReward(file, store),
			(e: Error) => {
				assert.ok(e.message.includes(why), e.message);
				assert.ok(e.message.endsWith(WHY_NOT), e.message);
				return true;
			},
		);
	};
	assert.match(
		WHY_NOT,
		/^model-written code must not load in the planning process, .* rl\/sandbox\.py is a later step/,
	);
	// The reward loop's layout, and a curriculum's: the account at the top, the programs below.
	put("loop/loop.json", "{}");
	const looped = put("loop/round-0/1/reward.py", PROGRAM);
	refused(looped, `${looped} was written by a model (it lies in the job directory of ${join(d, "loop/loop.json")}`);
	put("stages/curriculum.json", "{}");
	refused(put("stages/stage-0/reward.py", PROGRAM), `${join(d, "stages/curriculum.json")}, whose programs a proposer`);
	// The isolated job's directory, wherever it was moved.
	put("moved/train.json", JSON.stringify({ isolation: { uid: null, waiver: "X=1" } }));
	refused(
		put("moved/reward.py", PROGRAM),
		`(${join(d, "moved/train.json")} says it was trained in the sandbox, as a program from a model is)`,
	);
	// A record carries the program's text but not who wrote it.
	const record = put("reward-0123456789abcdef.json", JSON.stringify(rewardRecord(PROGRAM, "Pendulum-v1")));
	refused(record, `${record} is a record, not a reward program. A reward record does not say`);
	assert.throws(() => operatorReward(join(d, "nowhere.py")), /^Error: --reward .*nowhere\.py: no such file$/);
	assert.throws(() => operatorReward(join(d, "mine")), /--reward .*mine: no such file/);

	// The store knows too: a checkpoint the isolated job trained under the same text marks it, a plain one does not.
	const store = join(d, "store");
	const reward = writeArtifact(store, rewardRecord(PROGRAM, "CartPole-v1")).record;
	const training = (over = {}) =>
		({
			env: "CartPole-v1",
			reward_sha256: sha(PROGRAM),
			trainer: "ppo-numpy",
			config: {},
			seed: 0,
			curve: [],
			evaluation: { episodes: 1, mean_task_return: 1, min_task_return: 1, mean_length: 1, success_rate: null },
			policy: { file: "policy.npz", sha256: sha("p") },
			...over,
		}) as unknown as Training;
	writeArtifact(store, checkpointRecord("job", training(), [reward.id]));
	assert.equal(operatorReward(mine, store), PROGRAM);
	const other = put("other/reward.py", OTHER);
	const iso = writeArtifact(store, checkpointRecord("job", training({ isolation: { uid: 1 } }), [reward.id])).record;
	refused(mine, `the store ${store} holds ${iso.id}, a checkpoint trained under it in the sandbox`, store);
	assert.equal(operatorReward(other, store), OTHER);
	assert.equal(operatorReward(mine, join(d, "no-store")), PROGRAM);
});

test("the job's arguments are checked before an interpreter starts", (t) => {
	const d = tmp(t);
	const program = join(d, "r.py");
	writeFileSync(program, PROGRAM);
	const head = ["-m", "pi_embodied_services.mpc.plan", "--env", "Pendulum-v1", "--out", "out"];
	assert.deepEqual(jobArgs("out", { env: "Pendulum-v1" }), [...head, "--planner", "mppi"]);
	assert.deepEqual(
		jobArgs("out", { env: "Pendulum-v1", planner: "cem", horizon: "5", samples: "8", iterations: "1", noise: "0.25",
			elites: "8", episodes: "3", "max-steps": "50", seed: "0", reward: program, import: ["m1", "m2"] }),
		[...head, "--planner", "cem", "--horizon", "5", "--samples", "8", "--iterations", "1", "--noise", "0.25", "--elites",
			"8", "--episodes", "3", "--max-steps", "50", "--seed", "0", "--reward", program, "--import", "m1", "--import", "m2"],
	); // biome-ignore format: one call
	assert.deepEqual(jobArgs("out", { env: "X", temperature: "1e-1" }).slice(-2), ["--temperature", "1e-1"]);
	// The decimal forms Python's float reads the same way are passed on as they were written.
	for (const v of ["1", "0.5", ".5", "2.", "+1.5", "1E-3", "2.5e+1", "007"])
		assert.deepEqual(jobArgs("out", { env: "X", noise: v }).slice(-2), ["--noise", v], v);
	assert.deepEqual(jobArgs("out", { env: "X", seed: "9007199254740991" }).slice(-2), ["--seed", "9007199254740991"]);
	assert.deepEqual(jobArgs("out", { env: "X", planner: "cem", elites: "2" }).slice(-2), ["--elites", "2"]);
	// The kwargs go last, as they were written: the job reads the same text and decides which are files.
	const text = '{ "g": 5e-1, "scene": "./scenes/a.xml" }';
	assert.deepEqual(jobArgs("out", { env: "X", import: ["m"], kwargs: text }).slice(-4), ["--import", "m", "--kwargs", text]); // biome-ignore format: one line
	assert.ok(!jobArgs("out", { env: "X" }).includes("--kwargs"));
	for (const [over, why] of [
		[{ env: " " }, "--env names no environment"],
		[{ planner: "ilqr" }, '--planner must be one of mppi, cem, not "ilqr"'],
		[{ horizon: "0" }, '--horizon must be a whole number >= 1, not "0"'],
		[{ horizon: "2.5" }, '--horizon must be a whole number >= 1, not "2.5"'],
		[{ horizon: "" }, '--horizon must be a whole number >= 1, not ""'],
		[{ samples: "1" }, '--samples must be a whole number >= 2, not "1"'],
		[{ iterations: "-1" }, '--iterations must be a whole number >= 1, not "-1"'],
		[{ episodes: "0" }, '--episodes must be a whole number >= 1, not "0"'],
		[{ "max-steps": "0" }, '--max-steps must be a whole number >= 1, not "0"'],
		[{ seed: "-1" }, '--seed must be a whole number >= 0, not "-1"'],
		[{ seed: "1e3" }, '--seed must be a whole number >= 0, not "1e3"'],
		[{ seed: "0x10" }, '--seed must be a whole number >= 0, not "0x10"'],
		// 2^53 and 2^53 + 1: JSON.parse reads both as 2^53, so the record would name a seed that did not run.
		[
			{ seed: "9007199254740992" },
			'--seed must be at most 9007199254740991, the largest whole number a record keeps exactly, not "9007199254740992"',
		],
		[
			{ seed: "9007199254740993" },
			'--seed must be at most 9007199254740991, the largest whole number a record keeps exactly, not "9007199254740993"',
		],
		[
			{ seed: "99999999999999999999" },
			'--seed must be at most 9007199254740991, the largest whole number a record keeps exactly, not "99999999999999999999"',
		],
		[{ noise: "0" }, '--noise must be a number above 0, not "0"'],
		[{ noise: "wide" }, '--noise must be a number above 0, not "wide"'],
		[{ noise: " " }, '--noise must be a number above 0, not " "'],
		[{ noise: "Infinity" }, '--noise must be a number above 0, not "Infinity"'],
		// Forms Number() reads and Python's float refuses, or reads as no number.
		...["noise", "temperature"].flatMap((k) =>
			["0x1", "0X1p3", "0b11", "0o7", "", "Infinity", "+Infinity", "NaN", "1e", "1e400", ".", "1,5", "1_0"].map(
				(v) => [{ [k]: v }, `--${k} must be a number above 0, not ${JSON.stringify(v)}`] as [object, string],
			),
		),
		[{ temperature: "-1" }, '--temperature must be a number above 0, not "-1"'],
		[{ elites: "4" }, "--elites is CEM's: MPPI weighs every sample"],
		[{ planner: "cem", temperature: "1" }, "--temperature is MPPI's: CEM keeps its elites"],
		[{ planner: "cem", elites: "1" }, '--elites must be a whole number from 2 to --samples (64), not "1"'],
		[{ planner: "cem", elites: "65" }, '--elites must be a whole number from 2 to --samples (64), not "65"'],
		[
			{ planner: "cem", samples: "8", elites: "9" },
			'--elites must be a whole number from 2 to --samples (8), not "9"',
		],
		[{ planner: "cem", elites: "x" }, '--elites must be a whole number from 2 to --samples (64), not "x"'],
		[{ reward: join(d, "nowhere.py") }, `--reward ${join(d, "nowhere.py")}: no such file`],
		[{ kwargs: "[1]" }, "--kwargs must be a JSON object of keyword arguments, not [1]"],
		[{ kwargs: '{"a b": 1}' }, '--kwargs: "a b" is not a keyword argument\'s name (a Python identifier)'],
		[
			{ kwargs: '{"n": 9007199254740992}' },
			"--kwargs: 9007199254740992 is a whole number past 9007199254740991: a record keeps no larger one exactly",
		],
	] as [Record<string, string>, string][])
		assert.throws(() => jobArgs("out", { env: "X", ...over }), { message: why }, JSON.stringify(over));
});

test("mpc.mjs checks, runs the job, prints the trajectories record and stores it with the reward and the report", (t) => {
	const work = tmp(t);
	// Nothing of the job may land in the operator's own ~/.pi: the script runs under a home of its own.
	const home = join(work, "home");
	mkdirSync(home);
	const store = join(work, "store");
	const program = join(work, "r.py");
	writeFileSync(program, PROGRAM);
	// A stand-in interpreter: records how it was called and leaves what the job leaves.
	const python = join(work, "python");
	const made = jobDir(work, "made", planning(), PROGRAM);
	const stub = (from: string) =>
		`#!/bin/sh\nprintf '%s\\n' "$@" > "${work}/args"\nprintf '%s' "$PYTHONPATH" > "${work}/path"\necho noise\n[ -n "$FAIL" ] && exit 7\nfor a; do last=$prev; prev=$a; [ "$last" = --out ] && out=$a; done\nmkdir -p "$out" && cp "${from}"/* "$out"/\n`;
	writeFileSync(python, stub(made));
	chmodSync(python, 0o755);
	const run = (args: string[], env: Record<string, string> = {}) =>
		spawnSync(process.execPath, [SCRIPT, ...args], {
			encoding: "utf8",
			env: {
				...process.env,
				HOME: home,
				PI_EMBODIED_DIRS_RECORDS: "",
				PI_EMBODIED_RL_PYTHON: "",
				PYTHONPATH: "",
				...env,
			},
		});

	const dir = join(work, "a");
	const ran = run([dir, "--env", "MountainCarContinuous-v0", "--reward", program, "--horizon", "20", "--seed", "3",
		"--import", "m1", "--python", python, "--store", store], { PI_EMBODIED_RL_PYTHON: join(work, "nowhere") }); // biome-ignore format: one call
	assert.equal(ran.status, 0, ran.stderr);
	assert.deepEqual(readFileSync(join(work, "args"), "utf8").trim().split("\n"), [
		"-m", "pi_embodied_services.mpc.plan", "--env", "MountainCarContinuous-v0", "--out", dir, "--planner", "mppi",
		"--horizon", "20", "--seed", "3", "--reward", program, "--import", "m1",
	]); // biome-ignore format: one list
	const services = readFileSync(join(work, "path"), "utf8");
	assert.match(services, /\/services\/$/);
	assert.ok(readFileSync(join(services, "pi_embodied_services/mpc/plan.py"), "utf8").includes("--planner"));
	const record = JSON.parse(ran.stdout);
	assert.equal(artifactError(record), undefined);
	const reward = rewardRecord(PROGRAM, "MountainCarContinuous-v0");
	assert.deepEqual(
		[record.kind, record.parents, record.produced_by.run, record.body],
		["trajectories", [reward.id], dir, planning()],
	);
	const [report] = listArtifacts(store, "eval_report");
	assert.equal(
		ran.stderr,
		`stored ${reward.id} in ${store}\nstored ${record.id} in ${store}\nstored ${report.id} in ${store}\n`,
	);
	assert.deepEqual(readArtifact(store, reward.id).body, reward.body);
	assert.deepEqual([report.parents, report.body], [[reward.id, record.id].sort(), mpcReport(planning())]);
	assert.equal(report.produced_by.pipeline, "infra/eval");

	// A job that already ran: the directory alone, the store from the environment, and nothing run.
	rmSync(join(work, "args"));
	const again = run([dir, "--text"], {
		PI_EMBODIED_DIRS_RECORDS: store,
		PI_EMBODIED_RL_PYTHON: join(work, "nowhere"),
	});
	assert.equal(again.status, 0, again.stderr);
	assert.deepEqual(
		again.stderr.split("\n").map((l) => l.slice(0, 14)),
		["already stored", "already stored", "already stored", ""],
	);
	assert.equal(again.stdout, `${planningText(planning())}\n`);
	assert.ok(!existsSync(join(work, "args")));
	const bare = run([dir]);
	assert.deepEqual([bare.status, bare.stderr, JSON.parse(bare.stdout).parents], [0, "", []]);

	// The interpreter from the environment. No program, so no reward record; no verdicts, so no report.
	writeFileSync(python, stub(jobDir(work, "own", unjudged(), null)));
	const store2 = join(work, "store2");
	const plain = run([join(work, "b"), "--env", "Pendulum-v1", "--planner", "cem", "--store", store2], {
		PI_EMBODIED_RL_PYTHON: python,
		PYTHONPATH: "/elsewhere",
	});
	assert.equal(plain.status, 0, plain.stderr);
	assert.equal(readFileSync(join(work, "path"), "utf8"), `${services}:/elsewhere`);
	assert.deepEqual(JSON.parse(plain.stdout).parents, []);
	// With no report, the stored record itself carries the composition.
	const [kept2] = listArtifacts(store2, "trajectories");
	assert.deepEqual((kept2.body as Planning).composition, mpcComposition(unjudged()));
	assert.deepEqual((kept2.body as Planning).composition.modules, ["exec/mpc:mppi"]);
	assert.deepEqual(
		listArtifacts(store2).map((a) => a.kind),
		["trajectories"],
	);
	assert.equal(plain.stderr, `stored ${JSON.parse(plain.stdout).id} in ${store2}\n`);

	// Refusals: each before the interpreter is started, with nothing printed and nothing stored.
	rmSync(join(work, "args"));
	const refused = (args: string[], why: RegExp, env: Record<string, string> = {}) => {
		const r = run(args, env);
		assert.deepEqual([r.status, r.stdout], [1, ""], r.stderr);
		assert.match(r.stderr, why);
	};
	const job = [join(work, "c"), "--env", "X", "--python", python];
	refused([], /^mpc: usage: mpc\.mjs <dir>/);
	refused([dir, dir], /usage: mpc\.mjs/);
	for (const [
		flag,
		value,
	] of [["planner", "cem"], ["horizon", "5"], ["samples", "8"], ["iterations", "1"], ["noise", "1"],
		["temperature", "1"], ["elites", "2"], ["episodes", "1"], ["max-steps", "9"], ["seed", "1"], ["reward", program],
		["import", "m"], ["kwargs", "{}"], ["python", python]]) // biome-ignore format: one list
		refused([dir, `--${flag}`, value], new RegExp(`^mpc: --${flag} is the planning job's: it needs --env\\n$`));
	refused([...job, "--kwargs", "[1]"], /^mpc: --kwargs must be a JSON object of keyword arguments, not \[1\]\n$/);
	refused([...job, "--kwargs", '{"n": 9007199254740993}'], /^mpc: --kwargs: 9007199254740993 is a whole number past/);
	refused([...job, "--planner", "ilqr"], /^mpc: --planner must be one of mppi, cem, not "ilqr"\n$/);
	refused([...job, "--samples", "many"], /^mpc: --samples must be a whole number >= 2, not "many"\n$/);
	refused(
		[...job, "--seed", "9007199254740993"],
		/^mpc: --seed must be at most 9007199254740991, .*"9007199254740993"\n$/,
	);
	refused([...job, "--noise", "0x1"], /^mpc: --noise must be a number above 0, not "0x1"\n$/);
	refused([...job, "--temperature", ""], /^mpc: --temperature must be a number above 0, not ""\n$/);
	refused([...job, "--elites", "4"], /^mpc: --elites is CEM's/);
	refused([...job, "--planner", "cem", "--temperature", "1"], /^mpc: --temperature is MPPI's/);
	mkdirSync(join(work, "loop", "round-0", "0"), { recursive: true });
	writeFileSync(join(work, "loop", "loop.json"), "{}");
	writeFileSync(join(work, "loop", "round-0", "0", "reward.py"), PROGRAM);
	refused(
		[...job, "--reward", join(work, "loop", "round-0", "0", "reward.py")],
		/^mpc: .*reward\.py was written by a model \(it lies in the job directory of .*loop\.json, whose programs a proposer wrote\): model-written code must not load in the planning process, .* running it through rl\/sandbox\.py is a later step; --reward takes a program the operator wrote\n$/,
	);
	const asRecord = join(work, "record.json");
	writeFileSync(asRecord, JSON.stringify(reward));
	refused([...job, "--reward", asRecord], /^mpc: .*record\.json is a record, not a reward program\. .*later step/);
	// The store named for the job is read for the mark as well, from the flag or the environment.
	const marked = join(work, "marked");
	const kept = writeArtifact(marked, rewardRecord(PROGRAM, "X")).record;
	const iso = { ...planning(), policy: { file: "p", sha256: sha("p") }, isolation: { uid: 1 } } as unknown as Training;
	writeArtifact(marked, checkpointRecord("job", iso, [kept.id]));
	refused([...job, "--reward", program, "--store", marked], /a checkpoint trained under it in the sandbox/);
	refused([...job, "--reward", program], /trained under it in the sandbox/, { PI_EMBODIED_DIRS_RECORDS: marked });
	assert.ok(!existsSync(join(work, "args")), "no refusal reached the interpreter");
	assert.ok(!existsSync(join(work, "c")));

	refused(job, /^mpc: the planning job exited 7\n$/, { FAIL: "1" });
	refused([join(work, "c"), "--env", "X", "--python", join(work, "nowhere")], /nowhere: .*ENOENT/);
	refused([join(work, "c")], /mpc\.json: no such file/);
	refused([jobDir(work, "d", planning(), PROGRAM, null)], /actions\.npz: no such file/);
	assert.ok(!existsSync(join(home, ".pi")), "nothing was written under the home's .pi");
});

test("an account names the environment's kwargs and files, and its composition the kwargs and the digests", (t) => {
	const A = "a".repeat(64);
	const assets = { scene: { file: "/here/scene.xml", sha256: A } };
	// The same literal as services/tests/test_mpc.py's, with its kwargs: one composition for one account.
	const p = fields({
		env: "MpcLine-v0",
		planner: "cem",
		seed: 7,
		imports: ["my_envs"],
		gymnasium: "9.9.9",
		reward_sha256: null,
		kwargs: { g: 2.0 },
		assets,
	});
	const c = mpcComposition(p);
	assert.deepEqual([(c.params as any).kwargs, c.assets], [{ g: 2.0 }, { scene: A }]);
	assert.ok(!JSON.stringify(c).includes("/here/"), "no path is in the composition");
	// A job given none names neither, as a job from before the job took kwargs: one composition, so an earlier
	// account still reads and its report composes with a later one.
	const before = mpcComposition(fields({}));
	assert.deepEqual(mpcComposition(fields({ kwargs: {}, assets: {} })), before);
	assert.ok(!("kwargs" in (before.params as object)) && !("assets" in before));
	assert.deepEqual(Object.keys(mpcComposition(fields({ kwargs: { g: 1 }, assets: {} }))), ["robot", "planner", "params", "modules"]); // biome-ignore format: one line
	assert.ok(!("kwargs" in (mpcComposition(fields({ kwargs: {}, assets })).params as object)));

	assert.equal(planningError(planning()), undefined);
	assert.equal(planningError(planning({ kwargs: {}, assets: {} })), undefined);
	assert.equal(planningError(planning({ kwargs: { g: 0 }, assets })), undefined);
	for (const [over, why] of [
		[{ kwargs: {} }, "kwargs and assets are not both there"],
		[{ kwargs: { id: 1 }, assets: {} }, "kwargs: id is gymnasium.make's own argument, the environment's id (--env)"],
		[{ kwargs: {}, assets: { scene: { file: "/f", sha256: "abc" } } }, "assets.scene.sha256 is not a SHA-256"],
		// The account's composition must name the kwargs and files its fields give, and no others.
		[{ kwargs: { g: 0 }, assets, composition: mpcComposition(fields({})) }, "composition is not the one the other fields give"],
		[{ kwargs: { g: 0 }, assets, composition: mpcComposition(fields({ kwargs: { g: 0 }, assets: {} })) }, "composition is not the one the other fields give"],
		[{ kwargs: { g: 0 }, assets, composition: mpcComposition(fields({ kwargs: { g: 1 }, assets })) }, "composition is not the one the other fields give"],
		[{ composition: mpcComposition(fields({ kwargs: { g: 0 }, assets })) }, "composition is not the one the other fields give"],
	] as [Record<string, unknown>, string][]) // biome-ignore format: a table
		assert.equal(planningError(planning(over)), why, JSON.stringify(over).slice(0, 80));

	// The report's composition names the files, or an empty table: two plans on different files do not compose.
	const report = (over: Record<string, unknown>) => mpcReport(planning(over)).composition;
	assert.deepEqual(report({}).assets, {});
	assert.deepEqual(report({ kwargs: {}, assets: {} }), report({}));
	assert.deepEqual(report({ kwargs: { g: 0 }, assets }).assets, { scene: A });
	const d = tmp(t);
	const store = join(d, "store");
	const a = writeArtifact(store, rewardRecord(PROGRAM, "MountainCarContinuous-v0")).record;
	const b = writeArtifact(store, rewardRecord(OTHER, "MountainCarContinuous-v0", [a.id])).record;
	const stored = (name: string, parent: string, wins: boolean[], over: Record<string, unknown>) => {
		const p = planning({ evaluation: { ...planning().evaluation, success_rate: 0.5, successes: wins }, ...over });
		return writeArtifact(store, reportRecord(join(d, name), mpcReport(p), [parent])).record.id;
	};
	let asked = 0;
	const decided = (evidence: string[]) => {
		const rev = propose(store, {
			kind: "reward",
			parent: a.id,
			candidate: b.id,
			gate: { type: "parent_vs_candidate", episodes: 2, threshold: 0.5 - 0.01 * asked++ },
		});
		return decide(store, rev.id, evidence);
	};
	const at = (file: string, sha256: string) => ({ kwargs: { g: 0 }, assets: { scene: { file, sha256 } } });
	const parent = stored("pa", a.id, [false, false], at("/here/scene.xml", A));
	assert.equal(decided([parent, stored("same", b.id, [true, true], at("/copy/s.xml", A))]).decision, "accepted");
	assert.throws(
		() => decided([parent, stored("other", b.id, [true, true], at("/here/scene.xml", "b".repeat(64)))]),
		/ran under different compositions: assets \(scene\); a reward revision may differ in nothing/,
	);
	assert.throws(
		() => decided([parent, stored("none", b.id, [true, true], {})]),
		/ran under different compositions: params \(kwargs\); assets \(scene\);/,
	);
});
