import assert from "node:assert/strict";
import { spawnSync } from "node:child_process";
import { createHash } from "node:crypto";
import { chmodSync, mkdirSync, mkdtempSync, readFileSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import test from "node:test";
import { fileURLToPath } from "node:url";
import { artifactError, readArtifact, recordPath } from "../src/infra/records.ts";
import {
	checkpointRecord,
	readTraining,
	rewardRecord,
	SIGNATURE,
	type Training,
	trainingError,
	trainingText,
} from "../src/infra/rl-train.ts";

const SCRIPTS = fileURLToPath(new URL("../src/scripts/", import.meta.url));
const sha = (s: string | Buffer) => createHash("sha256").update(s).digest("hex");
const PROGRAM = "def reward(obs, action, next_obs, info):\n    return 1.0\n";
const POLICY = "policy bytes";

const training = (over: Record<string, unknown> = {}): Training =>
	({
		env: "CartPole-v1",
		imports: [],
		gymnasium: "1.2.0",
		spaces: { obs_dim: 4, kind: "discrete", act_dim: 2 },
		reward_sha256: sha(PROGRAM),
		trainer: "ppo-numpy",
		config: { steps: 600, lr: 0.0003 },
		seed: 3,
		curve: [
			{ steps: 256, episodes: 10, mean_return: 20, mean_task_return: 22 },
			{ steps: 600, episodes: 25, mean_return: 30, mean_task_return: 41 },
		],
		evaluation: {
			episodes: 2,
			mean_task_return: 187.5,
			min_task_return: 150,
			mean_length: 187.5,
			success_rate: null,
		},
		policy: { file: "policy.npz", sha256: sha(POLICY) },
		...over,
	}) as Training;

/** A training job's directory as the job leaves it. */
function jobDir(t: Training = training(), program: string | null = PROGRAM, policy: string | null = POLICY) {
	const dir = mkdtempSync(join(tmpdir(), "rl-train-"));
	writeFileSync(join(dir, "train.json"), JSON.stringify(t));
	if (program !== null) writeFileSync(join(dir, "reward.py"), program);
	if (policy !== null) writeFileSync(join(dir, "policy.npz"), policy);
	return dir;
}

test("a reward program is a reward record that carries its text, its digest and the environment it was written for", () => {
	const r = rewardRecord(PROGRAM, "CartPole-v1");
	assert.equal(artifactError(r), undefined);
	assert.deepEqual(r.body, {
		language: "python",
		signature: ["obs", "action", "next_obs", "info"],
		env: "CartPole-v1",
		sha256: sha(PROGRAM),
		source: PROGRAM,
	});
	assert.deepEqual([...SIGNATURE], r.body.signature);
	assert.deepEqual(
		[r.kind, r.produced_by.pipeline, r.produced_by.params, r.parents],
		["reward", "act/reward", { provider: "file" }, []],
	);
	assert.equal(rewardRecord(PROGRAM, "CartPole-v1").id, r.id);
	assert.notEqual(rewardRecord(PROGRAM, "Pendulum-v1").id, r.id);
	assert.notEqual(rewardRecord(`${PROGRAM}\n`, "CartPole-v1").id, r.id);
	assert.deepEqual(rewardRecord(PROGRAM, "CartPole-v1", ["task-0123456789abcdef"]).parents, ["task-0123456789abcdef"]);
	assert.throws(() => rewardRecord("  \n", "CartPole-v1"), /the reward program is empty/);
});

test("a train.json is checked field by field", () => {
	assert.equal(trainingError(training()), undefined);
	assert.equal(trainingError(training({ reward_sha256: null })), undefined);
	const e = training().evaluation;
	assert.equal(trainingError(training({ evaluation: { ...e, success_rate: 0 } })), undefined);
	assert.equal(trainingError(training({ evaluation: { ...e, success_rate: 1 } })), undefined);
	assert.equal(trainingError(training({ curve: [] })), undefined);
	const p = training().policy;
	for (const [over, why] of [
		[{ env: "" }, "env is not a name"],
		[{ env: 3 }, "env is not a name"],
		[{ trainer: "" }, "trainer is not a name"],
		[{ trainer: null }, "trainer is not a name"],
		[{ seed: 1.5 }, "seed is not a whole number"],
		[{ seed: "3" }, "seed is not a whole number"],
		[{ reward_sha256: "abc" }, "reward_sha256 is neither null nor a SHA-256"],
		[{ reward_sha256: `${sha("x")}0` }, "reward_sha256 is neither null nor a SHA-256"],
		[{ reward_sha256: 5 }, "reward_sha256 is neither null nor a SHA-256"],
		[{ reward_sha256: undefined }, "reward_sha256 is neither null nor a SHA-256"],
		[{ config: null }, "config is not a table of numbers"],
		[{ config: [1] }, "config is not a table of numbers"],
		[{ config: { lr: "0.1" } }, "config is not a table of numbers"],
		[{ config: { lr: Number.NaN } }, "config is not a table of numbers"],
		[{ policy: null }, "policy.file is not a file name"],
		[{ policy: { ...p, file: "../policy.npz" } }, "policy.file is not a file name"],
		[{ policy: { ...p, file: "a/b" } }, "policy.file is not a file name"],
		[{ policy: { ...p, file: 3 } }, "policy.file is not a file name"],
		[{ policy: { ...p, file: "" } }, "policy.file is not a file name"],
		[{ policy: { ...p, sha256: "zz" } }, "policy.sha256 is not a SHA-256"],
		[{ policy: { ...p, sha256: sha("x").toUpperCase() } }, "policy.sha256 is not a SHA-256"],
		[{ policy: { file: "policy.npz" } }, "policy.sha256 is not a SHA-256"],
		[{ evaluation: null }, "evaluation.episodes is not a count"],
		[{ evaluation: { ...e, episodes: 0 } }, "evaluation.episodes is not a count"],
		[{ evaluation: { ...e, episodes: 1.5 } }, "evaluation.episodes is not a count"],
		[{ evaluation: { ...e, mean_task_return: null } }, "evaluation.mean_task_return is not a number"],
		[{ evaluation: { ...e, mean_task_return: "1" } }, "evaluation.mean_task_return is not a number"],
		[{ evaluation: { ...e, success_rate: 1.5 } }, "evaluation.success_rate is neither null nor a rate"],
		[{ evaluation: { ...e, success_rate: -0.1 } }, "evaluation.success_rate is neither null nor a rate"],
		[{ evaluation: { ...e, success_rate: "1" } }, "evaluation.success_rate is neither null nor a rate"],
		[{ evaluation: { ...e, success_rate: undefined } }, "evaluation.success_rate is neither null nor a rate"],
		[{ curve: null }, "curve is not a list of points"],
		[{ curve: [null] }, "curve is not a list of points"],
		[{ curve: [{ steps: 1.5 }] }, "curve is not a list of points"],
		[{ curve: [{ steps: 1 }, 2] }, "curve is not a list of points"],
	] as [Record<string, unknown>, string][])
		assert.equal(trainingError(training(over)), why, JSON.stringify(over));
	for (const not of [null, [], "x", 3]) assert.equal(trainingError(not), "not an object");
});

test("a job's directory is read only when its policy and reward program are the ones train.json names", () => {
	const dir = jobDir();
	assert.deepEqual(readTraining(dir), { training: training(), reward: PROGRAM });
	const own = jobDir(training({ reward_sha256: null }), "something left behind");
	assert.deepEqual(readTraining(own), { training: training({ reward_sha256: null }), reward: null });

	assert.throws(() => readTraining(mkdtempSync(join(tmpdir(), "rl-none-"))), /train\.json: no such file/);
	const garbled = jobDir();
	writeFileSync(join(garbled, "train.json"), "{not json");
	assert.throws(() => readTraining(garbled), /train\.json: .*JSON/);
	assert.throws(() => readTraining(jobDir(training({ seed: 0.5 }))), /train\.json: seed is not a whole number/);
	assert.throws(
		() => readTraining(jobDir(training(), PROGRAM, null)),
		/policy\.npz: no such file, though .* names it/,
	);
	assert.throws(
		() => readTraining(jobDir(training(), PROGRAM, "other bytes")),
		/policy\.npz is not the policy .*train\.json names \(its SHA-256 differs\)/,
	);
	assert.throws(
		() => readTraining(jobDir(training(), null)),
		/reward\.py: no such file, though .* trained under a reward program/,
	);
	assert.throws(
		() => readTraining(jobDir(training(), `${PROGRAM}# edited\n`)),
		/reward\.py is not the reward program .* trained under \(its SHA-256 differs\)/,
	);
});

test("a training is a checkpoint record under its reward, with the job's own account as its body", () => {
	const dir = jobDir();
	const { training: t } = readTraining(dir);
	const reward = rewardRecord(PROGRAM, t.env);
	const c = checkpointRecord(dir, t, [reward.id]);
	assert.equal(artifactError(c), undefined);
	assert.deepEqual(c.body, training());
	assert.deepEqual(
		[c.kind, c.produced_by.pipeline, c.produced_by.params, c.produced_by.run, c.parents],
		["checkpoint", "exec/rl_train", { trainer: "ppo-numpy", seed: 3, steps: 600, lr: 0.0003 }, dir, [reward.id]],
	);
	assert.deepEqual(checkpointRecord(dir, t).parents, []);
	assert.notEqual(checkpointRecord(dir, t).id, c.id);
	assert.equal(
		checkpointRecord(".", training({ config: { seed: 9, trainer: 1 } })).produced_by.params.seed,
		9,
		"the config's own names win over the record's: a trainer states its hyperparameters",
	);
	assert.equal(checkpointRecord("relative/dir", t).produced_by.run, join(process.cwd(), "relative/dir"));

	assert.equal(
		trainingText(t),
		`CartPole-v1: ppo-numpy, 600 steps, seed 3, reward program ${sha(PROGRAM).slice(0, 12)}\nevaluation over 2 episodes: mean task return 187.50`,
	);
	const e = t.evaluation;
	assert.equal(
		trainingText(training({ reward_sha256: null, curve: [], evaluation: { ...e, success_rate: 0.25 } })),
		"CartPole-v1: ppo-numpy, 0 steps, seed 3, the environment's own reward\nevaluation over 2 episodes: mean task return 187.50, success rate 25%",
	);
	assert.match(trainingText(training({ evaluation: { ...e, success_rate: 0 } })), /, success rate 0%$/);
});

test("rl-train.mjs runs the job with its options, then prints the checkpoint and stores it under the reward", () => {
	const work = mkdtempSync(join(tmpdir(), "rl-script-"));
	const store = join(work, "store");
	const program = join(work, "r.py");
	writeFileSync(program, PROGRAM);
	// A stand-in interpreter: records how it was called and leaves what the job leaves.
	const python = join(work, "python");
	const made = jobDir();
	writeFileSync(
		python,
		`#!/bin/sh\nprintf '%s\\n' "$@" > "${work}/args"\nprintf '%s' "$PYTHONPATH" > "${work}/path"\necho noise\n[ -n "$FAIL" ] && exit 7\nfor a; do last=$prev; prev=$a; [ "$last" = --out ] && out=$a; done\nmkdir -p "$out" && cp "${made}"/* "$out"/\n`,
	);
	chmodSync(python, 0o755);
	const run = (args: string[], env: Record<string, string> = {}) =>
		spawnSync(process.execPath, [join(SCRIPTS, "rl-train.mjs"), ...args], {
			encoding: "utf8",
			env: { ...process.env, PI_EMBODIED_DIRS_RECORDS: "", PI_EMBODIED_RL_PYTHON: "", PYTHONPATH: "", ...env },
		});

	const dir = join(work, "a");
	const ran = run([dir, "--env", "CartPole-v1", "--reward", program, "--steps", "600", "--seed", "3", "--eval-episodes", "2",
		"--import", "m1", "--import", "m2", "--set", "lr=0.001", "--set", "gamma=0.9", "--python", python, "--store", store],
		{ PI_EMBODIED_RL_PYTHON: join(work, "nowhere") }); // biome-ignore format: one call
	assert.equal(ran.status, 0, ran.stderr);
	assert.deepEqual(readFileSync(join(work, "args"), "utf8").trim().split("\n"), [
		"-m", "pi_embodied_services.rl.train", "--env", "CartPole-v1", "--out", dir, "--reward", program, "--steps", "600",
		"--seed", "3", "--eval-episodes", "2", "--import", "m1", "--import", "m2", "--lr", "0.001", "--gamma", "0.9",
	]); // biome-ignore format: one list
	const services = readFileSync(join(work, "path"), "utf8");
	assert.match(services, /\/services\/$/);
	assert.ok(readFileSync(join(services, "pi_embodied_services/rl/train.py"), "utf8").includes("--env"));
	const record = JSON.parse(ran.stdout);
	assert.equal(artifactError(record), undefined);
	const reward = rewardRecord(PROGRAM, "CartPole-v1");
	assert.deepEqual([record.kind, record.parents, record.produced_by.run], ["checkpoint", [reward.id], dir]);
	assert.equal(ran.stderr, `stored ${reward.id} in ${store}\nstored ${record.id} in ${store}\n`);
	assert.deepEqual(readArtifact(store, reward.id).body, reward.body);
	assert.equal(JSON.parse(readFileSync(recordPath(store, record.id), "utf8")).id, record.id);

	// A job that already ran: the directory alone, the store from the environment, and nothing run.
	rmSync(join(work, "args"));
	const again = run([dir, "--text"], {
		PI_EMBODIED_DIRS_RECORDS: store,
		PI_EMBODIED_RL_PYTHON: join(work, "nowhere"),
	});
	assert.equal(again.status, 0, again.stderr);
	assert.equal(again.stderr, `already stored ${reward.id} in ${store}\nalready stored ${record.id} in ${store}\n`);
	assert.equal(again.stdout, `${trainingText(training())}\n`);
	assert.throws(() => readFileSync(join(work, "args")));
	const bare = run([dir]);
	assert.deepEqual([bare.status, bare.stderr, JSON.parse(bare.stdout).parents], [0, "", []]);

	// The interpreter from the environment; the path keeps what was there; no reward program, so no reward record.
	const own = jobDir(training({ reward_sha256: null }), null);
	writeFileSync(python, readFileSync(python, "utf8").replace(made, own));
	const store2 = join(work, "store2");
	const plain = run([join(work, "b"), "--env", "CartPole-v1", "--store", store2], {
		PI_EMBODIED_RL_PYTHON: python,
		PYTHONPATH: "/elsewhere",
	});
	assert.equal(plain.status, 0, plain.stderr);
	assert.equal(readFileSync(join(work, "path"), "utf8"), `${services}:/elsewhere`);
	assert.deepEqual(readFileSync(join(work, "args"), "utf8").trim().split("\n").slice(2), [
		"--env", "CartPole-v1", "--out", join(work, "b"),
	]); // biome-ignore format: one list
	assert.deepEqual(JSON.parse(plain.stdout).parents, []);
	assert.equal(plain.stderr.split("\n").length, 2);

	const refused = (args: string[], why: RegExp, env: Record<string, string> = {}) => {
		const r = run(args, env);
		assert.deepEqual([r.status, r.stdout], [1, ""], r.stderr);
		assert.match(r.stderr, why);
	};
	refused([], /^rl-train: usage: rl-train\.mjs <dir>/);
	refused([dir, dir], /usage: rl-train\.mjs/);
	for (const [flag, value] of [["reward", program], ["steps", "5"], ["seed", "1"], ["eval-episodes", "1"],
		["import", "m"], ["kwargs", "{}"], ["set", "lr=1"], ["python", python]]) // biome-ignore format: one list
		refused([dir, `--${flag}`, value], new RegExp(`^rl-train: --${flag} is the training job's: it needs --env\\n$`));
	for (const bad of ["lr", "=1", "Lr=1", "l r=1"])
		refused([join(work, "c"), "--env", "X", "--python", python, "--set", bad], /--set .*: expected <name>=<value>/);
	refused([join(work, "c"), "--env", "X", "--python", python], /^rl-train: the training job exited 7\n$/, {
		FAIL: "1",
	});
	refused([join(work, "c"), "--env", "X", "--python", join(work, "nowhere")], /nowhere: .*ENOENT/);
	refused([join(work, "c")], /train\.json: no such file/);
	mkdirSync(join(work, "d"));
	writeFileSync(join(work, "d", "train.json"), JSON.stringify(training()));
	refused([join(work, "d")], /policy\.npz: no such file/);
});

test("a train.json may name the environment's kwargs and the files among them, both or neither", () => {
	const assets = { scene: { file: "/data/scene.xml", sha256: sha("scene") } };
	assert.equal(trainingError(training({ kwargs: {}, assets: {} })), undefined);
	assert.equal(trainingError(training({ kwargs: { g: 0, mode: "rgb" }, assets })), undefined);
	for (const [over, why] of [
		[{ kwargs: {} }, "kwargs and assets are not both there"],
		[{ assets }, "kwargs and assets are not both there"],
		[{ kwargs: [], assets: {} }, "kwargs: not an object of keyword arguments"],
		[
			{ kwargs: { id: "X" }, assets: {} },
			"kwargs: id is gymnasium.make's own argument, the environment's id (--env)",
		],
		[{ kwargs: { scene: "./scene.xml" }, assets }, "assets: scene is among kwargs too"],
		[
			{ kwargs: {}, assets: { scene: { file: "/data/scene.xml", sha256: "abc" } } },
			"assets.scene.sha256 is not a SHA-256",
		],
	] as [Record<string, unknown>, string][])
		assert.equal(trainingError(training(over)), why, JSON.stringify(over));
	// The reader does not look for the kwarg's file: the job may have run on another host.
	const t = training({ kwargs: { g: 0 }, assets });
	const dir = jobDir(t);
	assert.deepEqual(readTraining(dir).training, t);
	assert.deepEqual(checkpointRecord(dir, t).body, t);
	assert.throws(
		() => readTraining(jobDir(training({ kwargs: {} }))),
		/train\.json: kwargs and assets are not both there/,
	);
});

test("rl-train.mjs checks --kwargs before the interpreter starts and passes the text on as it was written", () => {
	const work = mkdtempSync(join(tmpdir(), "rl-kwargs-"));
	// Nothing of the script may land in the operator's own ~/.pi: it runs under a home of its own.
	const home = join(work, "home");
	mkdirSync(home);
	const python = join(work, "python");
	const made = jobDir(training({ kwargs: { g: 0.5 }, assets: {} }));
	writeFileSync(
		python,
		`#!/bin/sh\nprintf '%s\\n' "$@" > "${work}/args"\nfor a; do last=$prev; prev=$a; [ "$last" = --out ] && out=$a; done\nmkdir -p "$out" && cp "${made}"/* "$out"/\n`,
	);
	chmodSync(python, 0o755);
	const run = (args: string[]) =>
		spawnSync(process.execPath, [join(SCRIPTS, "rl-train.mjs"), ...args], {
			encoding: "utf8",
			env: { ...process.env, HOME: home, PI_EMBODIED_DIRS_RECORDS: "", PI_EMBODIED_RL_PYTHON: "", PYTHONPATH: "" },
		});
	// The spacing and the number's spelling are the operator's: the job reads the same text.
	const text = '{ "g": 5e-1,  "scene": "./scenes/a.xml" }';
	const ran = run([join(work, "a"), "--env", "Pendulum-v1", "--kwargs", text, "--import", "m", "--set", "lr=0.1",
		"--python", python]); // biome-ignore format: one call
	assert.equal(ran.status, 0, ran.stderr);
	assert.deepEqual(readFileSync(join(work, "args"), "utf8").trim().split("\n"), [
		"-m", "pi_embodied_services.rl.train", "--env", "Pendulum-v1", "--out", join(work, "a"), "--import", "m",
		"--kwargs", text, "--lr", "0.1",
	]); // biome-ignore format: one list
	assert.deepEqual(JSON.parse(ran.stdout).body.kwargs, { g: 0.5 });
	rmSync(join(work, "args"));
	for (const [bad, why] of [
		["{g: 1}", /^rl-train: --kwargs is not JSON: /],
		["[1]", /^rl-train: --kwargs must be a JSON object of keyword arguments, not \[1\]\n$/],
		['{"a b": 1}', /^rl-train: --kwargs: "a b" is not a keyword argument's name/],
		['{"n": 9007199254740993}', /^rl-train: --kwargs: 9007199254740993 is a whole number past 9007199254740991/],
	] as [string, RegExp][]) {
		const r = run([join(work, "b"), "--env", "Pendulum-v1", "--kwargs", bad, "--python", python]);
		assert.deepEqual([r.status, r.stdout], [1, ""], bad);
		assert.match(r.stderr, why);
	}
	assert.throws(() => readFileSync(join(work, "args")), "no refusal reached the interpreter");
	assert.throws(() => readFileSync(join(work, "b")));
	assert.throws(() => readFileSync(join(home, ".pi")), /ENOENT/);
	rmSync(work, { recursive: true, force: true });
});
