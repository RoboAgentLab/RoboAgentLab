import assert from "node:assert/strict";
import { spawnSync } from "node:child_process";
import { createHash } from "node:crypto";
import {
	chmodSync,
	existsSync,
	mkdirSync,
	mkdtempSync,
	readdirSync,
	readFileSync,
	rmSync,
	writeFileSync,
} from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import test from "node:test";
import { fileURLToPath } from "node:url";
import { type Archive, elitesError } from "../src/infra/archive.ts";
import { propose } from "../src/infra/gate.ts";
import { readArtifact } from "../src/infra/records.ts";
import {
	bestOf,
	type Candidate,
	describeTask,
	ELITES_BYTES,
	type EnvDescription,
	extractProgram,
	feedback,
	fitting,
	jobReason,
	type Loop,
	loopText,
	OWN_REWARD,
	PROGRAM_BYTES,
	refusedProgram,
	rewardCorrection,
	roundPrompt,
	SYSTEM_PROMPT,
	score,
	scoreRule,
	sha256,
	systemPrompt,
} from "../src/infra/reward-loop.ts";
import type { Training } from "../src/infra/rl-train.ts";

const SCRIPT = fileURLToPath(new URL("../src/scripts/reward-loop.mjs", import.meta.url));
const ARCHIVE = fileURLToPath(new URL("../src/scripts/archive.mjs", import.meta.url));
const CARTPOLE: EnvDescription = {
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
};
const PROGRAM = "def reward(obs, action, next_obs, info):\n    return 1.0\n";

const training = (curve: number, mean = 120): Training => ({
	env: "CartPole-v1",
	imports: [],
	gymnasium: "1.4.0",
	spaces: { obs_dim: 4, kind: "discrete", act_dim: 2 },
	reward_sha256: "a".repeat(64),
	trainer: "ppo-numpy",
	config: { steps: 1000 },
	seed: 0,
	curve: Array.from({ length: curve }, (_, i) => ({
		steps: 100 * (i + 1),
		episodes: i,
		mean_return: i,
		mean_task_return: i === 0 ? null : 10 * i,
	})),
	evaluation: { episodes: 5, mean_task_return: mean, min_task_return: 80, mean_length: mean, success_rate: null },
	policy: { file: "policy.npz", sha256: "b".repeat(64) },
});

test("the prompt states the task, the spaces and the program's form; later rounds carry the best program and what failed", () => {
	const head = describeTask("  Balance the pole upright for as long as possible. ", CARTPOLE);
	assert.match(head, /^Task: Balance the pole upright for as long as possible\.\n\nEnvironment: CartPole-v1\n/);
	assert.match(head, /Action space: Discrete\(2\) \(one of 2 actions\)/);
	assert.match(head, /at most 500 steps\.\nThe environment counts a return of 475 as solved\./);
	const box = describeTask("Swing up.", {
		...CARTPOLE,
		kind: "box",
		act_dim: 1,
		action_low: [-2],
		action_high: [2],
		max_episode_steps: null,
		reward_threshold: null,
	});
	assert.match(box, /\(1 numbers within \[-2\] \.\. \[2\]\)/);
	assert.doesNotMatch(box, /documentation/);
	assert.ok(describeTask("x", { ...CARTPOLE, documentation: "obs[0] is x." }).endsWith("]\n\nThe environment's own documentation:\nobs[0] is x.")); // biome-ignore format: one line
	assert.equal(describeTask("x", { ...CARTPOLE, documentation: null }), describeTask("x", CARTPOLE));
	assert.doesNotMatch(box, /solved|at most/);
	assert.match(SYSTEM_PROMPT, /def reward\(obs, action, next_obs, info\):/);
	assert.match(SYSTEM_PROMPT, /math and numpy only/);

	assert.equal(roundPrompt(head, 0, null, []), `${head}\n\nWrite a reward function for this task.`);
	const fb = feedback(training(25));
	const later = roundPrompt(head, 1, { source: PROGRAM, feedback: fb }, [
		{ error: "the reply holds no fenced Python block that defines reward" },
		{ error: "the reply holds no fenced Python block that defines reward" },
		{ error: "training exited 1: RewardError" },
	]);
	assert.ok(
		later.startsWith(
			`${head}\n\nThe best reward function so far:\n\`\`\`python\n${PROGRAM.trimEnd()}\n\`\`\`\n\n${fb}\n\nWrite an improved`,
		),
	);
	assert.ok(
		later.endsWith(
			"why:\n- the reply holds no fenced Python block that defines reward\n- training exited 1: RewardError",
		),
		"each reason once",
	);
});

test("the feedback is the evaluation and at most ten points of the curve, the last always", () => {
	const fb = feedback(training(25)).split("\n");
	assert.equal(
		fb[0],
		"Evaluation of the final policy over 5 episodes: mean task return 120 (min 80), mean episode length 120.",
	);
	const points = fb.slice(2);
	assert.ok(points.length <= 10, String(points.length));
	assert.equal(points[0], "  100: 0 / n/a");
	assert.equal(points.at(-1), "  2500: 24 / 240");
	const won = training(1);
	won.evaluation.success_rate = 0.4;
	assert.match(feedback(won), /, success rate 0\.4\.\n/);
});

test("the program is the reply's last fenced block that defines reward", () => {
	const two = `idea\n\`\`\`python\n${PROGRAM}\`\`\`\nbetter:\n\`\`\`py\nimport math\n\ndef reward(obs, action, next_obs, info):\n    return math.cos(obs[2])\n\`\`\`\n`;
	assert.deepEqual(extractProgram(two), {
		source: "import math\n\ndef reward(obs, action, next_obs, info):\n    return math.cos(obs[2])\n",
	});
	assert.deepEqual(extractProgram(`\`\`\`\n${PROGRAM}\`\`\`\n\`\`\`text\nnot code\n\`\`\``), { source: PROGRAM });
	assert.deepEqual(extractProgram(`${PROGRAM}`), {
		error: "the reply holds no fenced Python block that defines reward",
	});
	assert.deepEqual(extractProgram("```python\ndef rewards(x):\n    return 0\n```"), {
		error: "the reply holds no fenced Python block that defines reward",
	});
	const big = extractProgram(`\`\`\`python\n${PROGRAM}${"#".repeat(PROGRAM_BYTES)}\n\`\`\``);
	assert.ok("error" in big && /at most 65536 are taken/.test(big.error));
});

test("candidates rank by success rate when the environment reports one, else by the task return; the earlier wins a tie", () => {
	const e = training(1).evaluation;
	assert.equal(score(e, "success_rate"), 120);
	assert.equal(score({ ...e, success_rate: 0.5 }, "success_rate"), 0.5);
	assert.equal(score({ ...e, success_rate: 0.5 }, "mean_task_return"), 120);
	assert.equal(scoreRule("success_rate"), "success_rate_else_mean_task_return");
	assert.equal(scoreRule("mean_task_return"), "mean_task_return");
	const c = (round: number, index: number, s: number | null, status: Candidate["status"] = "trained"): Candidate => ({
		round,
		index,
		status,
		sha256: `${round}${index}`.padEnd(64, "0"),
		error: null,
		score: s,
		evaluation: null,
		train: null,
		records: null,
	});
	assert.equal(bestOf([]), null);
	assert.equal(bestOf([c(0, 0, null, "failed")]), null);
	assert.deepEqual(bestOf([c(0, 0, 3), c(0, 1, 9), c(1, 0, 9), c(1, 1, 99, "refused")]), {
		round: 0,
		index: 1,
		sha256: "01".padEnd(64, "0"),
		score: 9,
	});
});

test("a job's reason is its own last line; a refusal of the program is the model's to fix", () => {
	assert.equal(
		jobReason("noise\nrl.isolated: the reward program imports 'os' (line 1): ...\n"),
		"the reward program imports 'os' (line 1): ...",
	);
	assert.equal(jobReason("Traceback\nValueError: x\n"), "ValueError: x");
	assert.equal(jobReason(""), "the job failed without a reason");
	assert.equal(jobReason(`rl.isolated: ${"x".repeat(700)}`).length, 603);
	assert.ok(refusedProgram("the reward program does not parse: line 2: invalid syntax"));
	assert.ok(refusedProgram("`reward` must take exactly (obs, action, next_obs, info)"));
	assert.ok(!refusedProgram("training exited 1: RewardError: `reward` returned str, not a number"));
	assert.ok(!refusedProgram("training did not finish within 30 s"));
});

// --- the command, with a stand-in interpreter and a stand-in pi

/**
 * A stand-in `python`: `-m ...rl.describe` prints CartPole; `-m ...rl.isolated` scores a program by its
 * `# score=<n>` comment (`# lucky`: 40 less on any seed but 0; the environment's own reward: 20 and the seed). Its
 * success rate is the percentage of a `# success=<n>` comment, none without one. It refuses
 * one with `# refuse`, fails on `# fail`, exits 3 on `# unisolated`, and writes what the job writes. Given --checker it
 * accounts for that checker's judgement (it passes the first of two episodes; a program marked `# unjudged` gets the
 * account of a job that had none, `# misjudged` that of another checker). `--check` refuses a checker marked
 * `# bad` with exit 4, as the job does, and passes any other; a program marked `# crashes` or `# stalls` is one the
 * checker fails on while judging (exit 4, in a sentence a refused program's also has, or a failed training's). The
 * arguments of every call go to <work>/calls.
 */
function standIns(work: string) {
	const python = join(work, "python");
	writeFileSync(
		python,
		`#!/usr/bin/env node
const fs = require("node:fs"), path = require("node:path"), crypto = require("node:crypto");
const a = process.argv.slice(2);
fs.appendFileSync(${JSON.stringify(join(work, "calls"))}, JSON.stringify(a) + "\\n");
const arg = (n) => a[a.indexOf(n) + 1];
if (a[1] === "pi_embodied_services.rl.describe") {
	if (process.env.NO_ENV) { console.error("rl.describe: NameNotFound: no such environment"); process.exit(1); }
	console.log(JSON.stringify({ ...${JSON.stringify(CARTPOLE)}, ...(a.includes("--source") ? { source: "class CartPole:\\n    pass" } : {}) }));
	process.exit(0);
}
if (a.includes("--check")) {
	if (fs.readFileSync(arg("--checker"), "utf8").includes("# nohost")) { console.error("ModuleNotFoundError: No module named 'numpy'"); process.exit(1); }
	if (fs.readFileSync(arg("--checker"), "utf8").includes("# bad")) { console.error("rl.isolated: the checker imports 'os' (line 1): it may import math and numpy only"); process.exit(4); }
	process.exit(0);
}
const src = fs.readFileSync(arg("--reward"), "utf8");
if (a.includes("--checker") && src.includes("# crashes")) { console.error("rl.isolated: the checker exited 1: ImportError: the checker imports 'os'"); process.exit(4); }
if (a.includes("--checker") && src.includes("# stalls")) { console.error("rl.isolated: the checker did not finish within 30 s"); process.exit(4); }
if (src.includes("# unisolated")) { console.error("rl.isolated: a program from a model is refused: no sandbox uid"); process.exit(3); }
if (src.includes("# refuse")) { console.error("rl.isolated: the reward program imports 'os' (line 1): it may import math and numpy only"); process.exit(1); }
if (src.includes("# fail")) { console.error("rl.isolated: training exited 1: RewardError: \`reward\` returned str, not a number"); process.exit(1); }
const own = src === ${JSON.stringify(OWN_REWARD)};
if (own && process.env.OWN_FAILS) { console.error("rl.isolated: training did not finish within 30 s"); process.exit(1); }
const seed = a.includes("--seed") ? Number(arg("--seed")) : 0;
const s = own ? 20 + seed : Number(/# score=(\\d+)/.exec(src)[1]) - (src.includes("# lucky") && seed ? 40 : 0);
const ok = /# success=(\\d+)/.exec(src);
const out = arg("--out"); fs.mkdirSync(out, { recursive: true });
const sha = (b) => crypto.createHash("sha256").update(b).digest("hex");
fs.writeFileSync(path.join(out, "policy.npz"), "policy " + s);
fs.writeFileSync(path.join(out, "reward.py"), src);
fs.writeFileSync(path.join(out, "train.json"), JSON.stringify({
	env: arg("--env"), imports: [], gymnasium: "1.4.0", spaces: { obs_dim: 4, kind: "discrete", act_dim: 2 },
	reward_sha256: sha(src), trainer: "ppo-numpy", config: { steps: 100 }, seed: 0,
	curve: [{ steps: 100, episodes: 2, mean_return: 1, mean_task_return: s, ...(src.includes("# terms") ? { terms: { near: s / 2, slow: -1 } } : {}) }],
	evaluation: { episodes: 2, mean_task_return: s, min_task_return: s, mean_length: s, success_rate: ok ? Number(ok[1]) / 100 : null },
	...(a.includes("--checker") && !src.includes("# unjudged") ? { checker: { sha256: sha(fs.readFileSync(arg("--checker")) + (src.includes("# misjudged") ? "x" : "")),
		horizon: Number(a.includes("--horizon") ? arg("--horizon") : 500), verdicts: [true, src.includes("# solves")], checker_rate: src.includes("# solves") ? 1 : 0.5 } } : {}),
	policy: { file: "policy.npz", sha256: sha("policy " + s) },
}));
console.log(path.join(out, "train.json"));
`,
	);
	chmodSync(python, 0o755);
	// A stand-in pi: answers with the next reply in <work>/replies/<n>.md, and keeps its arguments.
	const pi = join(work, "pi");
	writeFileSync(
		pi,
		`#!/usr/bin/env node
const fs = require("node:fs"), path = require("node:path");
const dir = ${JSON.stringify(join(work, "replies"))};
const n = fs.readdirSync(dir).filter((f) => f.startsWith("asked")).length;
fs.writeFileSync(path.join(dir, "asked" + n + ".json"), JSON.stringify(process.argv.slice(2)));
if (process.env.PI_FAIL) { console.error("no such model"); process.exit(2); }
process.stdout.write(fs.readFileSync(path.join(dir, n + ".md"), "utf8"));
`,
	);
	chmodSync(pi, 0o755);
	mkdirSync(join(work, "replies"));
	return { python, pi };
}

/** The command as it is. */
const runOwn = (args: string[], env: Record<string, string> = {}) =>
	spawnSync(process.execPath, ["--experimental-strip-types", "--no-warnings", SCRIPT, ...args], {
		encoding: "utf8",
		env: { ...process.env, PI_EMBODIED_DIRS_RECORDS: "", PI_EMBODIED_RL_PYTHON: "", PI_EMBODIED_PI: "", ...env },
	});
/** The command without the training of the environment's own reward: what most tests here are about. */
const run = (args: string[], env: Record<string, string> = {}) => runOwn([...args, "--no-baseline"], env);
const prog = (body: string) => `def reward(obs, action, next_obs, info):\n    return 1.0  ${body}\n`;

test("reward-loop.mjs: programs from files, each trained by the isolated job, the best kept with its lineage", () => {
	const work = mkdtempSync(join(tmpdir(), "reward-loop-"));
	try {
		const { python } = standIns(work);
		const props = join(work, "props");
		mkdirSync(props);
		const files: Record<string, string> = {
			"r0-0.py": prog("# score=10"),
			"r0-1.py": prog("# score=30"),
			"r1-0.py": prog("# refuse"),
			"r1-1.py": prog("# score=50"),
			"r2-0.py": prog("# fail"),
		};
		for (const [f, s] of Object.entries(files)) writeFileSync(join(props, f), s);
		const store = join(work, "store");
		const dir = join(work, "loop");
		const r = run(
			[dir, "--env", "CartPole-v1", "--task", "Balance the pole.", "--proposals", props, "--rounds", "3", "--samples", "2",
				"--steps", "100", "--timeout", "30", "--set", "hidden=8", "--python", python, "--store", store],
		); // biome-ignore format: one call
		assert.equal(r.status, 0, r.stderr);
		const loop: Loop = JSON.parse(r.stdout);
		assert.deepEqual(JSON.parse(readFileSync(join(dir, "loop.json"), "utf8")), loop);
		assert.deepEqual(
			loop.candidates.map((c) => [c.round, c.index, c.status, c.score]),
			[[0, 0, "trained", 10], [0, 1, "trained", 30], [1, 0, "refused", null], [1, 1, "trained", 50], [2, 0, "failed", null]],
		); // biome-ignore format: a table
		assert.equal(
			loop.candidates[2].error,
			"the reward program imports 'os' (line 1): it may import math and numpy only",
		);
		assert.equal(loop.candidates[4].error, "training exited 1: RewardError: `reward` returned str, not a number");
		assert.deepEqual(loop.best, { round: 1, index: 1, sha256: loop.candidates[3].sha256, score: 50 });
		assert.equal(loop.proposer.kind, "files");
		// r2-1.py is missing: the proposals end there.
		assert.equal(loop.candidates.length, 5);
		const calls = readFileSync(join(work, "calls"), "utf8")
			.trim()
			.split("\n")
			.map((l) => JSON.parse(l));
		assert.deepEqual(calls[0], ["-m", "pi_embodied_services.rl.describe", "--env", "CartPole-v1"]);
		assert.deepEqual(calls[1].slice(0, 2), ["-m", "pi_embodied_services.rl.isolated"]);
		assert.deepEqual(calls[1].slice(-6), ["--steps", "100", "--timeout", "30", "--hidden", "8"]);
		assert.deepEqual(calls[1].slice(2, 6), [
			"--env",
			"CartPole-v1",
			"--reward",
			join(dir, "round-0", "0", "reward.py"),
		]);
		// Lineage: round 0's rewards have no parent; round 1's has round 0's best (score 30) as its parent.
		const rec = (id: string) => readArtifact(store, id);
		const [c0, c1, , c3] = loop.candidates;
		assert.deepEqual(rec(c0.records?.reward as string).parents, []);
		assert.deepEqual(rec(c1.records?.reward as string).parents, []);
		assert.deepEqual(rec(c3.records?.reward as string).parents, [c1.records?.reward]);
		assert.deepEqual(rec(c3.records?.checkpoint as string).parents, [c3.records?.reward]);
		assert.equal(readFileSync(join(dir, "round-1", "1", "reward.py"), "utf8"), files["r1-1.py"]);
		assert.equal(c3.train, join("round-1", "1", "train"));
		assert.match(loopText(loop), /5 candidates over 3 rounds \(3 trained, 1 refused, 1 failed\)/);
		// A loop never overwrites another's.
		const again = run([dir, "--env", "CartPole-v1", "--task", "x", "--proposals", props, "--python", python]);
		assert.equal(again.status, 1);
		assert.match(again.stderr, /loop\.json already exists/);
	} finally {
		rmSync(work, { recursive: true, force: true });
	}
});

test("reward-loop.mjs: a model proposes through pi without tools; round two sees the best program and the refusals", () => {
	const work = mkdtempSync(join(tmpdir(), "reward-loop-"));
	try {
		const { python, pi } = standIns(work);
		const replies = [
			`Upright is good.\n\`\`\`python\n${prog("# score=7")}\`\`\``,
			"I cannot write one.",
			`\`\`\`python\n${prog("# score=12")}\`\`\``,
		];
		for (const [i, t] of replies.entries()) writeFileSync(join(work, "replies", `${i}.md`), t);
		const dir = join(work, "loop");
		const r = run(
			[dir, "--env", "CartPole-v1", "--task", "Balance the pole.", "--model", "selfhost/qwen", "--thinking", "low",
				"--rounds", "2", "--samples", "2", "--python", python, "--text"],
			{ PI_EMBODIED_PI: pi },
		); // biome-ignore format: one call
		// Round 1 asks for two programs; only one reply is left: the stand-in fails on the missing file.
		assert.equal(r.status, 1);
		assert.match(r.stderr, /the proposer exited 1/);
		const loop: Loop = JSON.parse(readFileSync(join(dir, "loop.json"), "utf8"));
		assert.deepEqual(loop.proposer, { kind: "model", model: "selfhost/qwen" });
		assert.deepEqual(
			loop.candidates.map((c) => [c.round, c.status, c.score]),
			[[0, "trained", 7], [0, "refused", null], [1, "trained", 12]],
		); // biome-ignore format: a table
		assert.equal(loop.candidates[1].error, "the reply holds no fenced Python block that defines reward");
		const asked = (n: number) =>
			JSON.parse(readFileSync(join(work, "replies", `asked${n}.json`), "utf8")) as string[];
		const a0 = asked(0);
		assert.deepEqual(a0.slice(0, 9), ["-p", "--no-session", "--no-tools", "--no-extensions", "--no-skills",
			"--no-context-files", "--model", "selfhost/qwen", "--system-prompt"]); // biome-ignore format: one list
		assert.equal(a0[9], SYSTEM_PROMPT);
		assert.deepEqual(a0.slice(10, 12), ["--thinking", "low"]);
		assert.match(a0[12], /Write a reward function for this task\.$/);
		const a2 = asked(2)[12];
		assert.match(
			a2,
			/The best reward function so far:\n```python\ndef reward\(obs, action, next_obs, info\):\n {4}return 1\.0 {2}# score=7\n```/,
		);
		assert.match(a2, /mean task return 7 \(min 7\)/);
		assert.match(a2, /could not be trained, and why:\n- the reply holds no fenced Python block that defines reward$/);
		assert.equal(readFileSync(join(dir, "round-1", "0", "prompt.md"), "utf8"), `${a2}\n`);
		assert.equal(readFileSync(join(dir, "round-0", "1", "reply.md"), "utf8"), "I cannot write one.");
		assert.ok(!existsSync(join(dir, "round-0", "1", "reward.py")));
	} finally {
		rmSync(work, { recursive: true, force: true });
	}
});

test("reward-loop.mjs: a host that cannot isolate the program stops the loop; usage errors name what is wrong", () => {
	const work = mkdtempSync(join(tmpdir(), "reward-loop-"));
	try {
		const { python, pi } = standIns(work);
		const props = join(work, "props");
		mkdirSync(props);
		writeFileSync(join(props, "r0-0.py"), prog("# unisolated"));
		writeFileSync(join(props, "r0-1.py"), prog("# score=5"));
		const base = ["--env", "CartPole-v1", "--task", "t", "--python", python];
		const stopped = run([join(work, "a"), ...base, "--proposals", props]);
		assert.equal(stopped.status, 1);
		assert.equal(stopped.stderr.split("\n").at(-2), "reward-loop: a program from a model is refused: no sandbox uid");
		assert.ok(
			!readFileSync(join(work, "calls"), "utf8").includes(join("round-0", "1")),
			"nothing after the refusal ran",
		);
		const refused = (args: string[], why: RegExp, env: Record<string, string> = {}) => {
			const r = run(args, env);
			assert.equal(r.status, 1, args.join(" "));
			assert.match(r.stderr, why);
		};
		refused([join(work, "b"), "--env", "CartPole-v1", "--proposals", props], /^reward-loop: usage:/);
		refused([join(work, "b"), ...base], /name one proposer/);
		refused([join(work, "b"), ...base, "--model", "m", "--proposals", props], /name one proposer/);
		refused([join(work, "b"), ...base, "--proposals", props, "--thinking", "low"], /--thinking is the model's/);
		refused(
			[join(work, "b"), ...base, "--proposals", props, "--rounds", "0"],
			/--rounds must be a whole number >= 1, not 0/,
		);
		refused([join(work, "b"), ...base, "--proposals", props, "--steps", "1e3"], /--steps must be a whole number/);
		refused([join(work, "b"), ...base, "--proposals", props, "--timeout=0"], /--timeout must be > 0/);
		refused(
			[join(work, "b"), ...base, "--proposals", props, "--fitness", "speed"],
			/--fitness is success_rate or mean_task_return/,
		);
		refused([join(work, "b"), ...base, "--proposals", props, "--set", "lr"], /--set lr: expected <name>=<value>/);
		refused([join(work, "b"), ...base, "--proposals", props], /NameNotFound: no such environment/, { NO_ENV: "1" });
		refused([join(work, "b"), ...base, "--model", "m"], /the proposer exited 2: no such model/, {
			PI_EMBODIED_PI: pi,
			PI_FAIL: "1",
		});
		refused([join(work, "b"), ...base, "--model", "m"], /nowhere: .*ENOENT/, {
			PI_EMBODIED_PI: join(work, "nowhere"),
		});
		assert.deepEqual(readdirSync(join(work, "b")).sort(), ["round-0"]);
	} finally {
		rmSync(work, { recursive: true, force: true });
	}
});

test("reward-loop.mjs: --kwargs is checked first, then given to the description and to every training as it was written", () => {
	const work = mkdtempSync(join(tmpdir(), "reward-loop-"));
	try {
		const { python } = standIns(work);
		const props = join(work, "props");
		mkdirSync(props);
		writeFileSync(join(props, "r0-0.py"), prog("# score=10"));
		writeFileSync(join(props, "r0-1.py"), prog("# score=30"));
		const text = '{ "g": 5e-1, "scene": "./scenes/a.xml" }';
		const dir = join(work, "loop");
		const base = ["--env", "CartPole-v1", "--task", "t", "--proposals", props, "--python", python];
		const r = run([
			dir,
			...base,
			"--rounds",
			"1",
			"--samples",
			"2",
			"--import",
			"m",
			"--steps",
			"100",
			"--kwargs",
			text,
		]);
		assert.equal(r.status, 0, r.stderr);
		const loop: Loop = JSON.parse(r.stdout);
		// The account keeps them as given; which were files is each training's to say (its train.json).
		assert.deepEqual(loop.kwargs, { g: 0.5, scene: "./scenes/a.xml" });
		const calls = readFileSync(join(work, "calls"), "utf8")
			.trim()
			.split("\n")
			.map((l) => JSON.parse(l) as string[]);
		assert.deepEqual(calls[0], ["-m", "pi_embodied_services.rl.describe", "--env", "CartPole-v1", "--import", "m", "--kwargs", text]); // biome-ignore format: one list
		assert.equal(calls.length, 3);
		for (const c of calls.slice(1))
			assert.deepEqual(c.slice(8), ["--import", "m", "--kwargs", text, "--steps", "100"], c.join(" "));
		// Without the flag no job is given one, and the account says there were none.
		const plain = run([join(work, "plain"), ...base, "--rounds", "1", "--samples", "1"]);
		assert.equal(plain.status, 0, plain.stderr);
		assert.deepEqual(JSON.parse(plain.stdout).kwargs, {});
		assert.ok(!readFileSync(join(work, "calls"), "utf8").split("\n").slice(3).join("\n").includes("--kwargs"));
		// Malformed: refused before the environment is described or anything is written.
		rmSync(join(work, "calls"));
		for (const [bad, why] of [
			["{g: 1}", /^reward-loop: --kwargs is not JSON: /],
			['["g"]', /^reward-loop: --kwargs must be a JSON object of keyword arguments, not \["g"\]\n$/],
			['{"n": 9007199254740993}', /^reward-loop: --kwargs: 9007199254740993 is a whole number past/],
		] as [string, RegExp][]) {
			const refused = run([join(work, "bad"), ...base, "--kwargs", bad]);
			assert.deepEqual([refused.status, refused.stdout], [1, ""], bad);
			assert.match(refused.stderr, why);
		}
		assert.ok(!existsSync(join(work, "calls")) && !existsSync(join(work, "bad")));
	} finally {
		rmSync(work, { recursive: true, force: true });
	}
});

test("reward-loop.mjs --checker: every training is judged by it over --horizon steps, and the account names it; without it nothing changes", () => {
	const work = mkdtempSync(join(tmpdir(), "reward-loop-"));
	try {
		const { python } = standIns(work);
		const props = join(work, "props");
		mkdirSync(props);
		writeFileSync(join(props, "r0-0.py"), prog("# score=10"));
		writeFileSync(join(props, "r0-1.py"), prog("# score=30"));
		const check = join(work, "check.py");
		const source = "def check(observations, actions, infos):\n    return len(actions) >= 5\n";
		writeFileSync(check, source);
		const digest = createHash("sha256").update(source).digest("hex");
		const base = ["--env", "CartPole-v1", "--task", "t", "--proposals", props, "--python", python, "--rounds", "1", "--samples", "2"]; // biome-ignore format: one list
		const calls = () =>
			readFileSync(join(work, "calls"), "utf8")
				.trim()
				.split("\n")
				.map((l) => JSON.parse(l) as string[]);
		const dir = join(work, "loop");
		const r = run([dir, ...base, "--checker", check, "--horizon", "200", "--steps", "100", "--set", "hidden=8"]);
		assert.equal(r.status, 0, r.stderr);
		const loop: Loop = JSON.parse(r.stdout);
		assert.deepEqual(loop.checker, { file: check, sha256: digest, horizon: 200 });
		assert.deepEqual(loop.candidates.map((c) => [c.status, c.score, c.checker_rate]), [["trained", 10, 0.5], ["trained", 30, 0.5]]); // biome-ignore format: a table
		// The ranking is --fitness's, as without a checker.
		assert.equal(loop.best?.score, 30);
		assert.match(r.stderr, /round 0 candidate 1: trained, mean task return 30, the checker passes 50%\n/);
		// The checker is checked once, by the job's own --check, before the environment is described.
		assert.deepEqual(calls().slice(0, 2).map((c) => c.slice(0, 5)), [
			["-m", "pi_embodied_services.rl.isolated", "--check", "--checker", check],
			["-m", "pi_embodied_services.rl.describe", "--env", "CartPole-v1"],
		]); // biome-ignore format: a table
		assert.equal(calls().filter((c) => c.includes("--check")).length, 1);
		for (const c of calls().slice(2))
			assert.deepEqual(c.slice(6), ["--out", c[7], "--steps", "100", "--checker", check, "--horizon", "200", "--hidden", "8"]); // biome-ignore format: one list
		const account = JSON.parse(readFileSync(join(dir, "round-0", "0", "train", "train.json"), "utf8"));
		assert.deepEqual([account.checker.sha256, account.checker.horizon], [digest, 200]);
		// No horizon given: none is passed on (the job's default), and the account says so.
		rmSync(join(work, "calls"));
		const free = run([join(work, "free"), ...base, "--checker", check]);
		assert.equal(free.status, 0, free.stderr);
		assert.deepEqual(JSON.parse(free.stdout).checker, { file: check, sha256: digest, horizon: null });
		assert.deepEqual(calls()[2].slice(8), ["--checker", check]);
		// Without the flag: no job is given one, and the account has neither field.
		rmSync(join(work, "calls"));
		const plain = run([join(work, "plain"), ...base]);
		assert.equal(plain.status, 0, plain.stderr);
		const before: Loop = JSON.parse(plain.stdout);
		assert.ok(!("checker" in before) && before.candidates.every((c) => !("checker_rate" in c)));
		assert.doesNotMatch(plain.stderr, /the checker/);
		assert.ok(!/--check/.test(readFileSync(join(work, "calls"), "utf8")));
		// A job whose account holds no judgement by this checker stops the loop: nothing says it was judged.
		for (const [mark, name] of [["# unjudged", "u"], ["# misjudged", "m"]]) {
			writeFileSync(join(props, "r0-0.py"), prog(`# score=10 ${mark}`));
			const stopped = run([join(work, name), ...base, "--checker", check]);
			assert.equal(stopped.status, 1, mark);
			assert.match(stopped.stderr, /^reward-loop: .*train\.json holds no judgement by the checker .*check\.py\n$/m);
			assert.ok(!existsSync(join(work, name, "loop.json")), "no account lists it as trained");
		} // biome-ignore format: one loop
		// Usage: refused before the environment is described or anything is written.
		rmSync(join(work, "calls"));
		writeFileSync(join(work, "nocheck.py"), "def checks(o, a, i):\n    return True\n");
		for (const [more, why] of [
			[["--horizon", "200"], /^reward-loop: --horizon is the checker's: it needs --checker\n$/],
			[["--checker", check, "--horizon", "0"], /^reward-loop: --horizon must be a whole number >= 1, not 0\n$/],
			[["--checker", join(work, "none.py")], /^reward-loop: --checker .*none\.py: no such file\n$/],
			[
				["--checker", join(work, "nocheck.py")],
				/^reward-loop: --checker .*nocheck\.py defines no check\(\.\.\.\)\n$/,
			],
		] as [string[], RegExp][]) {
			const refused = run([join(work, "bad"), ...base, ...more]);
			assert.deepEqual([refused.status, refused.stdout], [1, ""], more.join(" "));
			assert.match(refused.stderr, why);
		}
		assert.ok(!existsSync(join(work, "calls")) && !existsSync(join(work, "bad")));
	} finally {
		rmSync(work, { recursive: true, force: true });
	}
});

test("reward-loop.mjs --checker: a checker the job would refuse stops the loop before it starts", () => {
	const work = mkdtempSync(join(tmpdir(), "reward-loop-"));
	try {
		const { python } = standIns(work);
		const props = join(work, "props");
		mkdirSync(props);
		writeFileSync(join(props, "r0-0.py"), prog("# score=10"));
		const check = join(work, "check.py");
		writeFileSync(check, "import os  # bad\ndef check(observations, actions, infos):\n    return True\n");
		const dir = join(work, "loop");
		const r = run([dir, "--env", "CartPole-v1", "--task", "t", "--proposals", props, "--python", python, "--checker", check]); // biome-ignore format: one line
		assert.deepEqual([r.status, r.stdout], [1, ""]);
		assert.equal(
			r.stderr,
			`reward-loop: --checker ${check}: the checker imports 'os' (line 1): it may import math and numpy only\n`,
		);
		// The one call made is the check: the environment was not described, no job ran, nothing was written.
		assert.deepEqual(
			readFileSync(join(work, "calls"), "utf8").trim().split("\n").map((l) => JSON.parse(l)),
			[["-m", "pi_embodied_services.rl.isolated", "--check", "--checker", check]],
		); // biome-ignore format: one list
		assert.ok(!existsSync(dir));
		// A check that could not run at all is the host's fault, not the checker's: it is not blamed on the file.
		writeFileSync(check, "# nohost\ndef check(observations, actions, infos):\n    return True\n");
		const host = run([dir, "--env", "CartPole-v1", "--task", "t", "--proposals", props, "--python", python, "--checker", check]); // biome-ignore format: one line
		assert.equal(host.status, 1);
		assert.match(
			host.stderr,
			/^reward-loop: the check of --checker could not run \(rl\.isolated --check exited 1\): .*numpy/,
		);
		assert.doesNotMatch(host.stderr, /--checker .*check\.py:/);
		assert.ok(!existsSync(dir));
	} finally {
		rmSync(work, { recursive: true, force: true });
	}
});

test("reward-loop.mjs --checker: a job that fails on the checker stops the loop; the candidate is not refused and no prompt holds the reason", () => {
	const work = mkdtempSync(join(tmpdir(), "reward-loop-"));
	try {
		const { python, pi } = standIns(work);
		const check = join(work, "check.py");
		writeFileSync(check, "def check(observations, actions, infos):\n    return True\n");
		const reply = (body: string) => `\`\`\`python\n${prog(body)}\`\`\`\n`;
		// Two sentences the job ends on: one a refused program's shares ("imports '"), one a failed training's would be.
		for (const [mark, why] of [
			["# crashes", "the checker exited 1: ImportError: the checker imports 'os'"],
			["# stalls", "the checker did not finish within 30 s"],
		]) {
			rmSync(join(work, "replies"), { recursive: true });
			mkdirSync(join(work, "replies"));
			// Round 0: one trained, then the one the checker fails on; later replies must never be asked for.
			for (const [n, body] of ["# score=10", `# score=20 ${mark}`, "# score=30", "# score=40"].entries())
				writeFileSync(join(work, "replies", `${n}.md`), reply(body));
			const dir = join(work, `loop${mark.slice(2)}`);
			const r = run([dir, "--env", "CartPole-v1", "--task", "t", "--model", "p/m", "--pi", pi, "--python", python,
				"--rounds", "2", "--samples", "2", "--checker", check]); // biome-ignore format: one call
			assert.deepEqual([r.status, r.stdout], [1, ""], r.stderr);
			assert.equal(
				r.stderr.split("\n").at(-2),
				`reward-loop: --checker ${check}: ${why} (round 0 candidate 1; its program is not at fault and is not recorded)`,
			);
			// The account holds the candidate that trained and nothing of the other: not refused, not failed.
			const loop: Loop = JSON.parse(readFileSync(join(dir, "loop.json"), "utf8"));
			assert.deepEqual(loop.candidates.map((c) => [c.round, c.index, c.status, c.error]), [[0, 0, "trained", null]]); // biome-ignore format: a table
			// The loop stopped there: two proposals were asked for, no round 1, and no prompt names the checker's error.
			assert.equal(readdirSync(join(work, "replies")).filter((f) => f.startsWith("asked")).length, 2);
			assert.ok(!existsSync(join(dir, "round-1")));
			for (const k of ["0", "1"])
				assert.doesNotMatch(readFileSync(join(dir, "round-0", k, "prompt.md"), "utf8"), /checker/);
		}
		// Without --checker the status is no checker's: the job's failure is the candidate's, as it was.
		rmSync(join(work, "replies"), { recursive: true });
		mkdirSync(join(work, "replies"));
		for (const [n, body] of ["# score=10", "# fail"].entries())
			writeFileSync(join(work, "replies", `${n}.md`), reply(body));
		const plain = run([join(work, "plain"), "--env", "CartPole-v1", "--task", "t", "--model", "p/m", "--pi", pi,
			"--python", python, "--rounds", "1", "--samples", "2"]); // biome-ignore format: one call
		assert.equal(plain.status, 0, plain.stderr);
		assert.deepEqual(
			JSON.parse(plain.stdout).candidates.map((c: Candidate) => c.status),
			["trained", "failed"],
		);
	} finally {
		rmSync(work, { recursive: true, force: true });
	}
});

// --- --keep: the loop's elites (mem/archive)

/** The account and the prompts the loop wrote before it had --keep (captured from that code with these stand-ins). */
const BEFORE = {
	account: readFileSync(new URL("./fixtures/reward-loop-account.json", import.meta.url), "utf8"),
	prompts: JSON.parse(
		readFileSync(new URL("./fixtures/reward-loop-prompts.json", import.meta.url), "utf8"),
	) as string[],
};
/** Three rounds of three from files: two programs tie in round 0, one is refused, one fails, round 2 ends early. */
const SCORES: Record<string, string> = {
	"r0-0.py": "# score=10",
	"r0-1.py": "# score=30",
	"r0-2.py": "# score=30 again",
	"r1-0.py": "# refuse",
	"r1-1.py": "# score=50",
	"r1-2.py": "# score=20",
	"r2-0.py": "# fail",
	"r2-1.py": "# score=40",
};
function fromFiles(work: string, name: string, python: string, more: string[]) {
	const props = join(work, "props");
	if (!existsSync(props)) {
		mkdirSync(props);
		for (const [f, s] of Object.entries(SCORES)) writeFileSync(join(props, f), prog(s));
	}
	const [dir, store] = [join(work, name), join(work, `${name}-store`)];
	const r = run(
		[dir, "--env", "CartPole-v1", "--task", "Balance the pole.", "--proposals", props, "--rounds", "3", "--samples", "3",
			"--python", python, "--store", store, ...more],
	); // biome-ignore format: one call
	assert.equal(r.status, 0, r.stderr);
	return { dir, store, text: readFileSync(join(dir, "loop.json"), "utf8"), stdout: r.stdout, stderr: r.stderr };
}
/** Three rounds of two from a model: 7 and 12, a refusal and 9, then 3 and 1. The prompts of rounds 0, 1 and 2. */
function fromModel(work: string, name: string, python: string, pi: string, more: string[], pad = "") {
	const replies = join(work, "replies");
	for (const f of readdirSync(replies)) rmSync(join(replies, f));
	for (const [i, t] of ["# score=7", "# score=12", "# refuse", "# score=9", "# score=3", "# score=1"].entries())
		writeFileSync(join(replies, `${i}.md`), `\`\`\`python\n${prog(t + pad)}\`\`\``);
	const dir = join(work, name);
	const r = run(
		[dir, "--env", "CartPole-v1", "--task", "Balance the pole.", "--model", "selfhost/qwen", "--rounds", "3",
			"--samples", "2", "--python", python, ...more],
		{ PI_EMBODIED_PI: pi },
	); // biome-ignore format: one call
	assert.equal(r.status, 0, r.stderr);
	const prompts = [0, 2, 4].map((n) =>
		(JSON.parse(readFileSync(join(replies, `asked${n}.json`), "utf8")) as string[]).at(-1),
	);
	return { dir, prompts, stderr: r.stderr, loop: JSON.parse(readFileSync(join(dir, "loop.json"), "utf8")) as Loop };
}

test("reward-loop.mjs --keep 1: the prompts, the account and the store are what they were before the flag", () => {
	const work = mkdtempSync(join(tmpdir(), "reward-loop-"));
	try {
		const { python, pi } = standIns(work);
		for (const [name, more] of [
			["plain", []],
			["one", ["--keep", "1"]],
		] as [string, string[]][]) {
			// Byte for byte: the account names no keep and no archive, and the store holds no archive record.
			const files = fromFiles(work, name, python, more);
			assert.equal(files.text.replaceAll(work, "<work>"), BEFORE.account, name);
			assert.deepEqual(readdirSync(files.store).sort(), ["checkpoint", "reward"], name);
			assert.deepEqual(fromModel(work, `${name}-model`, python, pi, more).prompts, BEFORE.prompts, name);
			assert.doesNotMatch(loopText(JSON.parse(files.text)), /archive/);
		}
	} finally {
		rmSync(work, { recursive: true, force: true });
	}
});

test("reward-loop.mjs --keep 3: an archive record per round, chained; the candidates, the lineage and the gate's proposal are unchanged", () => {
	const work = mkdtempSync(join(tmpdir(), "reward-loop-"));
	try {
		const { python } = standIns(work);
		const one = fromFiles(work, "one", python, []);
		const kept = fromFiles(work, "kept", python, ["--keep", "3"]);
		const before: Loop = JSON.parse(one.text);
		const loop: Loop = JSON.parse(kept.text);
		assert.deepEqual(JSON.parse(kept.stdout), loop);
		// The account gains keep and archive, where a reader of the older account does not trip on them.
		assert.deepEqual(Object.keys(loop), ["env", "kwargs", "task", "proposer", "rounds", "samples", "fitness", "keep",
			"candidates", "best", "archive"]); // biome-ignore format: one list
		assert.equal(loop.keep, 3);
		// Everything the loop had before is the same: the candidates with their record ids (an id is its body with its
		// parents, so every reward has the parent it had), and the best.
		assert.deepEqual(loop.candidates, before.candidates);
		assert.deepEqual(loop.best, before.best);
		const sha = (f: string) => loop.candidates.find((c) => c.sha256 !== null && files(c) === f)?.sha256 as string;
		const files = (c: Candidate) => `r${c.round}-${c.index}.py`;
		// Round 0: the two that tie at 30 in the order they were proposed, then 10. Round 1: the refused one is not
		// there, 20 does not make it. Round 2 (ended after two proposals): the failed one is not there, 40 displaces the
		// later of the two at 30.
		assert.deepEqual(
			loop.archive?.map((a) => [a.round, a.elites]),
			[
				[0, [sha("r0-1.py"), sha("r0-2.py"), sha("r0-0.py")]],
				[1, [sha("r1-1.py"), sha("r0-1.py"), sha("r0-2.py")]],
				[2, [sha("r1-1.py"), sha("r2-1.py"), sha("r0-1.py")]],
			],
		);
		const records = (loop.archive ?? []).map((a) => readArtifact<Archive>(kept.store, a.record as string));
		assert.deepEqual(readdirSync(join(kept.store, "archive")).sort(), records.map((r) => `${r.id}.json`).sort());
		assert.deepEqual(
			records.map((r) => r.parents),
			[[], [records[0].id], [records[1].id]],
		);
		for (const [i, r] of records.entries()) {
			assert.equal(r.kind, "archive");
			assert.deepEqual(r.produced_by, {
				pipeline: "mem/archive",
				params: { provider: "top_k", search: "infra/reward_loop", keep: 3 },
				run: kept.dir,
			});
			assert.deepEqual(
				{ ...r.body, elites: r.body.elites.map((e) => e.sha256) },
				{
					search: "infra/reward_loop",
					round: i,
					keep: 3,
					ranking: {
						score: "success_rate_else_mean_task_return",
						order: "highest_first",
						ties: "earliest_first",
						distinct: "sha256",
					},
					elites: loop.archive?.[i].elites,
				},
			);
			// Each elite as the account has the candidate: its place, score, evaluation and reward record.
			for (const e of r.body.elites) {
				const c = loop.candidates.find((o) => o.round === e.round && o.index === e.index) as Candidate;
				assert.deepEqual(e, { round: c.round, index: c.index, sha256: c.sha256, score: c.score, evaluation: c.evaluation,
					record: c.records?.reward }); // biome-ignore format: one object
				assert.equal(c.status, "trained");
			}
		}
		assert.deepEqual(
			records[2].body.elites.map((e) => e.score),
			[50, 40, 30],
		);
		// The loop writes each archive from its account, so the two agree: every record holds against loop.json, and
		// archive.mjs --loop reads the account's chain as it reads the store's.
		for (const r of records) assert.equal(elitesError(r.body, loop.candidates), undefined);
		const reader = (args: string[]) =>
			spawnSync(process.execPath, ["--experimental-strip-types", "--no-warnings", ARCHIVE, "--store", kept.store, ...args], { encoding: "utf8" }); // biome-ignore format: one call
		const [alone, checked] = [reader([]), reader(["--loop", kept.dir])];
		assert.deepEqual([checked.status, checked.stderr], [0, ""]);
		assert.equal(checked.stdout, alone.stdout);
		assert.deepEqual(JSON.parse(checked.stdout)[0].map((a: { record: string }) => a.record), records.map((r) => r.id)); // biome-ignore format: one line
		// An account that has an elite as failed: the store's records still read, the account refuses them.
		const failed: Loop = JSON.parse(kept.text);
		Object.assign(failed.candidates[1], { status: "failed", score: null, evaluation: null, error: "why" });
		mkdirSync(join(work, "failed"));
		writeFileSync(join(work, "failed", "loop.json"), JSON.stringify(failed));
		const against = reader(["--loop", join(work, "failed")]);
		assert.deepEqual([against.status, against.stdout], [1, ""]);
		assert.equal(against.stderr, `archive: ${records[0].id}: elite 0 (round 0 candidate 1) was failed: never an elite (the account is ${join(work, "failed", "loop.json")})\n`); // biome-ignore format: one line
		// A loop that kept one program names no archive for the reader to check.
		assert.match(reader(["--loop", one.dir]).stderr, /loop\.json names no archive record: the loop kept one program/);
		assert.match(loopText(loop), /\narchive: the best 3 kept, 3 after round 2\nbest: round 1 candidate 1,/);
		// The archive is no gate decision: the loop proposes nothing (no revision, no report), and the store's rewards
		// and checkpoints are the ones a loop that kept one program wrote.
		assert.deepEqual(readdirSync(kept.store).sort(), ["archive", "checkpoint", "reward"]);
		for (const kind of ["reward", "checkpoint"])
			assert.deepEqual(readdirSync(join(kept.store, kind)).sort(), readdirSync(join(one.store, kind)).sort());
		// So the revision an operator proposes for the best reward is the same revision in both stores.
		const proposal = {
			kind: "reward",
			parent: loop.candidates[1].records?.reward as string,
			candidate: loop.candidates[4].records?.reward as string,
			gate: { type: "parent_vs_candidate", episodes: 20, threshold: 0 },
		};
		const [a, b] = [one.store, kept.store].map((s) => propose(s, proposal, { now: "2026-01-01T00:00:00.000Z" }));
		assert.deepEqual(a, b);
		assert.equal(b.candidate, readArtifact(kept.store, loop.candidates[4].records?.reward as string).id);
		// And an archive record is nothing a revision can name.
		assert.throws(
			() => propose(kept.store, { ...proposal, candidate: records[2].id }),
			/is not a record of reward, which a reward revision changes/,
		);
	} finally {
		rmSync(work, { recursive: true, force: true });
	}
});

test("reward-loop.mjs --keep: later prompts carry the elites best first, as many as there are; no store, no record", () => {
	const work = mkdtempSync(join(tmpdir(), "reward-loop-"));
	try {
		const { python, pi } = standIns(work);
		const block = (s: number) =>
			`\`\`\`python\n${prog(`# score=${s}`).trimEnd()}\n\`\`\`\n\nEvaluation of the final policy over 2 episodes: mean task return ${s} (min ${s}), mean episode length ${s}.\nDuring training (steps: mean reward under your program / mean task return, over the last finished episodes):\n  100: 1 / ${s}`;
		const closing =
			"Write a reward function that improves on all of them. Compare their training curves: keep the terms that the better ones share, and change the ones that fall short of the task; a term the policy ignores can be rescaled or dropped.";
		const head = BEFORE.prompts[0].replace(/\n\nWrite a reward function for this task\.$/, "");
		const three = fromModel(work, "three", python, pi, ["--keep", "3"]);
		// Round 0 has nothing to carry; round 1 has two trained programs, fewer than k; round 2 has three, and the
		// refusal's reason as before.
		assert.equal(three.prompts[0], BEFORE.prompts[0]);
		assert.equal(
			three.prompts[1],
			`${head}\n\nThe 2 best reward functions so far, the best first:\n\nReward function 1:\n${block(12)}\n\nReward function 2:\n${block(7)}\n\n${closing}`,
		);
		assert.equal(
			three.prompts[2],
			`${head}\n\nThe 3 best reward functions so far, the best first:\n\nReward function 1:\n${block(12)}\n\nReward function 2:\n${block(9)}\n\nReward function 3:\n${block(7)}\n\n${closing}\n\nPrograms of earlier rounds that could not be trained, and why:\n- the reward program imports 'os' (line 1): it may import math and numpy only`,
		);
		assert.equal(readFileSync(join(three.dir, "round-2", "0", "prompt.md"), "utf8"), `${three.prompts[2]}\n`);
		// Without a store the account still names the elites, and no record.
		assert.deepEqual(
			three.loop.archive?.map((a) => [a.round, a.elites.length, a.record]),
			[[0, 2, null], [1, 3, null], [2, 3, null]],
		); // biome-ignore format: a table
		// k = 2 drops the third.
		const two = fromModel(work, "two", python, pi, ["--keep", "2"]);
		assert.equal(
			two.prompts[2],
			`${head}\n\nThe 2 best reward functions so far, the best first:\n\nReward function 1:\n${block(12)}\n\nReward function 2:\n${block(9)}\n\n${closing}\n\nPrograms of earlier rounds that could not be trained, and why:\n- the reward program imports 'os' (line 1): it may import math and numpy only`,
		);
		assert.deepEqual(two.loop.archive?.at(-1)?.elites, three.loop.archive?.at(-1)?.elites.slice(0, 2));
		assert.doesNotMatch(two.stderr, /the prompt carries/);
		// Three programs too long to go into one prompt together: round 2's carries the best two and the loop says
		// so, while the account still names every elite.
		const long = fromModel(work, "long", python, pi, ["--keep", "3"], ` ${"x".repeat(40_000)}`);
		assert.match(long.prompts[1] as string, /^Reward function 2:\n```python\n.*\n.*# score=7 x+\n```\n\nEvaluation/m);
		assert.match(long.prompts[2] as string, /^Reward function 2:\n```python\n.*\n.*# score=9 x+\n```\n\nEvaluation/m);
		assert.doesNotMatch(long.prompts[2] as string, /Reward function 3:|# score=7 /);
		assert.deepEqual(
			long.stderr.split("\n").filter((l) => l.includes("the prompt carries")),
			["round 2: the prompt carries the best 2 of 3 elites (the others' programs do not fit it)"],
		);
		assert.deepEqual(long.loop.archive?.map((a) => a.elites.length), [2, 3, 3]); // biome-ignore format: one line
	} finally {
		rmSync(work, { recursive: true, force: true });
	}
});

test("reward-loop.mjs --keep: elites that do not fit a prompt are named only when a prompt is sent", () => {
	const work = mkdtempSync(join(tmpdir(), "reward-loop-"));
	try {
		const { python, pi } = standIns(work);
		const pad = ` ${"x".repeat(40_000)}`;
		// From a model: round 2 has three elites of 40 kB, and its prompt carries two.
		const model = fromModel(work, "model", python, pi, ["--keep", "3"], pad);
		assert.equal(model.stderr.split("\n").filter((l) => l.includes("the prompt carries")).length, 1);
		// From a folder: the same three elites after round 0, and no prompt is built for anyone, so nothing is said.
		const props = join(work, "long");
		mkdirSync(props);
		for (const [i, s] of [7, 12, 9, 3].entries())
			writeFileSync(join(props, `r${Math.floor(i / 3)}-${i % 3}.py`), prog(`# score=${s}${pad}`));
		const dir = join(work, "files");
		const r = run(
			[dir, "--env", "CartPole-v1", "--task", "Balance the pole.", "--proposals", props, "--rounds", "2", "--samples", "3",
				"--python", python, "--keep", "3"],
		); // biome-ignore format: one call
		assert.equal(r.status, 0, r.stderr);
		const loop: Loop = JSON.parse(r.stdout);
		assert.deepEqual(loop.archive?.map((a) => a.elites.length), [3, 3]); // biome-ignore format: one line
		assert.equal(loop.candidates.length, 4);
		assert.doesNotMatch(r.stderr, /prompt/);
		assert.deepEqual(r.stderr.trimEnd().split("\n").map((l) => l.replace(/, mean task return \d+$/, "")), [
			"round 0 candidate 0: trained",
			"round 0 candidate 1: trained",
			"round 0 candidate 2: trained",
			"round 1 candidate 0: trained",
		]); // biome-ignore format: a table
		assert.ok(!existsSync(join(dir, "round-1", "0", "prompt.md")));
	} finally {
		rmSync(work, { recursive: true, force: true });
	}
});

test("reward-loop.mjs --keep: an archive record names the score it ranks by, for either --fitness", () => {
	const work = mkdtempSync(join(tmpdir(), "reward-loop-"));
	try {
		const { python } = standIns(work);
		const props = join(work, "rated");
		mkdirSync(props);
		// Three programs: the environment reports a success rate for two of them, and none for the third.
		for (const [i, s] of ["# score=10 # success=100", "# score=30 # success=50", "# score=20"].entries())
			writeFileSync(join(props, `r0-${i}.py`), prog(s));
		const archive = (name: string, more: string[]) => {
			const [dir, store] = [join(work, name), join(work, `${name}-store`)];
			const r = run(
				[dir, "--env", "CartPole-v1", "--task", "Balance the pole.", "--proposals", props, "--rounds", "1", "--samples", "3",
					"--python", python, "--store", store, "--keep", "2", ...more],
			); // biome-ignore format: one call
			assert.equal(r.status, 0, r.stderr);
			const loop: Loop = JSON.parse(r.stdout);
			const { body } = readArtifact<Archive>(store, loop.archive?.[0].record as string);
			assert.equal(elitesError(body, loop.candidates), undefined);
			return { ranking: body.ranking, elites: body.elites.map((e) => [e.index, e.score]) };
		};
		// By return, whatever the environment says of success.
		assert.deepEqual(archive("return", ["--fitness", "mean_task_return"]), {
			ranking: { score: "mean_task_return", order: "highest_first", ties: "earliest_first", distinct: "sha256" },
			elites: [[1, 30], [2, 20]],
		}); // biome-ignore format: a table
		// By success rate (the default, named or not): a candidate without one is scored by its return, 20 here against
		// rates of 1 and 0.5, and the rule's name says that the scores may be of either measure.
		for (const [name, more] of [["rate", ["--fitness", "success_rate"]], ["default", []]] as [string, string[]][])
			assert.deepEqual(archive(name, more), {
				ranking: { score: "success_rate_else_mean_task_return", order: "highest_first", ties: "earliest_first", distinct: "sha256" },
				elites: [[2, 20], [0, 1]],
			}); // biome-ignore format: a table
	} finally {
		rmSync(work, { recursive: true, force: true });
	}
});

test("a prompt of one elite is the single best's; several fit a budget of program bytes, the best always", () => {
	const head = describeTask("Balance.", CARTPOLE);
	const a = { source: PROGRAM, feedback: feedback(training(3)) };
	assert.equal(roundPrompt(head, 1, [a], []), roundPrompt(head, 1, a, []));
	assert.equal(roundPrompt(head, 1, [], []), roundPrompt(head, 1, null, []));
	assert.equal(roundPrompt(head, 0, [a, a], []), roundPrompt(head, 0, null, []));
	const big = (n: number) => ({ source: "#".repeat(n), feedback: "" });
	assert.equal(ELITES_BYTES, 96 << 10);
	assert.deepEqual(fitting([big(10), big(20), big(30)], 30).map((e) => e.source.length), [10, 20]); // biome-ignore format: one line
	// The best is shown whatever its size (the loop without --keep shows it too); bytes are counted, not characters.
	assert.deepEqual(fitting([big(50), big(1)], 30).map((e) => e.source.length), [50]); // biome-ignore format: one line
	assert.equal(fitting([big(10), { source: "é".repeat(10), feedback: "" }], 29).length, 1);
	assert.equal(fitting([big(10), { source: "é".repeat(10), feedback: "" }], 30).length, 2);
	assert.equal(fitting([big(PROGRAM_BYTES), big(ELITES_BYTES - PROGRAM_BYTES), big(1)]).length, 2);
});

test("reward-loop.mjs --keep takes a whole number from 1 to 8", () => {
	const work = mkdtempSync(join(tmpdir(), "reward-loop-"));
	try {
		const { python } = standIns(work);
		const props = join(work, "props");
		mkdirSync(props);
		writeFileSync(join(props, "r0-0.py"), prog("# score=5"));
		const base = [join(work, "b"), "--env", "CartPole-v1", "--task", "t", "--python", python, "--proposals", props];
		for (const bad of ["0", "9", "1.5", "2e0", "-1", "", "two", "99999999999999999999999"]) {
			const r = run([...base, `--keep=${bad}`]);
			assert.deepEqual([r.status, r.stdout], [1, ""], bad);
			assert.equal(r.stderr, `reward-loop: --keep must be a whole number from 1 to 8, not ${bad}\n`);
		}
		// Refused before the environment is described or anything is written.
		assert.ok(!existsSync(join(work, "calls")) && !existsSync(join(work, "b")));
		const most = run([...base, "--keep", "8", "--rounds", "1", "--samples", "1"]);
		assert.equal(most.status, 0, most.stderr);
		assert.equal(JSON.parse(most.stdout).keep, 8);
		// A round the proposals ended before has no candidate, and no archive: one entry, for round 0.
		const ended = run([join(work, "c"), ...base.slice(1), "--keep", "2", "--rounds", "3", "--samples", "1"]);
		assert.equal(ended.status, 0, ended.stderr);
		assert.deepEqual(
			(JSON.parse(ended.stdout) as Loop).archive?.map((a) => [a.round, a.elites.length, a.record]),
			[[0, 1, null]],
		);
	} finally {
		rmSync(work, { recursive: true, force: true });
	}
});

test("reward-loop.mjs: the environment's own reward is trained first, every prompt says what it reached, and the summary compares", () => {
	const work = mkdtempSync(join(tmpdir(), "reward-loop-"));
	try {
		const { python, pi } = standIns(work);
		for (const [i, n] of [7, 12].entries())
			writeFileSync(join(work, "replies", `${i}.md`), `\`\`\`python\n${prog(`# score=${n}`)}\`\`\``);
		const dir = join(work, "loop");
		const base = ["--env", "CartPole-v1", "--task", "Balance the pole.", "--rounds", "2", "--samples", "1",
			"--python", python]; // biome-ignore format: one list
		const store = join(work, "store");
		const r = runOwn([dir, ...base, "--model", "m", "--store", store, "--text"], { PI_EMBODIED_PI: pi });
		assert.equal(r.status, 0, r.stderr);
		const loop: Loop = JSON.parse(readFileSync(join(dir, "loop.json"), "utf8"));
		assert.equal(loop.baseline?.score, 20);
		assert.equal(loop.baseline?.train, join("baseline", "train"));
		assert.equal(loop.baseline?.sha256, sha256(OWN_REWARD));
		assert.deepEqual(
			loop.candidates.map((c) => c.score),
			[7, 12],
		); // no candidate
		assert.equal(loop.best?.score, 12);
		for (const n of [0, 1]) {
			const prompt = readFileSync(join(dir, `round-${n}`, "0", "prompt.md"), "utf8");
			assert.match(
				prompt,
				/own reward, info\['task_reward'\] returned as it is, trained in the same way:\n.*20 \(min 20\)/,
			);
		}
		assert.match(r.stdout, /own reward: mean task return 20\n/);
		assert.match(r.stdout, /\nno program scored higher than the environment's own reward\n/);
		assert.equal(readFileSync(join(work, "calls"), "utf8").match(/rl\.isolated/g)?.length, 3);

		// An own reward that cannot be trained is said, is in no prompt, and does not stop the loop.
		const props = join(work, "props");
		mkdirSync(props);
		writeFileSync(join(props, "r0-0.py"), prog("# score=30"));
		const failed = runOwn([join(work, "f"), ...base, "--proposals", props], { OWN_FAILS: "1" });
		assert.equal(failed.status, 0, failed.stderr);
		const f: Loop = JSON.parse(failed.stdout);
		assert.equal(f.baseline?.error, "training did not finish within 30 s");
		assert.equal(f.baseline?.score, null);
		assert.match(loopText(f), /own reward: not trained: training did not finish/);
		assert.doesNotMatch(loopText(f), /scored higher/);
	} finally {
		rmSync(work, { recursive: true, force: true });
	}
});

test("reward-loop.mjs --confirm: the best and the environment's own reward are trained again on the seeds after the loop's", () => {
	const work = mkdtempSync(join(tmpdir(), "reward-loop-"));
	try {
		const { python } = standIns(work);
		const props = join(work, "props");
		mkdirSync(props);
		writeFileSync(join(props, "r0-0.py"), prog("# score=50 # lucky"));
		const base = ["--env", "CartPole-v1", "--task", "t", "--proposals", props, "--rounds", "1", "--samples", "1",
			"--steps", "100", "--python", python]; // biome-ignore format: one list
		const r = runOwn([join(work, "a"), ...base, "--confirm", "2"]);
		assert.equal(r.status, 0, r.stderr);
		const loop: Loop = JSON.parse(r.stdout);
		assert.deepEqual(loop.confirm, { seeds: [1, 2], best: [10, 10], own: [21, 22] });
		assert.equal(loop.best?.score, 50); // what the loop chose it by stays
		assert.match(loopText(loop), /the best scored higher than the environment's own reward, on one seed each/);
		assert.match(loopText(loop), /new seeds 1, 2: mean 10 \(10, 10\) for the best, 21\.5 \(21, 22\) for the/);
		const calls = readFileSync(join(work, "calls"), "utf8")
			.trim()
			.split("\n")
			.map((l) => JSON.parse(l) as string[]);
		assert.equal(calls.length, 1 + 2 + 4);
		for (const c of calls.slice(3)) assert.equal(c[c.indexOf("--steps") + 1], "100");

		// From the loop's own --seed, and without the baseline; a training that fails is null.
		const s = runOwn([join(work, "b"), ...base, "--seed", "6", "--no-baseline", "--confirm", "1"], {
			OWN_FAILS: "1",
		});
		assert.equal(s.status, 0, s.stderr);
		const b: Loop = JSON.parse(s.stdout);
		assert.equal(b.baseline, undefined);
		assert.deepEqual(b.confirm, { seeds: [7], best: [10], own: [null] });
		assert.match(loopText(b), /mean 10 \(10\) for the best, not trained for the environment's own reward/);
		for (const n of ["0", "21"]) {
			const bad = runOwn([join(work, "c"), ...base, "--confirm", n]);
			assert.equal(bad.status, 1);
			assert.match(bad.stderr, /--confirm must be/);
		}
	} finally {
		rmSync(work, { recursive: true, force: true });
	}
});

// --- the options: terms, source, rank, corrections, archive

const fenced = (body: string) => `\`\`\`python\n${prog(body)}\`\`\``;
const ENV = ["--env", "CartPole-v1", "--task", "t"];

test("without an option the prompts and the account have nothing of them", () => {
	assert.equal(systemPrompt(), SYSTEM_PROMPT);
	assert.equal(systemPrompt({}), SYSTEM_PROMPT);
	const plain = feedback(training(3));
	assert.doesNotMatch(plain, /term/);
	assert.equal(feedback(training(3), 10, true), plain, "no checker judged it");
	const work = mkdtempSync(join(tmpdir(), "reward-loop-"));
	try {
		const { python, pi } = standIns(work);
		writeFileSync(join(work, "replies", "0.md"), fenced("# score=7 # terms"));
		const r = run([join(work, "l"), ...ENV, "--model", "m", "--rounds", "1", "--samples", "1", "--python", python], {
			PI_EMBODIED_PI: pi,
		});
		assert.equal(r.status, 0, r.stderr);
		const loop = JSON.parse(r.stdout);
		assert.deepEqual(Object.keys(loop), ["env", "kwargs", "task", "proposer", "rounds", "samples", "fitness", "candidates", "best"]); // biome-ignore format: one list
		assert.deepEqual(Object.keys(loop.candidates[0]), ["round", "index", "status", "sha256", "error", "score", "evaluation", "train", "records"]); // biome-ignore format: one list
		assert.ok(!readFileSync(join(work, "calls"), "utf8").includes("--source"));
	} finally {
		rmSync(work, { recursive: true, force: true });
	}
});

test("a term's values, their range and how to read them are in the feedback of a program that returned any", () => {
	const t = training(3);
	const point = (steps: number, terms?: Record<string, number>) => ({
		steps,
		episodes: 1,
		mean_return: 1,
		mean_task_return: 2,
		...(terms ? { terms } : {}),
	});
	const text = feedback({ ...t, curve: [point(1), point(2, { near: 1 }), point(3, { near: 4, slow: -0.5 })] });
	assert.match(text, /^ {2}near: \[1, 4\], max 4, mean 2\.5, min 1$/m);
	assert.match(text, /^ {2}slow: \[0, -0\.5\], max 0, mean -0\.25, min -0\.5$/m);
	assert.match(text, /How to read the terms/);
});

test("reward-loop.mjs --terms --source --rank checker: what the proposer is told, and what decides", () => {
	const work = mkdtempSync(join(tmpdir(), "reward-loop-"));
	try {
		const { python, pi } = standIns(work);
		const checker = join(work, "check.py");
		writeFileSync(checker, "def check(observations, actions, infos):\n    return True\n");
		const replies = ["# score=90 # terms", "# score=10 # terms # solves", "# score=50"].map(fenced);
		for (const [i, t] of replies.entries()) writeFileSync(join(work, "replies", `${i}.md`), t);
		const dir = join(work, "l");
		const flags = ["--terms", "--source", "--rank", "checker", "--checker", checker];
		const r = runOwn([dir, ...ENV, ...flags, "--model", "m", "--rounds", "3", "--samples", "1", "--python", python], {
			PI_EMBODIED_PI: pi,
		});
		assert.equal(r.status, 0, r.stderr);
		const loop: Loop = JSON.parse(r.stdout);
		assert.deepEqual(loop.candidates.map((c) => c.score), [0.5, 1, 0.5]); // biome-ignore format: one line
		assert.equal(loop.best?.round, 1, "the checker's rate decides, not the return of 90");
		assert.equal(loop.fitness, "checker_rate");
		assert.equal(loop.baseline?.score, 0.5);
		assert.equal(loop.terms, true);
		assert.equal(loop.source_sha256, createHash("sha256").update("class CartPole:\n    pass").digest("hex"));
		assert.equal(scoreRule("checker_rate"), "checker_rate");
		assert.match(loopText(loop), /ranked by checker rate/);
		const asked = (n: number) => JSON.parse(readFileSync(join(work, "replies", `asked${n}.json`), "utf8")).slice(-2);
		assert.equal(asked(0)[0], systemPrompt({ terms: true, checker: true }));
		assert.ok(asked(0)[0].startsWith(SYSTEM_PROMPT) && asked(0)[0].includes("at most 16"));
		assert.match(asked(0)[1], /without its reward .*\n```python\nclass CartPole:\n {4}pass\n```/);
		assert.match(asked(2)[1], /near: \[5\][\s\S]*The task's checker passes 1 of those evaluation episodes/);
		assert.throws(
			() => score(loop.candidates[0].evaluation as Training["evaluation"], "checker_rate"),
			/without its rate/,
		);
		const no = (args: string[], why: RegExp) => {
			const got = run([join(work, "x"), ...ENV, "--proposals", work, "--python", python, ...args]);
			assert.equal(got.status, 1, args.join(" "));
			assert.match(got.stderr, why);
			assert.ok(!existsSync(join(work, "x")));
		};
		no(["--rank", "checker"], /--rank checker needs --checker/);
		no(["--rank", "success"], /--rank is checker, not success/);
		no(["--rank", "checker", "--checker", checker, "--fitness", "success_rate"], /give one of them/);
		no(["--corrections", "4"], /--corrections must be a whole number from 0 to 3/);
		no(["--archive", "islands", "--keep", "2"], /--archive takes the place of --keep/);
		no(["--archive-set", "size=2"], /--archive-set needs --archive/);
		no(["--archive", "front"], /--archive is islands, softmax or cells/);
	} finally {
		rmSync(work, { recursive: true, force: true });
	}
});

test("reward-loop.mjs --corrections: a sample's program goes back with its fault, and the last one stands", () => {
	const work = mkdtempSync(join(tmpdir(), "reward-loop-"));
	try {
		const { python, pi } = standIns(work);
		const replies = [
			"No.",
			fenced("# refuse"),
			fenced("# score=9"),
			fenced("# fail"),
			fenced("# fail"),
			fenced("# fail"),
		];
		for (const [i, t] of replies.entries()) writeFileSync(join(work, "replies", `${i}.md`), t);
		const dir = join(work, "l");
		const r = run(
			[dir, ...ENV, "--corrections", "2", "--model", "m", "--rounds", "1", "--samples", "2", "--python", python],
			{ PI_EMBODIED_PI: pi },
		);
		assert.equal(r.status, 0, r.stderr);
		const loop: Loop = JSON.parse(r.stdout);
		assert.equal(loop.corrections, 2);
		const [a, b] = loop.candidates;
		assert.deepEqual([a.status, a.score, a.error], ["trained", 9, null]);
		assert.deepEqual(a.corrected, [
			"the reply holds no fenced Python block that defines reward",
			"the reward program imports 'os' (line 1): it may import math and numpy only",
		]);
		assert.equal(a.train, join("round-0", "0", "correction-2", "train"));
		assert.deepEqual([b.status, b.corrected?.length], ["failed", 2]);
		assert.equal(loop.candidates.length, 2, "a correction is no candidate of its own");
		const prompt = readFileSync(join(dir, "round-0", "0", "correction-2", "prompt.md"), "utf8");
		assert.match(prompt, /# refuse[\s\S]*Reason: the reward program imports 'os'/);
		assert.doesNotMatch(prompt, /\nNo\.\n/, "one reply at a time");
		// A reply that does not fit the command's argument is not quoted.
		assert.match(rewardCorrection("p", "x".repeat(130 << 10), "why"), /too long to be shown/);
	} finally {
		rmSync(work, { recursive: true, force: true });
	}
});

test("reward-loop.mjs --archive: parents are drawn, recorded and worked out again from the account", () => {
	const work = mkdtempSync(join(tmpdir(), "reward-loop-"));
	try {
		const { python } = standIns(work);
		const props = join(work, "props");
		mkdirSync(props);
		for (let r = 0; r < 4; r++)
			for (let k = 0; k < 4; k++) writeFileSync(join(props, `r${r}-${k}.py`), prog(`# score=${10 * r + 3 * k + 1}`));
		for (const [i, scheme] of [
			["islands", "--archive-set", "islands=2", "--archive-set", "size=3"],
			["cells:mean_length,min_task_return"],
			["softmax"],
		].entries()) {
			const store = join(work, `store${i}`);
			const dir = join(work, `loop${i}`);
			const r = run([dir, ...ENV, "--proposals", props, "--rounds", "4", "--samples", "4", "--seed", "3", "--python", python, "--store", store, "--archive", ...scheme]); // biome-ignore format: one call
			assert.equal(r.status, 0, r.stderr);
			const loop: Loop = JSON.parse(r.stdout);
			assert.equal(loop.archive?.length, 4);
			assert.equal(loop.keep, undefined);
			for (const c of loop.candidates) {
				if (c.round === 0) assert.equal(c.origin?.operator, "new");
				const parents = readArtifact(store, c.records?.reward as string).parents;
				assert.equal(parents.length, c.origin?.parents.length);
				assert.deepEqual(parents.map((p) => (readArtifact(store, p).body as { sha256: string }).sha256).sort(), [...(c.origin?.parents ?? [])].sort()); // biome-ignore format: one check
			}
			assert.ok(loop.candidates.some((c) => c.round > 0 && c.origin?.parents.length));
			const read = (args: string[] = []) =>
				spawnSync(process.execPath, ["--experimental-strip-types", "--no-warnings", ARCHIVE, "--store", store, "--loop", dir, "--text", ...args], { encoding: "utf8" }); // biome-ignore format: one call
			const ok = read();
			assert.equal(ok.status, 0, ok.stderr);
			assert.match(ok.stdout, new RegExp(`4 rounds, ${scheme[0].split(":")[0]} of at most`));
			// An account whose candidate names other parents than the draw is refused.
			const bent = JSON.parse(readFileSync(join(dir, "loop.json"), "utf8"));
			bent.candidates.at(-1).origin.parents = ["0".repeat(64)];
			writeFileSync(join(dir, "loop.json"), JSON.stringify(bent));
			const no = read();
			assert.equal(no.status, 1);
			assert.match(no.stderr, /round 3 candidate 3 was not proposed from the parents this archive draws/);
		}
	} finally {
		rmSync(work, { recursive: true, force: true });
	}
});
