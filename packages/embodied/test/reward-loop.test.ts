import assert from "node:assert/strict";
import { spawnSync } from "node:child_process";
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
import { readArtifact } from "../src/infra/records.ts";
import {
	bestOf,
	type Candidate,
	describeTask,
	type EnvDescription,
	extractProgram,
	feedback,
	jobReason,
	type Loop,
	loopText,
	PROGRAM_BYTES,
	refusedProgram,
	roundPrompt,
	SYSTEM_PROMPT,
	score,
} from "../src/infra/reward-loop.ts";
import type { Training } from "../src/infra/rl-train.ts";

const SCRIPT = fileURLToPath(new URL("../src/scripts/reward-loop.mjs", import.meta.url));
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
 * `# score=<n>` comment, refuses one with `# refuse`, fails on `# fail`, exits 3 on `# unisolated`, and writes what the
 * job writes. The arguments of every call go to <work>/calls.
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
	console.log(JSON.stringify(${JSON.stringify(CARTPOLE)}));
	process.exit(0);
}
const src = fs.readFileSync(arg("--reward"), "utf8");
if (src.includes("# unisolated")) { console.error("rl.isolated: a program from a model is refused: no sandbox uid"); process.exit(3); }
if (src.includes("# refuse")) { console.error("rl.isolated: the reward program imports 'os' (line 1): it may import math and numpy only"); process.exit(1); }
if (src.includes("# fail")) { console.error("rl.isolated: training exited 1: RewardError: \`reward\` returned str, not a number"); process.exit(1); }
const s = Number(/# score=(\\d+)/.exec(src)[1]);
const out = arg("--out"); fs.mkdirSync(out, { recursive: true });
const sha = (b) => crypto.createHash("sha256").update(b).digest("hex");
fs.writeFileSync(path.join(out, "policy.npz"), "policy " + s);
fs.writeFileSync(path.join(out, "reward.py"), src);
fs.writeFileSync(path.join(out, "train.json"), JSON.stringify({
	env: arg("--env"), imports: [], gymnasium: "1.4.0", spaces: { obs_dim: 4, kind: "discrete", act_dim: 2 },
	reward_sha256: sha(src), trainer: "ppo-numpy", config: { steps: 100 }, seed: 0,
	curve: [{ steps: 100, episodes: 2, mean_return: 1, mean_task_return: s }],
	evaluation: { episodes: 2, mean_task_return: s, min_task_return: s, mean_length: s, success_rate: null },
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

const run = (args: string[], env: Record<string, string> = {}) =>
	spawnSync(process.execPath, ["--experimental-strip-types", "--no-warnings", SCRIPT, ...args], {
		encoding: "utf8",
		env: { ...process.env, PI_EMBODIED_DIRS_RECORDS: "", PI_EMBODIED_RL_PYTHON: "", PI_EMBODIED_PI: "", ...env },
	});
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
