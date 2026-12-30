import assert from "node:assert/strict";
import { spawnSync } from "node:child_process";
import { chmodSync, existsSync, mkdirSync, mkdtempSync, readFileSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import test from "node:test";
import { fileURLToPath } from "node:url";
import {
	checkerRecord,
	chooseSample,
	curriculumPrompt,
	curriculumText,
	extractCurriculum,
	MAX_STAGES,
	SYSTEM_PROMPT,
	stagePrompt,
} from "../src/infra/curriculum.ts";
import { readArtifact } from "../src/infra/records.ts";
import type { EnvDescription } from "../src/infra/reward-loop.ts";

const SCRIPT = fileURLToPath(new URL("../src/scripts/curriculum.mjs", import.meta.url));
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
	info_keys: [],
};
const reward = (tag: string) => `def reward(obs, action, next_obs, info):\n    return 1.0  # ${tag}\n`;
const check = (rates: string) =>
	`def check(observations, actions, infos):\n    return len(actions) > 10  # rates=${rates}\n`;
/** A reply: the stages' instructions, then each stage's reward and checker. */
const reply = (stages: [string, string][]) =>
	[
		"Plan.",
		"```json",
		JSON.stringify({ stages: stages.map(([instruction]) => ({ instruction })) }),
		"```",
		...stages.flatMap(([, rates], i) => ["```python", reward(`s${i}`), "```", "```python", check(rates), "```"]),
	].join("\n");

test("the prompt states the target task and the environment; the system prompt the stages' form", () => {
	const p = curriculumPrompt("Balance for 500 steps.", CARTPOLE);
	assert.match(p, /^Task: Balance for 500 steps\.\n\nEnvironment: CartPole-v1\n/);
	assert.match(
		p,
		/Numbers each step's info reports: none\n\nWrite the stages, then each stage's reward and checker\.$/,
	);
	assert.match(SYSTEM_PROMPT, /the last stage is the target task itself/);
	assert.match(SYSTEM_PROMPT, /reward\(obs, action, next_obs, info\)/);
	assert.match(SYSTEM_PROMPT, /check\(observations, actions, infos\)/);
});

test("a reply is the stages in JSON and, in order, one reward and one checker per stage", () => {
	const got = extractCurriculum(
		reply([
			["Stand up.", "1"],
			["Hold it.", "1"],
		]),
	);
	assert.ok("stages" in got);
	assert.deepEqual(
		got.stages.map((s) => [s.instruction, s.reward, s.checker]),
		[["Stand up.", reward("s0"), check("1")], ["Hold it.", reward("s1"), check("1")]],
	); // biome-ignore format: a table
	const one = reply([["Stand up.", "1"]]);
	const errors: [string, string][] = [
		["no blocks", "the reply holds no fenced JSON block with the stages"],
		["```json\n{\n```", "the reply's JSON block does not parse"],
		['```json\n{"stages": []}\n```', "the reply's JSON block has no stages"],
		['```json\n{"stages": [{"instruction": " "}]}\n```', "stage 0 has no instruction"],
		[one.replace(reward("s0"), "x = 1\n"), "the reply has 0 Python blocks that define reward for 1 stages"],
		[one.replace(check("1"), "y = 2\n"), "the reply has 0 Python blocks that define check for 1 stages"],
		[
			reply(Array.from({ length: MAX_STAGES + 1 }, (_, i) => [`s${i}`, "1"] as [string, string])),
			`the reply proposes ${MAX_STAGES + 1} stages; at most ${MAX_STAGES} are taken`,
		],
	];
	for (const [text, error] of errors) assert.deepEqual(extractCurriculum(text), { error }, text);
	const big = extractCurriculum(one.replace(reward("s0"), `${reward("s0")}${"#".repeat(70_000)}\n`));
	assert.ok("error" in big && /^stage 0's reward program is \d+ bytes; at most 65536 are taken$/.test(big.error));
	const r = checkerRecord(check("1"), "CartPole-v1", "Stand up.", { stage: 0 });
	assert.equal(r.kind, "checker");
	assert.equal(r.produced_by.pipeline, "infra/curriculum");
	assert.equal(r.body.instruction, "Stand up.");
	assert.deepEqual(r.body.signature, ["observations", "actions", "infos"]);
});

/**
 * A stand-in python. rl.describe prints CartPole; rl.isolated writes a training whose checker rate is the next of the
 * checker's `# rates=a,b,...` (one per call with that checker), and fails on a checker marked `# fail`, or exits 3 on one
 * marked `# unisolated`.
 */
function standIns(work: string) {
	const python = join(work, "python");
	writeFileSync(
		python,
		`#!/usr/bin/env node
const fs = require("node:fs"), path = require("node:path"), crypto = require("node:crypto");
const a = process.argv.slice(2);
fs.appendFileSync(${JSON.stringify(join(work, "calls"))}, JSON.stringify(a) + "\\n");
const arg = (n) => (a.includes(n) ? a[a.indexOf(n) + 1] : null);
if (a[1] === "pi_embodied_services.rl.describe") { console.log(JSON.stringify(${JSON.stringify(CARTPOLE)})); process.exit(0); }
const sha = (b) => crypto.createHash("sha256").update(b).digest("hex");
const reward = fs.readFileSync(arg("--reward"), "utf8"), check = fs.readFileSync(arg("--checker"), "utf8");
if (check.includes("# unisolated")) { console.error("rl.isolated: a program from a model is refused: no sandbox uid"); process.exit(3); }
if (check.includes("# fail")) { console.error("rl.isolated: the checker exited 1: RewardError: \`check\` returned int, not True or False"); process.exit(1); }
const seen = path.join(${JSON.stringify(work)}, "seen-" + sha(check));
const n = fs.existsSync(seen) ? Number(fs.readFileSync(seen, "utf8")) : 0;
fs.writeFileSync(seen, String(n + 1));
const rates = /# rates=([\\d.,]+)/.exec(check)[1].split(",").map(Number);
const rate = rates[Math.min(n, rates.length - 1)];
const out = arg("--out"); fs.mkdirSync(out, { recursive: true });
const policy = "policy " + arg("--steps") + " " + (arg("--init") || "fresh");
fs.writeFileSync(path.join(out, "policy.npz"), policy); fs.writeFileSync(path.join(out, "reward.py"), reward);
fs.writeFileSync(path.join(out, "train.json"), JSON.stringify({ env: arg("--env"), imports: [], gymnasium: "1.4.0",
	spaces: { obs_dim: 4, kind: "discrete", act_dim: 2 }, reward_sha256: sha(reward), trainer: "ppo-numpy",
	config: { steps: Number(arg("--steps")), hidden: Number(arg("--hidden") || 64) }, seed: 0, curve: [{ steps: Number(arg("--steps")), episodes: 1, mean_return: 1, mean_task_return: 1 }],
	evaluation: { episodes: 2, mean_task_return: 100 * rate, min_task_return: 0, mean_length: 10, success_rate: null },
	checker: { sha256: sha(check), horizon: 500, verdicts: [rate >= 0.5, rate >= 1], checker_rate: rate },
	init: arg("--init") ? { file: arg("--init"), sha256: "0".repeat(64) } : null,
	policy: { file: "policy.npz", sha256: sha(policy) }, isolation: { uid: null, waiver: "W=1" } }));
console.log(path.join(out, "train.json"));
`,
	);
	chmodSync(python, 0o755);
	const pi = join(work, "pi");
	writeFileSync(
		pi,
		`#!/usr/bin/env node
const fs = require("node:fs");
fs.writeFileSync(${JSON.stringify(join(work, "asked.json"))}, JSON.stringify(process.argv.slice(2)));
process.stdout.write(fs.readFileSync(${JSON.stringify(join(work, "reply.md"))}, "utf8"));
`,
	);
	chmodSync(pi, 0o755);
	return { python, pi };
}

const run = (args: string[], env: Record<string, string> = {}) =>
	spawnSync(process.execPath, ["--experimental-strip-types", "--no-warnings", SCRIPT, ...args], {
		encoding: "utf8",
		env: { ...process.env, PI_EMBODIED_DIRS_RECORDS: "", PI_EMBODIED_RL_PYTHON: "", PI_EMBODIED_PI: "", ...env },
	});
const calls = (work: string) =>
	readFileSync(join(work, "calls"), "utf8")
		.trim()
		.split("\n")
		.map((l) => JSON.parse(l) as string[])
		.filter((c) => c[1] === "pi_embodied_services.rl.isolated");
const opt = (c: string[], name: string) => (c.includes(name) ? c[c.indexOf(name) + 1] : null);

test("curriculum.mjs: each stage starts from the previous policy, a stage below the rate is trained again, the baseline gets the same steps", () => {
	const work = mkdtempSync(join(tmpdir(), "curriculum-"));
	try {
		const { python, pi } = standIns(work);
		// Stage 1 passes on its second attempt; the last stage's checker is also the baseline's (its third call).
		writeFileSync(
			join(work, "reply.md"),
			reply([
				["Stand up.", "0.9"],
				["Hold it.", "0.5,0.8,0.2"],
			]),
		);
		const dir = join(work, "c");
		const store = join(work, "store");
		const r = run(
			[dir, "--env", "CartPole-v1", "--task", "Balance.", "--model", "selfhost/qwen", "--stage-steps", "300",
				"--python", python, "--store", store],
			{ PI_EMBODIED_PI: pi },
		); // biome-ignore format: one call
		assert.equal(r.status, 0, r.stderr);
		const c = JSON.parse(r.stdout);
		assert.deepEqual(JSON.parse(readFileSync(join(dir, "curriculum.json"), "utf8")), c);
		assert.equal(c.outcome, "completed");
		assert.equal(c.passed, 2);
		assert.deepEqual(
			c.attempts.map((a: { stage: number; attempt: number; status: string; checker_rate: number }) => [a.stage, a.attempt, a.status, a.checker_rate]),
			[[0, 0, "passed", 0.9], [1, 0, "not passed", 0.5], [1, 1, "passed", 0.8]],
		); // biome-ignore format: a table
		const jobs = calls(work);
		assert.equal(jobs.length, 4);
		assert.deepEqual(jobs.map((j) => opt(j, "--init")), [null, join(dir, "stage-0/attempt-0/train/policy.npz"),
			join(dir, "stage-1/attempt-0/train/policy.npz"), null]); // biome-ignore format: one list
		assert.deepEqual(
			jobs.map((j) => opt(j, "--steps")),
			["300", "300", "300", "900"],
		);
		assert.equal(
			readFileSync(opt(jobs[3], "--reward") as string, "utf8"),
			reward("s1"),
			"the baseline trains on the last reward",
		);
		assert.deepEqual(c.final, {
			train: "stage-1/attempt-1/train",
			steps: 900,
			checker_rate: 0.8,
			evaluation: c.attempts[2].evaluation,
		});
		assert.equal(c.baseline.checker_rate, 0.2);
		assert.equal(c.baseline.steps, 900);
		const asked = JSON.parse(readFileSync(join(work, "asked.json"), "utf8")) as string[];
		assert.deepEqual(asked.slice(0, 8), ["-p", "--no-session", "--no-tools", "--no-extensions", "--no-skills",
			"--no-context-files", "--model", "selfhost/qwen"]); // biome-ignore format: one list
		assert.match(asked.at(-1) as string, /^Task: Balance\.\n/);
		// Records: each trained stage's checkpoint has its reward and the checkpoint it started from as parents.
		const [a0, a1, a2] = c.attempts.map((a: { records: Record<string, string> }) => a.records);
		assert.deepEqual(readArtifact(store, a0.checkpoint).parents, [a0.reward]);
		assert.deepEqual(readArtifact(store, a1.checkpoint).parents, [a0.checkpoint, a1.reward].sort());
		assert.deepEqual(readArtifact(store, a2.checkpoint).parents, [a1.checkpoint, a2.reward].sort());
		assert.equal((readArtifact(store, a2.checker).body as { instruction: string }).instruction, "Hold it.");
		assert.equal(
			curriculumText(c),
			[
				'CartPole-v1: 2 stages for "Balance."',
				"stage 0 attempt 0: passed, checker 90%, mean task return 90",
				"stage 1 attempt 0: not passed, checker 50%, mean task return 50",
				"stage 1 attempt 1: passed, checker 80%, mean task return 80",
				"completed: all 2 stages passed",
				"curriculum (900 steps): last stage's checker 80%, mean task return 80",
				"baseline from scratch (900 steps): last stage's checker 20%, mean task return 20",
			].join("\n"),
		);
	} finally {
		rmSync(work, { recursive: true, force: true });
	}
});

test("curriculum.mjs: a stage not passed within its attempts stalls the curriculum, whose last policy is judged on the last stage as it is", () => {
	const work = mkdtempSync(join(tmpdir(), "curriculum-"));
	try {
		const { python } = standIns(work);
		const reply1 = join(work, "r.md");
		writeFileSync(
			reply1,
			reply([
				["Stand up.", "0.3,0.4"],
				["Hold it.", "0.1,0.05"],
			]),
		);
		const r = run([join(work, "c"), "--env", "CartPole-v1", "--task", "Balance.", "--proposal", reply1, "--python", python,
			"--stage-steps", "100", "--text"]); // biome-ignore format: one call
		assert.equal(r.status, 0, r.stderr);
		const c = JSON.parse(readFileSync(join(work, "c", "curriculum.json"), "utf8"));
		assert.equal(c.outcome, "stalled");
		assert.equal(c.passed, 0);
		const jobs = calls(work);
		assert.deepEqual(jobs.map((j) => [opt(j, "--steps"), opt(j, "--init")?.slice(work.length + 3) ?? null]), [
			["100", null],
			["100", "stage-0/attempt-0/train/policy.npz"],
			["0", "stage-0/attempt-1/train/policy.npz"],
			["200", null],
		]); // biome-ignore format: a table
		assert.deepEqual([c.final.train, c.final.checker_rate, c.baseline.checker_rate], ["final/train", 0.1, 0.05]);
		assert.match(r.stdout, /\nstalled after 0 of 2 stages\ncurriculum \(200 steps\): last stage's checker 10%/);
	} finally {
		rmSync(work, { recursive: true, force: true });
	}
});

test("curriculum.mjs: a failed stage ends the run, a host that cannot isolate stops it, usage errors name what is wrong", () => {
	const work = mkdtempSync(join(tmpdir(), "curriculum-"));
	try {
		const { python } = standIns(work);
		const file = join(work, "r.md");
		const base = ["--env", "CartPole-v1", "--task", "Balance.", "--proposal", file, "--python", python];
		const second = reply([
			["Stand up.", "1"],
			["Hold it.", "1"],
		]).split(check("1"));
		writeFileSync(
			file,
			`${second[0]}${check("1")}${second[1]}${check("1").replace("rates=1", "rates=1 # fail")}${second[2]}`,
		);
		const failed = run([join(work, "a"), ...base, "--no-baseline"]);
		assert.equal(failed.status, 0, failed.stderr);
		const c = JSON.parse(failed.stdout);
		assert.equal(c.outcome, "failed");
		assert.equal(c.attempts[1].error, "the checker exited 1: RewardError: `check` returned int, not True or False");
		assert.equal(c.final, null, "the last stage's checker fails its judgement too");
		assert.equal(c.baseline, null);
		writeFileSync(file, reply([["Stand up.", "1 # unisolated"]]));
		const stopped = run([join(work, "b"), ...base]);
		assert.equal(stopped.status, 1);
		assert.equal(stopped.stderr.trim(), "curriculum: a program from a model is refused: no sandbox uid");
		const refused = (args: string[], why: RegExp) => {
			const x = run(args);
			assert.equal(x.status, 1, args.join(" "));
			assert.match(x.stderr, why);
		};
		writeFileSync(file, "no curriculum here");
		refused(
			[join(work, "c"), ...base],
			/^curriculum: no curriculum: the reply holds no fenced JSON block with the stages\n$/,
		);
		refused([join(work, "d"), "--proposal", file], /^curriculum: usage:/);
		refused([join(work, "d"), "--env", "E", "--task", "t", "--python", python], /name one proposer/);
		refused([join(work, "d"), ...base, "--thinking", "low"], /--thinking is the model's/);
		refused([join(work, "d"), ...base, "--advance", "2"], /--advance must be a rate in \[0, 1\], not 2/);
		refused([join(work, "d"), ...base, "--attempts", "0"], /--attempts must be a whole number >= 1, not 0/);
		refused([join(work, "d"), ...base, "--set", "steps=5"], /the steps of a stage are --stage-steps/);
		refused([join(work, "d"), ...base, "--timeout=0"], /--timeout must be > 0/);
		refused([join(work, "a"), ...base], /curriculum\.json already exists/);
	} finally {
		rmSync(work, { recursive: true, force: true });
	}
});

test("curriculum.mjs: an operator's target checker judges the final policy as it is and the baseline, instead of the proposer's last checker", () => {
	const work = mkdtempSync(join(tmpdir(), "curriculum-"));
	try {
		const { python } = standIns(work);
		const file = join(work, "r.md");
		writeFileSync(
			file,
			reply([
				["Stand up.", "1"],
				["Hold it.", "1"],
			]),
		);
		const target = join(work, "target.py");
		writeFileSync(target, check("0.4,0.7").replace("> 10", ">= 450"));
		const base = [
			"--env",
			"CartPole-v1",
			"--task",
			"Balance.",
			"--proposal",
			file,
			"--python",
			python,
			"--stage-steps",
			"100",
		];
		const r = run([join(work, "c"), ...base, "--target-checker", target, "--text"]);
		assert.equal(r.status, 0, r.stderr);
		const c = JSON.parse(readFileSync(join(work, "c", "curriculum.json"), "utf8"));
		assert.equal(c.outcome, "completed");
		assert.equal(c.target_checker.file, target);
		const jobs = calls(work);
		assert.deepEqual(jobs.slice(2).map((j) => [opt(j, "--steps"), opt(j, "--init")?.slice(work.length + 3) ?? null]), [
			["0", "stage-1/attempt-0/train/policy.npz"],
			["200", null],
		]); // biome-ignore format: a table
		for (const j of jobs.slice(2)) {
			assert.equal(readFileSync(opt(j, "--checker") as string, "utf8"), readFileSync(target, "utf8"));
			assert.equal(readFileSync(opt(j, "--reward") as string, "utf8"), reward("s1"));
		}
		assert.deepEqual([c.final.train, c.final.checker_rate, c.baseline.checker_rate], ["final/train", 0.4, 0.7]);
		assert.match(
			r.stdout,
			/\ncurriculum \(200 steps\): target checker 40%, mean task return 40\nbaseline from scratch \(200 steps\): target checker 70%/,
		);
		writeFileSync(target, "def judge(x):\n    return True\n");
		const x = run([join(work, "d"), ...base, "--target-checker", target]);
		assert.equal(x.status, 1);
		assert.equal(x.stderr, `curriculum: --target-checker ${target} defines no check(...)\n`);
	} finally {
		rmSync(work, { recursive: true, force: true });
	}
});

test("curriculum.mjs: --kwargs is checked first, then given to the description and to every training, the final judgement's and the baseline's included", () => {
	const work = mkdtempSync(join(tmpdir(), "curriculum-"));
	try {
		const { python, pi } = standIns(work);
		// The first stage is never passed: the curriculum stalls, its last policy is judged on the last stage, and the
		// baseline trains the last stage from scratch. Four trainings in all.
		writeFileSync(
			join(work, "reply.md"),
			reply([
				["Stand up.", "0.1"],
				["Hold it.", "0.9"],
			]),
		);
		const text = '{ "g": 5e-1, "scene": "./scenes/a.xml" }';
		const base = ["--env", "CartPole-v1", "--task", "Balance.", "--python", python, "--stage-steps", "100"];
		const r = run(
			[join(work, "c"), ...base, "--model", "m", "--import", "mod", "--set", "hidden=8", "--kwargs", text],
			{
				PI_EMBODIED_PI: pi,
			},
		);
		assert.equal(r.status, 0, r.stderr);
		const c = JSON.parse(r.stdout);
		assert.deepEqual(c.kwargs, { g: 0.5, scene: "./scenes/a.xml" });
		assert.deepEqual([c.outcome, c.final?.train, c.baseline?.train], ["stalled", "final/train", "baseline/train"]);
		const all = readFileSync(join(work, "calls"), "utf8")
			.trim()
			.split("\n")
			.map((l) => JSON.parse(l) as string[]);
		assert.deepEqual(all[0], ["-m", "pi_embodied_services.rl.describe", "--env", "CartPole-v1", "--import", "mod", "--kwargs", text]); // biome-ignore format: one list
		const jobs = calls(work);
		assert.deepEqual(
			jobs.map((j) => opt(j, "--out")?.split("/").slice(-3).join("/")),
			["stage-0/attempt-0/train", "stage-0/attempt-1/train", "c/final/train", "c/baseline/train"],
		);
		for (const j of jobs) assert.equal(opt(j, "--kwargs"), text, j.join(" "));
		for (const j of jobs) assert.deepEqual(j.slice(j.indexOf("--import"), j.indexOf("--import") + 4), ["--import", "mod", "--kwargs", text]); // biome-ignore format: one line
		const file = join(work, "r.md");
		writeFileSync(file, readFileSync(join(work, "reply.md"), "utf8"));
		const plain = run([join(work, "plain"), ...base, "--proposal", file, "--no-baseline"]);
		assert.equal(plain.status, 0, plain.stderr);
		assert.deepEqual(JSON.parse(plain.stdout).kwargs, {});
		assert.ok(
			calls(work)
				.slice(4)
				.every((j) => !j.includes("--kwargs")),
		);
		rmSync(join(work, "calls"));
		for (const [bad, why] of [
			["{g: 1}", /^curriculum: --kwargs is not JSON: /],
			["true", /^curriculum: --kwargs must be a JSON object of keyword arguments, not true\n$/],
			['{"a b": 1}', /^curriculum: --kwargs: "a b" is not a keyword argument's name/],
		] as [string, RegExp][]) {
			const refused = run([join(work, "bad"), ...base, "--proposal", file, "--kwargs", bad]);
			assert.deepEqual([refused.status, refused.stdout], [1, ""], bad);
			assert.match(refused.stderr, why);
		}
		assert.ok(!existsSync(join(work, "calls")) && !existsSync(join(work, "bad")));
	} finally {
		rmSync(work, { recursive: true, force: true });
	}
});

test("curriculum.mjs --samples --final-steps: a stage's programs start from one policy and its checker chooses", () => {
	const work = mkdtempSync(join(tmpdir(), "curriculum-"));
	try {
		const { python } = standIns(work);
		// Per checker one rate a call: stage 0's three programs, then its second attempt; stage 1's; stage 2's.
		const plan = reply([
			["Stand up.", "0.1,0.6,0.3,0.9"],
			["Hold it.", "0.9,0.9"],
			["Balance.", "0.8,1,0.2"],
		]);
		writeFileSync(join(work, "r.md"), plan);
		const more = join(work, "more");
		mkdirSync(more);
		for (const f of ["s0-1", "s0-2", "s2-1"]) writeFileSync(join(more, `${f}.py`), reward(f));
		const dir = join(work, "c");
		const store = join(work, "store");
		const base = [
			dir,
			"--env",
			"CartPole-v1",
			"--task",
			"Balance.",
			"--proposal",
			join(work, "r.md"),
			"--python",
			python,
		];
		const r = run([
			...base,
			"--store",
			store,
			"--stage-steps",
			"100",
			"--final-steps",
			"500",
			"--samples",
			"3",
			"--stage-proposals",
			more,
		]);
		assert.equal(r.status, 0, r.stderr);
		const c = JSON.parse(r.stdout);
		type A = { stage: number; attempt: number; sample: number; chosen: boolean; status: string; steps: number };
		assert.deepEqual(c.attempts.map((a: A) => [a.stage, a.attempt, a.sample, a.chosen, a.status, a.steps]), [
			[0, 0, 0, false, "not passed", 100],
			[0, 0, 1, true, "not passed", 100],
			[0, 0, 2, false, "not passed", 100],
			[0, 1, 0, true, "passed", 100],
			[1, 0, 0, true, "passed", 500],
			[2, 0, 0, false, "passed", 500],
			[2, 0, 1, true, "passed", 500],
		]); // biome-ignore format: a table
		const jobs = calls(work);
		const init = (i: number) => opt(jobs[i], "--init")?.slice(dir.length + 1) ?? null;
		assert.deepEqual([init(0), init(1), init(2)], [null, null, null]);
		assert.equal(init(3), "stage-0/attempt-0/sample-1/train/policy.npz", "the chosen one goes on");
		assert.equal(readFileSync(opt(jobs[3], "--reward") as string, "utf8"), reward("s0-1"));
		assert.deepEqual([init(5), init(6)], Array(2).fill("stage-1/attempt-0/train/policy.npz"));
		// The baseline: the last stage's chosen program, for the steps of every program that was trained.
		assert.equal(readFileSync(opt(jobs[7], "--reward") as string, "utf8"), reward("s2-1"));
		assert.deepEqual([opt(jobs[7], "--steps"), c.final.steps, c.samples, c.final_steps], ["1900", 1900, 3, 500]);
		// What was not chosen is no ancestor of what followed.
		const at = (i: number) => c.attempts[i].records;
		assert.deepEqual(readArtifact(store, at(3).checkpoint).parents, [at(1).checkpoint, at(3).reward].sort());
		const no = (args: string[], why: RegExp) => {
			const got = run([join(work, "x"), ...base.slice(1), ...args]);
			assert.equal(got.status, 1);
			assert.match(got.stderr, why);
			assert.ok(!existsSync(join(work, "x")));
		};
		no(["--samples", "2"], /--samples above 1 needs --model, or --stage-proposals/);
		no(["--samples", "9"], /--samples must be at most 8/);
		no(["--stage-proposals", more], /it needs --proposal and --samples above 1/);
		no(["--init", "nearest"], /--init nearest looks in a record store/);
	} finally {
		rmSync(work, { recursive: true, force: true });
	}
});

test("a stage's further programs are asked for with the stages and what the earlier ones were trained with", () => {
	const stages = ["Stand up.", "Hold it.", "Balance."].map((instruction) => ({
		instruction,
		reward: "",
		checker: "",
	}));
	const first = stagePrompt("Balance.", CARTPOLE, stages, 0, []);
	assert.match(
		first,
		/1\. Stand up\.\n2\. Hold it\.\n3\. Balance\.\n\nWrite the reward function for stage 1: Stand up\.$/,
	);
	const third = stagePrompt("Balance.", CARTPOLE, stages, 2, [reward("a"), reward("b")]);
	assert.match(
		third,
		/stage 2 was trained with:[\s\S]*# b[\s\S]*stage 1 was trained with:[\s\S]*# a[\s\S]*stage 3: Balance/,
	);
	const e = (mean_task_return: number) => ({ mean_task_return }) as never;
	const tried = [
		{ checker_rate: 0.5, evaluation: e(9), n: 0 },
		{ checker_rate: 0.7, evaluation: e(1), n: 1 },
		{ checker_rate: 0.7, evaluation: e(2), n: 2 },
		{ checker_rate: 0.7, evaluation: e(2), n: 3 },
		{ checker_rate: null, evaluation: null, n: 4 },
	];
	assert.equal(chooseSample(tried)?.n, 2);
	assert.equal(chooseSample([tried[4]]), null);
});

test("curriculum.mjs --init: a policy named, or the stored one whose task reads most alike and which fits", () => {
	const work = mkdtempSync(join(tmpdir(), "curriculum-"));
	try {
		const { python } = standIns(work);
		const store = join(work, "store");
		const go = (name: string, instruction: string, rates: string, args: string[] = []) => {
			writeFileSync(join(work, `${name}.md`), reply([[instruction, rates]]));
			const r = run([join(work, name), "--env", "CartPole-v1", "--task", instruction, "--proposal", join(work, `${name}.md`),
				"--python", python, "--store", store, "--no-baseline", "--attempts", "1", ...args]); // biome-ignore format: one call
			assert.equal(r.status, 0, r.stderr);
			return { c: JSON.parse(r.stdout), err: r.stderr };
		};
		assert.match(go("none", "Swing the pole.", "0.95", ["--init", "nearest"]).err, /no stored policy fits this task/);
		const hold = go("hold", "Hold the pole upright near the centre.", "0.9").c;
		// These two read just like the new task: only what they are keeps them out.
		go("failed", "Hold the pole upright.", "0.2");
		go("wide", "Hold the pole upright.", "0.91", ["--set", "hidden=8"]);
		const c = go("new", "Hold the pole upright.", "0.85", ["--init", "nearest"]).c;
		assert.equal(c.init.record, hold.attempts[0].records.checkpoint, "not the failed one, nor one of another width");
		assert.equal(c.init.file, join(work, "hold", "stage-0/attempt-0/train/policy.npz"));
		assert.equal(c.attempts[0].init, c.init.file);
		assert.ok(readArtifact(store, c.attempts[0].records.checkpoint).parents.includes(c.init.record));
		// Its file has changed since: it no longer is the policy the record names.
		writeFileSync(c.init.file, "other");
		const later = go("later", "Hold the pole upright near the centre.", "0.86", ["--init", "nearest"]).c;
		assert.notEqual(later.init?.record, c.init.record);
		const named = go("named", "Anything.", "0.87", ["--init", c.init.file]).c;
		assert.equal(named.init.record, null);
		assert.equal(named.attempts[0].init, c.init.file);
	} finally {
		rmSync(work, { recursive: true, force: true });
	}
});
