import assert from "node:assert/strict";
import { spawnSync } from "node:child_process";
import { createHash } from "node:crypto";
import { chmodSync, existsSync, mkdirSync, mkdtempSync, readFileSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import test from "node:test";
import { fileURLToPath } from "node:url";
import {
	type Admission,
	admissionError,
	admissionLine,
	evidence,
	extractTask,
	readAdmission,
	SYSTEM_PROMPT,
	type Trace,
	taskCorrection,
	taskPrompt,
	taskRecords,
} from "../src/infra/gen-task.ts";
import { idOf, readArtifact } from "../src/infra/records.ts";
import type { EnvDescription } from "../src/infra/reward-loop.ts";

const SCRIPT = fileURLToPath(new URL("../src/scripts/gen-task.mjs", import.meta.url));
const sha = (s: string | Buffer) => createHash("sha256").update(s).digest("hex");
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
const CHECK = "def check(observations, actions, infos):\n    return len(actions) >= 200\n";
const ACT = "def act(obs, step):\n    return 1 if obs[2] + 0.5 * obs[3] > 0 else 0\n";
const reply = (instruction: string, extra = "") =>
	`Idea.\n\`\`\`json\n{"instruction": "${instruction}", "horizon": 200${extra}}\n\`\`\`\n\`\`\`python\n${CHECK}\`\`\`\n\`\`\`python\n${ACT}\`\`\`\n`;

test("the prompt states the environment, the idea and the tasks already admitted", () => {
	const p = taskPrompt(CARTPOLE, "balance tasks", ["Balance for 200 steps."]);
	assert.match(p, /^Task: balance tasks\n\nEnvironment: CartPole-v1\n/);
	assert.match(p, /Numbers each step's info reports: none\n/);
	assert.match(
		p,
		/Tasks already admitted \(propose a different one\):\n- Balance for 200 steps\.\n\nWrite the instruction/,
	);
	assert.match(
		taskPrompt({ ...CARTPOLE, info_keys: undefined }, null, []),
		/^Task: propose a new task for this environment\./,
	);
	assert.doesNotMatch(taskPrompt(CARTPOLE, null, []), /already admitted/);
	assert.match(SYSTEM_PROMPT, /check\(observations, actions, infos\)/);
	assert.match(SYSTEM_PROMPT, /act\(obs, step\)/);
	assert.match(
		SYSTEM_PROMPT,
		/First say in a few lines what each observation means .* Then give three fenced blocks:/,
	);
});

test("a reply is an instruction in JSON and the last Python blocks that define check and act", () => {
	assert.deepEqual(extractTask(reply("Balance.")), {
		instruction: "Balance.",
		horizon: 200,
		checker: CHECK,
		expert: ACT,
	});
	const both = `\`\`\`json\n{"instruction": " Push. "}\n\`\`\`\n\`\`\`\n${CHECK}\n${ACT}\`\`\``;
	const got = extractTask(both);
	assert.ok(!("error" in got));
	assert.equal(got.instruction, "Push.");
	assert.equal(got.horizon, null);
	assert.equal(got.checker, got.expert, "one block defining both is both programs");
	const errors: [string, string][] = [
		["no blocks", "the reply holds no fenced JSON block with the instruction"],
		['```json\n{"instruction": \n```', "the reply's JSON block does not parse"],
		['```json\n{"horizon": 3}\n```', "the reply's JSON block has no instruction"],
		['```json\n{"instruction": "x", "horizon": 0}\n```', "the reply's horizon is not a whole number of steps"],
		[
			`\`\`\`json\n{"instruction": "x"}\n\`\`\`\n\`\`\`python\n${ACT}\`\`\``,
			"the reply holds no fenced Python block that defines check",
		],
		[
			`\`\`\`json\n{"instruction": "x"}\n\`\`\`\n\`\`\`python\n${CHECK}\`\`\``,
			"the reply holds no fenced Python block that defines act",
		],
	];
	for (const [text, error] of errors) assert.deepEqual(extractTask(text), { error }, text);
	const big = extractTask(reply("x").replace(CHECK, `${CHECK}${"#".repeat(70_000)}\n`));
	assert.ok("error" in big && /the checker is \d+ bytes; at most 65536/.test(big.error));
});

const TRACE: Trace = {
	who: "random",
	episode: 1,
	steps: [
		{ step: 0, observation: [0.5, null], action: [1], reward: -2.5 },
		{ step: 1, observation: [0.25, 3], action: null, reward: null },
	],
};

/** An admission's directory as the job writes it. */
function admission(dir: string, over: Partial<Admission> = {}) {
	mkdirSync(dir, { recursive: true });
	writeFileSync(join(dir, "checker.py"), CHECK);
	writeFileSync(join(dir, "expert.py"), ACT);
	writeFileSync(join(dir, "expert_actions.npz"), "actions");
	const side = (rate: number) => ({
		verdicts: [rate > 0.5, rate > 0.5],
		checker_rate: rate,
		mean_task_return: 50,
		env_success_rate: null,
		lengths: [200, 200],
	});
	const a: Admission = {
		env: "CartPole-v1",
		imports: [],
		gymnasium: "1.4.0",
		horizon: 200,
		seed: 0,
		episodes: 2,
		checker_sha256: sha(CHECK),
		expert_sha256: sha(ACT),
		actions: { file: "expert_actions.npz", sha256: sha("actions") },
		thresholds: { min_expert: 0.8, max_random: 0.2 },
		expert: side(1),
		random: side(0),
		admitted: true,
		reasons: [],
		isolation: { uid: null, waiver: "PI_EMBODIED_CODE_ALLOW_UNISOLATED=1" },
		...over,
	};
	writeFileSync(join(dir, "task.json"), JSON.stringify(a));
	return a;
}

test("an admission's directory is read only when its files are the ones task.json names; an admitted task becomes three records", () => {
	const work = mkdtempSync(join(tmpdir(), "gen-task-"));
	try {
		const a = admission(join(work, "a"));
		const read = readAdmission(join(work, "a"));
		assert.deepEqual(read, { admission: a, checker: CHECK, expert: ACT });
		assert.equal(
			admissionLine(a),
			"admitted: the checker passes 100% of the expert's episodes and 0% of a random policy's",
		);
		const r = taskRecords(join(work, "a"), "Balance.", read, { env: "CartPole-v1" });
		assert.equal(r.checker.kind, "checker");
		assert.equal(r.checker.produced_by.pipeline, "infra/gen_checker");
		assert.deepEqual(r.checker.body.signature, ["observations", "actions", "infos"]);
		assert.equal(r.expert.kind, "expert");
		assert.deepEqual(r.expert.body.signature, ["obs", "step"]);
		assert.equal(r.task.kind, "task");
		assert.deepEqual(r.task.parents, [r.checker.id, r.expert.id].sort());
		assert.equal(r.task.body.instruction, "Balance.");
		assert.equal(r.task.body.admission.expert_rate, 1);
		assert.equal(r.task.body.admission.random_rate, 0);
		// Not admitted: no records.
		admission(join(work, "b"), { admitted: false, reasons: ["too lax"] });
		assert.throws(
			() => taskRecords(join(work, "b"), "x", readAdmission(join(work, "b"))),
			/was not admitted \(too lax\)/,
		);
		// A file that is not the one named.
		writeFileSync(join(work, "a", "checker.py"), `${CHECK}# changed\n`);
		assert.throws(() => readAdmission(join(work, "a")), /checker\.py is not the checker .* names/);
		assert.throws(() => readAdmission(join(work, "none")), /no such file \(the admission job writes it last\)/);
		assert.equal(admissionError({ ...a, admitted: false }), "admitted disagrees with its reasons");
		assert.equal(admissionError({ ...a, horizon: 0 }), "horizon is not a step count");
		assert.equal(
			admissionError({ ...a, expert: { ...a.expert, verdicts: [true] } }),
			"expert is not one verdict per episode",
		);
		assert.equal(admissionError({ ...a, checker_sha256: "x" }), "checker_sha256 is not a SHA-256");
		assert.equal(admissionError(null), "not an object");
	} finally {
		rmSync(work, { recursive: true, force: true });
	}
});

/** A stand-in python: describe prints CartPole; gen_task admits a checker marked `# lax` as rejected, `# unisolated` exits 3, `# fail` fails. */
function standIns(work: string) {
	const python = join(work, "python");
	writeFileSync(
		python,
		`#!/usr/bin/env node
const fs = require("node:fs"), path = require("node:path"), crypto = require("node:crypto");
const a = process.argv.slice(2);
fs.appendFileSync(${JSON.stringify(join(work, "calls"))}, JSON.stringify(a) + "\\n");
const arg = (n) => a[a.indexOf(n) + 1];
if (a[1] === "pi_embodied_services.rl.describe") { console.log(JSON.stringify(${JSON.stringify(CARTPOLE)})); process.exit(0); }
const check = fs.readFileSync(arg("--checker"), "utf8"), act = fs.readFileSync(arg("--expert"), "utf8");
if (check.includes("# unisolated")) { console.error("rl.gen_task: a program from a model is refused: no sandbox uid"); process.exit(3); }
if (check.includes("# fail")) { console.error("rl.gen_task: the checker exited 1: RewardError: \`check\` returned int, not True or False"); process.exit(1); }
const lax = check.includes("# lax");
const sha = (b) => crypto.createHash("sha256").update(b).digest("hex");
const out = arg("--out"); fs.mkdirSync(out, { recursive: true });
fs.writeFileSync(path.join(out, "checker.py"), check); fs.writeFileSync(path.join(out, "expert.py"), act);
fs.writeFileSync(path.join(out, "expert_actions.npz"), "actions");
const side = (r) => ({ verdicts: [r > 0.5, r > 0.5], checker_rate: r, mean_task_return: 9, env_success_rate: null, lengths: [5, 5] });
const reasons = lax ? ["the checker passes 100% of a random policy's episodes, above 20%"] : [];
const traces = lax ? { traces: ${JSON.stringify([TRACE])} } : {};
fs.writeFileSync(path.join(out, "task.json"), JSON.stringify({ ...traces, env: arg("--env"), imports: [], gymnasium: "1.4.0",
	horizon: Number(a.includes("--horizon") ? arg("--horizon") : 500), seed: 0, episodes: 2, checker_sha256: sha(check), expert_sha256: sha(act),
	actions: { file: "expert_actions.npz", sha256: sha("actions") }, thresholds: { min_expert: 0.8, max_random: 0.2 },
	expert: side(1), random: side(lax ? 1 : 0), admitted: !lax, reasons, isolation: { uid: null, waiver: "W=1" } }));
`,
	);
	chmodSync(python, 0o755);
	const pi = join(work, "pi");
	writeFileSync(
		pi,
		`#!/usr/bin/env node
const fs = require("node:fs"), path = require("node:path");
const dir = ${JSON.stringify(join(work, "replies"))};
const n = fs.readdirSync(dir).filter((f) => f.startsWith("asked")).length;
fs.writeFileSync(path.join(dir, "asked" + n + ".json"), JSON.stringify(process.argv.slice(2)));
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

test("gen-task.mjs: a model proposes through pi without tools; admitted tasks are stored and named to the next proposal", () => {
	const work = mkdtempSync(join(tmpdir(), "gen-task-"));
	try {
		const { python, pi } = standIns(work);
		const replies = [
			reply("Balance."),
			"no task here",
			reply("Anything.").replace("return len(actions) >= 200", "return True  # lax"),
			reply("Swing."),
		];
		for (const [i, t] of replies.entries()) writeFileSync(join(work, "replies", `${i}.md`), t);
		const store = join(work, "store");
		const dir = join(work, "gen");
		const r = run(
			[dir, "--env", "CartPole-v1", "--idea", "balance", "--model", "selfhost/qwen", "--samples", "4", "--episodes", "2",
				"--corrections", "0", "--python", python, "--store", store],
			{ PI_EMBODIED_PI: pi },
		); // biome-ignore format: one call
		assert.equal(r.status, 0, r.stderr);
		const gen = JSON.parse(r.stdout);
		assert.deepEqual(JSON.parse(readFileSync(join(dir, "gen.json"), "utf8")), gen);
		assert.deepEqual(
			gen.samples.map((s: { status: string; instruction: string | null }) => [s.status, s.instruction]),
			[["admitted", "Balance."], ["refused", null], ["rejected", "Anything."], ["admitted", "Swing."]],
		); // biome-ignore format: a table
		assert.equal(gen.samples[1].error, "the reply holds no fenced JSON block with the instruction");
		assert.deepEqual(gen.samples[2].admission.reasons, [
			"the checker passes 100% of a random policy's episodes, above 20%",
		]);
		const task = readArtifact(store, gen.samples[0].records.task);
		assert.equal((task.body as { instruction: string }).instruction, "Balance.");
		assert.deepEqual(task.parents, [gen.samples[0].records.checker, gen.samples[0].records.expert].sort());
		assert.equal(gen.samples[2].records, null);
		const asked = (n: number) =>
			JSON.parse(readFileSync(join(work, "replies", `asked${n}.json`), "utf8")) as string[];
		assert.deepEqual(asked(0).slice(0, 8), ["-p", "--no-session", "--no-tools", "--no-extensions", "--no-skills",
			"--no-context-files", "--model", "selfhost/qwen"]); // biome-ignore format: one list
		assert.doesNotMatch(asked(0).at(-1) as string, /already admitted/);
		assert.match(
			asked(3).at(-1) as string,
			/Tasks proposed before that were not admitted:\n- Anything\. \(the checker passes 100% of a random policy's episodes, above 20%\)\n\n/,
		);
		assert.match(asked(3).at(-1) as string, /Tasks already admitted \(propose a different one\):\n- Balance\.\n\n/);
		const calls = readFileSync(join(work, "calls"), "utf8")
			.trim()
			.split("\n")
			.map((l) => JSON.parse(l));
		const job = calls[1];
		assert.deepEqual(job.slice(0, 4), ["-m", "pi_embodied_services.rl.gen_task", "--env", "CartPole-v1"]);
		assert.deepEqual(
			job.slice(-4),
			["--horizon", "200", "--episodes", "2"],
			"the reply's horizon, the line's episodes",
		);
	} finally {
		rmSync(work, { recursive: true, force: true });
	}
});

test("gen-task.mjs: replies from files; a host that cannot isolate stops the run; usage errors name what is wrong", () => {
	const work = mkdtempSync(join(tmpdir(), "gen-task-"));
	try {
		const { python } = standIns(work);
		const props = join(work, "props");
		mkdirSync(props);
		writeFileSync(
			join(props, "0.md"),
			reply("Balance.").replace("return len(actions) >= 200", "return len(actions) >= 200  # fail"),
		);
		writeFileSync(join(props, "1.md"), reply("Hold."));
		const base = ["--env", "CartPole-v1", "--python", python];
		const r = run([join(work, "a"), ...base, "--proposals", props, "--samples", "5", "--horizon", "50", "--text"]);
		assert.equal(r.status, 0, r.stderr);
		assert.equal(
			r.stdout,
			"0 failed: Balance. (the checker exited 1: RewardError: `check` returned int, not True or False)\n1 admitted: Hold.\n",
		);
		writeFileSync(
			join(props, "0.md"),
			reply("Balance.").replace("return len(actions) >= 200", "return True  # unisolated"),
		);
		const stopped = run([join(work, "b"), ...base, "--proposals", props]);
		assert.equal(stopped.status, 1);
		assert.equal(
			stopped.stderr.trim().split("\n").at(-1),
			"gen-task: a program from a model is refused: no sandbox uid",
		);
		const refused = (args: string[], why: RegExp) => {
			const x = run(args);
			assert.equal(x.status, 1, args.join(" "));
			assert.match(x.stderr, why);
		};
		refused([join(work, "c"), "--proposals", props], /^gen-task: usage:/);
		refused([join(work, "c"), ...base], /name one proposer/);
		refused([join(work, "c"), ...base, "--proposals", props, "--thinking", "low"], /--thinking is the model's/);
		refused(
			[join(work, "c"), ...base, "--proposals", props, "--samples", "0"],
			/--samples must be a whole number >= 1/,
		);
		refused(
			[join(work, "c"), ...base, "--proposals", props, "--max-random", "1.5"],
			/--max-random must be a rate in \[0, 1\]/,
		);
		refused([join(work, "c"), ...base, "--proposals", props, "--timeout=0"], /--timeout must be > 0/);
		refused([join(work, "a"), ...base, "--proposals", props], /gen\.json already exists/);
		// No admitted task at all: exit 1 after the account.
		const none = join(work, "none");
		mkdirSync(none);
		writeFileSync(join(none, "0.md"), "nothing");
		refused(
			[join(work, "d"), ...base, "--proposals", none],
			/^sample 0: refused: the reply holds no fenced JSON block with the instruction\n$/,
		);
	} finally {
		rmSync(work, { recursive: true, force: true });
	}
});

test("an admission may name the environment's kwargs and files; the task record carries them, the files by digest", () => {
	const work = mkdtempSync(join(tmpdir(), "gen-task-"));
	try {
		const A = "a".repeat(64);
		admission(join(work, "p"));
		const plain = taskRecords(join(work, "p"), "Balance.", readAdmission(join(work, "p")));
		// An admission from before the job took kwargs names none, and neither does its task.
		assert.ok(!("kwargs" in plain.task.body) && !("assets" in plain.task.body));
		const at = (file: string, sha256: string) => ({ kwargs: { g: 0 }, assets: { scene: { file, sha256 } } });
		const made = (name: string, over: Partial<Admission>) => {
			const a = admission(join(work, name), over);
			const read = readAdmission(join(work, name));
			assert.deepEqual(read.admission, a);
			return taskRecords(join(work, name), "Balance.", read).task;
		};
		const here = made("a", at("/here/scene.xml", A));
		assert.deepEqual([here.body.kwargs, here.body.assets], [{ g: 0 }, { scene: A }]);
		assert.ok(!JSON.stringify(here.body).includes("/here/"), "no path is in the task");
		// The same bytes elsewhere are the same task; another file, other kwargs or none are another.
		assert.equal(made("b", at("/elsewhere/s.xml", A)).id, here.id);
		assert.notEqual(made("c", at("/here/scene.xml", "b".repeat(64))).id, here.id);
		assert.notEqual(made("d", { ...at("/here/scene.xml", A), kwargs: { g: 1 } }).id, here.id);
		assert.notEqual(plain.task.id, here.id);
		// A job given no kwargs writes both fields, empty. Its task is the one admitted before the job took any: the
		// body has neither field, and the id is that of the body as it was built then.
		const a0 = admission(join(work, "e"), { kwargs: {}, assets: {} });
		const none = taskRecords(join(work, "e"), "Balance.", readAdmission(join(work, "e")));
		assert.ok(!("kwargs" in none.task.body) && !("assets" in none.task.body));
		const before = {
			env: a0.env,
			instruction: "Balance.",
			horizon: a0.horizon,
			checker_sha256: a0.checker_sha256,
			expert_sha256: a0.expert_sha256,
			admission: {
				episodes: a0.episodes,
				seed: a0.seed,
				thresholds: a0.thresholds,
				isolation: a0.isolation,
				expert_rate: a0.expert.checker_rate,
				random_rate: a0.random.checker_rate,
				expert_task_return: a0.expert.mean_task_return,
			},
		};
		assert.equal(none.task.id, idOf("task", before, [none.checker.id, none.expert.id].sort()));
		assert.equal(none.task.id, plain.task.id);
		// Each field is there when it has something in it, the other or not.
		const filesOnly = made("g", { kwargs: {}, assets: { scene: { file: "/here/scene.xml", sha256: A } } });
		assert.ok(!("kwargs" in filesOnly.body));
		assert.deepEqual(filesOnly.body.assets, { scene: A });
		const noFiles = made("h", { kwargs: { g: 0 }, assets: {} });
		assert.ok(!("assets" in noFiles.body));
		assert.deepEqual(noFiles.body.kwargs, { g: 0 });
		const a = admission(join(work, "f"));
		assert.equal(admissionError({ ...a, kwargs: {} }), "kwargs and assets are not both there");
		assert.equal(admissionError({ ...a, kwargs: { id: 1 }, assets: {} }), "kwargs: id is gymnasium.make's own argument, the environment's id (--env)"); // biome-ignore format: one line
		assert.equal(admissionError({ ...a, ...at("/f", "abc") }), "assets.scene.sha256 is not a SHA-256");
	} finally {
		rmSync(work, { recursive: true, force: true });
	}
});

test("gen-task.mjs: --kwargs is checked first, then given to the description and to every admission as it was written", () => {
	const work = mkdtempSync(join(tmpdir(), "gen-task-"));
	try {
		const { python } = standIns(work);
		const props = join(work, "props");
		mkdirSync(props);
		writeFileSync(join(props, "0.md"), reply("Balance."));
		writeFileSync(join(props, "1.md"), reply("Hold."));
		const text = '{ "g": 5e-1, "scene": "./scenes/a.xml" }';
		const base = ["--env", "CartPole-v1", "--python", python, "--proposals", props];
		const r = run([join(work, "a"), ...base, "--import", "m", "--episodes", "3", "--kwargs", text]);
		assert.equal(r.status, 0, r.stderr);
		assert.deepEqual(JSON.parse(r.stdout).kwargs, { g: 0.5, scene: "./scenes/a.xml" });
		const calls = readFileSync(join(work, "calls"), "utf8")
			.trim()
			.split("\n")
			.map((l) => JSON.parse(l) as string[]);
		assert.deepEqual(calls[0], ["-m", "pi_embodied_services.rl.describe", "--env", "CartPole-v1", "--import", "m", "--kwargs", text]); // biome-ignore format: one list
		assert.equal(calls.length, 3);
		for (const c of calls.slice(1))
			assert.deepEqual(c.slice(10), ["--import", "m", "--kwargs", text, "--horizon", "200", "--episodes", "3"], c.join(" ")); // biome-ignore format: one list
		const plain = run([join(work, "plain"), ...base, "--samples", "1"]);
		assert.equal(plain.status, 0, plain.stderr);
		assert.deepEqual(JSON.parse(plain.stdout).kwargs, {});
		assert.ok(!readFileSync(join(work, "calls"), "utf8").split("\n").slice(3).join("\n").includes("--kwargs"));
		rmSync(join(work, "calls"));
		for (const [bad, why] of [
			["{g: 1}", /^gen-task: --kwargs is not JSON: /],
			["7", /^gen-task: --kwargs must be a JSON object of keyword arguments, not 7\n$/],
			['{"id": "X"}', /^gen-task: --kwargs: id is gymnasium\.make's own argument/],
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

test("a correction's prompt ends with the reason and what the simulator saw, and quotes a reply only up to a length", () => {
	const work = mkdtempSync(join(tmpdir(), "gen-task-"));
	try {
		const over = { admitted: false, reasons: ["r"] };
		const a = admission(join(work, "a"), { ...over, traces: [TRACE, { ...TRACE, who: "expert" }] });
		assert.deepEqual(readAdmission(join(work, "a")).admission.traces, a.traces);
		const seen = evidence(a);
		assert.equal(
			seen,
			[
				"Mean return by the environment's own reward: 50 for your expert, 50 for a random policy.",
				"",
				"An episode of a random policy that your checker passed, a few of its steps:",
				"step 0: observation [0.5, not finite], action [1], reward -2.5",
				"step 1: observation [0.25, 3] (the end)",
				"",
				"An episode of your expert that your checker failed, a few of its steps:",
				"step 0: observation [0.5, not finite], action [1], reward -2.5",
				"step 1: observation [0.25, 3] (the end)",
			].join("\n"),
		);
		const asked = taskCorrection("PROMPT", " REPLY \n", "why", seen);
		assert.ok(
			asked.startsWith(`PROMPT\n\n# Your last reply\nREPLY\n\nIt was not admitted. Reason: why\n${seen}\n\nBegin`),
		);
		assert.doesNotMatch(taskCorrection("PROMPT", "REPLY", "why", null), /what these numbers show/);
		assert.ok(!taskCorrection("PROMPT", "y".repeat(70_000), "why", null).includes("yyy"));
		// An admission of a job before there were traces says the returns alone.
		assert.equal(evidence(admission(join(work, "old"), over)).split("\n").length, 1);
		for (const bad of [{}, [{ ...TRACE, who: "me" }], [{ ...TRACE, steps: [{ step: 0, observation: ["x"], action: null, reward: null }] }]])
			assert.equal(admissionError({ ...a, traces: bad }), "traces is not a list of episodes"); // biome-ignore format: one list
	} finally {
		rmSync(work, { recursive: true, force: true });
	}
});

test("gen-task.mjs: a reply that does not stand goes back with the reason, at most --corrections times, and is judged on other seeds", () => {
	const work = mkdtempSync(join(tmpdir(), "gen-task-"));
	try {
		const { python, pi } = standIns(work);
		const lax = reply("Anything.").replace("return len(actions) >= 200", "return True  # lax");
		const replies = ["no task here", lax, reply("Balance."), lax, lax, lax];
		for (const [i, t] of replies.entries()) writeFileSync(join(work, "replies", `${i}.md`), t);
		const dir = join(work, "gen");
		const base = ["--env", "CartPole-v1", "--python", python, "--pi", pi];
		const r = run([dir, ...base, "--model", "m/x", "--samples", "2", "--seed", "3", "--episodes", "2"]);
		assert.equal(r.status, 0, r.stderr);
		const noJson = "the reply holds no fenced JSON block with the instruction";
		const passes = "the checker passes 100% of a random policy's episodes, above 20%";
		const samples = JSON.parse(r.stdout).samples;
		assert.deepEqual(
			samples.map((s: { status: string; corrected: string[]; admission: { dir: string } }) => [
				s.status,
				s.admission.dir,
				s.corrected,
			]),
			[
				["admitted", join("0", "admission-2"), [noJson, passes]],
				["rejected", join("1", "admission-2"), [passes, passes]],
			],
		);
		assert.ok(samples.every((s: object) => !("seen" in s)));
		const asked = (n: number) =>
			(JSON.parse(readFileSync(join(work, "replies", `asked${n}.json`), "utf8")) as string[]).at(-1) as string;
		assert.equal(asked(1), taskCorrection(asked(0), "no task here", noJson, null));
		const seen = evidence(readAdmission(join(dir, "0", "admission-1")).admission);
		assert.match(seen, /step 0: observation \[0\.5, not finite\]/);
		assert.equal(
			asked(2),
			taskCorrection(asked(0), lax, passes, seen),
			"the first prompt again, with the last reply only",
		);
		assert.equal(readFileSync(join(dir, "0", "reply-1.md"), "utf8"), lax);
		assert.equal(readFileSync(join(dir, "0", "prompt-2.md"), "utf8"), `${asked(2)}\n`);
		const seeds = readFileSync(join(work, "calls"), "utf8").trim().split("\n").map((l) => JSON.parse(l) as string[])
			.filter((c) => c.includes("--checker")).map((c) => c[c.indexOf("--seed") + 1]); // biome-ignore format: one chain
		assert.deepEqual(seeds, ["5", "7", "3", "5", "7"]);
		// A folder of replies may hold corrections; one that is missing ends that sample only.
		const props = join(work, "props");
		mkdirSync(props);
		for (const [f, t] of Object.entries({ "0.md": lax, "1.md": lax, "1-1.md": reply("Hold.") }))
			writeFileSync(join(props, f), t);
		const files = run([join(work, "files"), ...base, "--proposals", props, "--text"]);
		assert.equal(files.stdout, "0 rejected: Anything.\n1 admitted: Hold.\n", files.stderr);
		const many = run([join(work, "many"), ...base, "--proposals", props, "--corrections", "4"]);
		assert.match(many.stderr, /--corrections must be a whole number from 0 to 3, not 4/);
	} finally {
		rmSync(work, { recursive: true, force: true });
	}
});
