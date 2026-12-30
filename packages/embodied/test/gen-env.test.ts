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
import { dirname, join } from "node:path";
import test from "node:test";
import { fileURLToPath } from "node:url";
import {
	type Described,
	type EnvAdmission,
	envAdmissionError,
	envCorrection,
	envEvidence,
	envLine,
	envPrompt,
	envRecords,
	extractEnv,
	FUNCTIONS,
	GATES,
	isSceneTask,
	judgedExpert,
	readEnvAdmission,
	SYSTEM_PROMPT,
	sameTask,
	TASK_BYTES,
	TASK_ENV_ID,
	TASK_ENV_MODULE,
} from "../src/infra/gen-env.ts";
import { SPEC_BYTES } from "../src/infra/gen-scene.ts";
import { makeArtifact, readArtifact, writeArtifact } from "../src/infra/records.ts";

const SCRIPT = fileURLToPath(new URL("../src/scripts/gen-env.mjs", import.meta.url));
const SERVICES = fileURLToPath(new URL("../../../services/pi_embodied_services/scenes/", import.meta.url));
const sha = (s: string | Buffer) => createHash("sha256").update(s).digest("hex");
const SCENE = { version: 2, name: "table", world: { size: [2, 2, 2] }, bodies: [{ name: "cup" }] };
const ACT = "def act(obs, step):\n    return [0, 0, 0, 0, 0]\n";
const PROGRAM = "def reward(state, action):\n    return 1.0\n\ndef success(state):\n    return True\n";
const GOAL = { held: "cup" };
const taskOf = (instruction: string, over: Record<string, unknown> = {}) => ({
	version: 1, name: "lift", instruction, scene: SCENE, goal: GOAL, horizon: 50, ...over,
}); // biome-ignore format: one object
const fence = (lang: string, body: string) => `\`\`\`${lang}\n${body}\`\`\`\n`;
const reply = (instruction: string, over: Record<string, unknown> = {}, ...code: string[]) =>
	`Idea.\n${fence("json", `${JSON.stringify(taskOf(instruction, over))}\n`)}${(code.length ? code : [ACT]).map((c) => fence("python", c)).join("")}`;

function tmp(t: { after: (f: () => void) => void }) {
	const d = mkdtempSync(join(tmpdir(), "gen-env-"));
	t.after(() => rmSync(d, { recursive: true, force: true }));
	return d;
}

const DESCRIBED: Described = {
	agent: "gripper",
	world: [2, 2, 2],
	things: {
		cup: { free: true, links: [], pos: [0, 0, 0.5], box: [[-0.1, -0.1, 0], [0.1, 0.1, 0.2]] },
		cabinet: { free: false, links: ["body", "drawer"], pos: [0.5, 0, 0], box: [[0, 0, 0], [1, 1, 1]] },
	},
	joints: { "cabinet/slide": { range: [0, 0.3], at: 0.1 }, "cabinet/wheel": { range: null, at: 0 } },
	actions: ["x", "y"],
	observation: ["agent.x", "cup.z"],
	first: [0.25, 0.5],
	template: false,
}; // biome-ignore format: a table

test("the prompt names a given scene's things, joints, actions and observation, and the tasks there are", () => {
	assert.equal(
		envPrompt("  lift something ", null, []),
		"Task: lift something\n\nWrite the task with its scene, and the expert.",
	);
	const p = envPrompt(null, DESCRIBED, ["Lift the cup."], [1, 2, 3, 4].map((k) => ({ instruction: `T${k}`, reason: `r${k}` }))); // biome-ignore format: one line
	assert.match(p, /^Task: propose a new manipulation task\.\n\nThe scene is given\. The world is 2 x 2 x 2 m\./);
	assert.match(p, /\n- cup: free, at \[0, 0, 0\.5\], box \[-0\.1, -0\.1, 0\] to \[0\.1, 0\.1, 0\.2\]\n/);
	assert.match(p, /\n- cabinet: fixed, .*, links cabinet\/body, cabinet\/drawer\n/);
	assert.match(p, /\n- joint cabinet\/slide: at 0\.1, range \[0, 0\.3\]\n- joint cabinet\/wheel: at 0\n/);
	assert.match(p, /\nThe agent is the gripper\. An action is \[x, y\]\.\n/);
	assert.match(p, /\n0: agent\.x = 0\.25\n1: cup\.z = 0\.5\n/);
	assert.match(p, /\nTasks that exist already \(propose a different one\):\n- Lift the cup\.\n/);
	assert.match(p, /not admitted:\n- T2 \(r2\)\n- T3 \(r3\)\n- T4 \(r4\)\n\nWrite the task, without a scene, and the expert\.$/); // biome-ignore format: one line
	assert.match(envPrompt(null, { ...DESCRIBED, template: true }, []), /differs from episode to episode; this is one/);
	assert.match(
		SYSTEM_PROMPT,
		/each counts once it has been so for 0\.2 s, or for the seconds of an optional "lasting"/,
	);
});

test("what this side repeats of the services' formats is what they say", () => {
	const src = (f: string) => readFileSync(join(SERVICES, f), "utf8");
	assert.match(src("goals.py"), /^LASTS = 0\.2$/m);
	assert.match(src("task.py"), /^STEP_S = 0\.05$/m);
	assert.match(src("task.py"), /^TASK_BYTES = 2 \* SPEC_BYTES$/m);
	assert.equal(TASK_BYTES, 2 * SPEC_BYTES);
	for (const f of FUNCTIONS) assert.match(src("task.py"), new RegExp(`"${f}": \\(`));
	for (const g of GATES) assert.match(src("task_gen.py"), new RegExp(`gate\\(\\s*"${g}"`));
	assert.match(src("task_env.py"), new RegExp(`ENV_ID = "${TASK_ENV_ID}"`));
	assert.ok(existsSync(join(SERVICES, `${TASK_ENV_MODULE.split(".").at(-1)}.py`)));
	// Every kind of goal the services read is told to the proposer, and none that they do not.
	const kinds = [...(src("goals.py").match(/^KINDS[^{]*\{([\s\S]*?)^\}/m)?.[1] ?? "").matchAll(/^ {4}"(\w+)":/gm)].map((m) => m[1]); // biome-ignore format: one line
	assert.ok(kinds.length >= 14, `${kinds}`);
	for (const k of kinds) assert.ok(SYSTEM_PROMPT.includes(`{"${k}": `), k);
});

test("a reply is the last JSON block, the expert, and a block of functions that becomes the task's program", () => {
	const got = extractEnv(reply(" Lift it. ", {}, PROGRAM, ACT), false);
	assert.ok(!("error" in got));
	assert.equal(got.instruction, "Lift it.");
	assert.equal(got.expert, ACT);
	assert.equal(got.task.program, PROGRAM);
	assert.deepEqual(JSON.parse(got.text), got.task);
	const bare = extractEnv(fence("json", JSON.stringify(taskOf("x"))), false);
	assert.ok(!("error" in bare) && bare.expert === null && !("program" in bare.task));
	// The last of each counts, whatever the fence is called; a block that defines neither is neither.
	const twice = extractEnv(`${reply("a")}${fence("json", JSON.stringify(taskOf("b")))}${fence("", `${ACT}# 2\n`)}${fence("py", "x = 1\n")}`, false); // biome-ignore format: one line
	assert.ok(!("error" in twice));
	assert.deepEqual([twice.instruction, twice.expert, twice.task.program], ["b", `${ACT}# 2\n`, undefined]);
	const { scene: _, ...without } = taskOf("x");
	assert.ok(!("error" in extractEnv(fence("json", JSON.stringify(without)), true)));
	const errors: [string, boolean, RegExp][] = [
		["nothing", false, /^the reply holds no fenced JSON block with the task$/],
		[fence("json", "{"), false, /^the reply's JSON block does not parse$/],
		[fence("json", "[]"), false, /^the task must be an object$/],
		[fence("json", '{"instruction": " "}'), false, /^the task has no instruction$/],
		[fence("json", '{"instruction": 3}'), false, /^the task has no instruction$/],
		[reply("x"), true, /^the task has a scene, and one was given: leave it out$/],
		[fence("json", JSON.stringify(without)), false, /^the task has no scene$/],
		[reply("x", { program: PROGRAM }, PROGRAM), false, /^the task has a program, and the reply holds another$/],
		[reply("x", {}, `${ACT}${"#".repeat(70_000)}\n`), false, /^the expert is \d+ bytes; at most 65536 are taken$/],
		[reply("x", { pad: "a".repeat(TASK_BYTES) }), false, new RegExp(`^the task is \\d+ bytes; at most ${TASK_BYTES} are taken$`)],
	]; // biome-ignore format: a table
	for (const [text, given, error] of errors) {
		const e = extractEnv(text, given);
		assert.ok("error" in e, String(error));
		assert.match(e.error, error);
	}
});

const side = (...won: boolean[]) => ({
	rate: won.filter(Boolean).length / won.length,
	mean_return: 1,
	episodes: won.map((success, seed) => ({ seed, steps: 10 + seed, success, broke: false, left: false, return: 1 })),
});

/** An admission's directory as the job writes it. */
function admission(dir: string, over: Partial<EnvAdmission> = {}, act: string | null = ACT, extra = {}) {
	const scene = JSON.stringify(SCENE);
	const task = JSON.stringify({ ...taskOf("Lift it."), scene: sha(scene), ...extra });
	mkdirSync(join(dir, "files", sha(scene).slice(0, 2)), { recursive: true });
	writeFileSync(join(dir, "files", sha(scene).slice(0, 2), sha(scene)), scene);
	writeFileSync(join(dir, "task.json"), task);
	if (act !== null) writeFileSync(join(dir, "expert.py"), act);
	const a: EnvAdmission = {
		format: 1, name: "lift", instruction: "Lift it.", task: { file: "task.json", sha256: sha(task) },
		scene_sha256: sha(scene), template: false, functions: [], horizon: 50, seed: 0, episodes: 2,
		thresholds: { min_expert: 0.8, max_random: 0 }, judge: false, expert_sha256: act === null ? null : sha(act),
		admitted: true, proven: act !== null,
		gates: { scene: true, reset: true, start: true, idle: true, random: true, ...(act === null ? {} : { expert: true }) },
		reasons: [], fixes: [], traces: [], idle: side(false, false), random: side(false, false),
		expert: act === null ? null : side(true, true), isolation: { uid: 60001, waiver: null }, mujoco: "3.3.0",
		agent: "gripper", actions: ["x"], observation: ["agent.x", "cup.z"], goal: ["cup held"], ...over,
	}; // biome-ignore format: one object
	writeFileSync(join(dir, "admission.json"), JSON.stringify(a));
	return a;
}
const REJECTED: Partial<EnvAdmission> = {
	admitted: false, proven: false, reasons: ["doing nothing reaches the goal, on 2 of 2 seeds"],
	gates: { scene: true, reset: true, start: true, idle: false }, random: null, expert: null, idle: side(true, true),
}; // biome-ignore format: one object

test("an admission is read only when it is consistent, and its files are the ones it names", (t) => {
	const work = tmp(t);
	const a = admission(join(work, "a"));
	const read = readEnvAdmission(join(work, "a"));
	assert.deepEqual(read.admission, a);
	assert.equal(read.scene, JSON.stringify(SCENE));
	assert.equal(read.expert, ACT);
	assert.equal(envAdmissionError(admission(join(work, "b"), REJECTED)), undefined);
	assert.equal(envAdmissionError(admission(join(work, "c"), {}, null)), undefined);
	assert.equal(readEnvAdmission(join(work, "c")).expert, null);
	const judged = { judge: true, gates: { expert: true }, idle: null, random: null };
	assert.equal(envAdmissionError(admission(join(work, "d"), judged)), undefined);

	const wrong: [unknown, string][] = [
		[null, "not an object"],
		[{ ...a, format: 2 }, "format is not 1"],
		[{ ...a, name: 1 }, "it names no task"],
		[{ ...a, instruction: "" }, "it names no task"],
		[{ ...a, task: { ...a.task, file: "other.json" } }, "task is not task.json with its SHA-256"],
		[{ ...a, task: { ...a.task, sha256: "x" } }, "task is not task.json with its SHA-256"],
		[{ ...a, scene_sha256: "x" }, "scene_sha256 is not a SHA-256"],
		[{ ...a, expert_sha256: "x" }, "expert_sha256 is not a SHA-256"],
		[{ ...a, functions: ["act"] }, "functions is not a list of the program's functions"],
		[{ ...a, horizon: 0 }, "horizon is not a count"],
		[{ ...a, episodes: 1.5 }, "episodes is not a count"],
		[{ ...a, thresholds: { min_expert: 1 } }, "thresholds are not two rates"],
		[{ ...a, isolation: null }, "isolation is missing"],
		[{ ...a, reasons: [1] }, "reasons or fixes is not a list of sentences"],
		[{ ...a, fixes: undefined }, "reasons or fixes is not a list of sentences"],
		[{ ...a, gates: { ...a.gates, other: true } }, "gates is not what each gate found"],
		[{ ...a, gates: { ...a.gates, idle: "yes" } }, "gates is not what each gate found"],
		[{ ...a, admitted: false }, "admitted disagrees with the gates or the reasons"],
		[{ ...a, reasons: ["no"] }, "admitted disagrees with the gates or the reasons"],
		[{ ...a, gates: { ...a.gates, idle: false } }, "admitted disagrees with the gates or the reasons"],
		[{ ...a, proven: false }, "proven disagrees with the expert's gate"],
		[{ ...a, idle: side(false) }, "idle is not one result per episode"],
		[{ ...a, random: { ...side(false, false), rate: 0.5 } }, "random is not one result per episode"],
		[{ ...a, expert: { ...side(true, true), mean_return: null } }, "expert is not one result per episode"],
		[{ ...a, gates: { scene: true, reset: true, start: true, idle: true, expert: true } }, "it was admitted without the gate random"],
		[{ ...a, proven: false, gates: { scene: true, reset: true, start: true, idle: true, random: true } }, "it was admitted without the gate expert"],
		[{ ...a, goal: undefined }, "it does not say who acts, what is seen and what is asked"],
		[{ ...a, traces: [{ who: "idle", shown: [{}] }] }, "traces is not a list of episodes"],
	]; // biome-ignore format: a table
	for (const [v, error] of wrong) assert.equal(envAdmissionError(v), error);

	assert.throws(() => readEnvAdmission(join(work, "none")), /no such file \(the admission job writes it last\)/);
	writeFileSync(join(work, "b", "admission.json"), "{");
	assert.throws(() => readEnvAdmission(join(work, "b")), /admission\.json: .*JSON/);
	writeFileSync(join(work, "b", "admission.json"), "{}");
	assert.throws(() => readEnvAdmission(join(work, "b")), /admission\.json: format is not 1/);
	writeFileSync(join(work, "a", "expert.py"), "other");
	assert.throws(() => readEnvAdmission(join(work, "a")), /expert\.py is not the expert .* names/);
	rmSync(join(work, "a", "expert.py"));
	assert.throws(() => readEnvAdmission(join(work, "a")), /expert\.py: no such file, though .* names it/);
	admission(join(work, "e"), { instruction: "Another." });
	assert.throws(() => readEnvAdmission(join(work, "e")), /is not the account of the task beside it/);
	admission(join(work, "f"), { scene_sha256: sha("other") });
	assert.throws(() => readEnvAdmission(join(work, "f")), /is not the account of the task beside it/);
});

test("an admitted task becomes a checker, an expert if it has one, and a task with them and its scene as parents", (t) => {
	const work = tmp(t);
	const scene = makeArtifact("scene", { n: 1 }, { pipeline: "infra/gen_scene" });
	admission(join(work, "a"), { functions: ["success"], expert: side(true, false) }, ACT, {
		program: PROGRAM,
		never: [{ on: ["cup", "world"] }],
	});
	const r = envRecords(join(work, "a"), readEnvAdmission(join(work, "a")), { idea: "x" }, [scene.id]);
	assert.deepEqual(
		[r.checker, r.expert, r.task].map((x) => [x?.kind, x?.produced_by.pipeline]),
		[["checker", "infra/gen_checker"], ["expert", "infra/gen_expert"], ["task", "infra/gen_task"]],
	); // biome-ignore format: a table
	assert.deepEqual(r.checker.body, { language: "goal", env: TASK_ENV_ID, goal: GOAL, never: [{ on: ["cup", "world"] }], success: PROGRAM, said: ["cup held"] }); // biome-ignore format: one line
	assert.deepEqual(r.task.parents, [r.checker.id, r.expert?.id, scene.id].sort());
	assert.ok(isSceneTask(r.task.body));
	assert.equal(r.task.body.scene, JSON.stringify(SCENE));
	assert.deepEqual(r.task.body.assets, { task: sha(r.task.body.task) });
	// Steps are of the episodes it won.
	assert.deepEqual([r.task.body.admission.expert_rate, r.task.body.admission.expert_steps, r.task.body.admission.random_rate], [0.5, 10, 0]); // biome-ignore format: one line

	admission(join(work, "b"), { functions: ["reward"] }, null, { program: PROGRAM });
	const bare = envRecords(join(work, "b"), readEnvAdmission(join(work, "b")));
	assert.equal(bare.expert, null);
	assert.deepEqual(bare.task.parents, [bare.checker.id]);
	assert.deepEqual([bare.checker.body.success, bare.checker.body.never], [null, []]);
	assert.deepEqual([bare.task.body.proven, bare.task.body.admission.expert_rate, bare.task.body.admission.expert_steps], [false, null, null]); // biome-ignore format: one line
	assert.ok(!isSceneTask({ env: "Reach-v0" }) && !isSceneTask({ env: TASK_ENV_ID }) && !isSceneTask(null));

	admission(join(work, "c"), REJECTED);
	assert.throws(
		() => envRecords(join(work, "c"), readEnvAdmission(join(work, "c"))),
		/was not admitted \(doing nothing/,
	);
	const judged = { judge: true, gates: { expert: true }, idle: null, random: null };
	admission(join(work, "d"), judged);
	const one = readEnvAdmission(join(work, "d"));
	assert.throws(() => envRecords(join(work, "d"), one), /an expert was judged there, not a task/);
	admission(join(work, "p"));
	const task = envRecords(join(work, "p"), readEnvAdmission(join(work, "p"))).task;
	const e = judgedExpert(join(work, "d"), one, task);
	assert.deepEqual([e.kind, e.parents], ["expert", [task.id]]);
	assert.throws(() => judgedExpert(join(work, "d"), one, r.task), /is not the task the expert was judged on/);
	admission(join(work, "f"), { ...judged, admitted: false, proven: false, gates: { expert: false }, reasons: ["too weak"], expert: side(false, false) }); // biome-ignore format: one line
	assert.throws(
		() => judgedExpert(join(work, "f"), readEnvAdmission(join(work, "f")), task),
		/did not pass \(too weak\)/,
	);
});

test("two tasks are the same whatever they are called, and another when who, where or what differs", () => {
	const s = (over: Record<string, unknown> = {}) => sameTask(JSON.stringify({ ...taskOf("a"), ...over }));
	assert.equal(s({ name: "other", instruction: "b", horizon: 9 }), s());
	assert.equal(s({ start: {}, never: [] }), s());
	assert.equal(s({ scene: { bodies: SCENE.bodies, world: SCENE.world, name: "table", version: 2 } }), s());
	const others = [
		{ scene: { ...SCENE, name: "x" } }, { agent: { type: "gripper", pos: [0, 0, 1] } }, { start: { "a/b": 1 } },
		{ goal: { held: "plate" } }, { never: [GOAL] }, { program: PROGRAM },
	]; // biome-ignore format: a table
	assert.equal(new Set([s(), ...others.map(s)]).size, 7);
});

test("a correction carries the reply, the reasons and what was seen; a line says what was found", (t) => {
	const work = tmp(t);
	const step = (over = {}) => ({
		step: 0,
		observation: [0.5, null],
		action: [1, null],
		reward: 0.25,
		goal: ["cup held: no"],
		...over,
	});
	const a = admission(join(work, "a"), {
		...REJECTED,
		fixes: ["raise the cup by 0.01"],
		traces: [
			{ who: "idle", seed: 0, broke: true, left: false, shown: [step(), step({ step: 4, action: null })] },
			{ who: "random", seed: 1, broke: false, left: true, shown: [] },
			{ who: "expert", seed: 1, broke: false, left: false, shown: [] },
		],
	});
	assert.equal(
		envEvidence(a),
		[
			"How the things could be parted:", "- raise the cup by 0.01", "",
			"An episode of nobody acting, a few of its steps:", "(observation: agent.x, cup.z)",
			"step 0: observation [0.5, not finite], action [1, not finite], reward 0.25", "  cup held: no",
			"step 4: observation [0.5, not finite]", "  cup held: no", "It ended because something of never held.", "",
			"An episode of a random policy, a few of its steps:", "It ended because a thing left the world or the simulation broke.", "",
			"An episode of your expert, a few of its steps:",
		].join("\n"),
	); // biome-ignore format: one list
	assert.equal(envEvidence(admission(join(work, "b"))), null);
	const c = envCorrection("PROMPT", " REPLY ", "why", "SEEN");
	assert.match(
		c,
		/^PROMPT\n\n# Your last reply\nREPLY\n\nIt was not admitted\. Reason: why\nSEEN\n\nBegin with what these numbers show/,
	);
	assert.doesNotMatch(envCorrection("P", "R", "why", null), /numbers show/);
	const long = envCorrection("P", "R".repeat(50 << 10), "why", "S".repeat(100 << 10));
	assert.match(long, /\(It is too long to be shown here\.\)\n\nIt was not admitted/);
	assert.ok(Buffer.byteLength(long) < 30 << 10);
	assert.equal(
		envLine(a),
		"not admitted: expert not tried, random not tried (doing nothing reaches the goal, on 2 of 2 seeds)",
	);
	assert.equal(envLine(admission(join(work, "c"))), "admitted: expert 100%, random 0%");
	assert.equal(envLine(admission(join(work, "d"), {}, null)), "admitted, not proven: expert not tried, random 0%");
	assert.equal(envLine(admission(join(work, "e"), { judge: true, gates: { expert: true }, idle: null, random: null })), "admitted: expert 100%"); // biome-ignore format: one line
});

/** A stand-in for the job, which goes by the instruction ("idle", "refuse", "unisolated", "crash", "late"), and for pi. */
function standIns(work: string) {
	const python = join(work, "python");
	writeFileSync(
		python,
		`#!/usr/bin/env node
const fs = require("node:fs"), path = require("node:path"), crypto = require("node:crypto");
const a = process.argv.slice(2);
fs.appendFileSync(${JSON.stringify(join(work, "calls"))}, JSON.stringify(a) + "\\n");
const arg = (n) => (a.includes(n) ? a[a.indexOf(n) + 1] : undefined), read = (f) => fs.readFileSync(f, "utf8");
const end = (code, why) => { console.error("scenes.task_gen: " + why); process.exit(code); };
if (a.includes("--describe")) {
	if (read(arg("--scene")).includes("broken")) end(4, "the scene is none");
	console.log(JSON.stringify(${JSON.stringify(DESCRIBED)})); process.exit(0);
}
const task = JSON.parse(read(arg("--task"))), say = task.instruction, judge = a.includes("--judge");
if (say.includes("refuse")) end(4, "goal: there is no spoon");
if (say.includes("unisolated")) end(3, "a program from a model is refused: no sandbox uid");
if (say.includes("crash")) end(1, "No module named 'mujoco'");
if (say.includes("late")) { const t = Date.now(); while (Date.now() - t < 1100); process.exit(1); }
const sha = (b) => crypto.createHash("sha256").update(b).digest("hex"), out = arg("--out");
if (arg("--scene")) task.scene = JSON.parse(read(arg("--scene")));
const kept = judge ? null : JSON.stringify(task.scene);
const scene = judge ? task.scene : sha(kept);
const store = path.join(out, "files", scene.slice(0, 2)); fs.mkdirSync(store, { recursive: true });
fs.writeFileSync(path.join(store, scene), judge ? read(path.join(arg("--store"), scene.slice(0, 2), scene)) : kept);
const text = judge ? read(arg("--task")) : JSON.stringify({ ...task, scene });
fs.writeFileSync(path.join(out, "task.json"), text);
const act = arg("--expert") && read(arg("--expert"));
if (act) fs.writeFileSync(path.join(out, "expert.py"), act);
const n = Number(arg("--episodes")), first = Number(arg("--seed"));
const side = (won) => ({ rate: won ? 1 : 0, mean_return: 0, episodes: Array.from({ length: n }, (_, k) => ({ seed: first + k, steps: 7, success: won, broke: false, left: false, return: 0 })) });
const bad = say.includes("idle"), weak = !!act && act.includes("# weak"), ok = !bad && !weak;
const gates = judge ? { expert: !weak } : bad ? { scene: true, reset: true, start: true, idle: false }
	: { scene: true, reset: true, start: true, idle: true, random: true, ...(act ? { expert: !weak } : {}) };
fs.writeFileSync(path.join(out, "admission.json"), JSON.stringify({ format: 1, name: task.name, instruction: say,
	task: { file: "task.json", sha256: sha(text) }, scene_sha256: scene, template: false,
	functions: ["reward", "success"].filter((f) => (task.program ?? "").includes("def " + f)), horizon: task.horizon,
	seed: first, episodes: n, thresholds: { min_expert: 0.8, max_random: 0 }, judge, expert_sha256: act ? sha(act) : null,
	admitted: ok, proven: ok && !!act, gates, reasons: bad ? ["doing nothing reaches the goal"] : weak ? ["the expert is weak"] : [], fixes: [],
	traces: bad ? [{ who: "idle", seed: first, broke: false, left: false, shown: [{ step: 0, observation: [1, 2], action: null, reward: 0, goal: ["cup held: yes"] }] }] : [],
	idle: judge ? null : side(bad), random: judge || bad ? null : side(false), expert: act && !bad ? side(!weak) : null,
	isolation: { uid: 60001, waiver: null }, mujoco: "3.3.0", agent: "gripper", actions: ["x"], observation: ["agent.x", "cup.z"], goal: ["cup held"] }));
`,
	);
	chmodSync(python, 0o755);
	const pi = join(work, "pi");
	mkdirSync(join(work, "replies"));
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
	const calls = () => readFileSync(join(work, "calls"), "utf8").trim().split("\n").map((l) => JSON.parse(l) as string[]); // biome-ignore format: one line
	const asked = (n: number) => JSON.parse(readFileSync(join(work, "replies", `asked${n}.json`), "utf8")) as string[];
	return { python, pi, calls, asked };
}

const run = (args: string[], env: Record<string, string> = {}) =>
	spawnSync(process.execPath, ["--experimental-strip-types", "--no-warnings", SCRIPT, ...args], {
		encoding: "utf8",
		env: { ...process.env, PI_EMBODIED_DIRS_RECORDS: "", PI_EMBODIED_RL_PYTHON: "", PI_EMBODIED_PI: "", ...env },
	});
const proposals = (work: string, name: string, files: Record<string, string>) => {
	const dir = join(work, name);
	mkdirSync(dir);
	for (const [f, text] of Object.entries(files)) writeFileSync(join(dir, `${f}.md`), text);
	return dir;
};
const at = (call: string[], name: string) => call[call.indexOf(name) + 1];

test("gen-env.mjs: a model proposes through pi; a reply that does not stand goes back with what was seen, on new seeds", (t) => {
	const work = tmp(t);
	const { python, pi, calls, asked } = standIns(work);
	const replies = [
		reply("Lift it, idle."),
		reply("Lift it."),
		reply("Lift it again."),
		"no task",
		reply("Push it.", { goal: { moved: "cup", by: 0.1 } }, PROGRAM),
	];
	for (const [i, text] of replies.entries()) writeFileSync(join(work, "replies", `${i}.md`), text);
	const [store, dir] = [join(work, "store"), join(work, "gen")];
	const r = run([dir, "--idea", "lift", "--model", "selfhost/qwen", "--thinking", "low", "--samples", "3", "--episodes", "2", "--corrections", "1",
		"--max-random", "0.1", "--settle", "1", "--python", python, "--store", store], { PI_EMBODIED_PI: pi }); // biome-ignore format: one call
	assert.equal(r.status, 0, r.stderr);
	const gen = JSON.parse(readFileSync(join(dir, "gen.json"), "utf8"));
	type S = { status: string; proven: boolean; instruction: string; corrected: string[]; error: string | null };
	assert.deepEqual(gen.samples.map((s: S) => [s.status, s.proven, s.instruction, s.corrected.length, s.error]), [
		["admitted", true, "Lift it.", 1, null],
		["refused", false, null, 1, "the reply holds no fenced JSON block with the task"],
		["admitted", false, "Push it.", 0, null],
	]); // biome-ignore format: a table
	assert.deepEqual(gen.samples[0].corrected, ["doing nothing reaches the goal"]);
	assert.deepEqual(gen.samples[1].corrected, ["it is the same task as sample 0"]);
	assert.deepEqual(gen.proposer, { kind: "model", model: "selfhost/qwen" });
	assert.ok(!("seen" in gen.samples[0]));
	// The questions.
	assert.deepEqual(asked(0).slice(0, 8), ["-p", "--no-session", "--no-tools", "--no-extensions", "--no-skills", "--no-context-files", "--model", "selfhost/qwen"]); // biome-ignore format: one line
	assert.equal(at(asked(0), "--system-prompt"), SYSTEM_PROMPT);
	assert.equal(at(asked(0), "--thinking"), "low");
	assert.match(asked(1).at(-1) as string, /Reason: doing nothing reaches the goal\n[\s\S]*cup held: yes/);
	assert.match(asked(2).at(-1) as string, /exist already \(propose a different one\):\n- Lift it\.\n/);
	assert.match(asked(4).at(-1) as string, /exist already/);
	// The jobs: each correction on seeds the last admission did not have.
	const jobs = calls();
	assert.deepEqual(jobs[0].slice(0, 2), ["-m", "pi_embodied_services.scenes.task_gen"]);
	assert.deepEqual(
		jobs.map((j) => at(j, "--seed")),
		["0", "2", "0", "0"],
	);
	assert.deepEqual(
		[at(jobs[0], "--episodes"), at(jobs[0], "--max-random"), at(jobs[0], "--settle")],
		["2", "0.1", "1"],
	);
	assert.ok(!jobs[0].includes("--scene") && !jobs[0].includes("--store"));
	// The folder and the store.
	assert.deepEqual(readdirSync(join(dir, "0")).sort(), ["act-1.py", "act.py", "admission", "admission-1", "prompt-1.md", "prompt.md", "reply-1.md", "reply.md", "task-1.json", "task.json"]); // biome-ignore format: one line
	const { records, train } = gen.samples[0];
	const task = readArtifact(store, records.task);
	assert.deepEqual(task.parents, [records.checker, records.expert].sort());
	assert.deepEqual((task.produced_by as { params?: unknown }).params, {
		proposer: { kind: "model", model: "selfhost/qwen" },
		idea: "lift",
	});
	assert.match(
		train,
		/--env PiTask-v0 --import pi_embodied_services\.scenes\.task_env --kwargs '\{"task":".*\/0\/admission-1\/task\.json"\}' --python /,
	);
	assert.ok(r.stderr.includes(`train on it: ${train}`));

	// The store's task is refused again in another run, and with --scene its instruction is told.
	const props = proposals(work, "again", { "0": reply("Lift it once more.") });
	const again = run([
		join(work, "gen2"),
		"--proposals",
		props,
		"--corrections",
		"0",
		"--python",
		python,
		"--store",
		store,
		"--text",
	]);
	assert.deepEqual(
		[again.status, again.stdout],
		[1, `0 refused: Lift it once more. (it is the same task as ${records.task})\n`],
	);
});

test("gen-env.mjs --scene: every proposal is for the scene given, by file or by record, and that record is a parent", (t) => {
	const work = tmp(t);
	const { python, pi, calls, asked } = standIns(work);
	const [store, file, assets] = [join(work, "store"), join(work, "scene.json"), join(work, "assets")];
	mkdirSync(assets);
	writeFileSync(file, JSON.stringify(SCENE));
	const given = (instruction: string, over: Record<string, unknown> = {}) =>
		reply(instruction, { scene: undefined, ...over });
	const scene = writeArtifact(store, makeArtifact("scene", { spec: SCENE }, { pipeline: "infra/gen_scene" })).record;
	const props = proposals(work, "props", {
		"0": given("Lift it.", { agent: { type: "gripper", pos: [0, 0, 1] } }),
		"1": given("Turn it.", { agent: { type: "robot" } }),
		"2": reply("Push it."),
	});
	const r = run([join(work, "a"), "--proposals", props, "--scene", scene.id, "--agent", "gripper", "--assets", assets, "--samples", "9",
		"--corrections", "0", "--python", python, "--store", store, "--text"]); // biome-ignore format: one call
	assert.equal(r.status, 0, r.stderr);
	assert.equal(
		r.stdout,
		"0 admitted: Lift it.\n1 refused: Turn it. (the agent is the gripper, as --agent says)\n2 refused (the task has a scene, and one was given: leave it out)\n",
	);
	const [describe, job, ...rest] = calls();
	assert.equal(rest.length, 0);
	assert.ok(
		describe.includes("--describe") && at(describe, "--agent") === "gripper" && at(describe, "--store") === assets,
	);
	assert.equal(at(job, "--scene"), join(work, "a", "scene.json"));
	assert.equal(at(job, "--store"), assets);
	assert.deepEqual(JSON.parse(readFileSync(join(work, "a", "0", "task.json"), "utf8")).agent, {
		type: "gripper",
		pos: [0, 0, 1],
	});
	const gen = JSON.parse(readFileSync(join(work, "a", "gen.json"), "utf8"));
	assert.equal(gen.scene, scene.id);
	assert.ok(readArtifact(store, gen.samples[0].records.task).parents.includes(scene.id));

	// A file with the same scene: the model is told the scene and what the store has for it, not what it has for others.
	writeFileSync(join(work, "replies", "0.md"), given("Tip it.", { goal: { upright: "cup" } }));
	const other = proposals(work, "other", { "0": reply("Elsewhere.", { scene: { ...SCENE, name: "bench" } }) });
	assert.equal(run([join(work, "b"), "--proposals", other, "--python", python, "--store", store]).status, 0);
	const m = run([
		join(work, "c"),
		"--model",
		"m/x",
		"--pi",
		pi,
		"--scene",
		file,
		"--samples",
		"1",
		"--python",
		python,
		"--store",
		store,
	]);
	assert.equal(m.status, 0, m.stderr);
	const prompt = asked(0).at(-1) as string;
	assert.match(
		prompt,
		/The scene is given\.[\s\S]*- cup: free[\s\S]*exist already \(propose a different one\):\n- Lift it\.\n\nWrite/,
	);
	assert.doesNotMatch(prompt, /Elsewhere/);
	// A named agent is put into a task that names none.
	const plain = proposals(work, "plain", { "0": given("Drop it.", { goal: { touch: ["cup", "world"] } }) });
	const n = run([join(work, "n"), "--proposals", plain, "--scene", file, "--agent", "robot", "--python", python]);
	assert.equal(n.status, 0, n.stderr);
	assert.deepEqual(JSON.parse(readFileSync(join(work, "n", "0", "task.json"), "utf8")).agent, { type: "robot" });
	// Without a named agent, none is put into the task.
	assert.ok(!("agent" in JSON.parse(readFileSync(join(work, "c", "0", "task.json"), "utf8"))));

	const broken = join(work, "broken.json");
	writeFileSync(broken, '{"broken": 1}');
	const b = run([join(work, "d"), "--proposals", props, "--scene", broken, "--python", python]);
	assert.deepEqual([b.status, b.stderr], [1, `gen-env: --scene ${broken}: the scene is none\n`]);
});

test("gen-env.mjs: a task without an expert is not proven; a refusal goes on, a host that cannot do it stops the run", (t) => {
	const work = tmp(t);
	const { python, calls } = standIns(work);
	const props = proposals(work, "props", {
		"0": fence("json", JSON.stringify(taskOf("Lift it."))),
		"1": reply("refuse"),
		"1-1": reply("late"),
		"1-2": reply("idle"),
		"2": reply("Push it.", { goal: { touch: ["cup", "agent"] } }, `${ACT}# weak\n`),
	});
	const r = run([join(work, "a"), "--proposals", props, "--timeout", "1", "--python", python, "--text"]);
	assert.equal(r.status, 0, r.stderr);
	assert.equal(r.stdout, "0 admitted, not proven: Lift it.\n1 rejected: idle\n2 rejected: Push it.\n");
	const gen = JSON.parse(readFileSync(join(work, "a", "gen.json"), "utf8"));
	assert.deepEqual(gen.samples[1].corrected, [
		"goal: there is no spoon",
		"it was not tried in 1 s: use fewer shapes or a shorter horizon",
	]);
	assert.equal(gen.samples[0].records, null, "no store, no record");
	assert.deepEqual(gen.samples[2].admission.gates.expert, false);
	assert.ok(!calls()[0].includes("--expert"));
	for (const [why, end] of [
		["unisolated", "a program from a model is refused: no sandbox uid"],
		["crash", "the admission job exited 1: No module named 'mujoco'"],
	]) {
		const p = proposals(work, why, { "0": reply(why), "1": reply("Lift it.") });
		const stopped = run([join(work, `out-${why}`), "--proposals", p, "--python", python]);
		assert.deepEqual([stopped.status, stopped.stderr], [1, `gen-env: ${end}\n`]);
	}
	const none = run([join(work, "none"), "--proposals", proposals(work, "empty", {}), "--python", python, "--text"]);
	assert.deepEqual([none.status, none.stdout], [1, "\n"]);
});

test("gen-env.mjs --judge: another expert on an admitted task, kept under its record; one that fails is not", (t) => {
	const work = tmp(t);
	const { python, calls } = standIns(work);
	const store = join(work, "store");
	const props = proposals(work, "props", { "0": reply("Lift it."), "1": reply("idle", { goal: { upright: "cup" } }) });
	assert.equal(
		run([join(work, "a"), "--proposals", props, "--corrections", "0", "--python", python, "--store", store]).status,
		0,
	);
	const task = JSON.parse(readFileSync(join(work, "a", "gen.json"), "utf8")).samples[0].records.task as string;
	const [good, weak, from] = [join(work, "good.py"), join(work, "weak.py"), join(work, "a", "0", "admission")];
	writeFileSync(good, `${ACT}# mine\n`);
	writeFileSync(weak, `${ACT}# weak\n`);
	const base = ["--judge", from, "--python", python, "--store", store];
	const r = run([
		join(work, "j"),
		...base,
		"--expert",
		good,
		"--task",
		task,
		"--episodes",
		"3",
		"--seed",
		"9",
		"--min-expert",
		"1",
		"--text",
	]);
	assert.deepEqual([r.status, r.stdout], [0, "admitted: expert 100%\n"], r.stderr);
	const id = /stored (expert-\S+) in/.exec(r.stderr)?.[1] as string;
	assert.deepEqual(readArtifact(store, id).parents, [task]);
	const job = calls().at(-1) as string[];
	assert.deepEqual([at(job, "--store"), at(job, "--episodes"), at(job, "--seed"), at(job, "--min-expert")], [join(from, "files"), "3", "9", "1"]); // biome-ignore format: one line
	assert.ok(job.includes("--judge") && at(job, "--task") === join(from, "task.json"));
	const before = readdirSync(join(store, "expert")).length;
	const w = run([join(work, "w"), ...base, "--expert", weak, "--task", task]);
	assert.equal(w.status, 1);
	assert.equal(JSON.parse(w.stdout).proven, false);
	assert.equal(readdirSync(join(store, "expert")).length, before);
	// Without --task it is judged and not kept.
	assert.equal(run([join(work, "k"), ...base, "--expert", good]).status, 0);
	assert.equal(readdirSync(join(store, "expert")).length, before);
	const refused = (args: string[], why: RegExp) => {
		const x = run(args);
		assert.equal(x.status, 1, args.join(" "));
		assert.match(x.stderr, why);
	};
	refused([join(work, "j"), ...base, "--expert", good], /admission\.json already exists/);
	refused([join(work, "x"), ...base], /--judge needs --expert/);
	refused([join(work, "x"), ...base, "--expert", good, "--samples", "2"], /--samples is not for --judge/);
	refused(
		[join(work, "x"), "--judge", from, "--python", python, "--expert", good, "--task", task],
		/--task names a record: it needs --store/,
	);
	refused(
		[join(work, "x"), "--judge", join(work, "a", "1", "admission"), "--python", python, "--expert", good],
		/the task was not admitted/,
	);
});

test("gen-env.mjs: usage errors name what is wrong before anything is made", (t) => {
	const work = tmp(t);
	const { python } = standIns(work);
	const props = proposals(work, "props", { "0": reply("Lift it.") });
	const base = [join(work, "x"), "--proposals", props, "--python", python];
	const cases: [string[], RegExp][] = [
		[[], /^gen-env: usage:/],
		[[join(work, "x")], /name one of --model/],
		[[...base, "--model", "a/b"], /name one of --model/],
		[[...base, "--thinking", "low"], /--thinking is the model's: it needs --model/],
		[[...base, "--expert", "a.py"], /--expert is for judging an expert: it needs --judge/],
		[[...base, "--task", "task-1"], /--task is for judging an expert/],
		[[...base, "--agent", "gripper"], /--agent is gripper or robot, who acts in the scene --scene gives/],
		[[...base, "--scene", "s", "--agent", "hand"], /--agent is gripper or robot/],
		[[...base, "--samples", "0"], /--samples must be a whole number from 1 to 1000, not 0/],
		[[...base, "--corrections", "4"], /--corrections must be a whole number from 0 to 3/],
		[[...base, "--episodes", "2.5"], /--episodes must be a whole number from 1 to 200/],
		[[...base, "--seed", "x"], /--seed must be a whole number/],
		[[...base, "--max-random", "1.5"], /--max-random must be a rate in \[0, 1\]/],
		[[...base, "--min-expert", ""], /--min-expert must be a rate/],
		[[...base, "--settle", "0"], /--settle must be a number in/],
		[[...base, "--timeout", "0"], /--timeout must be a number of seconds/],
		[[...base, "--assets", join(work, "none")], /--assets .* is not a directory/],
		[[join(work, "x"), "--proposals", join(work, "none")], /--proposals .* is not a directory/],
		[[...base, "--scene", join(work, "none.json")], /is neither a file nor the id of a scene record/],
		[[...base, "--scene", "scene-0000000000000000"], /--scene names a record: it needs --store/],
		[[...base, "--other"], /Unknown option '--other'/],
	];
	for (const [args, why] of cases) {
		const r = run(args);
		assert.equal(r.status, 1, args.join(" "));
		assert.match(r.stderr, why);
	}
	assert.ok(!existsSync(join(work, "x")));
	const first = run([...base, "--text"]);
	assert.equal(first.status, 0, first.stderr);
	assert.match(run(base).stderr, /gen\.json already exists/);
	assert.ok(dirname(SCRIPT).endsWith("scripts"));
});
