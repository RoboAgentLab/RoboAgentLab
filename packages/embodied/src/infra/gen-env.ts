/**
 * `infra/gen_task` on a scene: a proposer (a planner model, or a folder of replies standing in for one) writes a task as
 * one JSON object, with its scene or for one it is given: who acts, where things start, the goal as relations between
 * things, and what must never be (the services' `scenes/task.py` and `scenes/goals.py`, which state both formats and are
 * the authority on them). What data cannot say comes as Python functions, and an expert as an `act(obs, step)`. The
 * admission job (`python -m pi_embodied_services.scenes.task_gen`) runs each of these programs in a process and under a
 * uid of its own and admits the task by its gates. This module holds the prompt, the reply's parsing, the reader of an
 * admission's directory and the records an admitted task becomes.
 *
 * A task for an environment that exists, with a checker over finished episodes, is ./gen-task.ts's.
 */

import { createHash } from "node:crypto";
import { existsSync, readFileSync } from "node:fs";
import { join } from "node:path";
import { LIMITS, SPEC_BYTES } from "./gen-scene.ts";
import { ACT } from "./gen-task.ts";
import { type Artifact, makeArtifact } from "./records.ts";
import { PROGRAM_BYTES } from "./reward-loop.ts";

/** The gymnasium environment a task file makes, and the module whose import registers it. */
export const TASK_ENV_ID = "PiTask-v0";
export const TASK_ENV_MODULE = "pi_embodied_services.scenes.task_env";
/** The longest task file: the services' number. */
export const TASK_BYTES = 2 * SPEC_BYTES;
export const FUNCTIONS = ["reward", "success", "observe", "reset"] as const;
/** The gates of an admission, in their order. */
export const GATES = ["scene", "reset", "start", "idle", "random", "expert", "reward"] as const;

const SHA = /^[0-9a-f]{64}$/;
const isObject = (v: unknown): v is Record<string, unknown> => !!v && typeof v === "object" && !Array.isArray(v);
const isNumber = (v: unknown): v is number => typeof v === "number" && Number.isFinite(v);
const isStrings = (v: unknown): v is string[] => Array.isArray(v) && v.every((s) => typeof s === "string");
const sha256 = (b: Buffer | string) => createHash("sha256").update(b).digest("hex");

export const SYSTEM_PROMPT = [
	"You design robot manipulation tasks in a physics simulator (MuJoCo), in the manner of a benchmark author.",
	"Reply with one fenced ```json block holding the task, then, if you can, one ```python block with an expert that does it:",
	'{"version": 1, "name": "<lower_case_name>", "instruction": "<one sentence>", "scene": <scene spec>, "agent": {"type": "gripper", "pos": [x, y, z]}, "start": {"<asset>/<joint>": <value or [low, high]>}, "goal": <goal>, "never": [<goal>, ...], "horizon": <steps>}',
	"Leave scene out when a scene is given below. agent, start and never may be left out. A step is 0.05 s.",
	"The agent is the scene's robot when it has one (one action number per joint), or a gripper that floats: five numbers in [-1, 1], x, y and z (up to 2 cm a step), the turn about the vertical (0.15 rad) and the fingers (more than 0 opens, less closes). They change where the agent is driven to; zeros hold still. The gripper's point is between its fingertips; the fingers close along y, open 10 cm at most, and stand 6 cm above the point.",
	'A scene spec is {"version": 2, "name": "<name>", "world": {"size": [x, y, z]}, "bodies": [<body>, ...], "assets": [<asset>, ...]}; the world is centred on the origin in x and y and stands on the ground z = 0.',
	'A body is {"name": "<name>", "fixed": false, "geoms": [<geom>, ...]} with "pos": [x, y, z] or "place": {"on": "<body, asset or world>", "at": [x, y], "yaw": r}; at is measured from the middle of what it stands on.',
	'A geom is one of {"type": "box", "size": [x, y, z]}, {"type": "sphere", "radius": r}, {"type": "cylinder", "radius": r, "length": l}, {"type": "capsule", "radius": r, "length": l}, with optional "pos" and "quat" in the body\'s frame, "mass" (kg), "friction" and "rgba". Sizes are whole, in metres.',
	'An asset has joints: {"name": "<name>", "pos": [x, y, z], "spec": {"version": 1, "name": "<name>", "mount": "mounted" or "standing", "links": [{"name": "<link>", "geoms": [...]}], "joints": [{"name": "<joint>", "parent": "<link>", "child": "<link>", "type": "hinge" or "slide", "axis": [x, y, z], "origin": [x, y, z], "range": [low, high]}]}}.',
	'A scene may differ from episode to episode: add "variants": {"scatter": [{"name": "<body>", "on": "<body>", "region": [[x, y], [x, y]]}], "set": [{"at": "bodies/<body>/geoms/0/friction", "uniform": [low, high]}]} and give a scattered body no pos or place.',
	LIMITS,
	"A goal is one of:",
	'{"on": [a, b]}, {"in": [a, b]}, {"touch": [a, b]}, {"held": a}, {"near": [a, b or [x, y, z]], "within": m, "axes": "xy"}, {"joint": "<asset>/<joint>", "above": v, "below": v}, {"moved": a, "by": m, "along": [x, y, z]}, {"upright": a, "within": rad}, {"still": a, "under": m/s},',
	'{"all": [...]}, {"any": [...]}, {"not": goal}, {"order": [first, then, ...]}, {"for": seconds, "goal": goal}.',
	'a and b are names of the scene; a link of an asset is <asset>/<link>, the ground is world and the agent is agent. on means that b bears a, held that the agent alone does; each counts once it has been so for 0.2 s, or for the seconds of an optional "lasting" beside it: {"held": a, "lasting": 1}.',
	'What a goal cannot say may come in one more ```python block that defines some of reward(state, action) -> float, success(state) -> bool, observe(state) -> list of numbers and reset(state, draws) -> {"things": {name: {"pos": [...], "quat": [...]}}, "joints": {name: value}}. state is a dict: agent (pos, quat, joints, open), things by name (pos, quat, vel, spin, box, weight, start), joints by name (pos, speed), touch, step and time. draws are 32 random numbers in [0, 1). success is asked beside the goal, and both must hold. Prefer a goal.',
	"The expert is act(obs, step): the action, a list of numbers, for the observation obs (a numpy array) at step `step`; it keeps nothing between calls. The observation is, for the gripper, x, y, z, sin and cos of its turn, how far it is open, and its velocity (3); for a robot its joints, their speeds and its last link's place (3); then for every body and asset that is not fixed pos (3), quat (4) and velocity (3), bodies first, in their order; then each joint of an asset with its speed; then what the goal remembers: one number in [0, 1] for each on, held, order and for in it, how far it has come. In a scene with variants the fixed ones are in it too, without a velocity.",
	"Programs may import math and numpy only.",
	"The task is kept only when its scene stands still, the goal does not hold at the start, neither doing nothing nor a random policy reaches it, and your expert does, from several seeds.",
].join("\n");

/** What the job says of a scene that is given (`--describe`): what a goal can name and what an expert sees. */
export type Described = {
	agent: string;
	world: number[];
	things: Record<string, { free: boolean; links: string[]; pos: number[]; box: number[][] }>;
	joints: Record<string, { range: number[] | null; at: number }>;
	actions: string[];
	observation: string[];
	first: number[];
	template: boolean;
};

/** The prompt of one proposal: the scene if one was given, the idea, the tasks there are and the last that were none. */
export function envPrompt(
	idea: string | null,
	scene: Described | null,
	known: string[],
	rejected: { instruction: string; reason: string }[] = [],
): string {
	const parts = [`Task: ${idea?.trim() || "propose a new manipulation task."}`];
	if (scene) {
		const box = (b: number[][]) => `[${b[0].join(", ")}] to [${b[1].join(", ")}]`;
		parts.push(
			"",
			`The scene is given${scene.template ? ", and differs from episode to episode; this is one of its episodes" : ""}. The world is ${scene.world.join(" x ")} m. Its things (the box is in the thing's own frame):`,
			...Object.entries(scene.things).map(
				([n, t]) =>
					`- ${n}: ${t.free ? "free" : "fixed"}, at [${t.pos.join(", ")}], box ${box(t.box)}${t.links.length ? `, links ${t.links.map((l) => `${n}/${l}`).join(", ")}` : ""}`,
			),
			...Object.entries(scene.joints).map(
				([n, j]) => `- joint ${n}: at ${j.at}${j.range ? `, range [${j.range.join(", ")}]` : ""}`,
			),
			"",
			`The agent is the ${scene.agent}. An action is [${scene.actions.join(", ")}].`,
			"The observation, with its values at the start of an episode:",
			...scene.observation.map((l, i) => `${i}: ${l} = ${scene.first[i]}`),
			"What the goal remembers comes after these, one number for each on, held, order and for in it.",
		);
	}
	if (known.length)
		parts.push("", "Tasks that exist already (propose a different one):", ...known.map((t) => `- ${t}`));
	if (rejected.length)
		parts.push("", "Tasks proposed before that were not admitted:", ...rejected.slice(-3).map((r) => `- ${r.instruction} (${r.reason})`)); // biome-ignore format: one list
	parts.push("", `Write the task${scene ? ", without a scene" : " with its scene"}, and the expert.`);
	return parts.join("\n");
}

export type EnvProposal = { task: Record<string, unknown>; text: string; instruction: string; expert: string | null };

const defines = (block: string, name: string) => new RegExp(`^def\\s+${name}\\s*\\(`, "m").test(block);

/** The task in a reply: its last JSON block, with the block of functions as its `program`, and the expert; else an error. */
export function extractEnv(reply: string, given: boolean): EnvProposal | { error: string } {
	const blocks = [...reply.matchAll(/```[ \t]*([A-Za-z]*)[ \t]*\r?\n([\s\S]*?)```/g)].map((m) => ({
		lang: m[1].toLowerCase(),
		body: m[2],
	}));
	const json = blocks.filter((b) => b.lang === "json").at(-1);
	if (!json) return { error: "the reply holds no fenced JSON block with the task" };
	let task: unknown;
	try {
		task = JSON.parse(json.body);
	} catch {
		return { error: "the reply's JSON block does not parse" };
	}
	if (!isObject(task)) return { error: "the task must be an object" };
	if (typeof task.instruction !== "string" || !task.instruction.trim())
		return { error: "the task has no instruction" };
	if (given && "scene" in task) return { error: "the task has a scene, and one was given: leave it out" };
	if (!given && !isObject(task.scene)) return { error: "the task has no scene" };
	const code = blocks.filter((b) => b.lang === "python" || b.lang === "py" || b.lang === "");
	const expert = code.filter((b) => defines(b.body, "act")).at(-1);
	const program = code.filter((b) => b !== expert && FUNCTIONS.some((f) => defines(b.body, f))).at(-1);
	if (program) {
		if ("program" in task) return { error: "the task has a program, and the reply holds another" };
		task.program = `${program.body.trimEnd()}\n`;
	}
	const out = expert ? `${expert.body.trimEnd()}\n` : null;
	if (out !== null && Buffer.byteLength(out) > PROGRAM_BYTES)
		return { error: `the expert is ${Buffer.byteLength(out)} bytes; at most ${PROGRAM_BYTES} are taken` };
	const text = `${JSON.stringify(task, null, 2)}\n`;
	if (Buffer.byteLength(text) > TASK_BYTES)
		return { error: `the task is ${Buffer.byteLength(text)} bytes; at most ${TASK_BYTES} are taken` };
	return { task, text, instruction: task.instruction.trim(), expert: out };
}

type Step = {
	step: number;
	observation: (number | null)[];
	action: (number | null)[] | null;
	reward: number;
	goal: string[];
};
export type EnvTrace = { who: string; seed: number; broke: boolean; left: boolean; shown: Step[] };
export type EnvSide = {
	rate: number;
	mean_return: number;
	episodes: { seed: number; steps: number; success: boolean; broke: boolean; left: boolean; return: number }[];
};
/** An admission's `admission.json`, as the job writes it. What needs a scene that stands is missing where none did. */
export type EnvAdmission = {
	format: 1;
	name: string;
	instruction: string;
	task: { file: string; sha256: string };
	scene_sha256: string;
	template: boolean;
	functions: string[];
	horizon: number;
	seed: number;
	episodes: number;
	thresholds: { min_expert: number; max_random: number };
	judge: boolean;
	expert_sha256: string | null;
	admitted: boolean;
	/** Whether an expert showed that it can be done. */
	proven: boolean;
	gates: Partial<Record<(typeof GATES)[number], boolean>>;
	reasons: string[];
	fixes: string[];
	traces: EnvTrace[];
	idle: EnvSide | null;
	random: EnvSide | null;
	expert: EnvSide | null;
	isolation: { uid: number | null; waiver: string | null };
	mujoco?: string;
	agent?: string;
	actions?: string[];
	observation?: string[];
	goal?: string[];
};

const isSide = (v: unknown, episodes: number): boolean =>
	isObject(v) &&
	isNumber(v.rate) &&
	isNumber(v.mean_return) &&
	Array.isArray(v.episodes) &&
	v.episodes.length === episodes &&
	v.episodes.every((e) => isObject(e) && typeof e.success === "boolean" && Number.isInteger(e.steps)) &&
	Math.abs(v.rate - v.episodes.filter((e) => e.success).length / episodes) < 1e-9;

/** What is wrong with an `admission.json`'s content, or undefined. */
export function envAdmissionError(v: unknown): string | undefined {
	if (!isObject(v)) return "not an object";
	const a = v as unknown as EnvAdmission;
	if (a.format !== 1) return "format is not 1";
	if (typeof a.name !== "string" || typeof a.instruction !== "string" || !a.instruction) return "it names no task";
	if (!isObject(a.task) || a.task.file !== "task.json" || !SHA.test(String(a.task.sha256)))
		return "task is not task.json with its SHA-256";
	if (!SHA.test(String(a.scene_sha256))) return "scene_sha256 is not a SHA-256";
	if (a.expert_sha256 !== null && !SHA.test(String(a.expert_sha256))) return "expert_sha256 is not a SHA-256";
	if (!isStrings(a.functions) || a.functions.some((f) => !(FUNCTIONS as readonly string[]).includes(f)))
		return "functions is not a list of the program's functions";
	for (const k of ["horizon", "episodes"] as const)
		if (!Number.isInteger(a[k]) || a[k] < 1) return `${k} is not a count`;
	if (!isObject(a.thresholds) || !isNumber(a.thresholds.min_expert) || !isNumber(a.thresholds.max_random))
		return "thresholds are not two rates";
	if (!isObject(a.isolation)) return "isolation is missing";
	if (!isStrings(a.reasons) || !isStrings(a.fixes)) return "reasons or fixes is not a list of sentences";
	if (!isObject(a.gates) || Object.entries(a.gates).some(([k, ok]) => !(GATES as readonly string[]).includes(k) || typeof ok !== "boolean"))
		return "gates is not what each gate found"; // biome-ignore format: one condition
	const passed = Object.values(a.gates).every(Boolean);
	if (a.admitted !== (a.reasons.length === 0) || a.admitted !== passed)
		return "admitted disagrees with the gates or the reasons";
	if (a.proven !== (a.admitted && a.gates.expert === true)) return "proven disagrees with the expert's gate";
	for (const k of ["idle", "random", "expert"] as const)
		if (a[k] !== null && !isSide(a[k], a.episodes)) return `${k} is not one result per episode`;
	if (a.admitted) {
		const need = a.judge
			? ["expert"]
			: ["scene", "reset", "start", "idle", "random", ...(a.expert_sha256 ? ["expert"] : [])];
		const missing = need.find((g) => !(g in a.gates));
		if (missing) return `it was admitted without the gate ${missing}`;
		if (!isStrings(a.goal) || !isStrings(a.observation) || !isStrings(a.actions) || typeof a.agent !== "string")
			return "it does not say who acts, what is seen and what is asked";
	}
	if (!Array.isArray(a.traces) || a.traces.some((t) => !isObject(t) || !Array.isArray(t.shown) || t.shown.some((s) => !isStrings(s?.goal))))
		return "traces is not a list of episodes"; // biome-ignore format: one condition
	return undefined;
}

/** An admission's directory. Throws when `admission.json` is missing or malformed, or a file is not the one it names. */
export function readEnvAdmission(dir: string): {
	admission: EnvAdmission;
	task: string;
	scene: string;
	expert: string | null;
} {
	const file = join(dir, "admission.json");
	if (!existsSync(file)) throw new Error(`${file}: no such file (the admission job writes it last)`);
	let admission: EnvAdmission;
	try {
		admission = JSON.parse(readFileSync(file, "utf8"));
	} catch (e) {
		throw new Error(`${file}: ${e instanceof Error ? e.message : e}`);
	}
	const wrong = envAdmissionError(admission);
	if (wrong) throw new Error(`${file}: ${wrong}`);
	const read = (path: string, want: string, what: string) => {
		const p = join(dir, path);
		if (!existsSync(p)) throw new Error(`${p}: no such file, though ${file} names it`);
		const bytes = readFileSync(p);
		if (sha256(bytes) !== want) throw new Error(`${p} is not the ${what} ${file} names (its SHA-256 differs)`);
		return bytes.toString("utf8");
	};
	const task = read("task.json", admission.task.sha256, "task");
	const parsed = JSON.parse(task) as { scene?: unknown; instruction?: unknown };
	if (parsed.scene !== admission.scene_sha256 || parsed.instruction !== admission.instruction)
		throw new Error(`${file} is not the account of the task beside it`);
	const s = admission.scene_sha256;
	return {
		admission,
		task,
		scene: read(join("files", s.slice(0, 2), s), s, "scene"),
		expert: admission.expert_sha256 ? read("expert.py", admission.expert_sha256, "expert") : null,
	};
}

/** What the simulator saw of a task that was not admitted, for whoever is to write it again. */
export function envEvidence(a: EnvAdmission): string | null {
	const lines: string[] = [];
	if (a.fixes.length) lines.push("How the things could be parted:", ...a.fixes.map((f) => `- ${f}`));
	const num = (v: (number | null)[]) => v.map((x) => x ?? "not finite").join(", ");
	for (const t of a.traces) {
		if (lines.length) lines.push("");
		lines.push(
			`An episode of ${t.who === "idle" ? "nobody acting" : t.who === "random" ? "a random policy" : "your expert"}, a few of its steps:`,
		);
		if (t === a.traces[0] && a.observation) lines.push(`(observation: ${a.observation.join(", ")})`);
		for (const s of t.shown) {
			lines.push(
				`step ${s.step}: observation [${num(s.observation)}]${s.action ? `, action [${num(s.action)}], reward ${s.reward}` : ""}`,
			);
			for (const g of s.goal) lines.push(`  ${g}`);
		}
		if (t.broke) lines.push("It ended because something of never held.");
		if (t.left) lines.push("It ended because a thing left the world or the simulation broke.");
	}
	return lines.length ? lines.join("\n") : null;
}

/** The longest reply a correction quotes: the prompt is one argument of a command, which Linux caps at 128 KiB. */
const QUOTED = 48 << 10;

/** The prompt that asks for a reply again: the first prompt, the reply, why it did not stand and what was seen. */
export function envCorrection(prompt: string, reply: string, reason: string, seen: string | null): string {
	return [
		prompt,
		"",
		"# Your last reply",
		...(Buffer.byteLength(reply) <= QUOTED ? [reply.trim(), ""] : ["(It is too long to be shown here.)", ""]),
		// Last, after the reply: a model that reads the reply last copies it.
		`It was not admitted. Reason: ${reason}`,
		...(seen === null ? [] : [seen.slice(0, 24 << 10), "", "Begin with what these numbers show, in a few lines. Where they contradict what you assumed, the numbers are right: the scene, the goal or the expert may be wrong."]),
		"Then write every block again, whole. The goal must still say what the instruction says.",
	].join("\n"); // biome-ignore format: one list
}

export type SceneTaskBody = {
	env: typeof TASK_ENV_ID;
	/** The task file the environment is made with, by kwarg name and digest, as in a composition (./env-kwargs.ts). */
	assets: { task: string };
	instruction: string;
	horizon: number;
	/** The task file's text and its scene's: with the files a scene names, the whole environment. */
	task: string;
	scene: string;
	scene_sha256: string;
	agent: string;
	actions: string[];
	observation: string[];
	/** Whether an expert showed that it can be done, and the rates it was admitted with: how hard it is. */
	proven: boolean;
	admission: Pick<EnvAdmission, "episodes" | "seed" | "thresholds" | "isolation"> & {
		expert_rate: number | null;
		expert_steps: number | null;
		random_rate: number;
	};
};
/** Whether a `task` record's body is of a task on a scene, and not of one for an environment that exists (./gen-task.ts). */
export const isSceneTask = (v: unknown): v is SceneTaskBody =>
	isObject(v) && v.env === TASK_ENV_ID && "scene_sha256" in v;
/** What decides whether the task was done: its goal and `never`, and the program when it defines `success`. */
export type GoalBody = {
	language: "goal";
	env: typeof TASK_ENV_ID;
	goal: unknown;
	never: unknown[];
	success: string | null;
	said: string[];
};

/** What makes two tasks the same whatever they are called: the scene, who acts from where, and what is asked. */
export function sameTask(task: string): string {
	const { scene, agent, start, goal, never, program } = JSON.parse(task) as Record<string, unknown>;
	const sorted = (v: unknown): unknown =>
		Array.isArray(v) ? v.map(sorted) : isObject(v) ? Object.fromEntries(Object.keys(v).sort().map((k) => [k, sorted(v[k])])) : v; // biome-ignore format: one expression
	return sha256(
		JSON.stringify(sorted([scene, agent ?? null, start ?? {}, goal ?? null, never ?? [], program ?? null])),
	);
}

const expertRecord = (source: string, parents: string[], params: Record<string, unknown>) =>
	makeArtifact(
		"expert",
		{ language: "python", function: "act", signature: [...ACT], env: TASK_ENV_ID, sha256: sha256(source), source },
		{ pipeline: "infra/gen_expert", params, parents },
	);

/** An admitted task as records: its checker, its expert if it has one, and the task whose parents they and `parents` are. */
export function envRecords(
	dir: string,
	read: ReturnType<typeof readEnvAdmission>,
	params: Record<string, unknown> = {},
	parents: string[] = [],
): { checker: Artifact<GoalBody>; expert: Artifact | null; task: Artifact<SceneTaskBody> } {
	const a = read.admission;
	if (!a.admitted)
		throw new Error(`${join(dir, "admission.json")}: the task was not admitted (${a.reasons.join("; ")})`);
	if (a.judge) throw new Error(`${join(dir, "admission.json")}: an expert was judged there, not a task`);
	const spec = JSON.parse(read.task) as { goal?: unknown; never?: unknown[]; program?: string };
	const checker = makeArtifact<GoalBody>(
		"checker",
		{ language: "goal", env: TASK_ENV_ID, goal: spec.goal ?? null, never: spec.never ?? [],
			success: a.functions.includes("success") ? (spec.program ?? null) : null, said: a.goal ?? [] },
		{ pipeline: "infra/gen_checker", params },
	); // biome-ignore format: one object
	const expert = read.expert === null ? null : expertRecord(read.expert, [], params);
	const steps = a.expert?.episodes.filter((e) => e.success).map((e) => e.steps) ?? [];
	const task = makeArtifact<SceneTaskBody>(
		"task",
		{
			env: TASK_ENV_ID,
			assets: { task: a.task.sha256 },
			instruction: a.instruction,
			horizon: a.horizon,
			task: read.task,
			scene: read.scene,
			scene_sha256: a.scene_sha256,
			agent: a.agent as string,
			actions: a.actions as string[],
			observation: a.observation as string[],
			proven: a.proven,
			admission: {
				episodes: a.episodes,
				seed: a.seed,
				thresholds: a.thresholds,
				isolation: a.isolation,
				expert_rate: a.expert?.rate ?? null,
				expert_steps: steps.length ? steps.reduce((x, y) => x + y, 0) / steps.length : null,
				random_rate: (a.random as EnvSide).rate,
			},
		},
		{
			pipeline: "infra/gen_task",
			params,
			run: dir,
			parents: [checker.id, ...(expert ? [expert.id] : []), ...parents],
		},
	);
	return { checker, expert, task };
}

/** An expert that a stored task judged, as a record whose parent the task is. Refuses one it failed. */
export function judgedExpert(
	dir: string,
	read: ReturnType<typeof readEnvAdmission>,
	task: Artifact<SceneTaskBody>,
): Artifact {
	const a = read.admission;
	if (!a.proven || read.expert === null)
		throw new Error(`${join(dir, "admission.json")}: the expert did not pass (${a.reasons.join("; ")})`);
	if (task.body.assets?.task !== a.task.sha256)
		throw new Error(`${task.id} is not the task the expert was judged on (its SHA-256 differs)`);
	return expertRecord(read.expert, [task.id], {
		rate: (a.expert as EnvSide).rate,
		episodes: a.episodes,
		seed: a.seed,
	});
}

/** An admission in a line, for a terminal. */
export function envLine(a: EnvAdmission): string {
	const pct = (s: EnvSide | null) => (s ? `${Math.round(100 * s.rate)}%` : "not tried");
	const rates = a.judge ? `expert ${pct(a.expert)}` : `expert ${pct(a.expert)}, random ${pct(a.random)}`;
	return `${a.admitted ? (a.proven ? "admitted" : "admitted, not proven") : "not admitted"}: ${rates}${a.reasons.length ? ` (${a.reasons.join("; ")})` : ""}`;
}
