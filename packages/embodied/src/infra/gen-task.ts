/**
 * `infra/gen_task`, `infra/gen_checker`, `infra/gen_expert`: a proposer (a planner model, or a folder of replies standing
 * in for one) writes a task for a gymnasium environment as a sentence, a checker and an expert; the admission job
 * (`python -m pi_embodied_services.rl.gen_task`) runs the expert and the checker each in its own sandboxed child and
 * admits the task only when they agree: the checker passes the expert's episodes, replayed outside the sandbox, and fails
 * a random policy's (GenSim, RoboGen). This module holds the prompt, the reply's parsing, the reader of an admission's
 * directory and the records an admitted task becomes: a `checker` and an `expert` record, and the `task` record whose
 * parents they are.
 */

import { createHash } from "node:crypto";
import { existsSync, readFileSync } from "node:fs";
import { join } from "node:path";
import { type Assets, accountKwargsError, assetDigests, type Kwargs, kwargsParam } from "./env-kwargs.ts";
import { type Artifact, makeArtifact } from "./records.ts";
import { describeTask, type EnvDescription, PROGRAM_BYTES } from "./reward-loop.ts";

export const CHECK = ["observations", "actions", "infos"] as const;
export const ACT = ["obs", "step"] as const;

export type Side = {
	verdicts: boolean[];
	checker_rate: number;
	mean_task_return: number;
	env_success_rate: number | null;
	lengths: number[];
};
/** A few steps of one episode of a task that was not admitted: null for a number that is not finite, and for the action
 * and the reward of the observation the episode ended on. */
export type Trace = {
	who: "expert" | "random";
	episode: number;
	steps: { step: number; observation: (number | null)[]; action: (number | null)[] | null; reward: number | null }[];
};
/** An admission's `task.json`, as the job writes it. */
export type Admission = {
	env: string;
	/** The keyword arguments the environment was made with (--kwargs) that named no file; jobs before them lack it. */
	kwargs?: Kwargs;
	/** The --kwargs that named a file, by kwarg name: the path the environment was given, and the bytes' SHA-256. */
	assets?: Assets;
	imports: string[];
	gymnasium: string;
	horizon: number;
	seed: number;
	episodes: number;
	checker_sha256: string;
	expert_sha256: string;
	actions: { file: string; sha256: string };
	thresholds: { min_expert: number; max_random: number };
	expert: Side;
	random: Side;
	admitted: boolean;
	reasons: string[];
	/** Episodes that show the reasons, when it was not admitted; jobs before them lack it. */
	traces?: Trace[];
	isolation: { uid: number | null; waiver: string | null };
};
/** What a reply proposes. */
export type Proposal = { instruction: string; horizon: number | null; checker: string; expert: string };

export const SYSTEM_PROMPT = [
	"You design tasks for a simulated environment, in the manner of a benchmark author.",
	"A task is a one-sentence instruction, a checker that decides from a finished episode whether the task was done, and an expert that does it.",
	"First say in a few lines what each observation means at the start, at the goal and when nothing acts, and why your expert gets from one to the other. Then give three fenced blocks:",
	'1. ```json {"instruction": "<one sentence>", "horizon": <steps per episode, optional>}```',
	"2. ```python``` defining check(observations, actions, infos): observations is a numpy array with one row per observation (T+1 rows), actions the T actions taken (an array), infos a list of T dicts of the numbers the environment reported; return True or False.",
	"3. ```python``` defining act(obs, step): the expert's action for the observation obs at step `step` of the episode; it may keep no state between calls other than what obs and step give it.",
	"Both programs may import math and numpy only. The task is kept only when the checker passes most of the expert's episodes and fails most of a random policy's, so the checker must not pass a policy that does nothing in particular.",
].join("\n");

const fmt = (v: number) => Number(v.toFixed(3)).toString();

/** A task of this run that was not admitted, as a later proposal's prompt names it. */
export type Rejected = { instruction: string; reason: string };
/** How many of them a prompt names, the last ones. */
const REJECTED = 3;

/** The prompt of one proposal: the environment, the idea if one was given, the tasks already admitted and the last that were not. */
export function taskPrompt(
	d: EnvDescription,
	idea: string | null,
	admitted: string[],
	rejected: Rejected[] = [],
): string {
	const head = describeTask(idea?.trim() || "propose a new task for this environment.", d);
	const parts = [head];
	if (d.info_keys)
		parts.push(`Numbers each step's info reports: ${d.info_keys.length ? d.info_keys.join(", ") : "none"}`);
	if (admitted.length)
		parts.push("", "Tasks already admitted (propose a different one):", ...admitted.map((t) => `- ${t}`));
	if (rejected.length)
		parts.push(
			"",
			"Tasks proposed before that were not admitted:",
			...rejected.slice(-REJECTED).map((r) => `- ${r.instruction} (${r.reason})`),
		);
	parts.push("", "Write the instruction, the checker and the expert.");
	return parts.join("\n");
}

/** The longest reply a correction quotes: the prompt is one argument of a command, which Linux caps at 128 KiB. */
const QUOTED = 64 << 10;
const numbers = (v: (number | null)[]) => `[${v.map((x) => x ?? "not finite").join(", ")}]`;

/** What the simulator saw of a task that was not admitted: both policies' return, and the episodes that show the reasons. */
export function evidence(a: Admission): string {
	const lines = [
		`Mean return by the environment's own reward: ${fmt(a.expert.mean_task_return)} for your expert, ${fmt(a.random.mean_task_return)} for a random policy.`,
	];
	for (const t of a.traces ?? []) {
		lines.push(
			"",
			t.who === "expert"
				? "An episode of your expert that your checker failed, a few of its steps:"
				: "An episode of a random policy that your checker passed, a few of its steps:",
			...t.steps.map(
				(s) =>
					`step ${s.step}: observation ${numbers(s.observation)}${s.action ? `, action ${numbers(s.action)}, reward ${s.reward ?? "not finite"}` : " (the end)"}`,
			),
		);
	}
	return lines.join("\n");
}

/** The prompt that asks for a reply again: the first prompt, the reply, and why it did not stand. */
export function taskCorrection(prompt: string, reply: string, reason: string, seen: string | null): string {
	return [
		prompt,
		"",
		"# Your last reply",
		...(Buffer.byteLength(reply) <= QUOTED ? [reply.trim(), ""] : ["(It is too long to be shown here.)", ""]),
		// Last, after the reply: a model that reads the reply last copies it.
		`It was not admitted. Reason: ${reason}`,
		...(seen === null
			? []
			: [
					seen,
					"",
					"Begin with what these numbers show, in a few lines: what each observation is in the best and in the worst rewarded steps, where the system rests when little acts on it, and whether your expert ever reaches the state your checker asks for. Where they contradict what you assumed, the numbers are right: either program may be wrong, and both may share one wrong assumption.",
				]),
		"Then write all three blocks again, whole. The checker must still decide what the instruction says; an easier task is fine when the instruction says so too.",
	].join("\n");
}

const defines = (block: string, name: string) => new RegExp(`^def\\s+${name}\\s*\\(`, "m").test(block);

/** The task in a reply: its JSON block and the last Python blocks that define `check` and `act`; else an error sentence. */
export function extractTask(reply: string): Proposal | { error: string } {
	const blocks = [...reply.matchAll(/```[ \t]*([A-Za-z]*)[ \t]*\r?\n([\s\S]*?)```/g)].map((m) => ({
		lang: m[1].toLowerCase(),
		body: m[2],
	}));
	const json = blocks.filter((b) => b.lang === "json").at(-1);
	if (!json) return { error: "the reply holds no fenced JSON block with the instruction" };
	let meta: unknown;
	try {
		meta = JSON.parse(json.body);
	} catch {
		return { error: "the reply's JSON block does not parse" };
	}
	const m = meta as { instruction?: unknown; horizon?: unknown };
	if (!m || typeof m !== "object" || typeof m.instruction !== "string" || !m.instruction.trim())
		return { error: "the reply's JSON block has no instruction" };
	if (m.horizon !== undefined && m.horizon !== null && !(Number.isInteger(m.horizon) && (m.horizon as number) >= 1))
		return { error: "the reply's horizon is not a whole number of steps" };
	const code = blocks.filter((b) => b.lang === "python" || b.lang === "py" || b.lang === "");
	const checker = code.filter((b) => defines(b.body, "check")).at(-1);
	const expert = code.filter((b) => defines(b.body, "act")).at(-1);
	if (!checker) return { error: "the reply holds no fenced Python block that defines check" };
	if (!expert) return { error: "the reply holds no fenced Python block that defines act" };
	const out = { checker: `${checker.body.trimEnd()}\n`, expert: `${expert.body.trimEnd()}\n` };
	for (const [what, source] of Object.entries(out))
		if (Buffer.byteLength(source) > PROGRAM_BYTES)
			return { error: `the ${what} is ${Buffer.byteLength(source)} bytes; at most ${PROGRAM_BYTES} are taken` };
	return { instruction: m.instruction.trim(), horizon: (m.horizon as number | undefined) ?? null, ...out };
}

const sha256 = (b: Buffer | string) => createHash("sha256").update(b).digest("hex");
const isSide = (s: unknown): s is Side => {
	const v = s as Side;
	return (
		!!v &&
		Array.isArray(v.verdicts) &&
		v.verdicts.every((x) => typeof x === "boolean") &&
		typeof v.checker_rate === "number" &&
		typeof v.mean_task_return === "number" &&
		Array.isArray(v.lengths)
	);
};

const isNumbers = (v: unknown) => Array.isArray(v) && v.every((x) => x === null || Number.isFinite(x));
const isTrace = (t: unknown): t is Trace => {
	const v = t as Trace;
	return (
		(v?.who === "expert" || v?.who === "random") &&
		Number.isInteger(v.episode) &&
		Array.isArray(v.steps) &&
		v.steps.every(
			(s) =>
				Number.isInteger(s?.step) &&
				isNumbers(s.observation) &&
				(s.action === null || isNumbers(s.action)) &&
				(s.reward === null || Number.isFinite(s.reward)),
		)
	);
};

/** What is wrong with a `task.json`'s content, or undefined. */
export function admissionError(t: unknown): string | undefined {
	const a = t as Admission;
	if (!a || typeof a !== "object") return "not an object";
	if (typeof a.env !== "string" || !a.env) return "env is not a name";
	if (!Number.isInteger(a.horizon) || a.horizon < 1) return "horizon is not a step count";
	if (!Number.isInteger(a.episodes) || a.episodes < 1) return "episodes is not a count";
	for (const k of ["checker_sha256", "expert_sha256"] as const)
		if (typeof a[k] !== "string" || !/^[0-9a-f]{64}$/.test(a[k])) return `${k} is not a SHA-256`;
	if (!a.actions || !/^[\w.-]+$/.test(String(a.actions.file)) || !/^[0-9a-f]{64}$/.test(String(a.actions.sha256)))
		return "actions is not a file with its SHA-256";
	if (!isSide(a.expert) || a.expert.verdicts.length !== a.episodes) return "expert is not one verdict per episode";
	if (!isSide(a.random) || a.random.verdicts.length !== a.episodes) return "random is not one verdict per episode";
	if (typeof a.admitted !== "boolean" || !Array.isArray(a.reasons)) return "admitted or reasons is missing";
	if (a.admitted !== (a.reasons.length === 0)) return "admitted disagrees with its reasons";
	if (a.traces !== undefined && !(Array.isArray(a.traces) && a.traces.every(isTrace)))
		return "traces is not a list of episodes";
	return accountKwargsError(a as unknown as Record<string, unknown>);
}

/**
 * An admission's directory: `task.json` with the checker, the expert and the actions it names. Throws when `task.json` is
 * missing or malformed, or when a file is not the one it names.
 */
export function readAdmission(dir: string): { admission: Admission; checker: string; expert: string } {
	const file = join(dir, "task.json");
	if (!existsSync(file)) throw new Error(`${file}: no such file (the admission job writes it last)`);
	let admission: Admission;
	try {
		admission = JSON.parse(readFileSync(file, "utf8"));
	} catch (e) {
		throw new Error(`${file}: ${e instanceof Error ? e.message : e}`);
	}
	const wrong = admissionError(admission);
	if (wrong) throw new Error(`${file}: ${wrong}`);
	const read = (name: string, want: string, what: string) => {
		const p = join(dir, name);
		if (!existsSync(p)) throw new Error(`${p}: no such file, though ${file} names it`);
		const bytes = readFileSync(p);
		if (sha256(bytes) !== want) throw new Error(`${p} is not the ${what} ${file} names (its SHA-256 differs)`);
		return bytes.toString("utf8");
	};
	read(admission.actions.file, admission.actions.sha256, "actions");
	return {
		admission,
		checker: read("checker.py", admission.checker_sha256, "checker"),
		expert: read("expert.py", admission.expert_sha256, "expert"),
	};
}

type ProgramBody = {
	language: "python";
	function: string;
	signature: string[];
	env: string;
	sha256: string;
	source: string;
};
export type TaskBody = {
	env: string;
	/**
	 * The environment the task was admitted on, beyond its id: the keyword arguments it was made with, and the files
	 * among them by digest (no path: the same bytes elsewhere are the same task). Each is there only when there are
	 * some, as in a composition (./env-kwargs.ts kwargsParam): a task admitted with no kwargs has the body, and so the
	 * id, of the same task admitted before the job took any.
	 */
	kwargs?: Kwargs;
	assets?: Record<string, string>;
	instruction: string;
	horizon: number;
	checker_sha256: string;
	expert_sha256: string;
	admission: Pick<Admission, "episodes" | "seed" | "thresholds" | "isolation"> & {
		expert_rate: number;
		random_rate: number;
		expert_task_return: number;
	};
};

/** An admitted task as records: its checker, its expert, and the task whose parents they are. Refuses one not admitted. */
export function taskRecords(
	dir: string,
	instruction: string,
	read: { admission: Admission; checker: string; expert: string },
	params: Record<string, unknown> = {},
): { checker: Artifact<ProgramBody>; expert: Artifact<ProgramBody>; task: Artifact<TaskBody> } {
	const a = read.admission;
	if (!a.admitted) throw new Error(`${join(dir, "task.json")}: the task was not admitted (${a.reasons.join("; ")})`);
	const program = (fn: string, signature: readonly string[], source: string): ProgramBody => ({
		language: "python",
		function: fn,
		signature: [...signature],
		env: a.env,
		sha256: sha256(source),
		source,
	});
	const checker = makeArtifact("checker", program("check", CHECK, read.checker), {
		pipeline: "infra/gen_checker",
		params,
	});
	const expert = makeArtifact("expert", program("act", ACT, read.expert), { pipeline: "infra/gen_expert", params });
	const task = makeArtifact(
		"task",
		{
			env: a.env,
			...kwargsParam(a),
			...(Object.keys(a.assets ?? {}).length ? { assets: assetDigests(a) } : {}),
			instruction,
			horizon: a.horizon,
			checker_sha256: a.checker_sha256,
			expert_sha256: a.expert_sha256,
			admission: {
				episodes: a.episodes,
				seed: a.seed,
				thresholds: a.thresholds,
				isolation: a.isolation,
				expert_rate: a.expert.checker_rate,
				random_rate: a.random.checker_rate,
				expert_task_return: a.expert.mean_task_return,
			},
		},
		{ pipeline: "infra/gen_task", params, run: dir, parents: [checker.id, expert.id] },
	);
	return { checker, expert, task };
}

/** An admission in a line, for a terminal. */
export const admissionLine = (a: Admission) =>
	`${a.admitted ? "admitted" : "not admitted"}: the checker passes ${fmt(100 * a.expert.checker_rate)}% of the expert's episodes and ${fmt(100 * a.random.checker_rate)}% of a random policy's${a.reasons.length ? ` (${a.reasons.join("; ")})` : ""}`;
