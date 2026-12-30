/**
 * Checks a program makes of a claim that a task or a subgoal is done (`--verify-checks <file>`), tried before the vision
 * model of ../planner/verify.ts:
 *
 *   { "source"?: "<who wrote them>",
 *     "checks": [ { "claim": "finish" | "subgoal", "pattern"?: "...", "task"?: { "<task field>": "<value>" },
 *                   "all": [ <predicate>, ... ], "settles"?: "both" | "refusal" } ] }
 *
 * A claim is judged by the first check that fits it: its `claim`, the `task` values of the episode, and for a subgoal
 * `pattern`, a JavaScript regular expression searched in the subgoal's text in any case (without one, every subgoal).
 * All predicates must hold. One that does not hold settles the claim as not complete. When all hold, the claim is
 * complete (`settles: "both"`, the default) or, with `"refusal"`, nothing is settled: the predicates are necessary, not
 * sufficient. A predicate that cannot be read settles nothing either, and the vision model is asked.
 *
 * What a predicate reads decides who may use it. The first kind reads what the planner itself was shown; the others read
 * the simulator's state (tier O3) and need --privileged, which marks the run:
 *
 *   { "value": "a.b.0", "tool"?: "...", "min"?, "max"?, "equals"? }   a field of the JSON text of a robot tool's result
 *                                                                     since the robot last moved
 *   { "object": "<name>", "inside": { "min": [x,y,z], "max": [x,y,z] } }       its position is in the box (m, world)
 *   { "object": "<name>", "near": "<name>" | [x,y,z], "within": <m> }          closer than that
 *   { "object": "<name>", "on": "<name>", "xy": <m>, "above": [<m>, <m>] }     over it, by a height between the two
 *   { "environment": "success" }                                               the environment's own verdict
 *
 * A `value` whose path names the environment's verdict (success, reward, ...) is the last kind, wherever it is shown.
 * Any predicate may have a `name`, the words a refusal uses for it.
 *
 * A file that is not of this shape is refused whole. `digest` is the SHA-256 of the canonical JSON of its checks, so
 * another spacing, key order or `source` is the same file.
 */

import { readFileSync, statSync } from "node:fs";
import { refuseUnderPi } from "./real-path.ts";
import { digestOf } from "./records.ts";

type Named = { name?: string };
type Vec = [number, number, number];
export type ValuePredicate = Named & {
	value: string;
	tool?: string;
	min?: number;
	max?: number;
	equals?: string | number | boolean;
};
export type PosePredicate = Named & { object: string } & (
		| { inside: { min: Vec; max: Vec } }
		| { near: string | Vec; within: number }
		| { on: string; xy: number; above: [number, number] }
	);
export type Predicate = ValuePredicate | PosePredicate | (Named & { environment: "success" });
export type Check = {
	claim: "finish" | "subgoal";
	pattern?: string;
	task?: Record<string, string>;
	all: Predicate[];
	settles: "both" | "refusal";
};
export type VerifyChecks = { checks: Check[]; digest: string };

export const MAX_FILE_BYTES = 1024 * 1024;
export const MAX_PREDICATES = 32;

const isObject = (v: unknown): v is Record<string, unknown> => typeof v === "object" && v !== null && !Array.isArray(v);
const finite = (v: unknown): v is number => typeof v === "number" && Number.isFinite(v);
/** A path segment that names the environment's own judgement of the task. */
const VERDICT = /success|solved|terminated|reward|score|progress|goal_reached|verdict|(^|[._])done(\.|$)/i;

/** Whether a predicate reads the simulator's state or the environment's verdict (tier O3). */
export const readsSimulator = (p: Predicate) => !("value" in p) || VERDICT.test(p.value);
/** Whether it reads the environment's verdict itself. */
const readsVerdict = (p: Predicate) => "environment" in p || ("value" in p && VERDICT.test(p.value));
export const anyReadsSimulator = (c: VerifyChecks) => c.checks.some((k) => k.all.some(readsSimulator));
export const anyReadsVerdict = (c: VerifyChecks) => c.checks.some((k) => k.all.some(readsVerdict));

/** The checks a parsed file holds; `where` starts an error's message. */
export function parseVerifyChecks(value: unknown, where: string): VerifyChecks {
	function fail(why: string): never {
		throw new Error(`${where}: ${why}`);
	}
	const text = (v: unknown, at: string): string =>
		typeof v === "string" && v.trim() ? v.trim() : fail(`${at} is not a non-empty string`);
	const only = (o: Record<string, unknown>, keys: string[], at: string) => {
		const extra = Object.keys(o).filter((k) => !keys.includes(k));
		if (extra.length) fail(`${at}unknown key ${extra.join(", ")} (known: ${keys.join(", ")})`);
	};
	const number = (v: unknown, at: string): number => (finite(v) ? v : fail(`${at} is not a finite number`));
	const positive = (v: unknown, at: string): number => (finite(v) && v > 0 ? v : fail(`${at} is not above 0`));
	const vec = (v: unknown, at: string): Vec =>
		Array.isArray(v) && v.length === 3 && v.every(finite) ? (v as Vec) : fail(`${at} is not [x, y, z]`);

	function predicate(v: unknown, at: string): Predicate {
		if (!isObject(v)) fail(`${at} is not an object`);
		const named = v.name === undefined ? {} : { name: text(v.name, `${at}.name`) };
		if (v.value !== undefined) {
			only(v, ["name", "value", "tool", "min", "max", "equals"], `${at}: `);
			const p: ValuePredicate = { ...named, value: text(v.value, `${at}.value`) };
			if (v.tool !== undefined) p.tool = text(v.tool, `${at}.tool`);
			if (v.min !== undefined) p.min = number(v.min, `${at}.min`);
			if (v.max !== undefined) p.max = number(v.max, `${at}.max`);
			if (p.min !== undefined && p.max !== undefined && p.min > p.max) fail(`${at}: min is above max`);
			if (v.equals !== undefined) {
				if (!["string", "number", "boolean"].includes(typeof v.equals))
					fail(`${at}.equals is not a string, a number, true or false`);
				p.equals = v.equals as string | number | boolean;
			}
			if ((p.equals === undefined) === (p.min === undefined && p.max === undefined))
				fail(`${at} must have either equals, or min and/or max`);
			return p;
		}
		if (v.environment !== undefined) {
			only(v, ["name", "environment"], `${at}: `);
			if (v.environment !== "success") fail(`${at}.environment must be "success"`);
			return { ...named, environment: "success" };
		}
		if (v.object === undefined) fail(`${at} must have value, object or environment`);
		const object = text(v.object, `${at}.object`);
		if (v.inside !== undefined) {
			only(v, ["name", "object", "inside"], `${at}: `);
			if (!isObject(v.inside)) fail(`${at}.inside is not {"min", "max"}`);
			only(v.inside, ["min", "max"], `${at}.inside: `);
			const inside = { min: vec(v.inside.min, `${at}.inside.min`), max: vec(v.inside.max, `${at}.inside.max`) };
			if (inside.min.some((m, i) => m > inside.max[i])) fail(`${at}.inside: min is above max`);
			return { ...named, object, inside };
		}
		if (v.near !== undefined) {
			only(v, ["name", "object", "near", "within"], `${at}: `);
			const near = typeof v.near === "string" ? text(v.near, `${at}.near`) : vec(v.near, `${at}.near`);
			return { ...named, object, near, within: positive(v.within, `${at}.within`) };
		}
		if (v.on !== undefined) {
			only(v, ["name", "object", "on", "xy", "above"], `${at}: `);
			const above = v.above;
			if (!Array.isArray(above) || above.length !== 2 || !above.every(finite) || above[0] > above[1])
				fail(`${at}.above is not [least, most] height in m`);
			return {
				...named,
				object,
				on: text(v.on, `${at}.on`),
				xy: positive(v.xy, `${at}.xy`),
				above: above as [number, number],
			};
		}
		return fail(`${at} must have inside, near or on`);
	}

	if (!isObject(value)) fail("not a JSON object");
	only(value, ["source", "checks"], "");
	if (value.source !== undefined) text(value.source, "source");
	if (!Array.isArray(value.checks) || !value.checks.length) fail("checks is not a non-empty list");
	const checks = value.checks.map((e: unknown, i): Check => {
		const at = `checks[${i}]`;
		if (!isObject(e)) fail(`${at} is not an object`);
		only(e, ["claim", "pattern", "task", "all", "settles"], `${at}: `);
		if (e.claim !== "finish" && e.claim !== "subgoal") fail(`${at}.claim must be finish or subgoal`);
		if (!Array.isArray(e.all) || !e.all.length || e.all.length > MAX_PREDICATES)
			fail(`${at}.all is not a list of 1 to ${MAX_PREDICATES} predicates`);
		if (e.settles !== undefined && e.settles !== "both" && e.settles !== "refusal")
			fail(`${at}.settles must be both or refusal`);
		const check: Check = {
			claim: e.claim,
			all: e.all.map((p, j) => predicate(p, `${at}.all[${j}]`)),
			settles: (e.settles ?? "both") as Check["settles"],
		};
		if (e.pattern !== undefined) {
			if (e.claim === "finish") fail(`${at}: pattern goes with claim subgoal`);
			text(e.pattern, `${at}.pattern`);
			check.pattern = e.pattern as string;
			try {
				new RegExp(check.pattern, "iu");
			} catch (err) {
				fail(`${at}.pattern: ${(err as Error).message}`);
			}
		}
		if (e.task !== undefined) {
			if (!isObject(e.task) || !Object.keys(e.task).length) fail(`${at}.task is not an object of task fields`);
			check.task = Object.fromEntries(
				Object.entries(e.task).map(([k, v]) =>
					typeof v === "string" || typeof v === "number"
						? [k, String(v)]
						: fail(`${at}.task.${k} is not a string or a number`),
				),
			);
		}
		return check;
	});
	return { checks, digest: digestOf({ checks }) };
}

/** The checks of `path`. Throws, naming the file, when it is under ~/.pi, no readable file or not of the shape. */
export function readVerifyChecks(path: string): VerifyChecks {
	const abs = refuseUnderPi(path, "verify checks: a file");
	let raw: string;
	try {
		const s = statSync(abs);
		// Only a regular file: reading a FIFO or a device would block the run or never end.
		if (!s.isFile()) throw new Error("not a file");
		if (s.size > MAX_FILE_BYTES) throw new Error(`over ${MAX_FILE_BYTES} bytes`);
		raw = readFileSync(abs, "utf8");
	} catch (e) {
		const code = (e as NodeJS.ErrnoException).code;
		throw new Error(`${path}: ${code === "ENOENT" ? "no such file" : (e as Error).message}`);
	}
	let value: unknown;
	try {
		value = JSON.parse(raw);
	} catch (e) {
		throw new Error(`${path}: not JSON (${(e as Error).message})`);
	}
	return parseVerifyChecks(value, path);
}

/** The task fields the checks name that are not among `fields`: such a check would never be tried. */
export const unknownFields = (c: VerifyChecks, fields: readonly string[]) => [
	...new Set(c.checks.flatMap((k) => Object.keys(k.task ?? {})).filter((k) => !fields.includes(k))),
];
/** The tools whose results the checks read by name. */
export const toolsRead = (c: VerifyChecks) => [
	...new Set(c.checks.flatMap((k) => k.all.flatMap((p) => ("value" in p && p.tool ? [p.tool] : [])))),
];

/** The index of the check that judges a claim in an episode of `task`, or -1. */
export function checkFor(
	c: VerifyChecks,
	claim: { kind: "finish" } | { kind: "subgoal"; text: string },
	task: Readonly<Record<string, unknown>>,
): number {
	return c.checks.findIndex(
		(k) =>
			k.claim === claim.kind &&
			Object.entries(k.task ?? {}).every(([f, v]) => Object.hasOwn(task, f) && String(task[f]) === v) &&
			(claim.kind === "finish" || k.pattern === undefined || new RegExp(k.pattern, "iu").test(claim.text)),
	);
}

/** A robot tool's result as the planner read it: the JSON object of its text, and the call it answers. */
export type Shown = { tool: string; call?: string; json: Record<string, unknown> };
export type World = {
	/** The results since the robot last moved, the motion's own included, newest last. */
	shown: readonly Shown[];
	/** World positions of these objects from the simulator; rejects when it has none to give. */
	poses: (names: string[]) => Promise<Record<string, { pos?: unknown }>>;
	/** The environment's own verdict now, undefined when it has none. */
	solved: () => boolean | undefined;
};
/** One predicate as it was read: `holds` is null when it could not be (`why` says so). */
export type Reading = {
	check: string;
	holds: boolean | null;
	reads: "shown" | "simulator";
	read?: unknown;
	call?: string;
	why?: string;
};
export type Outcome = {
	/** undefined: the check settles nothing, and another judge decides. */
	complete: boolean | undefined;
	reason: string;
	readings: Reading[];
};

const bounds = (p: ValuePredicate) =>
	p.equals !== undefined
		? `= ${JSON.stringify(p.equals)}`
		: [...(p.min === undefined ? [] : [`>= ${p.min}`]), ...(p.max === undefined ? [] : [`<= ${p.max}`])].join(
				" and ",
			);
/** What a predicate asks, in words. */
export function wording(p: Predicate): string {
	if (p.name) return p.name;
	if ("value" in p) return `${p.tool ? `${p.tool} ` : ""}${p.value} ${bounds(p)}`;
	if ("environment" in p) return "the environment's success";
	if ("inside" in p) return `${p.object} in its region`;
	if ("near" in p) return `${p.object} near ${typeof p.near === "string" ? p.near : "its place"}`;
	return `${p.object} on ${p.on}`;
}

/** The value at a dotted path, undefined where there is none (an inherited property is none). */
function at(json: unknown, path: string): unknown {
	let v = json;
	for (const k of path.split(".")) {
		if (typeof v !== "object" || v === null || !Object.hasOwn(v, k)) return undefined;
		v = (v as Record<string, unknown>)[k];
	}
	return v;
}

async function read(p: Predicate, w: World): Promise<Pick<Reading, "holds" | "read" | "call" | "why">> {
	const unread = (why: string) => ({ holds: null, why });
	if ("value" in p) {
		const from = w.shown.findLast(
			(s) => (p.tool === undefined || s.tool === p.tool) && at(s.json, p.value) !== undefined,
		);
		if (!from) return unread("no result since the robot last moved shows it");
		const v = at(from.json, p.value);
		const got = { read: v, ...(from.call === undefined ? {} : { call: from.call }) };
		if (p.equals !== undefined) return { holds: v === p.equals, ...got };
		if (!finite(v)) return { ...unread("it is no number"), ...got };
		return { holds: v >= (p.min ?? -Infinity) && v <= (p.max ?? Infinity), ...got };
	}
	if ("environment" in p) {
		const solved = w.solved();
		return solved === undefined ? unread("the environment gives no verdict") : { holds: solved, read: solved };
	}
	const other = "near" in p && typeof p.near === "string" ? p.near : "on" in p ? p.on : undefined;
	let poses: Record<string, { pos?: unknown }>;
	try {
		poses = await w.poses(other === undefined ? [p.object] : [p.object, other]);
	} catch (err) {
		return unread(err instanceof Error ? err.message : String(err));
	}
	const pos = (name: string) => {
		const v = poses[name]?.pos;
		return Array.isArray(v) && v.length === 3 && v.every(finite) ? (v as Vec) : undefined;
	};
	const a = pos(p.object);
	const b = "near" in p && typeof p.near !== "string" ? p.near : other === undefined ? undefined : pos(other);
	if (!a || (other !== undefined && !b)) return unread("the simulator gives no position of it");
	const read = b === undefined ? a : [a, b];
	if ("inside" in p) return { holds: a.every((v, i) => v >= p.inside.min[i] && v <= p.inside.max[i]), read };
	const d = a.map((v, i) => v - (b as Vec)[i]);
	if ("near" in p) return { holds: Math.hypot(...d) <= p.within, read };
	return { holds: Math.hypot(d[0], d[1]) <= p.xy && d[2] >= p.above[0] && d[2] <= p.above[1], read };
}

/**
 * Judge a claim by one check. The reason names what does not hold; the number read is in it only when the planner was
 * shown it, never a number of the simulator's (the readings, which the session keeps, have it).
 */
export async function judgeByCheck(check: Check, w: World): Promise<Outcome> {
	const readings: Reading[] = [];
	for (const p of check.all) {
		const simulator = readsSimulator(p);
		readings.push({ check: wording(p), reads: simulator ? "simulator" : "shown", ...(await read(p, w)) });
	}
	const failed = readings.filter((r) => r.holds === false);
	if (failed.length)
		return {
			complete: false,
			reason: `does not hold: ${failed
				.map((r) => (r.reads === "shown" ? `${r.check} (read ${JSON.stringify(r.read)})` : r.check))
				.join("; ")}`,
			readings,
		};
	const settled = check.settles === "both" && readings.every((r) => r.holds);
	return {
		complete: settled ? true : undefined,
		reason: settled ? `holds: ${readings.map((r) => r.check).join("; ")}` : "",
		readings,
	};
}
