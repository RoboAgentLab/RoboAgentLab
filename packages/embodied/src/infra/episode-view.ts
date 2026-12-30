/**
 * A recorded episode as a model or a rule reads it (`infra/diagnose`, `infra/annotate`): the calls of its pi session
 * numbered from 1, each with what the planner wrote, what came back, the environment's step, the measured gripper and
 * the pictures of its result; and which of those pictures to show.
 *
 * A call's number is what an answer cites. The session file is only read; pictures are written to a folder of the
 * caller's choosing because pi takes them as files.
 */

import { createHash } from "node:crypto";
import { mkdirSync, readFileSync, writeFileSync } from "node:fs";
import { join } from "node:path";
import { failed } from "../planner/critic.ts";
import { SUBGOAL_ENTRY } from "../planner/verify.ts";
import { acts } from "./annotate.ts";
import { type Frame, imageType, MAX_FRAME_BYTES, spaced } from "./demo-frames.ts";
import { type Block, clip, type Message, textOf } from "./propose-harness.ts";

export type Gripper = "open" | "closed";
export type Picture = { data: Buffer; type: Frame["mimeType"] };
export type ViewedCall = {
	/** Its number, from 1. */
	n: number;
	/** What the planner wrote in the call's turn, for the turn's first call. */
	said: string | null;
	tool: string;
	arguments: unknown;
	/** Whether it is one that acts on the robot (./annotate.ts). */
	acts: boolean;
	/** Whether it ended in an error, or its result says it failed; a call with no result recorded is one too. */
	error: boolean;
	/** Whether pi refused its arguments before it ran. */
	invalid: boolean;
	/** Whether the run ended while it was running (./rpc.ts): it says nothing of the call. */
	cut: boolean;
	/** Whether its result says how far the robot moved, and that was not a tenth of what was commanded. */
	stuck: boolean;
	/** The result's text; null when none was recorded. */
	result: string | null;
	/** The environment's step after it, where its result says so. */
	step: number | null;
	/** The gripper after it, where a result measured one. */
	gripper: Gripper | null;
	/** Whether a subgoal was checked right after it. */
	subgoal: boolean;
	pictures: Picture[];
};
export type EpisodeView = {
	id: string;
	/** The session file's SHA-256. */
	sha256: string;
	request: string | null;
	/** The task in words, where a result states it. */
	instruction: string | null;
	calls: ViewedCall[];
};

const obj = (v: unknown): Record<string, unknown> | undefined =>
	typeof v === "object" && v !== null && !Array.isArray(v) ? (v as Record<string, unknown>) : undefined;
const num = (v: unknown) => (typeof v === "number" && Number.isFinite(v) ? v : null);
const str = (v: unknown) => (typeof v === "string" && v.trim() !== "" ? v.trim() : null);
/** What a call says that the run's end cut off. */
const CUT = /: aborted\b/;
/** What pi answers a call whose arguments do not hold the tool's schema (packages/ai/src/utils/validation.ts). */
const INVALID = /^Validation failed for tool "/;

/** The JSON object a result's text is, if it is one, or is without its last line (RUA-R1's results add one). */
function jsonOf(text: string): Record<string, unknown> | undefined {
	for (const t of [text, text.slice(0, Math.max(0, text.lastIndexOf("\n")))])
		try {
			return obj(JSON.parse(t));
		} catch {}
	return undefined;
}

/** The length of a list of numbers. */
const length = (v: unknown): number | null =>
	Array.isArray(v) && v.length && v.every((x) => num(x) !== null) ? Math.hypot(...(v as number[])) : null;

/** `commanded_m` and `moved_m` are what the arms' env servers report of a motion. A command under a millimetre is none. */
function isStuck(result: Record<string, unknown> | undefined): boolean {
	const [commanded, moved] = [length(result?.commanded_m), length(result?.moved_m)];
	return commanded !== null && moved !== null && commanded >= 0.001 && moved < 0.1 * commanded;
}

/**
 * The gripper as a result reports it: the first field named `gripper` or `gripper_*` that is a word ("open", "closed"), a
 * number, or an object with a `width` or `opening`, in the order the robot wrote them; of a list, the last entry that has
 * one, a `set_gripper` action's `opening` among them.
 */
export function gripperOf(v: unknown, depth = 6): Gripper | number | null {
	if (depth === 0) return null;
	if (Array.isArray(v))
		return v.reduceRight<Gripper | number | null>((found, x) => found ?? gripperOf(x, depth - 1), null);
	const o = obj(v);
	if (!o) return null;
	if (o.action === "set_gripper" && num(o.opening) !== null) return num(o.opening);
	for (const [key, value] of Object.entries(o)) {
		if (!/^gripper(_|$)/.test(key)) continue;
		if (value === "open") return "open";
		if (value === "closed" || value === "close") return "closed";
		const width = num(value) ?? num(obj(value)?.width) ?? num(obj(value)?.opening);
		if (width !== null) return width;
	}
	for (const value of Object.values(o)) {
		const found = gripperOf(value, depth - 1);
		if (found !== null) return found;
	}
	return null;
}

/**
 * Open or closed for every measurement: a word is itself; a number is held against the range of the episode's numbers,
 * open above three quarters of it, closed below a quarter, and as it was in between. An episode whose gripper never
 * moved by numbers says nothing.
 */
export function gripperStates(measured: (Gripper | number | null)[]): (Gripper | null)[] {
	const widths = measured.filter((m): m is number => typeof m === "number");
	const [low, high] = [Math.min(...widths), Math.max(...widths)];
	const span = widths.length ? high - low : 0;
	let now: Gripper | null = null;
	return measured.map((m) => {
		if (typeof m === "string") now = m;
		else if (m !== null && span > 0) {
			if (m >= low + 0.75 * span) now = "open";
			else if (m <= low + 0.25 * span) now = "closed";
		}
		return now;
	});
}

/** The episode of a session file. Lines that are no JSON, or neither a message nor a subgoal's check, are passed over. */
export function readEpisode(path: string, id: string): EpisodeView {
	const bytes = readFileSync(path);
	const calls: ViewedCall[] = [];
	const measured: (Gripper | number | null)[] = [];
	const open = new Map<unknown, ViewedCall>();
	let request: string | null = null;
	let instruction: string | null = null;
	for (const line of bytes.toString("utf8").split("\n")) {
		let entry: { type?: unknown; customType?: unknown; message?: Message & { details?: unknown } } | null;
		try {
			entry = JSON.parse(line);
		} catch {
			continue;
		}
		if (entry?.type === "custom" && entry.customType === SUBGOAL_ENTRY && calls.length)
			calls[calls.length - 1].subgoal = true;
		const m = entry?.message;
		if (!m) continue;
		if (m.role === "user") request ??= str(textOf(m.content));
		else if (m.role === "assistant" && Array.isArray(m.content)) {
			let said = str(textOf(m.content));
			for (const c of m.content as Block[]) {
				if (c?.type !== "toolCall" || typeof c.name !== "string") continue;
				const call: ViewedCall = {
					n: calls.length + 1,
					said,
					tool: c.name,
					arguments: c.arguments ?? {},
					acts: acts(c.name),
					error: true,
					invalid: false,
					cut: false,
					stuck: false,
					result: null,
					step: null,
					gripper: null,
					subgoal: false,
					pictures: [],
				};
				said = null;
				calls.push(call);
				measured.push(null);
				open.set(c.id, call);
			}
		} else if (m.role === "toolResult") {
			const call = open.get(m.toolCallId);
			if (!call) continue;
			open.delete(m.toolCallId);
			const text = textOf(m.content).trim();
			const details = obj(m.details) ?? {};
			const json = jsonOf(text);
			call.result = text;
			call.error = failed({ isError: m.isError === true, details });
			call.invalid = m.isError === true && INVALID.test(text);
			call.cut = m.isError === true && CUT.test(text);
			call.stuck = isStuck(obj(details.result) ?? obj(json?.result));
			call.step = num(details.step) ?? num(json?.step) ?? num(obj(json?.state)?.step);
			measured[call.n - 1] = gripperOf(details) ?? gripperOf(json);
			instruction ??= str(details.task_language) ?? str(details.instruction) ?? str(json?.task_language);
			for (const c of (Array.isArray(m.content) ? m.content : []) as { type?: unknown; data?: unknown }[]) {
				if (c?.type !== "image" || typeof c.data !== "string") continue;
				const data = Buffer.from(c.data, "base64");
				const type = imageType(data);
				if (type && data.length <= MAX_FRAME_BYTES) call.pictures.push({ data, type });
			}
		}
	}
	gripperStates(measured).forEach((g, i) => {
		calls[i].gripper = g;
	});
	return { id, sha256: createHash("sha256").update(bytes).digest("hex"), request, instruction, calls };
}

/** The calls after which the gripper was measured otherwise than before. */
export const gripperChanges = (calls: ViewedCall[]): ViewedCall[] =>
	calls.filter(
		(c, i) => i > 0 && c.gripper !== null && calls[i - 1].gripper !== null && c.gripper !== calls[i - 1].gripper,
	);

/** A picture that is shown: its name in the prompt and in an answer, the call it came back from, which view, and why. */
export type Shown = {
	id: string;
	call: number;
	view: number;
	views: number;
	why: "failure" | "end" | "start" | "gripper" | "subgoal" | "even";
	sha256: string;
};
export type Budget = { pictures: number; bytes: number };

/**
 * The pictures to show, at most the budget's: those around the calls a rule points at (`failures`: the last ones before
 * the call, its own, and the next), the last ones and the first, those where the gripper changed or a subgoal was
 * checked, and then evenly spaced ones. A result's views are shown together or not at all; in the episode's order.
 */
export function pickPictures(v: EpisodeView, failures: number[], budget: Budget): (Shown & { picture: Picture })[] {
	const seen = v.calls.filter((c) => c.pictures.length);
	const taken = new Map<number, Shown["why"]>();
	let [pictures, bytes] = [0, 0];
	const take = (c: ViewedCall | undefined, why: Shown["why"]): boolean => {
		if (!c) return true;
		if (taken.has(c.n)) return true;
		const size = c.pictures.reduce((n, p) => n + p.data.length, 0);
		if (pictures + c.pictures.length > budget.pictures || bytes + size > budget.bytes) return false;
		pictures += c.pictures.length;
		bytes += size;
		taken.set(c.n, why);
		return true;
	};
	for (const n of failures) {
		take(seen.filter((c) => c.n < n).pop(), "failure");
		take(
			seen.find((c) => c.n === n),
			"failure",
		);
		take(
			seen.find((c) => c.n > n),
			"failure",
		);
	}
	take(seen[seen.length - 1], "end");
	take(seen[0], "start");
	const changed = new Set(gripperChanges(v.calls));
	for (const c of seen) if (changed.has(c)) take(c, "gripper");
	for (const c of seen) if (c.subgoal) take(c, "subgoal");
	// As many evenly spaced ones as still fit: fewer, further apart, rather than the first ones that do.
	const rest = seen.filter((c) => !taken.has(c.n));
	const each = Math.max(1, ...rest.map((c) => c.pictures.length));
	const room = Math.min(rest.length, Math.floor((budget.pictures - pictures) / each));
	if (room > 0) for (const c of spaced(rest, room)) take(c, "even");
	let k = 0;
	return seen.flatMap((c) => {
		const why = taken.get(c.n);
		if (!why) return [];
		return c.pictures.map((picture, i) => ({
			id: `F${++k}`,
			call: c.n,
			view: i + 1,
			views: c.pictures.length,
			why,
			sha256: createHash("sha256").update(picture.data).digest("hex"),
			picture,
		}));
	});
}

/** Writes the pictures into `folder` as `<id>.png` or `.jpg`; their paths, in order. */
export function writePictures(folder: string, shown: { id: string; picture: Picture }[]): string[] {
	mkdirSync(folder, { recursive: true });
	return shown.map(({ id, picture }) => {
		const file = join(folder, `${id}.${picture.type === "image/png" ? "png" : "jpg"}`);
		writeFileSync(file, picture.data);
		return file;
	});
}

const SAID = 200;
const INPUT = 400;
const RESULT = 400;

/** One call in a few lines. */
export function callText(c: ViewedCall): string {
	const facts = [
		c.error ? (c.invalid ? "refused: invalid arguments" : "error") : "",
		c.step === null ? "" : `step ${c.step}`,
		c.gripper === null ? "" : `gripper ${c.gripper}`,
	].filter(Boolean);
	return [
		...(c.said ? [`   Planner: ${clip(c.said, SAID)}`] : []),
		`${c.n}. ${c.tool}(${clip(JSON.stringify(c.arguments), INPUT)})${facts.length ? ` [${facts.join(", ")}]` : ""}`,
		`   -> ${c.result === null ? "(no result recorded)" : clip(c.result, RESULT) || "(no text)"}`,
	].join("\n");
}

/**
 * The calls as text in at most `bytes`, and which are in it: all of them, else the ones near `around` and the last,
 * with evenly spaced ones between. Every call in `keep` is in it; an error when even those do not fit.
 */
export function callsText(
	calls: ViewedCall[],
	around: number[],
	keep: number[],
	bytes: number,
): { text: string; listed: number[] } {
	const make = (listed: ViewedCall[]) => {
		const lines: string[] = [];
		let before = 0;
		for (const c of listed) {
			if (c.n > before + 1) lines.push(`(calls ${before + 1} to ${c.n - 1} are left out)`);
			lines.push(callText(c));
			before = c.n;
		}
		if (before < calls.length) lines.push(`(calls ${before + 1} to ${calls.length} are left out)`);
		return { text: lines.join("\n"), listed: listed.map((c) => c.n) };
	};
	const near = (c: ViewedCall) =>
		keep.includes(c.n) || c.n > calls.length - 5 || around.some((n) => Math.abs(c.n - n) <= 2);
	const others = calls.filter((c) => !near(c));
	for (let n = others.length; ; n = Math.floor(n / 2)) {
		const also = new Set(n ? spaced(others, n) : []);
		const out = make(calls.filter((c) => near(c) || also.has(c)));
		if (Buffer.byteLength(out.text) <= bytes) return out;
		if (n === 0) throw new Error(`the episode's calls do not fit ${bytes} bytes`);
	}
}

/** The one JSON object a reply holds: the whole reply, or its one fenced block; a string says why there is none. */
export function replyJson(reply: string): Record<string, unknown> | string {
	const blocks = [...reply.matchAll(/```(?:json)?[ \t]*\r?\n([\s\S]*?)```/g)].map((m) => m[1]);
	if (blocks.length > 1) return "the reply holds more than one fenced block";
	try {
		return obj(JSON.parse(blocks[0] ?? reply)) ?? "the reply is not a JSON object";
	} catch (e) {
		return `the reply is not JSON (${(e as Error).message})`;
	}
}

/** One question to a model: the pictures' files and which try it is, from 1. */
export type Ask = (q: { id: string; prompt: string; images: string[]; attempt: number }) => string;
/** Questions about one episode at most: the first, and again with the reason its answer was refused. */
export const TRIES = 3;
const QUOTED = 2000;

/** Asks until `check` takes the answer, `tries` times at most. A refused answer is quoted with its reason in the next question. */
export function askChecked<T>(
	ask: Ask,
	q: { id: string; prompt: string; images: string[] },
	check: (reply: string) => T | string,
	tries = TRIES,
): { answer: T; tries: number } | { error: string; tries: number } {
	let prompt = q.prompt;
	let error = "";
	for (let attempt = 1; attempt <= tries; attempt++) {
		const reply = ask({ ...q, prompt, attempt });
		const got = check(reply);
		if (typeof got !== "string") return { answer: got, tries: attempt };
		error = got;
		prompt = `${q.prompt}\n\nYour last answer was refused: ${error}.\nIt was:\n${clip(reply.trim(), QUOTED)}\nAnswer again, whole.`;
	}
	return { error, tries };
}
