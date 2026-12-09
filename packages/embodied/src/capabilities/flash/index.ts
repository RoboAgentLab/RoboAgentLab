/**
 * Flash: replay a recorded plan with live grounding and no LLM, for any robot with a Flash hook.
 *
 *   pi -p -e src/<robot> --model flash/replay <the robot's task and Flash flags> "Solve the task."
 *
 * Flash is the planner, and in pi the planner is the model: this module registers a `flash/replay`
 * provider whose every turn is the plan's next tool call (with zero usage; an abort ends the
 * replay). The robot's tools execute it, so the session, `finish`, and the `robot_result` row are
 * exactly those of an LLM run. It is mounted by `defineRobot` for a robot whose spec has `flash`.
 *
 * pi sends the session's id with every request of the session's own loop, and marks its one-off
 * summaries as not to be cached. A turn is given only to a request that carries that id and not that
 * mark; any other request to this model gets an error and leaves the replay where it is. Flash runs
 * no model, so a check that asks the session's model when no other is named for it (the units
 * verifier, a reviewed approval, VDM, an attachment check) gets that error unless one is named:
 * `--aux-model` for any of them; for one alone the deployment's `aux.verify`, `aux.vdm` or
 * `aux.attach`, or `--approval-model`. The dashboard's model check and pi's own summaries always ask
 * the session's model: under Flash they get that error.
 *
 * A branch of a session replays its plan once. The robot starts a new episode at every session
 * start, but when the branch already holds a call Flash sent (a reload, a resume or a fork after the
 * replay began), the start's first turn replays nothing: it marks the episode invalid and says so. A
 * new session, or a branch from before the replay, replays the plan; a Flash turn that sent no call
 * (a plan that could not be loaded, an abort before the first call) does not count. The replay's call
 * ids go on from the highest `flash_<n>` the session holds, so none names an earlier call.
 *
 * What a plan holds, where it lives, and how it meets the live scene are the robot's (its
 * `FlashHook`). Flash loads the robot's program, lets the robot re-localize it (`start`), then walks
 * the plan in order: the robot rewrites each planned call against what it localized (or skips it,
 * or stops the replay), the call runs, and the robot sees its result (`after`). A robot that names
 * its picks gets grasp retries: a pick the robot judges failed is retried in place after replaying
 * its approach (the motion since the last pick or release), and a pick that never takes hold skips
 * its carry up to and including the next release.
 *
 * Each turn goes on from the results of the replay's own calls. When results of other calls follow
 * them (another planner acted in the middle of the replay: a model switched in and back), the robot is
 * no longer where they show it: the replay stops there, says why, and the episode has no claim.
 *
 * Verbatim replay (../replay, `replay/session`) is Flash without re-localization: a recording's
 * calls that ran, sent unchanged. The two are separate providers for now.
 *
 * The replay is independent of the action surface: a plan file may hold the robot's tool-call plan
 * (A2, above: re-anchored by the robot's hook), an action-unit sequence (A1: `act` calls replayed
 * as recorded, nothing to re-anchor) or a program (A3: run once through `run_code`); ./kinds.ts
 * reads the latter two by content, the robot's hook finds them next to its own plans
 * (`<name>_units.json`, `<name>_program.py`), and `--flash-plan <file>` names any kind directly.
 * ./generate.ts writes all three from a solved session. Code runs only from a plan the operator
 * named: `--flash-plan`, or the deployment's `dirs.flash_plans` directory when that is not in the
 * memory library (links followed). A program from the robot's memory library (which the memory sync
 * fills from a dataset), or a tool plan from there that calls `run_code`, is not replayed: the episode
 * is invalid, as when no plan is found; and no replay of such a plan sends `run_code`, whatever its
 * hook rewrites a call into.
 */

import { realpathSync } from "node:fs";
import { homedir } from "node:os";
import { dirname, join, resolve, sep } from "node:path";
import {
	type Api,
	type AssistantMessage,
	createAssistantMessageEventStream,
	createProvider,
	type Message,
	type Model,
	type SimpleStreamOptions,
	type ToolCall,
	type TranscriptContext,
	type Usage,
} from "@earendil-works/pi-ai";
import type { ExtensionAPI } from "@earendil-works/pi-coding-agent";
import { dir } from "../../infra/config.ts";
import { fileLibraryDigest, libraryDigest } from "../../infra/libraries.ts";
import { callId, highestCallNumber } from "../../planner/call-ids.ts";
import { written } from "../memory/index.ts";
import { type CodeProgram, type KindProgram, readKind, replayProgram, replayUnits } from "./kinds.ts";

type Json = Record<string, unknown>;
export type FlashCall = { name: string; arguments: Json };
/**
 * One tool result: its JSON (the text result parsed: the whole text, else the first text part that
 * is JSON, as a `run_code` or `act` result puts its observation after a report line), its images,
 * the result's `details`, and its error text when it failed.
 */
export type FlashReply = { json: Json; images: string[]; details?: Json; error?: string };
/** One planned call; a robot's plans may carry more per entry (e.g. the anchor a waypoint was written against). */
export type FlashEntry = { action: string; arguments: Json };
/** `file`: the file the plan was read from, when the hook says (where it may send run_code from: ./index.ts). */
export type FlashProgram<E extends FlashEntry = FlashEntry> = { name: string; plan: E[]; file?: string };

/** The robot as the replay sees it: tool calls go out as model turns and resolve with their results. */
export type FlashRobot = {
	/** Run `calls` as one turn; their replies, in order. */
	act: (calls: FlashCall[]) => Promise<FlashReply[]>;
	/** Run one motion call; its reply becomes the latest observation. A failed call ends the replay. */
	move: (call: FlashCall) => Promise<FlashReply>;
	/** The latest motion reply (empty before the first). */
	latest: () => FlashReply;
	/** A line of the next turn's text. */
	note: (line: string) => void;
};

/** How a robot's picks are judged and retried. */
export type FlashPicks = {
	/** A grasp that can be judged and retried. */
	isPick: (name: string) => boolean;
	succeeded: (reply: FlashReply) => boolean;
	attempts: number;
	/** Calls that make up a pick's approach, replayed before a retry (the last `keep`). */
	approach: readonly string[];
	keep: number;
	/** Calls besides picks after which the approach starts over. */
	boundary: readonly string[];
	/** The call that ends a failed pick's carry; it is skipped with the carry. */
	release: string;
};

export type Rewritten = FlashCall | FlashCall[] | "skip" | "stop";

/** A replay underway: how the plan meets the live scene. */
export type FlashReplay<E extends FlashEntry = FlashEntry> = {
	/** Anchors located on the live scene, for the summary. */
	localized: number;
	/**
	 * The call to send for `entry`, with its arguments rewritten (several when one planned move is split
	 * into the robot's per-call steps); "skip" to leave it out; "stop" to end the replay.
	 */
	rewrite(entry: E): Rewritten | Promise<Rewritten>;
	/** Called after each sent call (after its retries). */
	after?: (call: FlashCall, reply: FlashReply) => void | Promise<void>;
	/** Retry picks that did not take hold; without it every call runs once. */
	picks?: FlashPicks;
};

/**
 * A robot's Flash: its programs, and how it replays one. `start` and `rewrite` are methods, so a hook
 * over the robot's own program type is a `FlashHook` (what RobotSpec takes).
 */
export type FlashHook<P extends FlashProgram = FlashProgram> = {
	/**
	 * This episode's program; `cwd` resolves relative plan directories (the deployment's `dirs.flash_plans`,
	 * else the robot's memory library). Throws when there is none. A units or program plan found next to
	 * the robot's own (./kinds.ts `kindFiles`) is returned as is: the replay plays it without the hook's
	 * `start`, a program only when its file is in `dirs.flash_plans` outside the library, and a tool plan
	 * from the library that calls `run_code` not at all. A plan from `dirs.flash_plans` is named
	 * `resolve(cwd, dirs.flash_plans)/<file>` (where the replay looks for it: `operatorPlans`).
	 */
	load: (cwd: string) => P | KindProgram | Promise<P | KindProgram>;
	/** The robot's own plan read from one file (`--flash-plan`); without it only units and program files may be named. */
	loadFile?: (path: string) => P | Promise<P>;
	/** Re-localize the program on the live scene (the robot may move and observe) and return the replay. */
	start(program: P, robot: FlashRobot): Promise<FlashReplay<P["plan"][number]>>;
	/** The episode is over: no further calls are sent. */
	over: (latest: FlashReply) => boolean;
	solved: (latest: FlashReply) => boolean;
	/** A tool's text result that is not JSON but still reports the episode (e.g. it has ended), as JSON. */
	textResult?: (text: string) => Json | undefined;
};

/**
 * Register `--flash-reanchor on|off`. A string flag on purpose: pi sets a boolean extension flag to
 * true whatever follows it (`--flash-reanchor=false` was true), so the off switch needs a value pi
 * keeps. Both Flash hooks (../flash/recipe.ts, ../../robots/libero/flash.ts) register it.
 */
export function registerReanchorFlag(pi: ExtensionAPI) {
	pi.registerFlag("flash-reanchor", {
		type: "string",
		default: "on",
		description:
			"Flash re-anchors each point with Molmo (services.molmo): on (default) | off (anchors replay at their recorded positions)",
	});
}

/** Whether Flash re-anchors (`--flash-reanchor on|off`); another value throws, and the replay is invalid. */
export function reanchor(pi: ExtensionAPI): boolean {
	const v = String(pi.getFlag("flash-reanchor") ?? "on")
		.trim()
		.toLowerCase();
	if (v === "on" || v === "off") return v === "on";
	throw new Error(`--flash-reanchor takes on or off, not ${JSON.stringify(v)}`);
}

/** Walk `program`: rewrite each call through the robot, run it, retry picks. */
export async function runFlash<P extends FlashProgram>(hook: FlashHook<P>, program: P, robot: FlashRobot) {
	const replay = await hook.start(program, robot);
	const { picks } = replay;
	const over = () => hook.over(robot.latest());
	let recent: FlashCall[] = [];
	let skipCarry = false;
	for (const entry of program.plan) {
		if (over()) break;
		const name = entry.action;
		if (skipCarry && picks) {
			// A pick that never took hold must not fall through into its carry.
			if (name === picks.release) {
				skipCarry = false;
				recent = [];
				continue;
			}
			if (!picks.isPick(name)) continue;
			skipCarry = false;
		}
		const rewritten = await replay.rewrite(entry);
		if (rewritten === "stop") break;
		if (rewritten === "skip") continue;
		for (const call of Array.isArray(rewritten) ? rewritten : [rewritten]) {
			if (over()) break;
			let reply = await robot.move(call);
			if (picks?.isPick(call.name) && !picks.succeeded(reply)) {
				for (let attempt = 1; attempt < picks.attempts && !over(); attempt++) {
					for (const again of recent) await robot.move({ name: again.name, arguments: { ...again.arguments } });
					reply = await robot.move({ name: call.name, arguments: { ...call.arguments } });
					if (picks.succeeded(reply)) break;
				}
				if (!picks.succeeded(reply)) {
					robot.note("pick unconfirmed, skipping its carry");
					skipCarry = true;
				}
			}
			await replay.after?.(call, reply);
			if (!picks) continue;
			if (picks.isPick(call.name) || picks.boundary.includes(call.name)) recent = [];
			else if (picks.approach.includes(call.name)) recent = [...recent, call].slice(-picks.keep);
		}
	}
	return { done: hook.solved(robot.latest()), anchors: replay.localized, plan: program.plan.length };
}

/** Parse the tool results for `ids` out of the transcript the model turn received. */
function repliesFor(messages: Message[], ids: string[], textResult?: (text: string) => Json | undefined): FlashReply[] {
	const byId = new Map<string, Message>();
	for (const m of messages) if (m.role === "toolResult") byId.set(m.toolCallId, m);
	return ids.map((id) => {
		const m = byId.get(id);
		if (!m || m.role !== "toolResult") return { json: {}, images: [], error: "no tool result" };
		const texts = m.content.flatMap((c) => (c.type === "text" ? [c.text] : []));
		const text = texts.join("\n");
		const images = m.content.flatMap((c) => (c.type === "image" ? [c.data] : []));
		const details = m.details as Json | undefined;
		// The whole text (a robot's toolResult), else a part (an act or run_code result puts its observation
		// after a report part), else a line (a result that joined the two).
		const json = jsonIn([text, ...texts, ...text.split("\n")]);
		if (json === undefined) {
			const reported = textResult?.(text);
			return reported ? { json: reported, images, details } : { json: {}, images, details, error: text };
		}
		return m.isError ? { json, images, details, error: text } : { json, images, details };
	});
}

/** `path` as the system resolves it (links followed), else as written when it does not resolve. */
function realOrAsIs(path: string): string {
	try {
		return realpathSync.native(path);
	} catch {
		return path;
	}
}

/** Whether `entries` (a branch) hold a call the replay sent: a Flash turn with a tool call other than `finish`. */
function replayed(entries: readonly unknown[]): boolean {
	return entries.some((e) => {
		const entry = e as { type?: unknown; message?: { role?: unknown; provider?: unknown; content?: unknown } | null };
		const m = entry.type === "message" ? entry.message : undefined;
		if (m?.role !== "assistant" || m.provider !== MODEL.provider || !Array.isArray(m.content)) return false;
		return m.content.some((c) => c?.type === "toolCall" && c.name !== "finish");
	});
}

/** Another planner's calls ran between the replay's calls and its next turn (`act` throws it; the replay stops). */
class Superseded extends Error {}

/** The tools of the results that follow the last result of `ids` in the transcript (none when no result of them is there). */
function after(messages: Message[], ids: string[]): string[] {
	let last = -1;
	messages.forEach((m, i) => {
		if (m.role === "toolResult" && ids.includes(m.toolCallId)) last = i;
	});
	if (last < 0) return [];
	return messages.slice(last + 1).flatMap((m) => (m.role === "toolResult" ? [m.toolName] : []));
}

/** The first of `candidates` that parses as a JSON object. */
function jsonIn(candidates: string[]): Json | undefined {
	for (const c of candidates) {
		try {
			const v = JSON.parse(c);
			if (v && typeof v === "object" && !Array.isArray(v)) return v as Json;
		} catch {}
	}
	return undefined;
}

/** The tool that runs a program on the env server (code mode). */
const CODE_TOOL = "run_code";
/** Why a plan from elsewhere sends no code. */
const ONLY = `code runs through ${CODE_TOOL} only from a plan that --flash-plan names or a dirs.flash_plans directory holds, outside the memory library and the memory's output directory; to replay it, copy it out (the memory sync rewrites the library) and name the copy`;
/** A call of run_code the replay refused to send: the episode is invalid, as for a plan refused at load. */
class CodeRefused extends Error {}

/** The prefix of the replay's call ids (`flash_<n>`, ../../planner/call-ids.ts). */
const CALL_ID = "flash_";
const ZERO_COST = { input: 0, output: 0, cacheRead: 0, cacheWrite: 0 };
/** Flash runs no model, so every turn reports zero usage. */
const USAGE: Usage = { ...ZERO_COST, totalTokens: 0, cost: { ...ZERO_COST, total: 0 } };
/**
 * What a request gets that is not a turn of the session's own loop, as an error. The asker puts it behind a colon
 * or inside parentheses in a message of its own, so it has no full stop; and it holds no word that pi's retry, or the
 * fallback planner by default (../../planner/fallback.ts), takes for a failure worth another try or another model.
 */
const NOT_A_TURN =
	"flash/replay replays a recorded plan and answers no other request; --aux-model names a model for the checks that take one";
/** The first turn of a later start whose branch already holds the replay: the episode is invalid, nothing is replayed. */
const AGAIN =
	"flash error: this branch of the session already holds a replay of the plan; start a new session (/new, or a new pi run) to replay it again";
const MODEL: Model<"flash"> = {
	id: "replay",
	name: "Flash replay",
	api: "flash",
	provider: "flash",
	baseUrl: "",
	reasoning: false,
	input: ["text", "image"],
	cost: ZERO_COST,
	contextWindow: 100_000_000,
	maxTokens: 16_384,
};

/**
 * Register the `flash/replay` model, replaying the programs of the robot's `hook`. `invalid` marks the
 * episode invalid (../../robot.ts: an env_error): a replay with no program to load is a configuration
 * error, not a failed episode, so evaluations must not count it.
 */
export function flash<P extends FlashProgram>(
	pi: ExtensionAPI,
	hook: FlashHook<P>,
	o: { invalid?: (why: string) => void } = {},
) {
	pi.registerFlag("flash-plan", {
		type: "string",
		default: "",
		description:
			"Replay this plan file instead of searching the robot's plan directories: a units sequence (<name>_units.json, or a JSONL of act lines), a program (.py, or JSON with code), or the robot's own tool-call plan",
	});
	type Turn = { text: string; calls: ToolCall[] };
	let toModel: { resolve: (turn: Turn) => void; reject: (err: Error) => void } | undefined;
	let toReplay: { resolve: (messages: Message[]) => void; reject: (err: Error) => void } | undefined;
	let pending: string[] = [];
	let notes: string[] = [];
	let latest: FlashReply = { json: {}, images: [] };
	let started = false;
	let over = false;
	let stopped: Error | undefined;
	/** Another planner's calls ran after the replay's own: why the replay stopped. */
	let superseded: Superseded | undefined;
	let calls = 0;
	let cwd = process.cwd();
	/** The session's id, which pi sends with every request of the session's own loop. */
	let session: string | undefined;
	/** The session's directory: the memory's output directory unless dirs.memory_out names another. */
	let sessionDir = "";
	/** This replay may send run_code: the operator named its plan (`--flash-plan`, or `operatorPlans`). */
	let code = false;
	/** The session's branch as it is when asked (read at the first turn: the branch can move after the start). */
	let branch: () => readonly unknown[] = () => [];
	/** This start's first turn found the branch's replay: every later turn says so too. */
	let again = false;
	/**
	 * The program library this replay read, by digest (../../infra/libraries.ts): dirs.flash_plans, or the one file
	 * --flash-plan names; null for a plan from the memory library, whose digest the memory records, or before a replay.
	 */
	let plans: string | null = null;

	const say = (turn: Turn) => {
		const f = toModel;
		toModel = undefined;
		f?.resolve(turn);
	};
	const flush = () => {
		const text = notes.join("\n");
		notes = [];
		return text;
	};
	const toolCall = (c: FlashCall): ToolCall => ({
		type: "toolCall",
		id: callId(CALL_ID, ++calls),
		name: c.name,
		arguments: c.arguments as ToolCall["arguments"],
	});

	/** An aborted turn ends the replay: the waiting turn fails, and the plan stops at its next call. */
	function stop() {
		stopped ??= new Error("Flash replay aborted");
		over = true;
		toModel?.reject(stopped);
		toReplay?.reject(stopped);
		toModel = toReplay = undefined;
	}

	async function act(batch: FlashCall[]): Promise<FlashReply[]> {
		if (stopped) throw stopped;
		// Whatever the hook rewrote a plan into: no code from a plan the operator did not name.
		const sent = batch.find((c) => c.name === CODE_TOOL);
		if (sent && !code) throw new CodeRefused(`the replay was to send ${CODE_TOOL}, and ${ONLY}`);
		if (superseded) throw superseded;
		const toolCalls = batch.map(toolCall);
		pending = toolCalls.map((c) => c.id);
		const results = new Promise<Message[]>((resolve, reject) => {
			toReplay = { resolve, reject };
		});
		say({ text: flush(), calls: toolCalls });
		const messages = await results;
		// Results after the replay's own are another planner's calls: the robot is no longer where these results show it.
		const others = after(messages, pending);
		if (others.length) {
			superseded = new Superseded(
				`another planner's calls (${others.join(", ")}) ran after ${pending.at(-1)}: the robot is no longer where its result shows it; the replay stops.`,
			);
			throw superseded;
		}
		return repliesFor(messages, pending, hook.textResult);
	}

	const robot: FlashRobot = {
		act,
		async move(call) {
			const [reply] = await act([call]);
			if (reply.error !== undefined) throw new Error(`${call.name} failed: ${reply.error}`);
			latest = reply;
			return reply;
		},
		latest: () => latest,
		note: (line) => notes.push(line),
	};

	/**
	 * Whether a plan the hook found may send run_code: the deployment names dirs.flash_plans (the hook then searches
	 * there alone, and names its files `resolve(cwd, dirs.flash_plans)/<file>`), the plan's file is in that directory (a
	 * hook that names no file: the directory), and that file, as the system resolves it (links followed), is not in a
	 * place filled by others: the memory library, which the memory sync fills (the memory home, the deployment's memory
	 * directory), or the memory's output directory, which a planner writes (dirs.memory_out, else the session's
	 * directory); wherever dirs.flash_plans points.
	 */
	function operatorPlans(file: string | undefined): boolean {
		const own = dir(pi, "flash_plans");
		if (own === "") return false;
		const place = resolve(cwd, own);
		if (file !== undefined && resolve(dirname(file)) !== place) return false;
		return !filledByOthers(file ?? place);
	}
	/**
	 * Whether `path`, as the system resolves it (links followed), is in a place filled by others: the memory library
	 * (the memory home, the deployment's memory directory, each read as the memory reads it) or the memory's output
	 * directory. A plan --flash-plan names there is what the sync or a planner last wrote, so its code is refused too.
	 */
	function filledByOthers(path: string): boolean {
		const real = realOrAsIs(path);
		const library = [
			process.env.PI_EMBODIED_MEMORY || join(homedir(), ".pi", "embodied", "memory"),
			dir(pi, "memory"),
			dir(pi, "memory_out") || sessionDir,
		]
			.filter((d) => d !== "")
			.map((d) => realOrAsIs(written(d, cwd)));
		return library.some((root) => real === root || real.startsWith(root.endsWith(sep) ? root : root + sep));
	}

	/** `--flash-plan`: the named file as the kind its content says, else as the robot's own plan. */
	async function loadNamed(file: string): Promise<P | KindProgram> {
		const name = file.replace(/^.*[\\/]/, "").replace(/\.(json|jsonl|py)$/, "");
		const kind = readKind(file, name);
		if (kind) return kind;
		if (!hook.loadFile)
			throw new Error(
				`${file} is neither a units sequence nor a program, and this robot's Flash reads its own plans from its plan directories only`,
			);
		return hook.loadFile(file);
	}

	async function run() {
		const t0 = Date.now();
		let status: "success" | "failure" = "failure";
		let summary: string;
		let program: P | KindProgram;
		try {
			const named = String(pi.getFlag("flash-plan") ?? "").trim();
			program = named ? await loadNamed(named) : await hook.load(cwd);
			const own = dir(pi, "flash_plans");
			try {
				plans = named ? fileLibraryDigest(resolve(named)) : own ? libraryDigest(resolve(cwd, own), "skill") : null;
			} catch {
				plans = null;
			}
			// Code runs only from a place the operator named: the memory library is filled by its sync. A hook searches
			// dirs.flash_plans when the deployment names it, else the library; a program's own file must be there too.
			const isProgram = "kind" in program && program.kind === "program";
			const file = isProgram ? (program as CodeProgram).file : (program as FlashProgram).file;
			code =
				named !== "" ? !filledByOthers(resolve(named)) : (!isProgram || file !== undefined) && operatorPlans(file);
			if (!code && isProgram)
				throw new Error(`${(program as CodeProgram).file ?? program.name} holds a program, and ${ONLY}`);
			if (!code && !("kind" in program) && program.plan.some((e) => e.action === CODE_TOOL))
				throw new Error(`the ${program.name} plan calls ${CODE_TOOL}, and ${ONLY}`);
		} catch (err) {
			if (stopped) return;
			summary = `flash error: no program to replay: ${err instanceof Error ? err.message : String(err)}`;
			o.invalid?.(summary);
			over = true;
			finish(status, summary);
			return;
		}
		try {
			const seconds = () => `${((Date.now() - t0) / 1000).toFixed(1)} s`;
			if ("kind" in program && program.kind === "units") {
				notes.push(`replaying the ${program.name} unit sequence`);
				const out = await replayUnits(program, robot, hook.over);
				status = hook.solved(robot.latest()) ? "success" : "failure";
				summary = `replayed the ${program.name} unit sequence: ${out.sent} of ${program.units.length} units sent (pure replay, nothing re-anchored), ${seconds()}`;
			} else if ("kind" in program && program.kind === "program") {
				notes.push(`replaying the ${program.name} program through run_code`);
				const out = await replayProgram(program, robot);
				status = hook.solved(robot.latest()) ? "success" : "failure";
				summary = `ran the ${program.name} program once through run_code (${out.status}), ${seconds()}`;
			} else {
				notes.push(`replaying the ${program.name} program`);
				const out = await runFlash(hook, program, robot);
				status = out.done ? "success" : "failure";
				summary = `replayed the ${program.name} program: ${out.plan} actions, ${out.anchors} anchors re-localized, ${seconds()}`;
			}
		} catch (err) {
			if (stopped) return;
			summary = `flash error: ${err instanceof Error ? err.message : String(err)}`;
			if (err instanceof CodeRefused) o.invalid?.(summary);
		}
		over = true;
		// Not this replay's episode any more (also when a hook went on past the refusal): no claim, and why.
		if (superseded) {
			say({ text: [flush(), superseded.message].filter(Boolean).join("\n"), calls: [] });
			return;
		}
		finish(status, summary);
	}

	/** The replay's last turn: `finish`, or, when no call id can be made any more, the turn fails with why. */
	function finish(status: "success" | "failure", summary: string) {
		let call: ToolCall;
		try {
			call = toolCall({ name: "finish", arguments: { status, summary } });
		} catch (err) {
			const f = toModel;
			toModel = undefined;
			f?.reject(err instanceof Error ? err : new Error(String(err)));
			return;
		}
		say({ text: flush(), calls: [call] });
	}

	/** The next turn of the replay: the plan's next tool calls, or `finish` once it is done. */
	function next(messages: Message[], signal?: AbortSignal): Promise<Turn> {
		if (signal?.aborted) stop();
		if (over)
			return Promise.resolve({ text: again ? AGAIN : "Flash replay already ran in this session.", calls: [] });
		// One replay per branch: the robot started a new episode, but this branch's plan was replayed before it.
		if (!started && replayed(branch())) {
			over = again = true;
			o.invalid?.(AGAIN);
			return Promise.resolve({ text: AGAIN, calls: [] });
		}
		const turn = new Promise<Turn>((resolve, reject) => {
			toModel = { resolve, reject };
		});
		signal?.addEventListener("abort", stop, { once: true });
		if (!started) {
			started = true;
			void run();
		} else {
			const f = toReplay;
			toReplay = undefined;
			f?.resolve(messages);
		}
		return turn;
	}

	function streamSimple(model: Model<Api>, context: TranscriptContext, options?: SimpleStreamOptions) {
		const stream = createAssistantMessageEventStream();
		const message: AssistantMessage = {
			role: "assistant",
			content: [],
			api: model.api,
			provider: model.provider,
			model: model.id,
			usage: { ...USAGE, cost: { ...USAGE.cost } },
			stopReason: "stop",
			timestamp: Date.now(),
		};
		// Not the session's own loop asking for its next turn: answered with an error, before anything of the replay
		// is read or changed. pi marks its one-off summaries with cacheRetention "none", the bug report's included,
		// which carries the session's id.
		if (session === undefined || options?.sessionId !== session || options?.cacheRetention === "none") {
			message.stopReason = "error";
			message.errorMessage = NOT_A_TURN;
			stream.push({ type: "error", reason: "error", error: message });
			stream.end();
			return stream;
		}
		next(context.messages as Message[], options?.signal).then(
			(turn) => {
				stream.push({ type: "start", partial: message });
				if (turn.text) {
					message.content.push({ type: "text", text: turn.text });
					stream.push({ type: "text_start", contentIndex: 0, partial: message });
					stream.push({ type: "text_delta", contentIndex: 0, delta: turn.text, partial: message });
					stream.push({ type: "text_end", contentIndex: 0, content: turn.text, partial: message });
				}
				for (const call of turn.calls) {
					const contentIndex = message.content.push(call) - 1;
					stream.push({ type: "toolcall_start", contentIndex, partial: message });
					stream.push({ type: "toolcall_end", contentIndex, toolCall: call, partial: message });
				}
				message.stopReason = turn.calls.length ? "toolUse" : "stop";
				stream.push({ type: "done", reason: message.stopReason, message });
				stream.end();
			},
			(err: Error) => {
				message.stopReason = options?.signal?.aborted ? "aborted" : "error";
				message.errorMessage = err.message;
				stream.push({ type: "error", reason: message.stopReason, error: message });
				stream.end();
			},
		);
		return stream;
	}

	pi.registerProvider(
		createProvider({
			id: "flash",
			name: "Flash",
			auth: { apiKey: { name: "Flash", resolve: async () => ({ auth: {} }) } },
			models: [MODEL],
			api: { stream: streamSimple, streamSimple },
		}),
	);

	pi.on("session_start", (_event, ctx) => {
		cwd = ctx.cwd;
		session = ctx.sessionManager.getSessionId();
		sessionDir = ctx.sessionManager.getSessionDir?.() ?? "";

		// Call ids go on from the session's highest, so no call of the replay names an earlier one (of any branch).
		calls = highestCallNumber({ getEntries: () => ctx.sessionManager.getEntries?.() ?? [] }, CALL_ID);
		branch = () => ctx.sessionManager.getBranch();
		started = over = code = again = false;
		plans = null;
		stopped = superseded = toModel = toReplay = undefined;
		pending = [];
		notes = [];
		latest = { json: {}, images: [] };
	});
	return {
		/** The digest of the program library this session's replay read (see `plans`). */
		plansDigest: () => plans,
	};
}
