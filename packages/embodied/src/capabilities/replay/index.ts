/**
 * Verbatim replay of a recorded pi-embodied session, for any robot (`--replay`).
 *
 *   pi -p -e packages/embodied/src/robots/<robot> -e packages/embodied/src/capabilities/replay \
 *     [-e packages/embodied/src/capabilities/dashboard --dashboard] --model replay/session \
 *     --replay <session.jsonl | session dir> <the robot's usual task flags> "Replay the session."
 *
 * The replay is the planner, and in pi the planner is the model: this extension registers a
 * `replay/session` provider whose every turn is the recorded session's next assistant turn: its
 * text and its tool calls with their recorded arguments, all of a turn's calls together, in order
 * (with zero usage; an abort ends the replay). The robot's own tools execute them, so the session,
 * `finish` and the `robot_result` row are exactly those of a real run. After the last recorded turn
 * the replay ends; a recording without `finish` ends with a text turn, and the robot reports the
 * episode at shutdown. Without a UI (print mode), a replay that ends before the recording's end (it
 * stops at a call whose outcome diverged, its "Replay stopped" turn, or pi ends the run first: an
 * abort, or a refusal that ends the episode), or has no recording to replay (no `--replay`, or one
 * that cannot be read), sets the process's exit code to 1; one that runs to the recording's end
 * leaves the exit code as it is.
 *
 * pi sends the session's id with every request of the session's own loop, and marks its one-off
 * summaries as not to be cached. A recorded turn is given only to a request that carries that id
 * and not that mark; any other request to this model gets an error and leaves the replay where it
 * is. A replay runs no model, so a check that asks the session's model when no other is named for
 * it (the units verifier, the units' demo brief of --units-video-ref, a reviewed approval, VDM, an
 * attachment check) gets that error unless one is named: `--aux-model` for any of them; the
 * deployment's `aux.verify` for the verifier and the demo brief; for one alone `aux.vdm`,
 * `aux.attach` or `--approval-model`. The dashboard's model check and pi's own summaries always
 * ask the session's model: under a replay they get that error.
 *
 * The calls are verbatim: results of this run never change them. Calls that never ran in the
 * recording are skipped with a note: those pi answered without entering their tool (a refusal by
 * the robot base, the operator, ../gumi or any other extension's hook, arguments that did not parse
 * or validate, an unknown tool, an abort before the call: pi times every tool it enters, and such a
 * result has no time; a recording without pi's times, and a refusal a tool raised itself, are read
 * by the texts of NOT_RUN below), those whose tool returned, as no error, that it did nothing
 * (didNothing below), those an earlier replay withheld (the recording is itself a replay's
 * session), and every call of a reply that did not end normally (stopReason other than
 * toolUse/stop: pi runs none of them; a reply cut at the output token limit may carry truncated
 * arguments); replayed, they would move the robot where the recorded run did not. A call the
 * recording holds no result for is skipped too: after an abort, a kill or a quit the recording does
 * not say whether such a call started, or how far it ran. Calls to pi's workspace-writing tools
 * (write, edit, bash) are skipped too: replayed, they would rewrite the recorded run's files. A
 * recorded policy_goal (../policy) that ran, or that the recording holds no result for, is not sent
 * either: its policy chooses each move with the session's model while it runs, and a replay runs
 * none; the replay stops before its turn. A
 * replayed call whose outcome diverges from the recording's ends the replay at that call, even
 * inside a multi-call turn (the rest of the turn is blocked unsent; every turn with a robot tool or
 * finish runs one call at a time): one that fails where the recorded one did not (the robot erred,
 * broke, stopped answering, or refuses the call now), or that succeeds where the recorded one
 * failed (the robot is now where the recording never went), or whose outcome is unknown where the
 * recorded one's was known, or the other way round (a motion that timed out may have moved the
 * robot, or not: outcome below). A call fails with an error result, or with a result whose details
 * report a failure (reportsFailure below: the real arms return a motion that failed so; what the
 * robot's look-only tools report so moves nothing, and is no failure here), or with RoboTwin's or
 * LIBERO's answer once the episode is over (ENDED below). A failure where the recorded call failed
 * too, or an unknown outcome where the recorded one's was unknown too, is noted and the replay goes
 * on.
 *
 * The task comes from the robot's usual flags; a warning goes to stderr when the recording's
 * `robot_task` entry differs from this run's.
 *
 * This is Flash (../flash, `flash/replay`) without re-localization: Flash also sends recorded calls,
 * but first lets the robot's hook rewrite each one against the live scene and retries failed picks.
 * The two stay separate providers for now.
 */

import { readFileSync, statSync } from "node:fs";
import { resolve } from "node:path";
import {
	type Api,
	type AssistantMessage,
	createAssistantMessageEventStream,
	createProvider,
	type Message,
	type Model,
	type SimpleStreamOptions,
	type ToolCall,
	type ToolResultMessage,
	type TranscriptContext,
	type Usage,
} from "@earendil-works/pi-ai";
import type { ExtensionAPI, ExtensionContext } from "@earendil-works/pi-coding-agent";
import { sessionFiles } from "../../infra/session-files.ts";
import { NON_MOTION, unknownOutcome } from "../../planner/closed-loop.ts";
import { STRAY_REFUSAL } from "../../primitives/arguments.ts";
import { TASK_ENTRY, WITHHOLD_EVENT } from "../../robot.ts";

type Json = Record<string, unknown>;
/**
 * A recorded call; `error` is what its recorded result says of its failure, if it failed: an error result, or a
 * result whose details report a failure (reportsFailure); `unknown`, that the failure left the robot's state
 * unknown (outcome).
 */
export type Call = { name: string; arguments: Json; error?: string; unknown?: true };
/**
 * `blocked`: the turn's calls a replay does not send, with the reason: they never ran in the recording, or
 * (`unfinished`) the recording holds no result for them.
 */
export type Turn = {
	text: string;
	thinking: string;
	calls: Call[];
	blocked: { name: string; reason: string; unfinished?: true }[];
};
export type Recording = { path: string; turns: Turn[]; task?: Json; finished: boolean };

/** pi's tools that change the workstation, not the robot. */
const SKIP = new Set(["write", "edit", "bash"]);
/**
 * Tools whose recorded call a replay cannot send: policy_goal (../policy) hands the goal to a policy that chooses each
 * move with the session's model while the call runs. A replay runs no model; and given the recorded run's store, the
 * policy answers the recorded goal from it, with no move. The replay stops before the turn of such a call that ran, or
 * that the recording holds no result for; one that never ran is skipped.
 */
const UNREPLAYABLE = new Set(["policy_goal"]);
/** The replay's own refusal of the calls it withholds after a divergence, and the pattern that reads it back. */
const withheld = (why: string) => `replay stopped (${why}); this recorded call was not sent`;
const WITHHELD = /^replay stopped \([\s\S]*\); this recorded call was not sent$/;
/**
 * Error results of calls that never executed, by their text: pi's own (a block without a reason, an abort
 * before the call ran, an unknown tool) and the block reasons of the robot base (../../robot.ts; UNGRANTED
 * below, STRAY_REFUSAL), the operator (../operator.ts), ../gumi's stale drop, the units verifier, the memory
 * guard and a replay. A recording with pi's times does not depend on this list for a call pi answered itself
 * (neverEntered below); the texts read a recording without them and, in any recording, a refusal that a tool
 * raised itself.
 */
const NOT_RUN = [
	WITHHELD,
	/^Tool execution was blocked$/,
	/^Operation aborted$/,
	/^Tool \S+ not found$/,
	/^Tool call "\S+" was not executed: the response hit the output token limit/,
	/^\S+ is not available\.$/,
	/^The robot failed: [\s\S]*The episode is over\.$/,
	/^The episode is finished\.$/,
	/^Planner \w+ budget exhausted; the episode is over\.$/,
	/^operator (submitted a terminal verdict|aborted this run)/,
	/^refused; request_scene_reset/,
	/^finish refused/,
	/was not executed; decide again from the current observation\.$/,
	/^file access (is disabled|denied)/,
];
/**
 * The robot base's refusal of a tool it did not grant, naming that tool. Only the refused call's own: a
 * robot tool that called another (ctx.executeTool) and failed with the refusal's text did run.
 */
const UNGRANTED = /^(\S+) is not one of the tools \S+ gives the planner\.$/;
/** Whether the text of an error result says that call `c` never ran. */
const refused = (c: ToolCall, text: string) =>
	NOT_RUN.some((p) => p.test(text.trim())) ||
	[UNGRANTED, STRAY_REFUSAL].some((p) => p.exec(text.trim())?.[1] === c.name);
const resultText = (m: { content: { type: string; text?: string }[] }) =>
	m.content.flatMap((c) => (c.type === "text" && c.text ? [c.text] : [])).join(" ");
/** The text of a result that is no error, for a note; a content that does not read as a list of parts has none. */
const said = (m: ToolResultMessage) => {
	try {
		return resultText(m);
	} catch {
		return "";
	}
};
const brief = (s: string) => s.replace(/\s+/g, " ").slice(0, 300);

const isJson = (v: unknown): v is Json => typeof v === "object" && v !== null && !Array.isArray(v);
/**
 * Tools that are not the robot's and change nothing of it, whose outcome the closed-loop gate never reads (it reads the
 * robot's own tools and the scene resets): finish (its details are the claim), pi's file tools, the web tools, the
 * object and asset memory, the audit.
 */
const NOT_ROBOT: ReadonlySet<string> = new Set([
	"finish",
	"read",
	"ls",
	"grep",
	"find",
	"web_search",
	"web_fetch",
	"remember_object",
	"recall_objects",
	"forget_object",
	"retrieve_asset_reference",
	"write_audit",
]);
/** Whether `tool` changes nothing of the robot: its look-only tools (NON_MOTION, but halt_arm), and NOT_ROBOT. */
const movesNothing = (tool: string) => (NON_MOTION.has(tool) && tool !== "halt_arm") || NOT_ROBOT.has(tool);
/**
 * A real arm's motion that returned but whose state step could not be recorded afterwards (../../primitives/steps.ts
 * and the UR5e's own add `state_capture_error`; the Piper's own says so in its error): the error is the capture's, not
 * the motion's, whose outcome is known. Its details as a recorded step holds them: the motion's own result under
 * `result`, without that error. Not of units `act` (../../modes/units): an act ends at a unit whose result has an
 * error, so a capture that failed there left the act's later units unrun.
 */
const CAPTURE = /^failed to capture state after /;
const motionOf = (tool: string, details: unknown) => {
	if (tool === "act" || !isJson(details) || typeof details.error !== "string" || !CAPTURE.test(details.error))
		return details;
	const { error: _capture, state_capture_error: _why, ...result } = details;
	return { result };
};
/**
 * Whether a call of `tool` failed by what its result's details report: a tool that returns its failure instead of
 * throwing it, in the fields ../../planner/closed-loop.ts reads too, or in units' `ran`. A real arm's motion that
 * failed (`error`: ../../primitives/steps.ts, the UR5e's and the Piper's own), a simulator's motion that its
 * observation reports as refused (`result.error`, LIBERO's `result.refused`), a run_code program that failed (`status`: ../../modes/code), units
 * `act` that ran no unit (`ran` 0) or had no demo brief (`error`: ../../modes/units), the operator's tools (`error`:
 * ../operator.ts). A timeout, and an outcome reported unknown, are outcome()'s unknown kind. Not of the tools that
 * change nothing of the robot (movesNothing): the look-only ones (NON_MOTION: observation, perception, planning,
 * checks, metadata) report what they could not see, plan, check or read; halting an arm is not one of them here.
 */
function reportsFailure(tool: string, details: unknown): boolean {
	if (movesNothing(tool) || !isJson(details)) return false;
	const nested = isJson(details.result) ? details.result : {};
	return (
		Boolean(details.error) ||
		Boolean(nested.error) ||
		Boolean(nested.refused) ||
		details.status === "error" ||
		details.ran === 0
	);
}
/**
 * What a result that is no error but reports a failure says of it, for a note: the error its details give, else its
 * text.
 */
const reported = (details: unknown, text: string) => {
	const d = isJson(details) ? details : {};
	const nested = isJson(d.result) ? d.result : {};
	for (const e of [d.error, nested.error, nested.refused]) if (typeof e === "string" && e.trim()) return e;
	return text;
};
/**
 * A call's outcome: it succeeded, it failed (an error, details that report a failure, or a robot tool's ENDED answer),
 * or its outcome is unknown: a failure after which the robot may have moved, or not (a motion that timed out), by
 * ../../planner/closed-loop.ts's unknownOutcome; not for the robot's look-only tools, which move nothing. And what its
 * result says of it.
 */
type Outcome = { kind: "succeeded" | "failed" | "unknown"; text: string };
const outcome = (
	tool: string,
	r: { isError: boolean; content: readonly { type: string; text?: string }[]; details?: unknown },
	text: () => string,
): Outcome => {
	const details = motionOf(tool, r.details);
	const kind =
		!movesNothing(tool) && unknownOutcome({ ...r, details }) !== undefined
			? "unknown"
			: r.isError || reportsFailure(tool, details) || (!movesNothing(tool) && ENDED.test(text()))
				? "failed"
				: "succeeded";
	// A result that is no failure gives no text: a note quotes failures only.
	return { kind, text: kind === "succeeded" ? "" : r.isError ? text() : reported(details, text()) };
};

/**
 * The errors that the operator's tools (../operator.ts), a robot of ../../primitives/steps.ts and the UR5e return, as no
 * error, for a call that did nothing: a verdict refused, no scene reset, a reset not confirmed or a run the operator
 * aborted, a robot that is not up.
 */
const NOTHING_DONE =
	/^(verdict refused; no active confirmed attempt|this robot has no operator scene reset|scene reset not confirmed|operator aborted this run; finish without further motion|robot not initialized; see the session start error|ur5e is not initialized; see the session start error)$/;
/**
 * A simulator's motion tool that refused because the episode was over or the task solved (its observation's
 * `result.error`). BEHAVIOR's server says the same of a primitive whose phases ran into the step limit: only a result
 * that did no work (`worked`) is a refusal.
 */
const OVER = /^the (task is (already )?solved|episode is over)\b/;
/**
 * What RoboTwin's and LIBERO's motion tools answer once the episode is over, as no error: the whole text of a call that
 * did nothing, or the error its details give (a geometry tool's).
 */
const ENDED =
	/^(Episode is terminal \(eval_success=\w+, budget_exhausted=\w+\); call finish\.|Episode already ended \(terminated=\w+(, truncated=\w+)?\)\.)$/;
/** Whether a simulator's motion result reports work done: control or env steps, or VLA chunks. */
const worked = (r: Json) => ["steps", "env_steps", "control_steps", "chunks_used"].some((k) => Number(r[k]) > 0);
/**
 * Whether a result that is no error says that its call did nothing: units `act` (../../modes/units) ran no unit
 * (`ran` 0) or had no demo brief to run with (video_ref); run_code (../../modes/code) returned before the program ran
 * (`status` "error" and no `run`: refused, declined, not confirmed or aborted); NOTHING_DONE; OVER; ENDED; a LIBERO
 * motion refused before any step (`result.refused` with `steps_used` 0). An act's
 * details are its last unit's, and units try the next unit after a refusal in `result.error`: an act that ran units is
 * no OVER refusal, whatever its last unit says.
 */
function didNothing(c: ToolCall, r: ToolResultMessage): boolean {
	const d = r.details;
	if (!isJson(d)) return false;
	const nested = isJson(d.result) ? d.result : {};
	return (
		d.ran === 0 ||
		/^video_ref failed: /.test(said(r)) ||
		(c.name === "run_code" && d.status === "error" && d.run === undefined) ||
		(typeof d.error === "string" && NOTHING_DONE.test(d.error)) ||
		ENDED.test(said(r)) ||
		(typeof d.error === "string" && ENDED.test(d.error)) ||
		(typeof nested.refused === "string" && Number(nested.steps_used) === 0 && !(Number(d.ran) > 0)) ||
		(typeof nested.error === "string" && OVER.test(nested.error) && !worked(nested) && !(Number(d.ran) > 0))
	);
}

/** Why a call the recording holds no result for is not sent. */
const NO_RESULT = "the recording holds no result for it";
/**
 * Whether pi answered a recorded call itself, without entering its tool, by pi's own record: the call's
 * arguments did not parse (pi stores `{}` and the parse error), or, in a recording with pi's times, its result
 * has none (a hook's block or throw, arguments that failed validation, an unknown tool, an abort before the
 * call: of a call, pi times its tool's execute() and nothing before it).
 */
const neverEntered = (c: ToolCall, r: ToolResultMessage, timed: boolean) =>
	c.argumentsError !== undefined || (timed && typeof r.durationMs !== "number");

/**
 * What a request gets that is not a turn of the session's own loop, as an error. The asker puts it behind a colon
 * or inside parentheses in a message of its own, so it has no full stop; and it holds no word that pi's retry, or the
 * fallback planner by default (../../planner/fallback.ts), takes for a failure worth another try or another model.
 */
const NOT_A_TURN =
	"replay/session replays recorded turns and answers no other request; --aux-model names a model for the checks that take one";

/** The custom entry recording which session this run replays. */
export const REPLAY_ENTRY = "replay_source";

/**
 * The session file at `path`, or the newest session file pi wrote in the directory `path`
 * (../../infra/session-files.ts: the cell's other .jsonl files there, the recipe among them, are not sessions).
 */
export function sessionFile(path: string): string {
	if (!statSync(path).isDirectory()) return path;
	const files = sessionFiles(path).sort((a, b) => statSync(b).mtimeMs - statSync(a).mtimeMs);
	if (!files.length)
		throw new Error(
			`no session file pi wrote in ${path} (a regular file <time>_<session id>.jsonl, with that id in its first line); a session saved under another name or linked is read when named`,
		);
	return files[0];
}

/** The recorded assistant turns with tool calls, and the task, on the branch ending at the session's last entry. */
export function loadRecording(path: string): Recording {
	const file = sessionFile(resolve(path));
	const entries = readFileSync(file, "utf8")
		.split("\n")
		.filter((l) => l.trim())
		.map((l) => JSON.parse(l) as Json)
		.filter((e) => typeof e.id === "string");
	const byId = new Map(entries.map((e) => [e.id as string, e]));
	const branch: Json[] = [];
	for (let e = entries.at(-1); e; e = typeof e.parentId === "string" ? byId.get(e.parentId) : undefined)
		branch.unshift(e);
	// A call's result is the one of its own turn: a result between its reply and the next one. An id that a
	// later reply uses again does not lend its result to this call. pi writes a turn's results in the order of
	// its calls, so calls of one reply that share an id (a server that sends none) take that id's results in turn.
	const resultsOf = new Map<Json, Map<string, ToolResultMessage[]>>();
	let own: Map<string, ToolResultMessage[]> | undefined;
	// pi records how long a reply took and how long a tool's execute() ran (durationMs); an older pi recorded
	// neither. In a recording with either, a result without a time is read as one pi made itself, without entering
	// the tool.
	let timed = false;
	// The last result under each id on the branch. In a recording without times an error result is read by the texts
	// alone: there a call whose result is an error is not sent when that result, or the last result under its id,
	// is a listed refusal.
	const last = new Map<string, ToolResultMessage>();
	for (const e of branch) {
		const m = e.type === "message" ? (e.message as Message) : undefined;
		if (m?.role === "assistant") {
			own = new Map();
			resultsOf.set(e, own);
		} else if (m?.role === "toolResult" && own) own.set(m.toolCallId, [...(own.get(m.toolCallId) ?? []), m]);
		if (m?.role === "toolResult") last.set(m.toolCallId, m);
		if ((m?.role === "assistant" || m?.role === "toolResult") && typeof m.durationMs === "number") timed = true;
	}
	const turns: Turn[] = [];
	let task: Json | undefined;
	for (const e of branch) {
		if (e.type === "custom" && e.customType === TASK_ENTRY) task = e.data as Json;
		const m = e.type === "message" ? (e.message as AssistantMessage) : undefined;
		if (m?.role !== "assistant") continue;
		// pi runs the calls of a reply that ended normally only: an errored or aborted reply's calls never
		// ran, and a reply cut at the output token limit ("length") has calls whose arguments may be truncated.
		const abnormal = m.stopReason === "toolUse" || m.stopReason === "stop" ? undefined : m.stopReason;
		const results = resultsOf.get(e);
		const calls: Call[] = [];
		const blocked: Turn["blocked"] = [];
		const taken = new Map<string, number>();
		for (const c of m.content) {
			if (c.type !== "toolCall") continue;
			const nth = taken.get(c.id) ?? 0;
			taken.set(c.id, nth + 1);
			const r = results?.get(c.id)?.[nth];
			const error = r?.isError ? resultText(r) : undefined;
			// The recorded outcome. A result that is no error but whose details report a failure: the call failed, or
			// (didNothing) never ran.
			const o = r && outcome(c.name, r, () => error ?? said(r));
			const end = timed ? undefined : last.get(c.id);
			if (abnormal !== undefined)
				blocked.push({
					name: c.name,
					reason: `the reply ended with stopReason "${abnormal}"${abnormal === "length" ? ", so its arguments may be truncated" : ""}`,
				});
			// No result: the recording does not say whether this call started, or how far it ran. Sent, it would count
			// as a call that succeeded.
			else if (!r || !o) blocked.push({ name: c.name, reason: NO_RESULT, unfinished: true });
			else if (
				neverEntered(c, r, timed) ||
				(error !== undefined && (refused(c, error) || (end?.isError && refused(c, resultText(end))))) ||
				(!r.isError && o.kind !== "succeeded" && didNothing(c, r))
			)
				blocked.push({
					name: c.name,
					reason: brief(o.kind === "succeeded" ? said(r) : o.text).trim() || "its result says nothing",
				});
			else
				calls.push({
					name: c.name,
					arguments: c.arguments,
					...(o.kind === "succeeded" ? {} : { error: o.text }),
					...(o.kind === "unknown" ? { unknown: true as const } : {}),
				});
		}
		if (!calls.length && !blocked.length) continue;
		const text = m.content.flatMap((c) => (c.type === "text" ? [c.text] : [])).join("\n");
		const thinking = m.content.flatMap((c) => (c.type === "thinking" ? [c.thinking] : [])).join("\n");
		turns.push({ text, thinking, calls, blocked });
	}
	const finished = turns.some((t) => t.calls.some((c) => c.name === "finish"));
	return { path: file, turns, task, finished };
}

/** Fields where this run's task differs from the recorded one, as `key: recorded -> now`. */
export function taskDiff(recorded: Json, now: Json | undefined): string[] {
	const keys = [...new Set([...Object.keys(recorded), ...Object.keys(now ?? {})])];
	return keys.flatMap((k) => {
		const a = recorded[k] === undefined ? "" : String(recorded[k]);
		const b = now?.[k] === undefined ? "" : String(now[k]);
		return a === b ? [] : [`${k}: ${a || "(none)"} -> ${b || "(none)"}`];
	});
}

const ZERO_COST = { input: 0, output: 0, cacheRead: 0, cacheWrite: 0 };
/** A replay runs no model, so every turn reports zero usage. */
const USAGE: Usage = { ...ZERO_COST, totalTokens: 0, cost: { ...ZERO_COST, total: 0 } };
const MODEL: Model<"replay"> = {
	id: "session",
	name: "Session replay",
	api: "replay",
	provider: "replay",
	baseUrl: "",
	reasoning: false,
	input: ["text", "image"],
	cost: ZERO_COST,
	contextWindow: 100_000_000,
	maxTokens: 16_384,
};

export default function replay(pi: ExtensionAPI) {
	pi.registerFlag("replay", {
		type: "string",
		description:
			"Recorded pi session for --model replay/session: a .jsonl, or a session dir (its newest session file pi wrote, <time>_<id>.jsonl)",
	});

	let recording: Recording | undefined;
	let loadError: string | undefined;
	let cursor = 0;
	let started = false;
	let over = false;
	let hasUI = false;
	/** The session's id, which pi sends with every request of the session's own loop. */
	let session: string | undefined;
	/** The calls of the turn in flight, with what the recording says of each one's failure (Call.error, .unknown). */
	/** The calls of the last turn given; `ended` once pi ended the call (it ran, or a hook blocked it). */
	let emitted: { id: string; name: string; recorded?: string; unknown?: true; ended?: true }[] = [];
	/** Why the replay stopped inside the current batch: its first call whose outcome diverged from the recording. */
	let halt: string | undefined;
	let ids = 0;

	const warn = (ctx: ExtensionContext | undefined, s: string) => {
		if (ctx?.hasUI) ctx.ui.notify(s, "warning");
		else console.error(`[replay] ${s}`);
	};
	/**
	 * The replay ends before the recording's end, or has no recording: without a UI, pi exits with 1 (it keeps an
	 * extension's exit code when its own is 0).
	 */
	const endShort = () => {
		over = true;
		if (!hasUI) process.exitCode = 1;
	};
	/**
	 * The run ends (agent_end, or an aborted request): the replay does not resume in this session. A run pi ends before
	 * the replay's end (a refusal that ends the batch, such as a spent budget, or an abort) ends it short: a call of the
	 * last batch diverged, or recorded calls are left unsent. An abort ends a batch at the call it lands in: pi runs
	 * none of the batch's later calls, a recorded finish included.
	 */
	const runEnds = () => {
		if (!started) return;
		const left =
			emitted.some((e) => !e.ended) ||
			recording?.turns.slice(cursor).some((t) => t.calls.some((c) => !SKIP.has(c.name)));
		if (!over && (halt !== undefined || left)) endShort();
		over = true;
	};

	/** The reason to withhold call `id`: a call of the turn in flight once one of its calls diverged. */
	const withholds = (id: string) =>
		halt !== undefined && emitted.some((x) => x.id === id) ? withheld(halt) : undefined;
	pi.on("session_start", (_event, ctx) => {
		// The robot base asks this first, before every other tool_call hook of the robot's
		// (../../robot.ts WITHHOLD_EVENT).
		pi.events.emit(WITHHOLD_EVENT, withholds);
		hasUI = ctx.hasUI;
		session = ctx.sessionManager.getSessionId();
		cursor = ids = 0;
		started = over = false;
		emitted = [];
		recording = loadError = halt = undefined;
		const path = pi.getFlag("replay");
		if (!path) return;
		try {
			recording = loadRecording(resolve(ctx.cwd, String(path)));
		} catch (err) {
			loadError = `cannot read --replay ${path}: ${err instanceof Error ? err.message : String(err)}`;
			warn(ctx, loadError);
		}
	});

	pi.on("before_agent_start", (_event, ctx) => {
		if (!pi.getFlag("replay") || started) return;
		if (ctx.model?.provider !== "replay") warn(ctx, `--replay is set but the model is not replay/session`);
		const recorded = recording?.task;
		if (!recorded) return;
		const now = ctx.sessionManager
			.getBranch()
			.filter(
				(e) => e.type === "custom" && e.customType === TASK_ENTRY && (e.data as Json)?.robot === recorded.robot,
			)
			.pop();
		const diff = taskDiff(recorded, now?.type === "custom" ? (now.data as Json) : undefined);
		if (diff.length) warn(ctx, `this run's task differs from the recorded robot_task: ${diff.join("; ")}`);
	});

	// Whatever ended the run (finish, a terminating block, an abort).
	pi.on("agent_end", runEnds);

	/** How this run's outcome of an emitted call diverged from the recording's, if it did. */
	const divergence = (e: (typeof emitted)[number], o: Outcome) => {
		const then = e.recorded === undefined ? "succeeded" : e.unknown ? "unknown" : "failed";
		if (o.kind === then) return undefined;
		const now =
			o.kind === "succeeded"
				? `${e.name} succeeded`
				: o.kind === "failed"
					? `${e.name} failed: ${brief(o.text)}`
					: `${e.name}'s outcome is unknown: ${brief(o.text)}`;
		return `${now}; ${
			then === "succeeded"
				? "it succeeded in the recording"
				: then === "failed"
					? `it failed in the recording (${brief(e.recorded ?? "")})`
					: `its outcome was unknown in the recording (${brief(e.recorded ?? "")})`
		}`;
	};

	// A multi-call turn stops at its first diverging call: the rest of the batch is blocked unsent.
	// Robot tools and finish are sequential, so pi runs such a batch one call at a time and this hook
	// sees each outcome before the next call is prepared. Every call ends here, also one another
	// handler blocked (the robot's gate, the operator), which gets no tool_result.
	pi.on("tool_execution_end", (event) => {
		const e = emitted.find((x) => x.id === event.toolCallId);
		if (!e) return;
		e.ended = true;
		if (halt !== undefined) return;
		// An untyped tool's result may come without content.
		const content = event.result?.content ?? [];
		halt = divergence(
			e,
			outcome(e.name, { isError: event.isError, content, details: event.result?.details }, () =>
				resultText({ content }),
			),
		);
	});
	// The same refusal where no robot base asks first (a replay loaded before the robot, or without one).
	pi.on("tool_call", (event) => {
		const reason = withholds(event.toolCallId);
		return reason === undefined ? undefined : { block: true, reason };
	});

	/**
	 * Failures among the results of the last replayed calls, as notes; `stop` when an outcome differs
	 * from the recording's (divergence): a call failed where the recorded one succeeded (the robot erred
	 * or broke), succeeded where it failed (the robot is now where the recording never went), or its
	 * outcome is unknown where the recorded one's was known, or the other way round.
	 */
	function failures(messages: Message[]): { notes: string[]; stop: boolean } {
		const results = new Map<string, ToolResultMessage>();
		for (const m of messages) if (m.role === "toolResult") results.set(m.toolCallId, m);
		let stop = false;
		const notes = emitted.flatMap((e) => {
			const m = results.get(e.id);
			if (stop) return [`${e.name} not sent`];
			if (!m) return [`${e.name}: no result; continuing`];
			const o = outcome(e.name, m, () => resultText(m));
			const diverged = divergence(e, o);
			if (diverged !== undefined) {
				stop = true;
				return [diverged];
			}
			return o.kind === "failed"
				? [`${e.name} failed, as in the recording: ${brief(o.text)}; continuing`]
				: o.kind === "unknown"
					? [`${e.name}'s outcome is unknown, as in the recording: ${brief(o.text)}; continuing`]
					: [];
		});
		return { notes, stop };
	}

	/** The next turn: the recording's next tool-call turn, or a closing text turn. */
	function next(messages: Message[]): { notes: string[]; text: string; thinking: string; calls: ToolCall[] } {
		const failed = started ? failures(messages) : { notes: [], stop: false };
		const notes = failed.notes;
		emitted = [];
		halt = undefined;
		const end = (text: string) => ({
			notes,
			text: [...notes.map((n) => `replay: ${n}`), text].join("\n"),
			thinking: "",
			calls: [],
		});
		if (over) return end("The replay already ran in this session.");
		if (!started) {
			started = true;
			if (recording) {
				pi.appendEntry(REPLAY_ENTRY, { session: recording.path, turns: recording.turns.length });
				notes.push(`${recording.turns.length} recorded turns from ${recording.path}`);
			}
		}
		if (!recording) {
			endShort();
			return end(loadError ?? "no --replay session given; nothing to replay.");
		}
		if (failed.stop) {
			endShort();
			return end(
				`Replay stopped: a call's outcome diverged from the recording's; no further recorded motion is sent (${cursor} of ${recording.turns.length} turns replayed).`,
			);
		}
		while (cursor < recording.turns.length) {
			const turn = recording.turns[cursor++];
			for (const b of turn.blocked)
				notes.push(`skipped ${b.name} (${b.unfinished ? b.reason : `it never ran in the recording: ${b.reason}`})`);
			// One the recording holds no result for may have run, and moved the robot, before the run was cut.
			if (
				turn.calls.some((c) => UNREPLAYABLE.has(c.name)) ||
				turn.blocked.some((b) => b.unfinished && UNREPLAYABLE.has(b.name))
			) {
				over = true;
				return end(
					`Replay stopped at the recording's policy_goal: its policy chooses each move with the session's model while it runs, and a replay runs none; no further recorded motion is sent (${cursor - 1} of ${recording.turns.length} turns replayed).`,
				);
			}
			for (const c of turn.calls)
				if (SKIP.has(c.name)) notes.push(`skipped ${c.name} (it would rewrite the recorded run's files)`);
			const calls = turn.calls
				.filter((c) => !SKIP.has(c.name))
				.map(
					(c): ToolCall => ({
						type: "toolCall",
						id: `replay_${++ids}`,
						name: c.name,
						arguments: structuredClone(c.arguments) as ToolCall["arguments"],
					}),
				);
			if (!calls.length) continue;
			const kept = turn.calls.filter((c) => !SKIP.has(c.name));
			emitted = calls.map((c, i) => ({
				id: c.id,
				name: c.name,
				...(kept[i].error !== undefined ? { recorded: kept[i].error } : {}),
				...(kept[i].unknown ? { unknown: true as const } : {}),
			}));
			const text = [...notes.map((n) => `replay: ${n}`), turn.text].filter(Boolean).join("\n");
			return { notes, text, thinking: turn.thinking, calls };
		}
		over = true;
		return end(
			recording.finished
				? "Replay complete: all recorded turns were replayed."
				: "Replay complete: the recording has no finish; the episode is reported at shutdown.",
		);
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
		if (options?.signal?.aborted) {
			runEnds();
			message.stopReason = "aborted";
			message.errorMessage = "Replay aborted";
			stream.push({ type: "error", reason: "aborted", error: message });
			stream.end();
			return stream;
		}
		const turn = next(context.messages as Message[]);
		if (!hasUI) for (const n of turn.notes) console.error(`[replay] ${n}`);
		stream.push({ type: "start", partial: message });
		if (turn.thinking) {
			const contentIndex = message.content.push({ type: "thinking", thinking: turn.thinking }) - 1;
			stream.push({ type: "thinking_start", contentIndex, partial: message });
			stream.push({ type: "thinking_delta", contentIndex, delta: turn.thinking, partial: message });
			stream.push({ type: "thinking_end", contentIndex, content: turn.thinking, partial: message });
		}
		if (turn.text) {
			const contentIndex = message.content.push({ type: "text", text: turn.text }) - 1;
			stream.push({ type: "text_start", contentIndex, partial: message });
			stream.push({ type: "text_delta", contentIndex, delta: turn.text, partial: message });
			stream.push({ type: "text_end", contentIndex, content: turn.text, partial: message });
		}
		for (const call of turn.calls) {
			const contentIndex = message.content.push(call) - 1;
			stream.push({ type: "toolcall_start", contentIndex, partial: message });
			stream.push({ type: "toolcall_end", contentIndex, toolCall: call, partial: message });
		}
		message.stopReason = turn.calls.length ? "toolUse" : "stop";
		stream.push({ type: "done", reason: message.stopReason, message });
		stream.end();
		return stream;
	}

	pi.registerProvider(
		createProvider({
			id: "replay",
			name: "Replay",
			auth: { apiKey: { name: "Replay", resolve: async () => ({ auth: {} }) } },
			models: [MODEL],
			api: { stream: streamSimple, streamSimple },
		}),
	);
}
