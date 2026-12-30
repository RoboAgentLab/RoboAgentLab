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
 * recording does not say the end of is not sent either: one it holds no result for (after an abort,
 * a kill or a quit the recording does not say whether such a call started, or how far it ran), and
 * one whose result is an abort's inside its tool (cutBy below: the texts of the robots' own checks
 * and of the env servers' client, a run_code program cancelled; a scene reset whose wait for the
 * operator the abort ended, OPERATOR_CANCELLED below). When a recorded call that a replay
 * sends and that may move the robot or finishes (any tool but the look-only ones and pi's file
 * tools) comes after such a call that may have moved the robot itself, the replay sends the
 * turn's calls before it and stops there: the later calls start from where it left the robot. When
 * none does (at the recording's end, say), it is skipped. A line of the recording that does not
 * parse is left out with a note, as pi leaves it out (a run killed while pi wrote an entry). A
 * session that branches (pi's /tree) is replayed along the branch ending at its last entry; one with
 * a call off that branch that ran, or may have (a result that does not say it never ran, or no
 * result), is refused: the robot went where the branch's calls do not start from. A finish that
 * never ran, before which the units verifier's retreat lifted a gripper (the units_verify entry
 * written right before its result holds a lift that ran; the verifier refused it, or a later hook
 * did), moved the robot: it is sent again, so that this run's verifier lifts again and judges anew,
 * and the replay refuses it itself when no hook before its own does (the replay is loaded after the
 * robot, so its hook comes after the robot's). The replay stops at such a finish when this run's
 * verifier did not lift the same arms before it (it is off, its lift did not run, or the finish was
 * refused before the verifier saw it), or had no model of its own to judge it. Calls to pi's
 * workspace-writing tools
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
import { VERIFY_ENTRY } from "../../modes/units/types.ts";
import { NON_MOTION, RESETS, unknownOutcome } from "../../planner/closed-loop.ts";
import { STRAY_REFUSAL } from "../../primitives/arguments.ts";
import { TASK_ENTRY, WITHHOLD_EVENT } from "../../robot.ts";

type Json = Record<string, unknown>;
/**
 * A recorded call; `error` is what its recorded result says of its failure, if it failed: an error result, or a
 * result whose details report a failure (reportsFailure); `unknown`, that the failure left the robot's state
 * unknown (outcome). `lifted`: a finish that never ran, before which the units verifier's retreat lifted a gripper
 * (the arms it lifted: liftedArms below): the robot moved. A replay sends it so that this run's verifier lifts again, and refuses it
 * itself when nothing else does.
 */
export type Call = { name: string; arguments: Json; error?: string; unknown?: true; lifted?: string[] };
/**
 * `blocked`: the turn's calls a replay does not send, with the reason: they never ran in the recording, or
 * (`unfinished`) the recording does not say how far they ran: it holds no result for them, or their result is an
 * abort's (cutBy and OPERATOR_CANCELLED below). `cut`: the turn's first unfinished call that may have moved the robot or made the claim
 * (matters below), with `at`, how many of `calls` come before it.
 */
export type Turn = {
	text: string;
	thinking: string;
	calls: Call[];
	blocked: { name: string; reason: string; unfinished?: true }[];
	cut?: { at: number; name: string; reason: string };
};
/** `unread`: how many of the file's lines do not parse and are left out. */
export type Recording = { path: string; turns: Turn[]; task?: Json; finished: boolean; unread: number };

/**
 * Recorded calls a replay leaves out, and why: pi's tools that change the workstation, not the robot, and a question to
 * the operator (../ask-operator.ts), which moved nothing.
 */
const FILES = "it would rewrite the recorded run's files";
const SKIP: ReadonlyMap<string, string> = new Map([
	["write", FILES],
	["edit", FILES],
	["bash", FILES],
	["recall", "it searched the recorded run's libraries for its planner, and a replay plans nothing"],
	["load_skill", "it read the recorded run's skill library for its planner, and a replay plans nothing"],
	["find_skills", "it searched the recorded run's skill library for its planner, and a replay plans nothing"],
	["save_skill", "it proposed a skill of the recorded run, and a replay proposes none"],
	["ask_operator", "the recorded run's operator was asked, and a replay asks nobody"],
]);
/**
 * Tools whose recorded call a replay cannot send: policy_goal (../policy) hands the goal to a policy that chooses each
 * move with the session's model while the call runs. A replay runs no model; and given the recorded run's store, the
 * policy answers the recorded goal from it, with no move. The replay stops before the turn of such a call that ran, or
 * that the recording holds no result for; one that never ran is skipped.
 */
const UNREPLAYABLE = new Set(["policy_goal"]);
/** The replay's own refusal of a recorded finish that never ran after the verifier's lift (Call.lifted), and its pattern. */
const refusedToo = (why: string) => `replay refused this call, as the recording's did not run (${why})`;
const REFUSED_TOO = /^replay refused this call, as the recording's did not run \([\s\S]*\)$/;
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
	REFUSED_TOO,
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
	// A call that gave up waiting for the robot (../../robot.ts: another call had it; ../gumi: the operator had it).
	/^aborted while another robot call ran$/,
	/^aborted while the operator had the robot$/,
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
 * Whether a call of `tool` may move the robot, or makes the episode's claim: what a recorded call after it starts
 * from. Not pi's workspace-writing tools, which a replay does not send.
 */
const matters = (tool: string) => !SKIP.has(tool) && (tool === "finish" || !movesNothing(tool));
/**
 * What an abort raises inside a tool once the tool ran: the robots' own check between a motion's steps (the Franka
 * arms, the UR5e, the Piper: "tool operation interrupted"; RoboCasa and RoboTwin: "interrupted"; xpolicy_act between
 * a chunk's actions, lerobot_act and rl_policy_act between their steps), and the env servers' client (../../infra/rpc.ts) for a call it had not sent, or released while
 * the server still ran it or the one before.
 */
const CUT = [
	/^tool operation interrupted$/,
	/^interrupted$/,
	/^xpolicy_act interrupted$/,
	/^lerobot_act interrupted$/,
	/^rl_policy_act interrupted$/,
	/^\S+: aborted$/,
	/^\S+: aborted; the server is still running it$/,
	/^\S+: aborted waiting for .+, which the server is still running$/,
];
/**
 * What a result says of the abort that cut its call while it ran, else undefined: one of CUT as an error result's
 * text, or as the error its details give (the real arms and RoboCasa return it as no error: `error`,
 * `result.error`), or `result.interrupted`, or a run_code program's `run.cancelled`. The recording does not say how
 * far such a call ran.
 */
function cutBy(r: ToolResultMessage): string | undefined {
	const d = isJson(r.details) ? r.details : {};
	const nested = isJson(d.result) ? d.result : {};
	for (const e of [r.isError ? said(r) : undefined, d.error, nested.error])
		if (typeof e === "string" && CUT.some((p) => p.test(e.trim()))) return e.trim();
	if (nested.interrupted === true) return "interrupted";
	// Code mode waits an aborted program out and returns what it ran of it (../../modes/code: `run.cancelled`).
	return isJson(d.run) && d.run.cancelled === true ? "cancelled" : undefined;
}
/**
 * What an operator's tool says when an abort ends its wait for the operator's answer (../operator.ts). A verdict that
 * was asked for and never given moved nothing: its call is not sent, as one that never ran. A scene reset was cut
 * (WAIT_CUT): the operator had been asked to restore the scene, the recording does not say how far they got, and the
 * robot's own reset after it did not run. Not a cut to stop at when the next recorded call that may move the robot is
 * a scene reset that ran to its end (restoredAfter below): that one restores the scene whatever this one left of it.
 */
const OPERATOR_CANCELLED = /^operator request cancelled$/;
const WAIT_CUT = "an abort ended its wait for the operator, who may have changed the scene";
const VERDICT = "request_operator_verdict";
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
		((c.name === "run_code" || c.name === "use_skill") && d.status === "error" && d.run === undefined) ||
		(typeof d.error === "string" && NOTHING_DONE.test(d.error)) ||
		ENDED.test(said(r)) ||
		(typeof d.error === "string" && ENDED.test(d.error)) ||
		(typeof nested.refused === "string" && Number(nested.steps_used) === 0 && !(Number(d.ran) > 0)) ||
		(typeof nested.error === "string" && OVER.test(nested.error) && !worked(nested) && !(Number(d.ran) > 0))
	);
}

/**
 * The arms whose gripper the units verifier's retreat lifted before it judged a finish, by its units_verify entry
 * (../../planner/verify.ts): those of its lifts that ran, sorted ("" for a robot of one arm). None for a hold
 * refusal (no retreat) and for a retreat whose lifts were all skipped or refused.
 */
const liftedArms = (check: unknown): string[] =>
	isJson(check) && Array.isArray(check.retreat)
		? check.retreat
				.flatMap((r: unknown) =>
					isJson(r) && typeof r.ran === "string" ? [typeof r.arm === "string" ? r.arm : ""] : [],
				)
				.sort()
		: [];
/** Why a call the recording holds no result for is not sent. */
const NO_RESULT = "the recording holds no result for it";
/** The reason of a call that never ran whose result has no text. */
const NOTHING = "its result says nothing";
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

/**
 * How many calls that ran, or may have, a recording holds off the branch a replay follows, and the first one's name.
 * Counted like the branch's own: a call that matters with a result that does not say it never ran, or with no result
 * (the run ended while it ran, or before it).
 */
type Strays = { count: number; first?: string };

/**
 * The recorded assistant turns with tool calls, and the task, on the branch ending at the session's last entry. A line
 * that does not parse is left out, as pi leaves it out (a run killed while pi appended an entry leaves its last line
 * cut; pi closes that line when the session is opened again and writes on after it): nothing refers to such an entry.
 * A session that branches (pi's /tree) with a call off that branch that ran, or may have, is refused: the robot went
 * where the branch's calls do not start from.
 */
export function loadRecording(path: string): Recording {
	const file = sessionFile(resolve(path));
	let unread = 0;
	let firstError: unknown;
	const entries = readFileSync(file, "utf8")
		.split("\n")
		.filter((l) => l.trim())
		.flatMap((l): Json[] => {
			try {
				const e: unknown = JSON.parse(l);
				return isJson(e) ? [e] : [];
			} catch (err) {
				firstError ??= err;
				unread++;
				return [];
			}
		})
		.filter((e) => typeof e.id === "string");
	const byId = new Map(entries.map((e) => [e.id as string, e]));
	if (unread) {
		// Nothing but the session's first line is left: no recording. And an entry whose parent is not in the file
		// is one of a file damaged otherwise: pi's cut line is its last, or one nothing refers to.
		if (!entries.some((e) => e.type !== "session")) throw firstError;
		const hangs = entries.find((e) => typeof e.parentId === "string" && !byId.has(e.parentId));
		if (hangs)
			throw new Error(
				`${unread} of its lines do not parse, and the entry before ${String(hangs.id)} (${String(hangs.parentId)}) is not in the file`,
			);
	}
	const branch: Json[] = [];
	const onBranch = new Set<Json>();
	for (let e = entries.at(-1); e && !onBranch.has(e); ) {
		branch.unshift(e);
		onBranch.add(e);
		e = typeof e.parentId === "string" ? byId.get(e.parentId) : undefined;
	}
	const messageOf = (e: Json) => (e.type === "message" ? (e.message as Message) : undefined);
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
		const m = messageOf(e);
		if (m?.role === "assistant") {
			own = new Map();
			resultsOf.set(e, own);
		} else if (m?.role === "toolResult" && own) own.set(m.toolCallId, [...(own.get(m.toolCallId) ?? []), m]);
		if (m?.role === "toolResult") last.set(m.toolCallId, m);
		if ((m?.role === "assistant" || m?.role === "toolResult") && typeof m.durationMs === "number") timed = true;
	}
	// Off the branch a result is its reply's by the entries between them: the reply is the nearest one before it.
	const strayOf = new Map<Json, Map<string, ToolResultMessage[]>>();
	for (const e of entries) {
		const m = messageOf(e);
		if (onBranch.has(e) || m?.role !== "toolResult") continue;
		let reply = typeof e.parentId === "string" ? byId.get(e.parentId) : undefined;
		for (let hops = 0; reply && messageOf(reply)?.role !== "assistant" && hops < entries.length; hops++)
			reply = typeof reply.parentId === "string" ? byId.get(reply.parentId) : undefined;
		if (!reply || messageOf(reply)?.role !== "assistant") continue;
		const its = strayOf.get(reply) ?? new Map<string, ToolResultMessage[]>();
		its.set(m.toolCallId, [...(its.get(m.toolCallId) ?? []), m]);
		strayOf.set(reply, its);
	}
	// The units verifier's entry for a finish is the one it wrote right before that finish's result: between them
	// lie only entries that are no messages (the units' state). On the branch and off it.
	const checkOf = new Map<ToolResultMessage, unknown>();
	for (const e of entries) {
		const m = messageOf(e);
		if (m?.role !== "toolResult" || m.toolName !== "finish") continue;
		let p = typeof e.parentId === "string" ? byId.get(e.parentId) : undefined;
		for (let hops = 0; p && p.type !== "message" && hops < entries.length; hops++) {
			if (p.type === "custom" && p.customType === VERIFY_ENTRY) {
				checkOf.set(m, p.data);
				break;
			}
			p = typeof p.parentId === "string" ? byId.get(p.parentId) : undefined;
		}
	}
	/** A reply's calls as a replay reads them: those to send, those not to, and the first unfinished one that matters. */
	const read = (m: AssistantMessage, results: Map<string, ToolResultMessage[]> | undefined, on: boolean) => {
		// pi runs the calls of a reply that ended normally only: an errored or aborted reply's calls never
		// ran, and a reply cut at the output token limit ("length") has calls whose arguments may be truncated.
		const abnormal = m.stopReason === "toolUse" || m.stopReason === "stop" ? undefined : m.stopReason;
		const calls: Call[] = [];
		const blocked: Turn["blocked"] = [];
		let cut: Turn["cut"];
		const taken = new Map<string, number>();
		const unfinished = (name: string, reason: string) => {
			blocked.push({ name, reason, unfinished: true });
			if (matters(name)) cut ??= { at: calls.length, name, reason };
		};
		for (const c of m.content) {
			if (c.type !== "toolCall") continue;
			const nth = taken.get(c.id) ?? 0;
			taken.set(c.id, nth + 1);
			const r = results?.get(c.id)?.[nth];
			const error = r?.isError ? resultText(r) : undefined;
			// The recorded outcome. A result that is no error but whose details report a failure: the call failed, or
			// (didNothing) never ran.
			const o = r && outcome(c.name, r, () => error ?? said(r));
			const end = timed || !on ? undefined : last.get(c.id);
			const cancelled = error !== undefined && OPERATOR_CANCELLED.test(error.trim()) ? error.trim() : undefined;
			const aborted = r && cutBy(r);
			const arms = c.name === "finish" && r ? liftedArms(checkOf.get(r)) : [];
			if (abnormal !== undefined)
				blocked.push({
					name: c.name,
					reason: `the reply ended with stopReason "${abnormal}"${abnormal === "length" ? ", so its arguments may be truncated" : ""}`,
				});
			// No result: the recording does not say whether this call started, or how far it ran. Sent, it would count
			// as a call that succeeded.
			else if (!r || !o) unfinished(c.name, NO_RESULT);
			// pi's own record of a call that never entered its tool, and the listed refusals, come before an abort's
			// text: a result pi made itself says nothing of a tool that ran.
			else if (
				neverEntered(c, r, timed) ||
				(error !== undefined && (refused(c, error) || (end?.isError && refused(c, resultText(end)))))
			) {
				// A finish that never ran, refused after the verifier's lift (by the verifier, or by a later hook): the
				// lift moved the robot. Sent, so that this run's verifier lifts as it did.
				if (error !== undefined && arms.length)
					calls.push({ name: c.name, arguments: c.arguments, error, lifted: arms });
				else
					blocked.push({
						name: c.name,
						reason: brief(o.kind === "succeeded" ? said(r) : o.text).trim() || NOTHING,
					});
			}
			// A verdict the operator was asked for and an abort ended the wait of: nothing ran of it.
			else if (cancelled !== undefined && c.name === VERDICT) blocked.push({ name: c.name, reason: cancelled });
			// An abort cut it while it ran. (A look-only call moved nothing however far it ran: no stop is made at it.)
			else if (aborted !== undefined) unfinished(c.name, `an abort cut it while it ran: ${brief(aborted)}`);
			else if (cancelled !== undefined) unfinished(c.name, `${WAIT_CUT}: ${cancelled}`);
			else if (!r.isError && o.kind !== "succeeded" && didNothing(c, r))
				blocked.push({ name: c.name, reason: brief(o.text).trim() || NOTHING });
			else
				calls.push({
					name: c.name,
					arguments: c.arguments,
					...(o.kind === "succeeded" ? {} : { error: o.text }),
					...(o.kind === "unknown" ? { unknown: true as const } : {}),
				});
		}
		return { calls, blocked, cut };
	};
	const strays: Strays = { count: 0 };
	for (const e of entries) {
		const m = messageOf(e);
		if (m?.role !== "assistant") continue;
		// A reply off the branch: its calls whose results say they ran, and its first unfinished one. A reply on the
		// branch with results off it (the tree was left between a reply and a result): the calls those say ran.
		const on = onBranch.has(e);
		if (on && !strayOf.has(e)) continue;
		const { calls, cut } = read(m, strayOf.get(e), false);
		const ran = [...(!on && cut ? [cut.name] : []), ...calls.filter((c) => matters(c.name)).map((c) => c.name)];
		strays.count += ran.length;
		strays.first ??= ran[0];
	}
	if (strays.count)
		throw new Error(
			`the session branches (pi's /tree), and ${strays.count} call${strays.count === 1 ? "" : "s"} off the branch ending at its last entry ran, or may have (the first: ${strays.first}): the robot went where this branch's calls do not start from, and a replay follows one branch`,
		);
	const turns: Turn[] = [];
	let task: Json | undefined;
	for (const e of branch) {
		if (e.type === "custom" && e.customType === TASK_ENTRY) task = e.data as Json;
		const m = e.type === "message" ? (e.message as AssistantMessage) : undefined;
		if (m?.role !== "assistant") continue;
		const { calls, blocked, cut } = read(m, resultsOf.get(e), true);
		if (!calls.length && !blocked.length) continue;
		const text = m.content.flatMap((c) => (c.type === "text" ? [c.text] : [])).join("\n");
		const thinking = m.content.flatMap((c) => (c.type === "thinking" ? [c.thinking] : [])).join("\n");
		turns.push({ text, thinking, calls, blocked, ...(cut ? { cut } : {}) });
	}
	// A scene reset whose wait for the operator an abort ended, when the next call that may move the robot is a scene
	// reset that ran to its end: no stop is made at it.
	// From the last turn back: a wait that is no stop does not end the search of the one before it.
	for (let i = turns.length - 1; i >= 0; i--) {
		const cut = turns[i].cut;
		if (cut?.reason.startsWith(`${WAIT_CUT}: `) && restoredAfter(turns, i, cut.at)) delete turns[i].cut;
	}
	const finished = turns.some((t) => t.calls.some((c) => c.name === "finish" && !c.lifted));
	return { path: file, turns, task, finished, unread };
}

/**
 * Whether, after the first `at` calls of turn `i`, the next recorded call that may move the robot is a scene reset
 * that succeeded. A turn with a cut call of its own ends the search at that call.
 */
function restoredAfter(turns: Turn[], i: number, at: number): boolean {
	for (let j = i; j < turns.length; j++) {
		const t = turns[j];
		const from = j === i ? at : 0;
		const to = j !== i && t.cut ? t.cut.at : t.calls.length;
		const next = t.calls.slice(from, to).find((c) => matters(c.name));
		if (next) return (RESETS as readonly string[]).includes(next.name) && next.error === undefined && !next.unknown;
		if (j !== i && t.cut) return false;
	}
	return false;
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
	let emitted: {
		id: string;
		name: string;
		recorded?: string;
		unknown?: true;
		ended?: true;
		/** A recorded finish that never ran after the verifier's lift (Call.lifted). */
		lifted?: string[];
		/** How many entries this session's verifier had written when the call started. */
		liftsBefore?: number;
		/** Why the replay stops at this call though its outcome is the recording's (a lifted finish: `unlifted`). */
		stop?: string;
	}[] = [];
	/** Why the replay stopped inside the current batch: its first call whose outcome diverged from the recording. */
	let halt: string | undefined;
	/**
	 * The closing text of a replay that stops at a recorded call the recording does not say the end of (Turn.cut),
	 * once the calls of its turn before it are sent.
	 */
	let cutStop: string | undefined;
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
		if (!over && cutStop !== undefined) warn(undefined, cutStop);
		if (!over && (halt !== undefined || cutStop !== undefined || left)) endShort();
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
		recording = loadError = halt = cutStop = undefined;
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

	/** The entries this session's units verifier has written. */
	const verifies = (ctx: ExtensionContext) =>
		ctx.sessionManager
			.getBranch()
			.flatMap((e) => (e.type === "custom" && e.customType === VERIFY_ENTRY ? [e.data] : []));
	/**
	 * Why the replay stops at a recorded finish that never ran after the verifier's lift, once this run refused it too:
	 * this run's verifier did not judge it with a model of its own (it asked the replay's, which answers no such
	 * request; refused so, the finish would be let through unchecked once the verifier's error budget is spent), or
	 * did not lift the arms the recording's lifted before it, so the robot is not where the recorded calls after it
	 * start from. The replay's own refusal quotes the recorded one, whatever that says: it is read for neither.
	 */
	const unlifted = (e: (typeof emitted)[number], said: string, ctx: ExtensionContext) => {
		if (!REFUSED_TOO.test(said.trim()) && said.includes(NOT_A_TURN))
			return `finish was refused as in the recording, but the units verifier had no model of its own to judge it (name one: --aux-model, or the deployment's aux.verify)`;
		const now = [
			...new Set(
				verifies(ctx)
					.slice(e.liftsBefore ?? 0)
					.flatMap(liftedArms),
			),
		].sort();
		const then = e.lifted ?? [];
		if (now.length === then.length && now.every((a, i) => a === then[i])) return undefined;
		const arms = (list: string[]) =>
			list.some(Boolean) ? `the ${list.join(" and ")} gripper${list.length > 1 ? "s" : ""}` : "the gripper";
		return `finish was refused as in the recording, but before it this run's units verifier lifted ${now.length ? arms(now) : "no gripper"} where the recording's lifted ${arms(then)} (the verifier is off, its lift did not run, or the finish was refused before the verifier saw it: replay with the units verifier on as the recorded run had it, and the replay loaded after the robot)`;
	};

	/** How this run's outcome of an emitted call diverged from the recording's, if it did. */
	const divergence = (e: (typeof emitted)[number], o: Outcome) => {
		if (e.stop !== undefined) return e.stop;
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
	pi.on("tool_execution_start", (event, ctx) => {
		const e = emitted.find((x) => x.id === event.toolCallId);
		if (e?.lifted) e.liftsBefore = verifies(ctx).length;
	});
	pi.on("tool_execution_end", (event, ctx) => {
		const e = emitted.find((x) => x.id === event.toolCallId);
		if (!e) return;
		e.ended = true;
		if (halt !== undefined) return;
		// An untyped tool's result may come without content.
		const content = event.result?.content ?? [];
		if (e.lifted && event.isError) e.stop = unlifted(e, resultText({ content }), ctx);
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
		if (reason !== undefined) return { block: true, reason };
		// A recorded finish that never ran after the verifier's lift: refused here when no hook before this one
		// refused it (this run's verifier let it through, or is off), so that it does not run where the recording's
		// did not. With the replay loaded after the robot (the command above) this hook comes after the robot's; loaded
		// before it, this refusal comes first, the verifier lifts nothing, and the replay stops at this finish.
		const e = emitted.find((x) => x.id === event.toolCallId);
		return e?.lifted ? { block: true, reason: refusedToo(brief(e.recorded ?? "")) } : undefined;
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
			if (!m) return [`${e.name}: no result${cutStop === undefined ? "; continuing" : ""}`];
			const o = outcome(e.name, m, () => resultText(m));
			const diverged = divergence(e, o);
			if (diverged !== undefined) {
				stop = true;
				return [diverged];
			}
			// Before a stop at a cut call, the replay does not go on.
			const on = cutStop === undefined ? "; continuing" : "";
			return o.kind === "failed"
				? [`${e.name} failed, as in the recording: ${brief(o.text)}${on}`]
				: o.kind === "unknown"
					? [`${e.name}'s outcome is unknown, as in the recording: ${brief(o.text)}${on}`]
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
				if (recording.unread)
					notes.push(
						`${recording.unread} line${recording.unread === 1 ? "" : "s"} of the recording ${recording.unread === 1 ? "does" : "do"} not parse (a run killed while pi wrote an entry leaves one) and ${recording.unread === 1 ? "is" : "are"} left out, as pi leaves them out`,
					);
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
		if (cutStop !== undefined) {
			const text = cutStop;
			cutStop = undefined;
			endShort();
			return end(text);
		}
		while (cursor < recording.turns.length) {
			const turn = recording.turns[cursor++];
			// A call the recording does not say the end of, with recorded calls after it that a replay sends and that
			// move the robot or make the claim: those start from where it left the robot. The replay sends the turn's
			// calls before it and stops. With none after it, it is skipped like the turn's other calls not sent.
			const policy =
				turn.calls.some((c) => UNREPLAYABLE.has(c.name)) ||
				turn.blocked.some((b) => b.unfinished && UNREPLAYABLE.has(b.name));
			const cut = policy ? undefined : turn.cut;
			const stops =
				cut !== undefined &&
				(turn.calls.slice(cut.at).some((c) => matters(c.name)) ||
					recording.turns.slice(cursor).some((t) => t.calls.some((c) => matters(c.name))));
			let named = false;
			for (const b of turn.blocked) {
				// The stop names its call itself.
				if (stops && !named && b.unfinished && b.name === cut?.name && b.reason === cut.reason) named = true;
				else
					notes.push(
						`skipped ${b.name} (${b.unfinished ? b.reason : `it never ran in the recording: ${b.reason}`})`,
					);
			}
			// One the recording holds no result for may have run, and moved the robot, before the run was cut.
			if (
				turn.calls.some((c) => UNREPLAYABLE.has(c.name)) ||
				turn.blocked.some((b) => b.unfinished && UNREPLAYABLE.has(b.name))
			) {
				endShort();
				return end(
					`Replay stopped at the recording's policy_goal: its policy chooses each move with the session's model while it runs, and a replay runs none; no further recorded motion is sent (${cursor - 1} of ${recording.turns.length} turns replayed).`,
				);
			}
			const before = stops && cut ? turn.calls.slice(0, cut.at) : turn.calls;
			for (const c of before) if (SKIP.has(c.name)) notes.push(`skipped ${c.name} (${SKIP.get(c.name)})`);
			const stopText =
				stops && cut
					? `Replay stopped at the recording's ${cut.name} (${cut.reason}): the recording does not say how far it ran, and recorded calls after it start from where it left the robot; no further recorded motion is sent (${cursor - 1} of ${recording.turns.length} turns replayed).`
					: undefined;
			const calls = before
				.filter((c) => !SKIP.has(c.name))
				.map(
					(c): ToolCall => ({
						type: "toolCall",
						id: `replay_${++ids}`,
						name: c.name,
						arguments: structuredClone(c.arguments) as ToolCall["arguments"],
					}),
				);
			if (!calls.length && stopText !== undefined) {
				endShort();
				return end(stopText);
			}
			if (!calls.length) continue;
			cutStop = stopText;
			const kept = before.filter((c) => !SKIP.has(c.name));
			emitted = calls.map((c, i) => ({
				id: c.id,
				name: c.name,
				...(kept[i].error !== undefined ? { recorded: kept[i].error } : {}),
				...(kept[i].unknown ? { unknown: true as const } : {}),
				...(kept[i].lifted ? { lifted: kept[i].lifted } : {}),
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
