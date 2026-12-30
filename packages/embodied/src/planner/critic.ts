/**
 * The critic (--critic after_failure | after_action, the registry's `loop/critic`). After a failure: when a robot tool's call fails, a model reads
 * the task, the call, what came back and the latest camera views, and its short diagnosis is appended to the
 * result the planner sees. The model is `--aux-model` / the deployment's `aux.verify`, else the session's.
 *
 * A failed call is one that ran and ended in an error, or whose details say the call failed: an `error` (a text or an
 * object) or `ok: false`, at the top or in the method's `result`, a program of code mode that raised or ran out of
 * time (its `run`'s status), or the robot's own reading (`failedCall`). A
 * `success` field is not read: most robots report the task's success there (false until the task is done), and a
 * robot whose tools report the call's own outcome in it says so with `failedCall`. A call a gate refused never ran and
 * is not criticised. The diagnosis is a model's reading, marked as such; nothing is refused or retried on it. A critic
 * call that fails, says nothing or takes longer than TIMEOUT_S adds nothing. At most MAX_CRITIQUES run per episode,
 * and each one's cost counts toward --max-cost.
 *
 * `after_action` also judges the calls that reported no failure, for what no error says (a grasp that closed on nothing,
 * a place that missed): after each call that moves the robot, the model gets the camera views from before and after it
 * and says whether it did what it was for. Only "did not work" is appended to the result; "worked" and "unclear" are
 * recorded and not shown. A program that took no simulator step and moved nothing (it looked, or computed) is not
 * judged (`critic_still`). A scene reset is not judged, and neither is a call without views on both sides (counted as
 * `critic_unseen`), such as the one after a motion that returned none: the last views are older than that motion, and
 * its effect would be read as this call's. At most MAX_JUDGED judgements run per episode, beside the MAX_CRITIQUES diagnoses.
 *
 * A review before an action is the approval gate's job (`--approval reviewed`, ../capabilities/operator.ts).
 */

import type { ImageContent, TextContent } from "@earendil-works/pi-ai";
import type { ExtensionAPI, ExtensionContext } from "@earendil-works/pi-coding-agent";
import { auxModel } from "../infra/config.ts";
import { askVlm, VLM_COST_EVENT, type VlmPrompt } from "../modes/units/vlm.ts";
import { RESETS } from "./closed-loop.ts";

export const CRITIC_ENTRY = "robot_critic";
export const CRITIC_MODES = ["after_failure", "after_action"] as const;
/** Diagnoses per episode. */
export const MAX_CRITIQUES = 5;
/** Judgements of calls that reported no failure, per episode. */
export const MAX_JUDGED = 40;
/** Characters of the call's arguments and of its result given to the critic. */
const MAX_TEXT = 1500;
/** Seconds a critic call may take in all (the planner waits for it). */
export const TIMEOUT_S = 90;
export const HEADER = "Critic (another model's reading of this failure, not a measurement):";
export const JUDGED_HEADER =
	"Critic (another model's reading of the views before and after this call, not a measurement): it did not work.";

export type CriticOptions = {
	/** How many camera images an observation of the robot has; undefined: not declared (the critic reads text only). */
	views: () => { views: number } | undefined;
	/** The robot's tools and the scene resets: only their calls are criticised. */
	tools: () => string[];
	/** Whether a tool moves the robot (./closed-loop.ts): only such calls are judged after an action. */
	moves: (tool: string) => boolean;
	/** The task text. */
	task: () => string;
	/** Whether a result's details say the call failed in the robot's own terms (beyond an error or `ok: false`). */
	failedCall?: (details: Record<string, unknown>) => boolean;
};

type ResultEvent = {
	toolName: string;
	isError: boolean;
	input?: unknown;
	content: (TextContent | ImageContent)[];
	details?: unknown;
};

const record = (v: unknown): v is Record<string, unknown> => typeof v === "object" && v !== null && !Array.isArray(v);
/** An error worth the name: a text that is not blank, or an object or list that is not empty. */
const said = (v: unknown) =>
	typeof v === "string" ? v.trim().length > 0 : typeof v === "object" && v !== null && Object.keys(v).length > 0;

/**
 * Whether a robot tool's call failed: it ended in an error, or its details say the call failed (see above). `own` is
 * the robot's `failedCall`.
 */
export function failed(
	event: Pick<ResultEvent, "isError" | "details">,
	own?: (details: Record<string, unknown>) => boolean,
): boolean {
	if (event.isError) return true;
	const d = event.details;
	if (!record(d)) return false;
	const r = record(d.result) ? d.result : {};
	// A program --replan-every stopped (./replan.ts) ends in the refusal of its next call: that is no failure of its own.
	const program =
		record(d.run) && (d.run.status === "error" || d.run.status === "timeout") && d.run.replan === undefined;
	return said(d.error) || said(r.error) || d.ok === false || r.ok === false || program || own?.(d) === true;
}

/** Whether a call was a program that says it moved nothing: no step of the simulator, and no distance. */
export function still(details: unknown): boolean {
	if (!record(details) || !record(details.run) || !record(details.result)) return false;
	return details.run.move_m === 0 && details.result.env_steps === 0;
}

const clip = (s: string) => (s.length > MAX_TEXT ? `${s.slice(0, MAX_TEXT)} ... (cut)` : s);

/** The failure as the critic gets it. */
export function criticPrompt(task: string, tool: string, input: unknown, said: string, cameras: number): VlmPrompt {
	return {
		system:
			"You review one failed step of a robot's plan for the planner. From the call, its result and the camera views, say in at most three sentences what most likely went wrong and what to check or change next. Name only what the result or the images show; if they do not show the cause, say so. Do not write code.",
		content: [
			{ type: "text", text: `TASK: ${task}` },
			{ type: "text", text: `FAILED CALL: ${tool}(${clip(JSON.stringify(input ?? {}))})` },
			{ type: "text", text: `RESULT: ${clip(said) || "(no text)"}` },
			{
				type: "text",
				text: cameras
					? `The ${cameras} image(s) are the robot's latest camera views.`
					: "No camera view is available: judge from the text alone.",
			},
		],
	};
}

/** A call that reported no failure, as the critic gets it: `cameras` views from before it, then as many from after it. */
export function judgePrompt(task: string, tool: string, input: unknown, said: string, cameras: number): VlmPrompt {
	return {
		system:
			"You check one step of a robot's plan for the planner. The step reported no error. From the call, its result and the camera views before and after it, judge whether the step did what it was for; the whole task need not be done. Answer with one word on the first line: WORKED, FAILED or UNCLEAR. FAILED needs something the views or the result show; when they do not decide it, answer UNCLEAR. After FAILED, say in at most three sentences what shows it and what to check or change next. Do not write code.",
		content: [
			{ type: "text", text: `TASK: ${task}` },
			{ type: "text", text: `CALL: ${tool}(${clip(JSON.stringify(input ?? {}))})` },
			{ type: "text", text: `RESULT: ${clip(said) || "(no text)"}` },
			{
				type: "text",
				text: `The first ${cameras} image(s) are the camera views before the call, the next ${cameras} the same views after it.`,
			},
		],
	};
}

export type Verdict = "worked" | "failed" | "unclear";
/** The verdict a judgement's first word gives and what follows it; undefined when it gives none. */
export function readVerdict(reply: string): { verdict: Verdict; note: string } | undefined {
	const m = /^[\s*#"'`]*(?:verdict:\s*)?[*"'`]*(worked|failed|unclear)\b[\s*"'`.:,-]*/i.exec(reply);
	return m ? { verdict: m[1].toLowerCase() as Verdict, note: reply.slice(m[0].length).trim() } : undefined;
}

export function critic(pi: ExtensionAPI, o: CriticOptions) {
	pi.registerFlag("critic", {
		type: "string",
		default: "",
		description: `Critic: ${CRITIC_MODES.join(" | ")} (a model's diagnosis is appended to a failed robot call's result; after_action: each motion is also judged from the views before and after it, and one that did not work is said so); default off`,
	});
	const mode = () => String(pi.getFlag("critic") ?? "").trim();
	const on = () => (CRITIC_MODES as readonly string[]).includes(mode());
	let images: ImageContent[] = [];
	let calls = 0;
	let errors = 0;
	let cost = 0;
	const verdicts = { worked: 0, failed: 0, unclear: 0 };
	/** Judgements asked for, and motions not judged for want of views. */
	let judged = 0;
	let unseen = 0;
	/** Programs not judged because they moved nothing. */
	let stills = 0;
	/** Whether `images` were taken after the last motion: one that carried no views leaves them out of date. */
	let current = false;
	let hooked = false;

	async function review(event: ResultEvent, ctx: ExtensionContext) {
		if (!on() || !Array.isArray(event.content) || !o.tools().includes(event.toolName)) return undefined;
		const shown = event.content.filter((c): c is ImageContent => c.type === "image");
		const before = current ? images : [];
		const seen = shown.length > 0 && shown.length === o.views()?.views;
		if (seen) images = shown;
		if (seen || o.moves(event.toolName)) current = seen;
		const diagnose = failed(event, o.failedCall);
		if (diagnose) {
			if (calls >= MAX_CRITIQUES) return undefined;
		} else {
			const judges = mode() === "after_action" && o.moves(event.toolName);
			if (!judges || (RESETS as readonly string[]).includes(event.toolName)) return undefined;
			if (still(event.details)) {
				stills++;
				return undefined;
			}
			if (!seen || before.length !== shown.length) {
				unseen++;
				return undefined;
			}
			if (judged >= MAX_JUDGED) return undefined;
		}
		const said = event.content
			.filter((c): c is TextContent => c.type === "text")
			.map((c) => c.text)
			.join("\n");
		if (diagnose) calls++;
		else judged++;
		const started = Date.now();
		const views = diagnose ? images : [...before, ...shown];
		const entry: Record<string, unknown> = {
			...(diagnose ? {} : { kind: "judgement" }),
			tool: event.toolName,
			cameras: images.length,
		};
		try {
			const r = await askVlm(
				ctx,
				auxModel(pi, "verify"),
				pi.getThinkingLevel(),
				(diagnose ? criticPrompt : judgePrompt)(o.task(), event.toolName, event.input, said, images.length),
				views,
				ctx.signal,
				{ deadlineMs: TIMEOUT_S * 1000 },
			);
			cost += r.cost;
			pi.events.emit(VLM_COST_EVENT, r.cost);
			const text = r.text.trim();
			const read = diagnose ? undefined : readVerdict(text);
			pi.appendEntry(CRITIC_ENTRY, {
				...entry,
				...(diagnose ? {} : { verdict: read?.verdict ?? null }),
				model: r.model,
				text,
				ms: Date.now() - started,
			});
			if (!diagnose) {
				if (!read) {
					errors++;
					return undefined;
				}
				verdicts[read.verdict]++;
				if (read.verdict !== "failed") return undefined;
				const note = read.note ? `${JUDGED_HEADER}\n${read.note}` : JUDGED_HEADER;
				return { content: [...event.content, { type: "text" as const, text: note }] };
			}
			if (!text) {
				errors++;
				return undefined;
			}
			return { content: [...event.content, { type: "text" as const, text: `${HEADER}\n${text}` }] };
		} catch (err) {
			if (ctx.signal?.aborted) throw err;
			errors++;
			pi.appendEntry(CRITIC_ENTRY, {
				...entry,
				error: err instanceof Error ? err.message : String(err),
				ms: Date.now() - started,
			});
			return undefined;
		}
	}

	pi.on("session_start", () => {
		images = [];
		calls = errors = cost = judged = unseen = stills = 0;
		verdicts.worked = verdicts.failed = verdicts.unclear = 0;
		if (on() && !hooked) {
			hooked = true;
			pi.on("tool_result", review);
		}
	});

	return {
		on,
		/** Why the robot must not start with this --critic, else undefined. */
		configError(): string | undefined {
			const m = mode();
			if (m === "after_action" && !o.views())
				return "--critic after_action compares the camera views before and after a motion, and this robot declares none";
			if (!m || on()) return undefined;
			return `--critic ${m}: must be one of ${CRITIC_MODES.join(", ")}${m === "before_action" ? " (a review before each motion is --approval reviewed)" : ""}`;
		},
		/** The result's fields (none without the critic). */
		result: (): Record<string, unknown> =>
			on()
				? {
						critic: mode(),
						critic_calls: calls,
						...(mode() === "after_action"
							? {
									critic_judged: judged,
									critic_verdicts: { ...verdicts },
									critic_unseen: unseen,
									critic_still: stills,
								}
							: {}),
						critic_errors: errors,
						critic_cost_usd: Number(cost.toFixed(6)),
					}
				: {},
	};
}
