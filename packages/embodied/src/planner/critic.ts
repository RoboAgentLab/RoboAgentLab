/**
 * The critic (--critic after_failure, the registry's `loop/critic`): when a robot tool's call fails, a model reads
 * the task, the call, what came back and the latest camera views, and its short diagnosis is appended to the
 * result the planner sees. The model is `--aux-model` / the deployment's `aux.verify`, else the session's.
 *
 * A failed call is one that ran and ended in an error, or whose details say the call failed: an `error` (a text or an
 * object) or `ok: false`, at the top or in the method's `result`, or the robot's own reading (`failedCall`). A
 * `success` field is not read: most robots report the task's success there (false until the task is done), and a
 * robot whose tools report the call's own outcome in it says so with `failedCall`. A call a gate refused never ran and
 * is not criticised. The diagnosis is a model's reading, marked as such; nothing is refused or retried on it. A critic
 * call that fails, says nothing or takes longer than TIMEOUT_S adds nothing. At most MAX_CRITIQUES run per episode,
 * and each one's cost counts toward --max-cost.
 *
 * A review before an action is the approval gate's job (`--approval reviewed`, ../capabilities/operator.ts).
 */

import type { ImageContent, TextContent } from "@earendil-works/pi-ai";
import type { ExtensionAPI, ExtensionContext } from "@earendil-works/pi-coding-agent";
import { auxModel } from "../infra/config.ts";
import { askVlm, VLM_COST_EVENT, type VlmPrompt } from "../modes/units/vlm.ts";

export const CRITIC_ENTRY = "robot_critic";
export const CRITIC_MODES = ["after_failure"] as const;
/** Diagnoses per episode. */
export const MAX_CRITIQUES = 5;
/** Characters of the call's arguments and of its result given to the critic. */
const MAX_TEXT = 1500;
/** Seconds a critic call may take in all (the planner waits for it). */
export const TIMEOUT_S = 90;
export const HEADER = "Critic (another model's reading of this failure, not a measurement):";

export type CriticOptions = {
	/** How many camera images an observation of the robot has; undefined: not declared (the critic reads text only). */
	views: () => { views: number } | undefined;
	/** The robot's tools and the scene resets: only their calls are criticised. */
	tools: () => string[];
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
	return said(d.error) || said(r.error) || d.ok === false || r.ok === false || own?.(d) === true;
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

export function critic(pi: ExtensionAPI, o: CriticOptions) {
	pi.registerFlag("critic", {
		type: "string",
		default: "",
		description: `Critic: ${CRITIC_MODES.join(" | ")} (a model's diagnosis is appended to a failed robot call's result); default off`,
	});
	const mode = () => String(pi.getFlag("critic") ?? "").trim();
	const on = () => mode() === "after_failure";
	let images: ImageContent[] = [];
	let calls = 0;
	let errors = 0;
	let cost = 0;
	let hooked = false;

	async function review(event: ResultEvent, ctx: ExtensionContext) {
		if (!on() || !Array.isArray(event.content) || !o.tools().includes(event.toolName)) return undefined;
		const shown = event.content.filter((c): c is ImageContent => c.type === "image");
		if (shown.length && shown.length === o.views()?.views) images = shown;
		if (!failed(event, o.failedCall) || calls >= MAX_CRITIQUES) return undefined;
		const said = event.content
			.filter((c): c is TextContent => c.type === "text")
			.map((c) => c.text)
			.join("\n");
		calls++;
		const started = Date.now();
		const entry: Record<string, unknown> = { tool: event.toolName, cameras: images.length };
		try {
			const r = await askVlm(
				ctx,
				auxModel(pi, "verify"),
				pi.getThinkingLevel(),
				criticPrompt(o.task(), event.toolName, event.input, said, images.length),
				images,
				ctx.signal,
				{ deadlineMs: TIMEOUT_S * 1000 },
			);
			cost += r.cost;
			pi.events.emit(VLM_COST_EVENT, r.cost);
			const text = r.text.trim();
			pi.appendEntry(CRITIC_ENTRY, { ...entry, model: r.model, text, ms: Date.now() - started });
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
		calls = errors = cost = 0;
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
			if (!m || (CRITIC_MODES as readonly string[]).includes(m)) return undefined;
			return `--critic ${m}: must be one of ${CRITIC_MODES.join(", ")}${m === "before_action" ? " (a review before each motion is --approval reviewed)" : ""}`;
		},
		/** The result's fields (none without the critic). */
		result: () =>
			on()
				? { critic: mode(), critic_calls: calls, critic_errors: errors, critic_cost_usd: Number(cost.toFixed(6)) }
				: {},
	};
}
