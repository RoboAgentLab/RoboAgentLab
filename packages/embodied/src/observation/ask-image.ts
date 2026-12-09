/**
 * A question about the camera views (--ask-image, the registry's `obs/vqa` as a tool): the planner asks
 * `ask_image(question)` and a vision-language model answers from the robot's latest observation. The model is
 * `--aux-model` / the deployment's `aux.vdm`, else the session's. It is the callable form of what `--vdm` does
 * unasked after every action: a planner without vision, or one that wants a second look, asks when it needs to.
 *
 * The answer is a model's reading of the images, not a measurement, and the tool says so. The observation is a
 * robot tool's result with as many images as the robot declares views (as ../planner/verify.ts reads it). A call
 * that fails returns the error as the tool's result; the episode goes on. The call's cost counts toward --max-cost.
 */

import type { ImageContent, TextContent } from "@earendil-works/pi-ai";
import type { ExtensionAPI, ExtensionContext } from "@earendil-works/pi-coding-agent";
import { Type } from "typebox";
import { auxModel } from "../infra/config.ts";
import { askVlm, VLM_COST_EVENT, type VlmPrompt } from "../modes/units/vlm.ts";

export const ASK_TOOL = "ask_image";
export const ASK_ENTRY = "robot_ask_image";
export const MAX_QUESTION = 500;
/** Seconds one call may take in all (the planner waits for it). */
export const TIMEOUT_S = 90;

export type AskOptions = {
	robot: string;
	/** How many camera images an observation of the robot has, and which are wrist views; undefined: not declared. */
	views: () => { views: number; wrist?: number | readonly number[] } | undefined;
	/** The robot's tools and the scene resets: only their results are observations. */
	tools: () => string[];
	/** The task text. */
	task: () => string;
};

/** The question as the model gets it. */
export function askPrompt(task: string, question: string, cameras: number, wrists: number): VlmPrompt {
	const layout =
		wrists > 0
			? `the third-person view first, then the wrist view${wrists > 1 ? "s" : ""}`
			: "third-person: this robot has no wrist view";
	return {
		system:
			"You answer a robot planner's question about the robot's current camera views. Answer from the images only, in at most three sentences. If the images do not show it, say that you cannot tell; do not guess.",
		content: [
			{ type: "text", text: `TASK: ${task}` },
			{ type: "text", text: `The ${cameras} image(s) are the robot's current camera views (${layout}).` },
			{ type: "text", text: `QUESTION: ${question}` },
		],
	};
}

export function askImage(pi: ExtensionAPI, o: AskOptions) {
	pi.registerFlag("ask-image", {
		type: "boolean",
		default: false,
		description: `Add ${ASK_TOOL}: the auxiliary model (--aux-model) answers a question about the latest camera views`,
	});
	const on = () => pi.getFlag("ask-image") === true;
	let images: ImageContent[] = [];
	let calls = 0;
	let errors = 0;
	let cost = 0;
	let registered = false;
	let seeing = false;

	function see(event: { toolName: string; isError: boolean; content: (TextContent | ImageContent)[] }) {
		if (!on() || event.isError || !Array.isArray(event.content) || !o.tools().includes(event.toolName))
			return undefined;
		const shown = event.content.filter((c): c is ImageContent => c.type === "image");
		if (shown.length && shown.length === o.views()?.views) images = shown;
		return undefined;
	}

	function register() {
		if (registered) return;
		registered = true;
		pi.registerTool({
			name: ASK_TOOL,
			label: ASK_TOOL,
			description:
				"Ask one question about the robot's latest camera views; a vision model answers from the images. It moves nothing and takes no new picture: observe first if the scene changed. The answer is that model's reading, not a measurement: use it to decide what to look at or check, and do not take a position or a success from it without your own observation.",
			parameters: Type.Object({
				question: Type.String({ description: "One concrete question, e.g. 'Is the drawer fully closed?'" }),
			}),
			executionMode: "sequential",
			async execute(_id, p, signal, _onUpdate, ctx: ExtensionContext) {
				const reply = (r: Record<string, unknown>) => ({
					content: [{ type: "text" as const, text: JSON.stringify(r) }],
					details: r,
				});
				const question = typeof p.question === "string" ? p.question.trim().replace(/\s+/g, " ") : "";
				if (!question) return reply({ error: "question must be non-empty" });
				if (question.length > MAX_QUESTION) return reply({ error: `question is over ${MAX_QUESTION} characters` });
				if (!images.length) return reply({ error: "no camera views yet: observe the scene first" });
				const wrist = o.views()?.wrist;
				const wrists = wrist === undefined ? 0 : [wrist].flat().length;
				const started = Date.now();
				calls++;
				try {
					const r = await askVlm(
						ctx,
						auxModel(pi, "vdm"),
						pi.getThinkingLevel(),
						askPrompt(o.task(), question, images.length, wrists),
						images,
						signal ?? ctx.signal,
						{ deadlineMs: TIMEOUT_S * 1000 },
					);
					cost += r.cost;
					pi.events.emit(VLM_COST_EVENT, r.cost);
					const answer = r.text.trim();
					pi.appendEntry(ASK_ENTRY, {
						question,
						answer,
						model: r.model,
						cameras: images.length,
						ms: Date.now() - started,
					});
					if (!answer) {
						errors++;
						return reply({ error: "the model returned no answer" });
					}
					return reply({ answer, model: r.model, cameras: images.length });
				} catch (err) {
					if ((signal ?? ctx.signal)?.aborted) throw err;
					errors++;
					const error = err instanceof Error ? err.message : String(err);
					pi.appendEntry(ASK_ENTRY, { question, error, cameras: images.length, ms: Date.now() - started });
					return reply({ error: `the question could not be asked (${error})` });
				}
			},
		});
	}

	pi.on("session_start", () => {
		images = [];
		calls = errors = cost = 0;
		if (on() && !seeing) {
			seeing = true;
			pi.on("tool_result", see);
		}
	});

	return {
		on,
		/** The tool to activate (none without --ask-image); registered at the first start that has it on. */
		tools(): string[] {
			if (!on()) return [];
			register();
			return [ASK_TOOL];
		},
		/** Why the robot must not start with --ask-image, else undefined. */
		configError(): string | undefined {
			if (!on() || o.views()) return undefined;
			return `--ask-image needs ${o.robot} to declare its camera views, which it does not`;
		},
		/** The result's fields (none without --ask-image). */
		result: () =>
			on() ? { ask_image_calls: calls, ask_image_errors: errors, ask_image_cost_usd: Number(cost.toFixed(6)) } : {},
	};
}
