/**
 * `--ruar1`: the opening and the tools of RUA-R1's harness (RUA-Harness, github.com/RLinf/RPent `robots/rl`), which a
 * robot's env server serves (LIBERO: services/pi_embodied_services/robots/libero/ruar1). The server writes the texts
 * the model reads, as RPent's harness writes them in Python, so nothing here formats a number.
 *
 *   ruar1_brief     the system prompt, the four tool definitions (view_env, segment, back_project, execute_actions,
 *                   in centimetres), the settings of RUA-R1's evaluation, and the opening observation: the task, the
 *                   measured state, the coordinates block and the step-0 picture of every camera. It moves nothing.
 *   ruar1_perceive  one of the model's view_env, segment or back_project calls. It moves nothing.
 *   ruar1_execute   the model's execute_actions call: up to four move_to / set_gripper items, run in order.
 *
 * A call the harness's schema refuses is not run: its result says `invalid` and carries the feedback RPent's rollout
 * sends the model in place of a tool result.
 *
 * Who writes the calls is not here: `--model ruar1/<provider>/<id>` (../modes/ruar1) plays the episode.
 */

import type { ExtensionAPI } from "@earendil-works/pi-coding-agent";

/** What RUA-R1's evaluation fixes, as the env server reports it. */
export type Ruar1Brief = {
	system: string;
	user: string;
	tools: { type: "function"; function: { name: string; description: string; parameters: unknown } }[];
	config: {
		max_turns: number;
		max_tokens: number;
		context_window: number;
		temperature: number;
		top_p: number;
		top_k: number;
		thinking: boolean;
		max_parallel_read_calls: number;
		max_output_retries: number;
		compaction: {
			strategy: string;
			max_tokens: number;
			keep_messages: number;
			keep_recent_images: number;
			keep_recent_thinking: number;
			preserve_opening_images: boolean;
		};
	};
	initial_observation: string;
	image_cameras: string[];
};

/** What the env server answers: the pictures are base64 PNGs, in the model's order. */
export type Ruar1Answer = {
	text?: string;
	images?: string[];
	invalid?: string;
	done?: boolean;
	success?: boolean;
	steps_used?: number;
	terminated?: unknown;
	truncated?: unknown;
};

export type Ruar1Details = {
	ruar1: {
		brief?: Ruar1Brief;
		/** What the model reads: a tool's result, or the feedback for a call that was not run (`invalid`). */
		text?: string;
		/** Why the call was not run, as RPent's rollout names it (tool_arguments, tool_name). */
		invalid?: string;
		steps_used: number;
		terminated: boolean;
		truncated: boolean;
	};
};

export const RUAR1_TOOLS = ["ruar1_brief", "ruar1_perceive", "ruar1_execute"] as const;
/** The harness's tools that move nothing, which `ruar1_perceive` takes. */
export const RUAR1_READS = ["view_env", "segment", "back_project"] as const;

export function registerRuar1Flag(pi: ExtensionAPI) {
	pi.registerFlag("ruar1", {
		type: "boolean",
		default: false,
		description: "ruar1_brief, ruar1_perceive and ruar1_execute: the opening and the tools of RUA-R1's harness",
	});
}

export const ruar1On = (pi: ExtensionAPI) => pi.getFlag("ruar1") === true;
export const ruar1Args = (pi: ExtensionAPI): string[] => (ruar1On(pi) ? ["--ruar1"] : []);

/** Why an env server cannot serve --ruar1, as a clause of the robot's refusal, or false. */
export const ruar1Missing = (pi: ExtensionAPI, meta: { ruar1?: boolean }): string | false =>
	ruar1On(pi) && !meta.ruar1 && "without the opening and the tools of RUA-R1's harness (--ruar1 asks for them)";

const png = (data: string) => ({ type: "image" as const, data, mimeType: "image/png" });

/** A RUA-R1 tool's result: the text the model reads, then the pictures in the model's order. */
export function ruar1Result(r: Ruar1Answer, brief?: Ruar1Brief) {
	const ended = { terminated: Boolean(r.terminated), truncated: Boolean(r.truncated) };
	const details: Ruar1Details = {
		ruar1: {
			...(brief ? { brief } : {}),
			...(r.text === undefined ? {} : { text: r.text }),
			...(r.invalid ? { invalid: r.invalid } : {}),
			steps_used: r.steps_used ?? 0,
			...ended,
		},
	};
	const shown = [
		...(brief ? [brief.initial_observation] : []),
		...(r.text === undefined ? [] : [r.text]),
		JSON.stringify(ended),
	];
	return {
		content: [{ type: "text" as const, text: shown.join("\n") }, ...(r.images ?? []).map(png)],
		details,
	};
}
