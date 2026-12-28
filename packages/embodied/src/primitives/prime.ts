/**
 * `--prime`: the observation and the Python tool of a PRIME model (arXiv 2612.33800), which a robot's env server
 * serves (LIBERO: services/pi_embodied_services/robots/libero/prime). The server writes the texts the model reads, as
 * PRIME's own runtime writes them in Python, so nothing here formats a number.
 *
 *   prime_observe  the robot's state as text, the camera pictures and the budget text of a turn; with `brief` also
 *                  the system prompt, the tool definitions and the settings of PRIME's evaluation. It moves nothing.
 *   prime_exec     one Python program in the episode's own namespace: PRIME's robot functions (move_tcp, the gripper
 *                  functions, wait, look) run in the simulator while it runs. The result is the text the model reads
 *                  and the pictures its `show()` made.
 *
 * Who writes the programs is not here: `--model prime/<provider>/<id>` (../modes/prime) plays the episode.
 */

import type { ExtensionAPI } from "@earendil-works/pi-coding-agent";

/** What PRIME's evaluation fixes, as the env server reports it. */
export type PrimeBrief = {
	system: string;
	tools: unknown[];
	config: {
		max_turns: number;
		max_tokens: number;
		temperature: number;
		thinking_token_budget?: number | null;
		extra_body?: Record<string, unknown>;
		image_history_limit: number;
		history_window_tokens: number;
		max_total_tokens: number;
	};
};

/** What the env server answers for an observation: the pictures are base64 PNGs, in the model's order. */
export type PrimeObservation = {
	observation: string;
	budget: string;
	frames: Record<string, string>;
};

export type PrimeDetails = {
	prime: {
		observation?: Omit<PrimeObservation, "frames"> & { cameras: string[] };
		brief?: PrimeBrief;
		/** What a program did, as the text the model reads; its pictures are the content's. */
		result?: string;
		steps_used: number;
		terminated: boolean;
		truncated: boolean;
	};
};

export const PRIME_TOOLS = ["prime_observe", "prime_exec"] as const;

export function registerPrimeFlag(pi: ExtensionAPI) {
	pi.registerFlag("prime", {
		type: "boolean",
		default: false,
		description: "prime_observe and prime_exec: the observation and the Python tool of a PRIME model",
	});
}

export const primeOn = (pi: ExtensionAPI) => pi.getFlag("prime") === true;
export const primeArgs = (pi: ExtensionAPI): string[] => (primeOn(pi) ? ["--prime"] : []);

/** Why an env server cannot serve --prime, as a clause of the robot's refusal, or false. */
export const primeMissing = (pi: ExtensionAPI, meta: { prime?: boolean }): string | false =>
	primeOn(pi) && !meta.prime && "without the PRIME observation and Python tool (--prime asks for them)";

const png = (data: string) => ({ type: "image" as const, data, mimeType: "image/png" });

/** A PRIME tool's result: the texts, then the pictures in the model's order. */
export function primeResult(
	r: { result?: string; images?: string[]; steps_used?: number; terminated?: unknown; truncated?: unknown },
	observation?: PrimeObservation,
	brief?: PrimeBrief,
) {
	const ended = { terminated: Boolean(r.terminated), truncated: Boolean(r.truncated) };
	const { frames = {}, ...rest } = observation ?? ({} as Partial<PrimeObservation>);
	const cameras = Object.keys(frames);
	const details: PrimeDetails = {
		prime: {
			...(observation ? { observation: { ...(rest as Omit<PrimeObservation, "frames">), cameras } } : {}),
			...(brief ? { brief } : {}),
			...(r.result === undefined ? {} : { result: r.result }),
			steps_used: r.steps_used ?? 0,
			...ended,
		},
	};
	const shown = [
		...(r.result === undefined ? [] : [r.result]),
		...(observation ? [observation.observation, observation.budget] : []),
		JSON.stringify(ended),
	];
	return {
		content: [
			{ type: "text" as const, text: shown.join("\n") },
			...cameras.map((c) => png(frames[c])),
			...(r.images ?? []).map(png),
		],
		details,
	};
}
