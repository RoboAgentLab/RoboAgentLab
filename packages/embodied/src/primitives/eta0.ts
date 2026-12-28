/**
 * `--eta0`: the observation and the segments of an ETA0 model (arXiv 2612.40976), which a robot's env server serves
 * (LIBERO: services/pi_embodied_services/robots/libero/eta0.py). The server writes the texts the model reads, as
 * ETA0's own harness writes them in Python, so nothing here formats a number.
 *
 *   eta0_observe  the agentview picture, the wrist picture with the measured tool point and the base's axes drawn on
 *                 it, and the measured state: the id a segment must name. It moves nothing.
 *   eta0_segment  one `move_to` or `motion_traj` of at most 60 control steps at 20 Hz. An action that is not one takes
 *                 no step and is `rejected` with the reason; an observation takes one segment.
 *
 * Who decides the segments is not here: `--model eta0/<provider>/<id>` (../modes/eta0) plays the episode.
 */

import type { ExtensionAPI } from "@earendil-works/pi-coding-agent";

/** What the env server answers for an observation: the pictures are base64 PNGs, in the model's order. */
export type Eta0Observation = {
	observation_id: string;
	/** The JSON text that follows the pictures: the task, the measured state, the overlay's notice. */
	context: string;
	frames: Record<string, string>;
};

/** The details of an ETA0 tool's result; `observation` is absent once the episode ended (the pictures are the content's). */
export type Eta0Details = {
	eta0: {
		observation?: Omit<Eta0Observation, "frames"> & { cameras: string[] };
		/** Why the action took no step, in the words ETA0's harness answers with. */
		rejected?: string;
		/** What the segment did, as the JSON text the model reads. */
		execution?: string;
		steps_used: number;
		terminated: boolean;
		truncated: boolean;
	};
};

export const ETA0_TOOLS = ["eta0_observe", "eta0_segment"] as const;

export function registerEta0Flag(pi: ExtensionAPI) {
	pi.registerFlag("eta0", {
		type: "boolean",
		default: false,
		description: "eta0_observe and eta0_segment: the observation and the motion segments of an ETA0 model",
	});
}

export const eta0On = (pi: ExtensionAPI) => pi.getFlag("eta0") === true;
export const eta0Args = (pi: ExtensionAPI): string[] => (eta0On(pi) ? ["--eta0"] : []);

/** Why an env server cannot serve --eta0, as a clause of the robot's refusal, or false. */
export const eta0Missing = (pi: ExtensionAPI, meta: { eta0?: boolean }): string | false =>
	eta0On(pi) && !meta.eta0 && "without the ETA0 observation and segments (--eta0 asks for them)";

/** An ETA0 tool's result: what happened as text, then the pictures in the model's order. */
export function eta0Result(
	r: { rejected?: string; execution?: string; steps_used?: number; terminated?: unknown; truncated?: unknown },
	observation?: Eta0Observation,
) {
	const ended = { terminated: Boolean(r.terminated), truncated: Boolean(r.truncated) };
	const { frames = {}, ...rest } = observation ?? ({} as Partial<Eta0Observation>);
	const cameras = Object.keys(frames);
	const details: Eta0Details = {
		eta0: {
			...(observation ? { observation: { ...(rest as Omit<Eta0Observation, "frames">), cameras } } : {}),
			...(r.rejected === undefined ? {} : { rejected: r.rejected }),
			...(r.execution === undefined ? {} : { execution: r.execution }),
			steps_used: r.steps_used ?? 0,
			...ended,
		},
	};
	const shown = [
		...(r.rejected === undefined ? [] : [`Rejected: ${r.rejected}`]),
		...(r.execution === undefined ? [] : [r.execution]),
		...(observation ? [observation.context] : []),
		JSON.stringify(ended),
	];
	return {
		content: [
			{ type: "text" as const, text: shown.join("\n") },
			...cameras.map((c) => ({ type: "image" as const, data: frames[c], mimeType: "image/png" })),
		],
		details,
	};
}
