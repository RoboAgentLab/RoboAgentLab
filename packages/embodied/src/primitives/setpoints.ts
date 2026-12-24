/**
 * Relative setpoints (`--setpoints`): the observation and the action of a model that answers with changes of the arm's
 * pose and the gripper's width (SPAR, ../modes/spar). `setpoint_state` shows what the model reads, `setpoint_delta`
 * carries out one action and shows the same of the robot after it. The robot's env server keeps the model's conventions
 * (its frame and units, how the pictures are turned, the words it is told of the scene) and its motion law; LIBERO's are
 * in services/pi_embodied_services/robots/libero/setpoint.py.
 */

import type { ExtensionAPI } from "@earendil-works/pi-coding-agent";

/** Named parts of the robot, each with named quantities. */
export type Setpoints = Record<string, Record<string, number>>;

/** What the env server answers for an observation: the pictures are base64 JPEGs by camera, in the model's order. */
export type SetpointObservation = {
	state: Setpoints;
	frames: Record<string, string>;
	environment: string;
	instruction: string;
	step_budget: number;
	/** The control steps an episode has when the planner's thinking takes some of them (`timing`). */
	timed_step_budget?: number;
};

/** Where the control steps of a motion with `timing` went, and what was waited, in ms. */
export type MotionClock = {
	execution_steps: number;
	idle_steps: number;
	provisional_steps: number;
	braking_steps: number;
	idle_before_ms: number;
	idle_after_ms: number;
};

/** The details of a setpoint tool's result; `observation` is absent once the episode ended (the pictures are the content's). */
export type SetpointDetails = {
	setpoints: {
		observation?: Omit<SetpointObservation, "frames"> & { cameras: string[] };
		outcome?: string;
		clock?: MotionClock;
		steps_used: number;
		terminated: boolean;
		truncated: boolean;
	};
};

export const SETPOINT_TOOLS = ["setpoint_state", "setpoint_delta"] as const;

export function registerSetpointsFlag(pi: ExtensionAPI) {
	pi.registerFlag("setpoints", {
		type: "boolean",
		default: false,
		description: "setpoint_state and setpoint_delta: the observation and the relative setpoints of a SPAR model",
	});
}

export const setpointsOn = (pi: ExtensionAPI) => pi.getFlag("setpoints") === true;
export const setpointArgs = (pi: ExtensionAPI): string[] => (setpointsOn(pi) ? ["--setpoints"] : []);

/** Why an env server cannot serve --setpoints, as a clause of the robot's refusal, or false. */
export const setpointsMissing = (pi: ExtensionAPI, meta: { setpoints?: boolean }): string | false =>
	setpointsOn(pi) && !meta.setpoints && "without setpoints (--setpoints asks for them)";

/** A setpoint tool's result: the numbers as text, then the pictures in the model's order. */
export function setpointResult(
	r: { outcome?: string; clock?: unknown; steps_used?: number; terminated?: unknown; truncated?: unknown },
	observation?: SetpointObservation,
) {
	const ended = { terminated: Boolean(r.terminated), truncated: Boolean(r.truncated) };
	const { frames = {}, ...rest } = observation ?? ({} as Partial<SetpointObservation>);
	const cameras = Object.keys(frames);
	const details: SetpointDetails = {
		setpoints: {
			...(observation ? { observation: { ...(rest as Omit<SetpointObservation, "frames">), cameras } } : {}),
			...(r.outcome === undefined ? {} : { outcome: r.outcome }),
			...(r.clock ? { clock: r.clock as MotionClock } : {}),
			steps_used: r.steps_used ?? 0,
			...ended,
		},
	};
	const shown = {
		...(r.outcome === undefined ? {} : { outcome: r.outcome, steps_used: r.steps_used ?? 0 }),
		...(observation ? { state: observation.state, cameras } : {}),
		...ended,
	};
	return {
		content: [
			{ type: "text" as const, text: JSON.stringify(shown) },
			...cameras.map((c) => ({
				type: "image" as const,
				data: frames[c],
				mimeType: "image/jpeg",
			})),
		],
		details,
	};
}
