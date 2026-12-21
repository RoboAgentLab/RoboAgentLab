/**
 * Touch on the MuJoCo arms (`--touch`, the registry's `obs/tactile:mujoco_contact`), shared by LIBERO and robosuite:
 * the env server reads the Panda's two finger pads and its wrist force-torque sensor from the simulator
 * (services/pi_embodied_services/utils/touch.py). No tactile image is simulated.
 *
 *   pi -e packages/embodied/src/robots/libero --touch
 *
 * `--touch` starts the env server with `--touch`, whose `env.get_env_meta` then says `touch: true`; the robot refuses
 * a server that disagrees with the flag, either way. Its `tactile` capability serves `touch_state` (a read: a tool, and
 * a code primitive of the low tier), and every observation the robot shows carries the summary as `state.touch`,
 * whatever tools or code tier the run exposes, so the run records the module through `RobotSpec.observes`. The prompt
 * explains the summary in every mode that shows it: the robots' own prompts in their `[touch]` sections
 * (`touchPrompt`), pure code mode, which drops those prompts, through `touchNote`.
 *
 * Two defaults the owner may overturn. The wrist reading is not tared: it is the sensor's, the gripper's weight
 * included, and the prompts say to compare it with its value before contact. Pure units mode refuses the flag
 * (`touchConfigError`): `act` shows position and gripper width only.
 */

import type { ExtensionAPI } from "@earendil-works/pi-coding-agent";

/** The tool and code primitive of `--touch`. */
export const TOUCH_TOOL = "touch_state";
/** The module of `--touch`, which touch_state's manifest entry provides and every observation's `state.touch` carries. */
export const TOUCH_MODULE = "obs/tactile:mujoco_contact";

/**
 * One finger pad's contacts with anything but the robot, of those the solver applies a force through: the summed
 * normal force, the summed magnitude of their friction (a sum of magnitudes, not the net), newtons.
 */
export type TouchPad = {
	pad: "finger1" | "finger2";
	/** The pad's geom in the simulator. */
	geom: string;
	in_contact: boolean;
	normal_N: number;
	tangential_N: number;
	contacts: number;
	/** The privileged variant's (`touch_state` under --privileged): the names of the geoms the pad touches. */
	touching?: string[];
};

/**
 * What `touch_state` gives (env.touch_state, utils/touch.py): the two pads and the wrist's force-torque sensor as
 * MuJoCo reports it, in the frame of the site `frame` names, from the gripper toward the arm, the gripper's own
 * weight and inertia included (not tared); `wrist` is null in a model without the sensors.
 */
export type Touch = {
	pads: TouchPad[];
	wrist: { force_N: [number, number, number]; torque_Nm: [number, number, number]; frame: string } | null;
};

/** What every observation carries under --touch, as `state.touch`: the env server's summary of `Touch`. */
export type TouchSummary = {
	pads: Pick<TouchPad, "pad" | "in_contact" | "normal_N">[];
	/** The wrist force's magnitude, newtons; null without the sensor. */
	wrist_force_N: number | null;
};

/** Register `--touch` (after the robot's flag tracker, so the result records it). */
export function registerTouchFlag(pi: ExtensionAPI) {
	pi.registerFlag("touch", {
		type: "boolean",
		default: false,
		description:
			"Read the finger pads' contact forces and the wrist's force-torque sensor from the simulator: touch_state gives them, every observation the summary as state.touch",
	});
}

export const touchOn = (pi: ExtensionAPI) => pi.getFlag("touch") === true;

/** The env server's arguments for touch (at start, with the flag read then). */
export const touchArgs = (pi: ExtensionAPI): string[] => (touchOn(pi) ? ["--touch"] : []);

/**
 * How an env server's meta disagrees with --touch, as a clause of the robot's refusal ("the env server runs ..."), or
 * false when it agrees. A server older than the flag reports nothing, which is without touch.
 */
export const touchDiffers = (pi: ExtensionAPI, meta: { touch?: boolean }): string | false =>
	(meta.touch ?? false) !== touchOn(pi) && (meta.touch ? "with touch" : "without touch (--touch asks for it)");

/**
 * Why --touch cannot run with these flags, else undefined. MotorMind's observations are the env server's own
 * (`mm_observe`), pure units mode shows the model the units' own state (position and gripper width) and a VLA-alone
 * run shows the model nothing: none carries `state.touch`, so a run with the flag would record touch its agent never
 * saw.
 */
export function touchConfigError(pi: ExtensionAPI): string | undefined {
	if (!touchOn(pi)) return undefined;
	const pure = (v: unknown) => v === true || v === "true" || v === "pure";
	if (pure(pi.getFlag("mm")))
		return "--touch cannot run in MotorMind mode: its observations are the env server's own and carry no touch; drop it";
	if (pure(pi.getFlag("units")))
		return "--touch cannot run in pure --units mode: act shows the units' own state, which carries no touch; use --units=both or drop it";
	if (String(pi.getFlag("vla-alone") ?? "").trim())
		return "--touch feeds the planner's observations, and a VLA-alone run (--vla-alone) has no planner; drop it";
	return undefined;
}

/**
 * A system prompt with its `[touch]...[/touch]` sections kept under --touch and dropped without it. A section on
 * `state.touch` follows the flag, not the tool: every observation carries the summary whatever tools are active;
 * touch_state's own sentence inside it is a tool block.
 */
export const touchPrompt = (text: string, on: boolean) =>
	text.replace(/\[touch\]([\s\S]*?)\[\/touch\]/g, on ? "$1" : "");

/**
 * The `[touch]` sections' content for pure code mode (`CodeSpec.notes`), whose prompt has none of the robot's own:
 * every result of `run_code` carries `state.touch` at every tier, the raw one included, where no primitive's doc
 * mentions it. Empty without --touch. It says what a reader of the two numbers cannot guess: `normal_N` is a sum over
 * the pad's contacts, and the wrist force is not tared.
 */
export const touchNote = (pi: ExtensionAPI): string =>
	touchOn(pi)
		? "- With touch on, the `state` every result returns has `touch`, which sums up what the fingers feel, read from the simulator: each finger pad's (`finger1`, `finger2`) `in_contact` and `normal_N`, the force in newtons pressing it against anything but the robot itself, summed over the pad's contacts, and `wrist_force_N`, the magnitude of the force the wrist's sensor reads. That reading is not tared: it includes the gripper's own weight, about 5 N with nothing held or touched, so compare it with its value before contact rather than with zero."
		: "";
