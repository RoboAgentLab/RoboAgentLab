/**
 * The scripted push, pull, pick and place, the registry's `exec/primitive`: written once on the env servers (services'
 * utils/primitives.py) as straight legs over each robot's own bounded move and gripper, so its limits, reach checks,
 * stop and success latch apply to every leg.
 *
 *   pi -e packages/embodied/src/robots/maniskill --scripted
 *
 * `--scripted` (off: nothing is registered and the env server is started without it) starts the env server with
 * `--scripted` (`env.push`, `env.pull`, `env.pick` and `env.place`, in `code.api` for run_code as well: manifests/common/scripted.json, whose
 * entries require the `scripted` capability) and mounts the tools `push`, `pull`, `pick` and `place`, which the robot runs as its
 * other motions (its video, recorder and success latch).
 */

import type { ExtensionAPI } from "@earendil-works/pi-coding-agent";
import { optionalTools } from "./optional.ts";

export const SCRIPTED_TOOLS = ["push", "pull", "pick", "place"] as const;
export type ScriptedTool = (typeof SCRIPTED_TOOLS)[number];

/** Whether the run has them: the manifest entries' `requires: ["scripted"]`. */
export const scriptedOn = (pi: ExtensionAPI): boolean => pi.getFlag("scripted") === true;

/** The env server's arguments for the primitives (at start, with the flag read then). */
export const scriptedArgs = (pi: ExtensionAPI): string[] => (scriptedOn(pi) ? ["--scripted"] : []);

/**
 * --scripted: the scripted tools on this robot, mounted through `mount` (the robot's own motion path) at the first
 * start with the flag on; the returned function (called from the robot's `start`) names them, or none with it off.
 */
export function scriptedTools(pi: ExtensionAPI, mount: (name: ScriptedTool) => void): () => string[] {
	return optionalTools(
		pi,
		"scripted",
		"Scripted push, pull, pick and place tools (exec/primitive), run on the env server as the robot's own bounded moves",
		() => SCRIPTED_TOOLS.map((name) => ({ name })),
		(d) => mount(d.name),
	);
}
