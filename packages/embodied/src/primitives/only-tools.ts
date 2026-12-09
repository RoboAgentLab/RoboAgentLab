/**
 * A fixed skill list (--only-tools, the registry's `act/skills`): the planner may call only the named robot tools,
 * one skill with its arguments per step, as works that plan over a closed set of skills do. `finish` always stays;
 * memory's, the operator's and the extras' tools are not the robot's and are untouched.
 *
 * The list narrows the tools the robot would have had: a name the robot does not offer in this run (unknown, or
 * left out because its server does not answer) refuses the start, so a run never goes on with fewer skills than
 * it was asked to have. It applies to tool mode; a mode with its own tools (--units=true, --code=true, MotorMind)
 * refuses it.
 */

import type { ExtensionAPI } from "@earendil-works/pi-coding-agent";

const pureFlag = (v: unknown) => v === true || v === "true" || v === "pure";

export function onlyTools(pi: ExtensionAPI) {
	pi.registerFlag("only-tools", {
		type: "string",
		default: "",
		description:
			"The planner may call only these robot tools (comma-separated) and finish; default: all of the robot's",
	});
	/** The names asked for, in order, each once. */
	const names = () => [
		...new Set(
			String(pi.getFlag("only-tools") ?? "")
				.split(",")
				.map((s) => s.trim())
				.filter(Boolean),
		),
	];
	return {
		on: () => names().length > 0,
		names,
		/** Why the robot must not start with --only-tools, else undefined. */
		configError(): string | undefined {
			if (!names().length) return undefined;
			if (names().includes("finish")) return "--only-tools: finish is always available; leave it out";
			const mode =
				pi.getFlag("mm") === "true" || pi.getFlag("mm") === true
					? "MotorMind mode"
					: pureFlag(pi.getFlag("units"))
						? "pure --units mode"
						: pureFlag(pi.getFlag("code"))
							? "pure --code mode"
							: undefined;
			return mode ? `--only-tools cannot run in ${mode}, which mounts its own tools; drop it` : undefined;
		},
		/** The robot's tools narrowed to the list, in the robot's order; throws when a name is not among them. */
		filter(robot: string, tools: readonly string[]): string[] {
			const want = names();
			if (!want.length) return [...tools];
			const missing = want.filter((n) => !tools.includes(n));
			if (missing.length)
				throw new Error(
					`--only-tools: ${robot} does not offer ${missing.join(", ")} in this run (its tools: ${tools.filter((t) => t !== "finish").join(", ")})`,
				);
			return tools.filter((t) => want.includes(t) || t === "finish");
		},
	};
}
