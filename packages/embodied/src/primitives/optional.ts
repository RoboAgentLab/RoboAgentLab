/**
 * A shared tool behind a boolean flag, registered only when the flag is on: the flag is registered
 * at load, and `activate()` (called from the robot's `start`) registers the tools at the first start
 * that has the flag on, through the robot's own mount, and names them. Off registers nothing.
 */

import type { ExtensionAPI } from "@earendil-works/pi-coding-agent";
import type { ToolDef } from "./steps.ts";

/**
 * The extras' flags, as the result records them: OpenETA's (./waypoints.ts, ./wrist.ts, ./advisor.ts, ../objects.ts,
 * ../web.ts), the progress list (../capabilities/progress.ts), the question tool (../observation/ask-image.ts), the
 * question to the operator (../capabilities/ask-operator.ts), the search of the run's libraries (../capabilities/recall.ts), the operator's speech (../observation/listen.ts) and the tool that writes a user's preference
 * (../capabilities/preferences.ts; reading them, --preferences, mounts no tool and is no extra).
 */
export const EXTRAS = [
	"waypoints",
	"align-wrist",
	"grasp-advisor",
	"object-memory",
	"web-tools",
	"progress",
	"ask-image",
	"ask-operator",
	"recall",
	"listen",
	"preferences-write",
] as const;

/** Whether an extra is on: its switch, or for --listen (a string flag) a spool folder named. */
export const extraOn = (pi: ExtensionAPI, flag: (typeof EXTRAS)[number]) =>
	flag === "listen" ? String(pi.getFlag(flag) ?? "").trim() !== "" : pi.getFlag(flag) === true;

const pureFlag = (v: unknown) => v === true || v === "true" || v === "pure";

/**
 * The planners of this package that build each request themselves, from their own tool results or a recording, and
 * leave every other message of the session out (checked in each provider's `next`): an operator line, a custom
 * message of type `operator_speech`, would never reach them. A recording cannot answer a line it never saw.
 */
const PLANNERS_WITHOUT_OPERATOR_LINES: Readonly<Record<string, string>> = {
	flash: "Flash replays recorded plans",
	replay: "a recorded session is replayed",
	finetuned: "the fine-tuned policy builds each request from its last observation",
	"humanclaw-psv": "the HumanCLAW planner builds each request from its last ego image",
	spar: "a SPAR model reads the robot's setpoint results and nothing else",
	eta0: "an ETA0 model reads the robot's own observations and segment results and nothing else",
	prime: "a PRIME model reads the robot's own observations and program results and nothing else",
	ruar1: "a RUA-R1 model reads the robot's own opening and tool results and nothing else",
};

/**
 * Why --listen cannot run here although it is on: nothing would read the operator's words. --vla-alone and
 * --code-oracle run the episode without a planner (in instruction mode the wait for a spoken request would even
 * hold their start), and the planners above answer no operator line. `provider` is the session's model's.
 */
function listenUnread(pi: ExtensionAPI, provider?: string): string | undefined {
	if (!extraOn(pi, "listen")) return undefined;
	if (String(pi.getFlag("vla-alone") ?? "").trim())
		return "--listen cannot run with --vla-alone (the VLA runs alone: no planner reads what the operator says); drop one";
	if (String(pi.getFlag("code-oracle") ?? "").trim())
		return "--listen cannot run with --code-oracle (the reference program runs without a planner: nothing reads what the operator says); drop one";
	const why = provider === undefined ? undefined : PLANNERS_WITHOUT_OPERATOR_LINES[provider];
	if (why)
		return `--listen cannot run with a ${provider}/ model (${why}: its requests carry no operator line); drop --listen`;
	return undefined;
}

/**
 * Why --ask-operator cannot run here although it is on: no planner would call the tool. --vla-alone and --code-oracle
 * run without one, and the planners above call only the tools they were made for, or replay a recording's calls (whose
 * questions were answered then).
 */
function askOperatorUnused(pi: ExtensionAPI, provider?: string): string | undefined {
	if (!extraOn(pi, "ask-operator")) return undefined;
	for (const flag of ["vla-alone", "code-oracle"])
		if (String(pi.getFlag(flag) ?? "").trim())
			return `--ask-operator cannot run with --${flag} (it runs without a planner: nobody asks); drop one`;
	const why =
		provider !== undefined && Object.hasOwn(PLANNERS_WITHOUT_OPERATOR_LINES, provider)
			? PLANNERS_WITHOUT_OPERATOR_LINES[provider]
			: undefined;
	if (why) return `--ask-operator cannot run with a ${provider}/ model (${why}: it asks nobody); drop --ask-operator`;
	return undefined;
}

/** Why --recall cannot run here although it is on: no planner would call the tool, for the reasons above. */
function recallUnused(pi: ExtensionAPI, provider?: string): string | undefined {
	return extraOn(pi, "recall") ? sectionUnread(pi, "recall", "what it finds", provider) : undefined;
}

/**
 * Why a section `--<flag>` adds to the prompt the platform builds (`what` it holds) cannot run here: no model would read
 * it. MotorMind mode plays its mission from its own prompt, --vla-alone and --code-oracle run the episode without a
 * planner, and the planners above build their requests themselves or answer from a recording. The same runs refuse
 * --listen. `provider` is the session's model's.
 */
export function sectionUnread(pi: ExtensionAPI, flag: string, what: string, provider?: string): string | undefined {
	if (pi.getFlag("mm") === "true" || pi.getFlag("mm") === true)
		return `--${flag} cannot run in MotorMind mode (the mission is played from its own prompt: no model would read ${what}); drop it`;
	if (String(pi.getFlag("vla-alone") ?? "").trim())
		return `--${flag} cannot run with --vla-alone (the VLA runs alone: no planner reads ${what}); drop one`;
	if (String(pi.getFlag("code-oracle") ?? "").trim())
		return `--${flag} cannot run with --code-oracle (the reference program runs without a planner: nothing reads ${what}); drop one`;
	const why =
		provider !== undefined && Object.hasOwn(PLANNERS_WITHOUT_OPERATOR_LINES, provider)
			? PLANNERS_WITHOUT_OPERATOR_LINES[provider]
			: undefined;
	if (why)
		return `--${flag} cannot run with a ${provider}/ model (${why}: its requests do not carry the prompt's ${flag} section); drop --${flag}`;
	return undefined;
}

/** Why --preferences cannot run here although it names a user: the user's preferences are such a section. */
export function preferencesUnread(pi: ExtensionAPI, provider?: string): string | undefined {
	if (String(pi.getFlag("preferences") ?? "").trim() === "") return undefined;
	return sectionUnread(pi, "preferences", "the user's preferences", provider);
}

/**
 * Pure units, code or MotorMind mode (--units=true / --code=true / --mm=true) leaves the model only
 * `act` / `run_code` / `mm_observe` and `mm_act`: an extra turned on there would not be mounted, so
 * the robot refuses to start (fails closed) with the reason instead of recording a flag that had no
 * effect. --listen is the exception in pure units and code mode: its tool is left out there, and the
 * operator's words still reach the planner as messages (the operator lines, the spoken request). The
 * MotorMind mission answers no operator line, so it refuses --listen too, and so does every run
 * without a planner that reads the session (`listenUnread`; `provider`: the session's model's).
 * --preferences-write is an extra like the others: remember_preference is not among a pure mode's tools, so the
 * flag is refused there, and it runs wherever the other extras' tools do.
 */
export function extrasInPureMode(pi: ExtensionAPI, provider?: string): string | undefined {
	const mm = pi.getFlag("mm") === "true" || pi.getFlag("mm") === true;
	const on = EXTRAS.filter((f) => extraOn(pi, f) && (mm || f !== "listen"));
	if (on.length) {
		const extras = on.map((f) => `--${f}`).join(", ");
		if (mm)
			return `${extras} cannot run in MotorMind mode (only mm_observe, mm_act and finish are mounted); drop them`;
		const mode = pureFlag(pi.getFlag("units")) ? "--units" : pureFlag(pi.getFlag("code")) ? "--code" : undefined;
		if (mode)
			return `${extras} cannot run in pure ${mode} mode (only act / run_code are mounted); use ${mode}=both or drop them`;
	}
	return listenUnread(pi, provider) ?? askOperatorUnused(pi, provider) ?? recallUnused(pi, provider);
}

export function optionalTools<D extends { name: string } = ToolDef>(
	pi: ExtensionAPI,
	flag: string,
	description: string,
	make: () => D[],
	mount: (d: D) => void,
): () => string[] {
	pi.registerFlag(flag, { type: "boolean", default: false, description });
	let names: string[] | undefined;
	return () => {
		if (pi.getFlag(flag) !== true) return [];
		if (!names) {
			const defs = make();
			for (const d of defs) mount(d);
			names = defs.map((d) => d.name);
		}
		return names;
	};
}
