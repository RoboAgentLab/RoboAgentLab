/**
 * `--calls-per-turn one`: the planner makes one tool call a reply. The first call of a reply runs and every further one
 * is refused with the reason, so the model sees that call's result before it decides again (the "exactly one call per
 * turn, extra calls refused" loops of the works). `many` (default) runs every call, as pi does.
 *
 * The rule is a line of the system prompt, and the refusal holds whatever the model makes of it. A refused `finish`
 * claims nothing. Calls that come from inside a running tool are not the reply's and pass.
 */

import type { ExtensionAPI } from "@earendil-works/pi-coding-agent";
import { sectionUnread } from "../primitives/optional.ts";

export const CALLS_PER_TURN = "calls-per-turn";
export const ONE_CALL_RULE =
	"Make exactly one tool call in each reply, and read its result before the next: any further call in the same reply is refused.";

export function callsPerTurn(pi: ExtensionAPI) {
	pi.registerFlag(CALLS_PER_TURN, {
		type: "string",
		default: "many",
		description: "Tool calls that run from one reply: many (all of them) or one (the first; the others are refused)",
	});
	const value = () => String(pi.getFlag(CALLS_PER_TURN) ?? "many").trim();
	const one = () => value() === "one";
	let ids: string[] = [];
	let ran = false;
	let refused = 0;
	pi.on("session_start", () => {
		ids = [];
		ran = false;
		refused = 0;
	});
	return {
		on: one,
		configError(provider?: string): string | undefined {
			if (value() !== "many" && !one())
				return `--${CALLS_PER_TURN} must be one or many, got ${JSON.stringify(value())}`;
			return one() ? sectionUnread(pi, CALLS_PER_TURN, "the rule", provider) : undefined;
		},
		/** A new reply's calls, by id in order. */
		reply(calls: string[]) {
			ids = calls;
			ran = false;
		},
		/** Why the call `id` may not run, else undefined. */
		refuse(id: string): string | undefined {
			if (!one() || !ids.includes(id)) return undefined;
			// By its id, not by who asks first: pi never asks about a first call whose arguments do not validate, and the
			// second one does not take its place.
			if (!ran && id === ids[0]) {
				ran = true;
				return undefined;
			}
			refused++;
			return "One tool call per reply: only the first call of this reply was taken, and this one did not run. Read that call's result, then decide again.";
		},
		/** The result's field (none without --calls-per-turn one). */
		result: (): Record<string, unknown> => (one() ? { calls_per_turn: { limit: 1, refused } } : {}),
	};
}
