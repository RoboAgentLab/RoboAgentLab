/**
 * The finish check (--verify, the registry's `loop/verifier`): a `finish` that claims success is judged once by a
 * vision-language model from the robot's latest camera views before it runs. A NOT complete verdict refuses the
 * finish with the reason, so the planner continues from the live scene; the next success claim after that runs
 * whatever its verdict, and the result says what the verdict was. The model is `--aux-model` / the deployment's
 * `aux.verify`, else the session's model.
 *
 * This is the check for tool and code runs. Units mode has its own (`--units-verify`, ../modes/units/verifier.ts),
 * which also lifts the grippers first; the two never run together (`configError`).
 *
 * The check fails closed: a call that fails (or takes longer than TIMEOUT_S) refuses the finish (not as a verdict)
 * while the error budget lasts, then the finish runs unverified and the result says so. A reply that is no verdict
 * accepts the completion and counts as unverified. Every check is a `robot_verify` session entry, and a resumed session has its counts back.
 */

import type { ImageContent, TextContent } from "@earendil-works/pi-ai";
import type { ExtensionAPI, ExtensionContext } from "@earendil-works/pi-coding-agent";
import { auxModel } from "../infra/config.ts";
import { askVlm, parseVerdict, VLM_COST_EVENT, verifyPrompt } from "../modes/units/vlm.ts";

export const VERIFY_ENTRY = "robot_verify";
/** NOT complete verdicts that refuse `finish` per episode. */
export const MAX_REFUSALS = 1;
/** Success claims refused because the check could not run, per episode (then the finish runs unverified). */
export const MAX_ERRORS = 2;
/** Seconds one model call of a check may take in all; a call past it fails like any other. */
export const TIMEOUT_S = 120;

export type VerifyOptions = {
	robot: string;
	/** How many camera images an observation of the robot has, and which are wrist views; undefined: not declared. */
	views: () => { views: number; wrist?: number | readonly number[] } | undefined;
	/** The robot's tools and the scene resets: only their results are observations. */
	tools: () => string[];
	/** The task text. */
	task: () => string;
	/** The session's arm names ([] on one arm). */
	arms: () => readonly string[];
	/** The mode that has its own finish check, when it is on (`--units`). */
	ownCheck: () => string | undefined;
};

type State = {
	refusals: number;
	errors: number;
	error: string;
	verified: boolean | undefined;
	complete: boolean | undefined;
	reason: string | undefined;
};
const fresh = (): State => ({
	refusals: 0,
	errors: 0,
	error: "",
	verified: undefined,
	complete: undefined,
	reason: undefined,
});

/** The counts a branch's `robot_verify` entries leave (the verdict of a finish that ran is not restored). */
export function replay(entries: readonly { type: string; customType?: string; data?: unknown }[]): State {
	const s = fresh();
	for (const e of entries) {
		if (e.type !== "custom" || e.customType !== VERIFY_ENTRY) continue;
		const d = e.data as { refused?: string | false; verifier_error?: string };
		if (d.refused === "verdict") s.refusals++;
		if (d.refused === "error") s.errors++;
		if (d.verifier_error) s.error = d.verifier_error;
	}
	return s;
}

export function verify(pi: ExtensionAPI, o: VerifyOptions) {
	pi.registerFlag("verify", {
		type: "boolean",
		default: false,
		description:
			"Check a success finish against the latest camera views with the auxiliary model (--aux-model) before it runs; NOT complete refuses it once",
	});
	const on = () => pi.getFlag("verify") === true;
	let state = fresh();
	let images: ImageContent[] = [];
	let seeing = false;

	// The check judges the latest observation: a robot tool's result with as many images as the robot has views
	// (a marked or cropped image of another tool is no camera view).
	function see(event: { toolName: string; isError: boolean; content: (TextContent | ImageContent)[] }) {
		if (!on() || event.isError || !Array.isArray(event.content) || !o.tools().includes(event.toolName))
			return undefined;
		const shown = event.content.filter((c): c is ImageContent => c.type === "image");
		if (shown.length && shown.length === o.views()?.views) images = shown;
		return undefined;
	}

	/** The finish the check last let through, with the verdict fields as they were before, until that finish ends. */
	let letThrough: Pick<State, "verified" | "complete" | "reason"> | undefined;

	async function check(event: { toolName: string; input: unknown }, ctx: ExtensionContext) {
		if (event.toolName !== "finish" || !on()) return undefined;
		const status = (event.input as { status?: unknown }).status;
		if (status !== undefined && status !== "success") return undefined;
		const entry: Record<string, unknown> = { status, refusals: state.refusals, cameras: images.length };
		let refuse = false;
		let failed = false;
		if (!images.length) entry.skipped = "no camera views yet";
		else {
			const started = Date.now();
			const ask = () =>
				askVlm(
					ctx,
					auxModel(pi, "verify"),
					pi.getThinkingLevel(),
					verifyPrompt(o.task(), o.arms(), images.length, o.views()?.wrist !== undefined),
					images,
					ctx.signal,
					{ deadlineMs: TIMEOUT_S * 1000 },
				).then((r) => {
					// The call's cost counts toward the robot's --max-cost budget.
					pi.events.emit(VLM_COST_EVENT, r.cost);
					return r;
				});
			try {
				// A failed call (no credits, network) is asked once more; an aborted run is not.
				const reply = await ask().catch((err) => {
					if (ctx.signal?.aborted) throw err;
					entry.retried = err instanceof Error ? err.message : String(err);
					return ask();
				});
				const v = parseVerdict(reply.text);
				Object.assign(entry, { model: reply.model, complete: v.complete, reason: v.reason, raw: reply.text });
				if (!v.available) entry.unavailable = true;
				refuse = !v.complete && state.refusals < MAX_REFUSALS;
			} catch (err) {
				if (ctx.signal?.aborted) {
					pi.appendEntry(VERIFY_ENTRY, { ...entry, aborted: true });
					throw err;
				}
				state.error = err instanceof Error ? err.message : String(err);
				entry.verifier_error = state.error;
				failed = state.errors < MAX_ERRORS;
				entry.unverified = true;
			}
			entry.ms = Date.now() - started;
		}
		entry.refused = failed ? "error" : refuse ? "verdict" : false;
		pi.appendEntry(VERIFY_ENTRY, entry);
		if (failed) {
			state.errors++;
			return {
				block: true,
				reason: `finish refused: the check is unavailable (${state.error}), so the task could not be checked. Call \`finish\` again to retry the check. (This is not a NOT complete verdict.)`,
			};
		}
		if (refuse) {
			state.refusals++;
			return {
				block: true,
				reason: `finish refused: the check judged the task NOT complete (${String(entry.reason ?? "")}). Look at the scene again, do the remaining work, and call \`finish\` when it is done.`,
			};
		}
		letThrough = { verified: state.verified, complete: state.complete, reason: state.reason };
		state.verified = entry.model !== undefined && entry.unavailable !== true;
		state.complete = state.verified ? entry.complete === true : undefined;
		state.reason = state.verified ? String(entry.reason ?? "") : undefined;
		return undefined;
	}

	// The check is registered at load, where the robot base mounts this module: after its guard for a second
	// finish, before its budget and approval gates, as the units check is.
	pi.on("tool_call", check);
	// A later hook may refuse the finish the check let through: then no finish ran, and the verdict fields are what
	// they were.
	pi.on("tool_execution_end", (event) => {
		if (event.toolName !== "finish" || !letThrough) return;
		if (event.isError) Object.assign(state, letThrough);
		letThrough = undefined;
	});
	pi.on("session_start", (_event, ctx: ExtensionContext) => {
		images = [];
		letThrough = undefined;
		state = on() ? replay(ctx.sessionManager.getBranch()) : fresh();
		// Reading the observations needs no place in the order, so it is hooked only when the check is on: a run
		// without it has no tool_result hook of this module.
		if (on() && !seeing) {
			seeing = true;
			pi.on("tool_result", see);
		}
	});

	return {
		on,
		/** Why the robot must not start with --verify, else undefined. */
		configError(): string | undefined {
			if (!on()) return undefined;
			const own = o.ownCheck();
			if (own)
				return `--verify cannot run with ${own}: units mode has its own finish check (--units-verify) and MotorMind mode none; drop one`;
			if (!o.views()) return `--verify needs ${o.robot} to declare its camera views, which it does not`;
			return undefined;
		},
		/** The result's verifier fields, named as the units check names them (none without --verify). */
		result: () =>
			on()
				? {
						...(state.verified !== undefined ? { finish_verified: state.verified } : {}),
						...(state.complete !== undefined
							? { verifier_complete: state.complete, verifier_reason: state.reason ?? "" }
							: {}),
						...(state.refusals > 0 ? { verifier_refusals: state.refusals } : {}),
						...(state.error ? { verifier_error: state.error } : {}),
					}
				: {},
	};
}
