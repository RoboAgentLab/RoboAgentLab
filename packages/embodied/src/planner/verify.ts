/**
 * The check of a claim that something is done (the registry's `loop/verifier`): of a `finish` that claims success, and
 * with --verify-subgoals of a subgoal the planner reports done. One check for every mode; what differs is around it:
 *
 *   tool and code runs (`verify`, --verify)          a `robot_verify` entry a check; the views are a robot tool's result
 *                                                    with as many images as the robot has views
 *   units mode (`registerVerifier`, --units-verify)  a `units_verify` entry; an arm that still holds what it should have
 *                                                    placed is refused first, then every open gripper is lifted (the
 *                                                    retreat) so that it hides nothing; the state is the units'
 *
 * The claim is judged first by --verify-checks, a file of predicates on what the planner was shown or, with
 * --privileged, on the simulator (../infra/verify-checks.ts), and where that settles nothing by one call to a
 * vision-language model on the robot's latest camera views (`--aux-model` / the deployment's `aux.verify`, else the
 * session's model). NOT complete refuses the finish with the reason, so the planner continues from the live scene, at
 * most --verify-refusals times an episode (default 1); the next success claim then runs whatever its verdict, and the
 * result says what the verdict was.
 *
 * The check fails closed: a call that fails (twice; in tool and code runs also one longer than TIMEOUT_S) refuses the
 * finish (not as a verdict) while the error budget lasts, then the finish runs unverified and the result says so. A
 * reply that is no verdict accepts the completion and counts as unverified. A resumed session has its counts back.
 *
 * A subgoal is reported done by a mark in the progress list (../capabilities/progress.ts) or by a line of the lower role
 * of a hierarchy (./roles.ts). One judged NOT complete stays open and the planner reads why; the budgets are the
 * finish's, per subgoal (by its text). Each is a `subgoal_verify` entry. A claim repeated with nothing observed since is
 * refused as before without asking again.
 *
 * With --verify-evidence each entry names the views it judged (`views`: SHA-256, size, and the tool call and image in
 * the session that hold them); a subgoal's always does. No picture is stored again.
 *
 * The units' part (the holding rule, the retreat, their words and budgets) is a port:
 * Copyright 2026 The Show-Harness Authors (github.com/showlab/Show-Harness @137d571).
 * Licensed under the Apache License, Version 2.0.
 * Modified by pi-embodied: see ../modes/units/index.ts.
 */

import { createHash } from "node:crypto";
import type { ImageContent, TextContent } from "@earendil-works/pi-ai";
import type { ExtensionAPI, ExtensionContext } from "@earendil-works/pi-coding-agent";
import { auxModel } from "../infra/config.ts";
import {
	anyReadsSimulator,
	anyReadsVerdict,
	checkFor,
	judgeByCheck,
	readVerifyChecks,
	type Shown,
	toolsRead,
	unknownFields,
	type VerifyChecks,
	type World,
} from "../infra/verify-checks.ts";
import { type Result, VERIFY_ENTRY as UNITS_VERIFY_ENTRY } from "../modes/units/types.ts";
import { askVlm, parseVerdict, VLM_COST_EVENT, verifyPrompt } from "../modes/units/vlm.ts";
import { MAX_REPEAT } from "../modes/units/vocabulary.ts";

export const VERIFY_ENTRY = "robot_verify";
export const SUBGOAL_ENTRY = "subgoal_verify";
/** NOT complete verdicts that refuse a claim without --verify-refusals (Show-Harness's v0.max_replans is 1). */
export const DEFAULT_REFUSALS = 1;
export const MOST_REFUSALS = 20;
/** Success claims refused because the check could not run, per episode (then the finish runs unverified). */
export const MAX_ERRORS = 2;
/** Seconds one model call of a check may take in all; a call past it fails like any other. */
export const TIMEOUT_S = 120;
/** The most of a subgoal's text the judge reads. */
export const MAX_SUBGOAL = 2000;

/** `--verify-refusals`: undefined for a value that is none. */
export function parseRefusals(value: unknown): number | undefined {
	const v = String(value ?? DEFAULT_REFUSALS).trim();
	return /^\d{1,2}$/.test(v) && Number(v) <= MOST_REFUSALS ? Number(v) : undefined;
}
const refusalBudget = (pi: ExtensionAPI) => parseRefusals(pi.getFlag("verify-refusals")) ?? DEFAULT_REFUSALS;

/** What the checks of an episode's finishes left. */
export type FinishState = {
	/** NOT complete verdicts that refused a finish. */
	refusals: number;
	/** Success claims refused because the check could not run, and its latest error. */
	errors: number;
	error: string;
	/** Whether the latest success finish let through, and that then ran, had a verdict (undefined: none checked). */
	verified: boolean | undefined;
	/**
	 * What that verdict was (undefined: no verdict), and its reason. A finish judged NOT complete runs once the
	 * refusals are spent, so a checked finish is not one judged complete.
	 */
	complete: boolean | undefined;
	reason: string | undefined;
};
const fresh = (): FinishState => ({
	refusals: 0,
	errors: 0,
	error: "",
	verified: undefined,
	complete: undefined,
	reason: undefined,
});
/** The result's fields of a finish check. */
export const finishFields = (s: FinishState) => ({
	...(s.verified !== undefined ? { finish_verified: s.verified } : {}),
	...(s.complete !== undefined ? { verifier_complete: s.complete, verifier_reason: s.reason ?? "" } : {}),
	...(s.refusals > 0 ? { verifier_refusals: s.refusals } : {}),
	...(s.error ? { verifier_error: s.error } : {}),
});

/** Where in the session an image is: the tool call whose result has it, and which of its images it is. */
const origin = new WeakMap<ImageContent, { call?: string; image: number } | { retreat: string }>();
/** Remember where the images of a tool result are. */
function images(event: { toolCallId?: string; content: (TextContent | ImageContent)[] }): ImageContent[] {
	const shown = event.content.filter((c): c is ImageContent => c.type === "image");
	for (const [image, c] of shown.entries())
		origin.set(c, { ...(event.toolCallId === undefined ? {} : { call: event.toolCallId }), image });
	return shown;
}
/** The views a verdict was made on, by digest; the pictures stay where they are. */
export const evidence = (views: readonly ImageContent[]) =>
	views.map((v) => {
		const bytes = Buffer.from(v.data, "base64");
		return {
			sha256: createHash("sha256").update(bytes).digest("hex"),
			bytes: bytes.length,
			mime: v.mimeType,
			...origin.get(v),
		};
	});

/** Tries --verify-checks on a claim: what goes into the entry, and the verdict when the check settles it. */
type Programmed = { fields: Record<string, unknown>; complete?: boolean; reason?: string };
/** `verify`'s checks, for the units' finish of the same robot; `moved`: the robot moved outside a tool call. */
const programs = new WeakMap<
	ExtensionAPI,
	{ try: (claim: Claimed) => Promise<Programmed | undefined>; moved: () => void }
>();
type Claimed = { kind: "finish" } | { kind: "subgoal"; text: string };

type Judged = { complete: boolean; error?: string };
/**
 * Judge one claim into `entry`: the programmed checks, then the model on the views, asked once more when its call
 * fails. A claim that nothing could judge (no views, no verdict in the reply) is `complete`: it is never refused.
 * Throws only on an abort, once `aborted` has recorded it.
 */
async function judge(
	pi: ExtensionAPI,
	ctx: ExtensionContext,
	entry: Record<string, unknown>,
	q: {
		claim: Claimed;
		prompt: () => string;
		views: ImageContent[];
		/** What the entry says without any. */
		none: string;
		/** Read at each use, as pi's `ctx.signal` is. */
		signal: () => AbortSignal | undefined;
		deadlineMs?: number;
		evidence: boolean;
		aborted: (entry: Record<string, unknown>) => void;
	},
): Promise<Judged> {
	const abort = (err: unknown) => {
		q.aborted({ ...entry, aborted: true });
		return err;
	};
	const programmed = await programs.get(pi)?.try(q.claim);
	if (programmed) {
		if (q.signal()?.aborted) throw abort(new Error("aborted"));
		Object.assign(entry, programmed.fields);
		if (programmed.complete !== undefined) {
			Object.assign(entry, { judge: "checks", complete: programmed.complete, reason: programmed.reason });
			return { complete: programmed.complete };
		}
	}
	if (!q.views.length) {
		entry.skipped = q.none;
		return { complete: true };
	}
	if (programmed) entry.judge = "model";
	const started = Date.now();
	const ask = () =>
		askVlm(
			ctx,
			auxModel(pi, "verify"),
			pi.getThinkingLevel(),
			q.prompt(),
			q.views,
			q.signal(),
			...(q.deadlineMs === undefined ? [] : [{ deadlineMs: q.deadlineMs }]),
		).then((r) => {
			// The call's cost counts toward the robot's --max-cost budget.
			pi.events.emit(VLM_COST_EVENT, r.cost);
			return r;
		});
	const out: Judged = { complete: true };
	try {
		// A failed call (no credits, network) is asked once more; an aborted run is not.
		const reply = await ask().catch((err) => {
			if (q.signal()?.aborted) throw err;
			entry.retried = err instanceof Error ? err.message : String(err);
			return ask();
		});
		const v = parseVerdict(reply.text);
		Object.assign(entry, { model: reply.model, complete: v.complete, reason: v.reason, raw: reply.text });
		if (!v.available) entry.unavailable = true;
		out.complete = v.complete;
	} catch (err) {
		if (q.signal()?.aborted) throw abort(err);
		out.error = err instanceof Error ? err.message : String(err);
		entry.verifier_error = out.error;
		entry.unverified = true;
	}
	if (q.evidence) entry.views = evidence(q.views);
	entry.ms = Date.now() - started;
	return out;
}
/** Whether an entry holds a verdict: a model's that could be read, or the programmed checks'. */
const hasVerdict = (e: Record<string, unknown>) =>
	(e.model !== undefined || e.judge === "checks") && e.unavailable !== true;

/** What a mode puts around the check of its finishes. */
type FinishGate = {
	pi: ExtensionAPI;
	on: () => boolean;
	state: () => FinishState;
	entry: string;
	/** Before the check: a reason to refuse the finish outright, else the entry's first fields and the arms it reads. */
	before: (
		status: unknown,
		ctx: ExtensionContext,
	) => Promise<{ block: string } | { fields: Record<string, unknown>; arms: readonly string[] }>;
	prompt: (arms: readonly string[]) => string;
	views: () => ImageContent[];
	none: string;
	deadlineMs?: number;
	/** The entry's `refused`. */
	refused: (why: "verdict" | "error" | undefined) => unknown;
	unavailable: (error: string) => string;
	/** What a NOT complete verdict tells the planner; it runs once the refusal is counted. */
	incomplete: (reason: string) => string;
	/** The state changed. */
	save?: () => void;
};

/** Register the check of a `finish` that claims success. */
function gateFinish(g: FinishGate) {
	const { pi } = g;
	/** The finish the check last let through, with the verdict fields as they were before, until that finish ends. */
	let letThrough: Pick<FinishState, "verified" | "complete" | "reason"> | undefined;

	// Registered at load, where the robot base mounts its modules: after its guard for a second finish, before its
	// budget and approval gates.
	pi.on("tool_call", async (event, ctx) => {
		if (event.toolName !== "finish" || !g.on()) return undefined;
		const status = (event.input as { status?: unknown }).status;
		if (status !== undefined && status !== "success") return undefined;
		const first = await g.before(status, ctx);
		if ("block" in first) return { block: true, reason: first.block };
		const state = g.state();
		const entry = first.fields;
		const views = g.views();
		entry.cameras = views.length;
		const j = await judge(pi, ctx, entry, {
			claim: { kind: "finish" },
			prompt: () => g.prompt(first.arms),
			views,
			none: g.none,
			signal: () => ctx.signal,
			deadlineMs: g.deadlineMs,
			evidence: pi.getFlag("verify-evidence") === true,
			aborted: (e) => pi.appendEntry(g.entry, e),
		});
		if (j.error !== undefined) state.error = j.error;
		const why =
			j.error !== undefined
				? state.errors < MAX_ERRORS
					? "error"
					: undefined
				: !j.complete && state.refusals < refusalBudget(pi)
					? "verdict"
					: undefined;
		entry.refused = g.refused(why);
		pi.appendEntry(g.entry, entry);
		if (why === "error") {
			// Fail closed: an unchecked finish is refused (not as a verdict) until the error budget is spent.
			state.errors++;
			g.save?.();
			return { block: true, reason: g.unavailable(state.error) };
		}
		if (why === "verdict") {
			state.refusals++;
			const reason = g.incomplete(String(entry.reason ?? ""));
			g.save?.();
			return { block: true, reason };
		}
		letThrough = { verified: state.verified, complete: state.complete, reason: state.reason };
		state.verified = hasVerdict(entry);
		state.complete = state.verified ? entry.complete === true : undefined;
		state.reason = state.verified ? String(entry.reason ?? "") : undefined;
		g.save?.();
		return undefined;
	});
	// A later hook may refuse the finish the check let through (exploration's guard, a replay): then no finish ran, and
	// the verdict fields are what they were.
	pi.on("tool_execution_end", (event) => {
		if (event.toolName !== "finish" || !letThrough) return;
		if (event.isError) {
			Object.assign(g.state(), letThrough);
			g.save?.();
		}
		letThrough = undefined;
	});
	return {
		reset: () => {
			letThrough = undefined;
		},
	};
}

// ---------------------------------------------------------------------------
// tool and code runs (--verify), and the subgoals of every run (--verify-subgoals)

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
	/** Units mode's own check is on; on some robots known only once it started. */
	unitsVerify?: () => boolean;
	/** Where subgoals are reported done in this run (--progress, a hierarchy), if anywhere. */
	subgoals?: () => string | undefined;
	/** Whether a tool moves the robot: what was shown before it is no longer so. */
	moves?: (tool: string) => boolean;
	/** The robot's task fields and this episode's values. */
	fields?: readonly string[];
	episode?: () => Readonly<Record<string, unknown>>;
	/** The simulator's state is on offer (--privileged). */
	privileged?: () => boolean;
	poses?: World["poses"];
	solved?: World["solved"];
};

/** The counts a branch's `robot_verify` entries leave (the verdict of a finish that ran is not restored). */
export function replay(entries: readonly { type: string; customType?: string; data?: unknown }[]): FinishState {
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

/** One strict visual judgment of one subgoal from the current camera views (the finish's prompt, for a part). */
export function subgoalPrompt(
	task: string,
	subgoal: string,
	arms: readonly string[],
	cameras: number,
	wrist: boolean,
): string {
	const whole = verifyPrompt(task, arms, cameras, wrist).split("\n");
	return [
		whole[0],
		`SUBGOAL: ${subgoal.length > MAX_SUBGOAL ? `${subgoal.slice(0, MAX_SUBGOAL)}...` : subgoal}`,
		"",
		whole[2],
		"The robot reports the subgoal done. The rest of the task may still be open: judge the subgoal alone.",
		"Judge STRICTLY from the images whether the subgoal is fully complete; what the images do not show is not complete.",
		'Return JSON only: {"complete":true|false,"reason":"one visual sentence"}',
	].join("\n");
}

/** What the check says of a subgoal reported done. */
export type SubgoalVerdict = {
	/** It stays open. */
	refused: boolean;
	/** The same claim, with nothing observed since it was refused. */
	repeated?: boolean;
	/** One sentence for the planner. */
	says: string;
};
type SubgoalCounts = { checked: number; complete: number; refused: number; unverified: number; errors: number };
/** `last`: the latest NOT complete that refused it, and `at` which observation. */
type OfSubgoal = { refusals: number; errors: number; at?: number; last?: SubgoalVerdict };
const subgoalKey = (s: string) => s.trim().replace(/\s+/g, " ").toLowerCase();

export function verify(pi: ExtensionAPI, o: VerifyOptions) {
	pi.registerFlag("verify", {
		type: "boolean",
		default: false,
		description:
			"Check a success finish against the latest camera views with the auxiliary model (--aux-model) before it runs; NOT complete refuses it once",
	});
	pi.registerFlag("verify-subgoals", {
		type: "boolean",
		default: false,
		description:
			"Check a subgoal reported done the same way: an item of the progress list (--progress) or a hierarchy's SUBGOAL DONE. NOT complete leaves it open",
	});
	pi.registerFlag("verify-refusals", {
		type: "string",
		default: String(DEFAULT_REFUSALS),
		description: `How often NOT complete refuses a finish an episode, and each subgoal (0-${MOST_REFUSALS}; 0 records the verdict and refuses nothing); also for --units-verify`,
	});
	pi.registerFlag("verify-checks", {
		type: "string",
		default: "",
		description:
			"A JSON file of predicates that judge a finish or a subgoal before the vision model is asked (src/infra/verify-checks.ts); those on the simulator's state need --privileged",
	});
	pi.registerFlag("verify-evidence", {
		type: "boolean",
		default: false,
		description: "Name the views each verdict was made on in its session entry, by digest and tool call",
	});
	const on = () => pi.getFlag("verify") === true;
	const subgoals = () => pi.getFlag("verify-subgoals") === true;
	const file = () => String(pi.getFlag("verify-checks") ?? "").trim();
	let state = fresh();
	let latest: ImageContent[] = [];
	let checks: VerifyChecks | undefined;
	let shown: Shown[] = [];
	/** Observations of the robot so far: a claim repeated at the same number is about the same scene. */
	let observed = 0;
	let seeing = false;
	let counts: SubgoalCounts;
	const perSubgoal = new Map<string, OfSubgoal>();
	const clear = () => {
		counts = { checked: 0, complete: 0, refused: 0, unverified: 0, errors: 0 };
		perSubgoal.clear();
		shown = [];
		observed = 0;
	};
	clear();

	// The check judges the latest observation: a robot tool's result with as many images as the robot has views
	// (a marked or cropped image of another tool is no camera view).
	function see(event: {
		toolName: string;
		toolCallId?: string;
		isError: boolean;
		content: (TextContent | ImageContent)[];
	}) {
		if (!o.tools().includes(event.toolName)) return undefined;
		observed++;
		// A motion that failed may have moved the robot too: what was shown before it is not read again.
		if (o.moves?.(event.toolName)) shown = [];
		if (event.isError || !Array.isArray(event.content)) return undefined;
		const views = images(event);
		// Units mode's `act` may show other views than the robot declares; `point`'s marked image is no camera view.
		const units = o.ownCheck() === "--units" && event.toolName !== "point";
		if (views.length && (units || views.length === o.views()?.views)) latest = views;
		if (checks) {
			const json = jsonOf(event.content);
			const call = event.toolCallId === undefined ? {} : { call: event.toolCallId };
			if (json) shown.push({ tool: event.toolName, ...call, json });
		}
		return undefined;
	}

	const world: World = {
		get shown() {
			return shown;
		},
		poses: async (names) => {
			if (!o.poses) throw new Error("this robot gives no poses");
			const r = (await o.poses(names)) as { poses?: Record<string, { pos?: unknown }> };
			return (r.poses ?? r) as Record<string, { pos?: unknown }>;
		},
		solved: () => o.solved?.(),
	};
	programs.set(pi, {
		async try(claim) {
			const i = checks ? checkFor(checks, claim, o.episode?.() ?? {}) : -1;
			if (!checks || i < 0) return undefined;
			const r = await judgeByCheck(checks.checks[i], world);
			return {
				fields: { check: i, readings: r.readings },
				...(r.complete === undefined ? {} : { complete: r.complete, reason: r.reason }),
			};
		},
		moved: () => {
			shown = [];
			observed++;
		},
	});

	const finish = gateFinish({
		pi,
		on,
		state: () => state,
		entry: VERIFY_ENTRY,
		before: async (status) => ({ fields: { status, refusals: state.refusals }, arms: o.arms() }),
		prompt: (arms) => verifyPrompt(o.task(), arms, latest.length, o.views()?.wrist !== undefined),
		views: () => latest,
		none: "no camera views yet",
		deadlineMs: TIMEOUT_S * 1000,
		refused: (why) => why ?? false,
		unavailable: (error) =>
			`finish refused: the check is unavailable (${error}), so the task could not be checked. Call \`finish\` again to retry the check. (This is not a NOT complete verdict.)`,
		incomplete: (reason) =>
			`finish refused: the check judged the task NOT complete (${reason}). Look at the scene again, do the remaining work, and call \`finish\` when it is done.`,
	});

	pi.on("session_start", (_event, ctx: ExtensionContext) => {
		latest = [];
		finish.reset();
		clear();
		const branch = on() || subgoals() ? ctx.sessionManager.getBranch() : [];
		state = on() ? replay(branch) : fresh();
		if (subgoals()) recount(branch);
		// Reading the observations needs no place in the order, so it is hooked only when the check is on: a run
		// without it has no tool_result hook of this module.
		if ((on() || subgoals() || file()) && !seeing) {
			seeing = true;
			pi.on("tool_result", see);
		}
	});

	function count(e: { complete?: unknown; refused?: unknown; verdict?: unknown }) {
		counts.checked++;
		if (e.verdict !== true) counts.unverified++;
		else if (e.complete === true) counts.complete++;
		if (e.refused === "verdict") counts.refused++;
		if (e.refused === "error") counts.errors++;
	}
	/** A resumed session's counts and spent budgets, from its entries. */
	function recount(entries: readonly { type: string; customType?: string; data?: unknown }[]) {
		for (const e of entries) {
			if (e.type !== "custom" || e.customType !== SUBGOAL_ENTRY) continue;
			const d = e.data as Record<string, unknown>;
			if (d.aborted) continue;
			count({ ...d, verdict: hasVerdict(d) });
			const s = spent(String(d.subgoal ?? ""));
			if (d.refused === "verdict") s.refusals++;
			if (d.refused === "error") s.errors++;
		}
	}
	function spent(text: string): OfSubgoal {
		const key = subgoalKey(text);
		const s = perSubgoal.get(key) ?? { refusals: 0, errors: 0 };
		perSubgoal.set(key, s);
		return s;
	}

	/** Check a subgoal reported done. Throws on an abort. */
	async function checkSubgoal(
		text: string,
		by: "progress" | "hierarchy",
		ctx: ExtensionContext,
		signal: AbortSignal | undefined,
	): Promise<SubgoalVerdict> {
		const s = spent(text);
		if (s.last && s.at === observed) return { ...s.last, repeated: true };
		const views = latest;
		const entry: Record<string, unknown> = { subgoal: text, by, refusals: s.refusals, cameras: views.length };
		const j = await judge(pi, ctx, entry, {
			claim: { kind: "subgoal", text },
			prompt: () => subgoalPrompt(o.task(), text, o.arms(), views.length, o.views()?.wrist !== undefined),
			views,
			none: "no camera views yet",
			signal: () => signal,
			deadlineMs: TIMEOUT_S * 1000,
			evidence: true,
			aborted: (e) => pi.appendEntry(SUBGOAL_ENTRY, e),
		});
		const reason = String(entry.reason ?? "");
		let v: SubgoalVerdict;
		if (j.error !== undefined) {
			const refused = s.errors < MAX_ERRORS;
			entry.refused = refused ? "error" : false;
			if (refused) s.errors++;
			v = {
				refused,
				says: `the check is unavailable (${j.error}), so it was not checked${refused ? "; report it again to retry (this is not a NOT complete verdict)" : ""}`,
			};
		} else if (!j.complete) {
			const refused = s.refusals < refusalBudget(pi);
			entry.refused = refused ? "verdict" : false;
			if (refused) s.refusals++;
			v = { refused, says: `the check judged it NOT complete: ${reason}` };
		} else {
			entry.refused = false;
			v = {
				refused: false,
				says: hasVerdict(entry)
					? `the check judged it complete: ${reason}`
					: `it was not checked (${String(entry.skipped ?? "the check gave no verdict")})`,
			};
		}
		pi.appendEntry(SUBGOAL_ENTRY, entry);
		count({ ...entry, verdict: hasVerdict(entry) });
		s.last = entry.refused === "verdict" ? v : undefined;
		s.at = observed;
		return v;
	}

	/** The flags that change a check, in a run that makes none. */
	function unused(): string | undefined {
		if (on() || subgoals() || o.unitsVerify?.()) return undefined;
		const alone = [
			...(refusalBudget(pi) === DEFAULT_REFUSALS ? [] : ["--verify-refusals"]),
			...(file() ? ["--verify-checks"] : []),
			...(pi.getFlag("verify-evidence") === true ? ["--verify-evidence"] : []),
		];
		return alone.length
			? `${alone.join(", ")}: nothing is checked in this run; add --verify, --units-verify true (units mode) or --verify-subgoals`
			: undefined;
	}

	return {
		on,
		/** Whether subgoals are checked. */
		subgoals,
		checkSubgoal,
		/** Why the robot must not start with these flags, else undefined; reads the checks, which the session then keeps. */
		configError(model?: { provider: string }): string | undefined {
			checks = undefined;
			const own = o.ownCheck();
			if (on() && own)
				return `--verify cannot run with ${own}: units mode has its own finish check (--units-verify) and MotorMind mode none; drop one`;
			if (on() && !o.views()) return `--verify needs ${o.robot} to declare its camera views, which it does not`;
			if (parseRefusals(pi.getFlag("verify-refusals")) === undefined)
				return `--verify-refusals ${String(pi.getFlag("verify-refusals"))}: must be a whole number from 0 to ${MOST_REFUSALS}`;
			if (subgoals()) {
				if (own === "--mm")
					return "--verify-subgoals cannot run with --mm: MotorMind judges its subgoals with a verifier of its own; drop one";
				if (!o.subgoals?.())
					return "--verify-subgoals has nothing to check: subgoals are reported done with --progress, or by a hierarchy (--model roles/<base> with a role that speaks at_boundary)";
				if (!o.views()) return `--verify-subgoals needs ${o.robot} to declare its camera views, which it does not`;
				// The session's model is then the roles planner itself: asked, it would run the whole sequence again.
				if (model?.provider === "roles" && !auxModel(pi, "verify"))
					return "--verify-subgoals with a roles/ model needs a model of its own for the check: name one with --aux-model (or the deployment's aux.verify)";
			}
			if (o.ownCheck() !== "--units" || o.unitsVerify?.()) {
				const idle = unused();
				if (idle) return idle;
			}
			if (!file()) return undefined;
			try {
				const read = readVerifyChecks(file());
				const unknown = unknownFields(read, o.fields ?? []);
				if (unknown.length)
					return `--verify-checks ${file()}: no task field of this robot: ${unknown.join(", ")} (it has ${(o.fields ?? []).join(", ")})`;
				if (anyReadsSimulator(read) && !o.privileged?.())
					return `--verify-checks ${file()} reads the simulator's state (an object's position, or the environment's own verdict), and its refusals tell the planner of it: that needs --privileged, which marks the run`;
				checks = read;
				return undefined;
			} catch (err) {
				return `--verify-checks: ${err instanceof Error ? err.message : String(err)}`;
			}
		},
		/** The same, once the robot is up and its tools are known. */
		startError(active: readonly string[]): string | undefined {
			const idle = unused();
			if (idle) return idle;
			const none = checks ? toolsRead(checks).filter((t) => !active.includes(t) || !o.tools().includes(t)) : [];
			return none.length
				? `--verify-checks ${file()} reads the results of ${none.join(", ")}, which is no tool of the robot in this run`
				: undefined;
		},
		/** The digest of the checks (`context_version.verify_checks_digest`); undefined without any. */
		digest: (): string | undefined => checks?.digest,
		/** The checks read the environment's own verdict (the module `obs/success_query`). */
		readsVerdict: () => checks !== undefined && anyReadsVerdict(checks),
		/** The result's verifier fields (none without the flags). */
		result: () => ({
			...(on() ? finishFields(state) : {}),
			...(subgoals() ? { verifier_subgoals: { ...counts } } : {}),
		}),
	};
}

/** The JSON object of a result's text, if one of its parts is one. */
function jsonOf(content: readonly (TextContent | ImageContent)[]): Record<string, unknown> | undefined {
	for (const c of content) {
		if (c.type !== "text" || !c.text.trimStart().startsWith("{")) continue;
		try {
			return JSON.parse(c.text) as Record<string, unknown>;
		} catch {}
	}
	return undefined;
}

// ---------------------------------------------------------------------------
// units mode (--units-verify)

/**
 * The retreat before the check lifts each open gripper this far with MV_UP (Show-Harness judges a "fresh, retreated
 * observation": RETREAT stages lift after RELEASE and finished arms go home, so the gripper no longer occludes the
 * drop point). A closed gripper is left in place.
 */
const RETREAT_M = 0.1;
/** Success claims refused for a still-closed gripper per episode (then the check runs anyway). */
const MAX_HOLD_REFUSALS = 2;

/** The verifier's part of the units state; ../modes/units/index.ts owns it (reset, `units_state`), this module updates it in place. */
export type VerifierState = FinishState & {
	/** The latest refusal's reason (shown until a new plan). */
	verdict: string;
	/** Success claims refused for holding. */
	holdRefusals: number;
	/** The latest camera images a robot tool returned (the verifier's view). */
	images: ImageContent[];
};

export const verifierState = (): VerifierState => ({ ...fresh(), verdict: "", holdRefusals: 0, images: [] });

export type VerifierDeps = {
	pi: ExtensionAPI;
	/** Updated in place. */
	check: VerifierState;
	/**
	 * The session's arm names ([] on one arm), read at each finish check: a robot may know them only once a
	 * session starts.
	 */
	arms: () => readonly string[];
	/** The robot configuration has a wrist view (the images the verifier judges). */
	wrist: () => boolean;
	/** Units mode is on (--units). */
	active: () => boolean;
	/** --units-verify resolved for this robot. */
	verifying: () => boolean;
	/** The task text. */
	instruction: () => string;
	/** Whether the arm's gripper was commanded closed ("" = the single arm). */
	isClosed: (arm: string) => boolean | undefined;
	/**
	 * Whether that state is known: false once a tool of the robot's own moved it after the arm's last GRASP or
	 * RELEASE through `act` (the robot's gripper tools do not pass here). Default: known.
	 */
	known?: (arm: string) => boolean;
	/**
	 * The robot's gates for the lift, asked before each arm's: why it must not run (the robot is not up, the
	 * operator declined or aborted, someone else holds the robot), else undefined. Default: none.
	 */
	gate?: (lift: Record<string, unknown>, ctx: ExtensionContext) => Promise<string | undefined> | string | undefined;
	/**
	 * The plan has a PLACE, RELEASE or RETREAT stage of this arm, or of no named arm: a placement for the arm
	 * ("" = the single arm).
	 */
	placement: (arm: string) => boolean;
	/** The MV_UP step of the retreat lift, m. */
	liftStep: () => number;
	/** `act` with its state entry. */
	act: (
		params: { unit: string; n?: number; arm?: string; retreat?: boolean },
		signal: AbortSignal | undefined,
	) => Promise<Result>;
	/** A NOT complete verdict: drop the plan, the move history and the recovery note. */
	replan: () => void;
	/** The plan plugin is on (the refusal asks for new stages). */
	planning: () => boolean;
	/** Whether the robot lifts its grippers before the check (false: a robot with its own vocabulary). */
	retreats?: () => boolean;
	/** Append the `units_state` entry when it changed. */
	save: () => void;
};

/** Register the units' handlers: the latest camera images (`tool_result`) and the finish check (`tool_call`). */
export function registerVerifier(d: VerifierDeps) {
	const { pi, check } = d;

	// The verifier judges the latest camera images: the newest robot tool result that carries any
	// (`point`'s marked image is not a camera view).
	pi.on("tool_result", (event) => {
		if (!d.active() || event.toolName === "point" || !Array.isArray(event.content)) return undefined;
		const shown = images(event);
		if (shown.length) check.images = shown;
		return undefined;
	});

	/**
	 * Lift every open gripper RETREAT_M with MV_UP through `act` (the robot's apply path and limits),
	 * one arm after the other; the last result's images become the verifier's view. A refused or
	 * blocked lift is recorded and the check runs on the images at hand. A lift is a motion like any `act`: the
	 * robot's gates are asked first (`gate`), and an arm whose gripper state is not known is not lifted.
	 */
	async function retreat(ctx: ExtensionContext, armNames: readonly string[]) {
		const signal = ctx.signal;
		const log: Record<string, unknown>[] = [];
		if (d.retreats?.() === false) return [{ skipped: "the robot's own vocabulary: no gripper to lift" }];
		for (const arm of armNames.length ? armNames : [undefined]) {
			const rec: Record<string, unknown> = arm ? { arm } : {};
			log.push(rec);
			if (d.known?.(arm ?? "") === false) {
				rec.skipped = "gripper state unknown after the robot's own tools: not lifted";
				continue;
			}
			if (d.isClosed(arm ?? "")) {
				rec.skipped = "gripper closed: a held object stays where it is";
				continue;
			}
			const step = d.liftStep();
			const n = Math.min(MAX_REPEAT, Math.ceil(RETREAT_M / step - 1e-9));
			try {
				const why = await d.gate?.({ unit: "MV_UP", n, ...(arm ? { arm } : {}) }, ctx);
				if (why !== undefined) {
					rec.refused = why;
					continue;
				}
				const r = await d.act({ unit: "MV_UP", n, retreat: true, ...(arm ? { arm } : {}) }, signal);
				const shown = r.content.filter((c): c is ImageContent => c.type === "image");
				const said = r.content
					.filter((c) => c.type === "text")
					.map((c) => (c as { text: string }).text)
					.join("\n");
				// Without new images the robot did not move (it refused the lift).
				if (shown.length) {
					check.images = shown;
					// The lift is the check's own act, no call of the session: its pictures are in no message.
					for (const c of shown) origin.set(c, { retreat: arm ?? "arm" });
					rec.ran = said.split("\n")[0];
					programs.get(pi)?.moved();
				} else rec.refused = said.split("\n").at(-1);
			} catch (err) {
				rec.refused = err instanceof Error ? err.message : String(err);
			}
		}
		return log;
	}

	// The final task check (core/runners/dual.py _completion_outcome): a success claim is judged once
	// more from the images; NOT complete refuses `finish` (with the reason) while the replan budget lasts.
	gateFinish({
		pi,
		on: () => d.active() && d.verifying(),
		state: () => check,
		entry: UNITS_VERIFY_ENTRY,
		async before(status, ctx) {
			// One reading of the arms for the whole check: the holding test, the lifts and the prompt agree.
			const armNames = d.arms();
			// Stage discipline (Show-Harness subgoal): a placement is done only after PLACE -> RELEASE ->
			// RETREAT, so a success claim while the arm that places still holds is refused (not the verifier's
			// replan). An arm may hold when every placement stage names another arm: a hand-over's receiver does.
			const holding = (armNames.length ? armNames : [""]).filter(
				(a) => d.isClosed(a) && d.known?.(a) !== false && d.placement(a),
			);
			if (holding.length && check.holdRefusals < MAX_HOLD_REFUSALS) {
				check.holdRefusals++;
				pi.appendEntry(UNITS_VERIFY_ENTRY, {
					status,
					replans: check.refusals,
					holding: holding.map((a) => a || "arm"),
					refused: "holding",
				});
				d.save();
				const which = armNames.length ? ` (${holding.join(", ")} arm)` : "";
				return {
					block: `finish refused: the gripper${which} is still closed on the object. A placement is complete only after PLACE -> RELEASE -> RETREAT: \`act\` RELEASE, then MV_UP to lift clear, then call \`finish\` again. (This is not the verifier's check.)`,
				};
			}
			const fields: Record<string, unknown> = { status, replans: check.refusals };
			fields.retreat = await retreat(ctx, armNames);
			return { fields, arms: armNames };
		},
		prompt: (arms) => verifyPrompt(d.instruction(), arms, check.images.length, d.wrist()),
		views: () => check.images,
		none: "no camera images yet",
		refused: (why) => why !== undefined,
		unavailable: (error) =>
			`finish refused: the verifier is unavailable (${error}), so the task could not be checked. Call \`finish\` again to retry the check. (This is not the verifier's NOT complete verdict.)`,
		incomplete(reason) {
			check.verdict = reason;
			// Replan from the live scene: the old plan and move history no longer apply.
			d.replan();
			const left = refusalBudget(pi) - check.refusals;
			const more =
				refusalBudget(pi) === 1
					? "This is the only refusal."
					: left > 0
						? `The verifier may refuse ${left} more time${left === 1 ? "" : "s"}.`
						: "This was the last refusal.";
			return `finish refused: the verifier judged the task NOT complete (${reason}). Replan the remaining work from the live images${d.planning() ? " (send new stages with `plan`)" : ""} and continue with \`act\`; call \`finish\` again once the task is visibly complete. ${more}`;
		},
		save: d.save,
	});
}
