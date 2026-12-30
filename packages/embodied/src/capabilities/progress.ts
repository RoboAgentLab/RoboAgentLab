/**
 * Progress list (--progress, the registry's `mem/progress`): the planner keeps the task as a short list of subtasks
 * with a status each, and rewrites the whole list with `update_progress` as it goes. The list is the planner's own
 * note, not a controller: nothing is gated on it. Each call returns the list as text, so it stays in the planner's
 * history; the result entry records the final list and how often it was rewritten, which makes a failed episode
 * readable by subtask.
 *
 * With --verify-subgoals (../planner/verify.ts) an item newly marked done is checked first: one judged not complete is
 * kept as `doing`, and the reply says why.
 *
 * The list lives in the session (`robot_progress` entries), so a resumed session has it back.
 */

import type { ExtensionAPI, ExtensionContext } from "@earendil-works/pi-coding-agent";
import { Type } from "typebox";
import type { SubgoalVerdict } from "../planner/verify.ts";
import { StringEnum } from "../string-enum.ts";

export const PROGRESS_ENTRY = "robot_progress";
export const PROGRESS_TOOL = "update_progress";
export const STATUSES = ["pending", "doing", "done", "failed"] as const;
export const MAX_SUBTASKS = 20;
export const MAX_TEXT = 200;

export type Subtask = { text: string; status: (typeof STATUSES)[number] };

const MARK: Record<Subtask["status"], string> = { pending: "[ ]", doing: "[>]", done: "[x]", failed: "[!]" };

/** The list as the planner reads it back. */
export function render(subtasks: readonly Subtask[]): string {
	const done = subtasks.filter((s) => s.status === "done").length;
	return [
		`Progress ${done}/${subtasks.length} done:`,
		...subtasks.map((s, i) => `${MARK[s.status]} ${i + 1}. ${s.text}`),
	].join("\n");
}

/** Why a list is refused, else the list with its texts trimmed. */
export function checked(subtasks: readonly Subtask[]): { error: string } | { subtasks: Subtask[] } {
	if (!subtasks.length) return { error: "subtasks must not be empty" };
	if (subtasks.length > MAX_SUBTASKS) return { error: `at most ${MAX_SUBTASKS} subtasks; merge the small ones` };
	const out: Subtask[] = [];
	for (const [i, s] of subtasks.entries()) {
		const t = typeof s.text === "string" ? s.text.trim().replace(/\s+/g, " ") : "";
		if (!t) return { error: `subtask ${i + 1}: text must be non-empty` };
		if (t.length > MAX_TEXT) return { error: `subtask ${i + 1}: text is over ${MAX_TEXT} characters` };
		if (!(STATUSES as readonly string[]).includes(s.status))
			return { error: `subtask ${i + 1}: status must be one of ${STATUSES.join(", ")}` };
		out.push({ text: t, status: s.status });
	}
	return { subtasks: out };
}

/** The list and the number of rewrites a branch's `robot_progress` entries leave. */
export function replay(entries: readonly { type: string; customType?: string; data?: unknown }[]) {
	let subtasks: Subtask[] = [];
	let updates = 0;
	for (const e of entries) {
		if (e.type !== "custom" || e.customType !== PROGRESS_ENTRY) continue;
		subtasks = (e.data as { subtasks: Subtask[] }).subtasks;
		updates++;
	}
	return { subtasks, updates };
}

/** The check of an item newly marked done (--verify-subgoals, ../planner/verify.ts). */
export type ItemCheck = (
	text: string,
	ctx: ExtensionContext,
	signal: AbortSignal | undefined,
) => Promise<SubgoalVerdict>;

/** `check`: read at each update; undefined while items are not checked. */
export function progress(pi: ExtensionAPI, check: () => ItemCheck | undefined = () => undefined) {
	pi.registerFlag("progress", {
		type: "boolean",
		default: false,
		description: `Add ${PROGRESS_TOOL}: the planner keeps a subtask list with a status each; the result records it`,
	});
	const on = () => pi.getFlag("progress") === true;
	let state: { subtasks: Subtask[]; updates: number } = { subtasks: [], updates: 0 };
	let registered = false;

	function register() {
		if (registered) return;
		registered = true;
		pi.registerTool({
			name: PROGRESS_TOOL,
			label: PROGRESS_TOOL,
			description:
				"Keep the task as a short list of subtasks. Send the whole list every time: first when you have looked at the scene, then whenever a subtask starts, is done (only after you have checked it in an observation), or failed. It moves nothing and replaces the earlier list." +
				(check()
					? " An item you newly mark done is checked against the camera views; one judged not complete stays doing."
					: ""),
			parameters: Type.Object({
				subtasks: Type.Array(
					Type.Object({
						text: Type.String({ description: "One subtask, e.g. 'put the red mug on the plate'" }),
						status: StringEnum(STATUSES, { description: "pending, doing, done (checked), or failed" }),
					}),
					{ description: `The whole list, in order (at most ${MAX_SUBTASKS})` },
				),
			}),
			executionMode: "sequential",
			async execute(_id, p, signal, _onUpdate, ctx) {
				const r = checked(p.subtasks as Subtask[]);
				const reply = (text: string, details: Record<string, unknown>) => ({
					content: [{ type: "text" as const, text }],
					details,
				});
				if ("error" in r) return reply(JSON.stringify(r), r);
				const judge = check();
				const notes: string[] = [];
				if (judge) {
					const before = new Set(state.subtasks.filter((s) => s.status === "done").map((s) => s.text));
					for (const [i, s] of r.subtasks.entries()) {
						if (s.status !== "done" || before.has(s.text)) continue;
						const v = await judge(s.text, ctx, signal);
						if (v.refused) s.status = "doing";
						notes.push(`${v.refused ? "Not marked done" : "Marked done"}: ${i + 1}. ${v.says}`);
					}
				}
				pi.appendEntry(PROGRESS_ENTRY, { subtasks: r.subtasks });
				state = { subtasks: r.subtasks, updates: state.updates + 1 };
				return reply([render(r.subtasks), ...notes].join("\n"), { subtasks: r.subtasks });
			},
		});
	}

	pi.on("session_start", (_event, ctx: ExtensionContext) => {
		state = on() ? replay(ctx.sessionManager.getBranch()) : { subtasks: [], updates: 0 };
	});

	return {
		on,
		/** The tool to activate (none without --progress); registered at the first start that has it on. */
		tools(): string[] {
			if (!on()) return [];
			register();
			return [PROGRESS_TOOL];
		},
		/** The result's fields: the final list and how often it was rewritten (none without --progress). */
		result: () =>
			on()
				? {
						progress: {
							subtasks: state.subtasks,
							done: state.subtasks.filter((s) => s.status === "done").length,
							updates: state.updates,
						},
					}
				: {},
	};
}
