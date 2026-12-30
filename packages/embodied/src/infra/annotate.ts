/**
 * `infra/annotate`: recorded episodes as language-labelled segments, one `annotations` record (./records.ts).
 *
 * The labels are the planner's own: a planner that drives a robot through tools says what it is about to do and then
 * calls a tool, so its session already holds a subtask segmentation with a sentence for each part. This pipeline
 * reads it out. A segment is one call of a tool that acts on the robot (every tool but the ones that only read,
 * ../planner/closed-loop.ts NON_MOTION, and the ones outside the robot, OUTSIDE: the finish, the audit, pi's file
 * tools on the memory library, and the write to a user's preference file), with
 *
 *   label         the sentence the planner wrote in the turn of the call (LABEL_CHARS at most; null when it wrote none)
 *   tool, arguments
 *   outcome       "ok", or "error" when the tool's result was one
 *   step_start, step_end   the environment's step counter before and after, for robots whose results carry one
 *   observations  how many reading calls came between the previous segment and this one
 *
 * and the episode carries its robot, task, the instruction where a result gave one, and what the run's result said
 * (success, the planner's claim, the environment's steps). Nothing here is judged or rewritten: this is the provider
 * `planner`; ./subtasks.ts has the ones that cut an episode into subtasks, by rules and by a model.
 */

import { existsSync, readFileSync, statSync } from "node:fs";
import { basename, join, resolve } from "node:path";
import { parseSessionEntries, type SessionEntry } from "@earendil-works/pi-coding-agent";
import { NON_MOTION } from "../planner/closed-loop.ts";
import { RESULT_ENTRY, TASK_ENTRY } from "../robot.ts";
import { resultSuccess, statusSuccess } from "./admit.ts";
import { readResults } from "./eval-report.ts";
import { type Artifact, makeArtifact } from "./records.ts";
import { sessionFiles } from "./session-files.ts";

/** A label is kept up to this many characters. */
export const LABEL_CHARS = 300;

export type Segment = {
	index: number;
	label: string | null;
	tool: string;
	arguments: unknown;
	outcome: "ok" | "error";
	step_start: number | null;
	step_end: number | null;
	observations: number;
};

export type EpisodeAnnotation = {
	/** The session file's name; with an eval dir, the cell's path under it. */
	id: string;
	robot: string | null;
	/** The `robot_task` entry's fields without the robot. */
	task: Record<string, unknown>;
	/** The task in words, where a tool result gave it (`task_language` or `instruction`). */
	instruction: string | null;
	success: boolean | null;
	claimed: string | null;
	env_steps: number | null;
	segments: Segment[];
};

export type Annotations = {
	episodes: EpisodeAnnotation[];
	totals: { episodes: number; segments: number; labelled: number; errors: number };
	/** The episodes left out and why (no session, not successful, no segment). */
	skipped: { id: string; why: string }[];
};

type Json = Record<string, unknown>;
const num = (v: unknown) => (typeof v === "number" && Number.isFinite(v) ? v : null);
const str = (v: unknown) => (typeof v === "string" && v.trim() !== "" ? v.trim() : null);
const custom = (entries: SessionEntry[], type: string): Json[] =>
	entries.flatMap((e) => (e.type === "custom" && e.customType === type ? [(e.data ?? {}) as Json] : []));

/**
 * The tools that are neither an act on the robot nor a reading of it: the ones that end or audit an episode, pi's
 * file tools, which a planner uses on its memory library, and remember_preference, which writes a user's file
 * (../capabilities/preferences.ts), ask_operator, which asks a person (../capabilities/ask-operator.ts), and recall, which searches the
 * run's libraries (../capabilities/recall.ts); and the skill library's load_skill, find_skills and save_skill
 * (../capabilities/skill-library.ts). From remember_preference on they are in NON_MOTION too, where it says that the call moves nothing; here it says that the call is no look at the
 * robot either, so a segment's `observations` does not count it.
 */
export const OUTSIDE: ReadonlySet<string> = new Set([
	"finish",
	"request_operator_verdict",
	"write_audit",
	"read",
	"grep",
	"find",
	"ls",
	"write",
	"edit",
	"remember_preference",
	"ask_operator",
	"recall",
	"load_skill",
	"find_skills",
	"save_skill",
]);
/** Whether a tool call acts on the robot: not one that only reads it, and not one outside it. */
export const acts = (tool: string) => !NON_MOTION.has(tool) && !OUTSIDE.has(tool);

/** One session's episode: its segments in order. `id` names it in the record. */
export function annotateEntries(entries: SessionEntry[], id: string): EpisodeAnnotation {
	const task = custom(entries, TASK_ENTRY).pop() ?? {};
	const result = custom(entries, RESULT_ENTRY).pop();
	const segments: Segment[] = [];
	const open = new Map<string, Segment>();
	let instruction: string | null = null;
	let step: number | null = null;
	let observations = 0;
	for (const e of entries) {
		if (e.type !== "message") continue;
		const m = e.message as unknown as Json;
		if (m.role === "assistant" && Array.isArray(m.content)) {
			const parts = m.content as Json[];
			const said = parts
				.filter((c) => c.type === "text" && typeof c.text === "string")
				.map((c) => (c.text as string).trim())
				.filter(Boolean)
				.join(" ");
			for (const c of parts) {
				if (c.type !== "toolCall" || typeof c.name !== "string") continue;
				if (!acts(c.name)) {
					if (!OUTSIDE.has(c.name)) observations++;
					continue;
				}
				const segment: Segment = {
					index: segments.length,
					label: said ? said.slice(0, LABEL_CHARS) : null,
					tool: c.name,
					arguments: c.arguments ?? {},
					// A call the session holds no result for did not come back: an error.
					outcome: "error",
					step_start: step,
					step_end: null,
					observations,
				};
				observations = 0;
				segments.push(segment);
				if (typeof c.id === "string") open.set(c.id, segment);
			}
		} else if (m.role === "toolResult") {
			const details = (m.details ?? {}) as Json;
			instruction ??= str(details.task_language) ?? str(details.instruction);
			const at = num(details.step);
			if (at !== null) step = at;
			const segment = typeof m.toolCallId === "string" ? open.get(m.toolCallId) : undefined;
			if (!segment) continue;
			open.delete(m.toolCallId as string);
			const inner = (details.result ?? {}) as Json;
			segment.outcome = m.isError === true || typeof inner.error === "string" ? "error" : "ok";
			segment.step_end = at;
		}
	}
	const { robot, ...rest } = task;
	return {
		id,
		robot: str(robot) ?? str(result?.robot),
		task: rest,
		instruction,
		success: typeof result?.success === "boolean" ? result.success : null,
		claimed: str(result?.claimed),
		env_steps: num(result?.env_steps),
		segments,
	};
}

/** A session file's episode. */
export const annotateSession = (path: string, id = basename(path)) =>
	annotateEntries(parseSessionEntries(readFileSync(path, "utf8")) as SessionEntry[], id);

/**
 * The annotations of sessions and eval dirs. A named `.jsonl` is read as one episode; of an eval dir, each cell's
 * last session. Only successful episodes are kept (the eval script's status for a cell, the session's own result for
 * a file) unless `includeFailures`; an episode with no segment is left out either way.
 */
export function annotate(inputs: string[], opts: { includeFailures?: boolean } = {}): Annotations {
	const episodes: EpisodeAnnotation[] = [];
	const skipped: Annotations["skipped"] = [];
	const take = (ep: EpisodeAnnotation, ok: boolean) => {
		if (!ok && !opts.includeFailures) skipped.push({ id: ep.id, why: "not successful" });
		else if (!ep.segments.length) skipped.push({ id: ep.id, why: "no segment" });
		else episodes.push(ep);
	};
	for (const input of inputs) {
		const path = resolve(input);
		if (!existsSync(path)) throw new Error(`${input}: no such file or eval dir`);
		if (!statSync(path).isDirectory()) {
			const ep = annotateSession(path);
			take(ep, resultSuccess({ success: ep.success }));
			continue;
		}
		for (const { id, result } of readResults(path)) {
			const sessions = sessionFiles(join(path, id));
			if (!sessions.length) {
				skipped.push({ id, why: "no session" });
				continue;
			}
			take(annotateSession(sessions[sessions.length - 1], id), statusSuccess(result.status));
		}
	}
	const all = episodes.flatMap((e) => e.segments);
	return {
		episodes,
		totals: {
			episodes: episodes.length,
			segments: all.length,
			labelled: all.filter((s) => s.label !== null).length,
			errors: all.filter((s) => s.outcome === "error").length,
		},
		skipped,
	};
}

/** The annotations as an `annotations` record of the pipeline `infra/annotate`; `parents` name what they label. */
export function annotationsRecord(
	inputs: string[],
	body: Annotations,
	opts: { includeFailures?: boolean; parents?: string[] } = {},
): Artifact<Annotations> {
	return makeArtifact("annotations", body, {
		pipeline: "infra/annotate",
		params: { provider: "planner", include_failures: opts.includeFailures === true, label_chars: LABEL_CHARS },
		run: inputs.map((i) => resolve(i)).join(":"),
		parents: opts.parents ?? [],
	});
}
