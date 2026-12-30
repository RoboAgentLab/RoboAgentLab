/**
 * `infra/diagnose`: an eval dir's episodes that did not succeed, each with the cause its own records show, as one
 * `diagnosis` record (./records.ts) whose parent is the dir's `eval_report`.
 *
 * This is the part of a diagnosis that needs no judgement: it reads what the run wrote and sorts by it. The cause of
 * a failed episode is the first of these that its result.json shows:
 *
 *   false_success     the planner finished with success and the environment's check said no
 *   no_action         nothing was executed in the environment (0 steps)
 *   budget_exhausted  the planner's budget (tool calls or tokens) ran out
 *   turn_limit        the turns ran out before a finish
 *   declared_failure  the planner finished with failure
 *   no_verdict        the run ended without a finish
 *
 * An episode that was not scored (env_error, planner_error, timeout, missing, ...) has its status as its cause.
 *
 * Signals are added beside the cause and do not change it: `at_turn_limit` (the turns ran out, whatever the planner
 * then said; from the result alone), and from the episode's session file (the one pi wrote in the cell,
 * ./session-files.ts) `repeated_call` (the same call with the same arguments at least REPEATS times in a row) and
 * `tool_errors` (at least half of at least MIN_RESULTS tool results were errors).
 *
 * Why the planner did what it did is not in here. With --locate, --model or --replies a diagnosis also has `origins`
 * (./failure-origin.ts): the call each failure began at and the part responsible, by rule and then by a model's reading of
 * the calls and pictures. A record without them is what it always was.
 */

import { existsSync, readFileSync, statSync } from "node:fs";
import { join, resolve } from "node:path";
import { readResults } from "./eval-report.ts";
import type { Origins } from "./failure-origin.ts";
import { type Artifact, canonical, makeArtifact } from "./records.ts";
import { sessionFiles } from "./session-files.ts";

export const CAUSES = [
	"false_success",
	"no_action",
	"budget_exhausted",
	"turn_limit",
	"declared_failure",
	"no_verdict",
] as const;
export type Cause = (typeof CAUSES)[number];
export const SIGNALS = ["at_turn_limit", "repeated_call", "tool_errors"] as const;
export type Signal = (typeof SIGNALS)[number];
/** The same call this many times in a row is a repeated call. */
export const REPEATS = 3;
/** Fewer tool results than this say nothing of an error rate. */
export const MIN_RESULTS = 4;
/** The planner's own summary is kept up to this many characters. */
export const SUMMARY_CHARS = 300;

export type SessionEvidence = {
	tool_results: number;
	tool_errors: number;
	/** The longest run of one call with the same arguments, and its tool. */
	longest_repeat: { tool: string; times: number } | null;
	/** The last tool called. */
	last_tool: string | null;
};

export type Diagnosed = {
	/** The cell's directory under the eval dir. */
	id: string;
	status: string;
	/** One of CAUSES for a failed episode; the status itself for one that was not scored. */
	cause: string;
	signals: Signal[];
	evidence: {
		claimed: string | null;
		env_steps: number | null;
		turns: number | null;
		max_turns: number | null;
		tool_calls: number | null;
		budget: string | null;
		summary: string | null;
		session: SessionEvidence | null;
	};
};

export type Diagnosis = {
	/** The episodes of the eval dir, and how many of them did not succeed. */
	episodes: number;
	not_succeeded: number;
	/** How many episodes each cause and each signal has, most first. */
	causes: Record<string, number>;
	signals: Record<string, number>;
	diagnosed: Diagnosed[];
	/** Where the failures began and whose they are; absent unless asked for (./failure-origin.ts). */
	origins?: Origins;
};

const num = (v: unknown) => (typeof v === "number" && Number.isFinite(v) ? v : null);
const str = (v: unknown) => (typeof v === "string" && v !== "" ? v : null);

/** The cause a failed episode's result shows (see the module doc); the order of the rules is the order of CAUSES. */
export function causeOf(r: Record<string, unknown>): Cause {
	const claimed = str(r.claimed);
	const turns = num(r.turns);
	const most = num(r.max_turns);
	if (claimed === "success") return "false_success";
	if (num(r.env_steps) === 0) return "no_action";
	if (
		r.planner_budget_exhausted !== null &&
		r.planner_budget_exhausted !== undefined &&
		r.planner_budget_exhausted !== false
	)
		return "budget_exhausted";
	if (claimed === null && turns !== null && most !== null && most > 0 && turns >= most) return "turn_limit";
	if (claimed === "failure") return "declared_failure";
	return "no_verdict";
}

type Message = {
	role?: unknown;
	content?: unknown;
	toolName?: unknown;
	isError?: unknown;
};

/** What a session file shows of its tool calls; lines that are not messages, or not JSON, are passed over. */
export function sessionEvidence(path: string): SessionEvidence {
	let results = 0;
	let errors = 0;
	let last: string | null = null;
	let run: { key: string; tool: string; times: number } | null = null;
	let longest: { tool: string; times: number } | null = null;
	for (const line of readFileSync(path, "utf8").split("\n")) {
		if (!line.trim()) continue;
		let m: Message | undefined;
		try {
			m = (JSON.parse(line) as { message?: Message } | null)?.message;
		} catch {
			continue;
		}
		if (!m) continue;
		if (m.role === "toolResult") {
			results++;
			if (m.isError === true) errors++;
		} else if (m.role === "assistant" && Array.isArray(m.content)) {
			for (const c of m.content as { type?: unknown; name?: unknown; arguments?: unknown }[]) {
				if (c?.type !== "toolCall" || typeof c.name !== "string") continue;
				last = c.name;
				let key: string;
				try {
					key = `${c.name} ${canonical(c.arguments ?? null)}`;
				} catch {
					key = `${c.name} ?`;
				}
				const times: number = run !== null && run.key === key ? run.times + 1 : 1;
				run = { key, tool: c.name, times };
				if (!longest || run.times > longest.times) longest = { tool: run.tool, times: run.times };
			}
		}
	}
	return { tool_results: results, tool_errors: errors, longest_repeat: longest, last_tool: last };
}

/** The signals a result and its session's evidence show. */
export function signalsOf(r: Record<string, unknown>, s: SessionEvidence | null): Signal[] {
	const out: Signal[] = [];
	const turns = num(r.turns);
	const most = num(r.max_turns);
	if (turns !== null && most !== null && most > 0 && turns >= most) out.push("at_turn_limit");
	if (!s) return out;
	if (s.longest_repeat && s.longest_repeat.times >= REPEATS) out.push("repeated_call");
	if (s.tool_results >= MIN_RESULTS && s.tool_errors * 2 >= s.tool_results) out.push("tool_errors");
	return out;
}

const counted = (names: string[]) => {
	const n: Record<string, number> = {};
	for (const x of names) n[x] = (n[x] ?? 0) + 1;
	return Object.fromEntries(Object.entries(n).sort((a, b) => b[1] - a[1] || (a[0] < b[0] ? -1 : 1)));
};

/** The diagnosis of an eval dir: every episode whose status is not success. */
export function diagnose(out: string): Diagnosis {
	const cells = readResults(out);
	const diagnosed: Diagnosed[] = [];
	for (const { id, result: r } of cells) {
		const status = str(r.status) ?? "missing";
		if (status === "success") continue;
		const dir = join(resolve(out), id);
		// The episode's session is the last one pi wrote in the cell (a resumed cell has more than one).
		const sessions = existsSync(dir) && statSync(dir).isDirectory() ? sessionFiles(dir) : [];
		const session = sessions.length ? sessionEvidence(sessions[sessions.length - 1]) : null;
		const budget = r.planner_budget_exhausted;
		const summary = str(r.summary);
		diagnosed.push({
			id,
			status,
			cause: status === "failure" ? causeOf(r) : status,
			signals: signalsOf(r, session),
			evidence: {
				claimed: str(r.claimed),
				env_steps: num(r.env_steps),
				turns: num(r.turns),
				max_turns: num(r.max_turns),
				tool_calls: num(r.tool_calls),
				budget: budget === null || budget === undefined || budget === false ? null : String(budget),
				summary: summary === null ? null : summary.slice(0, SUMMARY_CHARS),
				session,
			},
		});
	}
	return {
		episodes: cells.length,
		not_succeeded: diagnosed.length,
		causes: counted(diagnosed.map((d) => d.cause)),
		signals: counted(diagnosed.flatMap((d) => d.signals)),
		diagnosed,
	};
}

/** The diagnosis as a `diagnosis` record of the pipeline `infra/diagnose`; `parents` name the eval_report it reads. */
export function diagnosisRecord(
	out: string,
	body: Diagnosis,
	parents: string[] = [],
	/** How the origins were made (the reader's model, its pictures and tries, the taxonomy's digest). */
	origins?: Record<string, unknown>,
): Artifact<Diagnosis> {
	return makeArtifact("diagnosis", body, {
		pipeline: "infra/diagnose",
		params: { repeats: REPEATS, min_results: MIN_RESULTS, ...(origins ? { origins } : {}) },
		run: resolve(out),
		parents,
	});
}

/** The diagnosis in a few lines, for a terminal. */
export function diagnosisText(d: Diagnosis): string {
	const lines = [`${d.not_succeeded} of ${d.episodes} episodes did not succeed`];
	for (const [cause, n] of Object.entries(d.causes)) {
		const ids = d.diagnosed.filter((x) => x.cause === cause).map((x) => x.id);
		lines.push(
			`  ${cause}: ${n} (${ids.slice(0, 5).join(", ")}${ids.length > 5 ? `, and ${ids.length - 5} more` : ""})`,
		);
	}
	for (const [signal, n] of Object.entries(d.signals)) lines.push(`  signal ${signal}: ${n}`);
	return lines.join("\n");
}
