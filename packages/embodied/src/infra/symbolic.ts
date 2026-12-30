/**
 * `act/symbolic` over `exec/pddl` on a symbolic world (`env/mock`): a writer (a planner model, or a folder of replies
 * standing in for one) turns an instruction into PDDL, a goal over the world's objects or a whole problem; the planning
 * job (`python -m pi_embodied_services.symbolic.plan`) plans it with the built-in planner, or with a Fast Downward the operator installed, and runs the plan on the world,
 * every precondition checked against the true state; the world's own goal, which the writer never sees, judges the end
 * state (LLM+P's split: the model translates, a planner plans). When the planner cannot read the PDDL, finds no plan, or
 * the plan fails on the world, the reason goes back to the writer for another attempt; whether the world's goal was met
 * never does. This module holds the prompts, the reply's parsing, the reason an attempt failed, and the text summary.
 */

export const PDDL_BYTES = 64 * 1024;
export const WRITES = ["goal", "problem"] as const;
export type Write = (typeof WRITES)[number];
/** The built-in planner's searches and Fast Downward's (the services' symbolic/fast_downward.py), each default first. */
export const SEARCHES = ["gbfs", "bfs"];
export const FAST_DOWNWARD_SEARCHES = ["lama-first", "lama", "seq-opt-lmcut", "astar-lmcut", "astar-blind"];

/** Which planner planned; a Fast Downward by the version it says it is, null when it does not say. */
export type Planner = { name: "built-in" } | { name: "fast-downward"; version: string | null };

/** What `plan --describe` prints: what the writer is shown. The world's goal is not in it. */
export type WorldDescription = {
	world: string;
	dir: string;
	domain_name: string;
	domain: string;
	objects: Record<string, string>;
	facts: string[];
	task: string | null;
};

/** A planning job's `plan.json`, as the job writes it. */
export type PlanResult = {
	world: string;
	mode: Write;
	search: string;
	planner: Planner;
	status: "solved" | "unsolvable" | "limit" | "invalid";
	error: string | null;
	plan: string[];
	expanded: number;
	seconds: number;
	domain_sha256: string;
	given_sha256: string;
	problem_sha256: string | null;
	world_run: {
		executed: number;
		failed_at: number | null;
		step: string | null;
		reason: string | null;
		goal_met: boolean;
		final_facts: string[];
	} | null;
};

export const SYSTEM_PROMPT =
	"You translate a robot's instruction into PDDL for a classical planner. You do not plan: the planner finds the actions. " +
	"Use only the domain's predicates and the listed objects, and answer with one ```pddl block.";

export function symbolicPrompt(world: WorldDescription, task: string, write: Write): string {
	const objects = Object.entries(world.objects)
		.map(([o, t]) => `${o} - ${t}`)
		.join("\n");
	const ask =
		write === "goal"
			? "Write the goal that the instruction asks for, as one (:goal ...) form: a conjunction of atoms and (not ...) atoms over the objects above. The planner starts from the facts above."
			: `Write the whole problem: (define (problem <name>) (:domain ${world.domain_name}) (:objects ...) (:init ...) (:goal ...)), with the objects (each with its type, as listed above), the facts that hold now, and the goal the instruction asks for.`;
	return [
		"## Domain",
		"```pddl",
		world.domain.trim(),
		"```",
		"",
		"## Objects",
		objects,
		"",
		"## Facts that hold now",
		world.facts.join("\n") || "(none)",
		"",
		"## Instruction",
		task,
		"",
		ask,
		"Supported: :strips, :typing, :negative-preconditions, :equality; no or, forall, exists, when or numbers.",
	].join("\n");
}

export function revisionPrompt(first: string, previous: string, reason: string): string {
	return `${first}\n\n## Your previous answer\n\`\`\`pddl\n${previous.trim()}\n\`\`\`\n\nThe planner answered: ${reason}\nWrite the whole block again, corrected.`;
}

/** The reply's last ```pddl block (or last fenced block of any language when none is marked pddl). */
export function extractPddl(reply: string): { pddl: string } | { error: string } {
	const blocks = [...reply.matchAll(/```([\w-]*)[^\n]*\n([\s\S]*?)```/g)];
	if (!blocks.length) return { error: "the reply has no ```pddl block" };
	const marked = blocks.filter((b) => b[1].toLowerCase() === "pddl");
	const text = (marked.length ? marked : blocks).at(-1)?.[2].trim() ?? "";
	if (!text) return { error: "the reply's ```pddl block is empty" };
	if (Buffer.byteLength(text) > PDDL_BYTES)
		return { error: `the reply's pddl block is longer than ${PDDL_BYTES} bytes` };
	return { pddl: text };
}

/**
 * Why an attempt has to be written again, in a sentence for the writer, or null when its plan ran through on the world.
 * Whether the world's goal was met is deliberately not a reason: the writer never learns the operator's goal.
 */
export function attemptReason(r: PlanResult): string | null {
	if (r.status === "invalid") return `it could not read the PDDL: ${r.error}`;
	if (r.status !== "solved") return `${r.error}.`;
	const w = r.world_run;
	if (w && w.failed_at !== null) {
		return `it found the plan ${r.plan.join(" ")}, but step ${w.failed_at + 1}, ${w.step}, failed in the world: ${w.reason}.`;
	}
	return null;
}

export type Attempt = {
	index: number;
	status: "refused" | "invalid" | "unsolvable" | "limit" | "failed_in_world" | "ran";
	error: string | null;
	plan_length: number | null;
	expanded: number | null;
	goal_met: boolean | null;
};

export type SymbolicAccount = {
	world: string;
	task: string;
	write: Write;
	search: string;
	writer: { kind: "model"; model: string } | { kind: "files"; dir: string };
	attempts: Attempt[];
	/** The attempt whose plan ran through on the world, or null. */
	ran: number | null;
	/** The planner that attempt's plan is from; null when none ran. */
	planner: Planner | null;
	plan: string[] | null;
	/** The world's goal on the state that plan left; null when no plan ran. */
	goal_met: boolean | null;
};

export function attemptOf(index: number, r: PlanResult): Attempt {
	const reason = attemptReason(r);
	const failed = r.status === "solved" && reason !== null;
	return {
		index,
		status: failed ? "failed_in_world" : r.status === "solved" ? "ran" : r.status,
		error: reason,
		plan_length: r.status === "solved" ? r.plan.length : null,
		expanded: r.status === "invalid" ? null : r.expanded,
		goal_met: r.status === "solved" && !failed ? (r.world_run?.goal_met ?? null) : null,
	};
}

export function symbolicText(a: SymbolicAccount): string {
	const lines = a.attempts.map(
		(t) =>
			`attempt ${t.index}: ${t.status}${t.plan_length !== null ? `, ${t.plan_length} steps` : ""}${t.goal_met !== null ? `, world goal ${t.goal_met ? "met" : "not met"}` : ""}${t.error ? ` (${t.error})` : ""}`,
	);
	lines.push(
		a.ran === null
			? `no plan ran on ${a.world}`
			: `${a.world}: the plan of attempt ${a.ran} (${a.plan?.length} steps) ${a.goal_met ? "met" : "did not meet"} the world's goal`,
	);
	return lines.join("\n");
}
