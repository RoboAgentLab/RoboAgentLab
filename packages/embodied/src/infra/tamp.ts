/**
 * `exec/tamp:bilevel` on a symbolic world that has a continuous state (`env/mock` with `state.json` and
 * `refiners.py`): the task level is the built-in PDDL planner of ./symbolic.ts (`exec/pddl`), the motion level
 * refines each step of its plan (a skeleton) with the world's refiners, which draw the step's continuous parameters
 * and say whether its geometry holds; a step no sample gets past is forbidden to the planner from that symbolic
 * state, and the planner is asked for another skeleton. The job is `python -m pi_embodied_services.symbolic.tamp`; it
 * runs on a CPU and asks no model. The goal it plans is the world's own, or one a writer wrote as in ./symbolic.ts
 * (`act/symbolic`); a writer whose goal could not be planned or refined is told why in the sentence form
 * `revisionPrompt` takes, and never whether the world's goal was met.
 *
 * This module holds the launcher's options, the job's result, the reason an attempt failed, the modules a run records
 * and the text summary.
 */

/** One skeleton of a job: the planner's plan and how far its refinement came. */
export type Skeleton = {
	index: number;
	plan: string[];
	expanded: number;
	status: "refined" | "failed";
	samples: number;
	backtracks: number;
	/** Per step: the samples drawn over every visit, and why draws failed (reason to count). */
	steps: { index: number; step: string; samples: number; failures: Record<string, number> }[];
	/**
	 * The step no sample got past, its text and why; null on a refined skeleton, and on one whose refinement was
	 * stopped before any step ran out of draws.
	 */
	stuck_at: number | null;
	step: string | null;
	reason: string | null;
	/** What ended the refinement early: the cap on a skeleton's samples, in words, or "time"; else null. */
	stopped: string | null;
	/** What the planner was forbidden after this skeleton: the step, from the state with these facts. */
	forbidden: { step: string; facts: string[] } | null;
};

export type Budgets = {
	samples: number;
	max_samples: number;
	skeletons: number;
	timeout: number;
	search: string;
	max_nodes: number;
};

/** The job's `refined.json`, as the job writes it. */
export type RefinedResult = {
	world: string;
	goal: "given" | "world";
	seed: number;
	budgets: Budgets;
	status: "solved" | "unsolvable" | "infeasible" | "limit" | "invalid";
	error: string | null;
	skeletons: Skeleton[];
	plan: { step: string; params: Record<string, unknown> }[];
	samples: number;
	expanded: number;
	goal_met: boolean | null;
	violations: string[] | null;
	final_facts: string[] | null;
	final_state: unknown;
	seconds: number;
	sha256: Record<"domain.pddl" | "world.pddl" | "state.json" | "refiners.py", string> & {
		given: string | null;
		problem: string | null;
	};
};

const WHOLE = /^\d+$/;
/** The launcher's flags that only `--tamp` reads, and the job's flag each becomes. */
export const TAMP_FLAGS = ["seed", "samples", "max-samples", "skeletons", "trust-refiners"] as const;

/**
 * The job's arguments for the launcher's flags, or why they cannot be given. `--search` is `bfs` unless named: the
 * shortest skeleton is refined first.
 */
export function tampJobArgs(v: Record<string, string | boolean | undefined>): { args: string[] } | { error: string } {
	const args: string[] = [];
	for (const [name, min] of [
		["seed", 0],
		["samples", 1],
		["max-samples", 1],
		["skeletons", 1],
		["max-nodes", 1],
	] as const) {
		const s = v[name];
		if (s === undefined) continue;
		if (typeof s !== "string" || !WHOLE.test(s) || Number(s) < min || !Number.isSafeInteger(Number(s)))
			return { error: `--${name} must be a whole number >= ${min}, not ${s}` };
		args.push(`--${name}`, s);
	}
	if (v.timeout !== undefined) {
		if (!(Number(v.timeout) > 0)) return { error: `--timeout must be > 0, not ${v.timeout}` };
		args.push("--timeout", String(v.timeout));
	}
	const search = v.search ?? "bfs";
	if (search !== "bfs" && search !== "gbfs") return { error: `--search must be gbfs or bfs, not ${search}` };
	args.push("--search", search);
	if (v.write !== undefined && v.write !== "goal")
		return { error: `--tamp plans a goal from the world's own state: --write ${v.write} is not for it` };
	if (v["trust-refiners"] !== undefined) {
		if (typeof v["trust-refiners"] !== "string" || !v["trust-refiners"].trim())
			return { error: "--trust-refiners names the world's folder" };
		args.push("--trust-refiners", v["trust-refiners"]);
	}
	return { args };
}

export type TampWriter = { kind: "model"; model: string } | { kind: "files"; dir: string } | { kind: "world" };

/**
 * The modules a run used. The world is loaded and checked before a run has a record, so it is always one. The planner
 * and the bilevel search are the job's, and `act/symbolic` is a goal the job planned from a writer's PDDL: a run whose
 * job never started (no reply to read, or none with PDDL in it) lists none of the three, and a run on the world's own
 * goal had no symbolic action written for it.
 */
export function tampModules(writer: TampWriter, jobRan: boolean): string[] {
	const out = ["env/mock"];
	if (jobRan) out.push("exec/pddl", "exec/tamp:bilevel");
	if (jobRan && writer.kind !== "world") out.push("act/symbolic");
	return out.sort();
}

/**
 * Why a goal has to be written again, in a sentence for the writer (`revisionPrompt` of ./symbolic.ts), or null when
 * a refined plan ran. The refiners' reasons are the world's, as a failed step's unmet preconditions are in
 * ./symbolic.ts, but only when the search itself gave up (`infeasible`). A job a budget ended (`limit`: the time, the
 * skeletons, a skeleton's samples or the planner's bounds) says so in its own error, which is passed on as
 * `attemptReason` passes the planner's: the world refused nothing there. Whether the world's goal was met is
 * deliberately not a reason: the writer never learns the operator's goal.
 */
export function tampReason(r: RefinedResult): string | null {
	if (r.status === "solved") return null;
	if (r.status === "invalid") return `it could not read the PDDL: ${r.error}`;
	if (r.status !== "infeasible") return `${r.error}.`;
	const last = r.skeletons.at(-1);
	if (!last || last.stuck_at === null) return `${r.error}.`;
	const n = r.skeletons.length;
	const found =
		n === 1
			? `it found the plan ${last.plan.join(" ")}, but`
			: `it found ${n} plans and none could be carried out in the world; the last was ${last.plan.join(" ")}, but`;
	return `${found} step ${last.stuck_at + 1}, ${last.step}, failed in the world: ${last.reason}.`;
}

export type TampAttempt = {
	index: number;
	status: "refused" | RefinedResult["status"];
	error: string | null;
	plan_length: number | null;
	expanded: number | null;
	samples: number | null;
	seconds: number | null;
	/** The SHA-256 of the goal as given and of the problem planned; null on the world's own goal or a refused reply. */
	given_sha256: string | null;
	problem_sha256: string | null;
	skeletons: Skeleton[];
	goal_met: boolean | null;
};

export function tampAttemptOf(index: number, r: RefinedResult): TampAttempt {
	return {
		index,
		status: r.status,
		error: tampReason(r),
		plan_length: r.status === "solved" ? r.plan.length : null,
		expanded: r.status === "invalid" ? null : r.expanded,
		samples: r.status === "invalid" ? null : r.samples,
		seconds: r.seconds,
		given_sha256: r.sha256.given,
		problem_sha256: r.sha256.problem,
		skeletons: r.skeletons,
		goal_met: r.status === "solved" ? r.goal_met : null,
	};
}

/** The launcher's `tamp.json`. */
export type TampAccount = {
	world: string;
	task: string | null;
	writer: TampWriter;
	seed: number | null;
	budgets: Budgets | null;
	attempts: TampAttempt[];
	/** The attempt whose refined plan ran, or null. */
	ran: number | null;
	/** That plan's steps with the continuous parameters the refiners drew. */
	plan: RefinedResult["plan"] | null;
	final_state: unknown;
	/** The world's goal on the facts of the state the plan left, and what the world's check finds wrong with it. */
	goal_met: boolean | null;
	violations: string[] | null;
	/** A refined plan ran, the world's goal holds on the state it left, and that state is a state of the world. */
	success: boolean;
	seconds: number;
	/** The world's files the job read, by SHA-256; null until a job ran. */
	sha256: Record<"domain.pddl" | "world.pddl" | "state.json" | "refiners.py", string> | null;
	/** What ran (`tampModules`): the world alone until a job ran. */
	composition: { modules: string[] };
};

export function newTampAccount(world: string, task: string | null, writer: TampWriter): TampAccount {
	return {
		world,
		task,
		writer,
		seed: null,
		budgets: null,
		attempts: [],
		ran: null,
		plan: null,
		final_state: null,
		goal_met: null,
		violations: null,
		success: false,
		seconds: 0,
		sha256: null,
		composition: { modules: tampModules(writer, false) },
	};
}

/** Adds a job's result to the account as attempt `index`; returns the reason to write again, or null when it ran. */
export function addTampResult(a: TampAccount, index: number, r: RefinedResult): string | null {
	const { given: _g, problem: _p, ...files } = r.sha256;
	a.seed = r.seed;
	a.budgets = r.budgets;
	a.sha256 = files;
	// A reply whose PDDL could not be read ends the job before the planner or the search: nothing of theirs ran.
	if (r.status !== "invalid") a.composition.modules = tampModules(a.writer, true);
	a.seconds = Math.round((a.seconds + r.seconds) * 1000) / 1000;
	a.attempts.push(tampAttemptOf(index, r));
	const reason = tampReason(r);
	if (reason === null) {
		a.ran = index;
		a.plan = r.plan;
		a.final_state = r.final_state;
		a.goal_met = r.goal_met;
		a.violations = r.violations;
		a.success = r.goal_met === true && r.violations?.length === 0;
	}
	return reason;
}

export function tampText(a: TampAccount): string {
	const lines = a.attempts.map(
		(t) =>
			`attempt ${t.index}: ${t.status}${t.skeletons.length ? `, ${t.skeletons.length} skeleton(s), ${t.samples} samples` : ""}${t.plan_length !== null ? `, ${t.plan_length} steps` : ""}${t.goal_met !== null ? `, world goal ${t.goal_met ? "met" : "not met"}` : ""}${t.error ? ` (${t.error})` : ""}`,
	);
	for (const s of a.plan ?? [])
		lines.push(`  ${s.step}${Object.keys(s.params).length ? ` ${JSON.stringify(s.params)}` : ""}`);
	lines.push(
		a.ran === null
			? `no refined plan ran on ${a.world}`
			: `${a.world}: the refined plan of attempt ${a.ran} (${a.plan?.length} steps) ${a.goal_met ? "met" : "did not meet"} the world's goal${a.violations?.length ? `; the state it left is not one of the world: ${a.violations.join("; ")}` : ""}`,
	);
	return lines.join("\n");
}
