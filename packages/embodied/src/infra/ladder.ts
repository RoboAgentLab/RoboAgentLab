/**
 * `infra/curriculum`: a ladder of environments, easiest first, climbed by how well the policy does (Eurekaverse,
 * efee5a6). Its rule, after each training: success above 80% asks for a harder environment, below 20% for an easier
 * one, and anything between for another one as hard; the next training starts from the last policy. There a model
 * writes the terrains and names the change; here the levels are the operator's: each is the keyword arguments the
 * environment is made with, or several sets of them that are equally hard. DexScale and The_Trinity also move an
 * environment's difficulty with the policy's success.
 *
 * Success is the share of evaluation episodes the environment itself reports as solved, or those whose own return
 * reaches --pass-return where it reports none. The account is `ladder.json`.
 */

import type { Kwargs } from "./env-kwargs.ts";
import type { Evaluation } from "./rl-train.ts";

/** Eurekaverse's bounds and its number of rounds. */
export const UP = 0.8;
export const DOWN = 0.2;
export const ROUNDS = 5;
export const MAX_LEVELS = 32;

/** The levels, easiest first: per level its variants, each a set of keyword arguments. */
export type Levels = Kwargs[][];

/** The levels in `text`: a JSON list with, per level, an object of keyword arguments or a list of them. */
export function parseLevels(text: string): Levels {
	let given: unknown;
	try {
		given = JSON.parse(text);
	} catch (e) {
		throw new Error(`the levels are not JSON: ${e instanceof Error ? e.message : e}`);
	}
	if (!Array.isArray(given) || given.length < 2 || given.length > MAX_LEVELS)
		throw new Error(`the levels are a list of 2 to ${MAX_LEVELS}, easiest first`);
	return given.map((l, i) => {
		const variants = Array.isArray(l) ? l : [l];
		if (!variants.length || !variants.every((v) => v && typeof v === "object" && !Array.isArray(v)))
			throw new Error(`level ${i} is neither an object of keyword arguments nor a list of them`);
		return variants as Kwargs[];
	});
}

export type Rung = {
	round: number;
	level: number;
	/** Which of the level's variants. */
	variant: number;
	init: string | null;
	status: "trained" | "failed";
	error: string | null;
	success: number | null;
	evaluation: Evaluation | null;
	train: string | null;
	/** What the success asked for next. */
	next: "harder" | "easier" | "as hard" | null;
	record: string | null;
};
export type Ladder = {
	env: string;
	kwargs?: Kwargs;
	levels: Levels;
	up: number;
	down: number;
	pass_return: number | null;
	steps: number;
	rounds: Rung[];
	/** topped: the hardest level was passed; ended: the rounds were over; failed: a training was not written. */
	outcome: "running" | "topped" | "ended" | "failed";
	/** The hardest level whose success was above `up`, null when none was. */
	mastered: number | null;
};

/** The success rate of an evaluation, by the environment's flag or by a return to reach. Throws when it has neither. */
export function successOf(e: Evaluation, passReturn: number | null): number {
	if (passReturn !== null) {
		if (!e.task_returns?.length) throw new Error("the evaluation has no return per episode to hold --pass-return to");
		return e.task_returns.filter((r) => r >= passReturn).length / e.task_returns.length;
	}
	if (e.success_rate === null)
		throw new Error("the environment reports no success: say with --pass-return which return counts as one");
	return e.success_rate;
}

/** Where the ladder goes from `level` after `success`. Both bounds are strict, as Eurekaverse's are. */
export function nextRung(
	success: number,
	level: number,
	levels: number,
	bounds = { up: UP, down: DOWN },
): { level: number; next: "harder" | "easier" | "as hard" } {
	if (success > bounds.up) return { level: Math.min(level + 1, levels - 1), next: "harder" };
	if (success < bounds.down) return { level: Math.max(level - 1, 0), next: "easier" };
	return { level, next: "as hard" };
}

const pct = (v: number) => `${Number((100 * v).toFixed(1))}%`;

export function ladderText(l: Ladder): string {
	const lines = [`${l.env}: ${l.levels.length} levels, ${l.steps} steps a round`];
	for (const r of l.rounds)
		lines.push(
			`round ${r.round}: level ${r.level}${l.levels[r.level].length > 1 ? ` variant ${r.variant}` : ""}, ${r.success === null ? `failed (${r.error})` : `success ${pct(r.success)}, next ${r.next}`}`,
		);
	lines.push(`${l.outcome}: ${l.mastered === null ? "no level" : `level ${l.mastered}`} mastered`);
	return lines.join("\n");
}
