/**
 * `infra/curriculum`: which task to practise, collect or test next, drawn from a ledger of how each has gone. A ledger is
 * a list of groups in the order they were run, each `{task, successes, trials}`; a rule turns the ledger into one weight per
 * task, and the weights into p(task).
 *
 * - `uniform`: every task alike (RUA-R1's first stage of training).
 * - `find` (FIND, arXiv 2609.32069, Eq. 7-10): the success rate p over the last `window` episodes gives the weight
 *   max(`floor`, 1 - p); a task marked infeasible has none. The paper starts the history from evaluation episodes of the
 *   base policy: give those as the ledger's first groups. Its text names 20 episodes and gives the floor no number; the
 *   0.05 here is what its released code (ad9c569) keeps for a mastered task, though that code shares the probability out
 *   in another way: every mastered task keeps exactly 0.05 and the rest divide what remains by 1 - p.
 * - `tether` (Tether, arXiv 2603.03278; `runner.py` at bfe1d43, MIT): exp(-successes / `temperature`) over all
 *   successes so far, 10, drawn without replacement.
 * - `rua-r1` (RUA-R1, arXiv 2612.41437, Eq. 10; RLinf's `difficulty_sampler.py` at d45c347, Apache-2.0): a moving average
 *   of the groups' success rates (`alpha` 0.3, the first group sets it). In the band [`low`, `high`] the weight is 1, above
 *   it `mastered`, below it `hard`, and `stuck` once `streak` groups in a row had no success and the average is zero; a task
 *   never tried has 1. The code's cooldown of single samples and its quotas of groups per task are not here: they are
 *   about rollouts in one batch.
 *
 * Nothing here runs a task. The draw is seeded, so a list can be made again from the same ledger.
 */

import { draws, pick } from "./population.ts";

export type Group = { task: string; successes: number; trials: number };

export const RULES = {
	uniform: {},
	find: { window: 20, floor: 0.05 },
	tether: { temperature: 10 },
	"rua-r1": { alpha: 0.3, low: 0.1, high: 0.85, mastered: 0.15, hard: 0.45, stuck: 0.1, streak: 3 },
} as const satisfies Record<string, Record<string, number>>;
export type Rule = keyof typeof RULES;

/** Whether a rule draws a list without repeating a task before every task has been drawn. */
export const DISTINCT: Record<Rule, boolean> = { uniform: false, find: false, tether: true, "rua-r1": false };

const RATE = new Set(["alpha", "low", "high", "mastered", "hard", "stuck", "floor"]);

/** The rule `--rule` names with `--set`'s numbers in place of its own. */
export function parseRule(name: string, sets: string[] = []): { rule: Rule; set: Record<string, number> } {
	if (!Object.hasOwn(RULES, name)) throw new Error(`--rule is ${Object.keys(RULES).join(", ")}, not ${name}`);
	const set: Record<string, number> = { ...RULES[name as Rule] };
	for (const s of sets) {
		const m = /^([a-z]+)=(\d+(?:\.\d+)?)$/.exec(s);
		if (!m || !Object.hasOwn(set, m[1]))
			throw new Error(`--set ${s}: ${name} has ${Object.keys(set).join(", ") || "no numbers"}, each a number >= 0`);
		const v = Number(m[2]);
		if (RATE.has(m[1]) ? v > 1 : !(v > 0)) throw new Error(`--set ${s}: ${RATE.has(m[1]) ? "a rate in [0, 1]" : "a number above 0"} is taken`); // biome-ignore format: one check
		if ((m[1] === "window" || m[1] === "streak") && !Number.isInteger(v))
			throw new Error(`--set ${s}: a whole number is taken`);
		set[m[1]] = v;
	}
	if (name === "rua-r1" && set.low > set.high) throw new Error(`rua-r1's band ends (${set.high}) before it begins (${set.low})`); // biome-ignore format: one check
	return { rule: name as Rule, set };
}

/** What is wrong with a ledger's row, or undefined. */
export function groupError(g: unknown): string | undefined {
	const v = g as Group;
	if (!v || typeof v !== "object" || typeof v.task !== "string" || !v.task.trim()) return "it names no task";
	const count = (n: unknown) => Number.isInteger(n) && (n as number) >= 0;
	if (!count(v.successes) || !count(v.trials) || v.trials < 1 || v.successes > v.trials)
		return "successes and trials are not counts with successes <= trials and at least one trial";
	return undefined;
}

export type Weighed = { task: string; successes: number; trials: number; weight: number; p: number };

function weigh(rule: Rule, n: Record<string, number>, groups: Group[]): number {
	const successes = groups.reduce((a, g) => a + g.successes, 0);
	if (rule === "uniform") return 1;
	if (rule === "tether") return Math.exp(-successes / n.temperature);
	if (rule === "find") {
		// The last episodes: of a group only its counts are known, so the oldest one the window cuts counts by its rate.
		let left = n.window;
		let won = 0;
		for (const g of [...groups].reverse()) {
			const take = Math.min(left, g.trials);
			won += (g.successes * take) / g.trials;
			left -= take;
			if (!left) break;
		}
		const seen = n.window - left;
		return Math.max(n.floor, 1 - (seen ? won / seen : 0));
	}
	if (!groups.length) return 1;
	const rates = groups.map((g) => g.successes / g.trials);
	const average = rates.slice(1).reduce((a, r) => n.alpha * r + (1 - n.alpha) * a, rates[0]);
	let zeros = 0;
	for (const r of rates) zeros = r === 0 ? zeros + 1 : 0;
	if (average <= 1e-6 && zeros >= n.streak) return n.stuck;
	return average < n.low ? n.hard : average > n.high ? n.mastered : 1;
}

/** p(task) for every task, in their order. `infeasible` ones have none; throws when no task has a weight. */
export function weighTasks(
	r: { rule: Rule; set: Record<string, number> },
	tasks: string[],
	ledger: Group[],
	infeasible: string[] = [],
): Weighed[] {
	const out = tasks.map((task) => {
		const groups = ledger.filter((g) => g.task === task);
		return {
			task,
			successes: groups.reduce((a, g) => a + g.successes, 0),
			trials: groups.reduce((a, g) => a + g.trials, 0),
			weight: infeasible.includes(task) ? 0 : weigh(r.rule, r.set, groups),
			p: 0,
		};
	});
	const sum = out.reduce((a, w) => a + w.weight, 0);
	if (!(sum > 0)) throw new Error("no task has a weight to be drawn by");
	for (const w of out) w.p = w.weight / sum;
	return out;
}

/** `n` tasks drawn by p(task); with `distinct` none twice before all that have a weight were drawn. */
export function drawTasks(weighed: Weighed[], n: number, seed: number, distinct: boolean): string[] {
	const random = draws("tasks", seed);
	const all = weighed.filter((w) => w.p > 0);
	let left = [...all];
	const out: string[] = [];
	while (out.length < n) {
		if (!left.length) left = [...all];
		const i = pick(
			left.map((w) => w.p),
			random,
		);
		out.push(left[i].task);
		if (distinct) left.splice(i, 1);
	}
	return out;
}

/** p(task) as a table, for a terminal. */
export const tasksText = (weighed: Weighed[]) =>
	weighed
		.map((w) => `${w.p.toFixed(4)}  ${w.task}  (${w.trials ? `${w.successes} of ${w.trials}` : "never tried"})`)
		.join("\n");
