#!/usr/bin/env node
/**
 * task-sampler.mjs [<ledger.jsonl> | <eval dir>]... --rule uniform|find|tether|rua-r1 [--set <name>=<number>]...
 *                  [--tasks <a,b,...>] [--infeasible <a,b,...>] [--n 1] [--seed 0] [--distinct | --repeat] [--list | --text]
 *
 * `infra/curriculum` (src/infra/task-sampler.ts states the rules, their numbers and the works they are of): p(task) from how
 * each task has gone, and --n tasks drawn by it. The history is read in the order given: a ledger is a file of JSON lines
 * `{"task": <name>, "successes": <n>, "trials": <n>}`, one per group of episodes, and an eval dir (what an eval script
 * wrote) gives one group per task (the result's `task`, else the cell's name without its seed) from the episodes with a
 * verdict; one that ended in an error is no trial. --tasks is
 * the tasks to choose from (left out: the history's); one it names without history is a task never tried. --infeasible
 * takes tasks out of the draw.
 *
 * JSON is printed: the rule, every task with its weight and p, and `drawn`. --text prints the table instead, and --list
 * only the drawn tasks, comma-separated, which is what the eval scripts take as their tasks, for an evaluation or for
 * collecting episodes, and one at a time what rl-train.mjs takes as --env:
 *
 *   src/robots/metaworld/eval.sh runs/next "$(node src/scripts/task-sampler.mjs runs/last --rule find --n 4 --distinct --list)" 0-9 ...
 *
 * `tether` draws without replacement as its work does, the others with; --distinct and --repeat say it for any rule.
 * Nothing is run or written. Exit 1 on a usage error, or history that does not read.
 */
import { existsSync, readFileSync, statSync } from "node:fs";
import { parseArgs } from "node:util";
import { readResults } from "../infra/eval-report.ts";
import { DISTINCT, drawTasks, groupError, parseRule, tasksText, weighTasks } from "../infra/task-sampler.ts";

const USAGE = "usage: task-sampler.mjs [<ledger.jsonl> | <eval dir>]... --rule uniform|find|tether|rua-r1 [--tasks <a,b,...>] [--n 1] ...";
const names = (v) => (v ?? "").split(",").map((s) => s.trim()).filter(Boolean); // biome-ignore format: one line
const count = (name, v, min, otherwise) => {
	if (v === undefined) return otherwise;
	if (!/^\d+$/.test(v) || Number(v) < min) throw new Error(`--${name} must be a whole number >= ${min}, not ${v}`);
	return Number(v);
};

/** The groups of one source, in order. */
function history(path) {
	if (!existsSync(path)) throw new Error(`${path}: no such ledger or eval dir`);
	if (statSync(path).isDirectory()) {
		const by = new Map();
		for (const { id, result } of readResults(path)) {
			if (result.status !== "success" && result.status !== "failure") continue;
			// The row's own task, else what the eval script named the cell by: <task>_s<seed>.
			const own = typeof result.task === "string" || typeof result.task === "number" ? String(result.task) : "";
			const task = own || id.split("/").at(-1).replace(/_s\d+$/, "");
			const g = by.get(task) ?? { task, successes: 0, trials: 0 };
			g.trials++;
			if (result.status === "success") g.successes++;
			by.set(task, g);
		}
		return [...by.values()];
	}
	const out = [];
	for (const [i, line] of readFileSync(path, "utf8").split("\n").entries()) {
		if (!line.trim()) continue;
		let g;
		try {
			g = JSON.parse(line);
		} catch {
			throw new Error(`${path} line ${i + 1}: not JSON`);
		}
		const wrong = groupError(g);
		if (wrong) throw new Error(`${path} line ${i + 1}: ${wrong}`);
		out.push({ task: g.task.trim(), successes: g.successes, trials: g.trials });
	}
	return out;
}

try {
	const { values, positionals } = parseArgs({
		allowPositionals: true,
		options: {
			rule: { type: "string" },
			set: { type: "string", multiple: true },
			tasks: { type: "string" },
			infeasible: { type: "string" },
			n: { type: "string" },
			seed: { type: "string" },
			distinct: { type: "boolean" },
			repeat: { type: "boolean" },
			list: { type: "boolean" },
			text: { type: "boolean" },
		},
	});
	if (!values.rule || (!positionals.length && !values.tasks)) throw new Error(USAGE);
	if (values.distinct && values.repeat) throw new Error("--distinct and --repeat exclude each other");
	const r = parseRule(values.rule, values.set);
	const n = count("n", values.n, 1, 1);
	if (n > 100_000) throw new Error(`--n must be at most 100000, not ${n}`);
	const seed = count("seed", values.seed, 0, 0);
	const ledger = positionals.flatMap(history);
	const tasks = values.tasks === undefined ? [...new Set(ledger.map((g) => g.task))] : [...new Set(names(values.tasks))];
	if (!tasks.length) throw new Error("there is no task to choose from");
	const infeasible = names(values.infeasible);
	const unknown = infeasible.find((t) => !tasks.includes(t));
	if (unknown !== undefined) throw new Error(`--infeasible ${unknown}: not one of the tasks`);
	const weighed = weighTasks(r, tasks, ledger, infeasible);
	const distinct = values.distinct || (!values.repeat && DISTINCT[r.rule]);
	const drawn = drawTasks(weighed, n, seed, distinct);
	if (values.list) {
		const odd = drawn.find((t) => t.includes(","));
		if (odd !== undefined) throw new Error(`--list: the task ${odd} has a comma in its name`);
		console.log(drawn.join(","));
	} else if (values.text) console.log(`${tasksText(weighed)}\ndrawn: ${drawn.join(", ")}`);
	else console.log(JSON.stringify({ ...r, seed, distinct, tasks: weighed, drawn }, null, 2));
} catch (e) {
	console.error(`task-sampler: ${e instanceof Error ? e.message : e}`);
	process.exit(1);
}
