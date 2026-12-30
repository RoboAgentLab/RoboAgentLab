/**
 * Task instances, and whether an evaluation ran on ones a checkpoint was trained on.
 *
 * An instance is an object of task fields, as an episode's `robot_task` entry holds them (`{robot, suite, task-id,
 * seed}`): the format the admit step's `--against` reads (services/pi_embodied_services/admit). It stands for every
 * start that has its fields, so one without a seed holds every seed of the task.
 *
 * `compare` has three answers. A shared field that differs: another instance. Every field of the trained instance in
 * the episode, with the same value: the same one. Else the two cannot be told apart by what was recorded (the trained
 * one names a field the episode lacks, or they share none), and that is `unknown`, never "no overlap". Two seeds of one
 * task are two instances here: whether an evaluation holds other tasks than the training is its suite's to say.
 */
import { existsSync, readdirSync, readFileSync, statSync } from "node:fs";
import { join, resolve } from "node:path";
import { digestOf } from "./records.ts";
import { sessionFiles } from "./session-files.ts";

export type Instance = Record<string, string | number | boolean>;

/** The session entry that names an episode's task (robot.ts TASK_ENTRY, which loads the whole robot). */
const TASK_ENTRY = "robot_task";
const isObject = (v: unknown): v is Record<string, unknown> => !!v && typeof v === "object" && !Array.isArray(v);
const isScalar = (v: unknown): v is string | number | boolean =>
	typeof v === "string" || typeof v === "boolean" || (typeof v === "number" && Number.isFinite(v));

/** What is wrong with a list of instances, or undefined. */
export function instancesError(v: unknown): string | undefined {
	if (!Array.isArray(v) || !v.length) return "not a list of task instances";
	for (const [i, x] of v.entries()) {
		if (!isObject(x) || !Object.keys(x).length) return `instance ${i} is not an object of task fields`;
		for (const [k, f] of Object.entries(x)) if (!isScalar(f)) return `instance ${i}: ${k} is no text, number or flag`;
	}
	return undefined;
}

/** The instances without doubles, in an order that does not depend on the one given. */
export function sorted(list: Instance[]): Instance[] {
	const by = new Map(list.map((x) => [digestOf(x), x]));
	return [...by.keys()].sort().map((k) => by.get(k) as Instance);
}

// A task flag is recorded as the text the command line gave ("3"); a list may hold the number (admit/rules.py _same).
const same = (a: unknown, b: unknown) => String(a) === String(b);

/** Whether an episode's instance is one a checkpoint was trained on (see above). */
export function compare(trained: Instance, episode: Instance): "same" | "other" | "unknown" {
	const shared = Object.keys(trained).filter((k) => Object.hasOwn(episode, k));
	if (shared.some((k) => !same(trained[k], episode[k]))) return "other";
	return shared.length && shared.length === Object.keys(trained).length ? "same" : "unknown";
}

/** The episodes (by id) that ran on a trained instance, and those that cannot be compared with one. */
export function overlap(
	trained: Instance[],
	episodes: { id: string; instance?: Instance | null }[],
): { same: string[]; unknown: string[] } {
	const out = { same: [] as string[], unknown: [] as string[] };
	for (const e of episodes) {
		if (!e.instance) {
			out.unknown.push(e.id);
			continue;
		}
		const found = trained.map((t) => compare(t, e.instance as Instance));
		if (found.includes("same")) out.same.push(e.id);
		else if (found.includes("unknown")) out.unknown.push(e.id);
	}
	return out;
}

/** The task an eval cell ran, from the sessions in its directory; null when none names it, refused when two differ. */
export function cellInstance(dir: string): Instance | null {
	if (!existsSync(dir)) return null;
	const found: Instance[] = [];
	for (const file of sessionFiles(dir))
		for (const line of readFileSync(file, "utf8").split("\n")) {
			if (!line.includes(TASK_ENTRY)) continue;
			let e: Record<string, unknown>;
			try {
				e = JSON.parse(line);
			} catch {
				continue; // The line a killed run left unfinished.
			}
			if (e?.type !== "custom" || e.customType !== TASK_ENTRY || !isObject(e.data)) continue;
			found.push(Object.fromEntries(Object.entries(e.data).filter(([, v]) => isScalar(v))) as Instance);
		}
	if (!found.length) return null;
	const all = sorted(found);
	if (all.length > 1) throw new Error(`${dir}: its sessions name ${all.length} tasks`);
	return Object.keys(all[0]).length ? all[0] : null;
}

/** `to=from,...`: each field of an instance and the field of the file's row it is read from. */
export function fieldMap(text: string): [string, string][] {
	return text.split(",").map((part) => {
		const m = /^([^=\s]+)=([^=\s]+)$/.exec(part.trim());
		if (!m) throw new Error(`--instance-fields takes <field>=<field of the file>,..., not ${JSON.stringify(part)}`);
		return [m[1], m[2]];
	});
}

/**
 * The instances a file or an eval dir names: a JSON list of them, a `.jsonl` with one per line, or a directory whose
 * cells' sessions name their tasks. A line may be a task row of RLinf's planner training (`prepare_tasks.py`: the
 * task fields are the JSON text in `answer`). `fields` renames: another program calls the same field by another name.
 */
export function readInstances(path: string, fields?: [string, string][]): Instance[] {
	const at = resolve(path);
	if (!existsSync(at)) throw new Error(`${path}: no such file or directory`);
	let rows: unknown[];
	if (statSync(at).isDirectory()) {
		rows = [];
		const walk = (dir: string) => {
			const one = cellInstance(dir);
			if (one) rows.push(one);
			for (const e of readdirSync(dir, { withFileTypes: true })) if (e.isDirectory()) walk(join(dir, e.name));
		};
		walk(at);
		if (!rows.length) throw new Error(`${path}: no session below it names a task`);
	} else {
		const text = readFileSync(at, "utf8");
		try {
			const data: unknown = at.endsWith(".jsonl")
				? text
						.split("\n")
						.filter((l) => l.trim())
						.map((l) => JSON.parse(l))
				: JSON.parse(text);
			rows = Array.isArray(data) ? data : [];
			rows = rows.map((r) => (isObject(r) && typeof r.answer === "string" ? JSON.parse(r.answer) : r));
		} catch {
			throw new Error(`${path}: not JSON`);
		}
	}
	if (fields)
		rows = rows.map((r, i) =>
			Object.fromEntries(
				fields.map(([to, from]) => {
					if (!isObject(r) || !Object.hasOwn(r, from)) throw new Error(`${path}: row ${i} has no field ${from}`);
					return [to, r[from]];
				}),
			),
		);
	const bad = instancesError(rows);
	if (bad) throw new Error(`${path}: ${bad}`);
	return sorted(rows as Instance[]);
}
