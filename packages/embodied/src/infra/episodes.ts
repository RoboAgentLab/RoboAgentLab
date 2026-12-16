/**
 * `mem/episodes` and `mem/retrieval`: an episodic store of finished robot episodes and retrieval over it by task.
 *
 * An episode is what a planner did in one recorded session: the robot, the task fields (`robot_task`, e.g. task and
 * seed), whether the environment judged it a success, the planner's finish summary, and the tool calls on the branch
 * that led to the result, in order, with their arguments. It is built from a pi session file (episodeFromSession), never
 * from what a model says about itself, and only a model's planning is kept (a person or a replay answering in the
 * model's place is not, as in the planner export); an episode whose environment or planner failed is no evidence and is
 * not kept either.
 *
 * A store is a directory, `<store>/<robot>/<id>.json`, one file per episode, `id` the robot and the first 16 hex of the
 * SHA-256 of the episode's content and its source file's digest: the same session added twice is one episode, and an
 * episode is never rewritten. A store is never under `~/.pi` (pi's own state).
 *
 * Retrieval ranks a robot's episodes by the TF-IDF cosine of their task text (the task fields but the seed) against the
 * query's; the same task instance (every task field equal, the seed included) is always left out, since its solution is
 * the answer. `renderDemos` writes the retrieved episodes as a prompt section (`--demos`, ../capabilities/demos.ts).
 *
 *   node src/scripts/episodes.mjs add <store> <session dir or file>...
 *   node src/scripts/episodes.mjs search <store> --robot libero --task '{"suite":"libero_10","task":"3"}' [--k 3]
 */

import { createHash } from "node:crypto";
import { existsSync, mkdirSync, readdirSync, readFileSync, writeFileSync } from "node:fs";
import { join, sep } from "node:path";
import { refuseUnderPi } from "./real-path.ts";
import { canonical } from "./records.ts";

/** Planner kinds (../planner/kind.ts) that are a model planning; the planner export keeps the same ones. */
export const MODEL_PLANNERS = ["model", "ensemble", "fallback", "roles", "score", "finetuned"] as const;
export const MAX_CALLS = 60;
export const MAX_ARGUMENT_CHARS = 300;
/** Task fields that name an instance, not a task: left out of the task text retrieval compares. */
export const INSTANCE_FIELDS = ["seed", "episode", "rollout"];

export type Call = { name: string; arguments: string };
export type Episode = {
	id: string;
	robot: string;
	task: Record<string, string>;
	success: boolean;
	summary: string | null;
	planner: string;
	models: string[];
	turns: number;
	calls: Call[];
	/** Calls past MAX_CALLS that were left out. */
	calls_omitted: number;
	source: { file: string; sha256: string };
	created: string | null;
};

type Entry = {
	type?: string;
	id?: string;
	parentId?: string | null;
	customType?: string;
	data?: any;
	message?: any;
	timestamp?: string;
};

const sha256 = (s: string | Buffer) => createHash("sha256").update(s).digest("hex");

/** The episode a session file records, or why it is not one. */
export function episodeFromSession(text: string, file: string): { episode: Episode } | { skip: string } {
	const entries: Entry[] = [];
	for (const line of text.split("\n")) {
		if (!line.trim()) continue;
		try {
			entries.push(JSON.parse(line));
		} catch {
			return { skip: "a line is not JSON" };
		}
	}
	const header = entries[0]?.type === "session" ? entries[0] : undefined;
	if (!header) return { skip: "not a pi session file (no session header)" };
	const results = entries.filter((e) => e.type === "custom" && e.customType === "robot_result");
	if (results.length !== 1) return { skip: results.length ? `${results.length} robot results` : "no robot result" };
	const [res] = results;
	const r = res.data ?? {};
	if (r.env_error) return { skip: "the environment failed" };
	if (r.planner_error) return { skip: "the planner failed" };
	if (typeof r.robot !== "string" || !r.robot) return { skip: "the result names no robot" };
	const planner = typeof r.planner === "string" ? r.planner : "model";
	if (!(MODEL_PLANNERS as readonly string[]).includes(planner)) return { skip: `planned by ${planner}, not a model` };
	// The branch that led to the result: from it back to the root.
	const byId = new Map(entries.filter((e) => e.id).map((e) => [e.id as string, e]));
	const branch: Entry[] = [];
	const seen = new Set<string>();
	for (let e: Entry | undefined = res; e?.id && !seen.has(e.id); e = e.parentId ? byId.get(e.parentId) : undefined) {
		seen.add(e.id);
		branch.push(e);
	}
	branch.reverse();
	const taskEntry = branch
		.filter((e) => e.type === "custom" && e.customType === "robot_task" && e.data?.robot === r.robot)
		.at(-1);
	const task: Record<string, string> = {};
	for (const [k, v] of Object.entries(taskEntry?.data ?? {})) if (k !== "robot") task[k] = String(v);
	if (!Object.keys(task).length) return { skip: "no robot_task entry on the result's branch" };
	const all: Call[] = branch.flatMap((e) =>
		e.type === "message" && e.message?.role === "assistant" && Array.isArray(e.message.content)
			? e.message.content
					.filter((c: any) => c?.type === "toolCall" && typeof c.name === "string")
					.map((c: any) => ({ name: c.name, arguments: clip(JSON.stringify(c.arguments ?? {})) }))
			: [],
	);
	const body = {
		robot: r.robot,
		task,
		success: r.success === true,
		summary: typeof r.summary === "string" && r.summary.trim() ? r.summary.trim().slice(0, 1000) : null,
		planner,
		models: Array.isArray(r.planner_models) ? r.planner_models.map(String) : [],
		turns: Number(r.turns) || 0,
		calls: all.slice(0, MAX_CALLS),
		calls_omitted: Math.max(0, all.length - MAX_CALLS),
		source: { file: file.split(sep).at(-1) ?? file, sha256: sha256(text) },
		created: typeof header.timestamp === "string" ? header.timestamp : null,
	};
	return { episode: { id: `${r.robot}-${sha256(canonical(body)).slice(0, 16)}`, ...body } };
}

const clip = (s: string) => (s.length > MAX_ARGUMENT_CHARS ? `${s.slice(0, MAX_ARGUMENT_CHARS)}...` : s);

/**
 * Refuse a store under ~/.pi, pi's own state: by the path as written and by where the system would open it, so a
 * link into ~/.pi above a folder that does not exist yet is refused before the first write creates it (./real-path.ts).
 */
export function checkStore(store: string): string {
	return refuseUnderPi(store, "episodes: a store");
}

const ROBOT = /^[a-z0-9][a-z0-9_-]{0,63}$/;

/** Write an episode; false when it was already there (the same id is the same content). */
export function writeEpisode(store: string, e: Episode): boolean {
	if (!ROBOT.test(e.robot)) throw new Error(`episodes: robot ${JSON.stringify(e.robot)} is not a robot name`);
	// The robot folder is checked too: a link there into ~/.pi would take the write with it.
	const dir = refuseUnderPi(join(checkStore(store), e.robot), "episodes: a store");
	const file = join(dir, `${e.id}.json`);
	if (existsSync(file)) return false;
	mkdirSync(dir, { recursive: true });
	writeFileSync(file, `${JSON.stringify(e, null, 2)}\n`, { flag: "wx" });
	return true;
}

/** A robot's episodes in a store (a missing store or robot has none); unreadable files are skipped. */
export function readEpisodes(store: string, robot: string): Episode[] {
	if (!ROBOT.test(robot)) return [];
	const dir = refuseUnderPi(join(checkStore(store), robot), "episodes: a store");
	if (!existsSync(dir)) return [];
	const out: Episode[] = [];
	for (const f of readdirSync(dir).sort()) {
		if (!f.endsWith(".json")) continue;
		try {
			const e = JSON.parse(readFileSync(join(dir, f), "utf8")) as Episode;
			if (e?.robot === robot && Array.isArray(e.calls) && e.task && typeof e.task === "object") out.push(e);
		} catch {}
	}
	return out;
}

const STOPWORDS = new Set(
	"a an the and or of to in on at by for from with into onto then it its this that is are be".split(" "),
);

/**
 * Lower-case word and number tokens, stopwords left out; a camelCase or snake_case name splits into its words, and a
 * Gymnasium version suffix (`-v1`) is dropped, so environments are not alike for sharing one.
 */
export function tokens(text: string): string[] {
	const spaced = text
		.replace(/-v\d+\b/gi, " ")
		.replace(/([a-z])([A-Z])/g, "$1 $2")
		.toLowerCase();
	return (spaced.match(/[a-z]+|\d+/g) ?? []).filter((t) => !STOPWORDS.has(t));
}

export const taskText = (task: Record<string, string>) =>
	Object.entries(task)
		.filter(([k]) => !INSTANCE_FIELDS.includes(k))
		.map(([, v]) => v)
		.join(" ");

const sameInstance = (a: Record<string, string>, b: Record<string, string>) => canonical(a) === canonical(b);

export type Retrieved = { episode: Episode; score: number };

/**
 * The k episodes most similar to `task` by TF-IDF cosine of their task text, best first (ties by id), leaving out the
 * same task instance; with `successOnly` (the default) only successful ones. Episodes scoring 0 are not retrieved.
 */
export function retrieve(
	episodes: Episode[],
	task: Record<string, string>,
	k: number,
	successOnly = true,
): Retrieved[] {
	const pool = episodes.filter((e) => (!successOnly || e.success) && !sameInstance(e.task, task));
	if (!pool.length || k <= 0) return [];
	const docs = pool.map((e) => tokens(taskText(e.task)));
	const df = new Map<string, number>();
	for (const d of docs) for (const t of new Set(d)) df.set(t, (df.get(t) ?? 0) + 1);
	const idf = (t: string) => Math.log((1 + pool.length) / (1 + (df.get(t) ?? 0))) + 1;
	const vec = (d: string[]) => {
		const tf = new Map<string, number>();
		for (const t of d) tf.set(t, (tf.get(t) ?? 0) + 1);
		const v = new Map([...tf].map(([t, n]) => [t, n * idf(t)]));
		const norm = Math.sqrt([...v.values()].reduce((a, x) => a + x * x, 0)) || 1;
		return new Map([...v].map(([t, x]) => [t, x / norm]));
	};
	const q = vec(tokens(taskText(task)));
	return pool
		.map((episode, i) => {
			const v = vec(docs[i]);
			let s = 0;
			for (const [t, x] of q) s += x * (v.get(t) ?? 0);
			return { episode, score: Number(s.toFixed(6)) };
		})
		.filter((r) => r.score > 0)
		.sort((a, b) => b.score - a.score || (a.episode.id < b.episode.id ? -1 : 1))
		.slice(0, k);
}

export const MAX_SECTION = 12_000;

/** The prompt section for retrieved episodes, at most MAX_SECTION characters (later episodes dropped first). */
export function renderDemos(found: Retrieved[]): string {
	const head = [
		"# Earlier episodes",
		"Earlier episodes of this robot on similar tasks, retrieved by task (most similar first), with the tool calls the planner made in order. They show what worked then; the scene now may differ, so check every step against what you observe.",
	].join("\n");
	const blocks: string[] = [];
	for (const [i, { episode: e }] of found.entries()) {
		const task = Object.entries(e.task)
			.map(([k, v]) => `${k}=${v}`)
			.join(", ");
		const lines = [
			`## Episode ${i + 1}: ${task} (${e.success ? "succeeded" : "did not succeed"}, ${e.calls.length + e.calls_omitted} tool calls)`,
			...e.calls.map((c, j) => `${j + 1}. ${c.name} ${c.arguments}`),
			...(e.calls_omitted ? [`(${e.calls_omitted} later calls left out)`] : []),
			...(e.summary ? [`Summary: ${e.summary}`] : []),
		];
		const block = lines.join("\n");
		if (head.length + [...blocks, block].join("\n\n").length + 2 > MAX_SECTION) break;
		blocks.push(block);
	}
	return blocks.length ? `${head}\n\n${blocks.join("\n\n")}` : "";
}
