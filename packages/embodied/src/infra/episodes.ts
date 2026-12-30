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
 * SHA-256 of the episode's content and its source file's digest. A session is one episode by its file's digest,
 * whatever the id: one already stored is not written again, and a store holding one under two ids reads as one. An
 * episode is never rewritten, so one stored before the models were read from the result's context version keeps
 * `models` [] (to refresh them, move the robot's folder aside and add the sessions again). A store is never under
 * `~/.pi` (pi's own state).
 *
 * Retrieval ranks a robot's episodes by the TF-IDF cosine of their task text (the task fields but the seed) against the
 * query's; the same task instance (every task field equal, the seed included) is always left out, since its solution is
 * the answer. By vectors too, and over notes and tools as well: ./retrieval.ts. `renderDemos` writes the retrieved episodes as a prompt section (`--demos`, ../capabilities/demos.ts).
 *
 * A demos file (`--demos-file`) holds fixed in-context examples, `{source, examples: [{id?, task, text, frames?}]}`
 * (`frames`: pictures of the demonstration, ./demo-frames.ts): a paper's few-shot block, or episodes frozen from a
 * store (freezeEpisodes), each with what renderDemos shows of it. It is read whole (readDemoFile, by its digest),
 * retrieved from by the same TF-IDF (retrieveExamples) and written as a section by renderExamples. Like a store, it is
 * never under `~/.pi`.
 *
 *   node src/scripts/episodes.mjs add <store> <session dir or file>...
 *   node src/scripts/episodes.mjs search <store> --robot libero --task '{"suite":"libero_10","task":"3"}' [--k 3]
 *   node src/scripts/episodes.mjs freeze <store> --robot libero --ids <id>,<id> --out demos.json
 */

import { createHash } from "node:crypto";
import { existsSync, mkdirSync, readdirSync, readFileSync, statSync, writeFileSync } from "node:fs";
import { basename, dirname, join, sep } from "node:path";
import {
	type Frame,
	type FrameRef,
	frameBytes,
	framesFromSession,
	MAX_FRAMES,
	MAX_TOTAL_BYTES,
	readFrames,
} from "./demo-frames.ts";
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
	/** The models that answered the planner, in order of first use (the result's `context_version.planner_models`). */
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

/** The branch that led to `end`: from the root to it. */
function branchTo(entries: Entry[], end: Entry): Entry[] {
	const byId = new Map(entries.filter((e) => e.id).map((e) => [e.id as string, e]));
	const branch: Entry[] = [];
	const seen = new Set<string>();
	for (let e: Entry | undefined = end; e?.id && !seen.has(e.id); e = e.parentId ? byId.get(e.parentId) : undefined) {
		seen.add(e.id);
		branch.push(e);
	}
	return branch.reverse();
}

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
	const branch = branchTo(entries, res);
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
	// robot.ts records the models in the result's context version; a top-level `planner_models` is the fallback
	// planner's turns per model (an object), so only an array there names models.
	const recorded = r.context_version?.planner_models;
	const models = Array.isArray(recorded) ? recorded : Array.isArray(r.planner_models) ? r.planner_models : [];
	const body = {
		robot: r.robot,
		task,
		success: r.success === true,
		summary: typeof r.summary === "string" && r.summary.trim() ? r.summary.trim().slice(0, 1000) : null,
		planner,
		models: models.map(String),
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

/** A robot's folder in a store, checked as the store is: a link there into ~/.pi would take reads and writes there. */
const robotFolder = (store: string, robot: string) =>
	refuseUnderPi(join(checkStore(store), robot), "episodes: a store");

/**
 * Refuse what readEpisodes refuses before it reads a robot's episodes, without reading them: the store or the robot's
 * folder under ~/.pi, or a path the system cannot open (./real-path.ts). A store that is empty or does not exist yet
 * passes. `--demos` checks its store with it as the robot starts.
 */
export function checkEpisodes(store: string, robot: string): void {
	if (ROBOT.test(robot)) robotFolder(store, robot);
	else checkStore(store);
}

/** Whether an episode was written, and the id its session is stored under. */
export type Written = { added: boolean; id: string };

/**
 * A writer of episodes into `store`. Each is written unless its session is stored already: under its id, or under
 * another id by its file's digest (an episode stored before the models were read from the result's context version
 * has another id). The writer reads a robot's folder once and then adds what it writes, so that `episodes.mjs add`
 * does not read the whole store again for every session; a session another process stores meanwhile under another id
 * is not seen.
 */
export function episodeWriter(store: string): (e: Episode) => Written {
	/** Per robot, the source digests its folder holds and the id each is stored under. */
	const held = new Map<string, Map<string, string>>();
	return (e) => {
		if (!ROBOT.test(e.robot)) throw new Error(`episodes: robot ${JSON.stringify(e.robot)} is not a robot name`);
		// The robot folder is checked too: a link there into ~/.pi would take the write with it.
		const dir = robotFolder(store, e.robot);
		const file = join(dir, `${e.id}.json`);
		let ids = held.get(e.robot);
		if (!ids) {
			ids = new Map();
			for (const x of episodesIn(dir, e.robot))
				if (typeof x.source?.sha256 === "string") ids.set(x.source.sha256, x.id);
			held.set(e.robot, ids);
		}
		// The session first, by its digest: a store that holds it under two ids shows it under the first
		// (episodesIn), and that is the id to name, even when this episode's own id is the other one.
		const stored = ids.get(e.source.sha256);
		if (stored) return { added: false, id: stored };
		if (existsSync(file)) return { added: false, id: e.id };
		mkdirSync(dir, { recursive: true });
		writeFileSync(file, `${JSON.stringify(e, null, 2)}\n`, { flag: "wx" });
		ids.set(e.source.sha256, e.id);
		return { added: true, id: e.id };
	};
}

/** Write one episode, as episodeWriter does. */
export function writeEpisode(store: string, e: Episode): Written {
	return episodeWriter(store)(e);
}

/**
 * A robot's episodes in a store, in id order (each file is named by its episode's id; a missing store or robot has
 * none). Unreadable files are skipped, and so is a later episode of a session read already, by its file's digest: a
 * store written before writeEpisode looked for the session can hold one under two ids, and retrieval would show it
 * twice.
 */
export function readEpisodes(store: string, robot: string): Episode[] {
	if (!ROBOT.test(robot)) return [];
	return episodesIn(robotFolder(store, robot), robot);
}

/** readEpisodes in the robot's folder `dir`, checked already. */
function episodesIn(dir: string, robot: string): Episode[] {
	if (!existsSync(dir)) return [];
	const out: Episode[] = [];
	for (const f of readdirSync(dir).sort()) {
		if (!f.endsWith(".json")) continue;
		try {
			const e = JSON.parse(readFileSync(join(dir, f), "utf8")) as Episode;
			if (e?.robot === robot && Array.isArray(e.calls) && e.task && typeof e.task === "object") out.push(e);
		} catch {}
	}
	const seen = new Set<string>();
	return out.filter((e) => {
		const digest = e.source?.sha256;
		if (typeof digest !== "string") return true;
		if (seen.has(digest)) return false;
		seen.add(digest);
		return true;
	});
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

/** The TF-IDF cosine of each of `texts` against `query`, in order, to six places (the document counts are `texts`'). */
export function tfidf(texts: string[], query: string): number[] {
	const docs = texts.map(tokens);
	const df = new Map<string, number>();
	for (const d of docs) for (const t of new Set(d)) df.set(t, (df.get(t) ?? 0) + 1);
	const idf = (t: string) => Math.log((1 + docs.length) / (1 + (df.get(t) ?? 0))) + 1;
	const vec = (d: string[]) => {
		const tf = new Map<string, number>();
		for (const t of d) tf.set(t, (tf.get(t) ?? 0) + 1);
		const v = new Map([...tf].map(([t, n]) => [t, n * idf(t)]));
		const norm = Math.sqrt([...v.values()].reduce((a, x) => a + x * x, 0)) || 1;
		return new Map([...v].map(([t, x]) => [t, x / norm]));
	};
	const q = vec(tokens(query));
	return docs.map((d) => {
		const v = vec(d);
		let s = 0;
		for (const [t, x] of q) s += x * (v.get(t) ?? 0);
		return Number(s.toFixed(6));
	});
}

/**
 * `pool` ranked by the TF-IDF cosine of each item's task text against `task`'s, the k best first (ties in pool order).
 * Items scoring 0 are not ranked.
 */
function rank<T>(
	pool: T[],
	taskOf: (x: T) => Record<string, string>,
	task: Record<string, string>,
	k: number,
): { item: T; score: number }[] {
	if (!pool.length || k <= 0) return [];
	const scores = tfidf(
		pool.map((x) => taskText(taskOf(x))),
		taskText(task),
	);
	return pool
		.map((item, i) => ({ item, score: scores[i], i }))
		.filter((r) => r.score > 0)
		.sort((a, b) => b.score - a.score || a.i - b.i)
		.slice(0, k)
		.map(({ item, score }) => ({ item, score }));
}

export type Retrieved = { episode: Episode; score: number };

/** The episodes a task may be shown, by id: not the same task instance; with `successOnly` only successful ones. */
export const episodePool = (episodes: Episode[], task: Record<string, string>, successOnly = true) =>
	episodes
		.filter((e) => (!successOnly || e.success) && !sameInstance(e.task, task))
		.sort((a, b) => (a.id < b.id ? -1 : a.id > b.id ? 1 : 0));
/** The examples of a demos file a task may be shown, in file order: not the same task instance. */
export const examplePool = (examples: DemoExample[], task: Record<string, string>) =>
	examples.filter((x) => !sameInstance(x.task, task));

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
	return rank(episodePool(episodes, task, successOnly), (e) => e.task, task, k).map(({ item, score }) => ({
		episode: item,
		score,
	}));
}

export const MAX_SECTION = 12_000;

/** A prompt section, and the ids of what it shows, in order. */
export type Section = { text: string; shown: string[] };

/**
 * `head` and the blocks that fit in MAX_SECTION characters, MAX_FRAMES pictures and MAX_TOTAL_BYTES of them, in order:
 * the first that does not fit ends it.
 */
function capped(head: string, blocks: { id: string; text: string; frames?: Frame[] }[]): Section {
	const kept: typeof blocks = [];
	for (const b of blocks) {
		if (head.length + [...kept, b].map((x) => x.text).join("\n\n").length + 2 > MAX_SECTION) break;
		const frames = [...kept, b].flatMap((x) => x.frames ?? []);
		if (frames.length > MAX_FRAMES || frameBytes(frames) > MAX_TOTAL_BYTES) break;
		kept.push(b);
	}
	if (!kept.length) return { text: "", shown: [] };
	return { text: `${head}\n\n${kept.map((b) => b.text).join("\n\n")}`, shown: kept.map((b) => b.id) };
}

const fields = (task: Record<string, string>) =>
	Object.entries(task)
		.map(([k, v]) => `${k}=${v}`)
		.join(", ");
const verdict = (e: Episode) =>
	`${e.success ? "succeeded" : "did not succeed"}, ${e.calls.length + e.calls_omitted} tool calls`;
/** What a prompt shows of an episode below its heading: the calls in order, how many were left out, the summary. */
const episodeLines = (e: Episode) => [
	...e.calls.map((c, j) => `${j + 1}. ${c.name} ${c.arguments}`),
	...(e.calls_omitted ? [`(${e.calls_omitted} later calls left out)`] : []),
	...(e.summary ? [`Summary: ${e.summary}`] : []),
];

/** An episode as `recall` shows it (../capabilities/recall.ts). */
export const episodeText = (e: Episode) => [`${fields(e.task)} (${verdict(e)})`, ...episodeLines(e)].join("\n");

/** The prompt section for retrieved episodes, at most MAX_SECTION characters (later episodes dropped first). */
export function renderDemos(found: Retrieved[]): Section {
	const head = [
		"# Earlier episodes",
		"Earlier episodes of this robot on similar tasks, retrieved by task (most similar first), with the tool calls the planner made in order. They show what worked then; the scene now may differ, so check every step against what you observe.",
	].join("\n");
	return capped(
		head,
		found.map(({ episode: e }, i) => ({
			id: e.id,
			text: [`## Episode ${i + 1}: ${fields(e.task)} (${verdict(e)})`, ...episodeLines(e)].join("\n"),
		})),
	);
}

/** A demos file's example: its id, task fields, the text the prompt shows and the pictures sent beside it. */
export type DemoExample = { id: string; task: Record<string, string>; text: string; frames: Frame[] };
/** A demos file (`--demos-file`): where its examples come from, and the examples in order. */
export type DemoFile = { source: string; examples: DemoExample[] };
/** How a section's examples were chosen: all of a file, in order, or by task. */
export type DemoKind = "fixed" | "retrieved";

/** Says what a demos file holds, for the errors that refuse one. */
const SHAPE =
	'{"source": "<where the examples come from>", "examples": [{"id"?, "task": {...}, "text": "...", "frames"?: [...]}]}';

/**
 * The demos file at `path` and the SHA-256 of its bytes. It holds JSON `{source, examples: [{id?, task, text}]}`:
 * `source` says where the examples come from (a paper's prompt file and its licence, an episode store), each example's
 * `task` is its task fields as a robot names them (`{"task": "CartPole-v1", "seed": "0"}`, values strings or numbers)
 * and `text` what the prompt shows of it; `frames` names its pictures, which are read too (./demo-frames.ts readFrames).
 * An example without an id is `#<n>`, its place in the file; ids are unique.
 * Refused under ~/.pi as a store is (./real-path.ts), before it is read; throws, naming the file, when it is not a
 * readable file or does not hold that shape.
 */
export function readDemoFile(path: string): { demos: DemoFile; sha256: string } {
	const abs = refuseUnderPi(path, "demos: an examples file");
	const bad = (why: string) => new Error(`demos: ${path}: ${why}`);
	const code = (e: unknown) => (e as NodeJS.ErrnoException).code ?? String(e);
	let regular: boolean;
	try {
		regular = statSync(abs).isFile();
	} catch (e) {
		throw bad(code(e) === "ENOENT" ? "no such file" : `cannot be read (${code(e)})`);
	}
	// Only a regular file: reading a FIFO or a device would block the run or never end.
	if (!regular) throw bad("not a file");
	let bytes: Buffer;
	try {
		bytes = readFileSync(abs);
	} catch (e) {
		throw bad(`cannot be read (${code(e)})`);
	}
	let o: { source?: unknown; examples?: unknown };
	try {
		o = JSON.parse(bytes.toString("utf8"));
	} catch {
		// The parser's message can quote the file: it is not repeated.
		throw bad(`not JSON; a demos file is ${SHAPE}`);
	}
	if (!o || typeof o !== "object" || Array.isArray(o)) throw bad(`not ${SHAPE}`);
	if (typeof o.source !== "string" || !o.source.trim()) throw bad("source must say where the examples come from");
	if (!Array.isArray(o.examples) || !o.examples.length) throw bad("examples must be a list of at least one example");
	const ids = new Set<string>();
	const examples = o.examples.map((x: unknown, i): DemoExample => {
		const at = `example ${i + 1}`;
		const e = x as { id?: unknown; task?: unknown; text?: unknown; frames?: unknown };
		if (!e || typeof e !== "object" || Array.isArray(e)) throw bad(`${at} is not {"id"?, "task", "text"}`);
		const id = e.id ?? `#${i + 1}`;
		if (typeof id !== "string" || !id.trim()) throw bad(`${at}: id must be a non-empty string`);
		if (ids.has(id)) throw bad(`${at}: id ${JSON.stringify(id)} is used twice`);
		ids.add(id);
		const t = e.task as Record<string, unknown> | undefined;
		if (
			!t ||
			typeof t !== "object" ||
			Array.isArray(t) ||
			!Object.keys(t).length ||
			Object.values(t).some((v) => typeof v !== "string" && typeof v !== "number")
		)
			throw bad(`${at}: task must be an object of task fields, each a string or a number`);
		if (typeof e.text !== "string" || !e.text.trim()) throw bad(`${at}: text must be a non-empty string`);
		let frames: Frame[];
		try {
			frames = readFrames(dirname(abs), e.frames);
		} catch (err) {
			throw bad(`${at}: ${(err as Error).message}`);
		}
		// It would never be shown.
		if (frameBytes(frames) > MAX_TOTAL_BYTES)
			throw bad(`${at}: its pictures hold more than the ${MAX_TOTAL_BYTES} bytes a prompt shows`);
		return { id, task: Object.fromEntries(Object.entries(t).map(([k, v]) => [k, String(v)])), text: e.text, frames };
	});
	return { demos: { source: o.source, examples }, sha256: sha256(bytes) };
}

export type RetrievedExample = { example: DemoExample; score: number };

/**
 * The k examples of a demos file most similar to `task`, by the TF-IDF retrieve ranks episodes by, best first (ties in
 * file order), leaving out the same task instance. Examples scoring 0 are not retrieved.
 */
export function retrieveExamples(examples: DemoExample[], task: Record<string, string>, k: number): RetrievedExample[] {
	return rank(examplePool(examples, task), (x) => x.task, task, k).map(({ item, score }) => ({
		example: item,
		score,
	}));
}

/**
 * The prompt section for a demos file's examples, in the order given, at most MAX_SECTION characters (later examples
 * dropped first; the pictures are bounded too, capped), its head saying whether they are the file's (`fixed`) or retrieved by task.
 */
export function renderExamples(examples: DemoExample[], kind: DemoKind): Section {
	const head = [
		"# Examples",
		kind === "fixed"
			? "Worked examples, each with how its task was done."
			: "Worked examples of similar tasks, retrieved by task (most similar first), each with how its task was done.",
		"The scene now may differ from theirs, so check every step against what you observe.",
	].join("\n");
	return capped(
		head,
		examples.map((x, i) => ({
			id: x.id,
			text: [
				`## Example ${i + 1}: ${fields(x.task)}`,
				x.text.trimEnd(),
				...(x.frames.length
					? [
							`(${x.frames.length} picture${x.frames.length > 1 ? "s" : ""} of this example: see the first message of the conversation.)`,
						]
					: []),
			].join("\n"),
			frames: x.frames,
		})),
	);
}

/** Which episodes freezeEpisodes writes: those named, in that order, or the k --demos would retrieve for a task. */
export type FreezePick = { ids: string[] } | { task: Record<string, string>; k: number };

/** A demos file as it is written: its examples' pictures by reference. */
export type FrozenFile = { source: string; examples: (Omit<DemoExample, "frames"> & { frames?: FrameRef[] })[] };

/** Each episode's pictures from its session file, named as files of `folder`; by the episode's id. */
function framesOf(episodes: Episode[], { n, sessions }: { n: number; sessions: string[] }, folder: string) {
	const wanted = new Set(episodes.map((e) => e.source.sha256));
	const found = new Map<string, string>();
	for (const file of sessions) {
		const bytes = readFileSync(file);
		const digest = sha256(bytes);
		if (wanted.has(digest)) found.set(digest, bytes.toString("utf8"));
	}
	const out = new Map<string, { ref: FrameRef; bytes: Buffer }[]>();
	for (const e of episodes) {
		const text = found.get(e.source.sha256);
		if (text === undefined)
			throw new Error(`demos: the session of episode ${e.id} (${e.source.file}) is not among those given`);
		const entries: Entry[] = text
			.split("\n")
			.filter((l) => l.trim())
			.map((l) => JSON.parse(l));
		const end = entries.find((x) => x.type === "custom" && x.customType === "robot_result") as Entry;
		const messages = branchTo(entries, end).flatMap((x) => (x.type === "message" ? [x.message] : []));
		const taken = framesFromSession(messages, n, e.calls.length);
		if (!taken.length) throw new Error(`demos: the session of episode ${e.id} holds no picture`);
		if (taken.length > MAX_FRAMES)
			throw new Error(`demos: ${taken.length} pictures of episode ${e.id}; a prompt shows at most ${MAX_FRAMES}`);
		if (taken.reduce((s, t) => s + t.bytes.length, 0) > MAX_TOTAL_BYTES)
			throw new Error(`demos: the pictures of episode ${e.id} hold more than ${MAX_TOTAL_BYTES} bytes`);
		out.set(
			e.id,
			taken.map((t, i) => ({
				ref: {
					file: `${folder}/${e.id}-${String(i + 1).padStart(2, "0")}.${t.extension}`,
					sha256: sha256(t.bytes),
					caption: t.caption,
				},
				bytes: t.bytes,
			})),
		);
	}
	return out;
}

/**
 * Write episodes of `robot` from `store` as a demos file at `out` (`episodes.mjs freeze`), so that runs given the file
 * see the same examples, named by the file's digest, however the store changes. Each example is the episode's id, its
 * task fields and as text its verdict and what renderDemos shows below the episode's heading (the calls in order, the
 * count left out, the summary). `out` is never under ~/.pi and never rewritten. Returns the file and its digest.
 *
 * With `pictures`, each example also gets the pictures of `n` of its tool results, evenly spaced, from its session file:
 * the one among `sessions` whose digest is the episode's source. They are written to `<out without .json>-frames/`,
 * which must not exist yet. An episode whose session is not there, or shows no picture, is an error: a file that says
 * less than was asked for would go unnoticed.
 */
export function freezeEpisodes(
	store: string,
	robot: string,
	pick: FreezePick,
	out: string,
	pictures?: { n: number; sessions: string[] },
): { demos: FrozenFile; sha256: string } {
	const abs = refuseUnderPi(out, "demos: an examples file");
	const exists = () =>
		new Error(`demos: ${out} exists; a frozen file is never rewritten, since runs name it by its digest`);
	const all = readEpisodes(store, robot);
	let chosen: Episode[];
	if ("ids" in pick) {
		if (!pick.ids.length) throw new Error("demos: no episode id to freeze");
		chosen = [...new Set(pick.ids)].map((id) => {
			const e = all.find((x) => x.id === id);
			if (!e) throw new Error(`demos: ${store} holds no episode ${id} of ${robot}`);
			return e;
		});
	} else {
		chosen = retrieve(all, pick.task, pick.k).map((r) => r.episode);
		if (!chosen.length)
			throw new Error(`demos: no successful episode of ${robot} in ${store} is like ${canonical(pick.task)}`);
	}
	const folder = `${abs.replace(/\.json$/, "")}-frames`;
	const taken = pictures ? framesOf(chosen, pictures, basename(folder)) : undefined;
	if (taken) {
		// Nothing is written beside a file that is there already.
		if (existsSync(abs)) throw exists();
		if (existsSync(folder)) throw new Error(`demos: ${folder} exists; the pictures go to a new folder`);
	}
	const demos: FrozenFile = {
		source: `${chosen.length} episodes of ${robot} frozen from an episode store (episodes.mjs freeze)`,
		examples: chosen.map((e) => {
			const v = verdict(e);
			return {
				id: e.id,
				task: e.task,
				text: [`${v[0].toUpperCase()}${v.slice(1)}:`, ...episodeLines(e)].join("\n"),
				...(taken ? { frames: taken.get(e.id)?.map((f) => f.ref) } : {}),
			};
		}),
	};
	const text = `${JSON.stringify(demos, null, 2)}\n`;
	if (taken) {
		mkdirSync(folder);
		for (const { ref, bytes } of [...taken.values()].flat())
			writeFileSync(join(folder, basename(ref.file)), bytes, { flag: "wx" });
	}
	try {
		writeFileSync(abs, text, { flag: "wx" });
	} catch (e) {
		if ((e as NodeJS.ErrnoException).code === "EEXIST") throw exists();
		throw e;
	}
	return { demos, sha256: sha256(text) };
}
