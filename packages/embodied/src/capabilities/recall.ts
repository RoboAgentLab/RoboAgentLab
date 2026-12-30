/**
 * How a run searches what earlier runs left (`mem/retrieval`, ../infra/retrieval.ts), and the tool with which the planner
 * searches it itself.
 *
 * `--retrieval lexical | dense | hybrid` is how `--demos <k>` ranks its examples and how `recall` ranks everything;
 * `--retrieval-min-score` is the similarity below which nothing is returned. Dense and hybrid need the embedding server
 * (`services.embed`), or with `--embedding-model` an API at that address: the robot does not start when it does not
 * answer, and does not start either when nothing in the run would be ranked by it.
 *
 * `--recall` adds `recall(query, from, k?)`: the texts most like the planner's own words, whole, from
 * - `lessons`   the notes of the run's memory library (global/ and suite/, the files the planner may read anyway),
 *   by title, when they apply and body; not with memory off;
 * - `episodes`  the store `--demos-dir` or `dirs.episodes` names: this robot's successful episodes, by task fields and
 *   finish summary, never the same task instance;
 * - `skills`    the tools of the run's `--harness`, by name and source, and the skills of its `--skill-library`.
 * It looks at the libraries as they are at the call, reads nothing else and writes nothing but the vectors kept beside
 * the store (never in a memory library, which the vectors of its notes are kept in memory for). A failed embedding is
 * the call's error; it is never answered from the words alone instead.
 *
 * Records: a `robot_recall` entry per call (the query, the corpus, what was returned with its scores); in the result
 * `retrieval` {mode, min_score, embedding, index, recalls}; `context_version.retrieval_digest`, over the embedding model
 * and the episode store's texts at the start: a memory library, a harness and a demos file have digests of their own there. Without the
 * flags none of this exists.
 */

import { readdirSync, readFileSync } from "node:fs";
import { join } from "node:path";
import type { ExtensionAPI } from "@earendil-works/pi-coding-agent";
import { Type } from "typebox";
import { dir as cfgDir, service } from "../infra/config.ts";
import { checkEpisodes, type Episode, episodePool, episodeText, readEpisodes, taskText } from "../infra/episodes.ts";
import type { HarnessTool } from "../infra/harness.ts";
import { digestOf } from "../infra/records.ts";
import {
	apiEmbedder,
	corpusDigest,
	type Embedder,
	KEY_ENV,
	type Ranking,
	RETRIEVAL_MODES,
	type RetrievalMode,
	rankTexts,
	serviceEmbedder,
	VectorIndex,
	vectorsBeside,
} from "../infra/retrieval.ts";
import { StringEnum } from "../string-enum.ts";
import { SCOPES, splitFrontmatter, str } from "./memory/corpus.ts";

export const RECALL_TOOL = "recall";
export const RECALL_ENTRY = "robot_recall";
export const RECALL_FROM = ["lessons", "episodes", "skills"] as const;
export type RecallFrom = (typeof RECALL_FROM)[number];
export const MAX_RECALL = 10;
export const DEFAULT_RECALL = 3;
/** The most characters one call returns; a text that would pass it is cut, and those after it are left out. */
export const MAX_RECALL_CHARS = 12_000;
export const MAX_QUERY = 1000;

export const RECALL_TOOL_SCHEMA = {
	name: RECALL_TOOL,
	description:
		"Search what earlier runs left and get the best matches in full: lessons (notes in the memory library), episodes (earlier successful episodes of this robot on other task instances, with the calls they made) or skills (this run's own tools, by their source). Describe what you need in a sentence. It looks at records, not at the scene, and moves nothing: what worked then may not fit now, so check it against what you observe.",
	parameters: Type.Object({
		query: Type.String({ description: "What you are looking for, e.g. 'grasp a mug whose handle faces away'" }),
		from: StringEnum([...RECALL_FROM], { description: "Which library to search" }),
		k: Type.Optional(
			Type.Integer({ minimum: 1, maximum: MAX_RECALL, description: `How many matches (default ${DEFAULT_RECALL})` }),
		),
	}),
};

/** One text of a library: what it is searched by, and what a match returns. */
export type Item = { id: string; text: string; shown: string };

/** The notes of a memory library: every Markdown file in global/ and suite/, frontmatter or not. */
export function lessonItems(root: string): Item[] {
	return SCOPES.flatMap((scope) => {
		let names: string[];
		try {
			// Regular files only: a link could lead out of the library, which the memory guard does not let the planner read.
			names = readdirSync(join(root, scope), { withFileTypes: true })
				.filter((e) => e.isFile() && e.name.endsWith(".md"))
				.map((e) => e.name)
				.sort();
		} catch {
			return [];
		}
		return names.map((name) => {
			const raw = readFileSync(join(root, scope, name), "utf8");
			let text = raw;
			try {
				const { meta, body } = splitFrontmatter(raw);
				text = [str(meta.title), str(meta.applies_when), body].map((s) => s.trim()).join("\n");
			} catch {}
			return { id: `${scope}/${name}`, text: text.trim(), shown: raw.trim() };
		});
	}).filter((x) => x.text !== "");
}

/** What a robot's episodes are searched by: the task fields and the finish summary, which says it in words. */
export const episodeQueryText = (e: Episode) => [taskText(e.task), e.summary ?? ""].join(" ").trim();
export const episodeItems = (episodes: Episode[]): Item[] =>
	episodes.map((e) => ({ id: e.id, text: episodeQueryText(e), shown: episodeText(e) }));

export const skillItems = (tools: readonly HarnessTool[]): Item[] =>
	tools.map((t) => ({ id: t.name, text: `${t.name.replaceAll("_", " ")}\n${t.source}`, shown: t.source.trim() }));

/** The matches as one call returns them, at most MAX_RECALL_CHARS characters. */
export function clipped(texts: string[]): string[] {
	const out: string[] = [];
	let left = MAX_RECALL_CHARS;
	for (const t of texts) {
		if (left <= 0) break;
		out.push(t.length > left ? `${t.slice(0, left)}\n(cut: ${t.length - left} more characters)` : t);
		left -= t.length;
	}
	return out;
}

const message = (e: unknown) => (e instanceof Error ? e.message : String(e));

export type RecallOptions = {
	robot: string;
	task: () => Record<string, string>;
	step: () => number | undefined;
	/** The run's memory library, when it has one it may read. */
	memory: () => string | undefined;
	/** The tools of the run's harness. */
	skills: () => readonly HarnessTool[];
	/** The skills of the run's library (./skill-library.ts), and whether its find_skills ranks them. */
	library?: () => Item[];
	finds?: () => boolean;
	/** Where --demos ranks its examples from in this run; undefined when it ranks none. */
	demos: () => "store" | "file" | undefined;
};

export function recall(pi: ExtensionAPI, o: RecallOptions) {
	pi.registerFlag("retrieval", {
		type: "string",
		default: "lexical",
		description: `How --demos <k> and --recall rank: ${RETRIEVAL_MODES.join(" | ")} (dense and hybrid need the embedding server, services.embed)`,
	});
	pi.registerFlag("retrieval-min-score", {
		type: "string",
		default: "",
		description:
			"The similarity (-1 to 1) below which --demos <k> and --recall return nothing: the embeddings' cosine with --retrieval dense | hybrid, else the TF-IDF cosine ('' = no limit)",
	});
	pi.registerFlag("embedding-model", {
		type: "string",
		default: "",
		description: `Take the embeddings from an OpenAI-compatible API at services.embed (http://.../v1), by this model name, with the key in $${KEY_ENV} ('' = the local embedding server)`,
	});
	pi.registerFlag("recall", {
		type: "boolean",
		default: false,
		description: `Add ${RECALL_TOOL}: the planner searches the memory library, the episode store and the harness's tools by a query`,
	});
	const flag = (name: string) => String(pi.getFlag(name) ?? "").trim();
	const on = () => pi.getFlag("recall") === true;
	const mode = () => (flag("retrieval") || "lexical") as RetrievalMode;
	const embeds = () => mode() !== "lexical";
	const minScore = () => (flag("retrieval-min-score") ? Number(flag("retrieval-min-score")) : undefined);
	const store = () => flag("demos-dir") || cfgDir(pi, "episodes");

	let embedder: Embedder | undefined;
	let indexes = new Map<string, VectorIndex>();
	let digest: string | undefined;
	let calls: Record<string, number> = {};
	let failed = 0;
	let registered = false;

	/** Why the robot must not start with these flags, else undefined. */
	function configError(): string | undefined {
		embedder = undefined;
		digest = undefined;
		indexes = new Map();
		if (!(RETRIEVAL_MODES as readonly string[]).includes(mode()))
			return `--retrieval is one of ${RETRIEVAL_MODES.join(", ")}, not ${JSON.stringify(mode())}`;
		const min = minScore();
		if (min !== undefined && !(min >= -1 && min <= 1)) return "--retrieval-min-score is a number from -1 to 1";
		if (flag("embedding-model") && !embeds()) return "--embedding-model needs --retrieval dense or hybrid";
		if ((embeds() || min !== undefined) && !o.demos() && !on() && !o.finds?.())
			return `--${embeds() ? `retrieval ${mode()}` : "retrieval-min-score"} ranks nothing here: give --demos <k> or --recall, or a --skill-library large enough to be searched`;
		if (embeds() && !service(pi, "embed"))
			return `--retrieval ${mode()} needs services.embed: the embedding server's address`;
		if (on() && store())
			try {
				checkEpisodes(store(), o.robot);
			} catch (err) {
				return message(err);
			}
		return undefined;
	}

	const successes = () => (store() ? readEpisodes(store(), o.robot).filter((e) => e.success) : []);
	const items: Record<RecallFrom, () => Item[] | undefined> = {
		lessons: () => {
			const root = o.memory();
			return root === undefined ? undefined : lessonItems(root);
		},
		episodes: () => (store() ? episodeItems(episodePool(successes(), o.task())) : undefined),
		skills: () => {
			const all = [...skillItems(o.skills()), ...(o.library?.() ?? [])];
			return all.length ? all : undefined;
		},
	};
	const libraries = () => RECALL_FROM.filter((f) => (f === "episodes" ? store() !== "" : items[f]() !== undefined));

	/** The index that keeps a library's vectors at `beside`, or in memory; undefined where no embedding is used. */
	function indexOf(name: string, beside?: string): VectorIndex | undefined {
		if (!embeds()) return undefined;
		if (!embedder) throw new Error("the embedding server was not reached at the start");
		let at = indexes.get(name);
		if (!at) {
			at = new VectorIndex(embedder, beside ? vectorsBeside(beside) : undefined);
			indexes.set(name, at);
		}
		return at;
	}
	const storeIndex = () => indexOf("episodes", store() ? join(store(), o.robot) : undefined);

	/** Reach the embedding server (dense, hybrid) and fix what the session's digest says. Throws when it cannot. */
	async function start(): Promise<void> {
		calls = {};
		failed = 0;
		if (!embeds() && !on()) return;
		if (on() && !libraries().length)
			throw new Error(
				"--recall has nothing to search: no memory library, no episode store (--demos-dir), no harness with tools and no skill library",
			);
		if (embeds()) {
			const url = service(pi, "embed");
			try {
				embedder = flag("embedding-model")
					? apiEmbedder(url, flag("embedding-model"), process.env[KEY_ENV]?.trim())
					: await serviceEmbedder(url);
				// An API is asked once: its address, key and model are wrong now or at the planner's first call.
				if (flag("embedding-model")) await embedder.embed(["ready?"], "query");
			} catch (err) {
				throw new Error(
					`--retrieval ${mode()}: ${message(err)}; start it with --serve-models embed, or rank by words (--retrieval lexical)`,
				);
			}
		}
		digest = digestOf({
			embedding: embedder?.id ?? null,
			episodes: store() && (on() || o.demos() === "store") ? corpusDigest(successes().map(episodeQueryText)) : null,
		});
	}

	function register() {
		if (registered) return;
		registered = true;
		pi.registerTool({
			...RECALL_TOOL_SCHEMA,
			label: RECALL_TOOL,
			executionMode: "sequential",
			async execute(_id, p: { query: string; from: RecallFrom; k?: number }, signal) {
				const query = String(p.query ?? "").trim();
				const k = p.k ?? DEFAULT_RECALL;
				const reply = (r: Record<string, unknown>) => ({
					content: [{ type: "text" as const, text: JSON.stringify(r) }],
					details: r,
				});
				const refuse = (error: string) => {
					failed++;
					pi.appendEntry(RECALL_ENTRY, { step: o.step() ?? null, from: p.from, query, k, error });
					return reply({ error });
				};
				if (!query || query.length > MAX_QUERY) return refuse(`query must be 1 to ${MAX_QUERY} characters`);
				try {
					const pool = items[p.from]?.();
					if (!pool) return refuse(`this run has no ${p.from} library; it has ${libraries().join(", ")}`);
					const index = p.from === "episodes" ? storeIndex() : indexOf(p.from);
					const found = await rankTexts(
						pool.map((x) => x.text),
						query,
						k,
						{ mode: mode(), minScore: minScore(), index, signal },
					);
					calls[p.from] = (calls[p.from] ?? 0) + 1;
					const texts = clipped(found.map((r) => pool[r.index].shown));
					const matches = found
						.slice(0, texts.length)
						.map(({ index: i, ...scores }) => ({ id: pool[i].id, ...scores }));
					pi.appendEntry(RECALL_ENTRY, {
						step: o.step() ?? null,
						from: p.from,
						query,
						k,
						searched: pool.length,
						matches,
					});
					return reply({
						searched: pool.length,
						matches: matches.map((m, i) => ({ id: m.id, score: m.score, text: texts[i] })),
						...(matches.length ? {} : { note: "nothing recorded is close to this; go by what you observe" }),
					});
				} catch (err) {
					return refuse(message(err));
				}
			},
		});
	}

	return {
		on,
		/** Whether the run uses embeddings from the local server (--serve-models all starts it then). */
		local: () => embeds() && !flag("embedding-model"),
		configError,
		start,
		tools(): string[] {
			if (!on()) return [];
			register();
			return [RECALL_TOOL];
		},
		/** Rank `items` as the run ranks everything; `name` is the library whose vectors are kept for the session. */
		search: (name: string, items: Item[], query: string, k: number, signal?: AbortSignal) =>
			rankTexts(
				items.map((x) => x.text),
				query,
				k,
				{ mode: mode(), minScore: minScore(), index: indexOf(name), signal },
			),
		/** Whether the planner may search an episode store. */
		episodes: () => on() && store() !== "",
		/** How --demos ranks its examples: undefined for the TF-IDF it always used, with no limit. */
		demos: (): Ranking | undefined =>
			embeds() || minScore() !== undefined
				? {
						mode: mode(),
						minScore: minScore(),
						index: (file) => (file === undefined ? storeIndex() : indexOf("demos", file)),
					}
				: undefined,
		/** `context_version.retrieval_digest`; undefined without the flags. */
		digest: () => digest,
		/** The result's `retrieval`; none without the flags. */
		result(): Record<string, unknown> {
			if (!embeds() && !on() && minScore() === undefined) return {};
			const index = Object.fromEntries([...indexes].map(([name, x]) => [name, { ...x.stats }]));
			return {
				retrieval: {
					mode: mode(),
					min_score: minScore() ?? null,
					embedding: embedder?.id ?? null,
					...(embeds() ? { index } : {}),
					...(on() ? { recalls: { ...calls }, recall_errors: failed } : {}),
				},
			};
		},
	};
}
