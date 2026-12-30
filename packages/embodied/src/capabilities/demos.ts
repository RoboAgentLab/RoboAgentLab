/**
 * In-context examples (the registry's `loop/demos`): at the session's first prompt, a section of examples is added to
 * the system prompt, from one of two sources (../infra/episodes.ts).
 *
 * - The episode store (`--demos <k>`, the loop's `demos: retrieved`; `mem/episodes` and `mem/retrieval`): the k earlier
 *   successful episodes of this robot whose task is most like this one, with the tool calls each made. The store is
 *   `--demos-dir`, else the deployment's `dirs.episodes` ($PI_EMBODIED_DIRS_EPISODES); it is filled offline from
 *   recorded sessions (`src/scripts/episodes.mjs add`), so a run reads it and never writes it. No store named, or one
 *   under ~/.pi (by the path as written, where its links lead, or a case-folded spelling) or at a path the system
 *   cannot open, refuses the start as an unusable file does; a store that is empty or does not exist yet runs with no
 *   examples (a flywheel's first run has an empty store).
 * - A demos file (`--demos-file`, `{source, examples: [{id?, task, text, frames?}]}`: a paper's few-shot block, or episodes
 *   frozen from a store with `episodes.mjs freeze`): on its own every example, in file order (`fixed`); with
 *   `--demos <k>` the k most like this task by the store's retrieval (`retrieved`, `mem/retrieval`). Giving
 *   `--demos-dir` too names two sources, and the robot refuses to start (`configError`). So does a file that cannot
 *   be used: missing, not a regular file, not JSON, not of that shape, or under ~/.pi (never read there), since an
 *   eval run without the examples it names is wasted whole. The start's check reads the file before the robot boots,
 *   and that read is what the session's section shows.
 * Retrieval, from either, never takes the same task instance (every task field equal, the seed included). It ranks by the
 * TF-IDF of the task fields; with `--retrieval dense | hybrid` (./recall.ts) by embeddings, or both, of the task fields
 * and an episode's finish summary against this run's task fields and the task in the robot's words, and the record then
 * has `retrieval` and each item's similarities. That ranking is made as the robot starts (`prepare`), so an embedding
 * server that fails stops the run there.
 *
 * An example of a demos file may have pictures (`frames`, ../infra/demo-frames.ts). A system prompt holds text only, so
 * the pictures of the examples shown are the first message of every request of the session's own turns, put there as
 * the request is made: they are no camera frames of this episode, so `--keep-images` neither counts nor stubs them, a
 * compaction or `--stateless` does not drop them, and the session file does not hold them (the record's `frames` and the
 * file's digest name them). A run whose planner is shown no picture refuses a file that has some (`noFrames`).
 *
 * The section is chosen once per session and kept for every later prompt of it, so the planner's prompt does not
 * change mid-episode; MAX_SECTION bounds it, later examples left out first. The result records `demos` {kind: fixed |
 * retrieved, source: store | file, k, examples (how many the source holds), shown (the ids in the section, in order)},
 * with the store's `dir`, `store_episodes` and `retrieved` [{id, score, task, success}] as before the file existed, or
 * the file's `file` and `sha256` (and `retrieved` [{id, score, task}] when retrieving). The file's digest is also the
 * context version's `demos_digest` (../planner/context-version.ts); a store is not versioned and has none. The run's
 * modules include `loop/demos` whenever either is on, `mem/episodes` with the store and `mem/retrieval` when
 * retrieving, whatever was found, so every episode of one configuration lists the same modules. A store the start let
 * through that cannot be read when the first prompt reads it ends nothing: the result records its error and no section
 * is added.
 */

import type { ExtensionAPI } from "@earendil-works/pi-coding-agent";
import { dir as cfgDir } from "../infra/config.ts";
import { type Frame, framesContent } from "../infra/demo-frames.ts";
import {
	checkEpisodes,
	type DemoKind,
	episodePool,
	examplePool,
	readDemoFile,
	readEpisodes,
	renderDemos,
	renderExamples,
	retrieve,
	retrieveExamples,
	taskText,
} from "../infra/episodes.ts";
import { type Ranked, type Ranking, rankTexts } from "../infra/retrieval.ts";
import { episodeQueryText } from "./recall.ts";

/** Where a run's examples came from and how they were chosen (../infra/modules/run.ts reads its modules from it). */
export type DemosUse = { source: "store" | "file"; kind: DemoKind };

type Chosen = {
	section: string;
	digest: string | null;
	record: Record<string, unknown>;
	/** The message with the shown examples' pictures, when they have any. */
	pictures?: ReturnType<typeof framesContent>;
};
/** A demos file as read, or why it cannot be used. */
type FileRead = ReturnType<typeof readDemoFile> | { error: string };

const message = (err: unknown) => (err instanceof Error ? err.message : String(err));
/** The two similarities of an item ranked by embeddings; a TF-IDF ranking has its score alone. */
const similarities = (r: Partial<Ranked>) => ({
	...(r.lexical === undefined ? {} : { lexical: r.lexical }),
	...(r.cosine === undefined ? {} : { cosine: r.cosine }),
});
const NO_STORE = "--demos needs --demos-dir or dirs.episodes";

export function demos(
	pi: ExtensionAPI,
	opts: {
		robot: string;
		task: () => Record<string, string>;
		/** Why this run's planner is shown no picture (`--keep-images 0`, a mode of its own), else undefined. */
		noFrames?: () => string | undefined;
		/** The task in the robot's words, once it is up. */
		language?: () => string | undefined;
		/** How the k most like this task are found when not by TF-IDF alone (./recall.ts). */
		ranking?: () => Ranking | undefined;
	},
) {
	pi.registerFlag("demos", {
		type: "string",
		default: "0",
		description:
			"Add the k earlier successful episodes of this robot most like this task to the prompt (0 = off); with --demos-file, the k examples of the file most like it",
	});
	pi.registerFlag("demos-dir", {
		type: "string",
		default: "",
		description: "The episode store --demos reads (default the deployment's dirs.episodes)",
	});
	pi.registerFlag("demos-file", {
		type: "string",
		default: "",
		description:
			'A file of examples for the prompt ({"source", "examples": [{"id"?, "task", "text", "frames"?}]}): all of them in order, or with --demos k the k most like this task',
	});
	const k = () => {
		const n = Number(pi.getFlag("demos") ?? 0);
		return Number.isInteger(n) && n > 0 ? n : 0;
	};
	const flag = (name: string) => String(pi.getFlag(name) ?? "").trim();
	const file = () => flag("demos-file");
	const store = () => flag("demos-dir") || cfgDir(pi, "episodes");
	const on = () => k() > 0 || file() !== "";
	const twoSources = (): string | undefined =>
		file() && flag("demos-dir")
			? "--demos-file cannot run with --demos-dir: the examples come from the file (with --demos k, the k most like the task); drop one"
			: undefined;
	const tryReadFile = (): FileRead => {
		try {
			return readDemoFile(file());
		} catch (err) {
			return { error: message(err) };
		}
	};
	/**
	 * The read of the demos file the start's check took (configError), kept for the session's first prompt so that the
	 * section is the file the check accepted, even if it changed while the robot booted. A start that does not reach the
	 * check fails and records no examples, so a read left from an earlier session never reaches a result.
	 */
	let checked: FileRead | undefined;
	/**
	 * Why `--demos k` cannot read its store, by the path alone: none named, or one checkEpisodes refuses (under ~/.pi,
	 * or a path the system cannot open). The store is not read here: one that is empty or does not exist yet is no
	 * reason.
	 */
	const storeError = (): string | undefined => {
		const where = store();
		if (!where) return NO_STORE;
		try {
			checkEpisodes(where, opts.robot);
		} catch (err) {
			return message(err);
		}
		return undefined;
	};
	/**
	 * Why the robot must not start with these flags, else undefined: two sources, a demos file that cannot be used, or
	 * `--demos k` without a store it may read. An eval run without the examples it names is wasted whole, so these stop
	 * it here rather than at its prompt.
	 */
	const configError = (): string | undefined => {
		const refused = twoSources();
		if (refused) return refused;
		if (!file()) return k() > 0 ? storeError() : undefined;
		checked = tryReadFile();
		if ("error" in checked) return checked.error;
		const why = checked.demos.examples.some((x) => x.frames.length) ? opts.noFrames?.() : undefined;
		return why ? `demos: ${file()} has pictures, and ${why}` : undefined;
	};
	let chosen: Chosen | undefined;
	/** What `prepare` ranked at the start, by id, best first; undefined where the TF-IDF alone ranks. */
	let ranked: Map<string, Omit<Ranked, "index">> | undefined;

	/** The k items `ranked` holds, with the similarities it has of them. */
	const picked = <T>(pool: T[], idOf: (x: T) => string) => {
		if (!ranked) throw new Error("the examples were not ranked at the start");
		const by = new Map(pool.map((x) => [idOf(x), x]));
		return [...ranked].flatMap(([id, scores]) => (by.has(id) ? [{ item: by.get(id) as T, ...scores }] : []));
	};

	/**
	 * Rank the examples where embeddings or a least similarity do it, for the session's first prompt to show; nothing to
	 * do otherwise. Called once the robot is up. Throws when the store cannot be read or a text not be embedded.
	 */
	async function prepare(): Promise<void> {
		ranked = undefined;
		const how = opts.ranking?.();
		if (!how || k() <= 0) return;
		// With no limit but the TF-IDF's words, the texts are those it always compared.
		const words = how.mode === "lexical";
		const task = opts.task();
		const query = words ? taskText(task) : [taskText(task), opts.language?.() ?? ""].join(" ").trim();
		let items: { id: string; text: string }[];
		if (file()) {
			checked ??= tryReadFile();
			if ("error" in checked) throw new Error(checked.error);
			items = examplePool(checked.demos.examples, task).map((x) => ({ id: x.id, text: taskText(x.task) }));
		} else
			items = episodePool(readEpisodes(store(), opts.robot), task).map((e) => ({
				id: e.id,
				text: words ? taskText(e.task) : episodeQueryText(e),
			}));
		const found = await rankTexts(
			items.map((x) => x.text),
			query,
			k(),
			{ mode: how.mode, minScore: how.minScore, index: how.index(file() || undefined) },
		);
		ranked = new Map(found.map(({ index, ...scores }) => [items[index].id, scores]));
	}

	function fromStore(n: number): Chosen {
		const where = store();
		const record: Record<string, unknown> = {
			kind: "retrieved",
			source: "store",
			k: n,
			dir: where || null,
			store_episodes: 0,
			examples: 0,
			retrieved: [],
			shown: [],
		};
		// Only without the start's check (configError), or after a start it refused, is there no store here.
		if (!where) return { section: "", digest: null, record: { ...record, error: NO_STORE } };
		try {
			const all = readEpisodes(where, opts.robot);
			const how = opts.ranking?.();
			const found = how
				? picked(all, (e) => e.id).map(({ item, ...scores }) => ({ episode: item, ...scores }))
				: retrieve(all, opts.task(), n);
			const { text, shown } = renderDemos(found);
			record.store_episodes = all.length;
			record.examples = all.length;
			if (how) record.retrieval = how.mode;
			record.retrieved = found.map((r) => ({
				id: r.episode.id,
				score: r.score,
				...similarities(r),
				task: r.episode.task,
				success: r.episode.success,
			}));
			record.shown = shown;
			return { section: text, digest: null, record };
		} catch (err) {
			return { section: "", digest: null, record: { ...record, error: message(err) } };
		}
	}

	function fromFile(n: number): Chosen {
		const kind: DemoKind = n > 0 ? "retrieved" : "fixed";
		const record: Record<string, unknown> = {
			kind,
			source: "file",
			k: n,
			file: file(),
			sha256: null,
			examples: 0,
			...(kind === "retrieved" ? { retrieved: [] } : {}),
			shown: [],
		};
		const refused = twoSources();
		if (refused) return { section: "", digest: null, record: { ...record, error: refused } };
		// Without a start's check (a host that does not call configError) the file is read now.
		const read = checked ?? tryReadFile();
		checked = undefined;
		if ("error" in read) return { section: "", digest: null, record: { ...record, error: read.error } };
		const { demos: f, sha256 } = read;
		let use = f.examples;
		if (kind === "retrieved") {
			const how = opts.ranking?.();
			let found: ({ example: (typeof use)[number]; score: number } & Partial<Ranked>)[];
			try {
				found = how
					? picked(f.examples, (x) => x.id).map(({ item, ...scores }) => ({ example: item, ...scores }))
					: retrieveExamples(f.examples, opts.task(), n);
			} catch (err) {
				return { section: "", digest: sha256, record: { ...record, sha256, error: message(err) } };
			}
			if (how) record.retrieval = how.mode;
			record.retrieved = found.map((r) => ({
				id: r.example.id,
				score: r.score,
				...similarities(r),
				task: r.example.task,
			}));
			use = found.map((r) => r.example);
		}
		const { text, shown } = renderExamples(use, kind);
		record.sha256 = sha256;
		record.examples = f.examples.length;
		record.shown = shown;
		// The section numbers its examples in the order picked, and shows the first of them.
		const seen = use.slice(0, shown.length).map((x, i) => ({ n: i + 1, id: x.id, frames: x.frames }));
		const pictures = framesContent(seen);
		if (pictures)
			record.frames = seen.flatMap(({ id, frames }) =>
				frames.map((x: Frame) => ({ example: id, file: x.file, sha256: x.sha256 })),
			);
		return { section: text, digest: sha256, record, pictures };
	}

	// Only the choice is reset: robot.ts runs its start, and with it the check that reads the file, before this
	// handler, and the first prompt uses that read.
	pi.on("session_start", () => {
		chosen = undefined;
	});
	const once = () => {
		chosen ??= file() ? fromFile(k()) : fromStore(k());
		return chosen;
	};
	pi.on("before_agent_start", (event) => {
		if (!on()) return undefined;
		const { section } = once();
		return section ? { systemPrompt: `${event.systemPrompt}\n\n${section}` } : undefined;
	});
	pi.on("context", (event) => {
		if (!on() || !chosen?.pictures) return undefined;
		const first = {
			role: "custom" as const,
			customType: "demo_frames",
			content: chosen.pictures,
			display: false,
			timestamp: event.messages[0]?.timestamp ?? 0,
		};
		return { messages: [first, ...event.messages] };
	});

	return {
		on,
		/** Where the examples come from and how they are chosen; undefined when neither flag is on. */
		use: (): DemosUse | undefined =>
			on() ? { source: file() ? "file" : "store", kind: k() > 0 ? "retrieved" : "fixed" } : undefined,
		/**
		 * Why the robot must not start (two sources, a demos file it cannot use, or --demos k without a store it may
		 * read), else undefined; reads the file.
		 */
		configError,
		prepare,
		/** The SHA-256 of the demos file the section was drawn from (`context_version.demos_digest`), else null. */
		digest: () => (file() ? once().digest : null),
		result: () => (on() ? { demos: once().record } : {}),
	};
}
