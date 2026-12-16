#!/usr/bin/env node
/**
 * episodes.mjs add <store> <session dir or file>...
 * episodes.mjs search <store> --robot <name> --task <json> [--k 3] [--all]
 * episodes.mjs freeze <store> --robot <name> (--ids <id>,<id>... | --task <json> [--k 3]) --out <file>
 *
 * `mem/episodes` and `mem/retrieval` (src/infra/episodes.ts). `add` reads recorded pi sessions (the session files of each
 * directory, ../infra/session-files.ts, or a file named outright) and stores the episode each records: the robot, the
 * task fields, the environment's verdict, the finish summary and the tool calls on the result's branch. A session that
 * records no single robot result, whose environment or planner failed, or that a person or a replay planned is skipped
 * with its reason. A session already stored (by its file's digest, whatever the id) is not written again, and its line
 * names the id it is stored under. One line per session goes to stderr, and the counts to stdout as JSON.
 *
 * `search` prints the --k (3) episodes of --robot most like the task --task (a JSON object of task fields, e.g.
 * {"task": "CartPole-v1", "seed": "4"}) by TF-IDF over the task text, best first, as JSON: what `--demos` would add to a
 * run's prompt (--all: unsuccessful episodes too). The same task instance is never returned.
 *
 * `freeze` writes episodes of --robot as a demos file for `--demos-file` (`loop/demos`): those --ids names, in that
 * order, or the --k (3) that `search` prints for --task. Each example is the episode's id, its task fields and what
 * `--demos` shows of it (the verdict, the calls in order, the summary). The file's path, digest and example ids go to
 * stdout as JSON. --out is never overwritten.
 *
 * A store, and --out, are never under ~/.pi. Exit 1 on a usage error, for `add` when a named path is missing, and for
 * `freeze` when an episode is not in the store or --out cannot be written.
 */
import { existsSync, readFileSync, statSync } from "node:fs";
import { resolve } from "node:path";
import { parseArgs } from "node:util";
import {
	checkStore,
	episodeFromSession,
	episodeWriter,
	freezeEpisodes,
	readEpisodes,
	retrieve,
} from "../infra/episodes.ts";
import { hasSessionHeader, sessionFiles } from "../infra/session-files.ts";

const USAGE =
	"usage: episodes.mjs add <store> <session dir or file>... | episodes.mjs search <store> --robot <name> --task <json> [--k 3] [--all] | episodes.mjs freeze <store> --robot <name> (--ids <id>,<id>... | --task <json> [--k 3]) --out <file>";

/** --task: a JSON object of task fields, each value as a string. */
function taskOf(json) {
	let task;
	try {
		task = JSON.parse(json);
	} catch {
		throw new Error("--task must be a JSON object of task fields");
	}
	if (!task || typeof task !== "object" || Array.isArray(task)) throw new Error("--task must be a JSON object of task fields");
	return Object.fromEntries(Object.entries(task).map(([key, v]) => [key, String(v)]));
}

/** --k: a whole number of at least 1, 3 when not given. */
function kOf(value) {
	const k = value === undefined ? 3 : Number(value);
	if (!Number.isInteger(k) || k < 1) throw new Error(`--k must be a whole number >= 1, not ${value}`);
	return k;
}

try {
	const { values, positionals } = parseArgs({
		allowPositionals: true,
		options: {
			robot: { type: "string" },
			task: { type: "string" },
			k: { type: "string" },
			all: { type: "boolean" },
			ids: { type: "string" },
			out: { type: "string" },
		},
	});
	const [cmd, store, ...paths] = positionals;
	if (!store || !["add", "search", "freeze"].includes(cmd)) throw new Error(USAGE);
	checkStore(store);
	const freezing = values.ids !== undefined || values.out !== undefined;
	if (cmd === "add") {
		if (!paths.length || values.robot || values.task || values.k || values.all || freezing) throw new Error(USAGE);
		const counts = { sessions: 0, added: 0, already: 0, skipped: 0 };
		const write = episodeWriter(store);
		for (const p of paths) {
			const abs = resolve(p);
			if (!existsSync(abs)) throw new Error(`${p} does not exist`);
			const files = statSync(abs).isDirectory() ? sessionFiles(abs) : hasSessionHeader(abs) ? [abs] : [];
			if (!statSync(abs).isDirectory() && !files.length) console.error(`${p}: skipped: not a pi session file`);
			for (const file of files) {
				counts.sessions++;
				const got = episodeFromSession(readFileSync(file, "utf8"), file);
				if ("skip" in got) {
					counts.skipped++;
					console.error(`${file}: skipped: ${got.skip}`);
					continue;
				}
				const { added, id } = write(got.episode);
				counts[added ? "added" : "already"]++;
				console.error(`${file}: ${added ? "added" : "already stored"} ${id}`);
			}
		}
		console.log(JSON.stringify(counts));
	} else if (cmd === "search") {
		if (paths.length || !values.robot || !values.task || freezing) throw new Error(USAGE);
		const task = taskOf(values.task);
		const k = kOf(values.k);
		const found = retrieve(readEpisodes(store, values.robot), task, k, !values.all);
		console.log(JSON.stringify(found.map((r) => ({ score: r.score, ...r.episode })), null, 2));
	} else {
		// Exactly one of --ids and --task; --k goes with --task.
		const byIds = values.ids !== undefined;
		if (paths.length || !values.robot || !values.out || values.all || byIds === (values.task !== undefined))
			throw new Error(USAGE);
		if (byIds && values.k !== undefined) throw new Error(USAGE);
		const pick = byIds
			? {
					ids: values.ids
						.split(",")
						.map((s) => s.trim())
						.filter(Boolean),
				}
			: { task: taskOf(values.task), k: kOf(values.k) };
		const { demos, sha256 } = freezeEpisodes(store, values.robot, pick, values.out);
		console.log(JSON.stringify({ out: resolve(values.out), sha256, examples: demos.examples.map((e) => e.id) }));
	}
} catch (e) {
	console.error(`episodes: ${e instanceof Error ? e.message : e}`);
	process.exit(1);
}
