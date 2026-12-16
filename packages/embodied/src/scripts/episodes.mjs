#!/usr/bin/env node
/**
 * episodes.mjs add <store> <session dir or file>...
 * episodes.mjs search <store> --robot <name> --task <json> [--k 3] [--all]
 *
 * `mem/episodes` and `mem/retrieval` (src/infra/episodes.ts). `add` reads recorded pi sessions (the session files of each
 * directory, ../infra/session-files.ts, or a file named outright) and stores the episode each records: the robot, the
 * task fields, the environment's verdict, the finish summary and the tool calls on the result's branch. A session that
 * records no single robot result, whose environment or planner failed, or that a person or a replay planned is skipped
 * with its reason. An episode already stored is not written again. One line per session goes to stderr, and the counts
 * to stdout as JSON.
 *
 * `search` prints the --k (3) episodes of --robot most like the task --task (a JSON object of task fields, e.g.
 * {"task": "CartPole-v1", "seed": "4"}) by TF-IDF over the task text, best first, as JSON: what `--demos` would add to a
 * run's prompt (--all: unsuccessful episodes too). The same task instance is never returned. A store is never under
 * ~/.pi. Exit 1 on a usage error, or for `add` when a named path is missing.
 */
import { existsSync, readFileSync, statSync } from "node:fs";
import { resolve } from "node:path";
import { parseArgs } from "node:util";
import { checkStore, episodeFromSession, readEpisodes, retrieve, writeEpisode } from "../infra/episodes.ts";
import { hasSessionHeader, sessionFiles } from "../infra/session-files.ts";

const USAGE =
	"usage: episodes.mjs add <store> <session dir or file>... | episodes.mjs search <store> --robot <name> --task <json> [--k 3] [--all]";

try {
	const { values, positionals } = parseArgs({
		allowPositionals: true,
		options: { robot: { type: "string" }, task: { type: "string" }, k: { type: "string" }, all: { type: "boolean" } },
	});
	const [cmd, store, ...paths] = positionals;
	if (!store || (cmd !== "add" && cmd !== "search")) throw new Error(USAGE);
	checkStore(store);
	if (cmd === "add") {
		if (!paths.length || values.robot || values.task || values.k || values.all) throw new Error(USAGE);
		const counts = { sessions: 0, added: 0, already: 0, skipped: 0 };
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
				const fresh = writeEpisode(store, got.episode);
				counts[fresh ? "added" : "already"]++;
				console.error(`${file}: ${fresh ? "added" : "already stored"} ${got.episode.id}`);
			}
		}
		console.log(JSON.stringify(counts));
	} else {
		if (paths.length || !values.robot || !values.task) throw new Error(USAGE);
		let task;
		try {
			task = JSON.parse(values.task);
		} catch {
			throw new Error("--task must be a JSON object of task fields");
		}
		if (!task || typeof task !== "object" || Array.isArray(task)) throw new Error("--task must be a JSON object of task fields");
		task = Object.fromEntries(Object.entries(task).map(([key, v]) => [key, String(v)]));
		const k = values.k === undefined ? 3 : Number(values.k);
		if (!Number.isInteger(k) || k < 1) throw new Error(`--k must be a whole number >= 1, not ${values.k}`);
		const found = retrieve(readEpisodes(store, values.robot), task, k, !values.all);
		console.log(JSON.stringify(found.map((r) => ({ score: r.score, ...r.episode })), null, 2));
	}
} catch (e) {
	console.error(`episodes: ${e instanceof Error ? e.message : e}`);
	process.exit(1);
}
