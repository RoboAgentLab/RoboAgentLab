/**
 * Retrieved demonstrations (`--demos <k>`, the loop's `demos: retrieved`; the registry's `mem/episodes` and
 * `mem/retrieval`): at the session's first prompt, the k earlier successful episodes of this robot whose task is most
 * like this one (../infra/episodes.ts) are added to the system prompt as a section listing the tool calls each made.
 * The store is `--demos-dir`, else the deployment's `dirs.episodes` ($PI_EMBODIED_DIRS_EPISODES); it is filled offline
 * from recorded sessions (`src/scripts/episodes.mjs add`), so a run reads it and never writes it. The same task
 * instance (every task field equal, the seed included) is never retrieved.
 *
 * The section is chosen once per session and kept for every later prompt of it, so the planner's prompt does not
 * change mid-episode. The result records `demos` {k, dir, store_episodes, retrieved: [{id, score, task, success}]},
 * and the run's modules include `mem/episodes` and `mem/retrieval` whenever --demos is above 0, retrieved or not, so
 * every episode of one configuration lists the same modules. A store that cannot be read ends nothing: the result
 * records its error and no section is added.
 */

import type { ExtensionAPI } from "@earendil-works/pi-coding-agent";
import { dir as cfgDir } from "../infra/config.ts";
import { type Retrieved, readEpisodes, renderDemos, retrieve } from "../infra/episodes.ts";

export function demos(pi: ExtensionAPI, opts: { robot: string; task: () => Record<string, string> }) {
	pi.registerFlag("demos", {
		type: "string",
		default: "0",
		description: "Add the k earlier successful episodes of this robot most like this task to the prompt (0 = off)",
	});
	pi.registerFlag("demos-dir", {
		type: "string",
		default: "",
		description: "The episode store --demos reads (default the deployment's dirs.episodes)",
	});
	const k = () => {
		const n = Number(pi.getFlag("demos") ?? 0);
		return Number.isInteger(n) && n > 0 ? n : 0;
	};
	const store = () => String(pi.getFlag("demos-dir") ?? "").trim() || cfgDir(pi, "episodes");
	let chosen: { section: string; record: Record<string, unknown> } | undefined;

	function choose() {
		const n = k();
		const where = store();
		const record: Record<string, unknown> = { k: n, dir: where || null, store_episodes: 0, retrieved: [] };
		if (!where) return { section: "", record: { ...record, error: "--demos needs --demos-dir or dirs.episodes" } };
		try {
			const all = readEpisodes(where, opts.robot);
			const found: Retrieved[] = retrieve(all, opts.task(), n);
			record.store_episodes = all.length;
			record.retrieved = found.map((r) => ({
				id: r.episode.id,
				score: r.score,
				task: r.episode.task,
				success: r.episode.success,
			}));
			return { section: renderDemos(found), record };
		} catch (err) {
			return { section: "", record: { ...record, error: err instanceof Error ? err.message : String(err) } };
		}
	}

	pi.on("session_start", () => {
		chosen = undefined;
	});
	const once = () => {
		chosen ??= choose();
		return chosen;
	};
	pi.on("before_agent_start", (event) => {
		if (!k()) return undefined;
		const { section } = once();
		return section ? { systemPrompt: `${event.systemPrompt}\n\n${section}` } : undefined;
	});

	return {
		on: () => k() > 0,
		result: () => (k() > 0 ? { demos: once().record } : {}),
	};
}
