/**
 * The stored policy a new training may start from: of the `checkpoint` records that fit, the one whose task reads most
 * like the new one. OMNI-EPIC (af2a3c6) resumes each task's training from the checkpoint of the single most similar task
 * in its archive, by an embedding of the environments' code, and archives only tasks that were learnt. Here the
 * likeness is the TF-IDF cosine (./retrieval.ts) of the new task's words and a record's: the instruction its checker was
 * written for, and its reward program.
 *
 * A record fits when the trainer can start from its policy as it is: made by `ppo-numpy` for the same environment id, the
 * same spaces and the same width, with its file still where the job wrote it and unchanged. One its own checker passed
 * on fewer episodes than `advance` was not learnt and is left out; one no checker judged is taken.
 */

import { createHash } from "node:crypto";
import { existsSync, readFileSync } from "node:fs";
import { join } from "node:path";
import { listArtifacts } from "./records.ts";
import { rankTexts } from "./retrieval.ts";
import type { Training } from "./rl-train.ts";

export type Wanted = {
	task: string;
	env: string;
	spaces: { obs_dim: number; kind: string; act_dim: number };
	hidden: number;
	advance: number;
};

export async function nearestPolicy(
	store: string,
	wanted: Wanted,
): Promise<{ file: string; sha256: string; record: string } | null> {
	const text = new Map<string, string>(); // a reward record's or a checker's words, by record id or program digest
	for (const r of listArtifacts(store, "reward")) text.set(r.id, (r.body as { source: string }).source);
	for (const r of listArtifacts(store, "checker")) {
		const b = r.body as { sha256: string; instruction: string };
		text.set(b.sha256, b.instruction);
	}
	const fits: { file: string; sha256: string; record: string; text: string }[] = [];
	for (const r of listArtifacts(store, "checkpoint")) {
		const t = r.body as Partial<Training>;
		if (t.trainer !== "ppo-numpy" || t.env !== wanted.env || t.config?.hidden !== wanted.hidden) continue;
		if ((["obs_dim", "kind", "act_dim"] as const).some((k) => t.spaces?.[k] !== wanted.spaces[k])) continue;
		if (t.checker && t.checker.checker_rate < wanted.advance) continue;
		if (!r.produced_by.run || !t.policy) continue;
		const file = join(r.produced_by.run, t.policy.file);
		if (!existsSync(file) || createHash("sha256").update(readFileSync(file)).digest("hex") !== t.policy.sha256)
			continue;
		const words = [t.checker ? text.get(t.checker.sha256) : undefined, ...r.parents.map((p) => text.get(p))];
		fits.push({ file, sha256: t.policy.sha256, record: r.id, text: words.filter(Boolean).join("\n") });
	}
	const [best] = await rankTexts(
		fits.map((f) => f.text),
		wanted.task,
		1,
		{ mode: "lexical" },
	);
	if (!best) return null;
	const { file, sha256, record } = fits[best.index];
	return { file, sha256, record };
}
