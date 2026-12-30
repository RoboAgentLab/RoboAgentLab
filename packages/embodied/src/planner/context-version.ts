/**
 * The context version record (OpenETA's openeta-for-codex episode metadata): what the planner's
 * context was built from, so two results can be told apart when a prompt, template or memory file
 * changed between them. ../robot.ts writes it into every `robot_result` (as `context_version`) and
 * as a `context_version` session entry; eval scripts copy it into result.json as data, never into
 * the configuration key.
 *
 *   system_prompt_sha256  SHA-256 of the system prompt pi sent (after toolSections and every
 *                         extension's rewrite), at the episode's first agent start; a later start
 *                         with another prompt (an exploration continuation) adds `system_prompts_sha256`
 *   templates             { "<stable id>": sha256 } (templateId: robot or mode + file name) of every template (SYSTEM.md, explore.md,
 *                         distil.md, memory-*.md, the code/units prompts, closed-loop.md) the loaded
 *                         extensions read through `template`, less the ones this episode's mode does not use
 *   memory_files          { "<path under the memory corpus>": sha256 } of the memory files the agent read
 *   memory_digest         the digest of the memory library at the session's start, as its `memory` record would have it
 *                         (../infra/libraries.ts: every file but `_internal/`), or null without memory
 *   flash_plans_digest    the digest of the program library a Flash replay read (dirs.flash_plans, or the one file
 *                         --flash-plan names), as its `skill` record would have it; null for a plan from the memory
 *                         library (whose digest is memory_digest) and without a replay
 *   demos_digest          the SHA-256 of the demos file the prompt's examples were drawn from (--demos-file,
 *                         ../capabilities/demos.ts, as the start read it; a file it cannot read stops the robot there);
 *                         null without one and for the episode store, which is not versioned. A field of its own rather
 *                         than a template: the templates are registered for the whole process, so a file registered
 *                         there would be named by every later session's `templates`, with examples or without
 *   preferences_digest    the digest of the user's preferences as the session's start read them (--preferences,
 *                         ../infra/preferences.ts: the canonical JSON of the file's user and entries; a
 *                         remember_preference call later in the session does not change it). The field is there only
 *                         with --preferences, so a run without the flag records what it did before the field existed
 *   harness_digest        the digest of the harness folder the session's start read (--harness, ../infra/harness.ts), as
 *                         its `harness` record would have it. There only with --harness, and a field of its own rather
 *                         than a template, for the reasons given above
 *   skills_digest         the digest of the skill library the session's start read (--skill-library,
 *                         ../infra/skill-library.ts), as its `skill` record would have it. There only with the flag
 *   operator_answers_digest  the digest of the scripted operator's answers as the session's start read them
 *                         (--operator-answers, ../infra/operator-answers.ts). There only with the flag, as above
 *   verify_checks_digest  the digest of the checks of a finish and of subgoals as the session's start read them
 *                         (--verify-checks, ../infra/verify-checks.ts). There only with the flag, as above
 *   retrieval_digest      the embedding model's id and the episode store's texts as the session's start read them
 *                         (--recall, --retrieval dense | hybrid, ../capabilities/recall.ts). There only with them
 *   detector_digest       what finds the objects the planner names: the provider, its model's id and thresholds, and the
 *                         SAM 3 that cuts the masks (--detector, ../primitives/detector.ts). There only with the flag
 *   spatial_digest        what is kept of the camera views: the parts, the voxel, and the sha256 of the loaded map and of
 *                         each known shape (--spatial, ../primitives/spatial.ts). There only with the flag
 *   roles_digest          the --roles file's (./roles.ts), as the session's start read it. There only when it holds a team
 *                         or a role with tools of its own
 *   code_api_digest       the primitive registry's digest (../primitives/registry.ts), or null
 *   git_commit            `git rev-parse HEAD` of the package's checkout, "unknown" outside one
 *   git_dirty             whether that checkout has uncommitted changes to tracked files (null outside one)
 *   planner_models        the "provider/id" of every model that answered the planner, in order of first use
 */

import { execFileSync } from "node:child_process";
import { createHash } from "node:crypto";
import { readFileSync } from "node:fs";
import { basename, relative } from "node:path";
import { fileURLToPath } from "node:url";

/** Session entry with the record (see above). */
export const CONTEXT_VERSION_ENTRY = "context_version";
const SRC = fileURLToPath(new URL("..", import.meta.url));

export const sha256 = (s: string | Buffer) => createHash("sha256").update(s).digest("hex");

/** Every template read through `template`, by its stable id (`templateId`). */
const templates = new Map<string, string>();

/**
 * A template's stable id: its owner (the robot, or the code/units mode) and its file name, the
 * same before and after the src/ re-layering (ef525e14b moved robots/, modes/, planner/ under
 * src/): "libero/SYSTEM.md", "libero/compact/memory-hf.md", "code/SYSTEM.md", "units/SYSTEM.md",
 * and "closed-loop.md" for the shared rules (the path under src/ without its layer directory). Accepts a path under src/ in either layout, so records keyed by the new paths
 * (written between the re-layering and this id) map onto the same ids.
 */
export function templateId(path: string): string {
	const parts = path.split("\\").join("/").split("/").filter(Boolean);
	if (["robots", "modes", "planner", "capabilities"].includes(parts[0] ?? "")) parts.shift();
	return parts.join("/");
}

/** A record's `templates` with every key as a stable id (for comparing results across layouts). */
export function normalizeTemplates(templates: Record<string, string>): Record<string, string> {
	return Object.fromEntries(Object.entries(templates).map(([k, v]) => [templateId(k), v]));
}

/** Read a prompt template (a URL next to the module, as `new URL("../SYSTEM.md", import.meta.url)`) and register its digest. */
export function template(url: URL): string {
	const path = fileURLToPath(url);
	const text = readFileSync(path, "utf8");
	templates.set(templateId(relative(SRC, path)), sha256(text));
	return text;
}

/** What the episode uses, for picking its templates out of the registry. */
export type TemplateUse = { explore: boolean; memoryProfile?: string; code: boolean; units: boolean };

/**
 * The registered templates this episode uses: explore.md and distil.md only when exploring, a
 * memory-<profile>.md only for that profile (memory.md with any), code/SYSTEM.md and units/SYSTEM.md
 * only in their mode; every other template (a robot's SYSTEM*.md, closed-loop.md) always.
 */
export function usedTemplates(use: TemplateUse): Record<string, string> {
	const out: Record<string, string> = {};
	for (const [path, digest] of [...templates].sort(([a], [b]) => a.localeCompare(b))) {
		const name = basename(path);
		if ((name === "explore.md" || name === "distil.md") && !use.explore) continue;
		const mem = /^memory(?:-(\w+))?\.md$/.exec(name);
		if (mem && (use.memoryProfile === undefined || (mem[1] !== undefined && mem[1] !== use.memoryProfile))) continue;
		if (path === "code/SYSTEM.md" && !use.code) continue;
		if (path === "units/SYSTEM.md" && !use.units) continue;
		out[path] = digest;
	}
	return out;
}

let commit: string | undefined;
/** `git rev-parse HEAD` of the checkout holding this package (resolved once), "unknown" when it is not one. */
export function gitCommit(): string {
	if (commit === undefined) {
		try {
			commit = execFileSync("git", ["-C", SRC, "rev-parse", "HEAD"], {
				encoding: "utf8",
				timeout: 5_000,
				stdio: ["ignore", "pipe", "ignore"],
			}).trim();
			if (!/^[0-9a-f]{40,64}$/.test(commit)) commit = "unknown";
		} catch {
			commit = "unknown";
		}
	}
	return commit;
}

let dirty: boolean | null | undefined;
/** Whether the checkout holding this package has uncommitted changes to tracked files (resolved once); null outside one. */
export function gitDirty(): boolean | null {
	if (dirty === undefined) {
		try {
			const out = execFileSync("git", ["-C", SRC, "status", "--porcelain", "--untracked-files=no"], {
				encoding: "utf8",
				timeout: 5_000,
				stdio: ["ignore", "pipe", "ignore"],
			});
			dirty = out.trim().length > 0;
		} catch {
			dirty = null;
		}
	}
	return dirty;
}
