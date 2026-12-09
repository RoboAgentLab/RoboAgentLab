import { mkdirSync, mkdtempSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";

/** A LIBERO-like result.json; `over` replaces fields (a nested object whole). */
export function result(over: Record<string, unknown> = {}): Record<string, unknown> {
	return {
		robot: "libero",
		suite: "libero_spatial",
		task: 0,
		seed: 0,
		status: "success",
		terminated: true,
		claimed: "success",
		env_steps: 100,
		turns: 5,
		tool_calls: 10,
		cost_usd: 0.01,
		planner_tokens: { input: 1000, output: 100 },
		planner: "model",
		model: "selfhost/qwen3.5-4b",
		thinking: "low",
		params: {
			"max-turns": "30",
			"keep-images": "1",
			task: "0",
			seed: "0",
			suite: "libero_spatial",
			deployment: "lab",
		},
		modules: ["mem/history", "env/libero", "act/tools"],
		aux_models: { vdm: null, verify: null, attach: null },
		context_version: { git_commit: "abc123", git_dirty: false, templates: { "closed-loop.md": "d89" } },
		exit_code: 0,
		...over,
	};
}

/** An eval dir with one cell per entry (the key is the cell's path under the dir). */
export function evalDir(
	cells: Record<string, Record<string, unknown>>,
	root = mkdtempSync(join(tmpdir(), "eval-dir-")),
): string {
	for (const [cell, r] of Object.entries(cells)) {
		mkdirSync(join(root, cell), { recursive: true });
		writeFileSync(join(root, cell, "result.json"), JSON.stringify(r));
	}
	return root;
}
