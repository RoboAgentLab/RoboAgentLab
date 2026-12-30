/** Who answers the questions of diagnose.mjs and annotate.mjs: a model through pi, or a folder of replies. */

import { existsSync, mkdirSync, readFileSync, writeFileSync } from "node:fs";
import { join, resolve } from "node:path";
import { askPi } from "./ask-pi.ts";
import type { Ask } from "./episode-view.ts";
import { folderOf } from "./failure-origin.ts";

/** The options the two scripts share, for parseArgs. */
export const ASK_OPTIONS = {
	model: { type: "string" },
	replies: { type: "string" },
	thinking: { type: "string" },
	pi: { type: "string" },
	tries: { type: "string" },
	pictures: { type: "string" },
	keep: { type: "string" },
} as const;
export type AskValues = { [K in keyof typeof ASK_OPTIONS]?: string };

/** `--name`'s whole number from `low` to `high`, else `fallback`. */
export function count(name: string, value: string | undefined, low: number, high: number, fallback: number): number {
	if (value === undefined) return fallback;
	const n = Number(value);
	if (!/^\d+$/.test(value) || n < low || n > high)
		throw new Error(`--${name} must be a whole number from ${low} to ${high}, not ${value}`);
	return n;
}

/**
 * The answerer the options name, or null when they name none. Replies are `<dir>/<episode>/<try>.md`, the episode's id
 * escaped as `--keep` escapes it; `--keep` writes every reply there, so a kept run can be replayed with --replies.
 */
export function asker(v: AskValues, system: string, who: string): { ask: Ask; by: Record<string, unknown> } | null {
	if (v.model !== undefined && v.replies !== undefined)
		throw new Error("name one: --model <provider/id> or --replies <dir>");
	if (v.model === undefined && v.replies === undefined) {
		const stray = Object.entries(v).find(([, x]) => x !== undefined);
		if (stray) throw new Error(`--${stray[0]} is for a model: it needs --model or --replies`);
		return null;
	}
	if (v.replies !== undefined && v.thinking !== undefined)
		throw new Error("--thinking is the model's: it needs --model");
	const kept = (dir: string, id: string, attempt: number) => join(resolve(dir), folderOf(id), `${attempt}.md`);
	const pi = v.pi?.trim() || process.env.PI_EMBODIED_PI?.trim() || "pi";
	const ask: Ask = ({ id, prompt, images, attempt }) => {
		let reply: string;
		if (v.replies !== undefined) {
			const file = kept(v.replies, id, attempt);
			if (!existsSync(file)) throw new Error(`${file}: no such reply`);
			reply = readFileSync(file, "utf8");
		} else reply = askPi({ pi, model: v.model as string, system, prompt, images, thinking: v.thinking, who });
		if (v.keep !== undefined) {
			mkdirSync(join(resolve(v.keep), folderOf(id)), { recursive: true });
			writeFileSync(kept(v.keep, id, attempt), reply);
		}
		return reply;
	};
	return { ask, by: v.model !== undefined ? { model: v.model, thinking: v.thinking ?? null } : { replies: true } };
}
