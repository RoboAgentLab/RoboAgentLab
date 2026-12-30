/**
 * One question to a planner model through pi in print mode: no tools, extensions, skills, context files or session. What
 * the generators and proposers (gen-*.mjs, propose-*.mjs, morph.mjs, ...) ask with --model.
 */
import { spawnSync } from "node:child_process";
import { resolve } from "node:path";

/** The longest a question may take, in seconds, for every script that asks one; unset, the script's own default. */
export const ASK_TIMEOUT = "PI_EMBODIED_ASK_TIMEOUT_S";
const DAY_S = 86_400;

/** The limit in seconds: $PI_EMBODIED_ASK_TIMEOUT_S, else `fallback`. Throws on a value that is no time. */
export function askSeconds(fallback: number): number {
	const set = process.env[ASK_TIMEOUT]?.trim();
	if (!set) return fallback;
	const s = Number(set);
	if (!(s >= 1 && s <= DAY_S)) throw new Error(`${ASK_TIMEOUT} must be 1 to ${DAY_S} seconds, not ${set}`);
	return s;
}

/** The model's reply. `images` are PNG or JPEG files shown before the prompt, each named by its path. `who` names it in an error ("the proposer"); `seconds` is the script's default limit. */
export function askPi(o: {
	pi: string;
	model: string;
	system: string;
	prompt: string;
	images?: string[];
	thinking?: string;
	who: string;
	seconds?: number;
}): string {
	const seconds = askSeconds(o.seconds ?? 600);
	const args = ["-p", "--no-session", "--no-tools", "--no-extensions", "--no-skills", "--no-context-files"];
	args.push("--model", o.model, "--system-prompt", o.system);
	if (o.thinking) args.push("--thinking", o.thinking);
	// `@<file>` attaches a file (coding-agent cli/file-processor.ts); a relative path would be looked up in pi's own way.
	args.push(...(o.images ?? []).map((f) => `@${resolve(f)}`));
	const asked = spawnSync(o.pi, [...args, o.prompt], {
		encoding: "utf8",
		timeout: Math.round(seconds * 1000),
		maxBuffer: 16 << 20,
	});
	if ((asked.error as NodeJS.ErrnoException | undefined)?.code === "ETIMEDOUT")
		throw new Error(`${o.who} did not answer within ${seconds} s (${ASK_TIMEOUT} sets the limit)`);
	if (asked.error) throw new Error(`${o.pi}: ${asked.error.message}`);
	if (asked.status !== 0)
		throw new Error(`${o.who} exited ${asked.status ?? asked.signal}: ${(asked.stderr || "").trim().slice(-400)}`);
	return asked.stdout;
}
