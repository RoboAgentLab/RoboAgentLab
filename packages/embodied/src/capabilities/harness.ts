/**
 * A run that reads a harness (../infra/harness.ts): `--harness <folder>` adds the folder's prompt.md to the system prompt
 * as written, right after the robot's own, and holds the run to the flags its harness.json declares.
 *
 * The robot checks those flags and never sets them. The command line has to give them (../scripts/harness-flags.mjs
 * prints them), because that is where the eval scripts and params-match.mjs read a run's configuration, and the modes
 * that refuse a flag judge what was given. So the robot refuses to start (`configError`) when it lacks a declared flag or
 * the run has another value of one, when the folder is no harness, and when it has a prompt that no model would read
 * (../primitives/optional.ts `sectionUnread`). A harness without a prompt runs there too.
 *
 * Its tools (`evo/tool`, tools/<name>.py) are code mode's to run (../modes/code): the programs of the run call them by
 * name. A harness with tools is refused where no program could call them, or where they would go unseen, instead of
 * running without them: outside code mode, on a real robot (its operator confirms a program by its text and would not
 * see the tools), and with the fine-tuned planner's code surface, whose own text of the API never names them.
 *
 * The start's read is the one the session shows: the text and the digest are fixed there, whatever is written to the
 * folder since. It mounts no tool of pi's, and the run lists no module for it: what changes a harness is the pipeline that
 * proposes and retains one, not the run that reads it.
 *
 * Records: the context version's `harness_digest` (../planner/context-version.ts, only with the flag) and the result's
 * `harness` {dir, digest, flags}, with `tools` [{name, sha256}] when it has some. The prompt's text itself is in the
 * recorded system prompt, and how often each tool was called in code mode's `code_tools`.
 */

import type { ExtensionAPI } from "@earendil-works/pi-coding-agent";
import { type HarnessFolder, type HarnessTool, readHarness } from "../infra/harness.ts";
import { providerDefault, trackedFlags } from "../infra/params.ts";
import { norm } from "../infra/tiers.ts";
import { sectionUnread } from "../primitives/optional.ts";

/** The folder as the start read it, or why it cannot be used. */
type Read = { harness: HarnessFolder; error?: undefined } | { harness?: undefined; error: string };

export function harness(pi: ExtensionAPI, robot: { real?: () => boolean } = {}) {
	pi.registerFlag("harness", {
		type: "string",
		default: "",
		description:
			"A harness folder: its prompt.md is added to the prompt, and the run must have the flags its harness.json declares (src/scripts/harness-flags.mjs prints them; '' = off)",
	});
	const path = () => String(pi.getFlag("harness") ?? "").trim();
	const on = () => path() !== "";
	const tryRead = (): Read => {
		try {
			return { harness: readHarness(path()) };
		} catch (err) {
			return { error: err instanceof Error ? err.message : String(err) };
		}
	};
	/** The start's read (configError), kept for the session's first prompt: what is shown is what was checked. */
	let checked: Read | undefined;
	let chosen: Read | undefined;

	/** Why the robot must not start with this harness, else undefined; reads the folder. `provider` is the session's model's. */
	function configError(provider?: string): string | undefined {
		if (!on()) return undefined;
		checked = tryRead();
		if (checked.error !== undefined) return checked.error;
		const { flags, prompt } = checked.harness;
		const lacking = Object.keys(flags).filter((name) => !trackedFlags(pi)?.names.has(name));
		if (lacking.length)
			return `--harness ${path()} declares ${lacking.map((name) => `--${name}`).join(", ")}, which this robot does not have`;
		// The effective values: what a tier, a preset or the planner's provider gives an unnamed flag counts.
		const other = Object.entries(flags).filter(([name, value]) => norm(pi.getFlag(name)) !== norm(value));
		if (other.length) {
			const values = other.map(
				([name, value]) =>
					`--${name} ${JSON.stringify(norm(value))} and the run has ${JSON.stringify(norm(pi.getFlag(name)))}`,
			);
			// The script prints nothing for a flag declared false. One that takes a string, and is not off by default, then
			// keeps its default in a run that was given the script's flags: what has to change is the harness.
			const strings = other.filter(([name, value]) => {
				const spec = trackedFlags(pi)?.names.get(name);
				const left = norm(providerDefault(name, provider) ?? spec?.default);
				return value === false && spec?.type === "string" && left !== "false";
			});
			const advice: string[] = [];
			if (strings.length < other.length)
				advice.push(
					"give the run the flags src/scripts/harness-flags.mjs prints for the folder (a switch that is on by default cannot be declared off)",
				);
			if (strings.length)
				advice.push(
					`declare ${strings.map(([name]) => `--${name}`).join(", ")} as the string "false" (src/scripts/harness-flags.mjs prints nothing for a flag declared false, which leaves one that takes a string at its default)`,
				);
			return `--harness ${path()} declares ${values.join(", ")}: ${advice.join("; ")}`;
		}
		return (
			toolsError(provider) ??
			(prompt === null ? undefined : sectionUnread(pi, "harness", "the harness's prompt", provider))
		);
	}

	/** Why a harness with tools cannot run here: no program could call them, or nobody would see them. */
	function toolsError(provider?: string): string | undefined {
		const tools = checked?.harness?.tools ?? [];
		if (!tools.length) return undefined;
		const has = `--harness ${path()} has tools (${tools.map((tool) => tool.name).join(", ")})`;
		const code = pi.getFlag("code");
		if (!(code === true || code === "true" || code === "pure" || code === "both"))
			return `${has}, which only a program of code mode can call: give the run --code, or leave tools/ out of the folder`;
		if (robot.real?.())
			return `${has}: on a real robot the operator confirms a program by its text and would not see them, so a harness with tools runs in simulation only`;
		if (provider === "finetuned" && String(pi.getFlag("ft-surface") ?? "").trim() === "code")
			return `${has}, which --ft-surface code would never name: the fine-tuned planner writes the API's text itself`;
		return undefined;
	}

	// Only the choice is reset: robot.ts runs its start, and with it the check that reads the folder, before this
	// handler, and the first prompt uses that read.
	pi.on("session_start", () => {
		chosen = undefined;
	});
	const once = (): Read => {
		// Without a start's check (a host that does not call configError) the folder is read now.
		chosen ??= checked ?? tryRead();
		checked = undefined;
		return chosen;
	};
	pi.on("before_agent_start", (event) => {
		const text = on() ? once().harness?.prompt : undefined;
		return typeof text === "string" ? { systemPrompt: `${event.systemPrompt}\n\n${text}` } : undefined;
	});

	return {
		on,
		configError,
		/**
		 * The harness's tools as the session's start read them, for code mode: the bytes that were checked, never read
		 * again. Empty without a harness, without tools, and when the folder could not be read.
		 */
		tools: (): HarnessTool[] => (on() ? ((checked ?? once()).harness?.tools ?? []) : []),
		/**
		 * The harness's digest as the session's start read it (`context_version.harness_digest`); null without one, and
		 * when the folder could not be read (a start that failed).
		 */
		digest: (): string | null => (on() ? (once().harness?.digest ?? null) : null),
		/** The result's field (none without --harness). */
		result(): Record<string, unknown> {
			if (!on()) return {};
			const read = once();
			if (read.error !== undefined) return { harness: { dir: path(), digest: null, flags: {}, error: read.error } };
			const { dir, digest, flags, tools } = read.harness;
			const named = tools.map(({ name, sha256 }) => ({ name, sha256 }));
			return { harness: { dir, digest, flags, ...(named.length ? { tools: named } : {}) } };
		},
	};
}
