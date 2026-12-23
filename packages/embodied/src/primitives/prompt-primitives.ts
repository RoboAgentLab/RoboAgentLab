/**
 * The primitives of a recorded code-mode session, as its planner read them: every robot session keeps the system prompt
 * it sent (`robot_system_prompt`, ../robot.ts), and code mode's has a PRIMITIVES section with one `def` block each
 * (../modes/code/SYSTEM.md, `renderPrimitives`). This is what the run had, with its flags and capabilities applied;
 * the manifest alone does not say which of its primitives a run had.
 */

/** ../robot.ts's SYSTEM_PROMPT_ENTRY, named here so that a script need not load the robot. */
export const PROMPT_ENTRY = "robot_system_prompt";

/** The `def` blocks of the PRIMITIVES section by name, in order; null for a prompt without the section. */
export function promptPrimitives(prompt: string): Map<string, string> | null {
	const head = /^PRIMITIVES \(.* tier\):\n/m.exec(prompt);
	if (!head) return null;
	const blocks = new Map<string, string[]>();
	let block: string[] | undefined;
	for (const line of prompt.slice(head.index + head[0].length).split("\n")) {
		const def = /^def (\w+)\(/.exec(line);
		if (def) {
			block = [];
			blocks.set(def[1], block);
		} else if (line.trim() && !/^\s/.test(line)) break; // the next section
		block?.push(line);
	}
	return new Map([...blocks].map(([name, lines]) => [name, lines.join("\n").trimEnd()]));
}

type Entry = { type?: unknown; customType?: unknown; data?: unknown };

/** The primitives of the last system prompt a session recorded, or null. */
export function sessionPrimitives(entries: readonly Entry[]): Map<string, string> | null {
	const texts = entries.flatMap((e) => {
		const text = (e?.data as { text?: unknown } | undefined)?.text;
		return e?.type === "custom" && e.customType === PROMPT_ENTRY && typeof text === "string" ? [text] : [];
	});
	return texts.length ? promptPrimitives(texts[texts.length - 1]) : null;
}
