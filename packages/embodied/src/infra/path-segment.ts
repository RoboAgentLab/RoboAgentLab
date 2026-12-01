/**
 * One path segment from a name that nothing checks on its way to a path: each character outside [A-Za-z0-9_.-]
 * becomes `_`, and a name of dots only (`.`, `..`) or none is `_`. pi keeps the session id a session file's header
 * gives, and reports a tool call's name whether or not a tool has it; joined as they come, either could climb out of
 * the directory it is joined into. pi's own session ids and tool names are unchanged by it.
 */
export function oneName(name: string): string {
	const s = name.replace(/[^\w.-]/g, "_");
	return /^\.*$/.test(s) ? "_" : s;
}
