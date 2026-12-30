import { mkdirSync, writeFileSync } from "node:fs";
import { join } from "node:path";
import { deflateSync } from "node:zlib";

type Line = Record<string, unknown>;
/** One call of a session: what the planner said, the tool, and what came back. `result: null` records no result. */
export type C = {
	tool: string;
	args?: unknown;
	said?: string;
	text?: string;
	error?: boolean;
	details?: Line;
	images?: Buffer[];
	result?: null;
	subgoal?: boolean;
};

/** A PNG's signature, header and `n`, enough for what reads a picture's type; no two numbers give the same bytes. */
export const png = (n: number, size = 0): Buffer =>
	Buffer.concat([
		Buffer.from([0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a]),
		deflateSync(Buffer.from(`picture ${n}`)),
		Buffer.alloc(size),
	]);

/** The lines of a session with these calls, one per turn. */
export function session(calls: C[], request = "Solve the task."): Line[] {
	const out: Line[] = [{ type: "message", message: { role: "user", content: [{ type: "text", text: request }] } }];
	for (const [i, c] of calls.entries()) {
		const content: Line[] = c.said ? [{ type: "text", text: c.said }] : [];
		content.push({ type: "toolCall", id: `c${i}`, name: c.tool, arguments: c.args ?? {} });
		out.push({ type: "message", message: { role: "assistant", content } });
		if (c.result !== null)
			out.push({
				type: "message",
				message: {
					role: "toolResult",
					toolCallId: `c${i}`,
					toolName: c.tool,
					isError: c.error === true,
					details: c.details ?? {},
					content: [
						{ type: "text", text: c.text ?? "" },
						...(c.images ?? []).map((b) => ({
							type: "image",
							data: b.toString("base64"),
							mimeType: "image/png",
						})),
					],
				},
			});
		if (c.subgoal) out.push({ type: "custom", customType: "subgoal_verify", data: {} });
	}
	return out;
}

/** Writes a session under pi's own name into `dir`; the file's path. */
export function writeSession(
	dir: string,
	calls: C[],
	o: { request?: string; id?: string; extra?: Line[] } = {},
): string {
	mkdirSync(dir, { recursive: true });
	const id = o.id ?? "s1";
	const path = join(dir, `2026-12-30T00-00-00-000Z_${id}.jsonl`);
	const lines = [{ type: "session", id }, ...session(calls, o.request), ...(o.extra ?? [])];
	writeFileSync(path, `${lines.map((l) => JSON.stringify(l)).join("\n")}\n`);
	return path;
}
