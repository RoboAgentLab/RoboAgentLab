/**
 * `--text-actions tool_call|json`: a model that has no tool calling drives the same robot by writing its calls as text.
 *
 *   tool_call   <tool_call>{"name": "move_to", "arguments": {"x": 0.4}}</tool_call>   (one block per call)
 *   json        {"name": "move_to", "arguments": {"x": 0.4}}   (the end of the reply, bare or fenced; a list for several)
 *
 * The request: the tools are described at the end of the system prompt, with the format above (before_agent_start, after
 * every module has granted its own, so the session's `robot_system_prompt` entry records the text too), and leave the
 * request's declarations (context_with_system, after every `context` handler). There the model's earlier calls also
 * become the text it wrote, and the tool results user messages of `<tool_response>` blocks with their pictures. So the
 * endpoint sees a plain chat. The session's messages are untouched by this.
 *
 * The reply (message_end, before any other handler of the robot reads it): the calls in its text become tool calls of
 * the message, and what is left of the text stays. From there they are calls like any others: pi validates and runs
 * them, the robot's gates see them, and the session, the exports and a replay read them as they read a native call. The
 * text as the model wrote it is kept in a `text_action` entry {calls: [ids], text}, which the next requests send back.
 *
 * What is read, in either format, since models mix them: every `<tool_call>` block; without one, the code fences that
 * hold a call; without one, a JSON value that starts a line and ends the reply. A call is an object with one of
 * name | tool | tool_name and one of arguments | args | parameters | params (none: no arguments); the JSON may have the
 * slips ../infra/lenient-json.ts repairs; what a reasoning model writes before `</think>` is not read. Arguments that
 * are no object are the call's error, which pi's validation returns to the model, as for a native call.
 *
 * Nothing is guessed: when one call of a reply cannot be read, none of them runs. The robot base sends such a reply back
 * with the reason (../robot.ts agent_before_settle, UNPARSED_RETRIES times in a row at most), and an episode that ends
 * on one says so (`planner_unparsed_call`). A reply without a call ends the run, as it does with native calls.
 *
 * A native call the endpoint returns anyway runs as it is. Side requests (--aux-model checks, compaction) are untouched.
 */

import type { AgentMessage } from "@earendil-works/pi-agent-core";
import {
	type AssistantMessage,
	type ImageContent,
	parseToolCallArguments,
	type TextContent,
	type Tool,
	type ToolCall,
} from "@earendil-works/pi-ai";
import type { ExtensionAPI } from "@earendil-works/pi-coding-agent";
import { parseLenientJson } from "../infra/lenient-json.ts";
import { sectionUnread } from "../primitives/optional.ts";
import { callId, highestCallNumber } from "./call-ids.ts";

export const TEXT_ACTIONS = "text-actions";
export const FORMATS = ["tool_call", "json"] as const;
export type Format = (typeof FORMATS)[number];
/** The session entry of each reply whose calls were read from its text: {calls: [ids], text}. */
export const TEXT_ACTION_ENTRY = "text_action";
const ID = "text_";

type Call = Pick<ToolCall, "name" | "arguments" | "argumentsError">;
/** The calls of a reply and its text without them, or why a call in it cannot be read. */
export type Read = { calls: Call[]; rest: string } | { problem: string };

const NAMES = ["name", "tool", "tool_name"];
const ARGUMENTS = ["arguments", "args", "parameters", "params"];
/** Text that is meant as a call although it does not parse: a key that names a tool, in any quotes or none. */
const MEANT = /[{,]\s*\\?["']?(?:name|tool|tool_name)\\?["']?\s*:/;
const BLOCK = /<tool_call>([\s\S]*?)<\/tool_call>/g;
const FENCE = /^[ \t]*```[\w-]*[ \t]*\n([\s\S]*?)\n[ \t]*```[ \t]*$/gm;

const isObject = (v: unknown): v is Record<string, unknown> => typeof v === "object" && v !== null && !Array.isArray(v);

/** One call, `problem` when the value is meant as one and is not, undefined when it is other JSON. */
function callOf(value: unknown): Call | { problem: string } | undefined {
	if (!isObject(value)) return undefined;
	const names = NAMES.filter((k) => k in value);
	const args = ARGUMENTS.filter((k) => k in value);
	if (!names.length) return undefined;
	// {"name": "mug", "color": "red"} describes something; with `tool`, or arguments, a call was meant.
	if (!args.length && names[0] === "name" && Object.keys(value).length > 1) return undefined;
	if (names.length > 1 || args.length > 1)
		return { problem: `a call has both ${(names.length > 1 ? names : args).map((k) => `"${k}"`).join(" and ")}` };
	const name = value[names[0]];
	if (typeof name !== "string" || !name.trim()) return { problem: `"${names[0]}" is not the name of a tool` };
	if (!args.length && Object.keys(value).length > 1) return { problem: `the call of ${name} has no "arguments"` };
	const given = args.length ? value[args[0]] : {};
	return {
		name: name.trim(),
		...parseToolCallArguments(typeof given === "string" ? given : JSON.stringify(given)),
	};
}

/** The calls a JSON text holds (one, or a list), why they cannot be read, or undefined when it holds none. */
function callsOf(json: string): Call[] | { problem: string } | undefined {
	let value: unknown;
	try {
		value = parseLenientJson(json.trim()).value;
	} catch (e) {
		return { problem: (e as Error).message };
	}
	const all = (Array.isArray(value) ? value : [value]).map(callOf);
	if (all.every((c) => c === undefined)) return undefined;
	const calls: Call[] = [];
	for (const c of all) {
		if (c === undefined) return { problem: "a list of calls holds something that is no call" };
		if ("problem" in c) return c;
		calls.push(c);
	}
	return calls;
}

/** What a reply's text asks for; undefined when it holds no call. */
export function readCalls(text: string): Read | undefined {
	const thought = text.lastIndexOf("</think>");
	const from = thought < 0 ? 0 : thought + "</think>".length;
	const said = text.slice(from);
	const calls: Call[] = [];
	const rest = (body: string) => (text.slice(0, from) + body).trim();

	const tags = said.match(/<\/?tool_call>/g)?.length ?? 0;
	if (tags) {
		const blocks = [...said.matchAll(BLOCK)];
		if (blocks.length * 2 !== tags) return { problem: "a <tool_call> block is not closed, or closed twice" };
		for (const [, body] of blocks) {
			const found = callsOf(body);
			if (!found) return { problem: 'a <tool_call> block holds no {"name": ..., "arguments": {...}} object' };
			if ("problem" in found) return found;
			calls.push(...found);
		}
		return { calls, rest: rest(said.replace(BLOCK, "")) };
	}

	const spans: string[] = [];
	for (const [whole, body] of said.matchAll(FENCE)) {
		if (!/^\s*[[{]/.test(body)) continue;
		const found = callsOf(body);
		if (!found) continue;
		if ("problem" in found) {
			if (MEANT.test(body)) return found;
			continue;
		}
		calls.push(...found);
		spans.push(whole);
	}
	if (calls.length) return { calls, rest: rest(spans.reduce((s, w) => s.replace(w, () => ""), said)) };

	const bare = said.replace(FENCE, (w) => " ".repeat(w.length));
	let failed: { at: number; problem: string } | undefined;
	for (const m of bare.matchAll(/^[ \t]*(?=[[{])/gm)) {
		const found = callsOf(bare.slice(m.index));
		if (found && "problem" in found) {
			failed ??= { at: m.index, problem: found.problem };
			continue;
		}
		// JSON that ends the reply. After a start that failed it may be a piece of a broken call, or the last of several.
		if (failed && MEANT.test(bare.slice(failed.at, m.index))) return { problem: failed.problem };
		return found && { calls: found, rest: rest(said.slice(0, m.index)) };
	}
	return failed && MEANT.test(bare.slice(failed.at)) ? { problem: failed.problem } : undefined;
}

/** A call as the format writes it. */
function written(calls: readonly { name: string; arguments: unknown }[], format: Format): string {
	const json = calls.map((c) => JSON.stringify({ name: c.name, arguments: c.arguments }));
	if (format === "tool_call") return json.map((j) => `<tool_call>\n${j}\n</tool_call>`).join("\n");
	return json.length === 1 ? json[0] : `[${json.join(", ")}]`;
}

const HOW: Record<Format, string> = {
	tool_call:
		'To call a tool, write in your reply, outside any other markup:\n<tool_call>\n{"name": "<tool>", "arguments": {<the arguments, as JSON>}}\n</tool_call>\nWrite one such block per call.',
	json: 'To call a tool, end your reply with one JSON object and nothing after it:\n{"name": "<tool>", "arguments": {<the arguments, as JSON>}}\nFor several calls, end it with a JSON list of such objects.',
};

/** The part of the system prompt that takes the place of the request's tool declarations. */
export function toolsSection(
	tools: readonly Pick<Tool, "name" | "description" | "parameters">[],
	format: Format,
): string {
	const list = tools.map((t) =>
		JSON.stringify({ name: t.name, description: t.description, parameters: t.parameters }),
	);
	return [
		"# Tools",
		"You act only through these tools, each with the JSON schema of its arguments:",
		`<tools>\n${list.join("\n")}\n</tools>`,
		HOW[format],
		"The calls run in the order written. Their results come in the next message, one <tool_response> block per call in the same order. Never write a <tool_response> yourself. A reply without a call ends your work.",
	].join("\n\n");
}

/** A tool result as the parts of a user message, its pictures where they were. */
function responseParts(m: { content: (TextContent | ImageContent)[]; isError?: boolean }) {
	const parts: (TextContent | ImageContent)[] = [
		{ type: "text", text: `<tool_response>\n${m.isError ? "Error: " : ""}` },
	];
	const say = (text: string) => {
		const last = parts.at(-1);
		if (last?.type === "text") last.text += text;
		else parts.push({ type: "text", text });
	};
	for (const p of m.content) p.type === "text" ? say(p.text) : parts.push(p);
	say("\n</tool_response>");
	return parts;
}

/** The transcript as a plain chat (see the header). `raw`: the text a reply was read from, by its first call's id. */
export function asText(messages: readonly AgentMessage[], format: Format, raw: ReadonlyMap<string, string>) {
	const out: AgentMessage[] = [];
	/** The user message that the results of one reply are gathered in. */
	let results: { role: "user"; content: (TextContent | ImageContent)[]; timestamp: number } | undefined;
	messages.forEach((m, i) => {
		if (m.role === "toolResult") {
			if (!results) {
				results = { role: "user", content: [], timestamp: m.timestamp };
				out.push(results);
			}
			results.content.push(...responseParts(m));
			return;
		}
		results = undefined;
		if (m.role === "system") {
			const { toolsAdded: _added, toolsRemoved: _removed, ...kept } = m;
			// A later one that only changed the tools has nothing left to say.
			if (i === 0 || kept.content.length || kept.sections) out.push(kept);
			return;
		}
		if (m.role !== "assistant" || !m.content.some((c) => c.type === "toolCall")) {
			out.push(m);
			return;
		}
		const calls = m.content.filter((c): c is ToolCall => c.type === "toolCall");
		const said = raw.get(calls[0].id);
		const rest = m.content.filter((c) => c.type !== "toolCall" && (said === undefined || c.type !== "text"));
		const text = said ?? written(calls, format);
		out.push({ ...m, content: [...rest, { type: "text", text }], stopReason: "stop" });
	});
	return out;
}

/** The planners that answer from another model's native calls, or are a person: text calls do not reach them. */
const NATIVE: Readonly<Record<string, string>> = {
	ensemble: "it shows the synthesis model its candidates' tool calls",
	score: "it shows the scorer its candidates' tool calls",
	roles: "it holds back and counts its roles' tool calls",
	human: "a person fills in the tools' own forms",
};

export function textActions(pi: ExtensionAPI) {
	pi.registerFlag(TEXT_ACTIONS, {
		type: "string",
		default: "",
		description: `For a model without tool calling: describe the tools in the prompt and read its calls from its text, written as ${FORMATS.join(" or ")} ('' = native tool calls)`,
	});
	const value = () => String(pi.getFlag(TEXT_ACTIONS) ?? "").trim();
	const format = () => FORMATS.find((f) => f === value());
	const refused = (provider?: string) =>
		(provider !== undefined && Object.hasOwn(NATIVE, provider)
			? `--${TEXT_ACTIONS} cannot run with a ${provider}/ model (${NATIVE[provider]}); drop one`
			: undefined) ?? sectionUnread(pi, TEXT_ACTIONS, "the tools in the prompt", provider);

	const raw = new Map<string, string>();
	let describing = false;
	let made = 0;
	let calls = 0;
	let unread = 0;
	let problem: string | undefined;

	pi.on("session_start", (_event, ctx) => {
		raw.clear();
		made = calls = unread = 0;
		problem = undefined;
		if (!format()) return;
		// Registered now, after the handlers of every module: some grant tools there (--explore, --policy-store).
		if (!describing) {
			describing = true;
			pi.on("before_agent_start", (event, ctx) => {
				const f = format();
				if (!f || refused(ctx.model?.provider)) return undefined;
				const active = pi.getActiveTools();
				const tools = pi.getAllTools().filter((t) => active.includes(t.name));
				return { systemPrompt: `${event.systemPrompt}\n\n${toolsSection(tools, f)}` };
			});
		}
		made = highestCallNumber(ctx.sessionManager, ID);
		for (const e of ctx.sessionManager.getEntries()) {
			if (e.type !== "custom" || e.customType !== TEXT_ACTION_ENTRY) continue;
			const d = e.data as { calls?: unknown[]; text?: unknown } | undefined;
			if (typeof d?.calls?.[0] === "string" && typeof d.text === "string") raw.set(d.calls[0], d.text);
		}
	});
	pi.on("context_with_system", (event, ctx) => {
		const f = format();
		// A model switched to in the session may be one the start would have refused: it keeps its native transcript.
		return f && !refused(ctx.model?.provider) ? { messages: asText(event.messages, f, raw) } : undefined;
	});
	pi.on("message_end", (event, ctx) => {
		problem = undefined;
		const m = event.message as AssistantMessage;
		if (!format() || m.role !== "assistant" || refused(ctx.model?.provider)) return undefined;
		if (m.stopReason === "error" || m.stopReason === "aborted") return undefined;
		if (m.content.some((c) => c.type === "toolCall")) return undefined;
		const text = m.content.map((c) => (c.type === "text" ? c.text : "")).join("");
		const read = readCalls(text);
		if (!read) return undefined;
		if ("problem" in read) {
			unread++;
			problem = m.stopReason === "length" ? "the reply was cut off at its length limit" : read.problem;
			return undefined;
		}
		const made_ = read.calls.map((c): ToolCall => ({ type: "toolCall", id: callId(ID, ++made), ...c }));
		calls += made_.length;
		raw.set(made_[0].id, text);
		pi.appendEntry(TEXT_ACTION_ENTRY, { calls: made_.map((c) => c.id), text });
		const kept = m.content.filter((c) => c.type !== "text");
		return {
			message: {
				...m,
				content: [...kept, ...(read.rest ? [{ type: "text" as const, text: read.rest }] : []), ...made_],
				// A reply cut at its length limit stays one: pi runs none of its calls.
				stopReason: m.stopReason === "stop" ? ("toolUse" as const) : m.stopReason,
			},
		};
	});

	return {
		on: () => format() !== undefined,
		configError(provider?: string): string | undefined {
			if (!value()) return undefined;
			if (!format()) return `--${TEXT_ACTIONS} must be ${FORMATS.join(" or ")}, got ${JSON.stringify(value())}`;
			return refused(provider);
		},
		/** Why the last reply's call cannot be read, if it held one that cannot. */
		problem: () => problem,
		/** The note that sends such a reply back. */
		note: (why: string) =>
			`Your last reply held a tool call that cannot be read, so no tool ran: ${why.slice(0, 300)}. ${HOW[format() ?? "tool_call"]}`,
		/** The result's fields (none without the flag). */
		result: (): Record<string, unknown> =>
			format() ? { text_actions: { format: format(), calls, unread_replies: unread } } : {},
	};
}
