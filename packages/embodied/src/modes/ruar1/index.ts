/**
 * `ruar1/<provider>/<id>`: a RUA-R1 model (github.com/RLinf/RLinf, branch reproduce/rua-r1) as the planner of a robot
 * that serves RUA-R1's harness (RUA-Harness, RPent's `robots/rl`).
 *
 *   pi -p -e packages/embodied/src/robots/libero -e packages/embodied/src/modes/ruar1 --ruar1=true \
 *     --libero-type standard --suite libero_object --task 0 --seed 0 --libero-max-steps 25000 \
 *     --model ruar1/<provider>/<served name> "Solve the task."
 *
 * RUA-R1 makes one tool call a reply against four tools (view_env, segment, back_project, execute_actions) and reads
 * positions in centimetres in the robot's base frame. This provider holds the conversation as RPent's rollout writes it
 * (robots/rl/protocol/conversation.py and eval/rollout/rollout.py): the system prompt and the opening user message
 * with the task, the measured state and the step-0 pictures; the model's answers with their reasoning and tool calls
 * (ids `call_<turn>_<index>`); each tool result as a JSON list of its text, with a view's pictures in a following
 * `<tool_response>` user message; and the `Validation feedback:` message for a call that is not run. Its history
 * compaction is RPent's `dynamic` strategy: past the token trigger the pictures of all but the opening and the last
 * four picture messages become `[image omitted]` and the reasoning of all but the last four answers is dropped, and
 * only if that is not enough the history is cut to its last ten messages behind the opening. It asks a model of pi's
 * registry for each answer with the four tool definitions and the sampling settings of RUA-R1's evaluation. All of
 * these texts and settings come from the robot (../../primitives/ruar1.ts), which writes them in Python as RPent does.
 *
 * The episode ends with `finish` when the robot reports it over, after --ruar1-max-turns answers (RUA-R1's 100), when
 * an answer is cut off or has no tool call, and when a second answer in a row is not a valid call (RPent's
 * max_output_retries 1). Every answer is a `ruar1_step` entry.
 *
 * Like the other planners that play the session's own turns (../../planner/fan-out.ts), it answers only a request of
 * the session's own loop, reads the result of its own pending call, and stops when another planner's calls follow it.
 *
 * The conversation, the compaction and the loop are ported from github.com/RLinf/RPent @b732f22 (Copyright 2026 The
 * RPent Authors, Apache License, Version 2.0), robots/rl/protocol/conversation.py, robots/rl/llm_client.py and
 * robots/rl/eval/rollout/rollout.py. Modified by pi-embodied: written in TypeScript over pi's model registry, which
 * streams the answer and parses its tool calls (the arguments go back into the history re-serialized, and a call
 * whose arguments are no JSON object reaches the robot as an empty one); the prompt size between requests is the last
 * request's measured tokens plus RPent's character estimate of what was added, without its optional tokenizer; a
 * call's arguments are checked by the robot, not here.
 */

import { createHash } from "node:crypto";
import {
	type Api,
	type AssistantMessage,
	createAssistantMessageEventStream,
	createProvider,
	type Message,
	type Model,
	type SimpleStreamOptions,
	type ToolCall,
	type TranscriptContext,
	type Usage,
} from "@earendil-works/pi-ai";
import type { ExtensionAPI, ModelRegistry } from "@earendil-works/pi-coding-agent";
import { callId, highestCallNumber } from "../../planner/call-ids.ts";
import { RUAR1_READS, type Ruar1Brief, type Ruar1Details } from "../../primitives/ruar1.ts";

type Json = Record<string, unknown>;
type Picture = { data: string; mimeType: string };

/** One session entry per answer of the model. */
export const RUAR1_ENTRY = "ruar1_step";
const CALL_ID = "ruar1_";
const ZERO = { input: 0, output: 0, cacheRead: 0, cacheWrite: 0 };
const USAGE: Usage = { ...ZERO, totalTokens: 0, cost: { ...ZERO, total: 0 } };
/** What a request gets that is not a turn of the session's own loop (../../robots/humanclaw/provider.ts, NOT_A_TURN). */
const NOT_A_TURN =
	"ruar1 answers the episode's observations and no other request; --aux-model names a model for the checks that take one";

// robots/rl/protocol/conversation.py, word for word.
const TOOL_RESPONSE_OPEN = "<tool_response>\n";
const TOOL_RESPONSE_CLOSE = "\n</tool_response>";
export const IMAGE_OMITTED = "[image omitted]";
export const ONE_CALL = "Use one tool call per response. No tool executed.";
export const unknownTool = (name: string) => `Unknown tool name: ${name}. No tool executed.`;
export const retryText = (feedback: string) => `Validation feedback:\n${feedback}\n\nFix the errors and try again.`;

/** One unit of the history for compaction: an opening, an answer, a tool result (with its picture message) or a retry. */
export type Logical = {
	kind: "opening" | "assistant" | "tool" | "retry";
	wire: Json[];
	callIds: string[];
	images: number;
	imageTokens: number;
};

export type Compaction = Ruar1Brief["config"]["compaction"];

const text = (value: string) => ({ type: "text", text: value });
const image = (c: Picture) => ({ type: "image_url", image_url: { url: `data:${c.mimeType};base64,${c.data}` } });

/** pydantic-ai's 6-character SHA-1 identifier of a binary tool file. */
export const fileId = (c: Picture) =>
	createHash("sha1").update(Buffer.from(c.data, "base64")).digest("hex").slice(0, 6);

/** Qwen's merged visual token count of a picture (32 px blocks, 65,536 to 16,777,216 pixels), as RPent counts it. */
export function imageTokensOf(width: number, height: number): number {
	const factor = 32;
	const [minPixels, maxPixels] = [65536, 16777216];
	if (height <= 0 || width <= 0) return 1;
	// Python's round: half to even.
	const round = (x: number) => (Math.abs(x % 1) === 0.5 ? 2 * Math.round(x / 2) : Math.round(x));
	let h = Math.max(factor, round(height / factor) * factor);
	let w = Math.max(factor, round(width / factor) * factor);
	if (h * w > maxPixels) {
		const beta = Math.sqrt((height * width) / maxPixels);
		h = Math.max(factor, Math.floor(height / beta / factor) * factor);
		w = Math.max(factor, Math.floor(width / beta / factor) * factor);
	} else if (h * w < minPixels) {
		const beta = Math.sqrt(minPixels / (height * width));
		h = Math.ceil((height * beta) / factor) * factor;
		w = Math.ceil((width * beta) / factor) * factor;
	}
	return (h / factor) * (w / factor);
}

/** A PNG's tokens from its header; RPent's 256 when it is no PNG. */
export function imageTokens(c: Picture): number {
	const head = Buffer.from(c.data.slice(0, 44), "base64");
	if (head.length < 24 || head.toString("latin1", 1, 4) !== "PNG") return 256;
	return imageTokensOf(head.readUInt32BE(16), head.readUInt32BE(20));
}

/** Python's `json.dumps(value, ensure_ascii=False)` with its default separators, which RPent's estimate measures. */
export function pyDumps(value: unknown): string {
	if (Array.isArray(value)) return `[${value.map(pyDumps).join(", ")}]`;
	if (value !== null && typeof value === "object")
		return `{${Object.entries(value as Json)
			.filter(([, v]) => v !== undefined)
			.map(([k, v]) => `${JSON.stringify(k)}: ${pyDumps(v)}`)
			.join(", ")}}`;
	return JSON.stringify(value);
}

/** The opening [system, user] message, with the step-0 pictures framed as observations. */
export function openingMessage(brief: Ruar1Brief, pictures: Picture[]): Logical {
	const opening = `${brief.user}\n\n${brief.initial_observation}`;
	if (!pictures.length)
		return {
			kind: "opening",
			wire: [
				{ role: "system", content: brief.system },
				{ role: "user", content: opening },
			],
			callIds: [],
			images: 0,
			imageTokens: 0,
		};
	const parts: Json[] = [text(`${opening}\n`)];
	pictures.forEach((c, i) => {
		const camera = brief.image_cameras[i] ?? `cam_${i}`;
		parts.push(
			text(`<observation step="0" camera="${camera}" file_id="${fileId(c)}">`),
			image(c),
			text("</observation>"),
		);
	});
	return {
		kind: "opening",
		wire: [
			{ role: "system", content: brief.system },
			{ role: "user", content: parts },
		],
		callIds: [],
		images: pictures.length,
		imageTokens: pictures.reduce((sum, c) => sum + imageTokens(c), 0),
	};
}

const clean = (value: unknown) => (typeof value === "string" && value.trim() ? value.trim() : undefined);

/** An answer: its text (or null), its reasoning, its tool calls. */
export function assistantMessage(content: unknown, reasoning: unknown, calls: Json[]): Logical {
	const message: Json = { role: "assistant", content: clean(content) ?? null };
	if (clean(reasoning) !== undefined) message.reasoning_content = clean(reasoning);
	if (calls.length) message.tool_calls = calls;
	return {
		kind: "assistant",
		wire: [message],
		callIds: calls.map((c) => String(c.id ?? "")),
		images: 0,
		imageTokens: 0,
	};
}

/** A tool's result: a JSON list of its text, and its pictures framed in a user message that follows. */
export function toolReturnMessage(name: string, id: string, said: string, pictures: Picture[]): Logical {
	if (!pictures.length)
		return {
			kind: "tool",
			wire: [{ role: "tool", tool_call_id: id, content: JSON.stringify([said]) }],
			callIds: [id],
			images: 0,
			imageTokens: 0,
		};
	const ids = pictures.map(fileId);
	const parts: Json[] = [text(TOOL_RESPONSE_OPEN)];
	pictures.forEach((c, i) => {
		parts.push(
			text(`<tool_result tool_name="${name}" tool_call_id="${id}" file_id="${ids[i]}">`),
			image(c),
			text("</tool_result>"),
		);
	});
	parts.push(text(TOOL_RESPONSE_CLOSE));
	return {
		kind: "tool",
		wire: [
			{ role: "tool", tool_call_id: id, content: JSON.stringify([said, ...ids.map((f) => `See file ${f}.`)]) },
			{ role: "user", content: parts },
		],
		callIds: [id],
		images: pictures.length,
		imageTokens: pictures.reduce((sum, c) => sum + imageTokens(c), 0),
	};
}

export const retryMessage = (feedback: string): Logical => ({
	kind: "retry",
	wire: [{ role: "user", content: retryText(feedback) }],
	callIds: [],
	images: 0,
	imageTokens: 0,
});

/** `<think>...</think>` inside the text, when the server gave no reasoning of its own: [text, reasoning]. */
export function splitInlineThinking(content: unknown, reasoning: unknown): [string | undefined, string | undefined] {
	if (clean(reasoning) !== undefined) return [clean(content), clean(reasoning)];
	if (typeof content !== "string") return [undefined, undefined];
	const at = content.indexOf("</think>");
	if (at < 0) return [clean(content), undefined];
	const before = content.slice(0, at);
	const open = before.lastIndexOf("<think>");
	return [
		clean(content.slice(at + "</think>".length)),
		clean(open < 0 ? before : before.slice(open + "<think>".length)),
	];
}

/** RPent's token estimate: a quarter of the characters of the texts, the reasoning, the tool calls and the tools, plus the pictures' tokens. */
export function estimateTokens(messages: readonly Logical[], tools?: unknown[]): number {
	let chars = tools?.length ? pyDumps(tools).length : 0;
	let pictures = 0;
	for (const m of messages) {
		pictures += m.imageTokens;
		for (const wire of m.wire) {
			if (typeof wire.content === "string") chars += wire.content.length;
			else if (Array.isArray(wire.content))
				for (const part of wire.content as Json[])
					if (part.type === "text") chars += String(part.text ?? "").length;
			if (wire.reasoning_content) chars += String(wire.reasoning_content).length;
			if (Array.isArray(wire.tool_calls) && wire.tool_calls.length) chars += pyDumps(wire.tool_calls).length;
		}
	}
	return Math.ceil(chars / 4) + pictures;
}

const withoutImages = (m: Logical): Logical =>
	m.images
		? {
				...m,
				wire: m.wire.map((item) =>
					Array.isArray(item.content)
						? {
								...item,
								content: (item.content as Json[]).map((part) =>
									part.type === "image_url" ? text(IMAGE_OMITTED) : { ...part },
								),
							}
						: { ...item },
				),
				images: 0,
				imageTokens: 0,
			}
		: m;

const withoutThinking = (m: Logical): Logical =>
	m.kind === "assistant" && m.wire.some((item) => item.reasoning_content != null)
		? { ...m, wire: m.wire.map(({ reasoning_content: _dropped, ...rest }) => rest) }
		: m;

/** The earliest index that keeps at least `keep` messages without parting a tool result from its answer or leaving a retry first. */
export function findSafeCutoff(messages: readonly Logical[], keep: number): number {
	if (keep <= 0 || messages.length <= keep) return 0;
	let cutoff = messages.length - keep;
	const owners = new Map<string, number>();
	messages.forEach((m, i) => {
		if (m.kind === "assistant") for (const id of m.callIds) if (id) owners.set(id, i);
	});
	let changed = true;
	while (changed && cutoff > 0) {
		changed = false;
		while (cutoff > 0 && messages[cutoff].kind === "retry") {
			cutoff--;
			changed = true;
		}
		for (const m of messages.slice(cutoff)) {
			if (m.kind !== "tool") continue;
			for (const id of m.callIds) {
				const owner = owners.get(id);
				if (owner !== undefined && owner < cutoff) {
					cutoff = owner;
					changed = true;
				}
			}
		}
	}
	return cutoff;
}

/** The sliding window: the last `keep_messages` behind the opening, or undefined when nothing can go. */
function compactBase(messages: readonly Logical[], cfg: Compaction): Logical[] | undefined {
	const cutoff = findSafeCutoff(messages, cfg.keep_messages);
	if (cutoff <= 0) return undefined;
	return [messages[0], ...messages.slice(cutoff)];
}

/**
 * RPent's `maybe_compact` with the dynamic strategy: the compacted history, or undefined when nothing was done.
 * `current` is the measured prompt size when known; `force` compacts below the trigger too.
 */
export function compact(
	messages: readonly Logical[],
	cfg: Compaction,
	tools: unknown[],
	current?: number,
	force = false,
): Logical[] | undefined {
	const tokens = current ?? estimateTokens(messages, tools);
	if (!force && tokens <= cfg.max_tokens) return undefined;
	const before = estimateTokens(messages, tools);
	const start = cfg.preserve_opening_images ? 1 : 0;
	const pictured = messages.flatMap((m, i) => (i >= start && m.images ? [i] : []));
	const thought = messages.flatMap((m, i) =>
		i >= 1 && m.kind === "assistant" && m.wire.some((w) => Boolean(w.reasoning_content)) ? [i] : [],
	);
	const older = (found: number[], keep: number) => new Set(keep > 0 ? found.slice(0, -keep) : found);
	const noImage = older(pictured, Math.max(0, cfg.keep_recent_images));
	const noThinking = older(thought, Math.max(0, cfg.keep_recent_thinking));
	let changed = false;
	let updated = messages.map((m, i) => {
		let next = m;
		if (noImage.has(i)) next = withoutImages(next);
		if (noThinking.has(i)) next = withoutThinking(next);
		if (next !== m) changed = true;
		return next;
	});
	const saved = Math.max(0, before - estimateTokens(updated, tools));
	const after = current !== undefined ? Math.max(0, current - saved) : estimateTokens(updated, tools);
	if (!changed || after > cfg.max_tokens || (force && saved === 0)) {
		const cut = compactBase(updated, cfg);
		if (cut) updated = cut;
		return changed || cut ? updated : undefined;
	}
	return updated;
}

/** The base model of `--model ruar1/<provider>/<id>`, from argv (pi resolves models before flags). */
export function ruar1Base(argv: readonly string[] = process.argv): string | undefined {
	for (let i = 0; i < argv.length; i++) {
		const v = argv[i] === "--model" ? argv[i + 1] : argv[i].startsWith("--model=") ? argv[i].slice(8) : undefined;
		if (v?.startsWith("ruar1/")) return v.slice("ruar1/".length);
	}
	return undefined;
}

export default function ruar1(pi: ExtensionAPI, base = ruar1Base()) {
	pi.registerFlag("ruar1-max-turns", {
		type: "string",
		default: "",
		description: "How many answers a RUA-R1 model gives in an episode (its evaluation's 100)",
	});
	pi.registerFlag("ruar1-openai", {
		type: "boolean",
		default: false,
		description:
			"Send no top_k and no chat_template_kwargs: a hosted OpenAI-compatible API in place of an SGLang or vLLM server",
	});
	if (!base) return;
	let registry: ModelRegistry | undefined;
	/** The session's id, which pi sends with every request of the session's own loop. */
	let session: string | undefined;
	let ids = 0;
	let pending: string | undefined;
	/** The call whose result is in the conversation: pi asks the same turn again after a transport error. */
	let read: string | undefined;
	/** The model's own call that runs on the robot, which its tool message answers. */
	let running: { id: string; name: string } | undefined;
	let over = false;
	let brief: Ruar1Brief | undefined;
	let conversation: Logical[] = [];
	let turns = 0;
	let retries = 0;
	let limit = 0;
	/** The last request's measured prompt and completion tokens, and the history's length they cover. */
	let measured: number | undefined;
	let covered = 0;

	const toolCall = (name: string, args: Json): ToolCall => {
		const call = { type: "toolCall" as const, id: callId(CALL_ID, ++ids), name, arguments: args };
		pending = call.id;
		return call as ToolCall;
	};

	/** One request over the conversation: the answer's text, reasoning and tool calls, and whether it was cut off. */
	async function ask(signal?: AbortSignal) {
		const at = (base as string).indexOf("/");
		const model = registry?.find((base as string).slice(0, at), (base as string).slice(at + 1));
		if (!registry || !model || !brief) throw new Error(`ruar1: unknown base model ${base}`);
		if (model.api !== "openai-completions")
			throw new Error(
				`ruar1: ${base} is served over ${model.api}; a RUA-R1 model needs an openai-completions server`,
			);
		const request = { messages: [{ role: "user", content: ".", timestamp: Date.now() } as Message] };
		const { config, tools } = brief;
		const messages = conversation.flatMap((m) => m.wire);
		const plain = pi.getFlag("ruar1-openai") === true;
		for await (const ev of registry.streamSimple(model, request, {
			maxRetries: 2,
			signal,
			onPayload: (payload) => {
				const { model: name, stream, stream_options } = payload as Json;
				return {
					...{ model: name, stream, ...(stream_options ? { stream_options } : {}) },
					messages,
					tools,
					parallel_tool_calls: config.max_parallel_read_calls > 1,
					max_tokens: config.max_tokens,
					temperature: config.temperature,
					top_p: config.top_p,
					...(plain
						? {}
						: {
								top_k: config.top_k,
								chat_template_kwargs: { enable_thinking: config.thinking, preserve_thinking: true },
							}),
				};
			},
		})) {
			if (ev.type === "error") throw new Error(ev.error.errorMessage ?? "base model error");
			if (ev.type === "done") {
				const parts = ev.message.content;
				return {
					content: parts.flatMap((c) => (c.type === "text" ? [c.text] : [])).join(""),
					reasoning: parts.flatMap((c) => (c.type === "thinking" ? [c.thinking] : [])).join(""),
					calls: parts.flatMap((c) => (c.type === "toolCall" ? [c] : [])),
					cut: ev.message.stopReason === "length",
					usage: ev.message.usage,
				};
			}
		}
		throw new Error("base model stream ended without a reply");
	}

	type Turn = { text: string; calls: ToolCall[]; usage?: Usage };
	const stops = (said: string): Turn => {
		over = true;
		return { text: said, calls: [] };
	};
	const ends = (status: "success" | "failure", summary: string): Turn => {
		over = true;
		return { text: summary, calls: [toolCall("finish", { status, summary })] };
	};
	const counted = () => `${turns} answers`;
	/** RPent's retry budget: the feedback goes into the history, or false when the answers in a row that were no valid call are spent. */
	const retried = (feedback: string): boolean => {
		retries++;
		if (!brief || retries > brief.config.max_output_retries) return false;
		conversation.push(retryMessage(feedback));
		measured = undefined;
		return true;
	};
	const prompt = () => (measured === undefined ? undefined : measured + estimateTokens(conversation.slice(covered)));

	/** The model's next valid call as a call of the robot's, or the end of the episode. */
	async function decide(signal?: AbortSignal): Promise<Turn> {
		if (!brief) return stops("the opening came without RUA-R1's prompt; the planner stops.");
		const { config, tools } = brief;
		let usage: Usage | undefined;
		const add = (u: Usage) => {
			usage = usage
				? {
						input: usage.input + u.input,
						output: usage.output + u.output,
						cacheRead: usage.cacheRead + u.cacheRead,
						cacheWrite: usage.cacheWrite + u.cacheWrite,
						totalTokens: usage.totalTokens + u.totalTokens,
						cost: {
							input: usage.cost.input + u.cost.input,
							output: usage.cost.output + u.cost.output,
							cacheRead: usage.cost.cacheRead + u.cost.cacheRead,
							cacheWrite: usage.cost.cacheWrite + u.cost.cacheWrite,
							total: usage.cost.total + u.cost.total,
						},
					}
				: { ...u, cost: { ...u.cost } };
		};
		for (;;) {
			if (turns >= limit) return { ...ends("failure", `not done after ${counted()} (--ruar1-max-turns)`), usage };
			// Past the token trigger the history is compacted; a request that leaves no room for an answer gets one forced compaction.
			const trimmed = compact(conversation, config.compaction, tools, prompt());
			if (trimmed) {
				conversation = trimmed;
				measured = undefined;
			}
			let answer: Awaited<ReturnType<typeof ask>> | undefined;
			for (let attempt = 0; attempt < 2 && !answer; attempt++) {
				const size = prompt() ?? estimateTokens(conversation, tools);
				const forced = (tokens: number) => {
					const cut = attempt === 0 ? compact(conversation, config.compaction, tools, tokens, true) : undefined;
					if (cut) {
						conversation = cut;
						measured = undefined;
					}
					return Boolean(cut);
				};
				if (config.context_window - size < config.max_tokens) {
					if (forced(Math.max(size, config.context_window))) continue;
					return {
						...ends(
							"failure",
							`context_length_exceeded after ${counted()}: prompt tokens (${size}) leave less than max_tokens=${config.max_tokens} in context_window=${config.context_window}`,
						),
						usage,
					};
				}
				try {
					answer = await ask(signal);
				} catch (err) {
					const said = err instanceof Error ? err.message : String(err);
					if (signal?.aborted || !/context length|context_length|maximum context/i.test(said)) throw err;
					if (!forced(config.context_window))
						return {
							...ends("failure", `context_length_exceeded after ${counted()}: ${said.slice(0, 300)}`),
							usage,
						};
				}
			}
			if (!answer) return { ...ends("failure", `context_length_exceeded after ${counted()}`), usage };
			add(answer.usage);
			const { input, output, cacheRead, cacheWrite } = answer.usage;
			if (input + cacheRead + cacheWrite > 0) {
				measured = input + cacheRead + cacheWrite + output;
				covered = conversation.length + 1;
			}
			const turn = turns++;
			const [content, reasoning] = splitInlineThinking(answer.content, answer.reasoning);
			const calls = answer.calls.map((c, i) => ({
				id: `call_${turn}_${i}`,
				name: c.name,
				arguments: c.arguments as Json,
			}));
			conversation.push(
				assistantMessage(
					content,
					reasoning,
					calls.map((c) => ({
						id: c.id,
						type: "function",
						function: { name: c.name, arguments: JSON.stringify(c.arguments) },
					})),
				),
			);
			const entry = {
				turn: turn + 1,
				text: content ?? "",
				reasoning_chars: (reasoning ?? "").length,
				tokens: { input, output, cached: cacheRead },
			};
			const said = content ?? "";
			const fails = (error: string, summary: string): Turn => {
				pi.appendEntry(RUAR1_ENTRY, { ...entry, error });
				return { ...ends("failure", summary), usage };
			};
			if (answer.cut)
				return fails(
					"response_truncated",
					`response_truncated after ${counted()}: an answer reached the token limit`,
				);
			if (!calls.length)
				return fails(
					"planner_completed",
					`planner_completed after ${counted()}: the model answered without a tool call`,
				);
			const [first] = calls;
			const known = brief.tools.some((t) => t.function.name === first.name);
			const problem =
				calls.length > 1
					? (["tool_parallel_violation", ONE_CALL] as const)
					: !first.name || !known
						? (["tool_name", unknownTool(first.name)] as const)
						: undefined;
			if (problem) {
				if (!retried(problem[1])) return fails(problem[0], `${problem[0]} after ${counted()}: ${problem[1]}`);
				pi.appendEntry(RUAR1_ENTRY, { ...entry, error: problem[0] });
				continue;
			}
			pi.appendEntry(RUAR1_ENTRY, { ...entry, call: { name: first.name, arguments: first.arguments } });
			running = { id: first.id, name: first.name };
			const reads = (RUAR1_READS as readonly string[]).includes(first.name);
			return {
				text: said,
				calls: [
					reads
						? toolCall("ruar1_perceive", { name: first.name, arguments: first.arguments })
						: toolCall("ruar1_execute", { arguments: first.arguments }),
				],
				usage,
			};
		}
	}

	async function next(messages: Message[], signal?: AbortSignal): Promise<Turn> {
		if (over) return { text: "The RUA-R1 planner already ended this episode.", calls: [] };
		if (!pending)
			return pi.getActiveTools().includes("ruar1_brief")
				? { text: "", calls: [toolCall("ruar1_brief", {})] }
				: stops(
						"a RUA-R1 model needs a robot that serves RUA-R1's harness: LIBERO with --ruar1=true; the planner stops.",
					);
		const at = messages.findLastIndex((m) => m.role === "toolResult" && m.toolCallId === pending);
		const result = messages[at];
		if (result?.role !== "toolResult") return stops(`no result for ${pending}; the planner stops.`);
		// Results after the planner's own are another planner's calls: the robot is no longer where this result shows it.
		const others = messages.slice(at + 1).flatMap((m) => (m.role === "toolResult" ? [m.toolName] : []));
		if (others.length)
			return stops(
				`another planner's calls (${others.join(", ")}) ran after ${pending}: the robot is no longer where its result shows it; the planner stops.`,
			);
		const said = result.content.flatMap((c) => (c.type === "text" ? [c.text] : [])).join(" ");
		const now = (result.details as Partial<Ruar1Details> | undefined)?.ruar1;
		if (!now) return stops(`the robot refused: ${said.slice(0, 300)}; the planner stops.`);
		const pictures = result.content.flatMap((c) => (c.type === "image" ? [c] : []));
		if (read !== pending) {
			if (running !== undefined) {
				if (now.text === undefined) return stops("a tool call came back without its result; the planner stops.");
				const { id, name } = running;
				running = undefined;
				read = pending;
				if (now.invalid) {
					// The call was not run: RPent sends the feedback as a user message and no tool message.
					if (!retried(now.text)) return ends("failure", `${now.invalid} after ${counted()}: ${now.text}`);
				} else {
					retries = 0;
					conversation.push(toolReturnMessage(name, id, now.text, pictures));
				}
			} else if (!now.terminated && !now.truncated) {
				brief ??= now.brief;
				if (!brief) return stops("the opening came without RUA-R1's prompt; the planner stops.");
				if (pictures.length !== brief.image_cameras.length || !pictures.length)
					return stops("the opening came without its pictures; the planner stops.");
				limit ||= brief.config.max_turns;
				conversation = [openingMessage(brief, pictures)];
				read = pending;
			}
		}
		if (now.terminated) return ends("success", `the robot reports the task done after ${counted()}`);
		if (now.truncated) return ends("failure", `environment_step_limit: the episode was cut off after ${counted()}`);
		return decide(signal);
	}

	function streamSimple(m: Model<Api>, context: TranscriptContext, options?: SimpleStreamOptions) {
		const stream = createAssistantMessageEventStream();
		const message: AssistantMessage = {
			role: "assistant",
			content: [],
			api: m.api,
			provider: m.provider,
			model: m.id,
			usage: { ...USAGE, cost: { ...USAGE.cost } },
			stopReason: "stop",
			timestamp: Date.now(),
		};
		// pi marks its one-off summaries with cacheRetention "none", which may carry the session's id.
		if (session === undefined || options?.sessionId !== session || options?.cacheRetention === "none") {
			message.stopReason = "error";
			message.errorMessage = NOT_A_TURN;
			stream.push({ type: "error", reason: "error", error: message });
			stream.end();
			return stream;
		}
		next(context.messages as Message[], options?.signal).then(
			(turn) => {
				if (turn.usage) message.usage = turn.usage;
				stream.push({ type: "start", partial: message });
				if (turn.text) {
					message.content.push({ type: "text", text: turn.text });
					stream.push({ type: "text_start", contentIndex: 0, partial: message });
					stream.push({ type: "text_delta", contentIndex: 0, delta: turn.text, partial: message });
					stream.push({ type: "text_end", contentIndex: 0, content: turn.text, partial: message });
				}
				for (const c of turn.calls) {
					const contentIndex = message.content.push(c) - 1;
					stream.push({ type: "toolcall_start", contentIndex, partial: message });
					stream.push({ type: "toolcall_end", contentIndex, toolCall: c, partial: message });
				}
				message.stopReason = turn.calls.length ? "toolUse" : "stop";
				stream.push({ type: "done", reason: message.stopReason, message });
				stream.end();
			},
			(err) => {
				message.stopReason = options?.signal?.aborted ? "aborted" : "error";
				message.errorMessage = err instanceof Error ? err.message : String(err);
				stream.push({ type: "error", reason: message.stopReason, error: message });
				stream.end();
			},
		);
		return stream;
	}

	pi.registerProvider(
		createProvider({
			id: "ruar1",
			name: "RUA-R1",
			auth: { apiKey: { name: "RUA-R1", resolve: async () => ({ auth: {} }) } },
			models: [
				{
					id: base,
					name: `RUA-R1: ${base}`,
					api: "ruar1",
					provider: "ruar1",
					baseUrl: "",
					reasoning: false,
					input: ["text", "image"],
					cost: ZERO,
					contextWindow: 100_000_000,
					maxTokens: 8192,
				} as Model<"ruar1">,
			],
			api: { stream: streamSimple, streamSimple },
		}),
	);

	pi.on("session_start", (_e, ctx) => {
		registry = ctx.modelRegistry;
		session = ctx.sessionManager.getSessionId();
		// The session's earlier calls keep their ids (../../planner/call-ids.ts); the episode starts afresh.
		ids = highestCallNumber(ctx.sessionManager, CALL_ID);
		pending = read = running = brief = measured = undefined;
		over = false;
		conversation = [];
		turns = retries = covered = 0;
		const asked = pi.getFlag("ruar1-max-turns");
		limit = Number(asked || 0);
		if (!Number.isInteger(limit) || limit < 0 || (asked && limit < 1))
			throw new Error(`--ruar1-max-turns must be a whole number above 0, not ${asked}`);
	});
}
