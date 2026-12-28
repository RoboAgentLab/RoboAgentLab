/**
 * `prime/<provider>/<id>`: a PRIME model (arXiv 2612.33800) as the planner of a robot that serves its observation and
 * its Python tool.
 *
 *   pi -p -e packages/embodied/src/robots/libero -e packages/embodied/src/modes/prime --prime=true \
 *     --libero-type standard --suite libero_object --task 0 --seed 0 \
 *     --model prime/<provider>/<served name> "Solve the task."
 *
 * PRIME-27B writes one Python program a turn against a fixed interface (move_tcp, the gripper functions, wait, look,
 * get_cloud, ...), and reads at the start of every turn the robot's state, two camera pictures and the remaining
 * budget. This provider holds that conversation as PRIME's runtime writes it (agent_runtime/runner.py): the system
 * prompt, each turn's observation and budget messages, the model's answers with their tool calls, the tool results,
 * the pictures of the last three observations, and the host's sentences for an answer that was cut off, empty or
 * without a tool call. It asks a model of pi's registry for each answer with the two tool definitions and the
 * settings of PRIME's evaluation. All of these texts and settings come from the robot (../../primitives/prime.ts),
 * which writes them in Python as PRIME's runtime does. A turn here is two calls: `prime_observe`, then `prime_exec`
 * with the program the model wrote.
 *
 * The episode ends with `finish` when the robot reports it over, when the model calls its own `finish`, and after
 * --prime-max-turns answers (PRIME's 60) or its token budget. Every answer is a `prime_step` entry.
 *
 * Like the other planners that play the session's own turns (../../planner/fan-out.ts), it answers only a request of
 * the session's own loop, reads the result of its own pending call, and stops when another planner's calls follow it.
 *
 * The loop and the host's sentences are ported from github.com/UMass-Embodied-AGI/PRIME @3fe253a9,
 * agent_runtime/runner.py and agent_runtime/history.py (Copyright the PRIME authors, Apache License, Version 2.0).
 * Modified by pi-embodied: written in TypeScript over pi's model registry. The history window drops the oldest turn
 * once a request's prompt reached the window, without the runtime's exact token count before each request; of
 * several tool calls in one answer only the first runs.
 */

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
import type { PrimeBrief, PrimeDetails } from "../../primitives/prime.ts";

type Json = Record<string, unknown>;

/** One session entry per answer of the model. */
export const PRIME_ENTRY = "prime_step";
const CALL_ID = "prime_";
const MAX_CODE_CHARS = 100_000;
const ZERO = { input: 0, output: 0, cacheRead: 0, cacheWrite: 0 };
const USAGE: Usage = { ...ZERO, totalTokens: 0, cost: { ...ZERO, total: 0 } };
/** What a request gets that is not a turn of the session's own loop (../../robots/humanclaw/provider.ts, NOT_A_TURN). */
const NOT_A_TURN =
	"prime answers the episode's observations and no other request; --aux-model names a model for the checks that take one";

// agent_runtime/runner.py and history.py, word for word.
const EMPTY_REPLY =
	"Your previous reply had no final text or tool call. No tools were executed; the environment has not advanced. Return a complete valid tool call for the next action, or call finish if you intend to end the episode.";
const TEXT_WITHOUT_TOOL_CALL =
	"Your previous reply had no tool call. No tools were executed; the environment has not advanced. Return a tool call for the next action, or call finish to end the episode.";
const ONE_ROBOT_CALL = "At most one robot-control tool call is allowed per model turn; no calls in this batch executed";
const FIRST_CALL_ONLY = "Only the first tool call of a reply is executed; this call was not";
export const OLD_IMAGE = "[Old RGB image omitted. This message describes a past observation.]";
export const truncationFeedback = (turn: number, maxTokens: number) =>
	`Host feedback: turn ${turn} reached its generation budget (configured maximum ${maxTokens} tokens); the response was truncated (finish_reason=length). No tools from that turn were executed. The returned visible text remains in history; thinking is not included. Use the visible text and tool results to continue and complete your next output within the current turn budget.`;

const text = (value: string) => ({ type: "text", text: value });
const image = (c: { data: string; mimeType: string }) => ({
	type: "image_url",
	image_url: { url: `data:${c.mimeType};base64,${c.data}` },
});
/** A Python list of strings as `repr` writes it, and the tool result of a call that was not run, as PRIME's runtime writes it. */
const pyList = (names: string[]) => `[${names.map((n) => `'${n}'`).join(", ")}]`;
export const invalidCall = (error: string) =>
	`{"ok": false, "reason": "invalid_tool_call", "details": {"error": ${JSON.stringify(error)}}}`;

/** In place: the pictures of all but the last `keep` messages that hold any become a line of text. */
export function pruneImages(messages: Json[], keep: number): void {
	const batches = messages.filter(
		(m) => Array.isArray(m.content) && (m.content as Json[]).some((part) => part.type === "image_url"),
	);
	for (const m of batches.slice(0, Math.max(0, batches.length - keep)))
		m.content = (m.content as Json[]).map((part) => (part.type === "image_url" ? text(OLD_IMAGE) : part));
}

/** Without the oldest answer and what followed it up to the next answer; the messages before the first answer stay. */
export function dropOldestTurn(messages: Json[]): Json[] {
	const starts = messages.flatMap((m, i) => (m.role === "assistant" ? [i] : []));
	return starts.length < 2 ? messages : [...messages.slice(0, starts[0]), ...messages.slice(starts[1])];
}

/** Why a tool call of the model is not one of PRIME's two, in its runtime's words, or undefined. */
export function refusal(name: string, args: Json): string | undefined {
	const wanted = name === "python_exec" ? "code" : name === "finish" ? "reason" : undefined;
	if (!wanted) return `Unknown tool: ${name}`;
	const unknown = Object.keys(args)
		.filter((k) => k !== wanted)
		.sort();
	const missing = wanted in args ? [] : [wanted];
	if (unknown.length || missing.length)
		return `Invalid arguments: unknown=${pyList(unknown)}, missing=${pyList(missing)}`;
	const value = args[wanted];
	if (name === "python_exec" && (typeof value !== "string" || value.length > MAX_CODE_CHARS))
		return `code must be a Python string of at most ${MAX_CODE_CHARS} characters`;
	if (name === "finish" && (typeof value !== "string" || !value.trim())) return "reason must be a nonempty string";
	return undefined;
}

/** The base model of `--model prime/<provider>/<id>`, from argv (pi resolves models before flags). */
export function primeBase(argv: readonly string[] = process.argv): string | undefined {
	for (let i = 0; i < argv.length; i++) {
		const v = argv[i] === "--model" ? argv[i + 1] : argv[i].startsWith("--model=") ? argv[i].slice(8) : undefined;
		if (v?.startsWith("prime/")) return v.slice("prime/".length);
	}
	return undefined;
}

export default function prime(pi: ExtensionAPI, base = primeBase()) {
	pi.registerFlag("prime-max-turns", {
		type: "string",
		default: "",
		description: "How many answers a PRIME model gives in an episode (its evaluation's 60)",
	});
	if (!base) return;
	let registry: ModelRegistry | undefined;
	/** The session's id, which pi sends with every request of the session's own loop. */
	let session: string | undefined;
	let ids = 0;
	let pending: string | undefined;
	/** The call whose result is in the conversation: pi asks the same turn again after a transport error. */
	let read: string | undefined;
	/** The model's own id of the program that runs, which its tool message answers. */
	let running: string | undefined;
	let over = false;
	let brief: PrimeBrief | undefined;
	let conversation: Json[] = [];
	/** The pictures a program's show() made, which the next observation carries. */
	let shown: { data: string; mimeType: string }[] = [];
	let turns = 0;
	let tokens = 0;
	let window = false;
	let limit = 0;

	const toolCall = (name: string, args: Json): ToolCall => {
		const call = { type: "toolCall" as const, id: callId(CALL_ID, ++ids), name, arguments: args };
		pending = call.id;
		return call as ToolCall;
	};

	/** One request over the conversation: the answer's text, reasoning and tool calls, and whether it was cut off. */
	async function ask(signal?: AbortSignal) {
		const at = (base as string).indexOf("/");
		const model = registry?.find((base as string).slice(0, at), (base as string).slice(at + 1));
		if (!registry || !model || !brief) throw new Error(`prime: unknown base model ${base}`);
		if (model.api !== "openai-completions")
			throw new Error(`prime: ${base} is served over ${model.api}; a PRIME model needs vLLM's openai-completions`);
		const request = { messages: [{ role: "user", content: ".", timestamp: Date.now() } as Message] };
		const { config, tools } = brief;
		const messages = conversation;
		for await (const ev of registry.streamSimple(model, request, {
			maxRetries: 2,
			signal,
			onPayload: (payload) => {
				const { model: name, stream, stream_options } = payload as Json;
				return {
					...{ model: name, stream, ...(stream_options ? { stream_options } : {}) },
					messages,
					tools,
					tool_choice: "auto",
					parallel_tool_calls: false,
					temperature: config.temperature,
					max_tokens: config.max_tokens,
					...(config.extra_body ?? {}),
					...(config.thinking_token_budget == null ? {} : { thinking_token_budget: config.thinking_token_budget }),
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
	/** The next turn's observation, or the end of the episode when its answers are spent. */
	const observes = (said = ""): Turn => {
		if (brief && turns >= limit) return ends("failure", `not done after ${counted()} (--prime-max-turns)`);
		if (brief && tokens >= brief.config.max_total_tokens)
			return ends(
				"failure",
				`not done after ${counted()}: the token budget of ${brief.config.max_total_tokens} is spent`,
			);
		turns++;
		return {
			text: said,
			calls: [toolCall("prime_observe", { turn: turns, ...(brief ? { total_tokens: tokens } : { brief: true }) })],
		};
	};

	async function next(messages: Message[], signal?: AbortSignal): Promise<Turn> {
		if (over) return { text: "The PRIME planner already ended this episode.", calls: [] };
		if (!pending)
			return pi.getActiveTools().includes("prime_observe")
				? observes()
				: stops(
						"a PRIME model needs a robot that serves its observation and Python tool: LIBERO with --prime=true; the planner stops.",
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
		const now = (result.details as Partial<PrimeDetails> | undefined)?.prime;
		if (!now) return stops(`the robot refused: ${said.slice(0, 300)}; the planner stops.`);
		const images = result.content.flatMap((c) => (c.type === "image" ? [c] : []));
		if (read !== pending) {
			if (running !== undefined) {
				// A program ran: its result answers the model's call, its pictures wait for the next observation.
				if (now.result === undefined) return stops("a program came back without its result; the planner stops.");
				conversation.push({ role: "tool", tool_call_id: running, content: now.result });
				running = undefined;
				shown = images;
			} else if (!now.terminated && !now.truncated) {
				const seen = now.observation;
				brief ??= now.brief;
				if (!brief) return stops("the first observation came without PRIME's prompt; the planner stops.");
				if (!seen || images.length !== seen.cameras.length || !images.length)
					return stops("an observation came without its pictures; the planner stops.");
				limit ||= brief.config.max_turns;
				if (!conversation.length) conversation.push({ role: "system", content: brief.system });
				if (window) conversation = dropOldestTurn(conversation);
				conversation.push({
					role: "user",
					content: [
						text(seen.observation),
						...seen.cameras.flatMap((name, i) => [text(`Camera: ${name}`), image(images[i])]),
						...shown.flatMap((c) => [text("Tool analysis image:"), image(c)]),
					],
				});
				shown = [];
				conversation.push({ role: "user", content: seen.budget });
				pruneImages(conversation, brief.config.image_history_limit);
			}
			read = pending;
		}
		if (now.terminated) return ends("success", `the robot reports the task done after ${counted()}`);
		if (now.truncated) return ends("failure", `the episode was cut off after ${counted()}`);
		if (now.result !== undefined) return observes();
		if (!brief) return stops("the first observation came without PRIME's prompt; the planner stops.");

		const answer = await ask(signal);
		const usage: Usage = { ...answer.usage, cost: { ...answer.usage.cost } };
		tokens += answer.usage.totalTokens;
		if (answer.usage.input >= brief.config.history_window_tokens) window = true;
		const { input, output, cacheRead } = answer.usage;
		const entry = {
			turn: turns,
			text: answer.content,
			reasoning_chars: answer.reasoning.length,
			tokens: { input, output, cached: cacheRead },
		};
		const visible = answer.content.trim().length > 0;
		const host = (said: string, error: string): Turn => {
			pi.appendEntry(PRIME_ENTRY, { ...entry, error });
			conversation.push({ role: "user", content: said });
			return { ...observes(answer.content), usage };
		};
		if (answer.cut) {
			// The visible text stays, the thinking and any tool calls do not.
			if (visible) conversation.push({ role: "assistant", content: answer.content });
			return host(truncationFeedback(turns, brief.config.max_tokens), "truncated");
		}
		if (!answer.calls.length && !visible) return host(EMPTY_REPLY, "empty_response");
		const message: Json = {
			role: "assistant",
			content: answer.content,
			...(answer.reasoning ? { reasoning_content: answer.reasoning } : {}),
		};
		if (!answer.calls.length) {
			conversation.push(message);
			return host(TEXT_WITHOUT_TOOL_CALL, "text_without_tool_call");
		}
		conversation.push({
			...message,
			tool_calls: answer.calls.map((c) => ({
				id: c.id,
				type: "function",
				function: { name: c.name, arguments: JSON.stringify(c.arguments) },
			})),
		});
		const robotCalls = answer.calls.filter((c) => c.name === "python_exec").length;
		const [first, ...rest] = answer.calls;
		const why = robotCalls > 1 ? ONE_ROBOT_CALL : refusal(first.name, first.arguments as Json);
		for (const c of rest)
			conversation.push({
				role: "tool",
				tool_call_id: c.id,
				content: invalidCall(robotCalls > 1 ? ONE_ROBOT_CALL : FIRST_CALL_ONLY),
			});
		if (why !== undefined) {
			pi.appendEntry(PRIME_ENTRY, { ...entry, error: why });
			// The refused call is answered before any later one's message.
			conversation.splice(conversation.length - rest.length, 0, {
				role: "tool",
				tool_call_id: first.id,
				content: invalidCall(why),
			});
			return { ...observes(answer.content), usage };
		}
		pi.appendEntry(PRIME_ENTRY, { ...entry, call: { name: first.name, arguments: first.arguments } });
		if (first.name === "finish")
			return {
				...ends("success", `the model ended the attempt after ${counted()}: ${first.arguments.reason}`),
				usage,
			};
		running = first.id;
		return { text: answer.content, calls: [toolCall("prime_exec", { code: first.arguments.code })], usage };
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
			id: "prime",
			name: "PRIME",
			auth: { apiKey: { name: "PRIME", resolve: async () => ({ auth: {} }) } },
			models: [
				{
					id: base,
					name: `PRIME: ${base}`,
					api: "prime",
					provider: "prime",
					baseUrl: "",
					reasoning: false,
					input: ["text", "image"],
					cost: ZERO,
					contextWindow: 100_000_000,
					maxTokens: 8192,
				} as Model<"prime">,
			],
			api: { stream: streamSimple, streamSimple },
		}),
	);

	pi.on("session_start", (_e, ctx) => {
		registry = ctx.modelRegistry;
		session = ctx.sessionManager.getSessionId();
		// The session's earlier calls keep their ids (../../planner/call-ids.ts); the episode starts afresh.
		ids = highestCallNumber(ctx.sessionManager, CALL_ID);
		pending = read = running = brief = undefined;
		over = window = false;
		conversation = [];
		shown = [];
		turns = tokens = 0;
		const asked = pi.getFlag("prime-max-turns");
		limit = Number(asked || 0);
		if (!Number.isInteger(limit) || limit < 0 || (asked && limit < 1))
			throw new Error(`--prime-max-turns must be a whole number above 0, not ${asked}`);
	});
}
