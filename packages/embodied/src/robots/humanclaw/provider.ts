/**
 * `humanclaw-psv/<base>`: HumanCLAW's paper planner (prompt v4 + verifier v3, ./psv.ts) as a pi model.
 *
 *   pi -e packages/embodied/src/robots/humanclaw --units=both --humanclaw-mode paper \
 *     --model humanclaw-psv/selfhost/muse-glimmer-30b --episode one "Solve the task."
 *
 * Every turn is one decision of HumanCLAW's evaluator loop: the latest ego image from the robot's
 * `look` / `act` result, the text history this provider keeps (evaluator._history_item rows, one
 * `humanclaw_psv_step` session entry per decision; every session start begins it afresh, as the robot
 * resets the env for each episode it starts), the planner request to the
 * base model (the prompt text, then the image; temperature 0, --humanclaw-max-tokens, a JSON-object
 * response format, the SDK's two transport retries, no system prompt, no tools, no transcript), up to 5
 * attempts at the same state,
 * the verifier where its route asks for one, and the final action as one `act` call (unit + param,
 * which the robot maps back through HumanCLAW's own `_chooser_action`). The decision record goes to
 * the robot on DECISION_EVENT so the env server's metric recorder and step JSON get the planner's
 * raw JSON. The first turn is `look`; a done episode ends with `finish`. Each decision reads the result
 * of the planner's own pending call; when results of other calls follow it (another planner acted, after a
 * switch of model away and back), the robot is no longer where that result shows it, and the episode ends
 * instead. Like ../../planner/ensemble.ts it reads --model from argv and registers nothing unless it is
 * `humanclaw-psv/<base>`.
 *
 * pi sends the session's id with every request of the session's own loop, and marks its one-off
 * summaries as not to be cached. A decision is made only for a request that carries that id and not
 * that mark; any other request to this model gets an error and leaves the episode where it is (the
 * base model is asked by the planner, not through this model). So a check that asks the session's
 * model when no other is named for it (a reviewed approval) gets that error unless one is named
 * (`--aux-model`, `--approval-model`), and the dashboard's model check and pi's own summaries, which
 * always ask the session's model, get it too.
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
import { unitOf } from "./actions.ts";
import { type Decision, historyItem, PsvPlanner } from "./psv.ts";

/** pi.events channel: the decision the next `act` executes (the robot records it on the env server). */
export const DECISION_EVENT = "pi-embodied:humanclaw-decision";
/** One session entry per decision: the planner/verifier record, the history row and the planner state. */
export const PSV_ENTRY = "humanclaw_psv_step";
/** The planner's tool call ids are this and a number (../../planner/call-ids.ts). */
const CALL_ID = "psv_";
type Json = Record<string, unknown>;

const ZERO = { input: 0, output: 0, cacheRead: 0, cacheWrite: 0 };
const USAGE: Usage = { ...ZERO, totalTokens: 0, cost: { ...ZERO, total: 0 } };
/**
 * What a request gets that is not a turn of the session's own loop, as an error. The asker puts it behind a colon
 * or inside parentheses in a message of its own, so it has no full stop; and it holds no word that pi's retry, or the
 * fallback planner by default (../../planner/fallback.ts), takes for a failure worth another try or another model.
 */
const NOT_A_TURN =
	"humanclaw-psv plans the episode's steps and answers no other request; --aux-model names a model for the checks that take one";

/** The base model of `--model humanclaw-psv/<provider>/<id>`, from argv (pi resolves models before flags). */
export function psvBase(argv: readonly string[] = process.argv): string | undefined {
	for (let i = 0; i < argv.length; i++) {
		const v = argv[i] === "--model" ? argv[i + 1] : argv[i].startsWith("--model=") ? argv[i].slice(8) : undefined;
		if (v?.startsWith("humanclaw-psv/")) return v.slice("humanclaw-psv/".length);
	}
	return undefined;
}

export function mountPsv(pi: ExtensionAPI, base: string, ask?: (m: Json[]) => Promise<{ text: string; usage?: Json }>) {
	let registry: ModelRegistry | undefined;
	let history: Json[] = [];
	let pending: string | undefined;
	let over = false;
	let ids = 0;
	let image: { data: string; mimeType: string } | undefined;
	let jsonFormatSupported = true;
	/** The session's id, which pi sends with every request of the session's own loop. */
	let session: string | undefined;

	/** One base-model request: the prompt text, then the current ego image (planner._message). */
	const request = async (prompt: string, _stage: string, signal?: AbortSignal) => {
		const content: Json[] = [
			{ type: "text", text: prompt },
			...(image ? [{ type: "image", data: image.data, mimeType: image.mimeType }] : []),
		];
		if (ask) return ask(content);
		if (!registry) throw new Error("humanclaw-psv: no session");
		const i = base.indexOf("/");
		const model = registry.find(base.slice(0, i), base.slice(i + 1));
		if (!model) throw new Error(`humanclaw-psv: unknown base model ${base}`);
		const json = pi.getFlag("humanclaw-json-format") !== false;
		const timestamp = Date.now();
		for (let attempt = 0; attempt < 2; attempt++) {
			let retryAsText = false;
			let message: AssistantMessage | undefined;
			for await (const ev of registry.streamSimple(
				model,
				{ messages: [{ role: "user", content, timestamp } as unknown as Message] },
				{
					temperature: 0,
					// The paper leaves reasoning at each model's default; --humanclaw-reasoning sets a level.
					...(String(pi.getFlag("humanclaw-reasoning") ?? "")
						? { reasoning: String(pi.getFlag("humanclaw-reasoning")) as SimpleStreamOptions["reasoning"] }
						: {}),
					maxTokens: Number(pi.getFlag("humanclaw-max-tokens") ?? 4096) || 4096,
					// The paper's adapter is the OpenAI SDK at its default max_retries=2 per attempt (408/409/429,
					// 5xx and connection errors); pi-ai's openai-completions retries 0 times unless told. A
					// paper-consistency parameter, not a flag: the 5-attempt loop above it is the planner's own.
					maxRetries: 2,
					signal,
					// The release's adapter asks for a JSON object (configs/models/vllm_openai_compatible.json).
					onPayload: (payload) =>
						json && jsonFormatSupported && model.api === "openai-completions"
							? { ...(payload as Json), response_format: { type: "json_object" } }
							: undefined,
				},
			)) {
				if (ev.type === "done") message = ev.message;
				if (ev.type === "error") {
					const error = ev.error.errorMessage ?? "base model error";
					// NInfer explicitly rejects constrained JSON. Retry this same observation in text
					// mode, then keep using the existing JSON parser; never turn a protocol error into a walk.
					if (
						json &&
						jsonFormatSupported &&
						model.api === "openai-completions" &&
						/"code"\s*:\s*"response_format_not_supported"/.test(error)
					) {
						jsonFormatSupported = false;
						retryAsText = true;
						pi.appendEntry("humanclaw_response_format", {
							base,
							format: "text",
							reason: "response_format_not_supported",
						});
						break;
					}
					throw new Error(error);
				}
			}
			if (retryAsText) continue;
			if (!message) throw new Error("base model stream ended without a reply");
			const text = message.content.flatMap((c) => (c.type === "text" ? [c.text] : [])).join("");
			return { text, usage: { prompt_tokens: message.usage.input, completion_tokens: message.usage.output } };
		}
		throw new Error("humanclaw-psv: response format negotiation failed");
	};
	const planner = new PsvPlanner(request);

	const toolCall = (name: string, args: Json): ToolCall => ({
		type: "toolCall",
		id: callId(CALL_ID, ++ids),
		name,
		arguments: args as ToolCall["arguments"],
	});

	async function next(messages: Message[], signal?: AbortSignal): Promise<{ text: string; calls: ToolCall[] }> {
		if (over) return { text: "The HumanCLAW planner already ended this episode.", calls: [] };
		if (!pending) {
			const c = toolCall("look", {});
			pending = c.id;
			return { text: "look (the first ego image)", calls: [c] };
		}
		// At the bound the turn fails here, before the base model is asked or a decision is written.
		callId(CALL_ID, ids + 1);
		const at = messages.findLastIndex((m) => m.role === "toolResult" && m.toolCallId === pending);
		const result = messages[at];
		if (!result || result.role !== "toolResult") {
			over = true;
			return { text: `no result for ${pending}; the planner stops.`, calls: [] };
		}
		// Results after the planner's own are another planner's calls: the robot is no longer where this result shows it.
		const others = messages.slice(at + 1).flatMap((m) => (m.role === "toolResult" ? [m.toolName] : []));
		if (others.length) {
			over = true;
			return {
				text: `another planner's calls (${others.join(", ")}) ran after ${pending}: the robot is no longer where its result shows it; the planner stops.`,
				calls: [],
			};
		}
		const details = (result.details ?? {}) as Json;
		if (result.isError) {
			over = true;
			const t = result.content.flatMap((c) => (c.type === "text" ? [c.text] : [])).join(" ");
			return { text: `the robot refused: ${t.slice(0, 300)}; the planner stops.`, calls: [] };
		}
		if (details.done === true) {
			over = true;
			const c = toolCall("finish", {
				status: details.stopped ? "success" : "failure",
				summary: details.stopped ? "Stop/Stand chosen by the planner" : `max steps reached (${details.step})`,
			});
			return { text: "episode over", calls: [c] };
		}
		const img = [...result.content].reverse().find((c) => c.type === "image") as
			| { data: string; mimeType: string }
			| undefined;
		if (!img) throw new Error("humanclaw-psv: the observation carries no ego image");
		image = img;
		if (planner.instruction === undefined) planner.reset(String(details.instruction ?? ""));
		const step = history.length;
		const decision: Decision = await planner.act(history, signal);
		const item = historyItem(step, decision);
		history.push(item);
		pi.appendEntry(PSV_ENTRY, { step, decision, history_item: item, state: planner.state() });
		pi.events.emit(DECISION_EVENT, decision);
		const { unit, param } = unitOf(decision.action);
		const c = toolCall("act", param === undefined ? { unit } : { unit, param });
		pending = c.id;
		return { text: `${decision.action.action_name}`, calls: [c] };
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
		// Not the session's own loop asking for its next step: answered with an error, before anything of the episode
		// is read or changed. pi marks its one-off summaries with cacheRetention "none", the bug report's included,
		// which carries the session's id.
		if (session === undefined || options?.sessionId !== session || options?.cacheRetention === "none") {
			message.stopReason = "error";
			message.errorMessage = NOT_A_TURN;
			stream.push({ type: "error", reason: "error", error: message });
			stream.end();
			return stream;
		}
		next(context.messages as Message[], options?.signal).then(
			(turn) => {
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
			id: "humanclaw-psv",
			name: "HumanCLAW plan-skill-verify",
			auth: { apiKey: { name: "HumanCLAW PSV", resolve: async () => ({ auth: {} }) } },
			models: [
				{
					id: base,
					name: `HumanCLAW PSV: ${base}`,
					api: "humanclaw-psv",
					provider: "humanclaw-psv",
					baseUrl: "",
					reasoning: false,
					input: ["text", "image"],
					cost: ZERO,
					contextWindow: 100_000_000,
					maxTokens: 16_384,
				} as Model<"humanclaw-psv">,
			],
			api: { stream: streamSimple, streamSimple },
		}),
	);

	pi.on("session_start", (_e, ctx) => {
		registry = ctx.modelRegistry;
		session = ctx.sessionManager.getSessionId();
		// The session's earlier calls keep their ids: the next one goes on from them (../../planner/call-ids.ts).
		ids = highestCallNumber(ctx.sessionManager, CALL_ID);
		jsonFormatSupported = true;
		// The robot resets the env for each episode it starts, so the planner starts afresh: the decisions an earlier
		// start wrote stay in the file, but its history and state are not this episode's.
		history = [];
		pending = undefined;
		over = false;
		planner.instruction = undefined;
	});
	return { planner, history: () => history, streamSimple };
}
