/**
 * `eta0/<provider>/<id>`: an ETA0 model (arXiv 2612.40976) as the planner of a robot that serves its observation and
 * segments.
 *
 *   pi -p -e packages/embodied/src/robots/libero -e packages/embodied/src/modes/eta0 --eta0=true \
 *     --libero-type standard --suite libero_object --task 0 --seed 0 \
 *     --model eta0/<provider>/<served name> "Solve the task."
 *
 * ETA0 reads, in one conversation, each observation as two pictures and a JSON text (the external camera, the wrist
 * camera with the measured tool point and the base's axes drawn on it, the measured state) and answers with one JSON
 * action: a motion segment, or `finish`. This provider holds that conversation as ETA0's minimal harness writes it
 * (its system prompt, the answers with their reasoning, what each segment did, a refusal's reason; the pictures of the
 * last eight observations, older ones replaced by a line of text) and asks a model of pi's registry for each answer
 * with ETA0's sampling settings. The base model is served over the OpenAI chat-completions API by vLLM; its address
 * and key are the registry's. The texts come from the robot (../../primitives/eta0.ts), which writes them in Python
 * as ETA0's harness does. A segment is one `eta0_segment` call; the first turn is `eta0_observe`.
 *
 * The episode ends with `finish` when the robot reports it over, when the model answers `finish`, and after
 * --eta0-max-calls answers or --eta0-max-actions segments (the minimal harness's 120 and 40). An answer that is no
 * action, names another observation or was cut off is told so ("Rejected: ...") and asked again, as the harness
 * does. Every answer is an `eta0_step` entry: the text, the action or the reason, the tokens.
 *
 * Like the other planners that play the session's own turns (../../planner/fan-out.ts), it answers only a request of
 * the session's own loop, reads the result of its own pending call, and stops when another planner's calls follow it.
 *
 * The prompt and the loop are ported from github.com/OpenMOSS/OpenETA @0dfc5fe6, eta0_sim/actions.txt,
 * eta0/harness.py and eta0/run.py's ExecutorPolicy (Copyright contributors to the OpenETA project, Apache License,
 * Version 2.0). Modified by pi-embodied: written in TypeScript over pi's model registry, as the harness's minimal
 * loop: without the context compaction, the visual queries (bbox, mark_point), the task progress tool and the
 * feedback of the simulator's own success on `finish`, which ETA0's reported runs had, and without its request-level
 * workbench, supervisor and retry of a cut-off answer.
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
import type { Eta0Details } from "../../primitives/eta0.ts";

type Json = Record<string, unknown>;

/** One session entry per answer of the model. */
export const ETA0_ENTRY = "eta0_step";
const CALL_ID = "eta0_";
/** The minimal harness's budgets, and the observations whose pictures stay in the conversation. */
const CALLS = 120;
const ACTIONS = 40;
const KEEP = 8;
const OMITTED = "[Older image omitted; text retained.]";
/** ExecutorPolicy's request: the seed goes up by one with every answer. */
const SEED = 1234;
const SAMPLING = {
	temperature: 0.8,
	top_p: 0.95,
	presence_penalty: 0,
	max_tokens: 16384,
	top_k: 20,
	repetition_penalty: 1.08,
	chat_template_kwargs: { enable_thinking: true, preserve_thinking: true },
};
const ZERO = { input: 0, output: 0, cacheRead: 0, cacheWrite: 0 };
const USAGE: Usage = { ...ZERO, totalTokens: 0, cost: { ...ZERO, total: 0 } };
/** What a request gets that is not a turn of the session's own loop (../../robots/humanclaw/provider.ts, NOT_A_TURN). */
const NOT_A_TURN =
	"eta0 answers the episode's observations and no other request; --aux-model names a model for the checks that take one";

/** eta0_sim/actions.txt, word for word. */
export const SYSTEM =
	'You control a Franka robot from current external RGB, wrist RGB with measured TCP overlay, and robot-base proprioception. Solve the given instruction by reacting to fresh observations. No demonstration or target oracle is provided.\nAll positions and lengths are millimetres in robot0_base. Rotation vectors are axis-angle vectors in degrees, NOT Euler angles. Their direction is the rotation axis and norm is the angle. Red/green/blue overlay axes are robot-base X/Y/Z translated to the measured TCP; tick spacing is 10 mm. They are not tool-local axes or grasp/contact evidence.\nReturn one complete JSON object in the final answer. Use one of:\n{"stage":"move_to","observation_id":"COPY_CURRENT","delta_position_mm":[dx,dy,dz],"delta_rotation_vector_deg":[rx,ry,rz],"gripper_command":"open","horizon_ticks":30}\nThis is the TOTAL displacement from the CURRENT MEASURED pose, along robot-base axes. Rotation is composed R_target = R_delta @ R_current. Both deltas zero means no intentional pose change. For more than one tick, interpolate from measured pose to the target; do not apply the full delta repeatedly.\nOr {"stage":"motion_traj","schema_version":"interactive-keynodes-mm-rotvec-v1","observation_id":"COPY_CURRENT","coordinate_frame":"robot0_base","control_hz":20,"horizon_ticks":30,"gripper_command":"open","knots":[{"tick":0,"position_base_mm":[x,y,z],"rotation_vector_deg":[rx,ry,rz]},{"tick":29,"position_base_mm":[x,y,z],"rotation_vector_deg":[rx,ry,rz]}]}\nTrajectory positions and orientations are ABSOLUTE controller equilibrium goals. Rotation vectors use the principal branch (norm at most 180 degrees, allowing rounding). Knot ticks strictly increase, begin at 0 and end at horizon_ticks-1. The executor linearly interpolates position and quaternion-SLERPs orientation, never linearly interpolating rotation vectors. For a one-tick segment, give one knot at tick 0.\nEach segment is 1–60 ticks at 20 Hz. Gripper is open, close or hold, constant over the segment; end a segment before changing it. Workspace bounds are +/-2000 mm on each robot-base axis. Tracking error over 180 mm interrupts and reobserves. Requested goals are not measured arrival, and closing alone is not proof of grasp. Inspect fresh images and measured feedback to decide approach, contact, transport and release. No automatic grasp, planner, avoidance, settle or physical retry is added.\nUse {"stage":"finish","observation_id":"COPY_CURRENT"} to end the attempt. Success is determined only by the native benchmark, never by that claim. Prior images/actions are historical, not current evidence. Up to 40 motion segments and 120 model calls are available.';

const text = (value: string) => ({ type: "text", text: value });

/** The action of an answer: the whole content as one JSON object, a fence around it left out. */
export function parseAction(content: string): Json {
	let body = content.trim();
	if (body.startsWith("```") && body.endsWith("```")) {
		const first = body.indexOf("\n");
		if (first < 0) throw new Error("list index out of range");
		body = body.slice(first + 1, body.lastIndexOf("```"));
	}
	let action: unknown;
	try {
		action = JSON.parse(body);
	} catch (e) {
		throw new Error((e as Error).message);
	}
	if (typeof action !== "object" || action === null || Array.isArray(action))
		throw new Error("one JSON object required");
	return action as Json;
}

/** The conversation with the pictures of all but the last `keep` observations replaced by a line of text. */
export function evicted(conversation: Json[], observations: number[], keep = KEEP): Json[] {
	const old = new Set(observations.slice(0, Math.max(0, observations.length - keep)));
	return conversation.map((m, i) =>
		old.has(i)
			? { ...m, content: (m.content as Json[]).map((part) => (part.type === "image_url" ? text(OMITTED) : part)) }
			: m,
	);
}

/** The base model of `--model eta0/<provider>/<id>`, from argv (pi resolves models before flags). */
export function eta0Base(argv: readonly string[] = process.argv): string | undefined {
	for (let i = 0; i < argv.length; i++) {
		const v = argv[i] === "--model" ? argv[i + 1] : argv[i].startsWith("--model=") ? argv[i].slice(8) : undefined;
		if (v?.startsWith("eta0/")) return v.slice("eta0/".length);
	}
	return undefined;
}

export default function eta0(pi: ExtensionAPI, base = eta0Base()) {
	pi.registerFlag("eta0-max-calls", {
		type: "string",
		default: "",
		description: `How many answers an ETA0 model gives in an episode (${CALLS})`,
	});
	pi.registerFlag("eta0-max-actions", {
		type: "string",
		default: "",
		description: `How many motion segments an ETA0 model runs in an episode (${ACTIONS})`,
	});
	if (!base) return;
	let registry: ModelRegistry | undefined;
	/** The session's id, which pi sends with every request of the session's own loop. */
	let session: string | undefined;
	let ids = 0;
	let pending: string | undefined;
	/** The call whose result is in the conversation: pi asks the same turn again after a transport error. */
	let read: string | undefined;
	let over = false;
	let conversation: Json[] = [];
	/** The conversation's observation messages, by index, and the id of the latest. */
	let observations: number[] = [];
	let current: string | undefined;
	let calls = 0;
	let actions = 0;
	let rejections = 0;
	let maxCalls = CALLS;
	let maxActions = ACTIONS;

	const toolCall = (name: string, args: Json): ToolCall => {
		const call = { type: "toolCall" as const, id: callId(CALL_ID, ++ids), name, arguments: args };
		pending = call.id;
		return call as ToolCall;
	};

	/** One request over the conversation: the answer's content, its reasoning, and whether it was written to its end. */
	async function ask(
		signal?: AbortSignal,
	): Promise<{ content: string; reasoning: string; whole: boolean; usage: Usage }> {
		const at = (base as string).indexOf("/");
		const model = registry?.find((base as string).slice(0, at), (base as string).slice(at + 1));
		if (!registry || !model) throw new Error(`eta0: unknown base model ${base}`);
		if (model.api !== "openai-completions")
			throw new Error(`eta0: ${base} is served over ${model.api}; an ETA0 model needs vLLM's openai-completions`);
		const request = { messages: [{ role: "user", content: ".", timestamp: Date.now() } as Message] };
		const messages = evicted(conversation, observations);
		const seed = SEED + calls;
		for await (const ev of registry.streamSimple(model, request, {
			maxRetries: 2,
			signal,
			onPayload: (payload) => {
				const { model: name, stream, stream_options } = payload as Json;
				return {
					...{ model: name, stream, ...(stream_options ? { stream_options } : {}) },
					messages,
					seed,
					...SAMPLING,
				};
			},
		})) {
			if (ev.type === "error") throw new Error(ev.error.errorMessage ?? "base model error");
			if (ev.type === "done") {
				const parts = ev.message.content;
				return {
					content: parts.flatMap((c) => (c.type === "text" ? [c.text] : [])).join(""),
					reasoning: parts.flatMap((c) => (c.type === "thinking" ? [c.thinking] : [])).join(""),
					whole: ev.message.stopReason === "stop",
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
	const counted = () => `${calls} answers and ${actions} segments`;

	async function next(messages: Message[], signal?: AbortSignal): Promise<Turn> {
		if (over) return { text: "The ETA0 planner already ended this episode.", calls: [] };
		if (!pending)
			return pi.getActiveTools().includes("eta0_observe")
				? { text: "", calls: [toolCall("eta0_observe", {})] }
				: stops(
						"an ETA0 model needs a robot that serves its observation and segments: LIBERO with --eta0=true; the planner stops.",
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
		const now = (result.details as Partial<Eta0Details> | undefined)?.eta0;
		if (!now) return stops(`the robot refused: ${said.slice(0, 300)}; the planner stops.`);
		if (read !== pending) {
			if (now.execution !== undefined) actions++;
			if (now.terminated) return ends("success", `the robot reports the task done after ${counted()}`);
			if (now.truncated) return ends("failure", `the episode was cut off after ${counted()}`);
			if (now.rejected !== undefined) {
				rejections++;
				conversation.push({ role: "user", content: [text(`Rejected: ${now.rejected}`)] });
			} else {
				const seen = now.observation;
				const images = result.content.filter((c) => c.type === "image");
				if (!seen || images.length !== 2 || seen.cameras.join() !== "external,wrist_overlay")
					return stops("an observation came without its two pictures; the planner stops.");
				if (now.execution !== undefined) conversation.push({ role: "user", content: [text(now.execution)] });
				const picture = (c: (typeof images)[number]) => ({
					type: "image_url",
					image_url: { url: `data:${c.mimeType};base64,${c.data}` },
				});
				if (!conversation.length) conversation.push({ role: "system", content: SYSTEM });
				observations.push(conversation.length);
				conversation.push({
					role: "user",
					content: [
						text("External RGB"),
						picture(images[0]),
						text("Wrist RGB with measured TCP overlay"),
						picture(images[1]),
						text(seen.context),
					],
				});
				current = seen.observation_id;
			}
			read = pending;
		}
		const usage: Usage = { ...USAGE, cost: { ...USAGE.cost } };
		for (;;) {
			if (calls >= maxCalls) return { ...ends("failure", `not done after ${counted()} (--eta0-max-calls)`), usage };
			if (actions >= maxActions)
				return { ...ends("failure", `not done after ${counted()} (--eta0-max-actions)`), usage };
			const answer = await ask(signal);
			calls++;
			for (const k of ["input", "output", "cacheRead", "cacheWrite", "totalTokens"] as const)
				usage[k] += answer.usage[k];
			conversation.push({
				role: "assistant",
				content: answer.content,
				...(answer.reasoning ? { reasoning_content: answer.reasoning } : {}),
			});
			const { input, output, cacheRead } = answer.usage;
			const entry = {
				call: calls,
				text: answer.content,
				reasoning_chars: answer.reasoning.length,
				tokens: { input, output, cached: cacheRead },
			};
			let action: Json;
			try {
				if (!answer.whole) throw new Error("incomplete generation");
				action = parseAction(answer.content);
				if (action.observation_id !== current) throw new Error("stale or missing observation_id");
				if (action.stage === "finish" && Object.keys(action).sort().join() !== "observation_id,stage")
					throw new Error("finish requires exactly stage and observation_id");
			} catch (e) {
				const error = (e as Error).message;
				pi.appendEntry(ETA0_ENTRY, { ...entry, error });
				rejections++;
				conversation.push({ role: "user", content: [text(`Rejected: ${error}`)] });
				continue;
			}
			pi.appendEntry(ETA0_ENTRY, { ...entry, action });
			if (action.stage === "finish")
				return { ...ends("success", `the model ended the attempt after ${counted()}`), usage };
			return { text: answer.content, calls: [toolCall("eta0_segment", { action })], usage };
		}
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
			id: "eta0",
			name: "ETA0",
			auth: { apiKey: { name: "ETA0", resolve: async () => ({ auth: {} }) } },
			models: [
				{
					id: base,
					name: `ETA0: ${base}`,
					api: "eta0",
					provider: "eta0",
					baseUrl: "",
					reasoning: false,
					input: ["text", "image"],
					cost: ZERO,
					contextWindow: 100_000_000,
					maxTokens: 16_384,
				} as Model<"eta0">,
			],
			api: { stream: streamSimple, streamSimple },
		}),
	);

	pi.on("session_start", (_e, ctx) => {
		registry = ctx.modelRegistry;
		session = ctx.sessionManager.getSessionId();
		// The session's earlier calls keep their ids (../../planner/call-ids.ts); the episode starts afresh.
		ids = highestCallNumber(ctx.sessionManager, CALL_ID);
		pending = read = current = undefined;
		over = false;
		conversation = [];
		observations = [];
		calls = actions = rejections = 0;
		const whole = (flag: string, standard: number) => {
			const n = Number(pi.getFlag(flag) || standard);
			if (!Number.isInteger(n) || n < 1)
				throw new Error(`--${flag} must be a whole number above 0, not ${pi.getFlag(flag)}`);
			return n;
		};
		maxCalls = whole("eta0-max-calls", CALLS);
		maxActions = whole("eta0-max-actions", ACTIONS);
	});
}
