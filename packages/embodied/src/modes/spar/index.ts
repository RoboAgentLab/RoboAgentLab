/**
 * `spar/<provider>/<id>`: a SPAR model (arXiv 2612.22941) as the planner of a robot that serves setpoints.
 *
 *   pi -p -e packages/embodied/src/robots/libero -e packages/embodied/src/modes/spar --setpoints=true \
 *     --libero-type standard --suite libero_spatial --task 0 --seed 0 \
 *     --model spar/<provider>/<served name> "Solve the task."
 *
 * SPAR answers each observation (the measured state as JSON, then the camera images) with one JSON block that changes
 * every quantity of the state, in one conversation that keeps every earlier turn with its images. This provider holds
 * that conversation and writes it as the released zero-CoT ("Fast") checkpoints were trained on it: the system prompt
 * with the robot's own description of its scene, temperature 0, thinking off, and the reply begun for the model up to
 * the first colon of the block, which is where its numbers start. The base model is a model of pi's registry served
 * over the OpenAI chat-completions API by vLLM (the begun reply, `continue_final_message`, is vLLM's); its address and
 * key are the registry's. The answer becomes one `setpoint_delta` call (../../primitives/setpoints.ts). The first turn
 * is `setpoint_state`.
 *
 * The episode ends with `finish` when the robot reports it over, after --spar-max-turns answers or the control steps
 * the robot gives an episode (SPAR's evaluation: 35, and by suite), and at an answer that is no action (as SPAR's own
 * evaluation, which does not ask again). Every answer is a `spar_step` entry: the text, the action, the tokens.
 *
 * `--spar-schedule` puts the episode on a clock that runs while the model answers (./schedule.ts): `sync` waits for each
 * answer, `async` is AsyncRUA, which also asks for a forecast of the next answer and lets the arm start on it.
 *
 * Like the other planners that play the session's own turns (../../planner/fan-out.ts), it answers only a request of
 * the session's own loop, reads the result of its own pending call, and stops when another planner's calls follow it.
 *
 * The prompt and the answer's checks are ported from github.com/manyuan97/spar @57390605, spar/inference/edge_engine.py
 * (Copyright contributors to the SPAR project, Apache License, Version 2.0). Modified by pi-embodied: written in
 * TypeScript over pi's model registry, without the image cache ids, the speculative decoding and the history
 * compaction, which change the speed and, compaction apart, not the request the model reads.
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
import type { SetpointDetails, Setpoints } from "../../primitives/setpoints.ts";
import {
	executed,
	type Forecast,
	noteFields,
	type Prediction,
	SCHEDULES,
	type Schedule,
	settle,
	TIMED_TURNS,
	type Turn as TimedTurn,
	type Timing,
	targetOf,
	timingOf,
} from "./schedule.ts";

type Json = Record<string, unknown>;
type Observation = NonNullable<SetpointDetails["setpoints"]["observation"]>;

/** One session entry per answer of the model. */
export const SPAR_ENTRY = "spar_step";
/** One session entry at the end of an episode on a clock: its time, and where the control steps went. */
export const SPAR_CLOCK_ENTRY = "spar_clock";
const CALL_ID = "spar_";
/** The answers SPAR's evaluation gives an episode. */
const TURNS = 35;
/** The most control steps one action may take. */
const MOTION_STEPS = 100;
const MAX_TOKENS = 160;
const ZERO = { input: 0, output: 0, cacheRead: 0, cacheWrite: 0 };
const USAGE: Usage = { ...ZERO, totalTokens: 0, cost: { ...ZERO, total: 0 } };
/** What a request gets that is not a turn of the session's own loop (../../robots/humanclaw/provider.ts, NOT_A_TURN). */
const NOT_A_TURN =
	"spar answers the episode's observations and no other request; --aux-model names a model for the checks that take one";

const SYSTEM = `You are controlling a robot. Each turn you see the robot's current state and its camera images, and you respond with the next action.

## OBSERVATION

The robot is made of named parts, and each part has named quantities you can set. Every turn begins with the current value of every such quantity, grouped by part, followed by the camera images:

{"<part>": {"<quantity>": <value>, ...}, ...}

Lengths are in centimeters and angles in radians; any other quantity is a plain number. Nothing beyond these names is given about what each quantity corresponds to.

## ACTION

The action changes the listed quantities by these amounts:

{"<part>": {"<quantity>": <change>, ...}, ...}

Write the change of every quantity; 0 leaves a quantity as it is.

## EXECUTION

The action ends once every target is reached and the robot is at rest. If something keeps a target from being reached, the robot stops there and the action ends. Either way, you then receive the next observation.

## RESPONSE FORMAT

End your response with exactly one fenced json block containing the action, and nothing after it:

\`\`\`json
<action>
\`\`\`

{environment}## TASK

{instruction}`;
const REMINDER = "The current camera frames follow. End your response with one json block containing the next action.";

export function systemPrompt(environment: string, instruction: string): string {
	const scene = environment.trim() ? `## ENVIRONMENT\n\n${environment.trim()}\n\n` : "";
	return SYSTEM.replace("{environment}", () => scene).replace("{instruction}", () => instruction.trim());
}

/** A number as Python's json writes a float: 0.1 cm (0.01 rad for an angle), a whole one with `.0`. */
function shown(name: string, value: number): string {
	const v = Number(value.toFixed(["roll", "pitch", "yaw"].includes(name) ? 2 : 1));
	return Number.isInteger(v) ? `${v}.0` : String(v);
}

/** The state as the model reads it, byte for byte what Python's `json.dumps` gives. */
export function stateText(state: Setpoints): string {
	const parts = Object.entries(state).map(
		([part, q]) =>
			`"${part}": {${Object.entries(q)
				.map(([k, v]) => `"${k}": ${shown(k, v)}`)
				.join(", ")}}`,
	);
	return `{${parts.join(", ")}}`;
}

/** The reply's beginning, up to the first colon and without the space after it: a negative number's token takes it in. */
export function begun(state: Setpoints): string {
	const [part, quantities] = Object.entries(state)[0];
	return `\`\`\`json\n{"${part}": {"${Object.keys(quantities)[0]}":`;
}

/** The action of an answer: its last fenced block, with exactly the state's parts and quantities, each a finite number. */
export function parseAction(text: string, state: Setpoints): Setpoints {
	const block = [...text.matchAll(/```json\s*(\{[\s\S]*?\})\s*```/g)].at(-1)?.[1];
	if (!block) throw new Error("no fenced json block");
	const raw = JSON.parse(block) as Json;
	const same = (a: object, b: object) =>
		JSON.stringify(Object.keys(a).sort()) === JSON.stringify(Object.keys(b).sort());
	if (!same(raw, state)) throw new Error(`parts ${Object.keys(raw).join(", ")}, not ${Object.keys(state).join(", ")}`);
	for (const [part, quantities] of Object.entries(state)) {
		const given = raw[part];
		if (typeof given !== "object" || given === null || !same(given, quantities))
			throw new Error(`${part} has not exactly ${Object.keys(quantities).join(", ")}`);
		for (const [k, v] of Object.entries(given))
			if (typeof v !== "number" || !Number.isFinite(v)) throw new Error(`${part}.${k} is no finite number`);
	}
	return raw as Setpoints;
}

/** The base model of `--model spar/<provider>/<id>`, from argv (pi resolves models before flags). */
export function sparBase(argv: readonly string[] = process.argv): string | undefined {
	for (let i = 0; i < argv.length; i++) {
		const v = argv[i] === "--model" ? argv[i + 1] : argv[i].startsWith("--model=") ? argv[i].slice(8) : undefined;
		if (v?.startsWith("spar/")) return v.slice("spar/".length);
	}
	return undefined;
}

export default function spar(pi: ExtensionAPI, base = sparBase()) {
	pi.registerFlag("spar-max-turns", {
		type: "string",
		default: "",
		description: `How many answers a SPAR model gives in an episode (${TURNS}; ${TIMED_TURNS} with a --spar-schedule)`,
	});
	pi.registerFlag("spar-max-steps", {
		type: "string",
		default: "",
		description:
			"The control steps an episode of a SPAR model has, in place of the suite's own (with a --spar-schedule, a slow server spends them waiting)",
	});
	pi.registerFlag("spar-time-scale", {
		type: "string",
		default: "1",
		description:
			"With a --spar-schedule: the factor on the measured times of the answers before they are played, as if the server were faster (below 1) or slower",
	});
	pi.registerFlag("spar-schedule", {
		type: "string",
		default: "off",
		description:
			"The clock while a SPAR model answers: off (the simulator waits), sync (the arm waits, in control steps) or async (AsyncRUA: the arm starts on a forecast of the answer)",
	});
	if (!base) return;
	let registry: ModelRegistry | undefined;
	/** The session's id, which pi sends with every request of the session's own loop. */
	let session: string | undefined;
	let ids = 0;
	let pending: string | undefined;
	let over = false;
	let conversation: Json[] = [];
	let turns = 0;
	let steps = 0;
	let schedule: Schedule = "off";
	let limit = TURNS;
	/** --spar-max-steps; 0: the suite's own budget. */
	let maxSteps = 0;
	/** --spar-time-scale, on every measured time. */
	let scale = 1;
	/** On a clock: the turn whose motion runs, the forecast the coming one starts on, and the episode's time so far. */
	let running: { turn: TimedTurn; timing: Timing } | undefined;
	let forecast: Forecast | undefined;
	let spent = { episode_ms: 0, idle_ms: 0, execution_steps: 0, idle_steps: 0, provisional_steps: 0, braking_steps: 0 };
	let early = 0;

	const toolCall = (name: string, args: Json): ToolCall => {
		const call = { type: "toolCall" as const, id: callId(CALL_ID, ++ids), name, arguments: args };
		pending = call.id;
		return call as ToolCall;
	};

	/** One request over `messages`, the reply begun with `start`; `ms` and `fields` time it (./schedule.ts). */
	async function ask(
		messages: Json[],
		start: string,
		signal?: AbortSignal,
	): Promise<{ text: string; usage: Usage; ms: number; fields: Prediction["fields"] }> {
		const at = (base as string).indexOf("/");
		const model = registry?.find((base as string).slice(0, at), (base as string).slice(at + 1));
		if (!registry || !model) throw new Error(`spar: unknown base model ${base}`);
		if (model.api !== "openai-completions")
			throw new Error(`spar: ${base} is served over ${model.api}; a SPAR model needs vLLM's openai-completions`);
		const request = { messages: [{ role: "user", content: ".", timestamp: Date.now() } as Message] };
		const fields: Prediction["fields"] = [];
		let text = start;
		const asked = performance.now();
		let last = asked;
		for await (const ev of registry.streamSimple(model, request, {
			maxRetries: 2,
			signal,
			onPayload: (payload) => {
				const { model: name, stream, stream_options } = payload as Json;
				return {
					...{ model: name, stream, ...(stream_options ? { stream_options } : {}) },
					messages: [...messages, { role: "assistant", content: start }],
					...{ temperature: 0, max_tokens: MAX_TOKENS, chat_template_kwargs: { enable_thinking: false } },
					...{ continue_final_message: true, add_generation_prompt: false },
					...{ stop: ["```"], include_stop_str_in_output: true },
				};
			},
		})) {
			if (ev.type === "error") throw new Error(ev.error.errorMessage ?? "base model error");
			if (ev.type === "text_delta") {
				last = performance.now();
				text += ev.delta;
				noteFields(text, fields, (last - asked) * scale);
			}
			if (ev.type === "done")
				return {
					text: start + ev.message.content.flatMap((c) => (c.type === "text" ? [c.text] : [])).join(""),
					usage: ev.message.usage,
					ms: (last - asked) * scale,
					fields,
				};
		}
		throw new Error("base model stream ended without a reply");
	}

	type Turn = { text: string; calls: ToolCall[]; usage?: Usage };
	/** The episode is over: on a clock, its time is recorded. */
	const close = () => {
		if (!over && schedule !== "off" && turns) {
			spent.episode_ms = spent.idle_ms + executed(spent);
			pi.appendEntry(SPAR_CLOCK_ENTRY, { schedule, time_scale: scale, turns, ...spent, early_transitions: early });
		}
		over = true;
	};
	const stops = (text: string): Turn => {
		close();
		return { text, calls: [] };
	};
	const ends = (status: "success" | "failure", summary: string): Turn => {
		close();
		return { text: summary, calls: [toolCall("finish", { status, summary })] };
	};

	async function next(messages: Message[], signal?: AbortSignal): Promise<Turn> {
		if (over) return { text: "The SPAR planner already ended this episode.", calls: [] };
		if (!pending)
			return pi.getActiveTools().includes("setpoint_state")
				? { text: "", calls: [toolCall("setpoint_state", {})] }
				: stops(
						"a SPAR model needs a robot that serves setpoints: LIBERO with --setpoints=true; the planner stops.",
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
		const now = (result.details as Partial<SetpointDetails> | undefined)?.setpoints;
		if (!now) return stops(`the robot refused: ${said.slice(0, 300)}; the planner stops.`);
		steps += now.steps_used;
		if (running && now.clock) {
			const { turn, timing } = running;
			const out = settle(turn, timing, now.clock, now.outcome, now.terminated || now.truncated);
			spent.idle_ms += out.wait_ms;
			for (const k of ["execution_steps", "idle_steps", "provisional_steps", "braking_steps"] as const)
				spent[k] += now.clock[k];
			if (now.outcome === "early_transition") early++;
			forecast = out.forecast;
		}
		running = undefined;
		if (now.terminated) return ends("success", `the robot reports the task done after ${turns} actions`);
		if (now.truncated) return ends("failure", `the episode was cut off after ${turns} actions`);
		const seen = now.observation as Observation;
		const images = result.content.filter((c) => c.type === "image");
		if (images.length !== seen.cameras.length)
			return stops("an observation came without its images; the planner stops.");
		const suite = schedule === "off" ? seen.step_budget : (seen.timed_step_budget ?? seen.step_budget);
		const budget = maxSteps || suite;
		if (turns >= limit) return ends("failure", `not done after ${turns} actions (--spar-max-turns)`);
		if (steps >= budget) return ends("failure", `not done after ${steps} control steps, the episode's budget`);

		if (!conversation.length)
			conversation.push({ role: "system", content: systemPrompt(seen.environment, seen.instruction) });
		const observed = (state: Setpoints) => ({
			role: "user",
			content: [
				{ type: "text", text: `${stateText(state)}\n\n${REMINDER}` },
				...images.flatMap((c, i) => [
					{ type: "text", text: `[${seen.cameras[i]}]` },
					{ type: "image_url", image_url: { url: `data:${c.mimeType};base64,${c.data}` } },
				]),
			],
		});
		conversation.push(observed(seen.state));
		let answer: Awaited<ReturnType<typeof ask>>;
		try {
			answer = await ask(conversation, begun(seen.state), signal);
		} catch (e) {
			// pi asks again for the same turn after a transport error: the observation is not in the conversation twice.
			conversation.pop();
			throw e;
		}
		conversation.push({ role: "assistant", content: answer.text });
		turns++;
		const { input, output, cacheRead } = answer.usage;
		const entry = {
			turn: turns,
			text: answer.text,
			tokens: { input, output, cached: cacheRead },
			...(schedule === "off" ? {} : { ms: answer.ms }),
		};
		let action: Setpoints;
		try {
			action = parseAction(answer.text, seen.state);
		} catch (e) {
			pi.appendEntry(SPAR_ENTRY, { ...entry, error: String(e) });
			spent.idle_ms += (forecast?.delay_ms ?? 0) + answer.ms;
			return { ...ends("failure", `answer ${turns} is no action: ${(e as Error).message}`), usage: answer.usage };
		}
		const changes = Object.assign({}, ...Object.values(action));
		if (schedule === "off") {
			pi.appendEntry(SPAR_ENTRY, { ...entry, action });
			const max_steps = Math.min(MOTION_STEPS, budget - steps);
			return {
				text: answer.text,
				calls: [toolCall("setpoint_delta", { ...changes, max_steps })],
				usage: answer.usage,
			};
		}
		const target = targetOf(seen.state, action);
		const usage = answer.usage;
		let next: Prediction | undefined;
		let guess: Json | undefined;
		if (schedule === "async" && turns < limit) {
			// The latest images and the state expected at the target. Only what was observed stays in the conversation.
			// Without a forecast the arm waits for the next answer: a failed request is no reason to end the turn.
			try {
				const ahead = await ask([...conversation, observed(target)], begun(target), signal);
				for (const k of ["input", "output", "cacheRead", "cacheWrite", "totalTokens"] as const)
					usage[k] += ahead.usage[k];
				next = { ms: ahead.ms, fields: [] };
				guess = { text: ahead.text, ms: ahead.ms };
				next.action = parseAction(ahead.text, seen.state);
			} catch (e) {
				if (signal?.aborted) throw e;
				guess = { ...guess, error: String(e) };
			}
		}
		const update: Prediction = { action, ms: answer.ms, fields: answer.fields };
		const turn: TimedTurn = { state: seen.state, update, forecast, next, target };
		const timing = timingOf(turn);
		running = { turn, timing };
		pi.appendEntry(SPAR_ENTRY, { ...entry, action, timing, ...(guess ? { forecast: guess } : {}) });
		const call = toolCall("setpoint_delta", { ...changes, timing: { ...timing, budget: budget - steps } });
		return { text: answer.text, calls: [call], usage };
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
			id: "spar",
			name: "SPAR",
			auth: { apiKey: { name: "SPAR", resolve: async () => ({ auth: {} }) } },
			models: [
				{
					id: base,
					name: `SPAR: ${base}`,
					api: "spar",
					provider: "spar",
					baseUrl: "",
					reasoning: false,
					input: ["text", "image"],
					cost: ZERO,
					contextWindow: 100_000_000,
					maxTokens: 16_384,
				} as Model<"spar">,
			],
			api: { stream: streamSimple, streamSimple },
		}),
	);

	pi.on("session_start", (_e, ctx) => {
		registry = ctx.modelRegistry;
		session = ctx.sessionManager.getSessionId();
		// The session's earlier calls keep their ids (../../planner/call-ids.ts); the episode starts afresh.
		ids = highestCallNumber(ctx.sessionManager, CALL_ID);
		pending = undefined;
		over = false;
		conversation = [];
		turns = steps = early = 0;
		running = forecast = undefined;
		spent = { episode_ms: 0, idle_ms: 0, execution_steps: 0, idle_steps: 0, provisional_steps: 0, braking_steps: 0 };
		schedule = pi.getFlag("spar-schedule") as Schedule;
		if (!SCHEDULES.includes(schedule))
			throw new Error(`--spar-schedule must be one of ${SCHEDULES.join(", ")}, not ${schedule}`);
		limit = Number(pi.getFlag("spar-max-turns") || (schedule === "off" ? TURNS : TIMED_TURNS));
		if (!Number.isInteger(limit) || limit < 1)
			throw new Error(`--spar-max-turns must be a whole number above 0, not ${pi.getFlag("spar-max-turns")}`);
		scale = Number(pi.getFlag("spar-time-scale") || 1);
		if (!(scale > 0 && Number.isFinite(scale)))
			throw new Error(`--spar-time-scale must be a number above 0, not ${pi.getFlag("spar-time-scale")}`);
		maxSteps = Number(pi.getFlag("spar-max-steps") || 0);
		if (!Number.isInteger(maxSteps) || maxSteps < 0)
			throw new Error(`--spar-max-steps must be a whole number above 0, not ${pi.getFlag("spar-max-steps")}`);
	});
}
