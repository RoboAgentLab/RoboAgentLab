/**
 * Ensemble: a planner whose every turn is N candidate turns plus one synthesis (CaP-X's
 * query_single_model_ensemble / query_model_ensemble, capx/llm/client.py).
 *
 *   pi -p -e src/<robot> --model ensemble/<base> [--ensemble-temps 0.3,0.7,1.0] ... "Solve the task."
 *   pi -p -e src/<robot> --model ensemble/selfhost/muse-glimmer-30b --ensemble-models relay/gpt-6-astra,selfhost/muse-glimmer-30b ...
 *
 * `ensemble/<base>` is a model whose turn asks the candidates in parallel with the same transcript
 * (system prompt, tools, images): the base model at each `--ensemble-temps` (default 0.3,0.7,1.0),
 * or each model of `--ensemble-models` (at its own default temperature; with `--ensemble-temps`
 * too, every model at every temperature). Then `--ensemble-synth-model` (default the base) is asked
 * once with the same transcript plus a user note listing the candidates that answered (their text
 * and proposed tool calls, none of which ran); its reply, tool calls included, is the turn. A
 * candidate that fails, or runs past `--ensemble-timeout` seconds (default 180; 0 = none), is
 * left out; the turn fails only when all of them fail (with the first
 * candidate's error, so pi's own retry judges it as usual) or the synthesis fails. An abort ends
 * the turn as aborted. Each turn writes a `planner_ensemble` entry {turn, candidates: [{model,
 * temperature, ok, error?, text, tool_calls, cost_usd, tokens, ms}], synth, cost_usd}, with each
 * candidate's full text and call arguments; `result()`
 * gives `ensemble` {candidates, synth, turns, candidate_calls, candidate_failures, synth_failures,
 * cost_usd} for the `robot_result` row.
 *
 * Cost: the turn's message is the synthesis reply with `usage.cost` replaced by the sum over every
 * call of the turn (the candidates, failed ones that reported usage included, and the synthesis);
 * its token counts stay the synthesis call's own, since pi sizes the context from them. So
 * `--max-cost` (../robot.ts sums `usage.cost` at message_end) and pi's session cost see every call
 * exactly once, and nothing goes through VLM_COST_EVENT. Streaming is per turn: the synthesis
 * events are relayed once it has completed.
 *
 * Temperatures are only sent where they take effect: a candidate whose delegate's request would not
 * carry them, by pi-ai's own rule (./fan-out.ts droppedTemperature: the Anthropic adapter with thinking
 * on, an OpenAI model that takes one only at the reasoning effort none, a model that takes none), fails
 * the turn with a configuration error instead of recording a temperature the model never saw.
 *
 * A delegate may be another wrapper: `--model ensemble/fallback/<primary> --fallback-model <backup>`
 * runs every candidate and the synthesis through ./fallback.ts's `fallback/<primary>`.
 *
 * A model that plays the session's own episode (Flash's replay, the fine-tuned policy, HumanCLAW's planner,
 * MotorMind, a recorded session's replay: `PLAYS_TURNS`) takes each request of the session's own loop for a turn
 * of that episode, and every candidate and the synthesis is such a request. As a candidate it is asked beside
 * the others in one turn, and its step is not the one that runs; as the synthesis model it answers from its own
 * episode, whatever the candidates propose. So it is no delegate: a turn whose candidates or synthesis model name one,
 * directly or as the primary or backup (--fallback-model, read from the command line as ./fallback.ts reads it) of
 * a `fallback/...` delegate, fails with a configuration error before any delegate is asked.
 *
 * `--max-api-concurrency` (./api-gate.ts): the gate holds one slot for the turn; the first candidate
 * lane and the synthesis use it, and each further parallel lane takes a slot of its own through
 * `acquire`, so with n = 1 the candidates run one after another.
 *
 * What it shares with the sample-and-score planner (./score.ts) is ./fan-out.ts: the buffered calls, the
 * fan-out under the gate, the cost sum, the refusals above and the sizing below.
 *
 * Like ./fallback.ts, the module reads `--model` from `argv` (pi resolves the model before it reads
 * the flags) and registers nothing unless it is `ensemble/<base>`; `defineRobot` mounts it, or
 * `-e packages/embodied/src/planner/ensemble.ts` without a robot. At session start the session's model object
 * is sized to the smallest delegate's contextWindow and maxTokens (a `fallback/<primary>` delegate's being the smaller
 * of its primary's and its backup's, as ./fallback.ts sizes its own session).
 */

import {
	type Api,
	type AssistantMessage,
	type AssistantMessageEvent,
	type AssistantMessageEventStream,
	createAssistantMessageEventStream,
	createProvider,
	type Message,
	type Model,
	type SimpleStreamOptions,
	type TranscriptContext,
} from "@earendil-works/pi-ai";
import type { ExtensionAPI, ModelRegistry } from "@earendil-works/pi-coding-agent";
import {
	brief,
	type Candidate,
	call,
	callsOf,
	commaList,
	crossCandidates,
	droppedTemperature,
	errored,
	fanOut,
	findModel,
	fit,
	label,
	limitsOf,
	ok,
	playerAmong,
	sumCost,
	textOf,
	USAGE,
	usd,
	watchGate,
	ZERO_COST,
} from "./fan-out.ts";

export { type Candidate, ignoresTemperature, PLAYS_TURNS, playsTurns } from "./fan-out.ts";

/** The custom entry written for each ensemble turn. */
export const ENSEMBLE_ENTRY = "planner_ensemble";
export const DEFAULT_TEMPS = [0.3, 0.7, 1.0];

/** `--model ensemble/<base>` from `argv` (`--model value` or `--model=value`; the last one, which pi uses). */
export function ensembleArgs(argv: readonly string[]): { base?: string } {
	const i = argv.map((a) => a === "--model" || a.startsWith("--model=")).lastIndexOf(true);
	const model = i < 0 ? undefined : argv[i] === "--model" ? argv[i + 1] : argv[i].slice("--model=".length);
	return { base: model?.startsWith("ensemble/") ? model.slice("ensemble/".length) : undefined };
}

/** The candidate calls: every model (default the base) at every temperature (default DEFAULT_TEMPS, none with --ensemble-models). */
export function candidates(base: string, models?: string, temps?: string): Candidate[] {
	const ms = commaList(models);
	const ts = commaList(temps).map(Number);
	if (ts.some((t) => !Number.isFinite(t) || t < 0)) throw new Error(`ensemble: bad --ensemble-temps ${temps}`);
	const temperatures: (number | undefined)[] = ts.length ? ts : ms.length ? [undefined] : DEFAULT_TEMPS;
	return crossCandidates(ms.length ? ms : [base], temperatures);
}

/** The user note the synthesis model sees after the transcript: the candidates' text and proposed calls. */
export function synthesisPrompt(answered: { candidate: Candidate; message: AssistantMessage }[]): string {
	const parts = answered.map(({ candidate, message }, i) => {
		const calls = callsOf(message);
		const shown = calls.length
			? calls.map((c) => `- ${c.name} ${JSON.stringify(c.arguments)}`).join("\n")
			: "(no tool call)";
		return `<candidate index="${i + 1}" model="${label(candidate)}">\ntext: ${textOf(message) || "(none)"}\ntool calls:\n${shown}\n</candidate>`;
	});
	return [
		`[ensemble] ${answered.length} candidate next steps were proposed for the conversation above. None of their tool calls has run.`,
		...parts,
		"Synthesize the best next step. Analyze critically and assume no candidate is fully correct; prefer explicit checks over assumptions; combine the best ideas; where candidates disagree fundamentally, choose the more robust approach. Reply as the assistant's next turn and make the tool calls yourself.",
	].join("\n\n");
}

/** Register `ensemble/<base>` when `argv` asks for it; returns `result()` for the robot's row, or undefined. */
export function ensemble(pi: ExtensionAPI, argv: readonly string[] = process.argv) {
	const { base } = ensembleArgs(argv);
	if (!base) return undefined;
	pi.registerFlag("ensemble-temps", {
		type: "string",
		description: `Candidate temperatures for --model ensemble/<base> (comma list; default ${DEFAULT_TEMPS.join(",")}, none with --ensemble-models)`,
	});
	pi.registerFlag("ensemble-models", {
		type: "string",
		description: "Candidate models (provider/model, comma list) instead of the base model",
	});
	pi.registerFlag("ensemble-timeout", {
		type: "string",
		default: "180",
		description: "Seconds each candidate call may take before it counts as failed (0 = no limit)",
	});
	pi.registerFlag("ensemble-synth-model", {
		type: "string",
		description: "Model (provider/model) that synthesizes the candidates into the turn (default the base)",
	});

	let registry: ModelRegistry | undefined;
	const gate = watchGate(pi);
	const counts = { turns: 0, candidate_calls: 0, candidate_failures: 0, synth_failures: 0, cost_usd: 0 };
	const config = () => {
		const list = candidates(
			base,
			pi.getFlag("ensemble-models") as string | undefined,
			pi.getFlag("ensemble-temps") as string | undefined,
		);
		return { list, synth: String(pi.getFlag("ensemble-synth-model") || base) };
	};
	const delegate = (ref: string) => {
		const m = findModel(registry, ref);
		if (!m) throw new Error(`ensemble: unknown model ${ref}`);
		return m;
	};

	async function run(
		context: TranscriptContext,
		options: SimpleStreamOptions | undefined,
		out: AssistantMessageEventStream,
	) {
		const end = (message: AssistantMessage) => {
			out.push({ type: "error", reason: message.stopReason === "aborted" ? "aborted" : "error", error: message });
			out.end();
		};
		const { apiKey: _apiKey, headers: _headers, env: _env, ...rest } = options ?? {};
		let list: Candidate[];
		let synthRef: string;
		let models: Model<Api>[];
		let synthModel: Model<Api>;
		try {
			({ list, synth: synthRef } = config());
			const player = playerAmong([...list.map((c) => c.model), synthRef], argv);
			if (player)
				throw new Error(
					`ensemble: a ${player.played} model plays the session's own episode and takes each request of the session for a turn of it, so it can be neither an ensemble candidate nor the synthesis model`,
				);
			models = list.map((c) => delegate(c.model));
			synthModel = delegate(synthRef);
			for (const [i, c] of list.entries()) {
				const dropped =
					c.temperature === undefined
						? undefined
						: droppedTemperature(models[i], { ...rest, temperature: c.temperature });
				if (dropped)
					throw new Error(
						`ensemble: ${c.model} would silently ignore --ensemble-temps (${dropped.why}); use ${dropped.thinkingOff ? "--thinking off or " : ""}--ensemble-models`,
					);
			}
		} catch (err) {
			return end(errored(MODEL, err));
		}
		const turn = ++counts.turns;
		const results = await fanOut(
			registry,
			gate(),
			list,
			models,
			context.messages,
			rest,
			Number(pi.getFlag("ensemble-timeout")) || 0,
			"ensemble",
		);
		let spent = results.reduce((a, r) => a + usd(r.message), 0);
		const entry = {
			turn,
			candidates: results.map((r, i) => ({
				model: list[i].model,
				temperature: list[i].temperature ?? null,
				ok: ok(r.message),
				...(ok(r.message) ? {} : { error: brief(r.message.errorMessage ?? r.message.stopReason, 300) }),
				text: textOf(r.message),
				tool_calls: callsOf(r.message),
				cost_usd: Number(usd(r.message).toFixed(6)),
				tokens: r.message.usage?.totalTokens ?? 0,
				ms: r.ms,
			})),
			synth: null as Record<string, unknown> | null,
			cost_usd: 0,
		};
		counts.candidate_calls += results.length;
		counts.candidate_failures += results.filter((r) => !ok(r.message)).length;
		const answered = results.flatMap((r, i) => (ok(r.message) ? [{ candidate: list[i], message: r.message }] : []));
		const finish = (message: AssistantMessage, events?: AssistantMessageEvent[]) => {
			// One message carries the whole turn's cost; its tokens stay the synthesis call's own.
			const cost = sumCost(
				message.usage?.cost,
				results.map((r) => r.message.usage),
			);
			message.usage = { ...(message.usage ?? USAGE), cost };
			entry.cost_usd = Number(spent.toFixed(6));
			counts.cost_usd += spent;
			pi.appendEntry(ENSEMBLE_ENTRY, entry);
			if (!events) return end(message);
			for (const ev of events) out.push(ev);
			out.end();
		};
		if (rest.signal?.aborted) return finish(errored(MODEL, new Error("aborted"), true));
		if (!answered.length) {
			const first = results[0].message;
			return finish(
				errored(
					models[0],
					`${first.errorMessage ?? "no reply"} (ensemble: all ${results.length} candidates failed)`,
				),
			);
		}
		const note: Message = {
			role: "user",
			content: [{ type: "text", text: synthesisPrompt(answered) }],
			timestamp: Date.now(),
		};
		const s = await call(registry, synthModel, [...context.messages, note], rest, 0, "ensemble");
		spent += usd(s.message);
		entry.synth = {
			model: synthRef,
			ok: ok(s.message),
			...(ok(s.message) ? {} : { error: brief(s.message.errorMessage ?? s.message.stopReason, 300) }),
			tool_calls: callsOf(s.message).map((c) => c.name),
			cost_usd: Number(usd(s.message).toFixed(6)),
			ms: s.ms,
		};
		if (!ok(s.message)) {
			if (s.message.stopReason === "error") counts.synth_failures++;
			return finish(s.message);
		}
		// `done` carries the final message (also the shared partial): it is patched before the relay.
		finish(s.message, s.events);
	}

	function streamSimple(_model: Model<Api>, context: TranscriptContext, options?: SimpleStreamOptions) {
		const out = createAssistantMessageEventStream();
		void run(context, options, out);
		return out;
	}

	const MODEL: Model<"ensemble"> = {
		id: base,
		name: `Ensemble: ${base}`,
		api: "ensemble",
		provider: "ensemble",
		baseUrl: "",
		reasoning: true,
		input: ["text", "image"],
		cost: ZERO_COST,
		contextWindow: 128_000,
		maxTokens: 16_384,
	};
	pi.registerProvider(
		createProvider({
			id: "ensemble",
			name: "Ensemble",
			auth: { apiKey: { name: "Ensemble", resolve: async () => ({ auth: {} }) } },
			models: [MODEL],
			api: { stream: streamSimple, streamSimple },
		}),
	);

	pi.on("session_start", (_event, ctx) => {
		registry = ctx.modelRegistry;
		counts.turns = counts.candidate_calls = counts.candidate_failures = counts.synth_failures = counts.cost_usd = 0;
		if (ctx.model?.provider !== "ensemble") return;
		try {
			const { list, synth } = config();
			fit(
				ctx.model,
				[...list.map((c) => c.model), synth].map((ref) => limitsOf(registry, ref, argv)),
			);
		} catch {}
	});

	return {
		result: () => {
			let setup: { candidates: string[]; synth: string } | { error: string };
			try {
				const { list, synth } = config();
				setup = { candidates: list.map(label), synth };
			} catch (err) {
				setup = { error: String(err) };
			}
			return { ensemble: { ...setup, ...counts, cost_usd: Number(counts.cost_usd.toFixed(6)) } };
		},
	};
}

export default function ensembleExtension(pi: ExtensionAPI) {
	ensemble(pi);
}
