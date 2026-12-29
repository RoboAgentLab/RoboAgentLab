/**
 * Fan-out: what the planner providers that ask several delegate models within one turn share (./ensemble.ts and
 * ./score.ts). A turn of such a provider asks its candidates in parallel with the same transcript, buffers each reply,
 * and then makes one message of the turn, which carries the cost of every call it made.
 *
 * - `crossCandidates`: every model at every temperature, the candidate list both providers build from their flags.
 * - `call`: one buffered delegate call; with a timeout it is aborted and reported as an error after that long, keeping
 *   what usage the delegate reported before.
 * - `ownTurn` and `answerAside`: only a turn of the session's own loop is fanned out; any other request goes once to
 *   one delegate, as it came, and is recorded nowhere.
 * - `fanOut`: the candidates on at most as many lanes as `--max-api-concurrency` (./api-gate.ts) allows. The gate holds
 *   one slot for the turn; the first lane uses it, and each further lane takes a slot of its own through `acquire`, so
 *   with n = 1 the candidates run one after another.
 * - `sumCost`: the turn's cost over every call, so `--max-cost` and pi's session cost see each call exactly once.
 * - `playsTurns` / PLAYS_TURNS, `selfAmong` and `droppedTemperature`: the delegates a fan-out cannot ask (a model that
 *   plays the session's own episode; the planner's own model, directly or through a `fallback/...` delegate, which
 *   would take the request again; a temperature the delegate's request would not carry, by pi-ai's own rule).
 * - `fit` and `limitsOf`: the session's model object sized to its delegates' smallest contextWindow and maxTokens, a
 *   `fallback/<primary>` delegate's by the rule ./fallback.ts sizes its own session with.
 *
 * pi loads an extension's `@earendil-works/pi-ai` as its extension view (packages/coding-agent/src/core/extensions/
 * loader.ts), which has the package's root and four of its subpaths only; so this module imports the root alone, and
 * the two pi-ai helpers it needs from elsewhere are copied below (test/pi-ai-imports.test.ts keeps them in step).
 */

import {
	type Api,
	type AssistantMessage,
	type AssistantMessageEvent,
	type AssistantMessageEventStream,
	clampThinkingLevel,
	type Message,
	type Model,
	type ModelThinkingLevel,
	type SamplingParams,
	type SimpleStreamOptions,
	type ThinkingLevel,
	type Usage,
} from "@earendil-works/pi-ai";
import type { ExtensionAPI, ModelRegistry } from "@earendil-works/pi-coding-agent";
import { API_GATE_EVENT, acquire, release } from "./api-gate.ts";
import { fallbackArgs, fallbackLimits, type Limits } from "./fallback.ts";

/**
 * The providers whose model plays the session's own episode and takes each request of the session's own loop for a
 * turn of it:
 * Flash's replay (../capabilities/flash), the fine-tuned policy (../modes/finetuned), HumanCLAW's planner
 * (../robots/humanclaw/provider.ts), MotorMind (../modes/motormind/provider.ts), a recorded session's replay
 * (../capabilities/replay), a SPAR model (../modes/spar), an ETA0 model (../modes/eta0), a PRIME model (../modes/prime) and a RUA-R1 model
 * (../modes/ruar1).
 */
export const PLAYS_TURNS: readonly string[] = [
	"eta0",
	"flash",
	"finetuned",
	"humanclaw-psv",
	"motormind",
	"prime",
	"replay",
	"ruar1",
	"spar",
];

/**
 * The models a delegate `provider/id` asks: itself, or for a `fallback/<primary>` delegate (./fallback.ts) its primary
 * and its backup (`backup`, the --fallback-model).
 */
const askedBy = (ref: string, backup: string) =>
	ref.startsWith("fallback/") ? [ref.slice("fallback/".length), backup] : [ref];

/**
 * The provider of PLAYS_TURNS a delegate `provider/id` would ask, else undefined: its own, or for a
 * `fallback/<primary>` delegate (./fallback.ts) its primary's or its backup's (`backup`, the --fallback-model).
 */
export function playsTurns(ref: string, backup = ""): string | undefined {
	return askedBy(ref, backup)
		.map((r) => r.slice(0, Math.max(0, r.indexOf("/"))))
		.find((p) => PLAYS_TURNS.includes(p));
}

/**
 * The first of `refs` that plays the session's own episode, with the provider it would ask, else undefined. pi gives a
 * flag only to the extension that registered it: a `fallback/...` delegate's backup is read from `argv` as
 * ./fallback.ts reads it.
 */
export function playerAmong(
	refs: readonly string[],
	argv: readonly string[],
): { ref: string; played: string } | undefined {
	const backup = fallbackArgs(argv).fallback ?? "";
	for (const ref of refs) {
		const played = playsTurns(ref, backup);
		if (played) return { ref, played };
	}
	return undefined;
}

/**
 * The first of `refs` that would ask a model of `provider`, the planner's own (`ensemble`, `score`), with the model it
 * would ask, else undefined: such a model as a delegate, or as the primary or backup of a `fallback/...` delegate, the
 * backup read from `argv` as `playerAmong` reads it. pi registers one model of the planner's provider, the planner
 * itself, so such a delegate is the planner (or no model): asked, it would take the request again, and a request that
 * fails over to it from a failing primary would go round the primary, the backup and the planner without end.
 */
export function selfAmong(
	refs: readonly string[],
	argv: readonly string[],
	provider: string,
): { ref: string; asks: string } | undefined {
	const backup = fallbackArgs(argv).fallback ?? "";
	for (const ref of refs) {
		const asks = askedBy(ref, backup).find((r) => r.startsWith(`${provider}/`));
		if (asks) return { ref, asks };
	}
	return undefined;
}

/** One call a fan-out makes: a delegate `provider/id`, at a temperature or (none) at the model's own. */
export type Candidate = { model: string; temperature?: number };

/** A comma list's entries, trimmed, the empty ones left out. */
export const commaList = (s?: string) =>
	(s ?? "")
		.split(",")
		.map((x) => x.trim())
		.filter(Boolean);

/** Every model at every temperature, models first; an undefined temperature asks the model at its own. */
export function crossCandidates(models: readonly string[], temperatures: readonly (number | undefined)[]): Candidate[] {
	return models.flatMap((model) =>
		temperatures.map((temperature) => (temperature === undefined ? { model } : { model, temperature })),
	);
}

/** A buffered delegate call: its final message, the events it streamed, and how long it took. */
export type Outcome = { message: AssistantMessage; events: AssistantMessageEvent[]; ms: number };

export const ZERO_COST = { input: 0, output: 0, cacheRead: 0, cacheWrite: 0 };
export const USAGE: Usage = { ...ZERO_COST, totalTokens: 0, cost: { ...ZERO_COST, total: 0 } };
const COST_KEYS = ["input", "output", "cacheRead", "cacheWrite", "total"] as const;

export const brief = (s: string, n: number) => (s.length > n ? `${s.slice(0, n)}...` : s);
/** A candidate as the records name it: `provider/id`, with `@<temperature>` when one was sent. */
export const label = (c: Candidate) => (c.temperature === undefined ? c.model : `${c.model}@${c.temperature}`);
export const textOf = (m: AssistantMessage) =>
	m.content
		.filter((c) => c.type === "text")
		.map((c) => c.text)
		.join("\n")
		.trim();
export const callsOf = (m: AssistantMessage) =>
	m.content.flatMap((c) => (c.type === "toolCall" ? [{ name: c.name, arguments: c.arguments }] : []));
export const ok = (m: AssistantMessage) => m.stopReason !== "error" && m.stopReason !== "aborted";
export const usd = (m: AssistantMessage) => m.usage?.cost?.total ?? 0;

/** An error (or, with `aborted`, an aborted) message in `model`'s name, with no usage. */
export const errored = (model: { api: Api; provider: string; id: string }, err: unknown, aborted = false) =>
	({
		role: "assistant",
		content: [],
		api: model.api,
		provider: model.provider,
		model: model.id,
		usage: { ...USAGE, cost: { ...USAGE.cost } },
		stopReason: aborted ? "aborted" : "error",
		errorMessage: err instanceof Error ? err.message : String(err),
		timestamp: Date.now(),
	}) as AssistantMessage;

/**
 * pi-ai's sendsTemperature (packages/ai/src/api/openai-temperature.ts), copied as it is: whether an OpenAI Completions or
 * Responses request carries a temperature, given the model's supportsTemperature and the request's reasoning effort.
 */
export function sendsTemperature(supportsTemperature: boolean | "effort-none", effort: string | undefined): boolean {
	return supportsTemperature === "effort-none" ? effort === "none" : supportsTemperature;
}

/**
 * pi-ai's resolveSamplingParams (packages/ai/src/api/simple-options.ts), copied as it is: the sampling parameters merged
 * into a request, the model's, then its thinking level's, then the request's own.
 */
export function resolveSamplingParams(
	model: Model<Api>,
	thinkingLevel: ModelThinkingLevel,
	requestParams?: SamplingParams,
): SamplingParams | undefined {
	const effectiveThinkingLevel = clampThinkingLevel(model, thinkingLevel);
	const thinkingLevelParams = model.samplingParamsByThinkingLevel?.[effectiveThinkingLevel];
	return model.samplingParams || thinkingLevelParams || requestParams
		? { ...model.samplingParams, ...thinkingLevelParams, ...requestParams }
		: undefined;
}

/** The thinking level pi-ai's OpenAI adapters request (their streamSimple): the session's, clamped to the model's. */
function thinkingLevel(model: Model<Api>, options: SimpleStreamOptions): ThinkingLevel | undefined {
	const level = options.reasoning ? clampThinkingLevel(model, options.reasoning) : undefined;
	return level === "off" ? undefined : level;
}

/**
 * The reasoning effort a request of pi-ai's OpenAI adapters ends up with, or undefined when it sends none
 * (buildParams in packages/ai/src/api/openai-responses.ts, azure-openai-responses.ts and openai-completions.ts): the
 * level's entry of the model's thinkingLevelMap, else the level; with thinking off the map's `off`, or `none` where
 * the adapter sends that by default (the Responses APIs but for GitHub Copilot, and the OpenRouter completions
 * format). Of the completions formats only OpenRouter's is told apart, the others taken to send what the OpenAI style
 * does: the effort matters only to a model that takes a temperature at the effort none alone, and pi-ai's catalogue
 * has no such completions model. A Responses request's mid-conversation configuration update carries the same effort.
 * What this cannot see is the key the registry resolves: an OpenAI Responses request made with a ChatGPT sign-in
 * carries no temperature at all.
 */
function requestEffort(model: Model<Api>, level: ThinkingLevel | undefined, format?: string): string | undefined {
	if (!model.reasoning) return undefined;
	const map = model.thinkingLevelMap as Record<string, string | null | undefined> | undefined;
	if (level) return map?.[level] ?? level;
	const off = map?.off;
	if (off === null) return undefined;
	if (model.api === "openai-completions") {
		const openRouter = model.provider === "openrouter" || model.baseUrl.includes("openrouter.ai");
		return (format ?? (openRouter ? "openrouter" : undefined)) === "openrouter" ? (off ?? "none") : off;
	}
	if (model.api === "openai-responses" && model.provider === "github-copilot") return undefined;
	return off ?? "none";
}

/** Why pi-ai leaves `options.temperature` out of a request to `model`, else undefined (see `droppedTemperature`). */
function dropReason(model: Model<Api>, options: SimpleStreamOptions): string | undefined {
	const compat = (model.compat ?? {}) as {
		supportsMidConvoEffort?: boolean;
		supportsTemperature?: boolean | "effort-none";
		thinkingFormat?: string;
	};
	const flagged = (what: string) => `${model.api} drops temperature for a model with ${what}`;
	switch (model.api) {
		case "anthropic-messages":
			if (options.reasoning) return `${model.api} drops temperature with thinking ${options.reasoning}`;
			if (compat.supportsMidConvoEffort === true) return flagged("supportsMidConvoEffort");
			return (compat.supportsTemperature ?? true) ? undefined : flagged("supportsTemperature false");
		case "openai-codex-responses":
			return `${model.api} never sends temperature`;
		case "openai-completions":
		case "openai-responses":
		case "azure-openai-responses": {
			const level = thinkingLevel(model, options);
			const supports = compat.supportsTemperature ?? true;
			const effort = requestEffort(model, level, compat.thinkingFormat);
			if (!sendsTemperature(supports, effort))
				return supports === "effort-none"
					? `${model.api} sends temperature to this model only at the reasoning effort none, and this request's is ${effort ?? "not sent"}`
					: flagged("supportsTemperature false");
			// The model's and the request's samplingParams are merged into the request after its named fields.
			const sampling = resolveSamplingParams(model, level ?? "off", options.samplingParams);
			if (sampling && "temperature" in sampling && sampling.temperature !== options.temperature)
				return `the model's samplingParams send temperature ${JSON.stringify(sampling.temperature)} in its place`;
			return undefined;
		}
		case "bedrock-converse-stream":
		case "google-generative-ai":
		case "google-vertex":
		case "mistral-conversations":
			return compat.supportsTemperature === false ? flagged("supportsTemperature false") : undefined;
		default:
			return undefined;
	}
}

/**
 * Why pi-ai would leave `options.temperature` out of this delegate's request, else undefined; `thinkingOff` says
 * whether the same request with thinking off would carry it. pi-ai decides it inside each adapter's request builder
 * (packages/ai/src/api/<api>.ts, where it sets the request's temperature), so its rule is mirrored here, with the copy
 * of pi-ai's sendsTemperature above for the OpenAI APIs:
 * - anthropic-messages leaves it out with thinking on, for a model flagged supportsMidConvoEffort, and with
 *   supportsTemperature false; openai-codex-responses never sends it;
 * - openai-completions, openai-responses and azure-openai-responses send it when sendsTemperature says so for the
 *   model's supportsTemperature and the request's reasoning effort (`effort-none`: only at the effort none), and a
 *   `temperature` among the model's or the request's samplingParams (resolveSamplingParams above) replaces it;
 * - bedrock-converse-stream, google-generative-ai, google-vertex and mistral-conversations leave it out with
 *   supportsTemperature false.
 * Any other api (pi-messages, a provider of this package) is taken to send it: a `fallback/...` delegate is not
 * inspected, as its planners are chosen per turn.
 */
export function droppedTemperature(
	model: Model<Api>,
	options: SimpleStreamOptions,
): { why: string; thinkingOff: boolean } | undefined {
	const why = dropReason(model, options);
	if (why === undefined) return undefined;
	return { why, thinkingOff: Boolean(options.reasoning) && !dropReason(model, { ...options, reasoning: undefined }) };
}

/** Whether pi-ai would leave `options.temperature` out of this delegate's request (`droppedTemperature`). */
export const ignoresTemperature = (model: Model<Api>, options: SimpleStreamOptions) =>
	droppedTemperature(model, options) !== undefined;

/** A delegate `provider/id` in the session's registry, else undefined. */
export function findModel(registry: ModelRegistry | undefined, ref: string): Model<Api> | undefined {
	const i = ref.indexOf("/");
	return i > 0 ? registry?.find(ref.slice(0, i), ref.slice(i + 1)) : undefined;
}

/** The `--max-api-concurrency` gate as it announces itself (./api-gate.ts): `{dir, n}` once a session started with one. */
export type Gate = { dir: string; n: number };

/** Follow the gate's announcements on `pi.events`; the returned function gives the last one, if any. */
export function watchGate(pi: ExtensionAPI): () => Gate | undefined {
	let gate: Gate | undefined;
	pi.events.on(API_GATE_EVENT, (g) => {
		gate = g as Gate;
	});
	return () => gate;
}

/**
 * One buffered delegate call; with `seconds` > 0 it is aborted and reported as an error after that long. `who` names
 * the provider in the error a call without a session gets.
 */
export async function call(
	registry: ModelRegistry | undefined,
	model: Model<Api>,
	messages: Message[],
	options: SimpleStreamOptions,
	seconds = 0,
	who = "fan-out",
): Promise<Outcome> {
	const started = Date.now();
	const events: AssistantMessageEvent[] = [];
	let message: AssistantMessage | undefined;
	const own = new AbortController();
	const outer = options.signal;
	const onAbort = () => own.abort();
	if (outer?.aborted) own.abort();
	else outer?.addEventListener("abort", onAbort, { once: true });
	let timedOut = false;
	// A plain (ref'd) timer: a hung call with nothing else open must still time out.
	const timer =
		seconds > 0
			? setTimeout(() => {
					timedOut = true;
					own.abort();
				}, seconds * 1000)
			: undefined;
	try {
		if (!registry) throw new Error(`${who}: no session`);
		for await (const ev of registry.streamSimple(model, { messages }, { ...options, signal: own.signal })) {
			events.push(ev);
			if (ev.type === "done") message = ev.message;
			if (ev.type === "error") message = ev.error;
			if (message) break;
		}
	} catch (err) {
		message = errored(model, err, outer?.aborted);
	} finally {
		clearTimeout(timer);
		outer?.removeEventListener("abort", onAbort);
	}
	message ??= errored(model, new Error("stream ended without a result"));
	if (timedOut && !outer?.aborted) {
		const failed = errored(model, new Error(`timed out after ${seconds} s`));
		failed.usage = message.usage ?? failed.usage;
		message = failed;
	}
	return { message, events, ms: Date.now() - started };
}

/**
 * Whether a request is a turn of the session's own loop (`session`: the session's id, undefined before one started):
 * pi sends the session's id with each, and marks its one-off summaries as not to be cached, the bug report's included,
 * which carries the session's id. Any other request is no turn: the dashboard's model check and /robot-check (no
 * session id), pi's compaction and summaries, another session's request, a side call that defaults to the session's
 * model (--verify's, --critic's).
 */
export function ownTurn(session: string | undefined, options: SimpleStreamOptions | undefined): boolean {
	return session !== undefined && options?.sessionId === session && options?.cacheRetention !== "none";
}

/**
 * Answer a request that is no turn (`ownTurn`) on `out`: `ref` is asked once with `options`, and its reply, or its
 * error, is relayed as it came. `options` are the caller's as they came (temperature, maxTokens, signal), less the
 * provider's own apiKey, headers and env, which no delegate is given. No candidate is asked, no entry is written and
 * no total counts it: a fan-out would multiply a one-token check by its candidates, and a summary is no step of the
 * episode to choose. An unknown `ref` ends the request with an error in the name of `wrapper`, the provider's model;
 * `who` names the provider in its errors.
 */
export async function answerAside(
	registry: ModelRegistry | undefined,
	wrapper: Model<Api>,
	ref: string,
	messages: Message[],
	options: SimpleStreamOptions,
	out: AssistantMessageEventStream,
	who = "fan-out",
): Promise<void> {
	const model = findModel(registry, ref);
	const { message, events } = model
		? await call(registry, model, messages, options, 0, who)
		: { message: errored(wrapper, new Error(`${who}: unknown model ${ref}`)), events: [] };
	if (ok(message)) for (const ev of events) out.push(ev);
	else out.push({ type: "error", reason: message.stopReason === "aborted" ? "aborted" : "error", error: message });
	out.end();
}

/**
 * Ask the candidates with the same `messages`, on at most as many lanes as the gate allows; lane 0 is the turn's own
 * slot. Each call gets `rest` with its candidate's temperature, if any, and `seconds` as its timeout. A candidate the
 * turn's abort left unasked is reported as aborted.
 */
export async function fanOut(
	registry: ModelRegistry | undefined,
	gate: Gate | undefined,
	list: Candidate[],
	models: Model<Api>[],
	messages: Message[],
	rest: SimpleStreamOptions,
	seconds: number,
	who = "fan-out",
): Promise<Outcome[]> {
	const out: (Outcome | undefined)[] = list.map(() => undefined);
	let next = 0;
	const drained = new AbortController();
	const worker = async () => {
		for (let i = next++; i < list.length; i = next++) {
			const t = list[i].temperature;
			out[i] = await call(
				registry,
				models[i],
				messages,
				t === undefined ? rest : { ...rest, temperature: t },
				seconds,
				who,
			);
		}
	};
	const extra = async () => {
		let slot: string | undefined;
		try {
			if (gate) {
				const signals = [drained.signal, rest.signal].filter((s): s is AbortSignal => s !== undefined);
				slot = await acquire(gate.dir, gate.n, 250, AbortSignal.any(signals));
			}
		} catch {
			return; // the queue ran dry (or the turn was aborted) before a slot came free
		}
		try {
			await worker();
		} finally {
			if (slot) release(slot);
		}
	};
	const lanes = Math.min(list.length, gate ? gate.n : list.length);
	const first = worker().finally(() => drained.abort());
	await Promise.all([first, ...Array.from({ length: lanes - 1 }, extra)]);
	return out.map((o, i) => o ?? { message: errored(models[i], new Error("aborted"), true), events: [], ms: 0 });
}

/**
 * A turn's cost: `base` (another message's own, kept with its other fields) plus every one of `calls`, component by
 * component. A failed call that reported usage counts too.
 */
export function sumCost(base: Usage["cost"] | undefined, calls: readonly (Usage | undefined)[]): Usage["cost"] {
	const cost = { ...USAGE.cost, ...base };
	for (const u of calls) for (const k of COST_KEYS) cost[k] += u?.cost?.[k] ?? 0;
	return cost;
}

/**
 * A delegate's limits as `fit` reads them: its model's, or for a `fallback/<primary>` delegate (./fallback.ts) the
 * smaller of its primary's and its backup's (the --fallback-model in `argv`), by the rule a plain fallback/ session is
 * sized with; the fallback model's own are placeholders. Undefined while the delegate, or one of its planners, is unknown.
 */
export function limitsOf(
	registry: ModelRegistry | undefined,
	ref: string,
	argv: readonly string[],
): Limits | undefined {
	const model = findModel(registry, ref);
	if (!model || !ref.startsWith("fallback/")) return model;
	const backup = fallbackArgs(argv).fallback;
	return fallbackLimits(findModel(registry, model.id), backup ? findModel(registry, backup) : undefined);
}

/**
 * Size the session's model object (what pi compacts against and checks cut replies with) to the smallest of its
 * delegates' limits (`limitsOf`); left as it is while one of them is unknown.
 */
export function fit(model: Limits, delegates: readonly (Limits | undefined)[]): void {
	if (!delegates.length || delegates.some((m) => !m)) return;
	model.contextWindow = Math.min(...delegates.map((m) => m!.contextWindow));
	model.maxTokens = Math.min(...delegates.map((m) => m!.maxTokens));
}
