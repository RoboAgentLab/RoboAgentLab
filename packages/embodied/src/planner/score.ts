/**
 * Sample-and-score (`loop/search:sample_and_score`): a planner whose every turn is several sampled candidate turns and
 * a scorer that picks one of them, unchanged. This is RoboVerify's selection (K samples of the same model, one picked
 * by a fresh-context call); the scorer may also be a chat model's self-reported probabilities, or a classifier's
 * (label log-probabilities, as KnowNo reads them, or a hosted choice API's), here over the sampled candidates rather
 * than over a fixed catalogue of options.
 *
 *   pi -p -e src/<robot> --model score/<base> [--score-n 5] [--score-temperature 1.0] ... "Solve the task."
 *   pi -p -e src/<robot> --model score/selfhost/muse-glimmer-30b --score-models relay/gpt-6-astra,selfhost/muse-glimmer-30b ...
 *   pi -p -e src/<robot> --model score/<base> --score-by classifier:<provider/id> --score-context latest ...
 *
 * Candidates: the base sampled `--score-n` times (default 5) at `--score-temperature` (default 1.0), or each model of
 * `--score-models` once at its own default temperature (with `--score-n`, that many times each; with
 * `--score-temperature`, at that temperature), as ./ensemble.ts builds its list. They answer the same transcript in
 * parallel (./fan-out.ts); one that fails, or runs past `--score-timeout` seconds (default 180; 0 = none), is left
 * out. A configuration with fewer than two candidates is refused.
 *
 * The scorer (`--score-by`) sees every candidate that answered, by its number: its text and its proposed tool calls,
 * none of which ran.
 * - `model` (default, the base) or `model:<provider/id>`: a chat model asked to reply with one JSON object
 *   {"probabilities": {"1": p, ...}, "choice": k, "reason": "..."}. The reply is read leniently
 *   (../infra/lenient-json.ts) and refused unless every candidate shown has a finite non-negative number, no other key
 *   is there, they do not sum to 0, and choice is a candidate with the highest one; the probabilities are then
 *   normalised. A reply that is refused is asked for once more, with the reason after the note, so that a slip in the
 *   format alone does not cost the turn; a second refusal fails it. Shown the transcript, the chat scorer gets the
 *   session's tool definitions with it, unchanged, since the transcript's tool calls and results need them
 *   (Anthropic's and Bedrock's APIs refuse those blocks in a request without tools), and is asked to call none: in
 *   the note, and by the tool choice `none` where its API takes one and its pi-ai adapter keeps the tools with it
 *   (TOOL_CHOICE_NONE_APIS). Shown the latest context, which renders the tool results as text, it gets no tool
 *   definitions. Its text is what is read; a call it makes anyway is ignored. Its kind is `verbalised`.
 * - `classifier:<provider/id>`: a pi-ai classifier, through the model registry's `classify`, asked one choice question
 *   whose options are the candidates. Its kind is what its probabilities are: `logprob` for llama.cpp's label
 *   log-probabilities (llama-cpp-classify), `decision` for the hosted choice APIs (typesafe-system-one,
 *   openai-decisions, cloudflare-workers-ai-system-one, pi-decision), `classifier` for any other API.
 *
 * What the scorer is shown with the candidates (`--score-context`): `transcript` (default), the session's transcript;
 * or `latest`, RoboVerify's fresh context: the system prompt and the latest observation (what came after the last
 * assistant turn), its images included. Images reach the scorer only when its model takes them.
 *
 * `--score-when acting`: the first candidate is asked alone, and the others only when one of its calls acts on the
 * robot (a tool outside ./closed-loop.ts NON_MOTION) or it failed; a reply that only reads, or calls nothing, is the
 * turn unscored. `every_turn` (default) asks them all every turn.
 *
 * The turn is the candidate with the highest probability, ties to the lower number: the message that candidate's model
 * returned, as it returned it but for the cost, in that model's name (api, provider, model, responseModel). pi-ai
 * sends a turn's thinking and signatures back only to the model that made them, so the candidate's go back to it on
 * later turns, and the run's planner_models names the models that answered. Who planned is then not the last turn's
 * provider (./kind.ts): `planned()` tells ../robot.ts that a score turn ran, as roles' does. With one candidate
 * answering, it is the turn and no scorer is asked. All failing ends the turn with the first candidate's error. A
 * scorer that fails, or whose score is refused, ends the turn with an error saying so, and no candidate is taken in its
 * place; pi's own retry judges it as usual. An abort ends the turn as aborted. The errors the provider ends a turn
 * with are in its own name.
 *
 * Only a turn of the session's own loop is sampled and scored: pi sends the session's id with each, and marks its
 * one-off summaries as not to be cached. Any other request (the dashboard's model check and /robot-check, pi's
 * compaction and summaries, a side call that defaults to the session's model, such as --verify's or --critic's) is
 * the base model's, asked once with the caller's options as they came (temperature, maxTokens, signal) and answered as
 * the base answered it; it writes no entry and counts in no total. Sampling it would multiply a one-token check by the
 * candidates, and a summary is no step of the episode to choose.
 *
 * Cost follows ./ensemble.ts: the turn's `usage.cost` is the sum over every call it made (the candidates, failed ones
 * that reported usage included, and the scorer), so `--max-cost` sees each call once; its token counts are the chosen
 * candidate's own.
 *
 * Records: each turn writes a `planner_score` entry {turn, candidates: [{model, temperature, ok, error?, text,
 * tool_calls, cost_usd, tokens, ms}], scorer: {by, model, api, kind, ok, error?, probabilities, choice, confidence?,
 * reason?, text?, retried?, cost_usd, ms} | null, chosen, cost_usd}. Candidates are numbered from 1 in the order listed;
 * `chosen` (null when none was) and the probabilities' keys are those numbers; `scorer.choice` is the scorer's own
 * answer, `scorer.text` a chat scorer's last reply as it came, and `scorer.retried` {text, error} the reply that was
 * refused before it was asked again (its cost and time are in the scorer's). `scorer` is null when no scorer was asked.
 * `result()` gives `score_planner` {candidates, by, kind, turns, scored_turns, candidate_calls, candidate_failures,
 * scorer_failures, scorer_retries, cost_usd} for the `robot_result` row: not `score`, which robots keep for their own
 * (RoboDojo's is its evaluator's partial credit).
 *
 * A model that plays the session's own episode (./fan-out.ts PLAYS_TURNS), and a `score/...` model, directly or as the
 * primary or backup of a `fallback/...` delegate, can be neither a candidate nor the scorer: the turn fails with a
 * configuration error before any delegate is asked, as does a sampling temperature the delegate's request would not
 * carry (./fan-out.ts droppedTemperature, pi-ai's own rule). pi registers one score model, this one, so a `score/...`
 * delegate would bring the request back here without end (./fan-out.ts selfAmong). Nor can the base ask one, as it
 * answers the requests that are no turn: a turn is refused when the base, a candidate or the chat scorer would ask
 * one, so that such a base stops the first turn rather than the compaction or side call that asks it later, and any
 * other request is refused alike, as a model check that passed would hide a configuration no turn can run with.
 * `--max-api-concurrency`: the candidates run as the ensemble's do, under the turn's slot plus the free ones; the
 * scorer uses the turn's slot.
 *
 * A delegate may be another wrapper: `--model score/fallback/<primary> --fallback-model <backup>` samples, and by
 * default scores, through ./fallback.ts's `fallback/<primary>`.
 *
 * Like ./ensemble.ts, the module reads `--model` from `argv` and registers nothing, its flags included, unless it is
 * `score/<base>`; `defineRobot` mounts it, or `-e packages/embodied/src/planner/score.ts` without a robot. At session
 * start the session's model object, which pi compacts against, is sized to the smallest contextWindow and maxTokens of
 * the base (which answers the requests that are no turn, pi's compaction among them), the candidates, and the chat
 * scorer when it is shown the transcript; a `fallback/<primary>` one's are the smaller of its primary's and its
 * backup's, as ./fallback.ts sizes its own session.
 */

import {
	type Api,
	type AssistantMessage,
	type AssistantMessageEvent,
	type AssistantMessageEventStream,
	type ClassifierApi,
	type ClassifierContext,
	type ClassifierModel,
	type ClassifierResult,
	createAssistantMessageEventStream,
	createProvider,
	getCurrentSystemMessage,
	getCurrentSystemPrompt,
	getCurrentTools,
	type ImageContent,
	type JsonObject,
	type JsonValue,
	type Message,
	type Model,
	type SimpleStreamOptions,
	type TextContent,
	type TranscriptContext,
	type Usage,
} from "@earendil-works/pi-ai";
import type { ExtensionAPI, ModelRegistry } from "@earendil-works/pi-coding-agent";
import { parseLenientJson } from "../infra/lenient-json.ts";
import { NON_MOTION } from "./closed-loop.ts";
import {
	answerAside,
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
	type Outcome,
	ok,
	ownTurn,
	playerAmong,
	selfAmong,
	sumCost,
	textOf,
	USAGE,
	usd,
	watchGate,
	ZERO_COST,
} from "./fan-out.ts";

/** The custom entry written for each score turn. */
export const SCORE_ENTRY = "planner_score";
export const DEFAULT_N = 5;
export const DEFAULT_TEMPERATURE = 1.0;
export const CONTEXTS = ["transcript", "latest"] as const;
export const WHEN = ["every_turn", "acting"] as const;
/** What a classifier's probabilities are, by its API (the scorer's `kind`); an API not listed is `classifier`. */
export const CLASSIFIER_KINDS: Readonly<Record<string, "logprob" | "decision">> = {
	"llama-cpp-classify": "logprob",
	"typesafe-system-one": "decision",
	"openai-decisions": "decision",
	"cloudflare-workers-ai-system-one": "decision",
	"pi-decision": "decision",
};
/** The classifier's one question. */
export const QUESTION = "next_step";
/**
 * The APIs a chat scorer shown the transcript is also asked by the tool choice `none` to call no tool: those whose pi-ai
 * adapter keeps the tool definitions in a request with that choice and sends a `none` the API documents (each
 * adapter's request builder in packages/ai/src/api/). Bedrock's adapter drops the tool configuration for it (the
 * Converse API has no such choice), which a transcript with tool calls cannot do without; pi-messages hands it on to
 * an adapter of its server, and the Codex adapter to a ChatGPT backend whose values are not documented; a planner of
 * this package (`fallback/...`) asks a delegate chosen per turn. A scorer of any other API gets the tools without a
 * choice.
 */
export const TOOL_CHOICE_NONE_APIS: ReadonlySet<string> = new Set([
	"anthropic-messages",
	"openai-completions",
	"openai-responses",
	"azure-openai-responses",
	"google-generative-ai",
	"google-vertex",
	"mistral-conversations",
]);

/** `--model score/<base>` from `argv` (`--model value` or `--model=value`; the last one, which pi uses). */
export function scoreArgs(argv: readonly string[]): { base?: string } {
	const i = argv.map((a) => a === "--model" || a.startsWith("--model=")).lastIndexOf(true);
	const model = i < 0 ? undefined : argv[i] === "--model" ? argv[i + 1] : argv[i].slice("--model=".length);
	return { base: model?.startsWith("score/") ? model.slice("score/".length) : undefined };
}

const given = (v: string | undefined) => v !== undefined && v.trim() !== "";

/**
 * The candidate calls: the base `n` times (default DEFAULT_N) at `temperature` (default DEFAULT_TEMPERATURE), or each
 * of `models` `n` times (default once) at `temperature` (default its own). Throws when fewer than two would be asked.
 */
export function scoreCandidates(base: string, models?: string, n?: string, temperature?: string): Candidate[] {
	const ms = commaList(models);
	const count = given(n) ? Number(n) : ms.length ? 1 : DEFAULT_N;
	if (!Number.isInteger(count) || count < 1) throw new Error(`score: bad --score-n ${n}`);
	const t = given(temperature) ? Number(temperature) : ms.length ? undefined : DEFAULT_TEMPERATURE;
	if (t !== undefined && (!Number.isFinite(t) || t < 0))
		throw new Error(`score: bad --score-temperature ${temperature}`);
	const list = crossCandidates(
		ms.length ? ms : [base],
		Array.from({ length: count }, () => t),
	);
	if (list.length < 2)
		throw new Error(
			`score: a turn needs two candidates at least to choose from, and ${list.length} would be asked (--score-n, --score-models)`,
		);
	return list;
}

export type ScoreBy = { by: "model" | "classifier"; ref: string };

/** `--score-by`: `model` (the base), `model:<provider/id>` or `classifier:<provider/id>`. */
export function scoreBy(value: string | undefined, base: string): ScoreBy {
	const v = (value ?? "").trim() || "model";
	if (v === "model") return { by: "model", ref: base };
	const m = /^(model|classifier):([^/\s]+\/\S+)$/.exec(v);
	if (!m)
		throw new Error(`score: --score-by must be model, model:<provider/id> or classifier:<provider/id>, not ${v}`);
	return { by: m[1] as ScoreBy["by"], ref: m[2] };
}

/**
 * The configuration error of a turn, or of any other request, whose candidates, chat scorer or base would ask `asks`,
 * a `score/` model, as `ref` itself or through it (./fan-out.ts selfAmong). The base is named too: it answers the
 * requests that are no turn, so a base that would ask one is refused at a turn and at any other request alike, even
 * when the turns ask other models.
 */
const selfRefusal = ({ ref, asks }: { ref: string; asks: string }) =>
	`score: ${ref === asks ? `${ref} is` : `${ref} would ask ${asks},`} a sample-and-score planner, so it can be neither a candidate nor the scorer nor the base model`;

/** Whether a reply acts on the robot: one of its calls is of a tool that does not only read (closed-loop's NON_MOTION). */
export const acts = (m: AssistantMessage) => callsOf(m).some((c) => !NON_MOTION.has(c.name));

/** A candidate as the scorer is shown it: its text and its proposed calls. */
function described(m: AssistantMessage): string {
	const calls = callsOf(m);
	const shown = calls.length
		? calls.map((c) => `- ${c.name} ${JSON.stringify(c.arguments)}`).join("\n")
		: "(no tool call)";
	return `text: ${textOf(m) || "(none)"}\ntool calls:\n${shown}`;
}

/** The note a chat scorer sees after the transcript (or the latest observation): the candidates and the reply asked for. */
export function scoreNote(shown: { n: number; message: AssistantMessage }[]): string {
	const parts = shown.map(({ n, message }) => `<candidate index="${n}">\n${described(message)}\n</candidate>`);
	const keys = shown.map(({ n }) => `"${n}": <probability>`).join(", ");
	return [
		`[score] ${shown.length} candidate next steps were proposed for the state above. None of their tool calls has run.`,
		...parts,
		`Judge how likely each candidate is to be the best next step for the task from this state. Reply with one JSON object and nothing else, and call no tool: {"probabilities": {${keys}}, "choice": <the number of the candidate with the highest probability>, "reason": "<one sentence>"}. Every candidate listed gets a probability, a non-negative number; they are normalised to sum to 1.`,
	].join("\n\n");
}

/** What a chat scorer whose reply was refused is told after the note, before it is asked once more. */
export function refusedNote(why: string, reply: string): string {
	return `[score] Your earlier answer was refused: ${why}. It was: ${JSON.stringify(brief(reply, 1000))}. Reply again with the one JSON object asked for above and nothing else.`;
}

/** The question a classifier scorer is asked: the candidates as its options. */
export const CLASSIFY_INSTRUCTIONS =
	"Which candidate is the best next step for the task from the state? Each option is a candidate: its text and its proposed tool calls, none of which has run.";

/** The scorer's probabilities over the candidates `keys`, as given; throws a sentence naming what is wrong. */
function probabilitiesOf(raw: unknown, keys: readonly string[]): Record<string, number> {
	if (!raw || typeof raw !== "object" || Array.isArray(raw)) throw new Error("probabilities is not an object");
	const given = raw as Record<string, unknown>;
	const extra = Object.keys(given).filter((k) => !keys.includes(k));
	if (extra.length)
		throw new Error(`probabilities names ${extra.join(", ")}, which is no candidate shown (${keys.join(", ")})`);
	for (const k of keys) {
		const p = given[k];
		if (typeof p !== "number" || !Number.isFinite(p) || p < 0)
			throw new Error(`candidate ${k} has no finite non-negative probability (${JSON.stringify(p) ?? "none"})`);
	}
	const total = keys.reduce((a, k) => a + (given[k] as number), 0);
	if (!(total > 0) || !Number.isFinite(total)) throw new Error("the probabilities do not sum to a positive number");
	return Object.fromEntries(keys.map((k) => [k, given[k] as number]));
}

/** The candidate with the highest probability, ties to the lower number. */
function argmax(p: Record<string, number>, keys: readonly string[]): string {
	let best = keys[0];
	for (const k of keys) if (p[k] > p[best]) best = k;
	return best;
}

const normalised = (p: Record<string, number>, keys: readonly string[]) => {
	const total = keys.reduce((a, k) => a + p[k], 0);
	return Object.fromEntries(keys.map((k) => [k, p[k] / total]));
};

/**
 * A verbalised score: the reply's text as one JSON object {"probabilities", "choice", "reason"?} over the candidates
 * `keys` (their numbers, as strings), checked as the module comment says. `best` is the candidate taken.
 */
export function readScore(
	text: string,
	keys: readonly string[],
): { probabilities: Record<string, number>; choice: number; best: number; reason?: string } {
	let value: unknown;
	try {
		value = parseLenientJson(text).value;
	} catch (err) {
		throw new Error(`the reply is not one JSON object (${err instanceof Error ? err.message : err})`);
	}
	if (!value || typeof value !== "object" || Array.isArray(value)) throw new Error("the reply is not one JSON object");
	const { probabilities, choice, reason } = value as Record<string, unknown>;
	const p = probabilitiesOf(probabilities, keys);
	const best = argmax(p, keys);
	if (choice === undefined || choice === null) throw new Error("the reply names no choice");
	const said =
		typeof choice === "number" ? String(choice) : typeof choice === "string" ? choice.trim() : JSON.stringify(choice);
	if (!keys.includes(said)) throw new Error(`choice ${said} is no candidate shown (${keys.join(", ")})`);
	if (p[said] !== p[best]) throw new Error(`choice ${said} does not have the highest probability (${best} has)`);
	return {
		probabilities: normalised(p, keys),
		choice: Number(said),
		best: Number(best),
		...(typeof reason === "string" ? { reason } : {}),
	};
}

/** A classifier's answer to QUESTION over the candidates `keys`, checked; `best` is the candidate taken. */
export function readClassification(
	result: ClassifierResult,
	keys: readonly string[],
): { probabilities: Record<string, number>; choice: string; best: number; confidence?: number } {
	const answer = result.answers?.[QUESTION];
	if (!answer || answer.type !== "choice") throw new Error(`the classifier gave no choice answer to ${QUESTION}`);
	const p = probabilitiesOf(answer.probabilities, keys);
	return {
		probabilities: normalised(p, keys),
		choice: String(answer.choice),
		best: Number(argmax(p, keys)),
		...(typeof answer.confidence === "number" ? { confidence: answer.confidence } : {}),
	};
}

/** The messages a turn's candidates answer: those after the last assistant turn (on the first turn, all), no system ones. */
export function latestObservation(messages: readonly Message[]): Message[] {
	const last = messages.map((m) => m.role).lastIndexOf("assistant");
	return messages.slice(last + 1).filter((m) => m.role !== "system");
}

type Block = TextContent | ImageContent;
const blocksOf = (m: Message): Block[] =>
	m.role === "system" || m.role === "assistant"
		? []
		: typeof m.content === "string"
			? [{ type: "text", text: m.content }]
			: m.content;
const imagesIn = (messages: readonly Message[]) =>
	messages.flatMap((m) => blocksOf(m).filter((b): b is ImageContent => b.type === "image"));
const IMAGE_OMITTED = "(image omitted: the scorer takes no images)";

/** The latest observation as the content of one user message; images only for a scorer that takes them. */
function observationBlocks(messages: readonly Message[], images: boolean): Block[] {
	return messages.flatMap((m): Block[] => [
		{
			type: "text",
			text: m.role === "toolResult" ? `[result of ${m.toolName}${m.isError ? ", an error" : ""}]` : `[${m.role}]`,
		},
		...blocksOf(m).map((b): Block => (b.type === "image" && !images ? { type: "text", text: IMAGE_OMITTED } : b)),
	]);
}

/** Messages as a classifier's state holds them: role, text (`[image]` where one was) and tool calls. */
function rendered(messages: readonly Message[]): JsonObject[] {
	return messages.flatMap((m): JsonObject[] => {
		if (m.role === "system") return [];
		if (m.role === "assistant")
			return [{ role: "assistant", text: textOf(m), tool_calls: callsOf(m) as unknown as JsonValue }];
		const text = blocksOf(m)
			.map((b) => (b.type === "text" ? b.text : "[image]"))
			.join("\n");
		if (m.role === "toolResult")
			return [{ role: "tool", tool: m.toolName, ...(m.isError ? { error: true } : {}), text }];
		return [{ role: "user", text }];
	});
}

/** Register `score/<base>` when `argv` asks for it; returns `result()` for the robot's row, or undefined. */
export function score(pi: ExtensionAPI, argv: readonly string[] = process.argv) {
	const { base } = scoreArgs(argv);
	if (!base) return undefined;
	pi.registerFlag("score-n", {
		type: "string",
		description: `Samples of the base model for --model score/<base> (default ${DEFAULT_N}; with --score-models, of each model, default 1)`,
	});
	pi.registerFlag("score-temperature", {
		type: "string",
		description: `Temperature of the samples (default ${DEFAULT_TEMPERATURE}; with --score-models, each model's own)`,
	});
	pi.registerFlag("score-models", {
		type: "string",
		description: "Candidate models (provider/model, comma list) instead of the base model's samples",
	});
	pi.registerFlag("score-by", {
		type: "string",
		default: "model",
		description:
			"Who scores the candidates: model (the base), model:<provider/id> (a chat model's verbalised probabilities) or classifier:<provider/id> (a pi-ai classifier)",
	});
	pi.registerFlag("score-context", {
		type: "string",
		default: "transcript",
		description:
			"What the scorer is shown with the candidates: transcript, or latest (the system prompt and the latest observation)",
	});
	pi.registerFlag("score-when", {
		type: "string",
		default: "every_turn",
		description: "every_turn, or acting: one candidate first, and the others only when its calls act on the robot",
	});
	pi.registerFlag("score-timeout", {
		type: "string",
		default: "180",
		description: "Seconds each candidate call may take before it counts as failed (0 = no limit)",
	});

	let registry: ModelRegistry | undefined;
	/** The session's id, which pi sends with every request of the session's own loop. */
	let session: string | undefined;
	const gate = watchGate(pi);
	const counts = {
		turns: 0,
		scored_turns: 0,
		candidate_calls: 0,
		candidate_failures: 0,
		scorer_failures: 0,
		scorer_retries: 0,
		cost_usd: 0,
	};
	const flag = (name: string) => {
		const v = pi.getFlag(name);
		return v === undefined || v === null ? undefined : String(v);
	};
	const config = () => {
		const list = scoreCandidates(base, flag("score-models"), flag("score-n"), flag("score-temperature"));
		const by = scoreBy(flag("score-by"), base);
		const context = (flag("score-context") || "transcript").trim();
		if (!(CONTEXTS as readonly string[]).includes(context))
			throw new Error(`score: --score-context must be ${CONTEXTS.join(" or ")}, not ${context}`);
		const when = (flag("score-when") || "every_turn").trim();
		if (!(WHEN as readonly string[]).includes(when))
			throw new Error(`score: --score-when must be ${WHEN.join(" or ")}, not ${when}`);
		return {
			list,
			by,
			context: context as (typeof CONTEXTS)[number],
			when: when as (typeof WHEN)[number],
		};
	};
	/**
	 * The chat models a request may reach, in the order a turn asks them: the candidates' (--score-models, else the
	 * base), a chat scorer's (--score-by, the base by default), and the base, which answers the requests that are no
	 * turn. It reads no other flag and leaves out a --score-by it cannot read, so a bad --score-n, --score-temperature,
	 * --score-context, --score-when or --score-by fails only the turns.
	 */
	const reached = () => {
		let by: ScoreBy | undefined;
		try {
			by = scoreBy(flag("score-by"), base);
		} catch {}
		const models = commaList(flag("score-models"));
		return [...(models.length ? models : [base]), ...(by?.by === "model" ? [by.ref] : []), base];
	};
	const delegate = (ref: string) => {
		const m = findModel(registry, ref);
		if (!m) throw new Error(`score: unknown model ${ref}`);
		return m;
	};
	const classifier = (ref: string) => {
		const i = ref.indexOf("/");
		const m = registry?.getModelOfType("classifier", ref.slice(0, i), ref.slice(i + 1));
		if (!m) throw new Error(`score: unknown classifier ${ref}`);
		return m;
	};
	type Scorer =
		| { by: "model"; ref: string; kind: "verbalised"; model: Model<Api> }
		| { by: "classifier"; ref: string; kind: string; model: ClassifierModel<ClassifierApi> };
	const scorerOf = (by: ScoreBy): Scorer => {
		if (by.by === "model") return { by: "model", ref: by.ref, kind: "verbalised", model: delegate(by.ref) };
		const m = classifier(by.ref);
		return { by: "classifier", ref: by.ref, kind: CLASSIFIER_KINDS[m.api] ?? "classifier", model: m };
	};
	/** The scorer's kind as far as the registry tells it (null before a session, or for an unknown classifier). */
	const kindOf = (by: ScoreBy) => {
		if (by.by === "model") return "verbalised";
		try {
			return scorerOf(by).kind;
		} catch {
			return null;
		}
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
		// A request that is not the session's own turn (see the header) is the base model's, once, as it came; MODEL.id
		// is the base model's reference. A model it may reach that would ask a score/ one is refused first, as a turn
		// refuses it: as the base it would take this request again.
		if (!ownTurn(session, options)) {
			const itself = selfAmong(reached(), argv, "score");
			if (itself) return end(errored(MODEL, selfRefusal(itself)));
			return answerAside(registry, MODEL, MODEL.id, context.messages, rest, out, "score");
		}
		let cfg: ReturnType<typeof config>;
		let models: Model<Api>[];
		let scorer: Scorer;
		try {
			cfg = config();
			const refs = [...cfg.list.map((c) => c.model), ...(cfg.by.by === "model" ? [cfg.by.ref] : [])];
			const player = playerAmong(refs, argv);
			if (player)
				throw new Error(
					`score: a ${player.played} model plays the session's own episode and takes each request of the session for a turn of it, so it can be neither a candidate nor the scorer`,
				);
			// The base (MODEL.id) too: it answers the requests that are no turn (pi's compaction, a side call such as
			// --verify's), so a base that would ask a score/ model stops the first turn rather than the first of those,
			// later in the run.
			const itself = selfAmong([...refs, MODEL.id], argv, "score");
			if (itself) throw new Error(selfRefusal(itself));
			models = cfg.list.map((c) => delegate(c.model));
			scorer = scorerOf(cfg.by);
			for (const [i, c] of cfg.list.entries()) {
				const dropped =
					c.temperature === undefined
						? undefined
						: droppedTemperature(models[i], { ...rest, temperature: c.temperature });
				if (dropped)
					throw new Error(
						`score: ${c.model} would silently ignore its sampling temperature (${dropped.why}); use ${dropped.thinkingOff ? "--thinking off, or " : ""}--score-models without --score-temperature`,
					);
			}
		} catch (err) {
			return end(errored(MODEL, err));
		}
		const turn = ++counts.turns;
		const { list, when } = cfg;
		const seconds = Number(pi.getFlag("score-timeout")) || 0;
		const ask = (from: number, to: number) =>
			fanOut(
				registry,
				gate(),
				list.slice(from, to),
				models.slice(from, to),
				context.messages,
				rest,
				seconds,
				"score",
			);
		// With --score-when acting the first candidate goes alone: a reply that only reads is the turn as it is.
		const results: Outcome[] = await ask(0, when === "acting" ? 1 : list.length);
		const alone = when === "acting" && ok(results[0].message) && !acts(results[0].message);
		if (when === "acting" && !alone && !rest.signal?.aborted) results.push(...(await ask(1, list.length)));

		const usages: (Usage | undefined)[] = results.map((r) => r.message.usage);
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
			scorer: null as Record<string, unknown> | null,
			chosen: null as number | null,
			cost_usd: 0,
		};
		counts.candidate_calls += results.length;
		counts.candidate_failures += results.filter((r) => !ok(r.message)).length;
		/**
		 * End the turn with `message`, which carries every call's cost; its tokens stay its own. With `events` (a
		 * candidate's, which end in `message`) they are relayed, else `message` is the turn's error.
		 */
		const finish = (message: AssistantMessage, events?: AssistantMessageEvent[]) => {
			const cost = sumCost(undefined, usages);
			message.usage = { ...(message.usage ?? USAGE), cost };
			entry.cost_usd = Number(cost.total.toFixed(6));
			counts.cost_usd += cost.total;
			pi.appendEntry(SCORE_ENTRY, entry);
			if (!events) return end(message);
			for (const ev of events) out.push(ev);
			out.end();
		};
		/**
		 * The chosen candidate (its number) as the turn: the message its model returned, in that model's name, so that
		 * its thinking and signatures are sent back to it; its `done` event carries that same message, patched above.
		 */
		const take = (n: number) => {
			entry.chosen = n;
			finish(results[n - 1].message, results[n - 1].events);
		};
		if (rest.signal?.aborted) return finish(errored(MODEL, new Error("aborted"), true));
		if (alone) return take(1);
		const answered = results.flatMap((r, i) => (ok(r.message) ? [i + 1] : []));
		if (!answered.length) {
			const first = results[0].message;
			return finish(
				errored(MODEL, `${first.errorMessage ?? "no reply"} (score: all ${results.length} candidates failed)`),
			);
		}
		// One candidate answering leaves nothing to choose: it is the turn, and the scorer is not asked.
		if (answered.length === 1) return take(answered[0]);

		const keys = answered.map(String);
		const shown = answered.map((n) => ({ n, message: results[n - 1].message }));
		const images = scorer.model.input.includes("image");
		const record: Record<string, unknown> = {
			by: scorer.by,
			model: scorer.ref,
			api: scorer.model.api,
			kind: scorer.kind,
			ok: false,
			probabilities: null,
			choice: null,
		};
		entry.scorer = record;
		/** The scorer's call failed (an error, or the turn's abort): the turn ends with its error, as pi's retry reads it. */
		const failed = (why: string, aborted: boolean) => {
			record.error = brief(why, 300);
			if (aborted) return finish(errored(MODEL, new Error("aborted"), true));
			counts.scorer_failures++;
			return finish(errored(MODEL, `${why} (score: the scorer ${scorer.ref} failed)`));
		};
		/** The scorer answered with a score that is refused: the turn fails, and no candidate is taken in its place. */
		const refused = (why: string) => {
			record.error = brief(why, 300);
			counts.scorer_failures++;
			return finish(errored(MODEL, `score: the answer of the scorer ${scorer.ref} was refused: ${why}`));
		};
		if (scorer.by === "model") {
			const text = scoreNote(shown);
			let messages: Message[];
			let asking = rest;
			if (cfg.context === "transcript") {
				// The transcript as it is, its tool definitions included: its tool calls and results need them.
				messages = [
					...context.messages,
					{ role: "user", content: [{ type: "text", text }], timestamp: Date.now() },
				];
				// A choice with no tool to choose from is refused by APIs that take one, so it goes only with tools.
				if (TOOL_CHOICE_NONE_APIS.has(scorer.model.api) && getCurrentTools(context.messages).length)
					asking = { ...rest, toolChoice: "none" };
			} else {
				// RoboVerify's fresh context: the current system prompt without the tools, then the latest observation and
				// the note in one user message. Its tool results are rendered as text, so no block of it needs the tools.
				const head = getCurrentSystemMessage(context.messages);
				const system: Message[] = head
					? [
							{
								role: "system",
								content: head.content,
								...(head.sections ? { sections: head.sections } : {}),
								timestamp: head.timestamp,
							},
						]
					: [];
				const observation = observationBlocks(latestObservation(context.messages), images);
				messages = [
					...system,
					{ role: "user", content: [...observation, { type: "text", text }], timestamp: Date.now() },
				];
			}
			let read: ReturnType<typeof readScore> | undefined;
			let spent = 0;
			let took = 0;
			// The scorer is not timed, as no planner turn is: --score-timeout bounds the candidates only.
			for (let asked = 0; read === undefined; asked++) {
				const s = await call(registry, scorer.model, messages, asking, 0, "score");
				usages.push(s.message.usage);
				spent += usd(s.message);
				took += s.ms;
				Object.assign(record, { text: textOf(s.message), cost_usd: Number(spent.toFixed(6)), ms: took });
				if (!ok(s.message))
					return failed(s.message.errorMessage ?? s.message.stopReason, s.message.stopReason === "aborted");
				try {
					read = readScore(textOf(s.message), keys);
				} catch (err) {
					const why = err instanceof Error ? err.message : String(err);
					if (asked > 0) return refused(why);
					// Asked once more with the reason after the note; the rest of the request stays as it was.
					record.retried = { text: textOf(s.message), error: brief(why, 300) };
					counts.scorer_retries++;
					const note = messages.at(-1) as Extract<Message, { role: "user" }>;
					const again: Block = { type: "text", text: refusedNote(why, textOf(s.message)) };
					messages = [...messages.slice(0, -1), { ...note, content: [...blocksOf(note), again] }];
				}
			}
			Object.assign(record, {
				ok: true,
				probabilities: read.probabilities,
				choice: read.choice,
				...(read.reason !== undefined ? { reason: read.reason } : {}),
			});
			counts.scored_turns++;
			return take(read.best);
		}
		const system_prompt = getCurrentSystemPrompt(context.messages);
		const seen = cfg.context === "transcript" ? context.messages : latestObservation(context.messages);
		const shownImages = images ? imagesIn(seen) : [];
		const question: ClassifierContext = {
			state:
				cfg.context === "transcript"
					? { system_prompt, conversation: rendered(seen) }
					: { system_prompt, observation: rendered(seen) },
			...(shownImages.length ? { images: shownImages } : {}),
			questions: {
				[QUESTION]: {
					type: "choice",
					instructions: CLASSIFY_INSTRUCTIONS,
					criteria: Object.fromEntries(shown.map(({ n, message }) => [String(n), described(message)])),
				},
			},
		};
		const started = Date.now();
		let result: ClassifierResult;
		try {
			if (!registry) throw new Error("score: no session");
			result = await registry.classify(scorer.model, question, {
				...(rest.signal ? { signal: rest.signal } : {}),
				...(rest.sessionId ? { sessionId: rest.sessionId } : {}),
			});
		} catch (err) {
			// classify never rejects; a registry that does is read as its error result.
			result = {
				api: scorer.model.api,
				provider: scorer.model.provider,
				model: scorer.model.id,
				answers: {},
				stopReason: rest.signal?.aborted ? "aborted" : "error",
				errorMessage: err instanceof Error ? err.message : String(err),
				timestamp: Date.now(),
			};
		}
		usages.push(result.usage);
		Object.assign(record, {
			cost_usd: Number((result.usage?.cost?.total ?? 0).toFixed(6)),
			ms: Date.now() - started,
		});
		if (result.stopReason !== "stop")
			return failed(result.errorMessage ?? result.stopReason, result.stopReason === "aborted");
		let read: ReturnType<typeof readClassification>;
		try {
			read = readClassification(result, keys);
		} catch (err) {
			return refused(err instanceof Error ? err.message : String(err));
		}
		Object.assign(record, {
			ok: true,
			probabilities: read.probabilities,
			choice: read.choice,
			...(read.confidence !== undefined ? { confidence: read.confidence } : {}),
		});
		counts.scored_turns++;
		return take(read.best);
	}

	function streamSimple(_model: Model<Api>, context: TranscriptContext, options?: SimpleStreamOptions) {
		const out = createAssistantMessageEventStream();
		void run(context, options, out);
		return out;
	}

	const MODEL: Model<"score"> = {
		id: base,
		name: `Sample and score: ${base}`,
		api: "score",
		provider: "score",
		baseUrl: "",
		reasoning: true,
		input: ["text", "image"],
		cost: ZERO_COST,
		contextWindow: 128_000,
		maxTokens: 16_384,
	};
	pi.registerProvider(
		createProvider({
			id: "score",
			name: "Sample and score",
			auth: { apiKey: { name: "Sample and score", resolve: async () => ({ auth: {} }) } },
			models: [MODEL],
			api: { stream: streamSimple, streamSimple },
		}),
	);

	pi.on("session_start", (_event, ctx) => {
		session = ctx.sessionManager.getSessionId();
		registry = ctx.modelRegistry;
		counts.turns = counts.scored_turns = counts.candidate_calls = 0;
		counts.candidate_failures = counts.scorer_failures = counts.scorer_retries = counts.cost_usd = 0;
		if (ctx.model?.provider !== "score") return;
		try {
			const { list, by, context } = config();
			const chat = by.by === "model" && context === "transcript" ? [by.ref] : [];
			// The base answers the requests that are no turn, pi's compaction among them: it is sized for too.
			fit(
				ctx.model,
				[base, ...list.map((c) => c.model), ...chat].map((ref) => limitsOf(registry, ref, argv)),
			);
		} catch {}
	});

	return {
		/** Whether a score turn ran this session: its messages are the candidates' models', not this provider's. */
		planned: () => counts.turns > 0,
		result: () => {
			let setup: { candidates: string[]; by: string; kind: string | null } | { error: string };
			try {
				const { list, by } = config();
				setup = { candidates: list.map(label), by: `${by.by}:${by.ref}`, kind: kindOf(by) };
			} catch (err) {
				setup = { error: String(err) };
			}
			return { score_planner: { ...setup, ...counts, cost_usd: Number(counts.cost_usd.toFixed(6)) } };
		},
	};
}

export default function scoreExtension(pi: ExtensionAPI) {
	score(pi);
}
