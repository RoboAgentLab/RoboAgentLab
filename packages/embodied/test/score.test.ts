import assert from "node:assert/strict";
import { mkdtempSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { test } from "node:test";
import {
	type AssistantMessage,
	createAssistantMessageEventStream,
	isRetryableAssistantError,
	type Model,
	normalizeContext,
	type SimpleStreamOptions,
} from "@earendil-works/pi-ai";
import { streamSimple as streamAnthropic } from "@earendil-works/pi-ai/api/anthropic-messages";
import { streamSimple as streamBedrock } from "@earendil-works/pi-ai/api/bedrock-converse-stream";
import { transformMessages } from "@earendil-works/pi-ai/api/transform-messages";
import type { ExtensionAPI } from "@earendil-works/pi-coding-agent";
import { Type } from "typebox";
import { llmCheck } from "../src/infra/check.ts";
import { MODEL_PLANNERS } from "../src/infra/episodes.ts";
import { API_GATE_EVENT } from "../src/planner/api-gate.ts";
import { ensemble } from "../src/planner/ensemble.ts";
import { fallback } from "../src/planner/fallback.ts";
import { droppedTemperature } from "../src/planner/fan-out.ts";
import { plannerOf } from "../src/planner/kind.ts";
import scoreExtension, { SCORE_ENTRY, score, scoreArgs, scoreBy, scoreCandidates } from "../src/planner/score.ts";
import { defineRobot, plannerFields, RESULT_ENTRY } from "../src/robot.ts";
import { deployFlags } from "./helpers/deployment.ts";
import { within } from "./helpers/pi-session.ts";

type Handler = (event: any, ctx: any) => unknown;
/**
 * One scripted delegate reply: text, thinking and tool calls (by default one call `act_<n>`, the n-th call of its key;
 * none with `calls: []`), an error, or silence until aborted. `tokens` sets the reply's token count, `signature` each
 * tool call's thoughtSignature, `responseModel` the model the provider reports.
 */
type Reply = {
	calls?: string[];
	text?: string;
	thinking?: string;
	cost?: number;
	tokens?: number;
	delay?: number;
	signature?: string;
	responseModel?: string;
};
type Script = Reply | { error: string; cost?: number } | "hang";
/** A classifier's scripted answer, from the option keys it was asked about and the options it was given. */
type Classify = (keys: string[], options: any) => Record<string, unknown> | Promise<Record<string, unknown>>;

const BASE = "selfhost/muse-glimmer-30b";
const OTHER = "relay/gpt-6-astra";
/** A chat model that takes images. */
const VISION = "relay/gpt-6-vision";
const CLAUDE = "anthropic/claude-x";
/** An OpenAI Responses model that takes a temperature only at the reasoning effort none. */
const GPT = "openai/gpt-6";
/** A model on Amazon Bedrock (the Converse API). */
const BEDROCK = "amazon-bedrock/claude-y";
/** Another model with OTHER's large window, and a small self-hosted one. */
const BIG = "relay/big";
const SMALL = "selfhost/small";
const ARGV = ["node", "pi", "--model", `score/${BASE}`];
/**
 * Classifiers: llama.cpp's label log-probabilities (text only), the hosted decision APIs (the first takes images too),
 * another API.
 */
const LOGPROB = "llama/qwen-classify";
const DECISION = "typesafe/system-one";
const DECISIONS = "openai/decide";
const CLOUDFLARE = "cloudflare/system-one";
const PI_DECISION = "pi/decide";
const ANOTHER = "acme/classify";
const CLASSIFIERS: Record<string, { api: string; input: string[] }> = {
	[LOGPROB]: { api: "llama-cpp-classify", input: ["text"] },
	[DECISION]: { api: "typesafe-system-one", input: ["text", "image"] },
	[DECISIONS]: { api: "openai-decisions", input: ["text"] },
	[CLOUDFLARE]: { api: "cloudflare-workers-ai-system-one", input: ["text"] },
	[PI_DECISION]: { api: "pi-decision", input: ["text"] },
	[ANOTHER]: { api: "acme-classify", input: ["text"] },
};
/** The stub's session id. pi sends a session's id with every request of that session's own loop. */
const SESSION = "session-1";
const SYSTEM = "You are a robot.";
const LOOK = { name: "look", description: "look", parameters: { type: "object", properties: {} } };
const IMAGE = { type: "image", data: "aGVsbG8=", mimeType: "image/png" };

const model = (ref: string): Model<any> => {
	const [provider, id] = [ref.slice(0, ref.indexOf("/")), ref.slice(ref.indexOf("/") + 1)];
	return {
		id,
		provider,
		api:
			ref === CLAUDE
				? "anthropic-messages"
				: ref === GPT
					? "openai-responses"
					: ref === BEDROCK
						? "bedrock-converse-stream"
						: "openai-completions",
		name: id,
		baseUrl: "",
		reasoning: true,
		input: ref === VISION ? ["text", "image"] : ["text"],
		cost: { input: 1, output: 1, cacheRead: 0, cacheWrite: 0 },
		contextWindow: ref === OTHER || ref === BIG ? 400_000 : ref === SMALL ? 32_768 : 65_536,
		maxTokens: ref === OTHER || ref === BIG ? 128_000 : ref === SMALL ? 8_192 : 16_384,
		...(ref === GPT ? { compat: { supportsTemperature: "effort-none" } } : {}),
	};
};

/** The candidates a chat scorer's note lists, by number. */
const shownIn = (note: string) => [...note.matchAll(/<candidate index="(\d+)">/g)].map((m) => m[1]);
/** A message's text blocks, joined. */
const textIn = (m: { content: any }) =>
	typeof m.content === "string"
		? m.content
		: m.content
				.filter((c: any) => c.type === "text")
				.map((c: any) => c.text)
				.join("\n");

/**
 * A stub pi and registry (as test/ensemble.test.ts's). Replies are scripted per call key `<ref>@<temperature>` (or
 * `<ref>` without one), one script for every call of the key or a list taken in call order; `scorer` scripts the chat
 * call whose last message is the score note (by default every candidate shown gets 1, the choice the first). The
 * registry's classifiers answer with `classify`. A registered wrapper (fallback/..., the score planner itself)
 * resolves to its own model and answers through it, like pi's registry.
 */
function fakePi(flagValues: Record<string, unknown> = {}) {
	flagValues = deployFlags(flagValues);
	const handlers = new Map<string, Handler[]>();
	const flags: Record<string, unknown> = {};
	const providers: any[] = [];
	const entries: { type: string; data: any }[] = [];
	const tools = new Map<string, any>();
	const listeners = new Map<string, ((d: unknown) => void)[]>();
	const scripts: Record<string, Script | Script[]> = {};
	const calls: { key: string; messages: any[]; options: any }[] = [];
	const replies: AssistantMessage[] = [];
	const classified: { ref: string; context: any; options: any }[] = [];
	const seen: Record<string, number> = {};
	let classify: Classify = (keys) => ({
		answers: {
			next_step: {
				type: "choice",
				choice: keys[0],
				probabilities: Object.fromEntries(keys.map((k, i) => [k, i === 0 ? 0.5 : 0.5 / (keys.length - 1)])),
				confidence: 0.25,
			},
		},
	});
	let running = 0;
	let peak = 0;
	const pi = {
		on: (name: string, fn: Handler) => handlers.set(name, [...(handlers.get(name) ?? []), fn]),
		registerFlag: (name: string, o: { default?: unknown }) => {
			flags[name] = name in flagValues ? flagValues[name] : o.default;
		},
		getFlag: (name: string) => flags[name],
		registerProvider: (p: any) => providers.push(p),
		registerTool: (t: any) => tools.set(t.name, t),
		registerCommand: () => {},
		setActiveTools: () => {},
		getActiveTools: () => [],
		appendEntry: (type: string, data: any) => entries.push({ type, data }),
		events: {
			emit: (channel: string, data: unknown) => {
				for (const fn of listeners.get(channel) ?? []) fn(data);
			},
			on: (channel: string, fn: (d: unknown) => void) => {
				listeners.set(channel, [...(listeners.get(channel) ?? []), fn]);
				return () => {};
			},
		},
	} as unknown as ExtensionAPI;
	const registry = {
		find: (provider: string, id: string) => {
			const ref = `${provider}/${id}`;
			const wrapper = providers.find((p) => p.id === provider);
			if (wrapper) return wrapper.getModels().find((m: Model<any>) => m.id === id);
			return [BASE, OTHER, VISION, CLAUDE, GPT, BEDROCK, BIG, SMALL].includes(ref) ? model(ref) : undefined;
		},
		getModelOfType: (type: string, provider: string, id: string) => {
			const c = CLASSIFIERS[`${provider}/${id}`];
			if (type !== "classifier" || !c) return undefined;
			return {
				type: "classifier",
				id,
				provider,
				name: id,
				baseUrl: "",
				contextWindow: 32_768,
				cost: model(BASE).cost,
				...c,
			};
		},
		classify: async (m: any, context: any, options: any) => {
			classified.push({ ref: `${m.provider}/${m.id}`, context, options });
			const answer = await classify(Object.keys(context.questions.next_step.criteria), options);
			return {
				api: m.api,
				provider: m.provider,
				model: m.id,
				answers: {},
				stopReason: "stop",
				usage: {
					input: 50,
					output: 1,
					cacheRead: 0,
					cacheWrite: 0,
					totalTokens: 51,
					cost: { input: 0.004, output: 0, cacheRead: 0, cacheWrite: 0, total: 0.004 },
				},
				timestamp: 1,
				...answer,
			};
		},
		streamSimple(m: Model<any>, context: { messages: any[] }, options: any) {
			const wrapper = providers.find((p) => p.id === m.provider);
			if (wrapper) return wrapper.streamSimple(m, context, options);
			const ref = `${m.provider}/${m.id}`;
			const last = context.messages.at(-1);
			const scorer = last?.role === "user" && JSON.stringify(last.content).includes("[score]");
			const key = scorer ? "scorer" : options.temperature === undefined ? ref : `${ref}@${options.temperature}`;
			seen[key] = (seen[key] ?? 0) + 1;
			const n = seen[key];
			calls.push({ key, messages: context.messages, options });
			const listed = scripts[key];
			const given = Array.isArray(listed) ? listed.shift() : listed;
			const script: Script =
				given ??
				(scorer
					? {
							text: JSON.stringify({
								probabilities: Object.fromEntries(shownIn(textIn(last)).map((k) => [k, 1])),
								choice: Number(shownIn(textIn(last))[0]),
							}),
							calls: [],
						}
					: { calls: [`act_${n}`] });
			const stream = createAssistantMessageEventStream();
			const message: AssistantMessage = {
				role: "assistant",
				content: [],
				api: m.api,
				provider: m.provider,
				model: m.id,
				usage: {
					input: 100,
					output: 10,
					cacheRead: 0,
					cacheWrite: 0,
					totalTokens: 110,
					cost: { input: 0.01, output: 0.01, cacheRead: 0, cacheWrite: 0, total: 0.02 },
				},
				stopReason: "toolUse",
				timestamp: 1,
			};
			replies.push(message);
			if (typeof script === "object" && script.cost !== undefined)
				message.usage.cost = { input: script.cost, output: 0, cacheRead: 0, cacheWrite: 0, total: script.cost };
			running++;
			peak = Math.max(peak, running);
			let settled = false;
			const settle = (fn: () => void) => {
				if (settled) return;
				settled = true;
				running--;
				fn();
				stream.end();
			};
			const onAbort = () =>
				settle(() => {
					message.stopReason = "aborted";
					message.errorMessage = "aborted";
					stream.push({ type: "error", reason: "aborted", error: message });
				});
			// As pi-ai's adapters do, a request whose signal is already aborted ends at once.
			if (options.signal?.aborted) {
				onAbort();
				return stream;
			}
			options.signal?.addEventListener("abort", onAbort);
			if (script === "hang") return stream;
			setTimeout(
				() =>
					settle(() => {
						stream.push({ type: "start", partial: message });
						if ("error" in script) {
							message.stopReason = "error";
							message.errorMessage = script.error;
							if (script.cost === undefined)
								message.usage.cost = { ...message.usage.cost, total: 0, input: 0, output: 0 };
							stream.push({ type: "error", reason: "error", error: message });
							return;
						}
						if (script.tokens !== undefined) message.usage.totalTokens = script.tokens;
						if (script.responseModel) message.responseModel = script.responseModel;
						if (script.thinking)
							message.content.push({ type: "thinking", thinking: script.thinking, thinkingSignature: "sig" });
						if (script.text) message.content.push({ type: "text", text: script.text });
						for (const [i, name] of (script.calls ?? [`act_${n}`]).entries())
							message.content.push({
								type: "toolCall",
								id: `id_${key}_${n}_${i}`,
								name,
								arguments: { key, n },
								...(script.signature ? { thoughtSignature: script.signature } : {}),
							});
						message.stopReason = message.content.some((c) => c.type === "toolCall") ? "toolUse" : "stop";
						stream.push({ type: "done", reason: message.stopReason as "toolUse" | "stop", message });
					}),
				typeof script === "object" && "delay" in script ? (script.delay ?? 5) : 5,
			);
			return stream;
		},
	};
	const ctx = {
		hasUI: false,
		cwd: "/",
		ui: { notify: () => {} },
		model: { provider: "score", id: BASE, contextWindow: 128_000, maxTokens: 16_384 } as Record<string, unknown>,
		modelRegistry: registry,
		sessionManager: { getBranch: () => [], getSessionId: () => SESSION },
	};
	const emit = async (name: string, event: Record<string, unknown> = {}) => {
		for (const fn of handlers.get(name) ?? []) await fn({ type: name, ...event }, ctx);
	};
	const FIRST = [
		{ role: "system", content: SYSTEM, toolsAdded: [LOOK], timestamp: 1 },
		{ role: "user", content: [{ type: "text", text: "Solve the task." }], timestamp: 1 },
	];
	const turn = async (signal?: AbortSignal, reasoning: string | undefined = "low", messages: any[] = FIRST) => {
		const provider = providers.find((p) => p.id === "score");
		// As the session's own loop asks: with the session's id.
		const stream = provider.streamSimple(
			provider.getModels()[0],
			{ messages },
			{ signal, reasoning, sessionId: SESSION },
		);
		for await (const _ of stream);
		const message: AssistantMessage = await stream.result();
		// What robot.ts does at message_end.
		for (const fn of handlers.get("message_end") ?? []) await fn({ type: "message_end", message }, ctx);
		return message;
	};
	/** A request with these options, as a caller other than the session's own loop makes one: no turn of it. */
	const request = async (options: Record<string, unknown> | undefined, messages: any[] = FIRST) => {
		const provider = providers.find((p) => p.id === "score");
		const stream = provider.streamSimple(provider.getModels()[0], { messages }, options);
		for await (const _ of stream);
		const message: AssistantMessage = await stream.result();
		return message;
	};
	const turns = () => entries.filter((e) => e.type === SCORE_ENTRY).map((e) => e.data);
	/** The note the n-th chat scorer call saw (its last message's text). */
	const note = (i = 0) => textIn(calls.filter((c) => c.key === "scorer")[i].messages.at(-1));
	return {
		pi,
		ctx,
		emit,
		turn,
		request,
		FIRST,
		providers,
		entries,
		turns,
		scripts,
		calls,
		replies,
		classified,
		tools,
		note,
		classifyWith: (fn: Classify) => {
			classify = fn;
		},
		peak: () => peak,
	};
}

/** The module's block of the result row. */
const row = (sc: ReturnType<typeof score>) => sc!.result().score_planner as Record<string, any>;
/** The scorer the result row names: `by` and `kind` (a configuration error has neither). */
const setup = (sc: ReturnType<typeof score>) => ({ by: row(sc).by, kind: row(sc).kind });
/**
 * The dashboard's model check and /robot-check (../src/infra/check.ts) through the score provider: no session id, one
 * output token, 1 s to answer in. A check that outlives its deadline by five seconds fails the test rather than leaving
 * it waiting.
 */
const check = (f: ReturnType<typeof fakePi>) => {
	const provider = f.providers.find((p) => p.id === "score");
	return within(
		6_000,
		llmCheck({ streamSimple: provider.streamSimple } as any, provider.getModels()[0], 1_000),
		"the model check",
	);
};

/** A classifier's choice answer over the candidates. */
const choice = (probabilities: Record<string, number>, picked: string, confidence = 0.25) => ({
	answers: { next_step: { type: "choice", choice: picked, probabilities, confidence } },
});

test("scoreArgs, scoreCandidates and scoreBy: the defaults, --score-models, and what is refused", () => {
	assert.deepEqual(scoreArgs(ARGV), { base: BASE });
	assert.deepEqual(scoreArgs([`--model=score/${OTHER}`]), { base: OTHER });
	assert.deepEqual(scoreArgs(["--model", BASE]), { base: undefined });
	assert.deepEqual(scoreArgs(["--model", `ensemble/${BASE}`]), { base: undefined });
	// pi takes the last --model.
	assert.deepEqual(scoreArgs(["--model", OTHER, "--model", `score/${BASE}`]), { base: BASE });
	assert.deepEqual(scoreArgs([`--model=score/${BASE}`, "--model", OTHER]), { base: undefined });
	assert.deepEqual(
		scoreCandidates(BASE),
		Array.from({ length: 5 }, () => ({ model: BASE, temperature: 1 })),
	);
	assert.deepEqual(scoreCandidates(BASE, undefined, "3", "0.5"), [
		{ model: BASE, temperature: 0.5 },
		{ model: BASE, temperature: 0.5 },
		{ model: BASE, temperature: 0.5 },
	]);
	// --score-models: each model once, at its own temperature, unless --score-n or --score-temperature says otherwise.
	assert.deepEqual(scoreCandidates(BASE, `${OTHER}, ${BASE}`), [{ model: OTHER }, { model: BASE }]);
	assert.deepEqual(scoreCandidates(BASE, OTHER, "2"), [{ model: OTHER }, { model: OTHER }]);
	assert.deepEqual(scoreCandidates(BASE, `${OTHER},${BASE}`, "", "0.2"), [
		{ model: OTHER, temperature: 0.2 },
		{ model: BASE, temperature: 0.2 },
	]);
	assert.throws(() => scoreCandidates(BASE, undefined, "1"), /two candidates at least to choose from, and 1/);
	assert.throws(() => scoreCandidates(BASE, OTHER), /two candidates at least/);
	assert.throws(() => scoreCandidates(BASE, undefined, "2.5"), /bad --score-n 2.5/);
	assert.throws(() => scoreCandidates(BASE, undefined, "0"), /bad --score-n 0/);
	assert.throws(() => scoreCandidates(BASE, undefined, undefined, "hot"), /bad --score-temperature hot/);
	assert.throws(() => scoreCandidates(BASE, undefined, undefined, "-1"), /bad --score-temperature -1/);
	assert.deepEqual(scoreBy(undefined, BASE), { by: "model", ref: BASE });
	assert.deepEqual(scoreBy("model", BASE), { by: "model", ref: BASE });
	assert.deepEqual(scoreBy(`model:${OTHER}`, BASE), { by: "model", ref: OTHER });
	assert.deepEqual(scoreBy(`classifier:${LOGPROB}`, BASE), { by: "classifier", ref: LOGPROB });
	for (const bad of ["classifier", "judge:x/y", "model:nomodel", `classifier:${LOGPROB} x`])
		assert.throws(() => scoreBy(bad, BASE), /--score-by must be model, model:<provider\/id> or classifier/, bad);
});

test("off: without --model score/... nothing is registered, its flags included", () => {
	const f = fakePi();
	assert.equal(score(f.pi, ["node", "pi", "--model", BASE]), undefined);
	assert.equal(score(f.pi, ["node", "pi", "--model", `ensemble/${BASE}`]), undefined);
	assert.deepEqual(f.providers, []);
	assert.equal(f.pi.getFlag("score-by"), undefined, "a flag with a registered default stays unregistered");
	assert.equal(f.pi.getFlag("score-timeout"), undefined);
});

test("the samples answer the same transcript in parallel; the scorer's choice is the turn: that sample's message as its model returned it", async () => {
	const f = fakePi();
	const sc = score(f.pi, ARGV)!;
	await f.emit("session_start");
	f.scripts[`${BASE}@1`] = [
		{ text: "go left", calls: ["move_to"] },
		{ text: "go right", calls: ["move_to"], delay: 20 },
		{ thinking: "the drawer is shut", text: "open it", calls: ["open_drawer", "look"], tokens: 333 },
		{ calls: ["look"] },
		{ text: "done?", calls: ["finish"] },
	];
	const reply = '{"probabilities": {"1": 1, "2": 1, "3": 6, "4": 1, "5": 1}, "choice": 3, "reason": "it is shut"}';
	f.scripts.scorer = { text: reply, calls: [] };
	const m = await f.turn();
	assert.deepEqual(
		f.calls.map((c) => c.key),
		[...Array.from({ length: 5 }, () => `${BASE}@1`), "scorer"],
	);
	assert.equal(f.peak(), 5, "the five samples were in flight at once");
	assert.ok(
		f.calls.slice(1, 5).every((c) => c.messages === f.calls[0].messages),
		"every sample answers the same transcript",
	);
	assert.equal(f.calls[0].options.reasoning, "low", "stream options pass through");
	// The turn is the third sample's message as it came, thinking and both calls included, in its model's name; the
	// run is marked score from the module (../src/robot.ts), not from the message's provider.
	assert.equal(JSON.stringify(m.content), JSON.stringify(f.replies[2].content));
	assert.deepEqual(
		[m.role, m.api, m.provider, m.model, m.stopReason, m.timestamp],
		["assistant", "openai-completions", "selfhost", "muse-glimmer-30b", "toolUse", f.replies[2].timestamp],
	);
	assert.equal(plannerOf([m.provider]), "model");
	assert.equal(sc.planned(), true);
	// The scorer: at its own temperature, after the transcript, shown every sample's text and calls but no thinking.
	assert.equal(f.calls[5].options.temperature, undefined);
	assert.equal(f.calls[5].messages[1].content[0].text, "Solve the task.", "the transcript precedes the note");
	const note = f.note();
	assert.deepEqual(shownIn(note), ["1", "2", "3", "4", "5"]);
	for (const s of [
		"go left",
		"go right",
		"open it",
		'- open_drawer {"key"',
		"- finish",
		"None of their tool calls has run",
	])
		assert.ok(note.includes(s), `the note shows ${s}`);
	assert.ok(!note.includes("the drawer is shut"), "a candidate's thinking is not shown");
	// Cost: the five samples' and the scorer's, once, on the turn's message; tokens stay the chosen sample's.
	assert.equal(Number(m.usage.cost.total.toFixed(6)), 0.12);
	assert.equal(m.usage.totalTokens, 333);
	const [entry] = f.turns();
	assert.equal(entry.turn, 1);
	assert.equal(entry.chosen, 3);
	assert.equal(entry.cost_usd, 0.12);
	assert.deepEqual(
		entry.candidates.map((c: any) => [c.model, c.temperature, c.ok, c.text, c.tool_calls.map((t: any) => t.name)]),
		[
			[BASE, 1, true, "go left", ["move_to"]],
			[BASE, 1, true, "go right", ["move_to"]],
			[BASE, 1, true, "open it", ["open_drawer", "look"]],
			[BASE, 1, true, "", ["look"]],
			[BASE, 1, true, "done?", ["finish"]],
		],
	);
	assert.deepEqual(entry.scorer, {
		by: "model",
		model: BASE,
		api: "openai-completions",
		kind: "verbalised",
		ok: true,
		probabilities: { "1": 0.1, "2": 0.1, "3": 0.6, "4": 0.1, "5": 0.1 },
		choice: 3,
		reason: "it is shut",
		text: reply,
		cost_usd: 0.02,
		ms: entry.scorer.ms,
	});
	assert.deepEqual(sc.result().score_planner, {
		candidates: Array.from({ length: 5 }, () => `${BASE}@1`),
		by: `model:${BASE}`,
		kind: "verbalised",
		turns: 1,
		scored_turns: 1,
		candidate_calls: 5,
		candidate_failures: 0,
		scorer_failures: 0,
		scorer_retries: 0,
		cost_usd: 0.12,
	});
});

test("a tie goes to the lower number; the scorer's own choice is recorded beside it; a fenced reply is read", async () => {
	const f = fakePi({ "score-n": "3" });
	score(f.pi, ARGV);
	await f.emit("session_start");
	f.scripts.scorer = {
		text: '```json\n{"probabilities": {"1": 0.25, "2": 0.375, "3": 0.375,}, "choice": 3}\n```',
		calls: [],
	};
	const m = await f.turn();
	assert.equal(
		JSON.stringify(m.content),
		JSON.stringify(f.replies[1].content),
		"the second, the lower of the two tied",
	);
	const [entry] = f.turns();
	assert.deepEqual([entry.chosen, entry.scorer.choice], [2, 3]);
	assert.deepEqual(entry.scorer.probabilities, { "1": 0.25, "2": 0.375, "3": 0.375 });
});

test("a scorer reply that is not a score is asked for once more; refused again, the turn fails saying so, no candidate is taken, every call's cost is carried", async () => {
	const p = (o: Record<string, unknown>) => JSON.stringify(o);
	const cases: [string, RegExp][] = [
		["I like the second one.", /the reply is not one JSON object/],
		["[1, 2]", /the reply is not one JSON object/],
		[p({ probabilities: { "1": 0.5, "2": 0.5 }, choice: 1 }), /candidate 3 has no finite non-negative probability/],
		[p({ probabilities: { "1": -0.1, "2": 0.6, "3": 0.5 }, choice: 2 }), /candidate 1 has no finite non-negative/],
		[p({ probabilities: { "1": "0.2", "2": 0.6, "3": 0.2 }, choice: 2 }), /candidate 1 has no finite non-negative/],
		['{"probabilities": {"1": 1e400, "2": 0.6, "3": 0.2}, "choice": 1}', /candidate 1 has no finite non-negative/],
		[
			p({ probabilities: { "1": 0.2, "2": 0.6, "3": 0.2, "4": 0.1 }, choice: 2 }),
			/names 4, which is no candidate shown/,
		],
		[p({ probabilities: [0.2, 0.6, 0.2], choice: 2 }), /probabilities is not an object/],
		[p({ choice: 2 }), /probabilities is not an object/],
		[p({ probabilities: { "1": 0, "2": 0, "3": 0 }, choice: 1 }), /do not sum to a positive number/],
		[p({ probabilities: { "1": 0.2, "2": 0.6, "3": 0.2 } }), /names no choice/],
		[p({ probabilities: { "1": 0.2, "2": 0.6, "3": 0.2 }, choice: 4 }), /choice 4 is no candidate shown/],
		[
			p({ probabilities: { "1": 0.2, "2": 0.6, "3": 0.2 }, choice: 1 }),
			/choice 1 does not have the highest probability \(2 has\)/,
		],
	];
	const f = fakePi({ "score-n": "3" });
	const sc = score(f.pi, ARGV)!;
	await f.emit("session_start");
	for (const [i, [text, why]] of cases.entries()) {
		// The same reply both times.
		f.scripts.scorer = { text, calls: [] };
		const m = await f.turn();
		assert.equal(m.stopReason, "error", text);
		assert.match(m.errorMessage ?? "", new RegExp(`^score: the answer of the scorer ${BASE} was refused: `), text);
		assert.match(m.errorMessage ?? "", why, text);
		assert.deepEqual([m.provider, m.api, m.content], ["score", "score", []], text);
		assert.equal(f.calls.filter((c) => c.key === "scorer").length, 2 * (i + 1), `${text}: asked twice`);
		assert.equal(Number(m.usage.cost.total.toFixed(6)), 0.1, text);
		const entry = f.turns()[i];
		assert.equal(entry.chosen, null, text);
		assert.deepEqual([entry.scorer.ok, entry.scorer.text, entry.scorer.retried.text], [false, text, text], text);
		assert.match(entry.scorer.retried.error, why, text);
		assert.equal(entry.scorer.cost_usd, 0.04, text);
		assert.deepEqual([row(sc).scorer_failures, row(sc).scorer_retries], [i + 1, i + 1], text);
	}
	assert.equal(row(sc).scored_turns, 0);
});

test("a scorer whose call fails ends the turn with its error first, so pi's retry judges it", async () => {
	const f = fakePi({ "score-n": "3" });
	const sc = score(f.pi, ARGV)!;
	await f.emit("session_start");
	f.scripts.scorer = { error: "Request failed (503): down", cost: 0.01 };
	const m = await f.turn();
	assert.equal(m.stopReason, "error");
	assert.equal(m.errorMessage, `Request failed (503): down (score: the scorer ${BASE} failed)`);
	assert.ok(isRetryableAssistantError(m));
	assert.equal(m.provider, "score");
	assert.equal(Number(m.usage.cost.total.toFixed(6)), 0.07);
	const [entry] = f.turns();
	assert.deepEqual([entry.chosen, entry.scorer.ok, entry.scorer.error], [null, false, "Request failed (503): down"]);
	assert.deepEqual([row(sc).scorer_failures, row(sc).scorer_retries], [1, 0], "a failed call is not asked again here");
});

test("a failed candidate is left out of what the scorer sees, and a score naming it is refused; its reported cost still counts", async () => {
	const f = fakePi({ "score-n": "3" });
	const sc = score(f.pi, ARGV)!;
	await f.emit("session_start");
	f.scripts[`${BASE}@1`] = [{}, { error: "Request failed (503): down", cost: 0.05 }, {}];
	f.scripts.scorer = { text: '{"probabilities": {"1": 0.25, "3": 0.75}, "choice": 3}', calls: [] };
	const m = await f.turn();
	assert.equal(m.stopReason, "toolUse");
	assert.deepEqual(shownIn(f.note()), ["1", "3"]);
	assert.equal(JSON.stringify(m.content), JSON.stringify(f.replies[2].content));
	assert.equal(Number(m.usage.cost.total.toFixed(6)), 0.11);
	const [entry] = f.turns();
	assert.deepEqual(entry.candidates[1], {
		model: BASE,
		temperature: 1,
		ok: false,
		error: "Request failed (503): down",
		text: "",
		tool_calls: [],
		cost_usd: 0.05,
		tokens: 110,
		ms: entry.candidates[1].ms,
	});
	assert.deepEqual(entry.scorer.probabilities, { "1": 0.25, "3": 0.75 });
	assert.equal(row(sc).candidate_failures, 1);
	f.scripts[`${BASE}@1`] = [{}, { error: "Request failed (503): down" }, {}];
	f.scripts.scorer = { text: '{"probabilities": {"1": 0.2, "2": 0.6, "3": 0.2}, "choice": 2}', calls: [] };
	const again = await f.turn();
	assert.match(again.errorMessage ?? "", /probabilities names 2, which is no candidate shown \(1, 3\)/);
});

test("one candidate answering is the turn without a scorer; all failing ends the turn with the first one's error", async () => {
	const f = fakePi({ "score-n": "2" });
	const sc = score(f.pi, ARGV)!;
	await f.emit("session_start");
	f.scripts[`${BASE}@1`] = [{ error: "Request failed (503): down" }, { text: "only me", calls: ["move_to"] }];
	const m = await f.turn();
	assert.equal(JSON.stringify(m.content), JSON.stringify(f.replies[1].content));
	assert.deepEqual([m.api, m.provider, m.model], ["openai-completions", "selfhost", "muse-glimmer-30b"]);
	assert.ok(!f.calls.some((c) => c.key === "scorer"), "no scorer was asked");
	assert.deepEqual([f.turns()[0].chosen, f.turns()[0].scorer], [2, null]);
	f.scripts[`${BASE}@1`] = [
		{ error: "Request failed (503): down", cost: 0.01 },
		{ error: "Request failed (502): gateway" },
	];
	const failed = await f.turn();
	assert.equal(failed.stopReason, "error");
	assert.equal(failed.errorMessage, "Request failed (503): down (score: all 2 candidates failed)");
	assert.deepEqual([failed.provider, failed.usage.cost.total], ["score", 0.01]);
	assert.ok(!f.calls.some((c) => c.key === "scorer"));
	assert.deepEqual([f.turns()[1].chosen, f.turns()[1].scorer], [null, null]);
	assert.deepEqual([row(sc).turns, row(sc).scored_turns, row(sc).candidate_failures], [2, 0, 3]);
});

test("--score-when acting: a reply that only reads, or calls nothing, is the turn alone; one that acts or fails brings the others and the scorer", async () => {
	const f = fakePi({ "score-when": "acting" });
	const sc = score(f.pi, ARGV)!;
	await f.emit("session_start");
	const asked = async (first: Script) => {
		f.calls.length = 0;
		f.replies.length = 0;
		f.scripts[`${BASE}@1`] = [first];
		const m = await f.turn();
		return { m, keys: f.calls.map((c) => c.key), entry: f.turns().at(-1) };
	};
	for (const first of [{ calls: ["look", "get_object_pose"] }, { text: "the cup is left of the plate", calls: [] }]) {
		const { m, keys, entry } = await asked(first);
		assert.deepEqual(keys, [`${BASE}@1`], JSON.stringify(first));
		assert.equal(JSON.stringify(m.content), JSON.stringify(f.replies[0].content));
		assert.equal(m.provider, "selfhost");
		assert.deepEqual([entry.candidates.length, entry.scorer, entry.chosen], [1, null, 1]);
	}
	for (const first of [
		{ calls: ["look", "move_to"] },
		{ calls: ["finish"] },
		{ error: "Request failed (503): down" },
	]) {
		const { keys, entry } = await asked(first);
		assert.deepEqual(keys, [...Array.from({ length: 5 }, () => `${BASE}@1`), "scorer"], JSON.stringify(first));
		assert.equal(entry.candidates.length, 5);
		assert.ok(entry.scorer.ok);
	}
	assert.deepEqual([row(sc).turns, row(sc).scored_turns, row(sc).candidate_calls], [5, 3, 17]);
});

test("a classifier scores the candidates: one choice question whose options are the candidates; its argmax is the turn", async () => {
	const f = fakePi({ "score-by": `classifier:${LOGPROB}`, "score-n": "3" });
	const sc = score(f.pi, ARGV)!;
	await f.emit("session_start");
	f.scripts[`${BASE}@1`] = [{ text: "left", calls: ["move_to"] }, { text: "right", calls: ["move_to"] }, {}];
	f.classifyWith(() => choice({ "1": 0.25, "2": 0.5, "3": 0.25 }, "2", 0.75));
	const m = await f.turn();
	assert.equal(JSON.stringify(m.content), JSON.stringify(f.replies[1].content));
	assert.deepEqual([m.provider, m.api], ["selfhost", "openai-completions"]);
	assert.ok(!f.calls.some((c) => c.key === "scorer"), "no chat scorer");
	assert.equal(f.classified.length, 1);
	const [{ ref, context, options }] = f.classified;
	assert.equal(ref, LOGPROB);
	assert.equal(options.sessionId, SESSION);
	assert.deepEqual(Object.keys(context.questions), ["next_step"]);
	const q = context.questions.next_step;
	assert.equal(q.type, "choice");
	assert.deepEqual(Object.keys(q.criteria), ["1", "2", "3"]);
	assert.ok(q.criteria["2"].includes("right") && q.criteria["2"].includes("- move_to"));
	assert.ok(q.criteria["3"].includes("- act_3"));
	assert.deepEqual(context.state, {
		system_prompt: SYSTEM,
		conversation: [{ role: "user", text: "Solve the task." }],
	});
	assert.equal("images" in context, false);
	assert.equal(Number(m.usage.cost.total.toFixed(6)), 0.064, "three samples and the classifier");
	const [entry] = f.turns();
	assert.equal(entry.chosen, 2);
	assert.deepEqual(entry.scorer, {
		by: "classifier",
		model: LOGPROB,
		api: "llama-cpp-classify",
		kind: "logprob",
		ok: true,
		probabilities: { "1": 0.25, "2": 0.5, "3": 0.25 },
		choice: "2",
		confidence: 0.75,
		cost_usd: 0.004,
		ms: entry.scorer.ms,
	});
	assert.deepEqual(setup(sc), { by: `classifier:${LOGPROB}`, kind: "logprob" });
	// Its probabilities decide, ties to the lower number, whatever it named; they are normalised.
	f.classifyWith(() => choice({ "1": 1, "2": 3, "3": 3 }, "3"));
	const tied = await f.turn();
	assert.equal(JSON.stringify(tied.content), JSON.stringify(f.replies[4].content), "the second of the second turn");
	assert.deepEqual(f.turns()[1].scorer.probabilities, { "1": 1 / 7, "2": 3 / 7, "3": 3 / 7 });
	assert.deepEqual([f.turns()[1].chosen, f.turns()[1].scorer.choice], [2, "3"]);
});

test("a classifier's kind follows its API: logprob for llama.cpp, decision for the hosted choice APIs, classifier otherwise", async () => {
	for (const [ref, kind] of [
		[LOGPROB, "logprob"],
		[DECISION, "decision"],
		[DECISIONS, "decision"],
		[CLOUDFLARE, "decision"],
		[PI_DECISION, "decision"],
		[ANOTHER, "classifier"],
	]) {
		const f = fakePi({ "score-by": `classifier:${ref}`, "score-n": "2" });
		const sc = score(f.pi, ARGV)!;
		assert.equal(setup(sc).kind, null, "unknown before a session");
		await f.emit("session_start");
		assert.equal(setup(sc).kind, kind, ref);
		await f.turn();
		assert.equal(f.turns()[0].scorer.kind, kind, ref);
	}
});

test("a classifier that fails fails the turn with its error; an answer that is no score over the candidates is refused", async () => {
	const f = fakePi({ "score-by": `classifier:${LOGPROB}`, "score-n": "3" });
	const sc = score(f.pi, ARGV)!;
	await f.emit("session_start");
	f.classifyWith(() => ({ answers: {}, stopReason: "error", errorMessage: "llama-server: Request failed (503)" }));
	const m = await f.turn();
	assert.equal(m.errorMessage, `llama-server: Request failed (503) (score: the scorer ${LOGPROB} failed)`);
	assert.equal(Number(m.usage.cost.total.toFixed(6)), 0.064);
	for (const [answer, why] of [
		[choice({ "1": 0.5, "2": 0.5 }, "1"), /candidate 3 has no finite non-negative probability/],
		[{ answers: { next_step: { type: "bool", probability: 0.9 } } }, /gave no choice answer to next_step/],
		[{ answers: {} }, /gave no choice answer to next_step/],
	] as const) {
		f.classifyWith(() => answer as Record<string, unknown>);
		const refused = await f.turn();
		assert.equal(refused.stopReason, "error");
		assert.match(refused.errorMessage ?? "", new RegExp(`^score: the answer of the scorer ${LOGPROB} was refused: `));
		assert.match(refused.errorMessage ?? "", why);
		assert.deepEqual(refused.content, []);
	}
	assert.equal(row(sc).scorer_failures, 4);
	assert.equal(row(sc).scorer_retries, 0, "a classifier is not asked again");
	// A classifier the registry does not know is a configuration error, before any call.
	const g = fakePi({ "score-by": "classifier:acme/unknown" });
	score(g.pi, ARGV);
	await g.emit("session_start");
	const unknown = await g.turn();
	assert.equal(unknown.errorMessage, "score: unknown classifier acme/unknown");
	assert.deepEqual([g.calls.length, g.turns().length], [0, 0]);
});

/** A later turn's transcript: the task, a turn that looked, and its result with an image. */
const LATER = [
	{ role: "system", content: SYSTEM, toolsAdded: [LOOK], timestamp: 1 },
	{ role: "user", content: [{ type: "text", text: "Solve the task." }], timestamp: 1 },
	{
		role: "assistant",
		content: [{ type: "toolCall", id: "c1", name: "look", arguments: {} }],
		api: "openai-completions",
		provider: "selfhost",
		model: "muse-glimmer-30b",
		usage: {},
		stopReason: "toolUse",
		timestamp: 2,
	},
	{
		role: "toolResult",
		toolCallId: "c1",
		toolName: "look",
		content: [{ type: "text", text: "the drawer is closed" }, IMAGE],
		isError: false,
		timestamp: 3,
	},
];

test("--score-context latest: the scorer sees the system prompt and the latest observation; images only when its model takes them", async () => {
	const f = fakePi({ "score-context": "latest", "score-n": "2" });
	score(f.pi, ARGV);
	await f.emit("session_start");
	assert.equal((await f.turn(undefined, "low", LATER)).stopReason, "toolUse");
	assert.equal(f.calls[0].messages, LATER, "the candidates answer the whole transcript");
	const [system, user, ...more] = f.calls[2].messages;
	assert.deepEqual(more, [], "one system and one user message");
	assert.deepEqual(system, { role: "system", content: SYSTEM, timestamp: 1 }, "the prompt without the tools");
	assert.equal(user.role, "user");
	assert.deepEqual(
		user.content.slice(0, 3).map((b: any) => b.text),
		["[result of look]", "the drawer is closed", "(image omitted: the scorer takes no images)"],
	);
	assert.ok(!user.content.some((b: any) => b.type === "image"), "a text-only scorer gets no image");
	assert.ok(user.content.at(-1).text.startsWith("[score] 2 candidate next steps"));
	assert.ok(!JSON.stringify(f.calls[2].messages).includes("Solve the task."), "nothing before the latest turn");
	// A scorer that takes images gets the observation's image.
	const g = fakePi({ "score-context": "latest", "score-n": "2", "score-by": `model:${VISION}` });
	score(g.pi, ARGV);
	await g.emit("session_start");
	await g.turn(undefined, "low", LATER);
	assert.deepEqual(
		g.calls[2].messages[1].content.filter((b: any) => b.type === "image"),
		[IMAGE],
	);
	// On the first turn the latest observation is the task itself.
	await g.turn();
	assert.ok(JSON.stringify(g.calls[5].messages).includes("Solve the task."));
});

/** LATER with a picture in the task too: an image before the latest observation. */
const EARLY = { type: "image", data: "ZWFybHk=", mimeType: "image/png" };
const PICTURED = [
	LATER[0],
	{ role: "user", content: [{ type: "text", text: "Solve the task." }, EARLY], timestamp: 1 },
	...LATER.slice(2),
];

test("a classifier gets the transcript's images only when it takes images; with latest, only the latest observation's", async () => {
	const run = async (ref: string, context = "transcript") => {
		const f = fakePi({ "score-by": `classifier:${ref}`, "score-n": "2", "score-context": context });
		score(f.pi, ARGV);
		await f.emit("session_start");
		assert.equal((await f.turn(undefined, "low", PICTURED)).stopReason, "toolUse");
		return f.classified[0].context;
	};
	const withImages = await run(DECISION);
	assert.deepEqual(withImages.images, [EARLY, IMAGE]);
	assert.deepEqual(withImages.state.conversation, [
		{ role: "user", text: "Solve the task.\n[image]" },
		{ role: "assistant", text: "", tool_calls: [{ name: "look", arguments: {} }] },
		{ role: "tool", tool: "look", text: "the drawer is closed\n[image]" },
	]);
	const textOnly = await run(LOGPROB);
	assert.equal("images" in textOnly, false);
	const latest = await run(DECISION, "latest");
	assert.deepEqual(latest.state, {
		system_prompt: SYSTEM,
		observation: [{ role: "tool", tool: "look", text: "the drawer is closed\n[image]" }],
	});
	assert.deepEqual(latest.images, [IMAGE], "the task's picture is not the latest observation");
});

test("an abort ends the turn as aborted, and a scorer the abort stopped is no scorer failure", async () => {
	const f = fakePi({ "score-n": "3" });
	const sc = score(f.pi, ARGV)!;
	await f.emit("session_start");
	f.scripts[`${BASE}@1`] = "hang";
	const ac = new AbortController();
	setTimeout(() => ac.abort(), 10);
	const m = await f.turn(ac.signal);
	assert.equal(m.stopReason, "aborted");
	assert.ok(f.calls.every((c) => c.options.signal.aborted));
	assert.ok(!f.calls.some((c) => c.key === "scorer"));
	delete f.scripts[`${BASE}@1`];
	f.scripts.scorer = "hang";
	const bc = new AbortController();
	setTimeout(() => bc.abort(), 30);
	const n = await f.turn(bc.signal);
	assert.equal(n.stopReason, "aborted");
	assert.equal(n.provider, "score");
	assert.equal(row(sc).scorer_failures, 0);
	assert.equal(f.turns().length, 2);
});

test("a model that plays the session's own episode, or a score/ model, is neither a candidate nor the scorer: refused before any call, a score/ one at the model check as well as at a turn", async () => {
	// The refusal of a score/ model; its two cases below expect it from the model check as well.
	const refusal = `score: score/${BASE} is a sample-and-score planner, so it can be neither a candidate nor the scorer nor the base model`;
	const cases: [string[], Record<string, unknown>, RegExp, string?][] = [
		[["--model", "score/flash/x"], {}, /a flash model plays the session's own episode/],
		[["--model", `score/${BASE}`], { "score-models": `${OTHER},replay/x` }, /a replay model plays/],
		[["--model", `score/${BASE}`], { "score-by": "model:finetuned/local" }, /a finetuned model plays/],
		[["--model", "score/motormind/x"], { "score-models": `${OTHER},${BASE}` }, /a motormind model plays/],
		[
			["--model", `score/${BASE}`, "--fallback-model", "humanclaw-psv/x"],
			{ "score-models": `fallback/${OTHER},${BASE}` },
			/a humanclaw-psv model plays/,
		],
		[
			["--model", `score/${BASE}`],
			{ "score-models": `score/${BASE},${BASE}` },
			/score\/selfhost\/muse-glimmer-30b is a sample-and-score planner/,
			refusal,
		],
		[["--model", `score/${BASE}`], { "score-by": `model:score/${BASE}` }, /is a sample-and-score planner/, refusal],
	];
	for (const [args, flags, why, checkDetail] of cases) {
		// The stub's registry resolves a score/ model to this planner's own, as pi's does. With no candidate timeout, a
		// turn that asked it again leaves no timer to keep the file running.
		const f = fakePi({ ...flags, "score-timeout": "0" });
		const sc = score(f.pi, ["node", "pi", ...args])!;
		await f.emit("session_start");
		if (checkDetail !== undefined) {
			// The dashboard's model check is no turn: only the base would answer it, and the score/ model is a candidate
			// or the scorer. It is refused all the same, before the base is asked, as a check that passed would hide a
			// configuration no turn can run with.
			const checked = await check(f);
			assert.deepEqual([checked.ok, checked.detail], [false, checkDetail], why.source);
		}
		// The session's own turn; one that asked this planner again would run on until this signal ends it.
		const ac = new AbortController();
		const stop = setTimeout(() => ac.abort(), 2_000);
		const m = await within(5_000, f.turn(ac.signal), why.source);
		clearTimeout(stop);
		assert.equal(m.stopReason, "error", why.source);
		assert.match(m.errorMessage ?? "", why);
		assert.match(m.errorMessage ?? "", /neither a candidate nor the scorer/);
		assert.equal(m.provider, "score");
		assert.deepEqual([f.calls.length, f.turns().length, row(sc).turns], [0, 0, 0], why.source);
	}
	// The scorer by default is the base: a base that plays turns is refused even with other candidates.
	const g = fakePi({ "score-models": `${OTHER},${BASE}` });
	score(g.pi, ["node", "pi", "--model", "score/replay/x"]);
	await g.emit("session_start");
	assert.match((await g.turn()).errorMessage ?? "", /a replay model plays/);
});

test("a fallback delegate whose backup is the score planner's own model is refused too, as the scorer or as the base alone: a turn and the model check each end at once with the refusal, before any delegate is asked or any entry written", async () => {
	// The stub's registry resolves the backup to this planner's own model, as pi's does: a request that failed over to
	// it would come back here.
	const self = `score/fallback/${OTHER}`;
	const argv = ["node", "pi", "--model", self, "--fallback-model", self];
	// The primary fails, and one failure fails over: a request that reached the fallback planner would go on to its
	// backup, this planner. Plain candidates and the base as the scorer keep such a turn to one chain, which asks the
	// scorer only once its candidates have answered: the base sampled would fan out twice at each round, at once,
	// until the heap ran out.
	const f = fakePi({
		"score-models": `${BASE},${BIG}`,
		"score-timeout": "0",
		"fallback-after": "1",
		"fallback-timeout": "0",
	});
	// The primary as the model check's answer, and as the scorer (the stub's key for a call that ends with the note).
	f.scripts[OTHER] = { error: "503 Service Unavailable" };
	f.scripts.scorer = { error: "503 Service Unavailable" };
	fallback(f.pi, argv);
	const sc = score(f.pi, argv)!;
	await f.emit("session_start");
	const why = `score: fallback/${OTHER} would ask ${self}, a sample-and-score planner, so it can be neither a candidate nor the scorer nor the base model`;
	// The session's own turn; one that asked this planner again would run on until this signal ends it.
	const ac = new AbortController();
	const stop = setTimeout(() => ac.abort(), 2_000);
	const m = await within(5_000, f.turn(ac.signal), "the turn");
	clearTimeout(stop);
	assert.deepEqual([m.stopReason, m.provider, m.errorMessage], ["error", "score", why]);
	// The dashboard's model check, which the base, the fallback planner's model, would answer: refused, where it would
	// go round the primary and the backup until its deadline.
	const checked = await check(f);
	assert.deepEqual([checked.ok, checked.detail], [false, why]);
	assert.deepEqual(f.calls, [], "no delegate was asked");
	assert.deepEqual(f.entries, [], "no planner_score or planner_fallback entry was written");
	assert.deepEqual([row(sc).turns, row(sc).candidate_calls], [0, 0]);
	// With candidates and a scorer of their own a turn asks no such model, but the base still answers the requests
	// that are no turn (pi's compaction, a side call such as --verify's): the first turn is refused as well, so the run
	// stops at its start rather than at the first of those.
	const g = fakePi({ "score-models": `${OTHER},${BASE}`, "score-by": `model:${OTHER}` });
	fallback(g.pi, argv);
	const gs = score(g.pi, argv)!;
	await g.emit("session_start");
	const first = await within(5_000, g.turn(), "the turn");
	assert.deepEqual([first.stopReason, first.provider, first.errorMessage], ["error", "score", why]);
	const late = await check(g);
	assert.deepEqual([late.ok, late.detail], [false, why]);
	assert.deepEqual(g.calls, [], "no delegate was asked");
	assert.deepEqual(g.entries, [], "no planner_score entry was written");
	assert.deepEqual([row(gs).turns, row(gs).candidate_calls], [0, 0]);
});

test("--score-timeout: a candidate that runs too long fails alone; the others are scored", async () => {
	const f = fakePi({ "score-timeout": "0.05", "score-n": "3" });
	const sc = score(f.pi, ARGV)!;
	await f.emit("session_start");
	f.scripts[`${BASE}@1`] = [{}, "hang", {}];
	const m = await f.turn();
	assert.equal(m.stopReason, "toolUse");
	assert.ok(f.calls[1].options.signal.aborted, "the hung request was aborted");
	assert.equal(f.turns()[0].candidates[1].error, "timed out after 0.05 s");
	assert.deepEqual(shownIn(f.note()), ["1", "3"]);
	assert.equal(row(sc).candidate_failures, 1);
});

test("a sampling temperature a delegate would drop is refused; its own temperature is fine", async () => {
	const f = fakePi({ "score-models": CLAUDE, "score-n": "2", "score-temperature": "0.5" });
	score(f.pi, ARGV);
	await f.emit("session_start");
	const m = await f.turn(undefined, "low");
	assert.match(
		m.errorMessage ?? "",
		/anthropic\/claude-x would silently ignore its sampling temperature .*thinking low/,
	);
	assert.equal(f.calls.length, 0);
	const g = fakePi({ "score-models": CLAUDE, "score-n": "2" });
	score(g.pi, ARGV);
	await g.emit("session_start");
	assert.equal((await g.turn()).stopReason, "toolUse");
	assert.deepEqual(
		g.calls.map((c) => c.key),
		[CLAUDE, CLAUDE, "scorer"],
	);
});

test("session start sizes the session's model to the smallest of the base, the candidates, and a chat scorer shown the transcript", async () => {
	const cases: [string, Record<string, string>, number[]][] = [
		[OTHER, { "score-models": `${BIG},${BASE}`, "score-context": "latest" }, [65_536, 16_384]],
		// A chat scorer shown the transcript counts; shown the latest context, which is short, it does not.
		[OTHER, { "score-models": `${OTHER},${BIG}`, "score-by": `model:${SMALL}` }, [32_768, 8_192]],
		[
			OTHER,
			{ "score-models": `${OTHER},${BIG}`, "score-by": `model:${SMALL}`, "score-context": "latest" },
			[400_000, 128_000],
		],
		// The base answers the requests that are no turn, pi's compaction among them, so a small base counts while it is
		// neither a candidate nor a scorer shown the transcript.
		[SMALL, { "score-models": `${OTHER},${BIG}`, "score-context": "latest" }, [32_768, 8_192]],
	];
	for (const [base, flags, want] of cases) {
		const f = fakePi(flags);
		f.ctx.model.contextWindow = 1_000_000;
		score(f.pi, ["node", "pi", "--model", `score/${base}`]);
		await f.emit("session_start");
		assert.deepEqual([f.ctx.model.contextWindow, f.ctx.model.maxTokens], want, `${base} ${JSON.stringify(flags)}`);
	}
});

test("--model score/fallback/<primary>: the session is sized to the smaller of the primary and the backup, as a fallback/ session is, and so is an ensemble's through it", async () => {
	// The fallback model's own limits (128,000 / 16,384) are placeholders: a session sized to them would let pi send the
	// backup a transcript that its 32k window cannot hold.
	const argv = (planner: string) => ["node", "pi", "--model", `${planner}/fallback/${BIG}`, "--fallback-model", SMALL];
	const f = fakePi();
	fallback(f.pi, argv("score"));
	score(f.pi, argv("score"));
	f.ctx.model.contextWindow = 1_000_000;
	await f.emit("session_start");
	assert.deepEqual([f.ctx.model.contextWindow, f.ctx.model.maxTokens], [32_768, 8_192]);
	// ../src/planner/fan-out.ts limitsOf sizes the ensemble's session too.
	const g = fakePi();
	fallback(g.pi, argv("ensemble"));
	ensemble(g.pi, argv("ensemble"));
	g.ctx.model = { provider: "ensemble", id: `fallback/${BIG}`, contextWindow: 1_000_000, maxTokens: 16_384 };
	await g.emit("session_start");
	assert.deepEqual([g.ctx.model.contextWindow, g.ctx.model.maxTokens], [32_768, 8_192]);
});

test("--max-api-concurrency: the turn's own slot plus the free ones; n = 1 runs the samples one after another", async () => {
	for (const [n, want] of [
		[1, 1],
		[2, 2],
	] as const) {
		const f = fakePi();
		score(f.pi, ARGV);
		const dir = mkdtempSync(join(tmpdir(), "score-gate-"));
		// The gate holds slot-0 for the turn (api-gate's `context` hook).
		writeFileSync(join(dir, "slot-0"), String(process.pid));
		f.pi.events.emit(API_GATE_EVENT, { dir, n });
		await f.emit("session_start");
		assert.equal((await f.turn()).stopReason, "toolUse");
		assert.equal(f.peak(), want, `n=${n}`);
		assert.equal(f.calls.length, 6);
	}
});

const toy = () => ({
	name: "toy",
	task: [],
	keepImages: 1,
	start: async () => ["finish"],
	result: () => ({}),
	finish: {
		description: "finish",
		parameters: Type.Object({ status: Type.String(), summary: Type.String() }),
		result: (p: any) => ({ content: [{ type: "text" as const, text: p.status }], details: p }),
	},
});

/** A toy robot's session with `argv` on the command line: `play` runs its turns; the robot_result row it records. */
async function episode(
	f: ReturnType<typeof fakePi>,
	play: () => Promise<unknown>,
	result: () => Record<string, unknown> = () => ({}),
	argv = ARGV,
) {
	const saved = process.argv;
	process.argv = [...argv];
	try {
		defineRobot(f.pi, { ...toy(), result });
		await f.emit("session_start");
		await f.emit("agent_start");
		await play();
		await f.tools.get("finish").execute("1", { status: "success", summary: "ok" });
		await f.emit("agent_end");
	} finally {
		process.argv = saved;
	}
	const [entry] = f.entries.filter((e) => e.type === RESULT_ENTRY).map((e) => e.data);
	return entry;
}

test("defineRobot mounts it from argv: the row carries score_planner, the planner is score, the modules name loop/search:sample_and_score, planner_models the models that answered", async (t) => {
	const f = fakePi({ "max-cost": "10", "score-models": `${OTHER},${BASE}` });
	const result = await episode(f, async () => {
		assert.equal(f.providers.length, 1);
		// The scorer picks the first candidate, then the second.
		await f.turn();
		f.scripts.scorer = { text: '{"probabilities": {"1": 0.25, "2": 0.75}, "choice": 2}', calls: [] };
		await f.turn();
	});
	assert.equal(result.planner, "score");
	assert.ok(result.modules.includes("loop/search:sample_and_score"), String(result.modules));
	assert.deepEqual(result.context_version.planner_models, [OTHER, BASE]);
	// The episode index (mem/episodes) and the planner export keep a score run as a model's.
	assert.ok((MODEL_PLANNERS as readonly string[]).includes(result.planner));
	// Two candidates and the scorer, twice, 0.02 each.
	assert.equal(result.cost_usd, 0.12);
	assert.deepEqual(
		[result.score_planner.turns, result.score_planner.scored_turns, result.score_planner.cost_usd],
		[2, 2, 0.12],
	);
	assert.equal("score" in result, false, "score is the robot's own field");
	// Without a robot, the extension's default export mounts it from argv the same way.
	const argv = process.argv;
	process.argv = [...ARGV];
	t.after(() => {
		process.argv = argv;
	});
	const g = fakePi();
	scoreExtension(g.pi);
	assert.deepEqual(
		g.providers.map((p) => p.id),
		["score"],
	);
});

test("off: defineRobot without score/... registers no provider and no score_planner field", async () => {
	const f = fakePi();
	const result = await episode(
		f,
		async () => assert.deepEqual(f.providers, []),
		() => ({}),
		["node", "pi", "--model", BASE],
	);
	assert.equal("score_planner" in result, false);
	assert.equal("planner_result_clash" in result, false);
});

test("the planner's block never replaces the robot's own field: RoboDojo's score stays, beside score_planner; a field of the planner's name is kept and the planner's block goes to planner_result_clash", async () => {
	// RoboDojo's result: `score` is its evaluator's partial credit, which its eval averages.
	const f = fakePi({ "score-n": "2" });
	const dojo = await episode(
		f,
		() => f.turn(),
		() => ({ score: 0.4 }),
	);
	assert.equal(dojo.score, 0.4);
	assert.deepEqual([dojo.score_planner.turns, dojo.score_planner.candidates], [1, [`${BASE}@1`, `${BASE}@1`]]);
	assert.equal("planner_result_clash" in dojo, false);
	const g = fakePi({ "score-n": "2" });
	const clash = await episode(
		g,
		() => g.turn(),
		() => ({ score_planner: "the robot's" }),
	);
	assert.equal(clash.score_planner, "the robot's");
	assert.equal(clash.planner_result_clash.score_planner.turns, 1);
	assert.deepEqual(plannerFields({ a: 1 }, [{ a: 2, b: 3 }, undefined, { c: 4 }]), {
		fields: { b: 3, c: 4 },
		clash: { a: 2 },
	});
	assert.deepEqual(plannerFields({}, [{ b: 3 }]), { fields: { b: 3 } });
});

test("a run whose turns were never scored still records planner score and the module", async () => {
	const f = fakePi({ "score-when": "acting" });
	const result = await episode(f, async () => {
		f.scripts[`${BASE}@1`] = { calls: ["look"] };
		await f.turn();
	});
	assert.deepEqual([result.score_planner.turns, result.score_planner.scored_turns], [1, 0]);
	assert.equal(result.planner, "score");
	assert.ok(result.modules.includes("loop/search:sample_and_score"));
});

test("a request that is not the session's own turn is the base model's, asked once as it came: no samples, no entry, no count", async () => {
	const f = fakePi();
	const sc = score(f.pi, ARGV)!;
	await f.emit("session_start");
	// The dashboard's model check and /robot-check (../src/infra/check.ts): no session id, one output token.
	f.scripts[BASE] = { text: "OK", calls: [] };
	const provider = f.providers.find((p) => p.id === "score");
	const checked = await llmCheck({ streamSimple: provider.streamSimple } as any, provider.getModels()[0], 5_000);
	assert.equal(checked.ok, true, checked.detail);
	assert.match(checked.detail, /\("OK"\)$/);
	assert.deepEqual(
		f.calls.map((c) => c.key),
		[BASE],
	);
	assert.equal(f.calls[0].options.maxTokens, 1);
	assert.ok(f.calls[0].options.signal, "the check's deadline reaches the base");
	// pi's compaction: the session's id, marked not to be cached; the caller's own temperature and length.
	const options = { sessionId: SESSION, cacheRetention: "none", temperature: 0.2, maxTokens: 900, reasoning: "high" };
	const summary = await f.request(options);
	assert.deepEqual(
		f.calls.map((c) => c.key),
		[BASE, `${BASE}@0.2`],
	);
	const { signal: _signal, ...passed } = f.calls[1].options;
	assert.deepEqual(passed, options, "the caller's options as they came");
	assert.deepEqual(
		[summary.api, summary.provider, summary.model],
		["openai-completions", "selfhost", "muse-glimmer-30b"],
	);
	assert.equal(JSON.stringify(summary.content), JSON.stringify(f.replies[1].content));
	// Another session's request, and one with no options at all.
	await f.request({ sessionId: "session-2" });
	await f.request(undefined);
	assert.equal(f.calls.length, 4);
	// A base that fails, or the caller's abort, ends the request: nothing else is asked in its place.
	f.scripts[BASE] = { error: "Request failed (503): down" };
	const failed = await f.request({});
	assert.deepEqual(
		[failed.stopReason, failed.errorMessage, failed.provider],
		["error", "Request failed (503): down", "selfhost"],
	);
	f.scripts[BASE] = "hang";
	const ac = new AbortController();
	setTimeout(() => ac.abort(), 10);
	assert.equal((await f.request({ signal: ac.signal })).stopReason, "aborted");
	assert.equal(f.calls.length, 6);
	// None of it was a turn.
	assert.deepEqual(f.turns(), []);
	assert.deepEqual([row(sc).turns, row(sc).candidate_calls, row(sc).cost_usd], [0, 0, 0]);
	assert.equal(sc.planned(), false);
	// The session's own turn is still sampled and scored.
	await f.turn();
	assert.deepEqual(
		f.calls.slice(6).map((c) => c.key),
		[...Array.from({ length: 5 }, () => `${BASE}@1`), "scorer"],
	);
	assert.equal(f.turns().length, 1);
});

test("the turn's message is the chosen candidate's: pi-ai sends its thinking and signatures back to that model on the next turn, and to no other", async () => {
	const f = fakePi({ "score-models": `${OTHER},${BASE}` });
	score(f.pi, ARGV);
	await f.emit("session_start");
	f.scripts[OTHER] = [
		{
			thinking: "the cup is behind the box",
			text: "go round it",
			calls: ["move_to"],
			signature: "tsig",
			responseModel: "gpt-6-astra-1217",
		},
		{},
	];
	const m = await f.turn();
	assert.equal(f.turns()[0].chosen, 1, "the scorer's default choice, the first");
	assert.deepEqual(
		[m.api, m.provider, m.model, m.responseModel],
		["openai-completions", "relay", "gpt-6-astra", "gpt-6-astra-1217"],
	);
	const call = m.content.find((c) => c.type === "toolCall")!;
	assert.equal(call.thoughtSignature, "tsig");
	// Its tokens are its own; its cost is the turn's (two candidates and the scorer).
	assert.deepEqual([m.usage.totalTokens, Number(m.usage.cost.total.toFixed(6))], [110, 0.06]);
	const next = [
		...f.FIRST,
		m,
		{
			role: "toolResult",
			toolCallId: call.id,
			toolName: "move_to",
			content: [{ type: "text", text: "moved" }],
			isError: false,
			timestamp: 3,
		},
	];
	assert.equal((await f.turn(undefined, "low", next)).stopReason, "toolUse");
	/** The turn as pi-ai's adapter for `ref` sends it on the second turn. */
	const sent = (ref: string) => {
		const asked = f.calls.slice(3).find((c) => c.key === ref)!;
		return transformMessages(asked.messages, model(ref)).find((x) => x.role === "assistant") as AssistantMessage;
	};
	assert.deepEqual(sent(OTHER).content, m.content, "the thinking, its signature and the call's signature");
	assert.deepEqual(
		sent(BASE).content.map((c) => c.type),
		["text", "toolCall"],
	);
	assert.equal("thoughtSignature" in sent(BASE).content[1], false);
});

test("--model score/fallback/<primary> samples and scores through the fallback provider", async () => {
	const argv = ["node", "pi", "--model", `score/fallback/${OTHER}`, "--fallback-model", BASE];
	const f = fakePi({ "score-n": "2" });
	const fb = fallback(f.pi, argv)!;
	score(f.pi, argv);
	await f.emit("session_start");
	const m = await f.turn();
	assert.equal(m.stopReason, "toolUse");
	assert.deepEqual(
		f.calls.map((c) => c.key),
		[`${OTHER}@1`, `${OTHER}@1`, "scorer"],
	);
	assert.deepEqual([m.provider, m.model], ["relay", "gpt-6-astra"]);
	assert.deepEqual(fb.result(), { planner_models: { primary: 3, fallback: 0 } });
	// A scorer through fallback/ is asked of a delegate chosen per turn: no tool choice goes with its request.
	assert.equal(f.calls.find((c) => c.key === "scorer")?.options.toolChoice, undefined);
});

test("a refused chat scorer answer is asked for once more, the reason after the note; the second answer scores the turn", async () => {
	const f = fakePi({ "score-n": "3" });
	const sc = score(f.pi, ARGV)!;
	await f.emit("session_start");
	const good = '{"probabilities": {"1": 0.2, "2": 0.6, "3": 0.2}, "choice": 2}';
	f.scripts.scorer = [
		{ text: "The second one.", calls: [] },
		{ text: good, calls: [] },
	];
	const m = await f.turn();
	assert.equal(m.stopReason, "toolUse");
	assert.equal(JSON.stringify(m.content), JSON.stringify(f.replies[1].content));
	const [first, again] = f.calls.filter((c) => c.key === "scorer");
	// The same request, but for the reason after the note.
	assert.deepEqual(again.messages.slice(0, -1), first.messages.slice(0, -1));
	const options = ({ signal: _signal, ...o }: any) => o;
	assert.deepEqual(options(again.options), options(first.options));
	const [note, ...added] = again.messages.at(-1).content;
	assert.deepEqual(note, first.messages.at(-1).content[0]);
	assert.equal(added.length, 1);
	assert.match(
		added[0].text,
		/^\[score\] Your earlier answer was refused: the reply is not one JSON object.*It was: "The second one\."\. Reply again with the one JSON object asked for above and nothing else\.$/,
	);
	const [entry] = f.turns();
	assert.deepEqual(
		[entry.chosen, entry.scorer.ok, entry.scorer.text, entry.scorer.retried.text, entry.scorer.cost_usd],
		[2, true, good, "The second one.", 0.04],
	);
	assert.match(entry.scorer.retried.error, /the reply is not one JSON object/);
	// Three samples and two scorer calls.
	assert.equal(Number(m.usage.cost.total.toFixed(6)), 0.1);
	assert.deepEqual([row(sc).scored_turns, row(sc).scorer_retries, row(sc).scorer_failures], [1, 1, 0]);
});

test("the chat scorer shown the transcript gets its tool definitions, and the tool choice none where its API takes one; shown the latest context, no tool", async () => {
	const SAW = { ...LOOK, name: "saw" };
	const messages = [
		LATER[0],
		LATER[1],
		{
			role: "system",
			content: "A saw is mounted.",
			toolsAdded: [SAW],
			toolsRemoved: [{ name: "look" }],
			timestamp: 1,
		},
		...LATER.slice(2),
	];
	const cases: [string, string, string | undefined][] = [
		["transcript", BASE, "none"],
		["transcript", GPT, "none"],
		["transcript", CLAUDE, "none"],
		// pi-ai's Bedrock adapter drops the tools for the choice none, and the Converse API has no such choice.
		["transcript", BEDROCK, undefined],
		["latest", BASE, undefined],
		["latest", CLAUDE, undefined],
	];
	for (const [context, by, choice] of cases) {
		const f = fakePi({ "score-n": "2", "score-context": context, "score-by": `model:${by}` });
		score(f.pi, ARGV);
		await f.emit("session_start");
		assert.equal((await f.turn(undefined, "low", messages)).stopReason, "toolUse", context);
		assert.equal(f.calls[0].messages, messages, "the candidates answer the transcript, its tools included");
		const [scorer] = f.calls.filter((c) => c.key === "scorer");
		assert.equal(scorer.options.toolChoice, choice, `${context}, ${by}`);
		if (context === "transcript")
			assert.deepEqual(
				scorer.messages.slice(0, -1),
				messages,
				"the transcript as it is, its tool definitions included",
			);
		else
			assert.ok(
				scorer.messages.every((x: any) => !("toolsAdded" in x) && !("toolsRemoved" in x)),
				`${context}: no tool definitions`,
			);
	}
	// A transcript that declares no tool gets no choice: an API that takes one refuses a choice among no tools.
	const f = fakePi({ "score-n": "2" });
	score(f.pi, ARGV);
	await f.emit("session_start");
	const bare = messages.map(({ toolsAdded: _a, toolsRemoved: _r, ...x }: any) => x);
	assert.equal((await f.turn(undefined, "low", bare)).stopReason, "toolUse");
	assert.equal(f.calls.find((c) => c.key === "scorer")?.options.toolChoice, undefined);
});

test("the scorer's request as pi-ai's Anthropic and Bedrock adapters build it after a tool turn: with the transcript, the session's tools (and on Anthropic the choice none); with the latest context, no tool", async () => {
	/** The request the scorer's adapter builds on a turn after LATER's tool turn, caught before anything is sent. */
	const sent = async (scorer: string, context: string) => {
		const f = fakePi({ "score-n": "2", "score-by": `model:${scorer}`, "score-context": context });
		const registry = f.ctx.modelRegistry;
		const scripted = registry.streamSimple;
		let payload: any;
		registry.streamSimple = (m: Model<any>, c: { messages: any[] }, options: any) => {
			if (`${m.provider}/${m.id}` !== scorer) return scripted.call(registry, m, c, options);
			const adapter: any = m.api === "anthropic-messages" ? streamAnthropic : streamBedrock;
			// A stub key, a closed local port, and a payload hook that throws before the adapter sends anything.
			return adapter({ ...m, baseUrl: "http://127.0.0.1:9" }, normalizeContext(c as any), {
				...options,
				apiKey: "stub-key",
				env: { AWS_REGION: "us-east-1" },
				onPayload: (p: unknown) => {
					payload = p;
					throw new Error("payload captured");
				},
			});
		};
		score(f.pi, ARGV);
		await f.emit("session_start");
		assert.match((await f.turn(undefined, "low", LATER)).errorMessage ?? "", /payload captured/, scorer);
		return payload;
	};
	/** The types of the request's content blocks (Anthropic's `type`, Bedrock's keys). */
	const blocks = (messages: any[]) =>
		messages.flatMap((m) =>
			(Array.isArray(m.content) ? m.content : []).flatMap((b: any) => b.type ?? Object.keys(b)),
		);

	const anthropic = await sent(CLAUDE, "transcript");
	assert.deepEqual(
		anthropic.tools.map((t: any) => t.name),
		["look"],
	);
	assert.deepEqual(anthropic.tool_choice, { type: "none" });
	assert.ok(
		["tool_use", "tool_result"].every((b) => blocks(anthropic.messages).includes(b)),
		"after the tool turn",
	);
	const bedrock = await sent(BEDROCK, "transcript");
	assert.deepEqual(
		bedrock.toolConfig.tools.map((t: any) => t.toolSpec.name),
		["look"],
	);
	assert.equal(bedrock.toolConfig.toolChoice, undefined, "no tool choice");
	assert.ok(
		["toolUse", "toolResult"].every((b) => blocks(bedrock.messages).includes(b)),
		"after the tool turn",
	);

	for (const scorer of [CLAUDE, BEDROCK]) {
		const latest = await sent(scorer, "latest");
		assert.deepEqual(
			[latest.tools, latest.tool_choice, latest.toolConfig],
			[undefined, undefined, undefined],
			scorer,
		);
		assert.deepEqual(
			blocks(latest.messages).filter((b: string) => /tool/i.test(b)),
			[],
			`${scorer}: the tool turn is text`,
		);
	}
});

test("a misspelt --score-when or --score-context is refused before any call", async () => {
	for (const [flags, why] of [
		[{ "score-when": "acts" }, "score: --score-when must be every_turn or acting, not acts"],
		[{ "score-context": "latests" }, "score: --score-context must be transcript or latest, not latests"],
	] as const) {
		const f = fakePi(flags);
		const sc = score(f.pi, ARGV)!;
		await f.emit("session_start");
		const m = await f.turn();
		assert.equal(m.errorMessage, why);
		assert.deepEqual([f.calls.length, f.turns().length, row(sc).turns], [0, 0, 0], why);
		assert.equal(row(sc).error, `Error: ${why}`);
	}
});

test("a classifier is asked about the candidates that answered only", async () => {
	const f = fakePi({ "score-by": `classifier:${LOGPROB}`, "score-n": "3" });
	score(f.pi, ARGV);
	await f.emit("session_start");
	f.scripts[`${BASE}@1`] = [{ text: "left" }, { error: "Request failed (503): down" }, { text: "right" }];
	f.classifyWith((keys) => choice(Object.fromEntries(keys.map((k) => [k, k === "3" ? 0.75 : 0.25])), "3"));
	const m = await f.turn();
	assert.deepEqual(Object.keys(f.classified[0].context.questions.next_step.criteria), ["1", "3"]);
	assert.equal(JSON.stringify(m.content), JSON.stringify(f.replies[2].content));
	assert.deepEqual(f.turns()[0].scorer.probabilities, { "1": 0.25, "3": 0.75 });
});

test("an abort while a classifier answers ends the turn as aborted: the classifier is given the turn's signal", async () => {
	const f = fakePi({ "score-by": `classifier:${LOGPROB}`, "score-n": "2" });
	const sc = score(f.pi, ARGV)!;
	await f.emit("session_start");
	const ac = new AbortController();
	f.classifyWith(
		(keys, options) =>
			new Promise((resolve) => {
				const aborted = { answers: {}, stopReason: "aborted", errorMessage: "aborted" };
				options.signal?.addEventListener("abort", () => resolve(aborted), { once: true });
				// The turn is aborted while the classifier answers; one that is not told answers a moment later.
				setTimeout(() => ac.abort(), 5);
				setTimeout(() => resolve(choice(Object.fromEntries(keys.map((k) => [k, 1])), keys[0])), 50);
			}),
	);
	const m = await f.turn(ac.signal);
	assert.equal(m.stopReason, "aborted");
	assert.equal(f.classified[0].options.signal?.aborted, true);
	assert.deepEqual([f.turns()[0].chosen, f.turns()[0].scorer.error], [null, "aborted"]);
	assert.equal(row(sc).scorer_failures, 0);
});

test("the scorer is not timed: --score-timeout bounds the candidates only", async () => {
	const f = fakePi({ "score-timeout": "0.05", "score-n": "2" });
	score(f.pi, ARGV);
	await f.emit("session_start");
	f.scripts.scorer = { text: '{"probabilities": {"1": 0.25, "2": 0.75}, "choice": 2}', calls: [], delay: 150 };
	const m = await f.turn();
	assert.equal(m.stopReason, "toolUse");
	assert.deepEqual([f.turns()[0].chosen, f.turns()[0].scorer.ok], [2, true]);
	assert.ok(f.turns()[0].scorer.ms >= 100, String(f.turns()[0].scorer.ms));
});

test("--score-when acting: an abort while the first candidate answers asks no other", async () => {
	const f = fakePi({ "score-when": "acting" });
	const sc = score(f.pi, ARGV)!;
	await f.emit("session_start");
	f.scripts[`${BASE}@1`] = "hang";
	const ac = new AbortController();
	setTimeout(() => ac.abort(), 10);
	const m = await f.turn(ac.signal);
	assert.equal(m.stopReason, "aborted");
	assert.deepEqual(
		f.calls.map((c) => c.key),
		[`${BASE}@1`],
	);
	assert.deepEqual([f.turns()[0].candidates.length, f.turns()[0].scorer], [1, null]);
	assert.equal(row(sc).candidate_calls, 1);
});

test("a sampled temperature is refused where pi-ai's request would not carry it, by its rule for each API", async () => {
	const stub = (api: string, more: Record<string, unknown> = {}): Model<any> => ({ ...model(BASE), api, ...more });
	const effortNone = { compat: { supportsTemperature: "effort-none" } };
	const flagged = { compat: { supportsTemperature: false } };
	const low: SimpleStreamOptions = { reasoning: "low", temperature: 0.5 };
	const off: SimpleStreamOptions = { temperature: 0.5 };
	const cases: [string, Model<any>, SimpleStreamOptions, RegExp | undefined, boolean?][] = [
		[
			"anthropic with thinking",
			stub("anthropic-messages"),
			low,
			/^anthropic-messages drops temperature with thinking low$/,
			true,
		],
		["anthropic without", stub("anthropic-messages"), off, undefined],
		[
			"anthropic, a mid-conversation effort model",
			stub("anthropic-messages", { compat: { supportsMidConvoEffort: true } }),
			off,
			/for a model with supportsMidConvoEffort/,
		],
		[
			"anthropic, no temperature",
			stub("anthropic-messages", flagged),
			off,
			/^anthropic-messages drops temperature for a model with supportsTemperature false$/,
		],
		["codex", stub("openai-codex-responses"), off, /^openai-codex-responses never sends temperature$/],
		["completions", stub("openai-completions"), low, undefined],
		[
			"completions, no temperature",
			stub("openai-completions", flagged),
			low,
			/^openai-completions drops temperature for a model with supportsTemperature false$/,
			false,
		],
		[
			"responses, effort none only, thinking",
			stub("openai-responses", effortNone),
			low,
			/^openai-responses sends temperature to this model only at the reasoning effort none, and this request's is low$/,
			true,
		],
		["responses, effort none only, thinking off", stub("openai-responses", effortNone), off, undefined],
		[
			"responses, thinking off at the model's own effort",
			stub("openai-responses", { ...effortNone, thinkingLevelMap: { off: "minimal" } }),
			off,
			/this request's is minimal$/,
		],
		[
			"responses, thinking off by sending no effort",
			stub("openai-responses", { ...effortNone, thinkingLevelMap: { off: null } }),
			off,
			/this request's is not sent$/,
		],
		[
			"responses, GitHub Copilot sends no effort with thinking off",
			stub("openai-responses", { ...effortNone, provider: "github-copilot" }),
			off,
			/not sent$/,
		],
		[
			"responses, a thinking level the model maps to none",
			stub("openai-responses", { ...effortNone, thinkingLevelMap: { low: "none" } }),
			low,
			undefined,
		],
		[
			"responses, a model without reasoning sends no effort",
			stub("openai-responses", { ...effortNone, reasoning: false }),
			low,
			/not sent$/,
			false,
		],
		["responses, no temperature", stub("openai-responses", flagged), off, /supportsTemperature false$/],
		[
			"azure, effort none only, thinking",
			stub("azure-openai-responses", effortNone),
			low,
			/^azure-openai-responses sends temperature .* is low$/,
			true,
		],
		["azure, effort none only, thinking off", stub("azure-openai-responses", effortNone), off, undefined],
		[
			"completions on OpenRouter, effort none only, thinking off",
			stub("openai-completions", { ...effortNone, provider: "openrouter" }),
			off,
			undefined,
		],
		[
			"completions, effort none only, thinking off, no effort sent",
			stub("openai-completions", effortNone),
			off,
			/not sent$/,
		],
		["bedrock", stub("bedrock-converse-stream"), low, undefined],
		[
			"bedrock, no temperature",
			stub("bedrock-converse-stream", flagged),
			low,
			/^bedrock-converse-stream drops temperature for a model with supportsTemperature false$/,
			false,
		],
		["google, no temperature", stub("google-generative-ai", flagged), off, /^google-generative-ai drops/],
		["vertex, no temperature", stub("google-vertex", flagged), off, /^google-vertex drops/],
		["mistral, no temperature", stub("mistral-conversations", flagged), off, /^mistral-conversations drops/],
		["google", stub("google-generative-ai"), low, undefined],
		["pi-messages", stub("pi-messages", flagged), low, undefined],
		["a planner of this package", stub("fallback"), low, undefined],
		[
			"the model's samplingParams",
			stub("openai-completions", { samplingParams: { temperature: 0.7 } }),
			off,
			/^the model's samplingParams send temperature 0.7 in its place$/,
		],
		[
			"the request's samplingParams",
			stub("openai-responses"),
			{ ...off, samplingParams: { temperature: 0.3 } },
			/temperature 0.3 in its place$/,
		],
		[
			"the thinking level's samplingParams",
			stub("azure-openai-responses", { samplingParamsByThinkingLevel: { low: { temperature: 0.6 } } }),
			low,
			/temperature 0.6 in its place$/,
			true,
		],
		[
			"samplingParams of the same temperature",
			stub("openai-completions", { samplingParams: { temperature: 0.5 } }),
			off,
			undefined,
		],
		[
			"samplingParams elsewhere",
			stub("anthropic-messages", { samplingParams: { temperature: 0.7 } }),
			off,
			undefined,
		],
	];
	for (const [what, m, options, why, thinkingOff = false] of cases) {
		const got = droppedTemperature(m, options);
		if (!why) assert.equal(got, undefined, what);
		else
			assert.deepEqual(
				[got?.why.match(why) !== null, got?.thinkingOff],
				[true, thinkingOff],
				`${what}: ${got?.why}`,
			);
	}
	// Through a turn: refused at configuration with thinking on, before any call; sampled with thinking off.
	const f = fakePi({ "score-models": `${GPT},${GPT}`, "score-temperature": "0.7" });
	score(f.pi, ARGV);
	await f.emit("session_start");
	assert.equal(
		(await f.turn(undefined, "low")).errorMessage,
		`score: ${GPT} would silently ignore its sampling temperature (openai-responses sends temperature to this model only at the reasoning effort none, and this request's is low); use --thinking off, or --score-models without --score-temperature`,
	);
	assert.equal(f.calls.length, 0);
	assert.equal((await f.turn(undefined, "")).stopReason, "toolUse");
	assert.deepEqual(
		f.calls.map((c) => c.key),
		[`${GPT}@0.7`, `${GPT}@0.7`, "scorer"],
	);
});
