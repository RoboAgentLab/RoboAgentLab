import assert from "node:assert/strict";
import test from "node:test";
import type { ExtensionAPI } from "@earendil-works/pi-coding-agent";
import { VLM_COST_EVENT } from "../src/modes/units/vlm.ts";
import { ASK_ENTRY, type AskOptions, askImage, askPrompt, MAX_QUESTION } from "../src/observation/ask-image.ts";
import { EXTRAS } from "../src/primitives/optional.ts";

type Reply = string | Error;
const img = (data: string) => ({ type: "image" as const, data, mimeType: "image/png" });
const txt = (text: string) => ({ type: "text" as const, text });

function setup(flagValues: Record<string, unknown>, replies: Reply[] = [], over: Partial<AskOptions> = {}) {
	const flags: Record<string, unknown> = {};
	const entries: { customType: string; data: Record<string, unknown> }[] = [];
	const handlers = new Map<string, ((event: unknown, ctx: unknown) => unknown)[]>();
	const tools = new Map<string, any>();
	const costs: number[] = [];
	const asked: {
		system: string;
		texts: string[];
		images: string[];
		model: string;
		timeoutMs: unknown;
		signal: unknown;
	}[] = [];
	const pi = {
		on: (name: string, fn: (event: unknown, ctx: unknown) => unknown) =>
			handlers.set(name, [...(handlers.get(name) ?? []), fn]),
		registerFlag: (name: string, o: { default?: unknown }) => {
			flags[name] = name in flagValues ? flagValues[name] : o.default;
		},
		getFlag: (name: string) => flags[name],
		getThinkingLevel: () => "off",
		registerTool: (t: any) => tools.set(t.name, t),
		appendEntry: (customType: string, data: Record<string, unknown>) => entries.push({ customType, data }),
		events: {
			emit: (channel: string, data: unknown) => {
				if (channel === VLM_COST_EVENT) costs.push(data as number);
			},
			on: () => () => {},
		},
	} as unknown as ExtensionAPI;
	const ctx = {
		model: { provider: "p", id: "session", reasoning: false },
		signal: undefined as AbortSignal | undefined,
		modelRegistry: {
			find: (provider: string, id: string) => ({ provider, id, reasoning: false }),
			streamSimple: (
				m: { provider: string; id: string },
				c: { systemPrompt?: string; messages: { content: { type: string; text?: string; data?: string }[] }[] },
				opts: { timeoutMs?: number; signal?: AbortSignal },
			) => ({
				result: async () => {
					const content = c.messages[0].content;
					asked.push({
						system: c.systemPrompt ?? "",
						texts: content.filter((x) => x.type === "text").map((x) => x.text ?? ""),
						images: content.filter((x) => x.type === "image").map((x) => x.data ?? ""),
						model: `${m.provider}/${m.id}`,
						timeoutMs: opts.timeoutMs,
						signal: opts.signal,
					});
					const r = replies.shift() ?? new Error("no reply left");
					if (r instanceof Error) throw r;
					return { stopReason: "stop", content: [txt(r)], usage: { cost: { total: 0.125 } } };
				},
			}),
		},
	};
	for (const name of ["aux-model", "deployment"]) pi.registerFlag(name, { type: "string", default: "" } as never);
	const a = askImage(pi, {
		robot: "toy",
		views: () => ({ views: 2, wrist: 1 }),
		tools: () => ["move", "reset"],
		task: () => "close the drawer",
		...over,
	});
	const emit = async (name: string, event: Record<string, unknown> = {}) => {
		for (const fn of handlers.get(name) ?? []) await fn(event, ctx);
	};
	const observe = (toolName = "move", content: unknown[] = [txt("ok"), img("a"), img("w")], isError = false) =>
		emit("tool_result", { toolName, isError, content });
	const ask = async (question: unknown, signal?: AbortSignal) =>
		(await tools.get("ask_image").execute("1", { question }, signal, undefined, ctx)).details as Record<
			string,
			unknown
		>;
	const hooks = (name: string) => handlers.get(name)?.length ?? 0;
	return { a, emit, observe, ask, tools, entries, costs, asked, ctx, hooks };
}

test("without --ask-image nothing is registered, hooked, activated or recorded", async () => {
	const f = setup({});
	await f.emit("session_start");
	assert.deepEqual(f.a.tools(), []);
	assert.deepEqual([f.tools.size, f.hooks("tool_result")], [0, 0]);
	assert.deepEqual(f.a.result(), {});
	assert.equal(f.a.configError(), undefined);
	assert.equal(setup({}, [], { views: () => undefined }).a.configError(), undefined);
});

test("ask_image sends the question and the latest observation to the auxiliary model and returns its answer", async () => {
	const f = setup({ "ask-image": true, "aux-model": "lab/eyes" }, ["  The drawer is open about 5 cm.\n"]);
	await f.emit("session_start");
	await f.emit("session_start");
	assert.equal(f.hooks("tool_result"), 1);
	assert.deepEqual(f.a.tools(), ["ask_image"]);
	assert.deepEqual(f.a.tools(), ["ask_image"]);
	assert.equal(f.tools.size, 1);
	await f.observe("move", [txt("ok"), img("old"), img("old-w")]);
	await f.observe();
	assert.deepEqual(await f.ask("  Is the drawer\n fully closed? "), {
		answer: "The drawer is open about 5 cm.",
		model: "lab/eyes",
		cameras: 2,
	});
	const q = f.asked[0];
	assert.deepEqual(q.images, ["a", "w"]);
	assert.equal(q.model, "lab/eyes");
	// The call is bounded by wall clock (TIMEOUT_S, a signal of its own), not by a pause in the stream.
	assert.equal(q.timeoutMs, undefined);
	assert.ok(q.signal instanceof AbortSignal);
	assert.match(q.system, /Answer from the images only.*say that you cannot tell; do not guess/);
	assert.deepEqual(q.texts, [
		"TASK: close the drawer",
		"The 2 image(s) are the robot's current camera views (the third-person view first, then the wrist view).",
		"QUESTION: Is the drawer fully closed?",
	]);
	assert.deepEqual(f.costs, [0.125]);
	assert.deepEqual(f.a.result(), { ask_image_calls: 1, ask_image_errors: 0, ask_image_cost_usd: 0.125 });
	assert.equal(f.entries[0].customType, ASK_ENTRY);
	assert.deepEqual(
		[f.entries[0].data.question, f.entries[0].data.answer, f.entries[0].data.model, f.entries[0].data.cameras],
		["Is the drawer fully closed?", "The drawer is open about 5 cm.", "lab/eyes", 2],
	);
});

test("a question that cannot be asked returns its reason as the result and asks no model", async () => {
	const f = setup({ "ask-image": true }, ["yes"]);
	await f.emit("session_start");
	f.a.tools();
	assert.deepEqual(await f.ask("Is it closed?"), { error: "no camera views yet: observe the scene first" });
	// Another tool's images, a wrong count, a failed result and a result that is no list are no observation.
	await f.observe("segment", [img("m"), img("m2")]);
	await f.observe("move", [img("one")]);
	await f.observe("move", [img("a"), img("w")], true);
	await f.observe("move", "text" as never);
	assert.match(String((await f.ask("Is it closed?")).error), /no camera views yet/);
	await f.observe("reset");
	assert.deepEqual(await f.ask("   "), { error: "question must be non-empty" });
	assert.deepEqual(await f.ask(7), { error: "question must be non-empty" });
	assert.deepEqual(await f.ask("x".repeat(MAX_QUESTION + 1)), { error: "question is over 500 characters" });
	assert.deepEqual([f.asked.length, f.entries.length], [0, 0]);
	assert.deepEqual(f.a.result(), { ask_image_calls: 0, ask_image_errors: 0, ask_image_cost_usd: 0 });
	assert.equal((await f.ask("x".repeat(MAX_QUESTION))).answer, "yes");
});

test("a failed call and an empty answer are errors the planner reads; an aborted call throws", async () => {
	const f = setup({ "ask-image": true }, [new Error("429 rate limit"), "  ", new Error("aborted")]);
	await f.emit("session_start");
	f.a.tools();
	await f.observe();
	assert.deepEqual(await f.ask("Is it closed?"), { error: "the question could not be asked (429 rate limit)" });
	assert.equal(f.entries[0].data.error, "429 rate limit");
	assert.deepEqual(await f.ask("Is it closed?"), { error: "the model returned no answer" });
	assert.deepEqual(f.a.result(), { ask_image_calls: 2, ask_image_errors: 2, ask_image_cost_usd: 0.125 });
	const c = new AbortController();
	c.abort();
	await assert.rejects(() => f.ask("Is it closed?", c.signal), /aborted/);
	assert.equal(f.a.result().ask_image_errors, 2);
	// A new session starts its counts and its view again.
	await f.emit("session_start");
	assert.deepEqual(f.a.result(), { ask_image_calls: 0, ask_image_errors: 0, ask_image_cost_usd: 0 });
	assert.match(String((await f.ask("Is it closed?")).error), /no camera views yet/);
});

test("--ask-image needs the robot's views, is an extra, and words the views by the wrist cameras", () => {
	assert.match(
		setup({ "ask-image": true }, [], { views: () => undefined }).a.configError() ?? "",
		/--ask-image needs toy to declare its camera views/,
	);
	assert.equal(setup({ "ask-image": true }).a.configError(), undefined);
	assert.ok((EXTRAS as readonly string[]).includes("ask-image"));
	const text = (wrists: number) => (askPrompt("t", "q", 3, wrists).content[1] as { text: string }).text;
	assert.match(text(0), /\(third-person: this robot has no wrist view\)/);
	assert.match(text(1), /then the wrist view\)/);
	assert.match(text(2), /then the wrist views\)/);
});
