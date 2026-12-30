// --text-actions and --calls-per-turn (../src/planner/text-actions.ts, calls-per-turn.ts): the reader alone, then both
// in a real pi session over a scripted model, whose requests are looked at.

import assert from "node:assert/strict";
import { spawnSync } from "node:child_process";
import { mkdirSync, mkdtempSync, realpathSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { type TestContext, test } from "node:test";
import { fileURLToPath } from "node:url";
import { fauxAssistantMessage, fauxText, fauxThinking, fauxToolCall } from "@earendil-works/pi-ai/providers/faux";
import type { ExtensionAPI, FileEntry } from "@earendil-works/pi-coding-agent";
import { Type } from "typebox";
import { buildReport, compositionDiff } from "../src/infra/eval-report.ts";
import { undeclarable } from "../src/infra/harness.ts";
import { callsPerTurn, ONE_CALL_RULE } from "../src/planner/calls-per-turn.ts";
import { asText, readCalls, TEXT_ACTION_ENTRY } from "../src/planner/text-actions.ts";
import { defineRobot, RESULT_ENTRY, UNPARSED_CALL_ENTRY } from "../src/robot.ts";
import { type Session, type SessionOptions, withSession } from "./helpers/pi-session.ts";

const call = (name: string, args: unknown = {}) => JSON.stringify({ name, arguments: args });
const tag = (name: string, args: unknown = {}) => `<tool_call>\n${call(name, args)}\n</tool_call>`;
const FINISH = { status: "success", summary: "done" };

/** The names and arguments a text is read as; its problem; or undefined. */
function read(text: string) {
	const r = readCalls(text);
	if (!r) return undefined;
	if ("problem" in r) return r.problem;
	return r.calls.map((c) => [c.name, c.argumentsError ? "error" : c.arguments]);
}

test("the reader: tagged blocks, in order, with the text around them kept", () => {
	const r = readCalls(`I move.\n${tag("move", { x: 1 })}\nthen\n${tag("look")}`);
	assert.deepEqual(r, {
		calls: [
			{ name: "move", arguments: { x: 1 } },
			{ name: "look", arguments: {} },
		],
		rest: "I move.\n\nthen",
	});
	// JSON in the text around a block is not a call, and a list in a block is several.
	assert.deepEqual(read(`${call("other")}\n${tag("move")}`), [["move", {}]]);
	assert.deepEqual(read(`<tool_call>[${call("a")}, ${call("b")}]</tool_call>`), [
		["a", {}],
		["b", {}],
	]);
});

test("the reader: a JSON object or list that ends the reply, bare or fenced, under the works' key names", () => {
	for (const text of [
		call("move", { x: 1 }),
		`I see the mug.\n${call("move", { x: 1 })}\n`,
		`\`\`\`json\n${call("move", { x: 1 })}\n\`\`\``,
		`Plan:\n\`\`\`\n${JSON.stringify({ tool: "move", args: { x: 1 }, reason: "near" }, null, 2)}\n\`\`\`\nThat is all.`,
		'{"tool_name": "move", "params": {"x": 1}}',
		'{"name": "move", "parameters": "{\\"x\\": 1}"}',
		"{'name': 'move', 'arguments': {'x': 1,}}",
		`[note] the mug is near\n${call("move", { x: 1 })}`,
	])
		assert.deepEqual(read(text), [["move", { x: 1 }]], text);
	assert.deepEqual(read('{"tool": "look"}'), [["look", {}]]);
	assert.deepEqual(read(`[${call("a")},\n${call("b")}]`), [
		["a", {}],
		["b", {}],
	]);
	assert.deepEqual(read(`\`\`\`json\n${call("a")}\n\`\`\`\n\`\`\`json\n${call("b")}\n\`\`\``), [
		["a", {}],
		["b", {}],
	]);
	const kept = readCalls(`First.\n${call("move")}`);
	assert.equal(kept && "rest" in kept && kept.rest, "First.");
});

test("the reader: text and data that ask for no tool are no call", () => {
	for (const text of [
		"",
		"Done.",
		'{"name": "mug", "color": "red"}',
		'The scene:\n```json\n{"objects": [{"name": "mug", "color": "red"}]}\n```',
		"```python\nprint({1: 2})\n```",
		"[1, 2]",
		"[note] nothing to do",
		// Not at the start of a line, or not at the end of the reply: spoken of, not made.
		`I could write ${call("move")}`,
		`<think>${tag("move")}</think>I am done.`,
	])
		assert.equal(readCalls(text), undefined, text);
	assert.deepEqual(read(`<think>${tag("a")}</think>${tag("b")}`), [["b", {}]]);
});

test("the reader: a call that cannot be read stops the whole reply, and nothing is guessed from its pieces", () => {
	const problem = (text: string, why: RegExp) => {
		const r = readCalls(text);
		assert.ok(r && "problem" in r, text);
		assert.match(r.problem, why, text);
	};
	problem(`${tag("a")}\n<tool_call>\n${call("b")}`, /not closed/);
	problem(`${tag("a")}</tool_call>`, /not closed/);
	problem(`${tag("a")}\n<tool_call>{"name": "b", "arguments": {</tool_call>`, /not JSON/);
	problem("<tool_call>move left</tool_call>", /not JSON/);
	problem("<tool_call>[]</tool_call>", /holds no/);
	problem('<tool_call>{"x": 1}</tool_call>', /holds no/);
	problem('{"name": "move", "tool": "look", "arguments": {}}', /both "name" and "tool"/);
	problem('{"name": "move", "arguments": {}, "args": {}}', /both "arguments" and "args"/);
	problem('{"tool": "move", "x": 1}', /no "arguments"/);
	problem('{"tool": 3, "arguments": {}}', /not the name/);
	problem('{"name": " ", "arguments": {}}', /not the name/);
	problem(`[${call("a")}, 3]`, /no call/);
	problem('{"name": "move", "arguments": {"x": 1}', /not JSON/);
	problem(`${call("move")}\nand then I look.`, /not JSON/);
	problem('```json\n{"name": "move", "arguments": {\n```', /not JSON/);
	// The last item of a list that is not closed, and the arguments of a broken call, are JSON that ends the reply.
	problem(`[\n${call("a")},\n${call("b")}`, /not JSON/);
	problem('{"name": "move" "arguments":\n{"x": 1}', /not JSON/);
	problem(`{"tool": "a", "args": {}\n${call("b")}`, /not JSON/);
	// Arguments that are no object are the call's own error, for pi's validation to return.
	assert.deepEqual(read('{"name": "move", "arguments": [1]}'), [["move", "error"]]);
	assert.deepEqual(read('{"name": "move", "arguments": null}'), [["move", "error"]]);
	assert.deepEqual(read('{"name": "move", "arguments": "left"}'), [["move", "error"]]);
});

test("the request as text: declarations, calls the text of which is not kept, results with their pictures", () => {
	const image = { type: "image" as const, data: "AA==", mimeType: "image/png" };
	const tool = (name: string) => ({ name, description: name, parameters: { type: "object" } });
	const messages: any[] = [
		{ role: "system", content: "P", sections: { s: "S" }, toolsAdded: [tool("a"), tool("b")], timestamp: 1 },
		{ role: "user", content: "go", timestamp: 1 },
		{ role: "system", content: "", toolsRemoved: [{ name: "b" }], timestamp: 1 },
		{
			role: "assistant",
			content: [
				{ type: "thinking", thinking: "t" },
				{ type: "text", text: "said" },
				{ type: "toolCall", id: "1", name: "a", arguments: { x: 1 } },
				{ type: "toolCall", id: "2", name: "a", arguments: {} },
			],
			stopReason: "toolUse",
		},
		{
			role: "toolResult",
			toolCallId: "1",
			content: [{ type: "text", text: "r1" }, image, { type: "text", text: "r2" }],
		},
		{ role: "toolResult", toolCallId: "2", content: [{ type: "text", text: "bad" }], isError: true },
		{ role: "system", content: "later", timestamp: 1 },
	];
	const before = JSON.stringify(messages);
	const out: any[] = asText(messages, "json", new Map());
	assert.equal(JSON.stringify(messages), before, "the transcript is not edited in place");
	assert.deepEqual(
		out.map((m) => m.role),
		["system", "user", "assistant", "user", "system"],
	);
	assert.equal(out[0].sections.s, "S");
	assert.ok(!out.some((m) => "toolsAdded" in m || "toolsRemoved" in m));
	assert.deepEqual(out[2].content.slice(0, 2), messages[3].content.slice(0, 2));
	assert.equal(out[2].content[2].text, `[${call("a", { x: 1 })}, ${call("a")}]`);
	assert.deepEqual(out[3].content, [
		{ type: "text", text: "<tool_response>\nr1" },
		image,
		{ type: "text", text: "r2\n</tool_response>" },
		{ type: "text", text: "<tool_response>\nError: bad\n</tool_response>" },
	]);
	// A text that was kept goes back as it was written, in place of the text and the calls read from it.
	const kept: any[] = asText(messages, "tool_call", new Map([["1", "AS WRITTEN"]]));
	assert.deepEqual(kept[2].content, [
		{ type: "thinking", thinking: "t" },
		{ type: "text", text: "AS WRITTEN" },
	]);
	assert.equal(out[4].content, "later");
});

/** A toy robot with `move(x)`, `look` and `finish`. */
const toy = (ran: string[]) => (pi: ExtensionAPI) => {
	const r = defineRobot(pi, {
		name: "toy",
		task: ["task"],
		keepImages: 1,
		prompt: () => "TOY PROMPT",
		start: async () => ["move", "look", "finish"],
		result: () => ({}),
		finish: {
			description: "finish",
			parameters: Type.Object({ status: Type.String(), summary: Type.String() }),
			result: (p: { status: string }) => ({ content: [{ type: "text" as const, text: p.status }], details: p }),
		},
	});
	r.tool("move", "Move the arm", Type.Object({ x: Type.Number() }), async (p) => {
		ran.push(`move ${p.x}`);
		return { content: [{ type: "text", text: `moved ${p.x}` }], details: {} };
	});
	for (const name of ["late", "spare"])
		r.tool(name, name, Type.Object({}), async () => ({ content: [{ type: "text", text: name }], details: {} }));
	// A module mounted after the robot that grants its tool when a run starts, as --policy-store does.
	pi.on("before_agent_start", () => pi.setActiveTools([...new Set([...pi.getActiveTools(), "late"])]));
	r.tool("look", "Look", Type.Object({}), async () => {
		ran.push("look");
		return { content: [{ type: "text", text: "seen" }], details: {} };
	});
};

type Reply = Parameters<typeof fauxAssistantMessage>[0];
/** An episode in a real session: the scripted replies, what ran, the requests, and the result. */
async function episode(
	t: TestContext,
	flags: Record<string, string | boolean>,
	replies: (Reply | ReturnType<typeof fauxAssistantMessage>)[],
	o: SessionOptions = {},
) {
	const base = realpathSync(mkdtempSync(join(tmpdir(), "text-actions-")));
	t.after(() => rmSync(base, { recursive: true, force: true }));
	const ran: string[] = [];
	const requests: any[][] = [];
	return withSession(
		base,
		[toy(ran)],
		async ({ session, faux, stderr }) => {
			faux.setResponses(
				replies.map((r) => (context: any) => {
					requests.push(structuredClone(context.messages));
					return typeof r === "object" && "role" in r ? r : fauxAssistantMessage(r as Reply);
				}),
			);
			await session.prompt("Solve the task.");
			await session.extensionRunner.emit({ type: "session_shutdown", reason: "quit" });
			const entries = session.sessionManager.getEntries();
			const custom = (type: string) =>
				entries.flatMap((e) => (e.type === "custom" && e.customType === type ? [e.data as any] : []));
			return {
				ran,
				requests,
				stderr,
				entries,
				replies: session.messages.filter((m) => m.role === "assistant") as any[],
				results: session.messages.filter((m) => m.role === "toolResult") as any[],
				notes: entries.flatMap((e) =>
					e.type === "custom_message" && e.customType === UNPARSED_CALL_ENTRY ? [String(e.content)] : [],
				),
				texts: custom(TEXT_ACTION_ENTRY),
				result: custom(RESULT_ENTRY)[0],
				session: session as Session,
			};
		},
		{ ...o, flags },
	);
}
const native = (...calls: [string, Parameters<typeof fauxToolCall>[1]][]) =>
	fauxAssistantMessage(
		calls.map(([n, a]) => fauxToolCall(n, a)),
		{ stopReason: "toolUse" },
	);

test("a model that writes its calls drives the robot: a plain chat out, ordinary tool calls in the session", async (t) => {
	const first = `I move first.\n${tag("move", { x: 1 })}\n${tag("look")}`;
	const e = await episode(t, { "text-actions": "tool_call" }, [
		[fauxThinking(`maybe ${tag("move", { x: 9 })}`), fauxText(first)],
		tag("finish", FINISH),
	]);
	assert.deepEqual(e.ran, ["move 1", "look"]);
	assert.equal(e.result.claimed, "success");
	assert.equal(e.result.planner_unparsed_call, false);
	assert.deepEqual(e.result.text_actions, { format: "tool_call", calls: 3, unread_replies: 0 });
	assert.equal(e.result.params["text-actions"], "tool_call");
	// The session holds what a native reply would leave, and the text as written beside it.
	assert.equal(e.replies[0].stopReason, "toolUse");
	assert.deepEqual(
		e.replies[0].content.map((c: any) => [c.type, c.id ?? c.text ?? null]),
		[
			["thinking", null],
			["text", "I move first."],
			["toolCall", "text_1"],
			["toolCall", "text_2"],
		],
	);
	assert.deepEqual(
		e.results.map((r) => r.toolCallId),
		["text_1", "text_2", "text_3"],
	);
	assert.deepEqual(e.texts[0], { calls: ["text_1", "text_2"], text: first });
	// No request declares a tool or carries a call or a result as such.
	assert.equal(e.requests.length, 2);
	for (const messages of e.requests) {
		assert.ok(!messages.some((m) => m.role === "toolResult" || m.toolsAdded || m.toolsRemoved));
		assert.ok(!messages.some((m) => m.role === "assistant" && m.content.some((c: any) => c.type === "toolCall")));
		assert.match(
			messages[0].content,
			/^TOY PROMPT.*<tools>\n.*"name":"move","description":"Move the arm".*<tool_call>/s,
		);
		assert.match(messages[0].content, /"name":"late"/, "a tool a later module grants is described");
		assert.doesNotMatch(messages[0].content, /"name":"(bash|spare)"/, "a tool that is not active is not");
	}
	const [reply, response] = e.requests[1].slice(-2);
	assert.equal(reply.content.at(-1).text, first, "the model reads its own words");
	assert.deepEqual(response.content, [
		{ type: "text", text: "<tool_response>\nmoved 1\n</tool_response>" },
		{ type: "text", text: "<tool_response>\nseen\n</tool_response>" },
	]);
});

test("the calls pass the gates a native call passes: arguments, unknown tools, the end of the episode", async (t) => {
	const e = await episode(t, { "text-actions": "json" }, [
		call("move", { x: "far" }),
		call("fly", {}),
		'{"tool": "move", "args": [1]}',
		call("move", { x: 2 }),
		call("finish", FINISH),
	]);
	assert.deepEqual(e.ran, ["move 2"]);
	assert.deepEqual(
		e.results.map((r) => r.isError),
		[true, true, true, false, false],
	);
	assert.match(e.results[1].content[0].text, /fly/);
	assert.match(e.results[2].content[0].text, /must be a JSON object/);
	assert.match(e.requests[1].at(-1).content[0].text, /^<tool_response>\nError: /);
	assert.equal(e.notes.length, 0);
	assert.equal(e.result.claimed, "success");
});

test("a reply that cannot be read runs nothing and is sent back with the reason, twice in a row at most", async (t) => {
	const broken = `${tag("move", { x: 1 })}\n<tool_call>{"name": "move"`;
	const recovers = await episode(t, { "text-actions": "tool_call" }, [
		broken,
		broken,
		tag("move", { x: 2 }),
		broken,
		broken,
		tag("finish", FINISH),
	]);
	assert.deepEqual(recovers.ran, ["move 2"], "not the block that could be read either");
	assert.equal(recovers.notes.length, 4, "the count starts again after a reply that was read");
	assert.match(recovers.notes[0], /no tool ran: a <tool_call> block is not closed.*To call a tool/s);
	assert.equal(recovers.result.text_actions.unread_replies, 4);
	assert.equal(recovers.result.planner_unparsed_call, false);
	const ends = await episode(t, { "text-actions": "tool_call" }, [broken, broken, broken, tag("move", { x: 1 })]);
	assert.deepEqual([ends.ran, ends.notes.length, ends.replies.length], [[], 2, 3]);
	assert.equal(ends.result.planner_unparsed_call, true);
	assert.equal(ends.result.planner_error, null);
});

test("a reply without a call ends the run, and one cut at its length limit runs nothing", async (t) => {
	const says = await episode(t, { "text-actions": "json" }, ["I am done.", call("move", { x: 1 })]);
	assert.deepEqual([says.ran, says.replies.length, says.notes.length], [[], 1, 0]);
	const whole = await episode(t, { "text-actions": "json" }, [
		fauxAssistantMessage(call("move", { x: 1 }), { stopReason: "length" }),
		call("finish", FINISH),
	]);
	assert.deepEqual(whole.ran, [], "pi fails the calls of a cut reply");
	assert.equal(whole.results[0].isError, true);
	const cut = await episode(t, { "text-actions": "json" }, [
		fauxAssistantMessage('{"name": "move", "arguments": {"x": 1', { stopReason: "length" }),
		call("finish", FINISH),
	]);
	assert.deepEqual(cut.ran, []);
	assert.match(cut.notes[0] ?? "", /cut off at its length limit/);
});

test("a native call the endpoint returns anyway runs, and goes back as text", async (t) => {
	const e = await episode(t, { "text-actions": "json" }, [native(["move", { x: 3 }]), call("finish", FINISH)]);
	assert.deepEqual(e.ran, ["move 3"]);
	assert.equal(e.requests[1].at(-2).content.at(-1).text, call("move", { x: 3 }));
	// Beside a native call the text is only text: a server that parses the calls and leaves them there means one, not two.
	const both = await episode(t, { "text-actions": "json" }, [
		fauxAssistantMessage([fauxText(tag("move", { x: 3 })), fauxToolCall("move", { x: 3 })], {
			stopReason: "toolUse",
		}),
		call("finish", FINISH),
	]);
	assert.deepEqual(both.ran, ["move 3"]);
});

test("a session that goes on numbers its calls after the file's and sends its old texts back as written", async (t) => {
	const odd = '{"tool": "look",   "reason": "to see"  , "args": {}}';
	const one = await episode(t, { "text-actions": "json" }, [odd, "Stopped."]);
	const entries = [
		{ type: "session", version: 3, id: "s", timestamp: new Date(0).toISOString(), cwd: "/" },
		...one.entries,
	] as FileEntry[];
	const two = await episode(t, { "text-actions": "json" }, [call("look"), call("finish", FINISH)], { entries });
	assert.deepEqual(
		two.texts.map((x) => x.calls),
		[["text_1"], ["text_2"], ["text_3"]],
	);
	assert.ok(two.requests[0].some((m) => m.role === "assistant" && m.content.some((c: any) => c.text === odd)));
});

test("without the flags the requests are pi's own, and the result names neither", async (t) => {
	const e = await episode(t, {}, [native(["move", { x: 1 }], ["look", {}]), native(["finish", FINISH])]);
	assert.deepEqual(e.ran, ["move 1", "look"]);
	assert.ok(e.requests[0][0].toolsAdded.length >= 3);
	assert.doesNotMatch(e.requests[0][0].content, /<tools>/);
	assert.ok(!JSON.stringify(e.requests).includes(ONE_CALL_RULE));
	assert.ok(!("text_actions" in e.result) && !("calls_per_turn" in e.result));
	// A call in the text is then the server's failure, sent back as before.
	const leaked = await episode(t, {}, [tag("move", { x: 1 }), native(["finish", FINISH])]);
	assert.deepEqual(leaked.ran, []);
	assert.match(leaked.notes[0], /held a tool call as text/);
});

test("--calls-per-turn one: the first call runs, the others are refused with the reason", async (t) => {
	const e = await episode(t, { "calls-per-turn": "one" }, [
		native(["move", { x: 1 }], ["move", { x: 2 }], ["finish", FINISH]),
		native(["finish", FINISH], ["move", { x: 3 }]),
		native(["move", { x: 4 }]),
	]);
	assert.deepEqual(e.ran, ["move 1"]);
	assert.deepEqual(
		e.results.map((r) => r.isError),
		[false, true, true, false, true],
	);
	assert.match(e.results[1].content[0].text, /One tool call per reply/);
	assert.equal(e.replies.length, 2, "a finish that ran ends the run, whatever was refused beside it");
	assert.equal(e.result.claimed, "success");
	assert.deepEqual(e.result.calls_per_turn, { limit: 1, refused: 3 });
	assert.equal(e.result.tool_calls, 1, "a refused call does not count");
	assert.ok(JSON.stringify(e.requests[0]).includes(ONE_CALL_RULE));
});

test("--calls-per-turn one: a first call that does not validate keeps its place, and a spent budget ends the run", async (t) => {
	const bad = await episode(t, { "calls-per-turn": "one" }, [
		native(["move", { x: "far" }], ["move", { x: 2 }]),
		native(["finish", FINISH]),
	]);
	assert.deepEqual(bad.ran, []);
	assert.match(bad.results[1].content[0].text, /One tool call per reply/);
	const spent = await episode(t, { "calls-per-turn": "one", "max-turns": "1" }, [
		native(["look", {}]),
		native(["move", { x: 1 }], ["move", { x: 2 }]),
		native(["move", { x: 3 }]),
	]);
	assert.deepEqual([spent.ran, spent.replies.length], [["look"], 2]);
	assert.equal(spent.result.planner_budget_exhausted, "turns");
});

test("--calls-per-turn one: a call from inside a running tool is not the reply's, and passes", () => {
	const policy = callsPerTurn({
		registerFlag: () => {},
		getFlag: () => "one",
		on: () => {},
	} as unknown as ExtensionAPI);
	policy.reply(["a", "b"]);
	assert.equal(policy.refuse("a"), undefined);
	assert.equal(policy.refuse("a/1"), undefined);
	assert.match(policy.refuse("b") ?? "", /One tool call per reply/);
	assert.deepEqual(policy.result(), { calls_per_turn: { limit: 1, refused: 1 } });
});

test("both flags: one written call a reply", async (t) => {
	const e = await episode(t, { "calls-per-turn": "one", "text-actions": "tool_call" }, [
		`${tag("move", { x: 1 })}${tag("move", { x: 2 })}`,
		tag("finish", FINISH),
	]);
	assert.deepEqual(e.ran, ["move 1"]);
	assert.match(e.requests[1].at(-1).content[1].text, /Error: One tool call per reply/);
	assert.equal(e.result.claimed, "success");
});

/** The robot's start through stand-in hooks: why it refuses these flags with this provider, if it does. */
async function refused(flags: Record<string, unknown>, provider = "p") {
	const handlers = new Map<string, ((e: any, c: any) => any)[]>();
	const values: Record<string, unknown> = {};
	const lines: string[] = [];
	const pi = {
		on: (n: string, fn: any) => handlers.set(n, [...(handlers.get(n) ?? []), fn]),
		registerFlag: (n: string, s: { default?: unknown }) => {
			values[n] = n in flags ? flags[n] : s.default;
		},
		getFlag: (n: string) => (n in values ? values[n] : flags[n]),
		registerProvider: () => {},
		registerTool: () => {},
		registerCommand: () => {},
		setActiveTools: () => {},
		getActiveTools: () => [],
		getThinkingLevel: () => "off",
		appendEntry: () => {},
		events: { emit: () => {}, on: () => () => {} },
	} as unknown as ExtensionAPI;
	const ctx = {
		hasUI: false,
		cwd: "/",
		model: { provider, id: "m" },
		sessionManager: { getBranch: () => [], getEntries: () => [], getSessionId: () => "s" },
		shutdown: () => {},
	};
	const error = console.error;
	console.error = (...a: unknown[]) => lines.push(a.map(String).join(" "));
	try {
		toy([])(pi);
		for (const fn of handlers.get("session_start") ?? []) await fn({ type: "session_start" }, ctx);
	} finally {
		console.error = error;
		process.exitCode = undefined;
	}
	return lines.find((l) => l.includes("unavailable"));
}

test("the robot does not start with a value it does not know, or where no reply is a model's own native or text call", async () => {
	assert.match((await refused({ "text-actions": "xml" })) ?? "", /must be tool_call or json, got "xml"/);
	assert.match((await refused({ "calls-per-turn": "2" })) ?? "", /must be one or many, got "2"/);
	for (const p of ["ensemble", "score", "roles", "human", "spar", "ruar1", "replay", "flash", "finetuned"])
		assert.match((await refused({ "text-actions": "json" }, p)) ?? "", /--text-actions cannot run with a/, p);
	assert.match((await refused({ "calls-per-turn": "one" }, "spar")) ?? "", /--calls-per-turn cannot run with a/);
	for (const flag of ["vla-alone", "code-oracle"])
		assert.match((await refused({ "text-actions": "json", [flag]: "x" })) ?? "", new RegExp(`--${flag}`));
	for (const p of ["p", "fallback"]) assert.equal(await refused({ "text-actions": "json" }, p), undefined, p);
	for (const p of ["p", "ensemble", "human"])
		assert.equal(await refused({ "calls-per-turn": "one" }, p), undefined, p);
	assert.equal(await refused({ "calls-per-turn": "many" }, "spar"), undefined);
});

test("a harness may declare both; reports and params-match tell the runs apart and keep the old ones", async (t) => {
	for (const flag of ["text-actions", "calls-per-turn"]) assert.equal(undeclarable(flag), undefined);
	const row = async (flags: Record<string, string>) => {
		const reply = flags["text-actions"] ? call("finish", FINISH) : native(["finish", FINISH]);
		return { ...(await episode(t, flags, [reply])).result, status: "success" };
	};
	const base = realpathSync(mkdtempSync(join(tmpdir(), "text-actions-")));
	t.after(() => rmSync(base, { recursive: true, force: true }));
	let n = 0;
	const report = (r: Record<string, unknown>) => {
		const out = join(base, `eval${n++}`);
		mkdirSync(join(out, "cell"), { recursive: true });
		writeFileSync(join(out, "cell", "result.json"), JSON.stringify(r));
		return buildReport(out);
	};
	const plain = await row({});
	const old = Object.fromEntries(
		Object.entries(plain.params as object).filter(([k]) => k !== "text-actions" && k !== "calls-per-turn"),
	);
	assert.equal(JSON.stringify(report(plain)), JSON.stringify(report({ ...plain, params: old })));
	const text = await row({ "text-actions": "json" });
	const one = await row({ "calls-per-turn": "one" });
	assert.deepEqual(compositionDiff(report(plain).composition, report(text).composition), { params: ["text-actions"] });
	assert.deepEqual((compositionDiff(report(plain).composition, report(one).composition) as any).params, [
		"calls-per-turn",
	]);
	const script = fileURLToPath(new URL("../src/scripts/params-match.mjs", import.meta.url));
	const match = (r: Record<string, unknown>, args: string[]) => {
		const file = join(base, "result.json");
		writeFileSync(file, JSON.stringify(r));
		return spawnSync(process.execPath, [script, file], {
			encoding: "utf8",
			env: { ...process.env, PI_ARGS_JSON: JSON.stringify(args) },
		}).status;
	};
	const before = { params: { "max-turns": "0" }, params_default: { "max-turns": "0" } };
	assert.equal(match(before, []), 0);
	assert.equal(match(before, ["--text-actions", "json"]), 2);
	assert.equal(match(before, ["--calls-per-turn", "one"]), 2);
	assert.equal(match(text, ["--text-actions", "json"]), 0);
	assert.equal(match(text, ["--text-actions", "tool_call"]), 2);
});
