import assert from "node:assert/strict";
import { mkdirSync, mkdtempSync, readFileSync, realpathSync, rmSync, symlinkSync, writeFileSync } from "node:fs";
import { createServer, type IncomingMessage } from "node:http";
import type { AddressInfo } from "node:net";
import { tmpdir } from "node:os";
import { basename, join } from "node:path";
import { test } from "node:test";
import { normalizeContext } from "@earendil-works/pi-ai";
import type { ExtensionAPI, SessionEntry } from "@earendil-works/pi-coding-agent";
import { Type } from "typebox";
import { generateKind, sessionPrograms, sessionUnits } from "../src/capabilities/flash/generate.ts";
import { type FlashHook, type FlashProgram, flash } from "../src/capabilities/flash/index.ts";
import { type KindProgram, kindFiles, readKind, replayUnits } from "../src/capabilities/flash/kinds.ts";
import { recipeFlash } from "../src/capabilities/flash/recipe.ts";
import { encodePng } from "../src/infra/png.ts";
import finetuned, { STEP_ENTRY } from "../src/modes/finetuned/index.ts";
import {
	codeSamples,
	convert,
	declaredTools,
	offeredTools,
	parseVars,
	sessionCodeApi,
	toolSamples,
} from "../src/modes/finetuned/sessions_to_sft.ts";
import {
	FINISH_TOOL,
	NOOP_PROGRAM,
	parseProgram,
	parseToolCall,
	renderTools,
	SURFACE_MAX_TOKENS,
	type ToolSpec,
} from "../src/modes/finetuned/surfaces.ts";
import { loadManifest, toolEntry, toolSchema } from "../src/primitives/manifest.ts";
import { PRIMITIVES_EVENT, type PrimitivesHandle } from "../src/robot.ts";
import { deployFlags } from "./helpers/deployment.ts";
import { within } from "./helpers/pi-session.ts";
import { SESSION_HEADER } from "./helpers/session.ts";

// The toy robot's primitive manifest (./fixtures/manifests/toy.json): move_to (high, tool and code), segment (ts).
process.env.PI_EMBODIED_MANIFESTS = new URL("./fixtures/manifests/", import.meta.url).pathname;
const TOY = loadManifest("toy");

type Handler = (event: any, ctx: any) => unknown;
const png = (w: number, h: number) => encodePng(Buffer.alloc(w * h * 3, 7), w, h);
const AGENT = png(64, 64).toString("base64");
const WRIST = png(32, 32).toString("base64");

/** The tools the toy robot publishes: a read, the manifest's move_to, a module tool (act) with its own schema. */
const OBSERVE: ToolSpec = {
	name: "view_env_state",
	description: "Current state and images.",
	parameters: Type.Object({}),
};
const MOVE_TO: ToolSpec = {
	name: "move_to",
	description: "Servo to xyz.",
	parameters: toolSchema(toolEntry(TOY, "move_to")),
};
const TOOLS = [OBSERVE, MOVE_TO];

// ---------------------------------------------------------------------------
// surfaces.ts: rendering and the strict parsers

test("renderTools lists each tool with its parameters, types, requiredness and descriptions", () => {
	assert.equal(
		renderTools(TOOLS),
		[
			"- view_env_state: Current state and images.",
			"- move_to: Servo to xyz.",
			"    xyz: [number, number, number], required: target [x, y, z] in metres",
			"    gripper: number: -1 opens, +1 closes",
		].join("\n"),
	);
	const enumTool: ToolSpec = {
		name: "grip",
		description: "",
		parameters: Type.Object({
			how: Type.Unsafe<string>({ type: "string", enum: ["open", "close"] }),
			n: Type.Optional(Type.Integer({ minimum: 1, maximum: 5 })),
		}),
	};
	assert.equal(renderTools([enumTool]), '- grip\n    how: "open" | "close", required\n    n: integer (>= 1, <= 5)');
});

test("parseToolCall accepts one checked call in the offered tools and rejects everything else", () => {
	const ok = (raw: string) => parseToolCall(raw, [...TOOLS, FINISH_TOOL]);
	assert.deepEqual(ok('{"tool": "move_to", "arguments": {"xyz": [0.1, 0.2, 0.3]}}'), {
		name: "move_to",
		arguments: { xyz: [0.1, 0.2, 0.3] },
	});
	// A fenced reply, a reasoning block, `name`/`args` spellings and prose around the object all parse.
	assert.deepEqual(ok('```json\n{"name": "view_env_state", "args": {}}\n```'), {
		name: "view_env_state",
		arguments: {},
	});
	assert.equal(ok('<think>look first</think>I will call {"tool": "view_env_state"} now.').name, "view_env_state");
	assert.deepEqual(ok('{"tool":"finish","arguments":{"status":"success","summary":"done"}}').arguments, {
		status: "success",
		summary: "done",
	});
	// Rejected: no JSON, no tool, a tool that is not offered, arguments that fail the schema, non-object arguments.
	for (const [raw, why] of [
		["MV_DOWN", /no JSON object/],
		['{"arguments": {}}', /names no tool/],
		['{"tool": "pi0_pick", "arguments": {"prompt": "the cube"}}', /not one of the offered tools/],
		['{"tool": "move_to", "arguments": {"xyz": [0.1, 0.2]}}', /move_to/],
		['{"tool": "move_to", "arguments": {}}', /move_to/],
		['{"tool": "move_to", "arguments": [1, 2, 3]}', /must be an object/],
	] as const)
		assert.throws(() => ok(raw), why, raw);
});

test("parseProgram takes exactly one fenced block, or the word DONE, and nothing else", () => {
	assert.deepEqual(parseProgram("```python\nr = move_to([0.1, 0.2, 0.3])\nRESULT = r\n```"), {
		kind: "program",
		code: "r = move_to([0.1, 0.2, 0.3])\nRESULT = r\n",
	});
	assert.deepEqual(parseProgram("<think>plan</think>\n```\nprint(1)\n```\n"), { kind: "program", code: "print(1)\n" });
	assert.deepEqual(parseProgram(" DONE. "), { kind: "done" });
	for (const [raw, why] of [
		["move_to([0, 0, 0])", /exactly one fenced code block, found 0/],
		["```python\na\n```\nthen\n```python\nb\n```", /found 2/],
		["```python\n\n```", /empty/],
		["Here is the program:\n```python\nprint(1)\n```", /text outside/],
		['{"tool": "move_to"}', /found 0/],
	] as const)
		assert.throws(() => parseProgram(raw), why, raw);
});

// ---------------------------------------------------------------------------
// the provider on the tools and code surfaces, against a fake OpenAI-compatible endpoint

/** A reply the endpoint holds back: `arrived` once its request is in; it is sent when the test calls `release`. */
function hold() {
	const h = { reached: () => {}, release: () => {}, arrived: Promise.resolve(), released: Promise.resolve() };
	h.arrived = new Promise<void>((resolve) => {
		h.reached = () => resolve();
	});
	h.released = new Promise<void>((resolve) => {
		h.release = () => resolve();
	});
	return h;
}
type Hold = ReturnType<typeof hold>;

async function endpoint(replies: (string | { held: Hold; reply: string })[]) {
	const bodies: any[] = [];
	const server = createServer(async (req: IncomingMessage, res) => {
		let data = "";
		for await (const chunk of req) data += chunk;
		bodies.push(JSON.parse(data));
		let r = replies.shift() ?? "DONE";
		if (typeof r !== "string") {
			r.held.reached();
			await r.held.released;
			r = r.reply;
		}
		res.writeHead(200, { "content-type": "application/json" });
		res.end(JSON.stringify({ choices: [{ message: { role: "assistant", content: r } }] }));
	});
	await new Promise<void>((resolve) => server.listen(0, "127.0.0.1", resolve));
	const url = `http://127.0.0.1:${(server.address() as AddressInfo).port}/v1`;
	return {
		url,
		bodies,
		// A request still held back must not keep the server open.
		close: () =>
			new Promise<void>((resolve) => {
				server.closeAllConnections();
				server.close(() => resolve());
			}),
	};
}

/** The stub's first session id. pi sends a session's id with every request of that session's own loop. */
const SESSION = "session-1";
/** A user message to ask with, as the dashboard's model check asks. */
const CHECK = { role: "user", content: "Reply with the single word OK.", timestamp: 0 };

/** A stub pi with the finetuned provider, the toy robot's task entry and its published tools. */
function fakePi(flags: Record<string, string>, tools: string[], handle: Partial<PrimitivesHandle> | undefined = {}) {
	flags = deployFlags(flags);
	const handlers = new Map<string, Handler[]>();
	const defaults: Record<string, unknown> = {};
	const entries: { type: string; data: any }[] = [];
	const listeners = new Map<string, ((data: unknown) => void)[]>();
	let provider: any;
	const pi = {
		events: {
			on: (channel: string, fn: (data: unknown) => void) => {
				listeners.set(channel, [...(listeners.get(channel) ?? []), fn]);
				return () => {};
			},
		},
		on: (name: string, fn: Handler) => handlers.set(name, [...(handlers.get(name) ?? []), fn]),
		registerFlag: (name: string, o: { default?: unknown }) => {
			defaults[name] = o.default;
		},
		getFlag: (name: string) => (name in flags ? flags[name] : defaults[name]),
		getActiveTools: () => tools,
		registerProvider: (p: any) => {
			provider = p;
		},
		appendEntry: (type: string, data: any) => entries.push({ type, data }),
	} as unknown as ExtensionAPI;
	const warnings: string[] = [];
	/** The id of the session the stub is in. */
	const session = { id: SESSION };
	/** The session's file as pi reads it (every entry, every branch): a test puts an earlier episode's in it. */
	const file: unknown[] = [];
	const ctx = {
		hasUI: true,
		model: { provider: "finetuned" },
		ui: { notify: (s: string) => warnings.push(s) },
		sessionManager: {
			getBranch: () => [
				{ type: "custom", customType: "robot_task", data: { robot: "toy", task: "PickCube-v1", seed: "3" } },
			],
			getEntries: () => file,
			getSessionId: () => session.id,
		},
	};
	finetuned(pi);
	const published: PrimitivesHandle | undefined = handle
		? {
				robot: "toy",
				manifest: TOY,
				vars: () => ({}),
				has: () => true,
				tools: () => TOOLS,
				prepare: () => async () => ({ content: [], details: {} }),
				...handle,
			}
		: undefined;
	const emit = async (name: string) => {
		if (name === "session_start" && published) for (const fn of listeners.get(PRIMITIVES_EVENT) ?? []) fn(published);
		for (const fn of handlers.get(name) ?? []) await fn({ type: name }, ctx);
	};
	const local = () => provider.getModels().find((m: any) => m.id === "local");
	/** One step as pi's agent loop asks for it: with the session's id. It is awaited ten seconds at most. */
	const turn = (messages: unknown[], signal?: AbortSignal) =>
		within<any>(
			10_000,
			provider.streamSimple(local(), { messages }, { signal, sessionId: session.id }).result(),
			"the session's own turn",
		);
	/**
	 * The answer to a request that is not the loop's, as ctx.modelRegistry.streamSimple hands one over (the dashboard's
	 * model check, a question to a VLM): one user message unless a transcript or a whole context is given, and no
	 * session id unless `options` holds one. It is awaited two seconds at most: one taken for a turn may wait on the
	 * endpoint.
	 */
	const side = (options: Record<string, unknown> = {}, context?: unknown[] | object) =>
		within(
			2000,
			provider
				.streamSimple(
					local(),
					Array.isArray(context) ? { messages: context } : (context ?? { messages: [CHECK] }),
					{
						maxTokens: 1,
						...options,
					},
				)
				.result(),
			"a request that is not the session's turn",
		);
	return { emit, turn, side, file, entries, warnings };
}
const calls = (m: any) => m.content.filter((c: any) => c.type === "toolCall");
/** A tool result with a JSON text, two images and `details`. */
const observation = (m: any, text = '{"state": {"tcp_pos": [0.4, 0, 0.3]}}', details: Record<string, unknown> = {}) =>
	calls(m).map((c: any) => ({
		role: "toolResult",
		toolCallId: c.id,
		toolName: c.name,
		content: [
			{ type: "text", text },
			{ type: "image", data: AGENT, mimeType: "image/png" },
			{ type: "image", data: WRIST, mimeType: "image/png" },
		],
		details,
		isError: false,
	}));
/** Drive the policy until it finishes or `max` turns; the calls it made (name, arguments). */
async function drive(p: ReturnType<typeof fakePi>, max = 10, text?: string) {
	const t0 = await p.turn([]);
	const history: unknown[] = [t0, ...observation(t0, text)];
	const made: [string, any][] = [[calls(t0)[0].name, calls(t0)[0].arguments]];
	let m = t0;
	for (let i = 0; i < max && calls(m)[0]?.name !== "finish"; i++) {
		m = await p.turn(history);
		history.push(m, ...observation(m, text));
		made.push([calls(m)[0].name, calls(m)[0].arguments]);
	}
	return { made, last: m };
}

test("the surface flag defaults to units: the opening is the runner's RELEASE, and a wrong value is refused", async () => {
	const p = fakePi({ "ft-endpoint": "http://127.0.0.1:9/v1", "ft-model": "x" }, ["act", "finish"]);
	await p.emit("session_start");
	assert.deepEqual(calls(await p.turn([]))[0], {
		type: "toolCall",
		id: "ft_1",
		name: "act",
		arguments: { unit: "RELEASE" },
	});
	const bad = fakePi({ "ft-endpoint": "http://127.0.0.1:9/v1", "ft-model": "x", "ft-surface": "voice" }, [
		"act",
		"finish",
	]);
	await bad.emit("session_start");
	assert.match(bad.warnings.join("\n"), /--ft-surface voice: not one of units, tools, code/);
	assert.deepEqual(calls(await bad.turn([])), []);
	// tools needs the observe tool active (the fallback must be a read that can run); code needs run_code.
	const noObserve = fakePi({ "ft-endpoint": "http://127.0.0.1:9/v1", "ft-model": "x", "ft-surface": "tools" }, [
		"move_to",
		"finish",
	]);
	await noObserve.emit("session_start");
	assert.match(noObserve.warnings.join("\n"), /observe tool view_env_state is not active/);
	const noCode = fakePi({ "ft-endpoint": "http://127.0.0.1:9/v1", "ft-model": "x", "ft-surface": "code" }, [
		"act",
		"finish",
	]);
	await noCode.emit("session_start");
	assert.match(noCode.warnings.join("\n"), /run_code is not active/);
});

test("student x tools: one stateless request per step lists the tools; the call is checked; garbage falls back to the observe tool; finish ends", async () => {
	const ep = await endpoint([
		'{"tool": "move_to", "arguments": {"xyz": [0.1, 0.2, 0.3], "gripper": -1}}',
		"I would rather MV_DOWN",
		'{"tool": "pi0_pick", "arguments": {"prompt": "the cube"}}',
		'{"tool": "move_to", "arguments": {"xyz": "nope"}}',
		'{"tool": "finish", "arguments": {"status": "success", "summary": "placed"}}',
	]);
	const p = fakePi({ "ft-endpoint": ep.url, "ft-model": "student", "ft-surface": "tools" }, [
		"view_env_state",
		"move_to",
		"finish",
	]);
	try {
		await p.emit("session_start");
		await p.emit("before_agent_start");
		assert.deepEqual(p.warnings, []);
		const { made, last } = await drive(p);
		assert.deepEqual(made, [
			["view_env_state", {}],
			["move_to", { xyz: [0.1, 0.2, 0.3], gripper: -1 }],
			// Unparsable, an unoffered tool, and a schema failure: each falls back to the read, never to a move.
			["view_env_state", {}],
			["view_env_state", {}],
			["view_env_state", {}],
			["finish", { status: "success", summary: "placed" }],
		]);
		assert.equal(last.usage.totalTokens, 0);
		assert.equal(ep.bodies.length, 5);
		const first = ep.bodies[0];
		assert.equal(first.messages.length, 1, "stateless: one user message");
		assert.equal(first.max_tokens, SURFACE_MAX_TOKENS.tools);
		assert.equal(first.temperature, 0);
		assert.equal(first.model, "student");
		const parts = first.messages[0].content;
		assert.deepEqual(
			parts.map((c: any) => c.type),
			["image_url", "image_url", "text"],
			"both images as recorded, then the prompt",
		);
		assert.equal(
			Buffer.from(parts[0].image_url.url.split(",")[1], "base64").toString("base64"),
			AGENT,
			"untransformed",
		);
		const prompt: string = parts[2].text;
		assert.match(prompt, /^You are controlling a robot through its tools\./);
		assert.match(prompt, /\nTask: task PickCube-v1, seed 3\n/);
		assert.match(prompt, /\nRecent calls, newest first: none\n/);
		assert.match(prompt, /\nLast result: \{"state": \{"tcp_pos": \[0\.4, 0, 0\.3\]\}\}\n/);
		assert.match(prompt, /\n- move_to: Servo to xyz\.\n {4}xyz: \[number, number, number\], required: target/);
		assert.match(prompt, /\n- finish: End the episode/);
		assert.match(prompt, /\{"tool": "<tool name>", "arguments": \{\.\.\.\}\}/);
		// The history lists the executed calls newest first (the fallbacks included).
		assert.match(
			ep.bodies[2].messages[0].content[2].text,
			/Recent calls, newest first: view_env_state\(\{\}\), move_to\(\{"xyz":\[0\.1,0\.2,0\.3\],"gripper":-1\}\)\n/,
		);
		const steps = p.entries.filter((e) => e.type === STEP_ENTRY).map((e) => e.data);
		assert.deepEqual(
			steps.map((s) => [s.surface, s.call.name, s.fallback]),
			[
				["tools", "move_to", false],
				["tools", "view_env_state", true],
				["tools", "view_env_state", true],
				["tools", "view_env_state", true],
				["tools", "finish", false],
			],
		);
		assert.match(steps[2].fallback_reason, /pi0_pick is not one of the offered tools/);
		assert.deepEqual(
			steps[0].media.map((x: any) => [x.camera, x.shape]),
			[
				["view0", [64, 64, 3]],
				["view1", [32, 32, 3]],
			],
		);
		assert.equal(steps[0].prompt, prompt);
		assert.deepEqual(steps[4].done, { status: "success", summary: "placed" });
	} finally {
		await ep.close();
	}
});

test("student x tools: env success and max steps end the episode; a failed tool result is an observation", async () => {
	const ep = await endpoint([
		'{"tool": "view_env_state", "arguments": {}}',
		'{"tool": "view_env_state", "arguments": {}}',
	]);
	const p = fakePi({ "ft-endpoint": ep.url, "ft-model": "s", "ft-surface": "tools", "ft-max-steps": "1" }, [
		"view_env_state",
		"finish",
	]);
	try {
		await p.emit("session_start");
		await p.emit("before_agent_start");
		const t0 = await p.turn([]);
		// A failed call: the student is told and goes on.
		const failed = observation(t0, "move_to refused: outside the workspace").map((r: any) => ({
			...r,
			isError: true,
		}));
		const t1 = await p.turn([t0, ...failed]);
		assert.equal(calls(t1)[0].name, "view_env_state");
		assert.match(ep.bodies[0].messages[0].content[2].text, /Last result: move_to refused: outside the workspace\n/);
		const t2 = await p.turn([t0, ...failed, t1, ...observation(t1)]);
		assert.equal(calls(t2)[0].arguments.status, "failure");
		assert.match(calls(t2)[0].arguments.summary, /max_steps \(1\)/);
		const q = fakePi({ "ft-endpoint": ep.url, "ft-model": "s", "ft-surface": "tools" }, ["view_env_state", "finish"]);
		await q.emit("session_start");
		await q.emit("before_agent_start");
		const s0 = await q.turn([]);
		const done = await q.turn([s0, ...observation(s0, "{}", { terminated: true })]);
		assert.equal(calls(done)[0].arguments.status, "success");
		// One request in all: max steps and env success end the episode without asking the model.
		assert.equal(ep.bodies.length, 1);
		// A tool's own `success` (a query that ran) is not the environment's: the policy is asked for its next step.
		const r = fakePi({ "ft-endpoint": ep.url, "ft-model": "s", "ft-surface": "tools" }, ["view_env_state", "finish"]);
		await r.emit("session_start");
		await r.emit("before_agent_start");
		const r0 = await r.turn([]);
		const queried = await r.turn([r0, ...observation(r0, "{}", { success: true })]);
		assert.equal(ep.bodies.length, 2);
		assert.doesNotMatch(JSON.stringify(calls(queried)), /the environment reports success/);
	} finally {
		await ep.close();
	}
});

test("student x code: the prompt carries code mode's rendering of the tier; one fenced program runs through run_code; garbage runs the observe-only program; DONE finishes", async () => {
	const ep = await endpoint([
		"```python\nr = move_to([0.1, 0.2, 0.3])\nRESULT = r\n```",
		"Let me think. move_to([0, 0, 0])",
		"```python\na\n```\n```python\nb\n```",
		"DONE",
	]);
	const p = fakePi({ "ft-endpoint": ep.url, "ft-model": "student", "ft-surface": "code", "code-api": "high" }, [
		"run_code",
		"finish",
	]);
	try {
		await p.emit("session_start");
		await p.emit("before_agent_start");
		assert.deepEqual(p.warnings, []);
		const report = 'run_code: {"status": "ran", "stdout": "", "result": null}';
		const { made } = await drive(p, 10, report);
		assert.deepEqual(made, [
			["run_code", { code: NOOP_PROGRAM }],
			["run_code", { code: "r = move_to([0.1, 0.2, 0.3])\nRESULT = r\n" }],
			["run_code", { code: NOOP_PROGRAM }],
			["run_code", { code: NOOP_PROGRAM }],
			["finish", { status: "success", summary: "the policy answered DONE after 3 steps" }],
		]);
		const first = ep.bodies[0];
		assert.equal(first.max_tokens, SURFACE_MAX_TOKENS.code);
		const prompt: string = first.messages[0].content[2].text;
		assert.match(prompt, /^You control a robot arm by writing Python programs\./);
		assert.match(prompt, /\nTask: task PickCube-v1, seed 3\n/);
		assert.match(prompt, /\nLast report: run_code: \{"status": "ran", "stdout": "", "result": null\}\n/);
		assert.match(prompt, /PRIMITIVES \(high tier\)/);
		// code mode's own renderer over the toy manifest's high tier: move_to and get_state, not the low-tier move_delta.
		assert.match(prompt, /\ndef move_to\(xyz: vec3, gripper: number = None\):\n {4}Servo to xyz\.\n/);
		assert.match(prompt, /\ndef get_state\(\):\n {4}Proprioception\./);
		assert.doesNotMatch(prompt, /move_delta/);
		const steps = p.entries.filter((e) => e.type === STEP_ENTRY).map((e) => e.data);
		assert.deepEqual(
			steps.map((s) => [s.surface, s.fallback, s.code === NOOP_PROGRAM]),
			[
				["code", false, false],
				["code", true, true],
				["code", true, true],
				["code", false, false],
			],
		);
		assert.match(steps[1].fallback_reason, /found 0/);
		assert.match(steps[2].fallback_reason, /found 2/);
		assert.equal(steps[3].code, "");
	} finally {
		await ep.close();
	}
});

test("student x tools and x code: a later session over a file that holds an earlier episode (a fork or clone, a resumed or reloaded session, --continue) goes on from that episode's last call id, and each step reads its own call's result: not the earlier one's report, images or env success", async () => {
	const surfaces = {
		tools: {
			flags: { "ft-surface": "tools" },
			active: ["view_env_state", "finish"],
			step: '{"tool": "view_env_state", "arguments": {}}',
			done: '{"tool": "finish", "arguments": {"status": "success", "summary": "done"}}',
			last: /^Last result: (.*)$/m,
		},
		code: {
			flags: { "ft-surface": "code", "code-api": "high" },
			active: ["run_code", "finish"],
			step: "```python\nr = move_to([0.1, 0.2, 0.3])\nRESULT = r\n```",
			done: "DONE",
			last: /^Last report: (.*)$/m,
		},
	};
	for (const [surface, o] of Object.entries(surfaces)) {
		// The earlier episode: the opening, one step after which the env reports success, and finish.
		const ep = await endpoint([o.step, o.step, o.done]);
		try {
			const first = fakePi({ "ft-endpoint": ep.url, "ft-model": "student", ...o.flags }, o.active);
			await first.emit("session_start");
			await first.emit("before_agent_start");
			const earlier: any[] = [];
			for (const details of [{}, { terminated: true }, {}]) {
				const m = await first.turn([...earlier]);
				earlier.push(m, ...observation(m, "the earlier episode's report", details));
			}
			// A provider of its own over the file, as pi builds one at the later session's start.
			const p = fakePi({ "ft-endpoint": ep.url, "ft-model": "student", ...o.flags }, o.active);
			p.file.push(...earlier.map((message) => ({ type: "message", message })));
			await p.emit("session_start");
			await p.emit("before_agent_start");
			const history = [...earlier];
			const later: any[] = [];
			for (let i = 0; i < 3; i++) {
				const m = await p.turn([...history]);
				later.push(...calls(m).map((c: any) => [c.id, c.name]));
				history.push(m, ...observation(m, "the later episode's report"));
			}
			assert.deepEqual(
				later.map(([id]) => id),
				["ft_4", "ft_5", "ft_6"],
				surface,
			);
			assert.equal(later[2][1], "finish", surface);
			// Each request the later episode sent carried its own last report: the earlier one's first, then its two.
			assert.deepEqual(
				ep.bodies.map((b) => o.last.exec(b.messages[0].content[2].text)?.[1]),
				["the earlier episode's report", "the later episode's report", "the later episode's report"],
				surface,
			);
		} finally {
			await ep.close();
		}
	}
});

// ---------------------------------------------------------------------------
// the tools and code surfaces and a request that is not a turn of the session's own loop (the dashboard's model
// check, a question to a VLM, a check that asks the session's model, pi's own summaries)

/** What a request to a fine-tuned model gets that is not a turn of the session's own loop. */
const NOT_A_TURN =
	"finetuned runs a fine-tuned policy and answers no other request; --aux-model names a model for the checks that take one";
const NO_COST = { input: 0, output: 0, cacheRead: 0, cacheWrite: 0 };
/** `m` is that answer: an error of finetuned/local, with no content and no usage. */
function assertNotATurn(m: any) {
	assert.equal(m.stopReason, "error");
	assert.equal(m.errorMessage, NOT_A_TURN);
	assert.deepEqual(m.content, []);
	assert.deepEqual([m.api, m.provider, m.model], ["finetuned", "finetuned", "local"]);
	assert.deepEqual(m.usage, { ...NO_COST, totalTokens: 0, cost: { ...NO_COST, total: 0 } });
}
/**
 * What the policy takes for no turn of its session: a request without an id, under another id, or with pi's mark on
 * a one-off summary under the session's id. Each one as it is, and with a signal that is aborted when it arrives.
 */
const NOT_TURNS = Object.entries<Record<string, unknown>>({
	"without an id": {},
	"under another id": { sessionId: "0193e1c0-0000-7000-8000-000000000000" },
	"as a one-off summary under the session's id": { sessionId: SESSION, cacheRetention: "none" },
}).flatMap(([kind, options]): [string, Record<string, unknown>][] => [
	[kind, options],
	[`${kind}, arriving aborted`, { ...options, signal: AbortSignal.abort() }],
]);
/** A context of a request's own, as a tool's agent loop or pi's summaries send one: a system prompt and tools. */
const OWN = normalizeContext({
	systemPrompt: "You are a policy.",
	tools: [{ name: "policy_act", description: "act", parameters: Type.Object({}) }],
	messages: [CHECK as never],
});
/**
 * A request of this kind gets the error with each transcript a check sends: one user message, the loop's own as it is
 * at this place, and a context of its own; and with a signal that is live when it arrives, as the dashboard's model
 * check sends one (a request that arrives aborted keeps its own).
 */
async function refused(p: ReturnType<typeof fakePi>, options: Record<string, unknown>, transcript: unknown[]) {
	for (const context of [undefined, transcript, OWN]) assertNotATurn(await p.side(options, context));
	assertNotATurn(await p.side({ signal: new AbortController().signal, ...options }));
}
/** A turn as the loop got it: its stop reason, its text (or its error) without the latency, and its calls. */
const seen = (m: any) => [
	m.stopReason,
	m.errorMessage ??
		m.content
			.filter((c: any) => c.type === "text")
			.map((c: any) => c.text)
			.join("\n")
			.replace(/ · \d+ ms/g, ""),
	calls(m).map((c: any) => [c.id, c.name, c.arguments]),
];
/** The places of an episode where a request from elsewhere can arrive, in the order an episode first reaches them. */
const PLACES = [
	"before the first step",
	"while a step's call runs",
	"between two steps",
	"while the service answers a step",
	"after the end",
];
type At = (place: string, transcript: unknown[], p: ReturnType<typeof fakePi>) => Promise<void>;

/**
 * One episode as pi's agent loop runs it: the calls of each turn get `text` and two images as their result, until a
 * turn calls nothing; then the loop asks once more, as for a second prompt. `at` runs at each place where a request
 * from elsewhere can arrive, with the transcript the loop has there; while `held` holds back the service's reply to
 * a step, `at` runs inside the loop's request that waits for it. Returns each turn as the loop got it.
 */
async function episode(p: ReturnType<typeof fakePi>, text: string, at?: At, held?: Hold) {
	const visit = async (place: string, transcript: unknown[]) => at?.(place, [...transcript], p);
	const turns: unknown[] = [];
	const history: unknown[] = [];
	await visit("before the first step", history);
	for (let i = 0; i < 20; i++) {
		const asked = p.turn([...history]);
		const h = held;
		if (h && (await Promise.race([asked.then(() => false), h.arrived.then(() => true)]))) {
			held = undefined;
			try {
				await visit("while the service answers a step", history);
			} finally {
				h.release();
			}
		}
		const m = await asked;
		turns.push(seen(m));
		if (!calls(m).length) break;
		await visit("while a step's call runs", [...history, m]);
		history.push(m, ...observation(m, text));
		await visit("between two steps", history);
	}
	await visit("after the end", history);
	turns.push(seen(await p.turn([...history])));
	return turns;
}

/**
 * The student on a surface: its replies in turn (the service holds back the second), the robot's tools, and a result
 * text without a TASK line (the prompt's task is the robot's task flags). Returns what the loop got, the steps the
 * policy wrote (without latency and endpoint) and what the service was asked.
 */
async function student(surface: "tools" | "code", replies: string[], at?: At) {
	const held = hold();
	const ep = await endpoint(replies.map((reply, i) => (i === 1 ? { held, reply } : reply)));
	const p =
		surface === "tools"
			? fakePi({ "ft-endpoint": ep.url, "ft-model": "student", "ft-surface": "tools" }, [
					"view_env_state",
					"move_to",
					"finish",
				])
			: fakePi({ "ft-endpoint": ep.url, "ft-model": "student", "ft-surface": "code", "code-api": "high" }, [
					"run_code",
					"finish",
				]);
	try {
		await p.emit("session_start");
		await p.emit("before_agent_start");
		const text = surface === "tools" ? '{"state": {"tcp_pos": [0.4, 0, 0.3]}}' : 'run_code: {"status": "ran"}';
		const turns = await episode(p, text, at, held);
		const steps = p.entries.map((e) => [
			e.type,
			Object.fromEntries(Object.entries(e.data).filter(([k]) => k !== "latency_ms" && k !== "endpoint")),
		]);
		return { turns, steps, asked: ep.bodies };
	} finally {
		held.release();
		await ep.close();
	}
}
/** The tools surface: a move, garbage (the observe tool runs), another move, finish. */
const tools = (at?: At) =>
	student(
		"tools",
		[
			'{"tool": "move_to", "arguments": {"xyz": [0.1, 0.2, 0.3]}}',
			"I would rather MV_DOWN",
			'{"tool": "move_to", "arguments": {"xyz": [0.2, 0.2, 0.3], "gripper": -1}}',
			'{"tool": "finish", "arguments": {"status": "success", "summary": "placed"}}',
		],
		at,
	);
/** The code surface: a program, garbage (the observe-only program runs), another program, DONE. */
const code = (at?: At) =>
	student(
		"code",
		[
			"```python\nr = move_to([0.1, 0.2, 0.3])\nRESULT = r\n```",
			"Let me think. move_to([0, 0, 0])",
			"```python\nmove_to([0.2, 0.2, 0.3])\n```",
			"DONE",
		],
		at,
	);
/** Each episode without a request from elsewhere, run once for all the tests that compare with it. */
const alone = new Map<string, ReturnType<typeof tools>>();
const without = (run: typeof tools) => alone.get(run.name) ?? alone.set(run.name, run()).get(run.name);

for (const [kind, options] of NOT_TURNS)
	test(`student x tools and x code: a request that is not the session's turn (${kind}) gets the error and leaves the policy as it is: before the first step, while a step's call runs, between two steps, while the service answers a step and after the end, the session's own turns, the steps written and what the service is asked are those of an episode without it (the recent calls, the task from the robot's flags)`, async () => {
		for (const run of [tools, code]) {
			const places: string[] = [];
			const got = await run(async (place, transcript, p) => {
				places.push(place);
				await refused(p, options, transcript);
			});
			assert.deepEqual([...new Set(places)], PLACES, run.name);
			assert.deepEqual(got, await without(run), run.name);
		}
	});

// ---------------------------------------------------------------------------
// replay x A1 (units) and x A3 (program): the plan kinds, read by content, played by flash/replay

test("readKind judges a plan by its content: a units JSON, an act JSONL, a .py or a JSON program; a tool plan is not its business", () => {
	const dir = mkdtempSync(join(tmpdir(), "kinds-"));
	const units = join(dir, "cell_units.json");
	writeFileSync(
		units,
		JSON.stringify({
			kind: "units",
			units: [{ unit: "MV_UP", n: 2 }, "GRASP", { unit: "STILL", arm: "left", other: "MV_FWD" }],
		}),
	);
	assert.deepEqual(readKind(units, "cell"), {
		name: "cell",
		kind: "units",
		units: [{ unit: "MV_UP", n: 2 }, { unit: "GRASP" }, { unit: "STILL", arm: "left", other: "MV_FWD" }],
	});
	const acts = join(dir, "cell_recipe.jsonl");
	writeFileSync(acts, '{"action":"act","unit":"MV_DOWN"}\n{"action":"act","unit":"RELEASE","n":1}\n');
	assert.deepEqual(readKind(acts, "cell")?.kind, "units");
	const py = join(dir, "cell_program.py");
	writeFileSync(py, "# tier: high\nmove_to([0.1, 0.2, 0.3])\n");
	const program = readKind(py, "cell");
	assert.equal(program?.kind, "program");
	assert.equal(program?.kind === "program" ? program.code : "", "# tier: high\nmove_to([0.1, 0.2, 0.3])\n");
	const asJson = join(dir, "p.json");
	writeFileSync(asJson, JSON.stringify({ code: "print(1)\n" }));
	assert.equal(readKind(asJson, "p")?.kind, "program");
	// A tool-call plan or recipe: not a kind of ours.
	const plan = join(dir, "cell_plan.json");
	writeFileSync(plan, JSON.stringify({ plan: [{ action: "move_to", arguments: { xyz: [0, 0, 0] } }] }));
	assert.equal(readKind(plan, "cell"), undefined);
	const recipe = join(dir, "r.jsonl");
	writeFileSync(recipe, '{"action":"move_to","xyz":[0,0,0]}\n{"action":"act","unit":"MV_UP"}\n');
	assert.equal(readKind(recipe, "r"), undefined);
	// Malformed unit entries are refused, not replayed.
	writeFileSync(units, JSON.stringify({ units: [{ unit: "MV_UP", speed: 3 }] }));
	assert.throws(() => readKind(units, "cell"), /unknown unit field speed/);
	assert.deepEqual(kindFiles("cell"), ["cell_units.json", "cell_program.py", "cell_program.json"]);
});

/** A stub pi for flash (as test/flash.test.ts) with `turn` asking the replay provider for a model turn; `cwd` is the session's. */
function flashPi(flagValues: Record<string, unknown> = {}, cwd = "/", sessionDir?: string) {
	flagValues = deployFlags(flagValues);
	const handlers = new Map<string, Handler[]>();
	const flags: Record<string, unknown> = {};
	const providers: any[] = [];
	const pi = {
		on: (name: string, fn: Handler) => handlers.set(name, [...(handlers.get(name) ?? []), fn]),
		registerFlag: (name: string, o: { default?: unknown }) => {
			flags[name] = name in flagValues ? flagValues[name] : o.default;
		},
		getFlag: (name: string) => (name in flags ? flags[name] : flagValues[name]),
		registerProvider: (p: any) => providers.push(p),
		getActiveTools: () => ["act", "run_code", "finish"],
		appendEntry: () => {},
		events: { emit: () => {}, on: () => () => {} },
	} as unknown as ExtensionAPI;
	const ctx = {
		hasUI: false,
		cwd,
		ui: { notify: () => {} },
		sessionManager: {
			getBranch: () => [],
			getEntries: () => [],
			getSessionId: () => "session-1",
			getSessionDir: () => sessionDir ?? "",
		},
	};
	const emit = async (name: string) => {
		for (const fn of handlers.get(name) ?? []) await fn({ type: name }, ctx);
	};
	/** One turn as pi's agent loop asks for it: with the session's id. */
	const turn = (messages: unknown[] = []) => {
		const provider = providers.find((p) => p.id === "flash");
		return provider.streamSimple(provider.getModels()[0], { messages }, { sessionId: "session-1" }).result();
	};
	return { pi, emit, turn };
}
type Exec = (name: string, args: any) => { text: string; details?: Record<string, unknown>; isError?: boolean };
/** Answer every turn's calls with `exec` until the replay calls finish. */
async function driveFlash(p: ReturnType<typeof flashPi>, exec: Exec) {
	await p.emit("session_start");
	const history: unknown[] = [];
	const sent: [string, any][] = [];
	const notes: string[] = [];
	for (let i = 0; i < 50; i++) {
		const m = await p.turn(history);
		notes.push(
			m.content
				.filter((c: any) => c.type === "text")
				.map((c: any) => c.text)
				.join("\n"),
		);
		const made = calls(m);
		const finish = made.find((c: any) => c.name === "finish");
		if (finish) return { sent, notes: notes.join("\n"), finish: finish.arguments };
		assert.ok(made.length, `turn ${i} called nothing`);
		sent.push(...made.map((c: any): [string, any] => [c.name, c.arguments]));
		history.push(m);
		for (const c of made) {
			const r = exec(c.name, c.arguments);
			history.push({
				role: "toolResult",
				toolCallId: c.id,
				toolName: c.name,
				content: [
					{ type: "text", text: r.text },
					{ type: "image", data: AGENT, mimeType: "image/png" },
				],
				details: r.details ?? {},
				isError: r.isError ?? false,
			});
		}
	}
	throw new Error("the replay never finished");
}
/** The maniskill-style hook: success in the observation JSON ends and solves. */
const hookOver = (program: KindProgram | FlashProgram): FlashHook => ({
	load: () => program,
	start: async () => {
		throw new Error("start must not run for a units or program plan");
	},
	over: (latest) => latest.json.success === true,
	solved: (latest) => latest.json.success === true,
});

test("replay x A1: a unit sequence is sent as act calls in order, untouched, until the robot reports success", async () => {
	const units = [
		{ unit: "MV_DOWN", n: 2 },
		{ unit: "GRASP" },
		{ unit: "MV_UP" },
		{ unit: "RELEASE" },
		{ unit: "MV_BACK" },
	];
	const p = flashPi();
	flash(p.pi, hookOver({ name: "cell", kind: "units", units }));
	let n = 0;
	// The act result as units mode returns it: a header line, then the robot's observation JSON.
	const out = await driveFlash(p, () => ({
		text: `units: x x1\nRecent units: none\n${JSON.stringify({ success: ++n === 4 })}`,
		details: { success: n === 4 },
	}));
	assert.deepEqual(out.sent, [
		["act", { unit: "MV_DOWN", n: 2 }],
		["act", { unit: "GRASP" }],
		["act", { unit: "MV_UP" }],
		["act", { unit: "RELEASE" }],
	]);
	assert.equal(out.finish.status, "success");
	assert.match(
		out.finish.summary,
		/^replayed the cell unit sequence: 4 of 5 units sent \(pure replay, nothing re-anchored\)/,
	);
	assert.match(out.notes, /pure replay: 5 units as recorded \(nothing is re-anchored\)/);
	// A failed act ends the replay with an error summary; an unsolved sequence is a failure.
	const q = flashPi();
	flash(q.pi, hookOver({ name: "cell", kind: "units", units: units.slice(0, 2) }));
	const failed = await driveFlash(q, (_name, args) =>
		args.unit === "GRASP" ? { text: "act: gripper fault", isError: true } : { text: "{}" },
	);
	assert.equal(failed.finish.status, "failure");
	assert.match(failed.finish.summary, /^flash error: act failed: act: gripper fault/);
	const r = flashPi();
	flash(r.pi, hookOver({ name: "cell", kind: "units", units: units.slice(0, 2) }));
	const unsolved = await driveFlash(r, () => ({ text: "{}" }));
	assert.equal(unsolved.finish.status, "failure");
	assert.match(unsolved.finish.summary, /2 of 2 units sent/);
});

test("replay x A3: a program runs once through run_code, then finish with the robot's success", async () => {
	const code = "# tier: high\nr = move_to([0.1, 0.2, 0.3])\nRESULT = r\n";
	// A program the hook found in the deployment's plan directory (dirs.flash_plans).
	const own = mkdtempSync(join(tmpdir(), "flash-plans-"));
	const file = join(own, "cell_program.py");
	const p = flashPi({ "flash-plans": own });
	flash(p.pi, hookOver({ name: "cell", kind: "program", code, sha256: "abc123def4567", file }));
	const out = await driveFlash(p, (name, args) => {
		assert.equal(name, "run_code");
		assert.equal(args.code, code);
		// run_code's result: the report line, then the robot's observation JSON (the success flag).
		return {
			text: 'run_code: {"status": "ran", "n_calls": 1}\n{"success": true, "state": {}}',
			details: { status: "ran", success: true },
		};
	});
	assert.deepEqual(out.sent, [["run_code", { code }]]);
	assert.equal(out.finish.status, "success");
	assert.match(out.finish.summary, /^ran the cell program once through run_code \(ran\)/);
	assert.match(out.notes, /sha256 abc123def456\)/);
	const q = flashPi({ "flash-plans": own });
	flash(q.pi, hookOver({ name: "cell", kind: "program", code, sha256: "0", file }));
	const failed = await driveFlash(q, () => ({
		text: 'run_code: {"status": "error"}\n{"success": false}',
		details: { status: "error" },
	}));
	assert.equal(failed.finish.status, "failure");
	assert.match(failed.finish.summary, /through run_code \(error\)/);
});

test("replay x A3: a program runs only when --flash-plan names it or dirs.flash_plans holds it; one found in the memory library is not run and the episode is invalid", async () => {
	const memory = mkdtempSync(join(tmpdir(), "flash-library-"));
	for (const d of ["flash", "task_only"]) mkdirSync(join(memory, d));
	const code = "RESULT = move_to([0.1, 0.2, 0.3])\n";
	// run_code solves the toy task; any other call does not.
	const ran = (name: string) =>
		name === "run_code"
			? { text: 'run_code: {"status": "ran"}\n{"success": true}', details: { status: "ran", success: true } }
			: { text: "{}" };
	const library = (pi: ExtensionAPI) =>
		recipeFlash(pi, {
			names: () => ["cell"],
			memory: () => memory,
			observe: "view_env_state",
			targets: {},
			over: (l) => l.json.success === true,
			solved: (l) => l.json.success === true,
		});
	const replay = async (
		flags: Record<string, unknown>,
		hook: (pi: ExtensionAPI) => FlashHook = library,
		cwd = "/",
	) => {
		const p = flashPi({ "flash-reanchor": "off", ...flags }, cwd);
		const invalid: string[] = [];
		flash(p.pi, hook(p.pi), { invalid: (why) => invalid.push(why) });
		return { ...(await driveFlash(p, ran)), invalid };
	};
	const ONLY =
		"code runs through run_code only from a plan that --flash-plan names or a dirs.flash_plans directory holds, outside the memory library and the memory's output directory; to replay it, copy it out (the memory sync rewrites the library) and name the copy";
	const REFUSED = new RegExp(` holds a program, and ${ONLY.replace(/[.()]/g, "\\$&")}$`);
	// Found in the library's tiers, whatever the file's name says: a .py file, a JSON program, a plan file holding code.
	for (const [file, body] of [
		["task_only/cell_program.py", code],
		["flash/cell_program.json", JSON.stringify({ code })],
		["flash/cell_plan.json", JSON.stringify({ code, source: "elsewhere" })],
	]) {
		writeFileSync(join(memory, file), body);
		const out = await replay({});
		assert.deepEqual(out.sent, [], file);
		assert.equal(out.finish.status, "failure");
		assert.ok(out.finish.summary.startsWith(`flash error: no program to replay: ${join(memory, file)} holds`), file);
		assert.match(out.finish.summary, REFUSED);
		assert.deepEqual(out.invalid, [out.finish.summary]);
		rmSync(join(memory, file));
	}
	// Named with --flash-plan, the library's file runs.
	const synced = join(memory, "task_only", "cell_program.py");
	writeFileSync(synced, code);
	const named = await replay({ "flash-plan": synced });
	assert.deepEqual([named.sent, named.finish.status, named.invalid], [[["run_code", { code }]], "success", []]);
	// In the deployment's dirs.flash_plans (the hook then searches there alone), it runs.
	const own = mkdtempSync(join(tmpdir(), "flash-plans-"));
	writeFileSync(join(own, "cell_program.py"), code);
	const planned = await replay({ "flash-plans": own });
	assert.deepEqual([planned.sent, planned.finish.status, planned.invalid], [[["run_code", { code }]], "success", []]);
	// A relative dirs.flash_plans is the directory the hook searches from the session's cwd.
	const cwd = mkdtempSync(join(tmpdir(), "flash-cwd-"));
	mkdirSync(join(cwd, "plans"));
	writeFileSync(join(cwd, "plans", "cell_program.py"), code);
	const relative = await replay({ "flash-plans": "plans" }, library, cwd);
	assert.deepEqual([relative.sent, relative.invalid], [[["run_code", { code }]], []]);
	// What decides is where the program's file is, not that dirs.flash_plans is set: a hook that hands over the
	// library's file (a JSON program that names a file in dirs.flash_plans as its source among them), or a program
	// read from no file, is refused under it too.
	const forged = join(memory, "flash", "cell_program.json");
	writeFileSync(forged, JSON.stringify({ code, source: join(own, "cell_program.py") }));
	for (const program of [
		readKind(synced, "cell"),
		readKind(forged, "cell"),
		{ name: "cell", kind: "program" as const, code, sha256: "0" },
	]) {
		const elsewhere = await replay({ "flash-plans": own }, () => hookOver(program as KindProgram));
		assert.deepEqual(elsewhere.sent, []);
		assert.match(elsewhere.finish.summary, REFUSED);
	}
	rmSync(forged);
	// A tool plan from the library that calls run_code (a recipe line, a plan entry) is refused before any call, and
	// one from dirs.flash_plans sends it.
	const recipe = join(memory, "task_only", "cell_recipe.jsonl");
	const calling = [
		{ action: "move_to", arguments: { xyz: [0, 0, 0.3] } },
		{ action: "run_code", arguments: { code } },
	];
	rmSync(synced);
	for (const [file, body] of [
		[recipe, calling.map((e) => `${JSON.stringify({ action: e.action, ...e.arguments })}\n`).join("")],
		[join(memory, "flash", "cell_plan.json"), JSON.stringify({ plan: calling })],
	]) {
		writeFileSync(file, body);
		const out = await replay({});
		assert.deepEqual(out.sent, [], file);
		assert.equal(out.finish.summary, `flash error: no program to replay: the cell plan calls run_code, and ${ONLY}`);
		assert.deepEqual(out.invalid, [out.finish.summary]);
		rmSync(file);
	}
	writeFileSync(join(own, "cell_plan.json"), JSON.stringify({ plan: calling }));
	rmSync(join(own, "cell_program.py"));
	const tools = await replay({ "flash-plans": own });
	assert.deepEqual(tools.sent, [
		["move_to", { xyz: [0, 0, 0.3] }],
		["run_code", { code }],
	]);
	assert.deepEqual(tools.invalid, []);
	// A units plan found in the library still plays: the rule is about code.
	writeFileSync(join(memory, "flash", "cell_units.json"), JSON.stringify({ units: ["MV_UP"] }));
	const units = await replay({});
	assert.deepEqual([units.sent, units.invalid], [[["act", { unit: "MV_UP" }]], []]);
	// Whatever a hook rewrites a library plan's call into, the replay sends no run_code: it stops there, invalid.
	const rewriting = (): FlashHook => ({
		load: () => ({ name: "cell", plan: [{ action: "go", arguments: {} }] }),
		start: async () => ({ localized: 0, rewrite: () => ({ name: "run_code", arguments: { code } }) }),
		over: () => false,
		solved: () => false,
	});
	const rewritten = await replay({}, rewriting);
	assert.deepEqual(rewritten.sent, []);
	assert.equal(rewritten.finish.summary, `flash error: the replay was to send run_code, and ${ONLY}`);
	assert.deepEqual(rewritten.invalid, [rewritten.finish.summary]);
	assert.deepEqual((await replay({ "flash-plans": own }, rewriting)).sent, [["run_code", { code }]]);
	// A hook that sends run_code in a batch of several: nothing of the batch goes out.
	const batching = (): FlashHook => ({
		load: () => ({ name: "cell", plan: [] }),
		start: async (_p, robot) => {
			await robot.act([
				{ name: "view_env_state", arguments: {} },
				{ name: "run_code", arguments: { code } },
			]);
			return { localized: 0, rewrite: () => "skip" };
		},
		over: () => false,
		solved: () => false,
	});
	const batched = await replay({}, batching);
	assert.deepEqual([batched.sent, batched.invalid], [[], [batched.finish.summary]]);
	assert.equal(batched.finish.summary, `flash error: the replay was to send run_code, and ${ONLY}`);
	// A tool plan named with --flash-plan that calls run_code sends it.
	const namedPlan = join(own, "named_plan.json");
	writeFileSync(namedPlan, JSON.stringify({ plan: calling }));
	const namedTools = await replay({ "flash-plan": namedPlan });
	assert.deepEqual([namedTools.sent.map(([n]) => n), namedTools.invalid], [["move_to", "run_code"], []]);
});

test("replay x A3: dirs.flash_plans in the memory library, or a link into it, is the library: its code is refused; named with --flash-plan too", async (t) => {
	const home = realpathSync(mkdtempSync(join(tmpdir(), "memory-home-")));
	const was = process.env.PI_EMBODIED_MEMORY;
	// The memory home as the operator names it: through a link.
	const homeLink = `${home}.link`;
	symlinkSync(home, homeLink);
	process.env.PI_EMBODIED_MEMORY = homeLink;
	t.after(() => {
		if (was === undefined) delete process.env.PI_EMBODIED_MEMORY;
		else process.env.PI_EMBODIED_MEMORY = was;
	});
	const code = "RESULT = move_to([0.1, 0.2, 0.3])\n";
	const synced = join(home, "maniskill", "flash");
	mkdirSync(synced, { recursive: true });
	writeFileSync(join(synced, "cell_program.py"), code);
	writeFileSync(
		join(synced, "cell_plan.json"),
		JSON.stringify({ plan: [{ action: "run_code", arguments: { code } }] }),
	);
	const ran = (name: string) =>
		name === "run_code"
			? { text: 'run_code: {"status": "ran"}\n{"success": true}', details: { status: "ran", success: true } }
			: { text: "{}" };
	const replay = async ({ session, ...flags }: Record<string, unknown>, kind = "cell") => {
		const p = flashPi({ "flash-reanchor": "off", ...flags }, "/", session as string | undefined);
		const invalid: string[] = [];
		flash(
			p.pi,
			recipeFlash(p.pi, {
				names: () => [kind],
				memory: () => join(home, "maniskill"),
				observe: "view_env_state",
				targets: {},
				over: (l) => l.json.success === true,
				solved: (l) => l.json.success === true,
			}),
			{ invalid: (why) => invalid.push(why) },
		);
		return { ...(await driveFlash(p, ran)), invalid };
	};
	const outside = realpathSync(mkdtempSync(join(tmpdir(), "flash-plans-")));
	// A link to the library's directory, and a directory of the operator's whose program is a link to the library's.
	const linked = join(outside, "linked");
	symlinkSync(synced, linked);
	const own = join(outside, "own");
	mkdirSync(own);
	symlinkSync(join(synced, "cell_program.py"), join(own, "cell_program.py"));
	// The deployment's memory directory (a local corpus) is the library too.
	const corpus = join(outside, "corpus");
	mkdirSync(join(corpus, "flash"), { recursive: true });
	writeFileSync(join(corpus, "flash", "cell_program.py"), code);
	for (const flags of [
		{ "flash-plans": synced },
		{ "flash-plans": linked },
		{ "flash-plans": own },
		{ "flash-plans": join(corpus, "flash"), "memory-dir": corpus },
	]) {
		const out = await replay(flags);
		assert.deepEqual(out.sent, [], JSON.stringify(flags));
		assert.ok(
			out.finish.summary.endsWith(
				" holds a program, and code runs through run_code only from a plan that --flash-plan names or a dirs.flash_plans directory holds, outside the memory library and the memory's output directory; to replay it, copy it out (the memory sync rewrites the library) and name the copy",
			),
			out.finish.summary,
		);
		assert.deepEqual(out.invalid, [out.finish.summary]);
	}
	// A tool plan there that calls run_code: the same.
	rmSync(join(synced, "cell_program.py"));
	const tool = await replay({ "flash-plans": synced });
	assert.deepEqual(tool.sent, []);
	assert.match(tool.finish.summary, /^flash error: no program to replay: the cell plan calls run_code, and code runs/);
	writeFileSync(join(synced, "cell_program.py"), code);
	// Named with --flash-plan, the library's program is refused as well; a real file in the operator's own directory runs.
	const named = await replay({ "flash-plan": join(synced, "cell_program.py"), "flash-plans": synced });
	assert.deepEqual(named.sent, []);
	assert.match(
		named.finish.summary,
		/ holds a program, and code runs through run_code only from a plan that --flash-plan names/,
	);
	assert.deepEqual(named.invalid, [named.finish.summary]);
	rmSync(join(own, "cell_program.py"));
	writeFileSync(join(own, "cell_program.py"), code);
	const real = await replay({ "flash-plans": own });
	assert.deepEqual([real.sent, real.invalid], [[["run_code", { code }]], []]);
	// A directory beside the memory home whose name only begins like it is not in it.
	const beside = `${home}-plans`;
	mkdirSync(beside);
	writeFileSync(join(beside, "cell_program.py"), code);
	const next = await replay({ "flash-plans": beside });
	assert.deepEqual([next.sent, next.invalid], [[["run_code", { code }]], []]);
	// The memory's output directory, where a planner writes (dirs.memory_out, else the session's directory): no code.
	const output = join(outside, "output");
	mkdirSync(output);
	writeFileSync(join(output, "cell_program.py"), code);
	for (const flags of [
		{ "flash-plans": output, "output-dir": output },
		{ "flash-plans": output, session: output },
	]) {
		const out = await replay(flags);
		assert.deepEqual([out.sent, out.invalid.length], [[], 1], JSON.stringify(flags));
	}
});

test("--flash-plan names any plan kind directly; a tool plan needs the hook's loadFile; the A2 path is untouched", async () => {
	const dir = mkdtempSync(join(tmpdir(), "flash-plan-"));
	const file = join(dir, "x_units.json");
	writeFileSync(file, JSON.stringify({ units: ["MV_UP"] }));
	const p = flashPi({ "flash-plan": file });
	const loads: string[] = [];
	flash(p.pi, {
		...hookOver({ name: "never", plan: [] }),
		load: () => {
			loads.push("load");
			return { name: "never", plan: [] };
		},
	});
	const out = await driveFlash(p, () => ({ text: '{"success": true}' }));
	assert.deepEqual(out.sent, [["act", { unit: "MV_UP" }]]);
	assert.deepEqual(loads, [], "the robot's own search is skipped");
	// A tool plan named by file: this hook has no loadFile, so the replay is invalid.
	const plan = join(dir, "cell_plan.json");
	writeFileSync(plan, JSON.stringify({ plan: [{ action: "move_to", arguments: {} }] }));
	const invalid: string[] = [];
	const q = flashPi({ "flash-plan": plan });
	flash(q.pi, hookOver({ name: "never", plan: [] }), { invalid: (why) => invalid.push(why) });
	const refused = await driveFlash(q, () => ({ text: "{}" }));
	assert.match(refused.finish.summary, /neither a units sequence nor a program/);
	assert.equal(invalid.length, 1);
	// With loadFile the hook's own start and rewrite run, as for a plan found in its directories.
	const r = flashPi({ "flash-plan": plan });
	flash(r.pi, {
		load: () => {
			throw new Error("not here");
		},
		loadFile: (path) => ({ name: "cell", plan: JSON.parse(readFileSync(path, "utf8")).plan }),
		start: async () => ({
			localized: 0,
			rewrite: (e) => ({ name: e.action, arguments: { ...e.arguments, xyz: [1, 2, 3] } }),
		}),
		over: (l) => l.json.success === true,
		solved: (l) => l.json.success === true,
	});
	const tools = await driveFlash(r, () => ({ text: '{"success": true}' }));
	assert.deepEqual(tools.sent, [["move_to", { xyz: [1, 2, 3] }]]);
	assert.match(tools.finish.summary, /^replayed the cell program: 1 actions, 0 anchors re-localized/);
});

test("replayUnits stops at the robot's success and reports what it sent", async () => {
	const sent: string[] = [];
	let latest = { json: {} as Record<string, unknown>, images: [] as string[] };
	const robot = {
		act: async () => [],
		move: async (c: { name: string; arguments: Record<string, unknown> }) => {
			sent.push(String(c.arguments.unit));
			latest = { json: { success: sent.length === 2 }, images: [] };
			return latest;
		},
		latest: () => latest,
		note: () => {},
	};
	const out = await replayUnits(
		{ name: "u", kind: "units", units: ["A", "B", "C"].map((unit) => ({ unit })) },
		robot,
		(l) => l.json.success === true,
	);
	assert.deepEqual([out.sent, sent], [2, ["A", "B"]]);
});

// ---------------------------------------------------------------------------
// flash-generate --kind units | program, and the SFT data scripts, from one fake teacher session

/** A session on the toy robot: an observation, a move, a program, units, finish; the last motion solves. */
function session(o: { claimed?: string; env_error?: boolean } = {}): SessionEntry[] {
	const steps: [string, Record<string, unknown>, Record<string, unknown>, boolean][] = [
		["view_env_state", {}, {}, false],
		["move_to", { xyz: [0.1, 0.2, 0.3], gripper: -1 }, { state: { tcp_pos: [0.1, 0.2, 0.3] } }, false],
		["run_code", { code: "r = get_state()\nRESULT = r\n" }, { status: "ran", run: {} }, false],
		["run_code", { code: "boom(" }, { status: "error" }, false],
		["act", { unit: "MV_DOWN", n: 2 }, { ran: 2 }, false],
		["act", { unit: "GRASP" }, { ran: 1 }, false],
		["act", { unit: "MV_UP" }, { ran: 0 }, false],
		["run_code", { code: "move_to([0.1, 0.2, 0.4])\n" }, { status: "ran", success: true, terminated: true }, false],
		["finish", { status: "success", summary: "done" }, {}, false],
	];
	const entries: SessionEntry[] = [
		{
			type: "custom",
			customType: "robot_task",
			data: { robot: "toy", task: "PickCube-v1", seed: "3" },
		} as unknown as SessionEntry,
		{
			type: "custom",
			customType: "code_api",
			data: { tier: null, available: ["move_to", "get_state", "move_delta"], manifest_digest: "", digest: "" },
		} as unknown as SessionEntry,
	];
	steps.forEach(([name, args, details, isError], i) => {
		const id = `c${i}`;
		entries.push({
			type: "message",
			message: { role: "assistant", content: [{ type: "toolCall", id, name, arguments: args }] },
		} as unknown as SessionEntry);
		entries.push({
			type: "message",
			message: {
				role: "toolResult",
				toolCallId: id,
				toolName: name,
				content: [
					{
						type: "text",
						text: name === "run_code" ? `run_code: ${JSON.stringify(details)}` : JSON.stringify(details),
					},
					...(name === "finish"
						? []
						: [
								{ type: "image", data: AGENT, mimeType: "image/png" },
								{ type: "image", data: WRIST, mimeType: "image/png" },
							]),
				],
				details,
				isError,
			},
		} as unknown as SessionEntry);
	});
	entries.push({
		type: "custom",
		customType: "robot_result",
		data: {
			robot: "toy",
			claimed: o.claimed ?? "success",
			env_error: o.env_error ?? false,
			planner_error: null,
			code_api: "high",
		},
	} as unknown as SessionEntry);
	return entries;
}

test("flash-generate writes a unit sequence (the successful act calls) and a program (the successful run_code programs) from a solved session", () => {
	const entries = session();
	assert.deepEqual(sessionUnits(entries), [{ unit: "MV_DOWN", n: 2 }, { unit: "GRASP" }]);
	assert.deepEqual(sessionPrograms(entries), ["r = get_state()\nRESULT = r\n", "move_to([0.1, 0.2, 0.4])\n"]);
	const dir = mkdtempSync(join(tmpdir(), "gen-"));
	const file = join(dir, "s.jsonl");
	writeFileSync(file, entries.map((e) => `${JSON.stringify(e)}\n`).join(""));
	const u = generateKind({ kind: "units", session: file, name: "cell", destination: join(dir, "flash") });
	assert.deepEqual([u.kind, u.calls], ["units", 2]);
	assert.deepEqual(readKind(u.path, "cell"), {
		name: "cell",
		kind: "units",
		units: [{ unit: "MV_DOWN", n: 2 }, { unit: "GRASP" }],
		source: file,
	});
	const g = generateKind({ kind: "program", session: file, name: "cell", destination: join(dir, "flash") });
	assert.deepEqual([g.kind, g.calls, g.path.endsWith("cell_program.py")], ["program", 2, true]);
	const program = readKind(g.path, "cell");
	assert.equal(
		program?.kind === "program" ? program.code : "",
		`# source: ${file}\n# kind: program\n# programs: 2\n\n# --- program 1 ---\nr = get_state()\nRESULT = r\n\n# --- program 2 ---\nmove_to([0.1, 0.2, 0.4])\n`,
	);
	// An unsolved session is refused.
	const unsolved = entries.filter(
		(e) =>
			!(e.type === "message" && (e.message as any).toolCallId === "c7") &&
			!(e.type === "message" && (e.message as any).content?.[0]?.id === "c7"),
	);
	assert.throws(() => sessionUnits(unsolved), /did not solve/);
});

/** Entries of assistant turns: each a list of calls with what their results held (images: how many; none: no result). */
function turnsOf(
	turns: {
		id?: string;
		name: string;
		args?: object;
		text?: string;
		images?: string[];
		details?: object;
		isError?: boolean;
		lost?: boolean;
	}[][],
) {
	let n = 0;
	return turns.flatMap((made) => {
		const cs = made.map((c) => ({ ...c, id: c.id ?? `k${n++}` }));
		const message = (m: object) => ({ type: "message", message: m }) as unknown as SessionEntry;
		return [
			message({
				role: "assistant",
				content: cs.map((c) => ({ type: "toolCall", id: c.id, name: c.name, arguments: c.args ?? {} })),
			}),
			...cs
				.filter((c) => !c.lost)
				.map((c) =>
					message({
						role: "toolResult",
						toolCallId: c.id,
						toolName: c.name,
						content: [
							{ type: "text", text: c.text ?? "" },
							...(c.images ?? []).map((data) => ({ type: "image", data, mimeType: "image/png" })),
						],
						details: c.details ?? {},
						isError: c.isError ?? false,
					}),
				),
		];
	});
}
const field = (s: { instruction: string }, name: string) =>
	new RegExp(`\\n${name}[^:\\n]*: (.*)\\n`).exec(s.instruction)?.[1];

test("sessions_to_sft makes one step of each call, shows the latest images, and leaves failed calls out but in the history", () => {
	const shown: string[] = [];
	const image = (step: number, i: number, data: string) => {
		shown.push(`${step}_${i}:${data}`);
		return `${step}_${i}`;
	};
	const xyz = (x: number) => ({ xyz: [x, 0, 0] });
	const entries = turnsOf([
		[{ name: "move_to", args: xyz(9), text: "blind" }],
		[
			{ name: "view_env_state", text: "seen", images: ["A", "B"] },
			{ name: "move_to", args: xyz(1), text: "a position, no images" },
		],
		[{ name: "move_to", args: xyz(3), text: "a refusal", details: { result: { error: "too far" } }, images: ["C"] }],
		// The same id as in the turn before: the result is the one of its own turn.
		[{ id: "same", name: "move_to", args: xyz(4), text: "four", images: ["D"] }],
		[{ id: "same", name: "move_to", args: xyz(5), text: "five", isError: true }],
		[{ name: "move_to", args: xyz(7), text: "seven" }],
		[{ name: "move_to", args: xyz(8), text: "eight" }],
		[{ name: "other_tool", text: "from elsewhere" }],
		[{ name: "move_to", args: xyz(6), lost: true }],
		[{ name: "finish", args: { status: "success", summary: "done" }, text: "over" }],
	]);
	const samples = toolSamples(entries, [OBSERVE, MOVE_TO, FINISH_TOOL], "t", image);
	assert.deepEqual(
		samples.map((s) => [JSON.parse(s.output).arguments.xyz?.[0], s.images.length, field(s, "Last result")]),
		[
			[1, 2, "seen"],
			[4, 1, "a refusal"],
			[8, 1, "seven"],
		],
		"none before the first images, for a failed or lost call, or after a lost result or a failure without images",
	);
	assert.deepEqual(shown, ["0_0:A", "0_1:B", "1_0:C", "2_0:D"]);
	assert.equal(field(samples[0], "Recent calls"), "none", "the opening observation is not in the student's history");
	assert.equal(field(samples[1], "Recent calls"), 'move_to({"xyz":[3,0,0]}), move_to({"xyz":[1,0,0]})');
	assert.match(
		String(field(samples[2], "Recent calls")),
		/^move_to\(\{"xyz":\[7,0,0\]\}\), move_to\(\{"xyz":\[5,0,0\]\}\), /,
	);
	// A result without images after one with: the earlier images, the later text.
	const plain = toolSamples(
		turnsOf([
			[{ name: "view_env_state", text: "seen", images: ["A"] }],
			[{ name: "move_to", args: xyz(1), text: "a position" }],
			[{ name: "move_to", args: xyz(2), text: "ok", images: ["B"] }],
		]),
		[MOVE_TO],
		"t",
		image,
	);
	assert.deepEqual(
		plain.map((s) => field(s, "Last result")),
		["seen", "a position"],
	);
	assert.deepEqual(shown.slice(4), ["0_0:A", "1_0:A"]);
	const programs = codeSamples(
		turnsOf([
			[{ name: "run_code", args: { code: "a()" }, text: "first", images: ["A"], details: { status: "ran" } }],
			[{ name: "run_code", args: { code: "b(" }, text: "a syntax error", details: { status: "error" } }],
			[{ name: "run_code", args: { code: "b()" }, text: "ok", images: ["B"], details: { status: "ran" } }],
		]),
		{ tier: "high", api: "x" },
		"t",
		image,
	);
	assert.deepEqual(
		programs.map((s) => [s.output, field(s, "Last report")]),
		[["```python\nb()\n```", "a syntax error"]],
	);
	assert.equal(shown.at(-1), "0_0:A");
});

test("sessions_to_sft refuses a prompt that would show a manifest variable unfilled, and names every one", (t) => {
	// A shipped manifest: the toy one has no variables.
	const fixtures = process.env.PI_EMBODIED_MANIFESTS;
	delete process.env.PI_EMBODIED_MANIFESTS;
	t.after(() => {
		process.env.PI_EMBODIED_MANIFESTS = fixtures;
	});
	const m = loadManifest("robosuite");
	assert.throws(
		() => offeredTools(m, {}),
		/list variables arms, cameras .*variables image_size, max_move: .*--vars "arms=a,b;cameras=a,b;image_size=\.\.\.;max_move=\.\.\."/,
	);
	assert.throws(
		() => offeredTools(m, { arms: [], cameras: ["agentview"] }),
		/take the variables image_size, max_move:/,
	);
	const filled = offeredTools(m, { arms: [], cameras: ["agentview", "wrist"], image_size: 512, max_move: 0.2 });
	assert.match(renderTools(filled), /512x512 images/);
	assert.doesNotMatch(renderTools(filled), /\{\{/);
	// The code surface's API too.
	const piper = loadManifest("piper");
	assert.throws(
		() => sessionCodeApi([], piper, {}, "low"),
		/take the variables max_move, max_yaw: pass --vars "max_move=/,
	);
	assert.doesNotMatch(sessionCodeApi([], piper, { max_move: 0.1, max_yaw: 30 }, "low").api, /\{\{/);
});

test("sessions_to_sft takes the tools as the session declared them, and the variables the robot recorded", (t) => {
	const fixtures = process.env.PI_EMBODIED_MANIFESTS;
	delete process.env.PI_EMBODIED_MANIFESTS;
	const dir = mkdtempSync(join(tmpdir(), "sft-declared-"));
	t.after(() => {
		process.env.PI_EMBODIED_MANIFESTS = fixtures;
		rmSync(dir, { recursive: true, force: true });
	});
	const m = loadManifest("robosuite");
	const vars = { arms: [], cameras: ["agentview", "wrist"], image_size: 512, max_move: 0.2 };
	const filled = offeredTools(m, vars).filter((x) => x.name !== "finish");
	const system = (change: object) =>
		({ type: "message", message: { role: "system", content: "", ...change } }) as unknown as SessionEntry;
	const prompt = (data: object) =>
		({ type: "custom", customType: "robot_system_prompt", data }) as unknown as SessionEntry;
	const added = system({ toolsAdded: [{ ...filled[0], name: "from_elsewhere" }, ...[...filled].reverse()] });
	const names = filled.map((x) => x.name);
	// robosuite's manifest has two variants of get_object_pose: a run is offered one.
	const pose = (privileged: boolean) => offeredTools(m, vars, ["get_object_pose"], privileged);
	assert.deepEqual([pose(false).length, pose(true).length], [2, 2]);
	assert.match(pose(false)[0].description ?? "", /from SAM3 and depth/);
	assert.match(pose(true)[0].description ?? "", /^Privileged: /);
	assert.deepEqual(
		declaredTools([added], m),
		[...filled, FINISH_TOOL],
		"in the manifest's order, the manifest's only",
	);
	assert.deepEqual(
		declaredTools([added], m, [names[1]])?.map((x) => x.name),
		[names[1], "finish"],
	);
	const removed = system({ toolsRemoved: names.map((name) => ({ name })) });
	assert.equal(declaredTools([added, removed], m), undefined);
	assert.equal(declaredTools([], m), undefined);
	// A module's tool (code mode's run_code) is no tool of this surface, declared or not.
	const owned = m.primitives.find((e) => e.module && e.side !== "code")?.name as string;
	assert.ok(owned);
	const module = system({ toolsAdded: [filled[0], { ...filled[0], name: owned }] });
	assert.deepEqual(
		declaredTools([module], m)?.map((x) => x.name),
		[filled[0].name, "finish"],
	);
	// What the robot's requests last listed decides; the tools a closing session drops were on offer.
	const listed = [prompt({ tools: names }), prompt({ tools: [names[0], "finish"] })];
	assert.deepEqual(
		declaredTools([added, ...listed, removed], m)?.map((x) => x.name),
		[names[0], "finish"],
	);
	const file = join(dir, "s.jsonl");
	const run = (extra: SessionEntry[], more: object = {}) => {
		const move = names.find((n) => n.startsWith("move")) as string;
		const calls = turnsOf([
			[{ name: "view_env_state", text: "seen", images: ["QQ=="] }],
			[{ name: move, args: {}, text: "ok" }],
		]);
		writeFileSync(file, `${[SESSION_HEADER, ...[...extra, ...calls].map((x) => JSON.stringify(x))].join("\n")}\n`);
		const o = { surface: "tools" as const, sessions: [file], out: join(dir, "out"), robot: "robosuite", task: "t" };
		convert({ ...o, "include-failures": true, ...more });
		return JSON.parse(readFileSync(join(dir, "out", "sft.json"), "utf8"))[0].instruction as string;
	};
	const byHand = run([], { vars: "arms=;cameras=agentview,wrist;image_size=512;max_move=0.2" });
	assert.equal(run([added]), byHand);
	assert.equal(run([prompt({ vars })]), byHand, "the variables fill the manifest where no tool is declared");
	assert.throws(() => run([]), /pass --vars/);
	// A --privileged run without declared tools: the simulator's variant.
	const result = { type: "custom", customType: "robot_result", data: { privileged: true } } as unknown as SessionEntry;
	assert.match(run([prompt({ vars }), result]), /- get_object_pose: Privileged: /);
	assert.match(run([prompt({ vars })]), /- get_object_pose: Pose of an object named in words, from SAM3/);
	assert.match(
		run([added, prompt({ vars })], { vars: "image_size=77" }),
		/77x77 images/,
		"--vars goes over what was recorded",
	);
});

test("student x tools: a result without images is read with the latest images before it; with none at all the policy stops", async () => {
	const ep = await endpoint([
		'{"tool": "move_to", "arguments": {"xyz": [0.1, 0.2, 0.3]}}',
		'{"tool": "finish", "arguments": {"status": "success", "summary": "placed"}}',
		'{"tool": "move_to", "arguments": {"xyz": [0.1, 0.2, 0.3]}}',
	]);
	const open = async () => {
		const p = fakePi({ "ft-endpoint": ep.url, "ft-model": "s", "ft-surface": "tools" }, [
			"view_env_state",
			"move_to",
			"finish",
		]);
		await p.emit("session_start");
		await p.emit("before_agent_start");
		return p;
	};
	const bare = (m: any, text: string) => ({
		role: "toolResult",
		toolCallId: calls(m)[0].id,
		toolName: calls(m)[0].name,
		content: [{ type: "text", text }],
		details: {},
		isError: false,
	});
	try {
		const p = await open();
		const t0 = await p.turn([]);
		const history: unknown[] = [t0, ...observation(t0)];
		const t1 = await p.turn(history);
		const t2 = await p.turn([...history, t1, bare(t1, "below the floor")]);
		assert.equal(calls(t2)[0].name, "finish");
		const [first, second] = ep.bodies.map((b: any) => b.messages[0].content);
		assert.deepEqual(second.slice(0, -1), first.slice(0, -1), "the images of the first step");
		assert.match(second.at(-1).text, /\nLast result: below the floor\n/);
		const r = await open();
		const r0 = await r.turn([]);
		const failed = await r.turn([r0, { ...bare(r0, "not approved"), isError: true }]);
		assert.match(
			JSON.stringify(failed.content),
			/the ft_1 call failed and its result carries no image; the policy stops/,
		);
		// The same after a step that did see images.
		const u = await open();
		const u0 = await u.turn([]);
		const seen = [u0, ...observation(u0)];
		const u1 = await u.turn(seen);
		const refused = await u.turn([...seen, u1, { ...bare(u1, "not approved"), isError: true }]);
		assert.match(JSON.stringify(refused.content), /call failed and its result carries no image; the policy stops/);
		assert.deepEqual(calls(refused), []);
		const q = await open();
		const o = await q.turn([]);
		const stopped = await q.turn([o, bare(o, "blind")]);
		assert.match(JSON.stringify(stopped.content), /no result up to ft_1 carries an image; the policy stops/);
		assert.equal(ep.bodies.length, 3, "a stopped policy asks nothing");
	} finally {
		await ep.close();
	}
});

test("sessions_to_sft renders the provider's prompts for the teacher's tool calls and programs; --dry-run counts", (t) => {
	const entries = session();
	const stored: string[] = [];
	const image = (step: number, i: number) => {
		stored.push(`${step}_${i}`);
		return `images/s/${step}_${i}.png`;
	};
	const tools = toolSamples(entries, [OBSERVE, MOVE_TO, FINISH_TOOL], "task PickCube-v1, seed 3", image);
	// view_env_state (no observation before it: skipped), move_to, finish (after the last observation); run_code and act are not offered tools.
	assert.deepEqual(
		tools.map((s) => s.output),
		[
			'{"tool":"move_to","arguments":{"xyz":[0.1,0.2,0.3],"gripper":-1}}',
			'{"tool":"finish","arguments":{"status":"success","summary":"done"}}',
		],
	);
	assert.match(tools[0].instruction, /^<image><image>You are controlling a robot through its tools\./);
	assert.match(tools[0].instruction, /\nTask: task PickCube-v1, seed 3\n/);
	assert.match(tools[0].instruction, /\nLast result: \{\}\n/);
	assert.match(
		tools[0].instruction,
		/\n- move_to: Servo to xyz\.\n {4}xyz: \[number, number, number\], required: target \[x, y, z\] in metres\n/,
	);
	assert.match(
		tools[1].instruction,
		/\nRecent calls, newest first: move_to\(\{"xyz":\[0\.1,0\.2,0\.3\],"gripper":-1\}\)\n/,
	);
	assert.deepEqual(tools[0].images, ["images/s/0_0.png", "images/s/0_1.png"]);
	const code = codeSamples(
		entries,
		{ tier: "high", api: "def move_to(xyz: vec3, gripper: number = None):\n    Servo to xyz." },
		"task PickCube-v1, seed 3",
		image,
	);
	// The errored program is left out; each kept one is the fenced program.
	assert.deepEqual(
		code.map((s) => s.output),
		["```python\nr = get_state()\nRESULT = r\n```", "```python\nmove_to([0.1, 0.2, 0.4])\n```"],
	);
	assert.match(code[0].instruction, /^<image><image>You control a robot arm by writing Python programs\./);
	assert.match(
		code[0].instruction,
		/\nPRIMITIVES \(high tier\)[^\n]*\ndef move_to\(xyz: vec3, gripper: number = None\):\n/,
	);
	// The observation before the second program is the act result (this session mixes surfaces): shown as it was.
	assert.match(code[1].instruction, /\nLast report: \{"ran":0\}\n/);
	// The CLI path over a session file, dry and for real.
	const dir = mkdtempSync(join(tmpdir(), "sft-"));
	t.after(() => rmSync(dir, { recursive: true, force: true }));
	// Session files as pi writes them (../src/infra/session-files.ts): a directory is searched for these only.
	const write = (name: string, e: SessionEntry[]) =>
		writeFileSync(
			join(dir, name),
			[SESSION_HEADER, ...e.map((x) => JSON.stringify(x))].map((l) => `${l}\n`).join(""),
		);
	const good = "2026-01-01T00-00-01-000Z_s.jsonl";
	write(good, entries);
	write("2026-01-01T00-00-00-000Z_s.jsonl", session({ claimed: "failure" }));
	// Below a cell's dir, files pi did not write as sessions there: a successful run's copy and another id in pi's name
	// (reported, not read), and the recipe and the cell's notes (no session's shape: not reported).
	mkdirSync(join(dir, "cell"));
	for (const name of ["cell_copy.jsonl", "2026-01-01T00-00-02-000Z_other.jsonl"]) write(join("cell", name), entries);
	writeFileSync(
		join(dir, "cell", "cell_recipe.jsonl"),
		`${JSON.stringify({ action: "move_to", xyz: [0.1, 0.2, 0.3] })}\n`,
	);
	// A file shaped as a session but no .jsonl is not reported either.
	writeFileSync(join(dir, "cell", "cell.json"), `${SESSION_HEADER}\n`);
	const dry = convert({ surface: "code", sessions: [dir], out: join(dir, "out"), "dry-run": true });
	assert.deepEqual(
		[dry.out, dry.samples, dry.sessions.map((s) => [basename(s.session), s.samples, s.skipped ?? null])],
		[
			null,
			2,
			[
				["2026-01-01T00-00-00-000Z_s.jsonl", 0, "not a successful run"],
				[good, 2, null],
				// Reported, not read: the sessions the search passed over, below the directory too.
				...["2026-01-01T00-00-02-000Z_other.jsonl", "cell_copy.jsonl"].map((n) => [
					n,
					0,
					"not a session file pi wrote (a regular file <time>_<session id>.jsonl, with that id in its first line): name the file to read it",
				]),
			],
		],
	);
	const both = convert({
		surface: "code",
		sessions: [dir],
		out: join(dir, "out"),
		"dry-run": true,
		"include-failures": true,
	});
	assert.equal(both.samples, 4);
	const real = convert({
		surface: "tools",
		sessions: [join(dir, good)],
		out: join(dir, "out"),
		tools: "move_to",
	});
	assert.equal(real.samples, 2);
	const written = JSON.parse(readFileSync(join(dir, "out", "sft.json"), "utf8"));
	assert.equal(written.length, 2);
	// The manifest's move_to and finish only (--tools), rendered from the manifest with the same renderer.
	assert.match(
		written[0].instruction,
		/\nTools:\n- move_to: Servo to xyz\.\n {4}xyz: \[number, number, number\], required: target \[x, y, z\] in metres\n {4}gripper: number: -1 opens, \+1 closes\n- finish: End the episode/,
	);
	assert.doesNotMatch(written[0].instruction, /segment/);
	assert.equal(readFileSync(join(dir, "out", written[0].images[0])).toString("base64"), AGENT);
	assert.deepEqual(parseVars("arms=left,right;max_move=0.2;name=x;empty="), {
		arms: ["left", "right"],
		max_move: 0.2,
		name: "x",
		empty: [],
	});
});
