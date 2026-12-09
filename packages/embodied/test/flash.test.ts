import assert from "node:assert/strict";
import { existsSync, mkdirSync, mkdtempSync, readFileSync, rmSync, writeFileSync } from "node:fs";
import { createServer } from "node:http";
import type { AddressInfo } from "node:net";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { test } from "node:test";
import { isContextOverflow, isRetryableAssistantError } from "@earendil-works/pi-ai";
import type { ExtensionAPI } from "@earendil-works/pi-coding-agent";
import { Type } from "typebox";
import { type FlashCall, type FlashHook, type FlashProgram, flash, reanchor } from "../src/capabilities/flash/index.ts";
import { fileLibraryDigest, libraryDigest } from "../src/infra/libraries.ts";
import { RELAY_ERRORS } from "../src/planner/fallback.ts";
import { defineRobot, type RobotSpec } from "../src/robot.ts";
import { liberoFlash } from "../src/robots/libero/flash.ts";
import { AUDIT_FIELDS, generateFlashPlan, readAudit } from "../src/robots/libero/flash-generate.ts";
import { deployFlags } from "./helpers/deployment.ts";
import { within } from "./helpers/pi-session.ts";

type Handler = (event: any, ctx: any) => unknown;
type Result = { json?: unknown; text?: string; isError?: boolean };
type Exec = (name: string, args: any) => Result;

/** The stub's first session id. pi sends a session's id with every request of that session's own loop. */
const SESSION = "session-1";

/** A stub pi with just what Flash and the robot base use; `turn` asks the registered provider for one model turn. */
function fakePi(flagValues: Record<string, unknown> = {}, o: { cwd?: string } = {}) {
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
		registerTool: () => {},
		registerCommand: () => {},
		setActiveTools: () => {},
		getActiveTools: () => [],
		appendEntry: () => {},
		events: { emit: () => {}, on: () => () => {} },
	} as unknown as ExtensionAPI;
	/** The id of the session the stub is in: a test moves it on for a new session. */
	const session = { id: SESSION };
	/** The session's branch as pi hands it to a start: a test fills it for a session that has turns. */
	const branch: unknown[] = [];
	/** The session's other entries (another branch's): getEntries gives them and the branch. */
	const entries: unknown[] = [];
	const ctx = {
		hasUI: false,
		cwd: o.cwd ?? "/",
		ui: { notify: () => {} },
		sessionManager: {
			getBranch: () => branch,
			getEntries: () => [...entries, ...branch],
			getSessionId: () => session.id,
		},
	};
	const emit = async (name: string, event: Record<string, unknown> = {}) => {
		for (const fn of handlers.get(name) ?? []) await fn({ type: name, ...event }, ctx);
	};
	const flashProvider = () => providers.find((p) => p.id === "flash");
	/** One turn as pi's agent loop asks for it: with the session's id; `more` holds other options of the request. */
	const turn = (messages: unknown[] = [], signal?: AbortSignal, more: Record<string, unknown> = {}) => {
		const provider = flashProvider();
		return provider
			.streamSimple(provider.getModels()[0], { messages }, { signal, sessionId: session.id, ...more })
			.result();
	};
	/**
	 * A request that is not the loop's, as ctx.modelRegistry.streamSimple hands one over (the dashboard's model check,
	 * a question to a VLM): one user message unless `messages` is given, and no session id unless `options` holds one.
	 */
	const ask = (options: Record<string, unknown> = {}, messages?: unknown[]) => {
		const provider = flashProvider();
		return provider.streamSimple(
			provider.getModels()[0],
			{ messages: messages ?? [{ role: "user", content: "Reply with the single word OK.", timestamp: 0 }] },
			{ maxTokens: 1, ...options },
		);
	};
	/** The answer to such a request. */
	const side = (options: Record<string, unknown> = {}, messages?: unknown[]) => ask(options, messages).result();
	/** The answer to a request with this context and these options, as any caller may send one. */
	const request = (context: Record<string, unknown>, options?: Record<string, unknown>) => {
		const provider = flashProvider();
		return provider.streamSimple(provider.getModels()[0], context, options).result();
	};
	/** The answer to one from a caller that passes no options at all. */
	const bare = (context: Record<string, unknown> = { messages: [] }) => request(context);
	return { pi, emit, turn, ask, side, request, bare, session, branch, entries, providers };
}

const toolCalls = (m: any): { id: string; name: string; arguments: any }[] =>
	m.content.filter((c: any) => c.type === "toolCall");
const textOf = (m: any) =>
	m.content
		.filter((c: any) => c.type === "text")
		.map((c: any) => c.text)
		.join("\n");
const IMAGES = [
	{ type: "image", data: "AGENTVIEW", mimeType: "image/png" },
	{ type: "image", data: "WRIST", mimeType: "image/png" },
];

/** Answer every turn's calls with `exec` until the replay calls finish; returns the calls sent and the notes. */
async function drive(p: ReturnType<typeof fakePi>, exec: Exec) {
	await p.emit("session_start");
	const history: unknown[] = [];
	const sent: [string, any][] = [];
	const notes: string[] = [];
	for (let i = 0; i < 200; i++) {
		const m = await p.turn(history);
		notes.push(textOf(m));
		const calls = toolCalls(m);
		const finish = calls.find((c) => c.name === "finish");
		if (finish) return { sent, notes: notes.join("\n"), finish: finish.arguments, turn: m };
		assert.ok(calls.length, `turn ${i} called nothing: ${textOf(m)}`);
		sent.push(...calls.map((c): [string, any] => [c.name, c.arguments]));
		history.push(m);
		for (const c of calls) {
			const r = exec(c.name, c.arguments);
			history.push({
				role: "toolResult",
				toolCallId: c.id,
				toolName: c.name,
				content: [{ type: "text", text: r.text ?? JSON.stringify(r.json ?? {}) }, ...IMAGES],
				isError: r.isError ?? false,
			});
		}
	}
	throw new Error("the replay never finished");
}

// ---------------------------------------------------------------- the generic runner, with a toy robot

type ToyEntry = { action: string; arguments: Record<string, unknown>; shift?: boolean };

/** A toy robot: `look` localizes one anchor at +10; shifted entries move by it; `grab` is its pick. */
function toyHook(plan: ToyEntry[], o: { picks?: boolean; stopAt?: string } = {}) {
	const seen: string[] = [];
	const hook: FlashHook<FlashProgram<ToyEntry>> = {
		load: () => ({ name: "toy", plan }),
		async start(_program, robot) {
			const reply = await robot.move({ name: "look", arguments: {} });
			const anchor = Number((reply.json as { anchor?: number }).anchor);
			robot.note(`anchor at ${anchor}`);
			return {
				localized: 1,
				rewrite(entry): FlashCall | "skip" | "stop" {
					if (entry.action === o.stopAt) return "stop";
					if (entry.action === "note") return "skip";
					const x = Number(entry.arguments.x ?? 0);
					return {
						name: entry.action,
						arguments: entry.shift ? { ...entry.arguments, x: x + anchor } : entry.arguments,
					};
				},
				after: (call) => {
					seen.push(call.name);
				},
				picks: o.picks
					? {
							isPick: (name) => name === "grab",
							succeeded: (r) => (r.json as { held?: boolean }).held === true,
							attempts: 3,
							approach: ["go"],
							keep: 2,
							boundary: ["drop"],
							release: "drop",
						}
					: undefined,
			};
		},
		over: (latest) => (latest.json as { done?: boolean }).done === true,
		solved: (latest) => (latest.json as { solved?: boolean }).solved === true,
	};
	return { hook, seen };
}

test("Flash sends the plan in order, rewritten through the robot's hook, and finishes with the outcome", async () => {
	const p = fakePi();
	const { hook, seen } = toyHook([
		{ action: "go", arguments: { x: 1 }, shift: true },
		{ action: "note", arguments: {} },
		{ action: "go", arguments: { x: 2 } },
		{ action: "drop", arguments: {} },
		{ action: "go", arguments: { x: 3 } },
	]);
	flash(p.pi, hook);
	assert.equal(p.providers[0].getModels()[0].id, "replay");
	const out = await drive(p, (name) => ({
		json: name === "look" ? { anchor: 10 } : name === "drop" ? { done: true, solved: true } : {},
	}));
	// The skipped entry is not sent; the plan stops once the robot reports the episode over.
	assert.deepEqual(out.sent, [
		["look", {}],
		["go", { x: 11 }],
		["go", { x: 2 }],
		["drop", {}],
	]);
	assert.deepEqual(seen, ["go", "go", "drop"]);
	assert.equal(out.finish.status, "success");
	assert.match(out.finish.summary, /replayed the toy program: 5 actions, 1 anchors re-localized/);
	assert.match(out.notes, /replaying the toy program[\s\S]*anchor at 10/);
	assert.equal(out.turn.usage.totalTokens, 0);
	// The replay runs once per session.
	assert.match(textOf(await p.turn()), /already ran/);
});

test("a hook's stop ends the replay, and a failed call ends it with an error summary", async () => {
	const stopped = fakePi();
	flash(
		stopped.pi,
		toyHook(
			[
				{ action: "go", arguments: {} },
				{ action: "halt", arguments: {} },
			],
			{ stopAt: "halt" },
		).hook,
	);
	const a = await drive(stopped, () => ({ json: {} }));
	assert.deepEqual(
		a.sent.map(([n]) => n),
		["look", "go"],
	);
	assert.equal(a.finish.status, "failure");

	const failed = fakePi();
	flash(
		failed.pi,
		toyHook([
			{ action: "go", arguments: {} },
			{ action: "go", arguments: {} },
		]).hook,
	);
	const b = await drive(failed, (name) => (name === "go" ? { text: "joint limit", isError: true } : { json: {} }));
	assert.equal(b.sent.length, 2);
	assert.match(b.finish.summary, /^flash error: go failed: joint limit/);
});

test("a pick that fails is retried after replaying its approach; one that never holds skips its carry", async () => {
	const plan: ToyEntry[] = [
		{ action: "go", arguments: { x: 1 } },
		{ action: "go", arguments: { x: 2 } },
		{ action: "go", arguments: { x: 3 } },
		{ action: "grab", arguments: { what: "a" } },
		{ action: "go", arguments: { x: 4 } },
		{ action: "drop", arguments: {} },
		{ action: "go", arguments: { x: 5 } },
		{ action: "grab", arguments: { what: "b" } },
		{ action: "go", arguments: { x: 6 } },
		{ action: "drop", arguments: {} },
		{ action: "go", arguments: { x: 7 } },
	];
	const p = fakePi();
	flash(p.pi, toyHook(plan, { picks: true }).hook);
	let grabs = 0;
	const out = await drive(p, (name, args) => {
		if (name !== "grab") return { json: {} };
		grabs++;
		// `a` takes hold on its second attempt; `b` never does.
		return { json: { held: args.what === "a" && grabs === 2 } };
	});
	assert.deepEqual(
		out.sent.map(([n, a]) => (n === "go" ? `go${a.x}` : n === "grab" ? `grab-${a.what}` : n)),
		[
			"look",
			"go1",
			"go2",
			"go3",
			"grab-a",
			// The approach (the last `keep` = 2 calls) and the pick again.
			"go2",
			"go3",
			"grab-a",
			"go4",
			"drop",
			"go5",
			"grab-b",
			"go5",
			"grab-b",
			"go5",
			"grab-b",
			// Its carry and release are skipped; the plan resumes after the release.
			"go7",
		],
	);
	assert.match(out.notes, /pick unconfirmed, skipping its carry/);
});

test("an abort ends the replay", async () => {
	const p = fakePi();
	flash(p.pi, toyHook([{ action: "go", arguments: {} }]).hook);
	await p.emit("session_start");
	const first = await p.turn();
	assert.deepEqual(
		toolCalls(first).map((c) => c.name),
		["look"],
	);
	const ac = new AbortController();
	ac.abort();
	// The aborted turn sends nothing more, and neither does any later one.
	assert.equal(toolCalls(await p.turn([], ac.signal)).length, 0);
	const after = await p.turn();
	assert.equal(toolCalls(after).length, 0);
	assert.match(textOf(after), /already ran/);
});

test("defineRobot mounts Flash for a spec with a flash hook", () => {
	const p = fakePi();
	const spec: RobotSpec = {
		name: "toy",
		task: [],
		keepImages: 1,
		start: async () => [],
		result: () => ({}),
		finish: {
			description: "finish",
			parameters: Type.Object({ status: Type.String(), summary: Type.String() }),
			result: (params) => ({ content: [{ type: "text", text: params.status }], details: params }),
		},
		flash: toyHook([]).hook,
	};
	defineRobot(p.pi, spec);
	assert.deepEqual(
		p.providers.map((x) => x.id),
		["flash"],
	);
	const without = fakePi();
	defineRobot(without.pi, { ...spec, flash: undefined });
	assert.equal(without.providers.length, 0);
});

test("a replay with no program to load marks the episode invalid; a failed replay does not", async () => {
	const invalid: string[] = [];
	const none = fakePi();
	const missing: FlashHook<FlashProgram<ToyEntry>> = {
		...toyHook([]).hook,
		load: () => {
			throw new Error("no Flash program for this episode; looked for /plans/cell_plan.json");
		},
	};
	flash(none.pi, missing, { invalid: (why) => invalid.push(why) });
	const out = await drive(none, () => ({ json: {} }));
	assert.equal(out.finish.status, "failure");
	assert.match(out.finish.summary, /^flash error: no program to replay: no Flash program for this episode/);
	assert.deepEqual(invalid, [out.finish.summary]);
	// A program that loads and then fails mid-replay is a failed episode, not an invalid one.
	const bad = fakePi();
	flash(bad.pi, toyHook([{ action: "go", arguments: {} }]).hook, { invalid: (why) => invalid.push(why) });
	const failed = await drive(bad, (name) =>
		name === "go" ? { text: "boom", isError: true } : { json: { anchor: 1 } },
	);
	assert.match(failed.finish.summary, /^flash error: go failed/);
	assert.equal(invalid.length, 1);
});

// ---------------------------------------------------------------- a request that is not the session's turn

/** What a request gets that is not a turn of the session's own loop. */
const NOT_A_TURN =
	"flash/replay replays a recorded plan and answers no other request; --aux-model names a model for the checks that take one";
const NO_COST = { input: 0, output: 0, cacheRead: 0, cacheWrite: 0 };
/** `m` is that answer: an error of Flash's own model, with nothing of the plan and no usage. */
function assertNotATurn(m: any, where?: string) {
	assert.equal(m.stopReason, "error", where);
	assert.equal(m.errorMessage, NOT_A_TURN, where);
	assert.deepEqual(m.content, [], where);
	assert.deepEqual([m.api, m.provider, m.model], ["flash", "flash", "replay"], where);
	assert.deepEqual(m.usage, { ...NO_COST, totalTokens: 0, cost: { ...NO_COST, total: 0 } }, where);
}
/** How long a test waits for what comes at once (a turn the plan has ready, an answer that is an error). */
const MS = 2000;
/** An id of its own, as pi's compaction and branch summaries send one. */
const OTHER = "0193e1c0-0000-7000-8000-000000000000";

type Asked = { options: Record<string, unknown>; answered: () => void };
/**
 * What Flash takes for no turn of its session: a request without an id, under another id, or with pi's mark on a
 * one-off summary under the session's id. Each one as it is, with a signal that is aborted when it arrives, and with
 * a signal its asker aborts once it has the answer (`answered`).
 */
const NOT_TURNS = Object.entries<Record<string, unknown>>({
	"without an id": {},
	"under another id": { sessionId: OTHER },
	"as a one-off summary under the session's id": { sessionId: SESSION, cacheRetention: "none" },
}).flatMap(([kind, options]): [string, () => Asked][] => [
	[kind, () => ({ options, answered: () => {} })],
	[`${kind}, arriving aborted`, () => ({ options: { ...options, signal: AbortSignal.abort() }, answered: () => {} })],
	[
		`${kind}, aborted once answered`,
		() => {
			const asker = new AbortController();
			return { options: { ...options, signal: asker.signal }, answered: () => asker.abort() };
		},
	],
]);

/** A point where the plan waits for the test: `reached` once the plan is there, `open` lets it go on. */
type Hold = { reached: Promise<void>; open: () => void; wait: () => Promise<void> };
function hold(): Hold {
	let arrive = () => {};
	let go = () => {};
	const reached = new Promise<void>((resolve) => {
		arrive = resolve;
	});
	const gate = new Promise<void>((resolve) => {
		go = resolve;
	});
	return {
		reached,
		open: () => go(),
		wait: () => {
			arrive();
			return gate;
		},
	};
}

/**
 * The plan the rows replay, held where the test says: `look` locates the anchor (+10, noted), go 1 and go 2 are
 * shifted by it, `drop` ends the episode solved, so go 3 is never sent. `start` holds the plan before its first call,
 * `rewrite` before the second go (once that is noted), `after` once drop has run and before the episode is judged.
 * `loaded` counts the loads of the program (Flash loads it when its plan starts) and keeps the directory of each.
 */
function heldHook(
	holds: Record<"start" | "rewrite" | "after", Hold>,
	loaded: { n: number; from: string[] },
): FlashHook<FlashProgram> {
	return {
		load: (cwd) => {
			loaded.n++;
			loaded.from.push(cwd);
			return {
				name: "toy",
				plan: [
					{ action: "go", arguments: { x: 1 } },
					{ action: "go", arguments: { x: 2 } },
					{ action: "drop", arguments: {} },
					{ action: "go", arguments: { x: 3 } },
				],
			};
		},
		async start(_program, robot) {
			await holds.start.wait();
			const seen = await robot.move({ name: "look", arguments: {} });
			const anchor = Number((seen.json as { anchor?: number }).anchor);
			robot.note(`anchor at ${anchor}`);
			return {
				localized: 1,
				async rewrite(entry): Promise<FlashCall> {
					if (entry.action !== "go") return { name: entry.action, arguments: entry.arguments };
					if (entry.arguments.x === 2) {
						robot.note("held before the second go");
						await holds.rewrite.wait();
					}
					return { name: "go", arguments: { x: Number(entry.arguments.x) + anchor } };
				},
				async after(call) {
					if (call.name === "drop") await holds.after.wait();
				},
			};
		},
		over: (latest) => (latest.json as { done?: boolean }).done === true,
		solved: (latest) => (latest.json as { solved?: boolean }).solved === true,
	};
}
/** The robot's results of a turn's calls in the held plan. */
const heldResults = (m: any) =>
	toolCalls(m).map((c) => ({
		role: "toolResult",
		toolCallId: c.id,
		toolName: c.name,
		content: [
			{
				type: "text",
				text: JSON.stringify(
					c.name === "look"
						? { anchor: 10 }
						: c.name === "drop"
							? { done: true, solved: true }
							: c.name === "go"
								? { x: c.arguments.x }
								: { status: c.arguments.status },
				),
			},
		],
		isError: false,
	}));
/** One of the session's turns on a line: its stop reason, its text, its calls (id, name, arguments). */
const line = (m: any) =>
	[
		m.stopReason,
		JSON.stringify(textOf(m)),
		...toolCalls(m).map((c) => `${c.id}=${c.name}(${JSON.stringify(c.arguments)})`),
	]
		.join(" ")
		.replace(/\d+\.\d s"/g, 'N s"');
/**
 * The held plan's turns when nothing but the session's own loop asks Flash: how often the program was loaded before
 * the session's first turn, the session's turns, and the directories it was loaded from (the session's, once).
 */
const HELD = [
	"the program loaded 0 times before the session's first turn",
	'toolUse "replaying the toy program" flash_1=look({})',
	'toolUse "anchor at 10" flash_2=go({"x":11})',
	'toolUse "held before the second go" flash_3=go({"x":12})',
	'toolUse "" flash_4=drop({})',
	'toolUse "" flash_5=finish({"status":"success","summary":"replayed the toy program: 4 actions, 1 anchors re-localized, N s"})',
	'stop "Flash replay already ran in this session."',
	'the program loaded from ["/"]',
];
/** Where a request can come from elsewhere during a held run, in their order. */
const PLACES = [
	"before the session's first turn",
	"while the session's first turn waits for the plan's first call",
	"while the session's first call runs",
	"between two turns, with the transcript of the session's next turn",
	"while the session's turn waits for the plan's next call",
	"while the session's turn waits for the plan to judge the episode",
	"once the plan has finished",
];

/**
 * Replay the held plan with the session's own turns as pi's loop sends them (the session's id, a signal of their own,
 * `own(i)` added to the i-th), answering each call as the robot does. At each of PLACES `other` may send requests from
 * elsewhere through `ask`, with the transcript the session has there; `before` runs before the session starts.
 * Returns how often the program was loaded before the session's first turn, then the session's turns, a line each,
 * then the directories the program was loaded from. With `later` a new session then starts (the stub's id moves on),
 * `later` runs while that session's first turn waits for the plan, and that turn is the last line.
 */
async function heldRun(
	o: {
		other?: (
			place: string,
			ask: (options: Record<string, unknown>) => Promise<any>,
			p: ReturnType<typeof fakePi>,
		) => Promise<void>;
		before?: (p: ReturnType<typeof fakePi>) => Promise<void>;
		own?: (i: number) => Record<string, unknown>;
		later?: () => void;
	} = {},
) {
	const holds = { start: hold(), rewrite: hold(), after: hold() };
	const loaded = { n: 0, from: [] as string[] };
	const p = fakePi();
	flash(p.pi, heldHook(holds, loaded));
	await o.before?.(p);
	await p.emit("session_start");
	const history: unknown[] = [{ role: "user", content: "Solve the task.", timestamp: 0 }];
	const lines: string[] = [];
	const at = async (place: string) => {
		const transcript = [...history];
		await o.other?.(place, (options) => p.side(options, transcript), p);
	};
	const send = () => p.turn([...history], new AbortController().signal, o.own?.(lines.length) ?? {});
	const got = async (pending: Promise<any>, what: string, results = true) => {
		const m = await within(MS, pending, what);
		lines.push(line(m));
		history.push(m, ...(results ? heldResults(m) : []));
		return m;
	};
	await at(PLACES[0]);
	lines.push(`the program loaded ${loaded.n} times before the session's first turn`);
	let pending = send();
	await within(MS, holds.start.reached, "the plan's start");
	await at(PLACES[1]);
	holds.start.open();
	const first = await got(pending, "the first turn", false);
	await at(PLACES[2]);
	history.push(...heldResults(first));
	await at(PLACES[3]);
	await got(send(), "the second turn");
	pending = send();
	await within(MS, holds.rewrite.reached, "the second go's rewrite");
	await at(PLACES[4]);
	holds.rewrite.open();
	await got(pending, "the third turn");
	await got(send(), "the fourth turn");
	pending = send();
	await within(MS, holds.after.reached, "the plan once drop has run");
	await at(PLACES[5]);
	holds.after.open();
	await got(pending, "the finish");
	await at(PLACES[6]);
	await got(send(), "a turn once the plan has finished");
	lines.push(`the program loaded from ${JSON.stringify(loaded.from)}`);
	if (o.later) {
		// A new session: `later` runs while its first turn waits for the plan's first call (the holds are open by now).
		p.session.id = "session-2";
		await p.emit("session_start");
		const next = p.turn([history[0]], new AbortController().signal);
		o.later();
		lines.push(line(await within(MS, next, "the new session's first turn")));
	}
	return lines;
}

test("the held plan with no other request: the program is loaded once, at the session's first turn, from the session's directory, and each of its turns is the plan's next call, in order, then finish, then the closing line", async () => {
	assert.deepEqual(await heldRun(), HELD);
});

for (const [kind, make] of NOT_TURNS) {
	test(`a request that is not the session's turn (${kind}) gets the error at every place and changes nothing of the replay: the session's turns are the plan's, with the same ids, texts and outcome`, async () => {
		const places: string[] = [];
		const lines = await heldRun({
			other: async (place, ask) => {
				const { options, answered } = make();
				assertNotATurn(await within(MS, ask(options), place), place);
				answered();
				places.push(place);
			},
		});
		assert.deepEqual(lines, HELD);
		assert.deepEqual(places, PLACES);
	});
}

test("before the session starts no request is a turn, of whatever kind, with or without options, under the id the session will have: the plan then runs as it does without them, also when their askers give up while the session's first turn waits for the plan", async () => {
	const gaveUp: (() => void)[] = [];
	const lines = await heldRun({
		before: async (p) => {
			for (const [kind, make] of NOT_TURNS) {
				const { options, answered } = make();
				assertNotATurn(await within(MS, p.side(options), kind), kind);
				gaveUp.push(answered);
			}
			assertNotATurn(await within(MS, p.bare(), "no options at all"));
			assertNotATurn(await within(MS, p.turn(), "the id the session will have"));
			assertNotATurn(await within(MS, p.turn([], undefined, { cacheRetention: "long" }), "that id, a retention"));
		},
		other: async (place) => {
			if (place === PLACES[1]) for (const giveUp of gaveUp) giveUp();
		},
	});
	assert.deepEqual(lines, HELD);
});

test("a request of the session's own loop is its turn whatever retention or output cap it names, pi's one-off mark excepted", async () => {
	const retention = ["long", "short", undefined];
	assert.deepEqual(
		await heldRun({ own: (i) => ({ cacheRetention: retention[i % 3], maxTokens: i % 2 ? 4096 : undefined }) }),
		HELD,
	);
});

test("once the plan has finished, a request that is not the session's turn leaves nothing behind for a new session: that session's first turn is the one it gets without the request, also when the asker gives up while that turn waits for the plan", async () => {
	const without = await heldRun({ later: () => {} });
	assert.match(without.at(-1) ?? "", /^toolUse "replaying the toy program" flash_\d+=look\(\{\}\)$/);
	for (const [kind, make] of NOT_TURNS) {
		const gaveUp: (() => void)[] = [];
		const lines = await heldRun({
			other: async (place, ask) => {
				if (place !== PLACES[6]) return;
				const { options, answered } = make();
				assertNotATurn(await within(MS, ask(options), kind), kind);
				gaveUp.push(answered);
			},
			later: () => {
				for (const giveUp of gaveUp) giveUp();
			},
		});
		assert.deepEqual(lines, without, kind);
	}
});

test("a new session has an id of its own, kept when it starts: a request under that id before then, or under the id of the one before, is not its turn, and the new session's own turn is", async () => {
	const p = fakePi();
	flash(p.pi, toyHook([{ action: "go", arguments: { x: 1 } }]).hook);
	await p.emit("session_start");
	assert.deepEqual(
		toolCalls(await within(MS, p.turn(), "the first session's turn")).map((c) => c.name),
		["look"],
	);
	p.session.id = "session-2";
	assertNotATurn(await within(MS, p.side({ sessionId: "session-2" }), "the new id before its session starts"));
	await p.emit("session_start");
	for (const options of [
		{ sessionId: SESSION },
		{ sessionId: SESSION, cacheRetention: "long" },
		{ sessionId: "session-2", cacheRetention: "none" },
	])
		assertNotATurn(await within(MS, p.side(options), JSON.stringify(options)));
	assert.deepEqual(
		toolCalls(await within(MS, p.turn(), "the new session's turn")).map((c) => c.name),
		["look"],
	);
});

test("an id that only resembles the session's is another id, and a one-off summary is told by its mark alone", async () => {
	const lines = await heldRun({
		other: async (place, ask) => {
			if (place !== PLACES[0]) return;
			for (const sessionId of [
				`${SESSION}0`,
				SESSION.toUpperCase(),
				SESSION.slice(0, -1),
				SESSION.slice(1),
				` ${SESSION}`,
				`${SESSION} `,
				"",
			])
				assertNotATurn(await within(MS, ask({ sessionId }), JSON.stringify(sessionId)));
			// The stub's other requests set a token limit; pi's mark counts without one, and without a signal.
			assertNotATurn(
				await within(MS, ask({ sessionId: SESSION, cacheRetention: "none", maxTokens: undefined }), "mark"),
			);
		},
	});
	assert.deepEqual(lines, HELD);
});

test("a request that is not the session's turn gets the error whatever its transcript: no messages, a system message first, a system prompt and tools of its own, images", async () => {
	const image = { type: "image", data: "AGENTVIEW", mimeType: "image/png" };
	const contexts = [
		{ messages: [] },
		{ messages: [{ role: "system", content: "You are a policy.", timestamp: 0 }] },
		{
			systemPrompt: "You are a policy.",
			tools: [{ name: "policy_act", description: "act", parameters: Type.Object({}) }],
			messages: [{ role: "user", content: [{ type: "text", text: "Act." }, image], timestamp: 0 }],
		},
	];
	const lines = await heldRun({
		before: async (p) => {
			for (const context of contexts) assertNotATurn(await within(MS, p.bare(context), "no options, no session"));
		},
		other: async (place, _ask, p) => {
			if (place !== PLACES[0] && place !== PLACES[6]) return;
			for (const context of contexts)
				for (const [kind, make] of NOT_TURNS) {
					const { options, answered } = make();
					assertNotATurn(await within(MS, p.request(context, { maxTokens: 1, ...options }), `${place}: ${kind}`));
					answered();
				}
		},
	});
	assert.deepEqual(lines, HELD);
});

test("whatever else a request carries (a reasoning level, a temperature, metadata, headers, a payload hook, a token limit, a transport, a retention other than pi's mark), the id and the mark decide: the session's own turns carry the same, and the plan runs as it does without them", async () => {
	const carried = {
		reasoning: "low",
		temperature: 0,
		metadata: { user_id: "u" },
		headers: { "x-request": "1" },
		onPayload: () => undefined,
		maxTokens: 64,
		transport: "sse",
	};
	const lines = await heldRun({
		// Before the session's first turn and between two turns: each kind, under each retention it can name.
		other: async (place, ask) => {
			if (place !== PLACES[0] && place !== PLACES[3]) return;
			for (const [kind, make] of NOT_TURNS) {
				const { options, answered } = make();
				const retentions = options.cacheRetention ? [options.cacheRetention] : [undefined, "short", "long"];
				for (const cacheRetention of retentions)
					assertNotATurn(
						await within(MS, ask({ ...carried, cacheRetention, ...options }), `${place}: ${kind}`),
						kind,
					);
				answered();
			}
		},
		own: () => ({ ...carried, cacheRetention: "long" }),
	});
	assert.deepEqual(lines, HELD);
});

test("the answer to a request that is not the session's turn reaches its asker as one error event, before the session starts too; a caller that passes no options at all gets the same answer", async () => {
	const p = fakePi();
	flash(p.pi, toyHook([]).hook);
	for (const when of ["before the session starts", "in the session"]) {
		if (when === "in the session") await p.emit("session_start");
		const stream = p.ask();
		const events: any[] = [];
		for await (const event of stream) events.push(event);
		assert.deepEqual(
			events.map((e) => [e.type, e.reason]),
			[["error", "error"]],
			when,
		);
		assertNotATurn(events[0].error, when);
		assert.equal(await stream.result(), events[0].error, when);
		assertNotATurn(await p.bare(), when);
	}
});

test("the answer to a request that is not the session's turn is no error pi sends again, and none the fallback planner by default changes models for", async () => {
	const p = fakePi();
	flash(p.pi, toyHook([]).hook);
	await p.emit("session_start");
	const m = await p.side();
	assertNotATurn(m);
	// pi sends a request again after an error it takes for a passing one, and after one it takes for a full context.
	assert.equal(isRetryableAssistantError(m), false);
	assert.equal(isContextOverflow(m, p.providers[0].getModels()[0].contextWindow), false);
	assert.doesNotMatch(m.errorMessage, RELAY_ERRORS);
});

test("the session's id is kept at every session start, whatever its reason (startup, new, resume, fork, reload): that session's own request is its turn, and one without an id or under the id of the session before is not", async () => {
	const p = fakePi();
	flash(p.pi, toyHook([{ action: "go", arguments: { x: 1 } }]).hook);
	let before = "";
	for (const reason of ["startup", "new", "resume", "fork", "reload"]) {
		p.session.id = `session-${reason}`;
		await p.emit("session_start", { reason });
		assertNotATurn(await within(MS, p.side(), reason), reason);
		assertNotATurn(await within(MS, p.side({ sessionId: before }), reason), reason);
		const own = await within<any>(MS, p.turn(), reason);
		assert.deepEqual([own.stopReason, toolCalls(own).length], ["toolUse", 1], reason);
		before = p.session.id;
	}
});

/** A later start's first turn when the branch already holds the replay. */
const AGAIN =
	"flash error: this branch of the session already holds a replay of the plan; start a new session (/new, or a new pi run) to replay it again";
/** An assistant message as pi keeps it on a branch: the model's provider, a tool call. */
const turnOf = (provider: string) => ({
	type: "message",
	message: {
		role: "assistant",
		provider,
		model: "m",
		content: [{ type: "toolCall", id: "c1", name: "go", arguments: {} }],
	},
});

test("a start whose branch already holds a call Flash sent replays nothing, whatever its reason: its first turn marks the episode invalid and says why, without loading the plan; a Flash turn that sent no call does not count", async () => {
	for (const reason of ["startup", "new", "resume", "fork", "reload"]) {
		const p = fakePi();
		const loads: string[] = [];
		const invalid: string[] = [];
		const { hook } = toyHook([{ action: "go", arguments: { x: 1 } }]);
		const counted = {
			...hook,
			load: (cwd: string) => {
				loads.push(cwd);
				return hook.load(cwd);
			},
		};
		flash(p.pi, counted, { invalid: (why) => invalid.push(why) });
		p.branch.push({ type: "message", message: { role: "user", content: "Solve the task.", timestamp: 0 } });
		p.branch.push(turnOf("flash"));
		await p.emit("session_start", { reason });
		const first = await within<any>(MS, p.turn(), reason);
		assert.deepEqual([first.stopReason, toolCalls(first), textOf(first)], ["stop", [], AGAIN], reason);
		assert.deepEqual([invalid, loads], [[AGAIN], []], reason);
		// And it stays so: every later request of the episode is told why, and nothing more is marked.
		const again = await within<any>(MS, p.turn(), reason);
		assert.deepEqual([toolCalls(again), textOf(again), invalid.length], [[], AGAIN, 1]);
	}
	// Only a Flash turn that sent a call counts: a plan that failed to load (its finish) or an abort before the first
	// call leaves the branch free to replay.
	const finishOnly = {
		type: "message",
		message: {
			role: "assistant",
			provider: "flash",
			model: "replay",
			content: [{ type: "toolCall", id: "flash_1", name: "finish", arguments: { status: "failure", summary: "x" } }],
		},
	};
	const aborted = { type: "message", message: { role: "assistant", provider: "flash", model: "replay", content: [] } };
	const textOnly = {
		type: "message",
		message: { role: "assistant", provider: "flash", model: "replay", content: [{ type: "text", text: AGAIN }] },
	};
	for (const [what, entry] of [
		["a finish alone", finishOnly],
		["an aborted turn", aborted],
		["a refused start's text", textOnly],
	] as const) {
		const p = fakePi();
		const invalid: string[] = [];
		flash(p.pi, toyHook([{ action: "go", arguments: { x: 1 } }]).hook, { invalid: (why) => invalid.push(why) });
		p.branch.push(entry);
		await p.emit("session_start", { reason: "reload" });
		const first = await within<any>(MS, p.turn(), what);
		assert.deepEqual([toolCalls(first).map((c) => c.name), invalid], [["look"], []], what);
	}
});

test("the branch is read at the session's first turn, not at its start: a branch that moved in between decides", async () => {
	// The start finds a branch with the replay; the first turn finds one without it (moved back): the plan replays.
	const p = fakePi();
	flash(p.pi, toyHook([{ action: "go", arguments: { x: 1 } }]).hook);
	p.branch.push(turnOf("flash"));
	await p.emit("session_start", { reason: "resume" });
	p.branch.length = 0;
	assert.deepEqual(
		toolCalls(await within<any>(MS, p.turn(), "moved back")).map((c) => c.name),
		["look"],
	);
	// And the other way: a start on a branch without it, a first turn on one with it: nothing is replayed.
	const q = fakePi();
	const invalid: string[] = [];
	flash(q.pi, toyHook([{ action: "go", arguments: { x: 1 } }]).hook, { invalid: (why) => invalid.push(why) });
	await q.emit("session_start", { reason: "resume" });
	q.branch.push(turnOf("flash"));
	const refused = await within<any>(MS, q.turn(), "moved to the replay");
	assert.deepEqual([toolCalls(refused), textOf(refused), invalid], [[], AGAIN, [AGAIN]]);
});

test("the replay's call ids go on from the highest flash_<n> the session holds, on any branch", async () => {
	const p = fakePi();
	flash(p.pi, toyHook([{ action: "go", arguments: { x: 1 } }]).hook);
	// An earlier call of another branch (not this one's), and a call id of another maker.
	p.entries.push(
		{
			type: "message",
			message: {
				role: "assistant",
				provider: "flash",
				content: [{ type: "toolCall", id: "flash_7", name: "finish", arguments: {} }],
			},
		},
		{ type: "message", message: { role: "toolResult", toolCallId: "ft_40", toolName: "act", content: [] } },
	);
	await p.emit("session_start", { reason: "resume" });
	const first = await within<any>(MS, p.turn(), "first");
	assert.deepEqual(
		toolCalls(first).map((c) => c.id),
		["flash_8"],
	);
	// A session whose ids reached the bound makes none: the turn fails with why, it does not hang.
	const q = fakePi();
	flash(q.pi, toyHook([{ action: "go", arguments: { x: 1 } }]).hook);
	q.entries.push({
		type: "message",
		message: { role: "toolResult", toolCallId: `flash_${2 ** 50}`, toolName: "look", content: [] },
	});
	await q.emit("session_start", { reason: "resume" });
	const bound = await within<any>(MS, q.turn(), "at the bound");
	assert.deepEqual(
		[bound.stopReason, toolCalls(bound), bound.errorMessage],
		["error", [], `the session's call ids reached flash_${2 ** 50}; start a new session`],
	);
});

test("a start whose branch holds no Flash turn replays the plan: another model's turns, entries that are not an assistant's, odd entries", async () => {
	const p = fakePi();
	const invalid: string[] = [];
	flash(p.pi, toyHook([{ action: "go", arguments: { x: 1 } }]).hook, { invalid: (why) => invalid.push(why) });
	p.branch.push(
		{ type: "message", message: { role: "user", content: "Solve the task.", timestamp: 0 } },
		turnOf("anthropic"),
		{
			type: "message",
			message: { role: "toolResult", toolCallId: "c1", toolName: "go", content: [], isError: false },
		},
		{ type: "message" },
		{ type: "message", message: null },
		{ type: "custom", customType: "robot_task", data: { provider: "flash" } },
		{ type: "model_change", provider: "flash", modelId: "replay" },
	);
	// drive() starts the session (a resumed one, say: the rule reads the branch, not the reason).
	const out = await drive(p, (name) => ({ json: name === "look" ? { anchor: 10 } : { done: true, solved: true } }));
	assert.deepEqual(out.sent, [
		["look", {}],
		["go", { x: 1 }],
	]);
	assert.equal(out.finish.status, "success");
	assert.deepEqual(invalid, []);
	// The next start of the same session: its branch now holds this replay's turns.
	p.branch.push(turnOf("flash"));
	await p.emit("session_start", { reason: "reload" });
	assert.equal(textOf(await within<any>(MS, p.turn(), "after the reload")), AGAIN);
	// A new session (/new) in the same process has an empty branch: it replays the plan again.
	p.branch.length = 0;
	p.session.id = "session-new";
	const fresh = await drive(p, (name) => ({ json: name === "look" ? { anchor: 10 } : { done: true, solved: true } }));
	assert.deepEqual(fresh.sent, [
		["look", {}],
		["go", { x: 1 }],
	]);
	assert.deepEqual(invalid, [AGAIN]);
});

/** A result of a call, as pi puts it into the transcript. */
const resultOf = (id: string, toolName: string, json: Record<string, unknown>) => ({
	role: "toolResult",
	toolCallId: id,
	toolName,
	content: [{ type: "text", text: JSON.stringify(json) }],
	isError: false,
	timestamp: 0,
});
/** Another planner's turn: a call of its own and its result, or a reply without a call and the user's next prompt. */
const otherTurn = (call?: { id: string; name: string }) => [
	{
		role: "assistant",
		provider: "faux",
		model: "faux-1",
		content: call
			? [{ type: "toolCall", id: call.id, name: call.name, arguments: {} }]
			: [{ type: "text", text: "Done." }],
		stopReason: call ? "toolUse" : "stop",
		timestamp: 0,
	},
	...(call ? [resultOf(call.id, call.name, { x: 9 })] : [{ role: "user", content: "Go on.", timestamp: 0 }]),
];

test("results of another planner's calls after the replay's own stop the replay at its next turn, without a claim; another planner's reply without a call, its calls before the replay began, and a batch's own results in either order do not", async () => {
	const plan = [
		{ action: "go", arguments: { x: 1 } },
		{ action: "go", arguments: { x: 2 } },
	];
	for (const [what, between, stops] of [
		["a call", otherTurn({ id: "other_1", name: "go" }), true],
		["two calls", [...otherTurn({ id: "other_1", name: "go" }), ...otherTurn({ id: "other_2", name: "drop" })], true],
		["a reply without a call", otherTurn(), false],
	] as const) {
		const p = fakePi();
		flash(p.pi, toyHook(plan).hook);
		await p.emit("session_start");
		const first = await within<any>(MS, p.turn(), what);
		assert.deepEqual(
			toolCalls(first).map((c) => [c.id, c.name]),
			[["flash_1", "look"]],
		);
		const history: unknown[] = [first, resultOf("flash_1", "look", { anchor: 10 }), ...between];
		const second = await within<any>(MS, p.turn(history), what);
		if (!stops) {
			assert.deepEqual(
				toolCalls(second).map((c) => [c.name, c.arguments]),
				[["go", { x: 1 }]],
				what,
			);
			continue;
		}
		const tools = what === "two calls" ? "go, drop" : "go";
		assert.deepEqual(
			[second.stopReason, toolCalls(second), textOf(second)],
			[
				"stop",
				[],
				`another planner's calls (${tools}) ran after flash_1: the robot is no longer where its result shows it; the replay stops.`,
			],
			what,
		);
		// Nothing more of the plan, and no finish: the next turn is told the replay already ran.
		const third = await within<any>(MS, p.turn([...history, second]), what);
		assert.deepEqual([toolCalls(third), textOf(third)], [[], "Flash replay already ran in this session."], what);
	}
	// Another planner ran first (an LLM before a switch to Flash): its calls are before the replay's.
	const p = fakePi();
	flash(p.pi, toyHook([{ action: "go", arguments: { x: 1 } }]).hook);
	await p.emit("session_start");
	const earlier = otherTurn({ id: "other_1", name: "go" });
	const first = await within<any>(MS, p.turn(earlier), "first");
	assert.deepEqual(
		toolCalls(first).map((c) => c.name),
		["look"],
	);
	const second = await within<any>(
		MS,
		p.turn([...earlier, first, resultOf("flash_1", "look", { anchor: 10 })]),
		"second",
	);
	assert.deepEqual(
		toolCalls(second).map((c) => [c.name, c.arguments]),
		[["go", { x: 1 }]],
	);
	// A hook that sends two calls as one turn: their results, in either order, are followed by nothing of another's.
	for (const order of [
		["flash_1", "flash_2"],
		["flash_2", "flash_1"],
	]) {
		const q = fakePi();
		flash(q.pi, {
			load: () => ({ name: "pair", plan: [{ action: "go", arguments: { x: 1 } }] }),
			async start(_program, robot) {
				await robot.act([
					{ name: "look", arguments: {} },
					{ name: "peek", arguments: {} },
				]);
				return { localized: 0, rewrite: (e) => ({ name: e.action, arguments: e.arguments }) };
			},
			over: () => false,
			solved: () => false,
		});
		await q.emit("session_start");
		const pair = await within<any>(MS, q.turn(), "the pair");
		const names: Record<string, string> = { flash_1: "look", flash_2: "peek" };
		const next = await within<any>(
			MS,
			q.turn([pair, ...order.map((id) => resultOf(id, names[id], {}))]),
			order.join(" "),
		);
		assert.deepEqual(
			toolCalls(next).map((c) => [c.id, c.name]),
			[["flash_3", "go"]],
			order.join(" "),
		);
		// Another planner's call after the pair: the stop names the batch's last call.
		const r = fakePi();
		flash(r.pi, {
			load: () => ({ name: "pair", plan: [{ action: "go", arguments: { x: 1 } }] }),
			async start(_program, robot) {
				await robot.act([
					{ name: "look", arguments: {} },
					{ name: "peek", arguments: {} },
				]);
				return { localized: 0, rewrite: (e) => ({ name: e.action, arguments: e.arguments }) };
			},
			over: () => false,
			solved: () => false,
		});
		await r.emit("session_start");
		const sent = await within<any>(MS, r.turn(), "the pair, again");
		const later = [
			sent,
			...order.map((id) => resultOf(id, names[id], {})),
			...otherTurn({ id: "other_1", name: "go" }),
		];
		assert.equal(
			textOf(await within<any>(MS, r.turn(later), "after the other planner")),
			"another planner's calls (go) ran after flash_2: the robot is no longer where its result shows it; the replay stops.",
		);
	}
	// A hook that goes on past the refusal (catches it and moves again): no call is sent, and the replay stops anyway.
	const h = fakePi();
	flash(h.pi, {
		load: () => ({ name: "stubborn", plan: [{ action: "go", arguments: { x: 1 } }] }),
		async start(_program, robot) {
			await robot.move({ name: "look", arguments: {} });
			try {
				await robot.move({ name: "peek", arguments: {} });
			} catch {}
			return { localized: 0, rewrite: (e) => ({ name: e.action, arguments: e.arguments }) };
		},
		over: () => false,
		solved: () => false,
	});
	await h.emit("session_start");
	const look = await within<any>(MS, h.turn(), "look");
	const peek = await within<any>(MS, h.turn([look, resultOf("flash_1", "look", {})]), "peek");
	const stale = [
		look,
		resultOf("flash_1", "look", {}),
		peek,
		resultOf("flash_2", "peek", {}),
		...otherTurn({ id: "o", name: "go" }),
	];
	const stopped = await within<any>(MS, h.turn(stale), "after the other planner");
	assert.deepEqual(
		[toolCalls(stopped), textOf(stopped)],
		[
			[],
			"another planner's calls (go) ran after flash_2: the robot is no longer where its result shows it; the replay stops.",
		],
	);
	// A turn whose transcript lacks the replay's own result: the call failed as before (no result), however many
	// results of other calls are there; it is not read as another planner's.
	const m = fakePi();
	flash(m.pi, toyHook([{ action: "go", arguments: { x: 1 } }]).hook);
	await m.emit("session_start");
	await within<any>(MS, m.turn(), "look, never answered");
	const lost = await within<any>(MS, m.turn(otherTurn({ id: "other_1", name: "go" })), "without its result");
	assert.match(toolCalls(lost)[0]?.arguments.summary ?? "", /^flash error: look failed: no tool result/);
	// A new session in the same process replays from the start.
	h.session.id = "session-new";
	const fresh = await drive(h, () => ({ json: {} }));
	assert.deepEqual(
		fresh.sent.map(([name]) => name),
		["look", "peek", "go"],
	);
});

test("the session's own abort while its turn waits for the plan ends that turn as aborted and ends the replay", async () => {
	const holds = { start: hold(), rewrite: hold(), after: hold() };
	const p = fakePi();
	flash(p.pi, heldHook(holds, { n: 0, from: [] }));
	await p.emit("session_start");
	const own = new AbortController();
	const waiting = p.turn([{ role: "user", content: "Solve the task.", timestamp: 0 }], own.signal);
	await within(MS, holds.start.reached, "the plan's start");
	own.abort();
	const m = await within<any>(MS, waiting, "the aborted turn");
	assert.deepEqual([m.stopReason, m.errorMessage, toolCalls(m)], ["aborted", "Flash replay aborted", []]);
	holds.start.open();
	const after = await within(MS, p.turn(), "the next turn");
	assert.deepEqual(toolCalls(after), []);
	assert.match(textOf(after), /already ran/);
});

test("a request that is not the session's turn and arrives aborted is one error event, reason error", async () => {
	const p = fakePi();
	flash(p.pi, toyHook([]).hook);
	await p.emit("session_start");
	for (const options of [
		{ signal: AbortSignal.abort() },
		{ sessionId: OTHER, signal: AbortSignal.abort() },
		{ sessionId: SESSION, cacheRetention: "none", signal: AbortSignal.abort() },
	]) {
		const events: any[] = [];
		for await (const event of p.ask(options)) events.push(event);
		assert.deepEqual(
			events.map((e) => [e.type, e.reason]),
			[["error", "error"]],
		);
		assertNotATurn(events[0].error);
	}
});

// ---------------------------------------------------------------- LIBERO's hook

/** A goal_swap t3 plan: a Molmo anchor (the bowl) and a SAM3 anchor (the plate). */
function liberoPlans() {
	const dir = mkdtempSync(join(tmpdir(), "flash-"));
	const plan = [
		{
			action: "move_to",
			arguments: { xyz: [0.15, 0.25, 0.95], gripper: -1 },
			anchor: "the bowl",
			offset: [0.05, 0.05],
			anchor_distance: 0.0707,
		},
		{ action: "segment", arguments: { prompt: "the bowl" } },
		{ action: "pi0_pick", arguments: { prompt: "pick up the bowl on the table" } },
		{ action: "set_gripper", arguments: { gripper: 1 } },
		{
			action: "move_to",
			arguments: { xyz: [-0.05, 0.15, 1.0], gripper: 1 },
			anchor: "the plate",
			offset: [0.05, 0.05],
			anchor_distance: 0.0707,
		},
		{ action: "release", arguments: {} },
		{ action: "move_to", arguments: { xyz: [0, 0, 1.1], gripper: -1 } },
	];
	const anchors = [
		{ phrase: "the bowl", locator: "molmo", median_xy: [0.1, 0.2] },
		{ phrase: "the plate", locator: "segment", median_xy: [-0.1, 0.1] },
	];
	writeFileSync(join(dir, "goal_swap_t3_plan.json"), JSON.stringify({ plan }));
	writeFileSync(join(dir, "goal_swap_t3_anchors.json"), JSON.stringify({ anchors }));
	return dir;
}

/** LIBERO's tools as the test plays them: the plate segments at `plate`; the first `pi0_pick` misses. */
function liberoExec(plate: number[]) {
	let picks = 0;
	let camera = "agentview";
	const motion = (extra: Record<string, unknown> = {}) => ({
		json: { result: {}, terminated: false, truncated: false, state: { robot0_eef_pos: [0.1, 0.2, 0.9] }, ...extra },
	});
	return (name: string, args: any): Result => {
		if (name === "segment") return { json: { world_xyz: plate } };
		if (name === "back_project") {
			camera = args.camera;
			return { json: { world_xyz: camera === "agentview" ? [0.13, 0.22, 0.9] : [0.14, 0.22, 0.9] } };
		}
		if (name === "pi0_pick") return motion({ result: { success: ++picks > 1 } });
		if (name === "release") return { text: "Episode already ended (terminated=true, truncated=false)." };
		return motion();
	};
}

const libero = (flags: Record<string, unknown>) => {
	const p = fakePi(flags);
	const hook: RobotSpec["flash"] = liberoFlash(p.pi, () => ({ suite: "libero_goal_swap", task: "3" }));
	if (hook) flash(p.pi, hook);
	return p;
};

test("LIBERO with --molmo off replays the recorded calls verbatim, without pick retries", async () => {
	const p = libero({ molmo: "off", "flash-plans": liberoPlans() });
	const out = await drive(p, liberoExec([-0.1, 0.1, 0.9]));
	assert.deepEqual(out.sent, [
		["view_env_state", {}],
		["segment", { prompt: "the plate", camera: "agentview", min_score: 0.2 }],
		["move_to", { xyz: [0.15, 0.25, 0.95], gripper: -1 }],
		["pi0_pick", { prompt: "pick up the bowl on the table" }],
		["set_gripper", { gripper: 1 }],
		["move_to", { xyz: [-0.05, 0.15, 1.0], gripper: 1 }],
		["release", {}],
	]);
	assert.match(out.notes, /the bowl kept at its recorded position \(no Molmo\)/);
	assert.equal(out.finish.status, "success");
	assert.match(out.finish.summary, /replayed the goal_swap_t3 program: 7 actions, 2 anchors re-localized/);
});

test("--flash-reanchor is on|off: off replays without Molmo, and the old `=false` is an invalid replay", async () => {
	// Bug 43: pi sets a boolean extension flag to true whatever value follows it, so the old
	// `--flash-reanchor=false` never held; the flag is a string with two values (pi keeps a
	// string flag's value as given).
	const stub = (v: unknown) => ({ getFlag: () => v }) as unknown as ExtensionAPI;
	assert.deepEqual([reanchor(stub(undefined)), reanchor(stub("on")), reanchor(stub(" ON "))], [true, true, true]);
	assert.equal(reanchor(stub("off")), false);
	assert.throws(() => reanchor(stub("false")), /--flash-reanchor takes on or off, not "false"/);
	const off = libero({ "flash-reanchor": "off", "flash-plans": liberoPlans() });
	const out = await drive(off, liberoExec([-0.1, 0.1, 0.9]));
	assert.match(out.notes, /the bowl kept at its recorded position \(no Molmo\)/);
	assert.equal(out.finish.status, "success");
	const bad = libero({ "flash-reanchor": "false", "flash-plans": liberoPlans() });
	const invalid = await drive(bad, liberoExec([-0.1, 0.1, 0.9]));
	assert.equal(invalid.finish.status, "failure");
	assert.match(
		invalid.finish.summary,
		/^flash error: no program to replay: --flash-reanchor takes on or off, not "false"/,
	);
});

test("LIBERO with Molmo re-localizes anchors, refines from the wrist, retries a pick, and carries the held offset", async (t) => {
	const queries: string[] = [];
	const server = createServer((req, res) => {
		let body = "";
		req.on("data", (c) => {
			body += c;
		});
		req.on("end", () => {
			const { method, kwargs } = JSON.parse(body) as { method: string; kwargs: { query?: string } };
			if (method === "molmo.ground") queries.push(String(kwargs.query));
			const result = method === "molmo.ground" ? { point_xy: [256, 256], image_size: [512, 512] } : "ok";
			res.end(JSON.stringify({ ok: true, result }));
		});
	});
	await new Promise<void>((r) => server.listen(0, "127.0.0.1", r));
	t.after(() => {
		server.closeAllConnections();
		server.close();
	});
	const molmo = `http://127.0.0.1:${(server.address() as AddressInfo).port}`;
	const p = libero({ molmo, "flash-plans": liberoPlans() });
	const out = await drive(p, liberoExec([-0.12, 0.11, 0.9]));
	const names = out.sent.map(([n]) => n);
	const bp = (n: number) => Array<string>(n).fill("back_project");
	assert.deepEqual(names, [
		"view_env_state",
		...bp(9), // the bowl, profiled in agentview
		"segment", // the plate, by SAM3
		"move_to", // park over the bowl
		...bp(9), // and read it again from the wrist
		"move_to",
		"pi0_pick", // misses
		"move_to", // its approach, again
		"pi0_pick",
		"set_gripper",
		...bp(9), // the held body
		"move_to",
		"release",
	]);
	assert.deepEqual(queries, [
		"the bowl",
		"the center of the bowl directly below the gripper",
		"the body of the bowl held in the gripper",
	]);
	// Molmo's point (256, 256) of 512 is (512, 512) in the 1024 image; the profile runs down its column.
	assert.deepEqual(out.sent[1][1], { row: 467, col: 512, camera: "agentview", resolution: "high" });
	// Parked at the plan's highest waypoint.
	const moves = out.sent.filter(([n]) => n === "move_to").map(([, a]) => a);
	assert.deepEqual(moves[0], { xyz: [0.13, 0.22, 1.1], gripper: -1, step_clip: 0.02, max_steps: 150, tol: 0.012 });
	// The bowl refined to the wrist reading (0.14, 0.22), plus its recorded offset.
	assert.deepEqual(moves[1], { xyz: [0.19, 0.27, 0.95], gripper: -1 });
	assert.deepEqual(moves[2], moves[1]);
	const pick = out.sent.find(([n]) => n === "pi0_pick")?.[1];
	assert.deepEqual(pick, {
		prompt: "pick up the bowl on the table",
		lift_thresh: 0.04,
		gripper_closed_thresh: 0.07,
		gripper_open_thresh: 0.003,
		descent_thresh: 0.0,
	});
	// The carry targets the plate's live reading plus its offset, less the held body's offset from the gripper.
	const held = [0.14 - 0.0231 - 0.1, 0.22 + 0.0029 - 0.2];
	const carry = moves[3].xyz as number[];
	assert.ok(Math.abs(carry[0] - (-0.07 - held[0])) < 1e-4, `carry x ${carry[0]}`);
	assert.ok(Math.abs(carry[1] - (0.16 - held[1])) < 1e-4, `carry y ${carry[1]}`);
	assert.match(out.notes, /the bowl refined by 0\.010/);
	assert.match(out.notes, /held offset \(0\.0169,0\.0229\)/);
	assert.equal(out.finish.status, "success");
});

test("LIBERO with --molmo-set surveys the agentview and wrist images in one MolmoPoint call, and falls back to the wrist point", async (t) => {
	const calls: { method: string; kwargs: any }[] = [];
	const server = createServer((req, res) => {
		let body = "";
		req.on("data", (c) => {
			body += c;
		});
		req.on("end", () => {
			const { method, kwargs } = JSON.parse(body) as { method: string; kwargs: any };
			calls.push({ method, kwargs });
			const result =
				method === "molmo.ground_set"
					? {
							points: [{ image_index: 1, pixel_x: 128, pixel_y: 128 }],
							image_sizes: [
								[512, 512],
								[512, 512],
							],
						}
					: method === "molmo.ground"
						? { point_xy: [256, 256], image_size: [512, 512] }
						: "ok";
			res.end(JSON.stringify({ ok: true, result }));
		});
	});
	await new Promise<void>((r) => server.listen(0, "127.0.0.1", r));
	t.after(() => {
		server.closeAllConnections();
		server.close();
	});
	const molmo = `http://127.0.0.1:${(server.address() as AddressInfo).port}`;
	const p = libero({ molmo, "molmo-set": true, "flash-plans": liberoPlans() });
	const out = await drive(p, liberoExec([-0.12, 0.11, 0.9]));
	const set = calls.filter((c) => c.method === "molmo.ground_set");
	assert.equal(set.length, 1, "one call for the one Molmo anchor");
	assert.equal(set[0].kwargs.query, "Point to the bowl.");
	assert.equal(set[0].kwargs.images_base64.length, 2);
	// The wrist point (128, 128) of 512 is (256, 256) in the 1024 image, profiled in the wrist view.
	assert.deepEqual(out.sent[1][1], { row: 211, col: 256, camera: "wrist", resolution: "high" });
	assert.match(out.notes, /the bowl located in the wrist image only/);
	// The refinement and the held body still ask molmo.ground from the wrist.
	assert.deepEqual(
		calls.filter((c) => c.method === "molmo.ground").map((c) => c.kwargs.query),
		["the center of the bowl directly below the gripper", "the body of the bowl held in the gripper"],
	);
	assert.equal(out.finish.status, "success");
});

test("LIBERO Flash runs no program found in the memory library (task_card/ comes from the dataset), named with --flash-plan or not; one in dirs.flash_plans or named outside the library runs", async () => {
	const memory = mkdtempSync(join(tmpdir(), "flash-libero-memory-"));
	mkdirSync(join(memory, "task_card"));
	const code = "RESULT = 1\n";
	const synced = join(memory, "task_card", "goal_swap_t3_program.py");
	writeFileSync(synced, code);
	const exec = () => ({ text: 'run_code: {"status": "ran"}\n{"terminated": true}' });
	const refused = await drive(libero({ molmo: "off", "memory-dir": memory }), exec);
	assert.deepEqual(refused.sent, []);
	assert.equal(
		refused.finish.summary,
		`flash error: no program to replay: ${synced} holds a program, and code runs through run_code only from a plan that --flash-plan names or a dirs.flash_plans directory holds, outside the memory library and the memory's output directory; to replay it, copy it out (the memory sync rewrites the library) and name the copy`,
	);
	// A LIBERO plan from task_card/ that calls run_code is refused the same way, before any call.
	const plans = liberoPlans();
	const plan = JSON.parse(readFileSync(join(plans, "goal_swap_t3_plan.json"), "utf8"));
	plan.plan.splice(1, 0, { action: "run_code", arguments: { code } });
	writeFileSync(join(memory, "task_card", "goal_swap_t3_plan.json"), JSON.stringify(plan));
	writeFileSync(
		join(memory, "task_card", "goal_swap_t3_anchors.json"),
		readFileSync(join(plans, "goal_swap_t3_anchors.json")),
	);
	rmSync(synced);
	const calling = await drive(libero({ molmo: "off", "memory-dir": memory }), exec);
	assert.deepEqual(calling.sent, []);
	assert.match(
		calling.finish.summary,
		/^flash error: no program to replay: the goal_swap_t3 plan calls run_code, and code runs/,
	);
	writeFileSync(synced, code);
	const own = mkdtempSync(join(tmpdir(), "flash-plans-"));
	writeFileSync(join(own, "goal_swap_t3_program.py"), code);
	const named = join(own, "goal_swap_t3_program.py");
	for (const flags of [{ "flash-plans": own }, { "memory-dir": memory, "flash-plan": named }]) {
		const ran = await drive(libero({ molmo: "off", ...flags }), exec);
		assert.deepEqual([ran.sent, ran.finish.status], [[["run_code", { code }]], "success"], JSON.stringify(flags));
	}
	// The library's own program named with --flash-plan is refused like one found there.
	const inLibrary = await drive(libero({ molmo: "off", "memory-dir": memory, "flash-plan": synced }), exec);
	assert.deepEqual(inLibrary.sent, []);
	assert.match(inLibrary.finish.summary, / holds a program, and code runs through run_code only from a plan that/);
});

test("a replay records the program library it read by digest: dirs.flash_plans, the one file --flash-plan names, none for a plan from the memory library", async () => {
	// The session's directory holds a file: a replay that took it for a program library would name it.
	const cwd = mkdtempSync(join(tmpdir(), "flash-cwd-"));
	writeFileSync(join(cwd, "notes.md"), "not a plan\n");
	const mount = (flags: Record<string, unknown>) => {
		const p = fakePi(flags, { cwd });
		const hook = liberoFlash(p.pi, () => ({ suite: "libero_goal_swap", task: "3" })) as FlashHook<FlashProgram>;
		return { p, fl: flash(p.pi, hook) };
	};
	const plans = liberoPlans();
	const own = mount({ molmo: "off", "flash-plans": plans });
	await own.p.emit("session_start");
	assert.equal(own.fl.plansDigest(), null);
	assert.equal((await drive(own.p, liberoExec([-0.1, 0.1, 0.9]))).finish.status, "success");
	assert.equal(own.fl.plansDigest(), libraryDigest(plans, "skill"));
	await own.p.emit("session_start");
	assert.equal(own.fl.plansDigest(), null);
	// The one file --flash-plan names.
	const memory = mkdtempSync(join(tmpdir(), "flash-libero-memory-"));
	mkdirSync(join(memory, "task_card"));
	const named = join(mkdtempSync(join(tmpdir(), "flash-plans-")), "goal_swap_t3_program.py");
	writeFileSync(named, "RESULT = 1\n");
	const one = mount({ molmo: "off", "memory-dir": memory, "flash-plan": named });
	const ran = await drive(one.p, () => ({ text: 'run_code: {"status": "ran"}\n{"terminated": true}' }));
	assert.equal(ran.finish.status, "success");
	assert.equal(one.fl.plansDigest(), fileLibraryDigest(named));
	// A plan from the memory library: the memory's digest names it.
	for (const suffix of ["plan", "anchors"])
		writeFileSync(
			join(memory, "task_card", `goal_swap_t3_${suffix}.json`),
			readFileSync(join(plans, `goal_swap_t3_${suffix}.json`)),
		);
	const lib = mount({ molmo: "off", "memory-dir": memory });
	assert.equal((await drive(lib.p, liberoExec([-0.1, 0.1, 0.9]))).finish.status, "success");
	assert.equal(lib.fl.plansDigest(), null);
});

test("LIBERO Flash refuses a LIBERO-plus episode: plan task indices are pro ones", () => {
	const plans = liberoPlans();
	const hook = (liberoType: string) =>
		liberoFlash(fakePi({ molmo: "off", "flash-plans": plans }).pi, () => ({
			suite: "libero_goal_swap",
			task: "3",
			liberoType,
		}));
	assert.throws(() => hook("plus").load("/"), /not LIBERO-plus/);
	assert.equal((hook("pro").load("/") as FlashProgram).name, "goal_swap_t3");
});

test("LIBERO Flash replays a standard suite's plan (libero_goal task 3 is goal_t3) and refuses an unknown suite", () => {
	const plans = liberoPlans();
	for (const suffix of ["plan", "anchors"])
		writeFileSync(join(plans, `goal_t3_${suffix}.json`), readFileSync(join(plans, `goal_swap_t3_${suffix}.json`)));
	const hook = (suite: string) =>
		liberoFlash(fakePi({ molmo: "off", "flash-plans": plans }).pi, () => ({ suite, task: "3", liberoType: "pro" }));
	assert.equal((hook("libero_goal").load("/") as FlashProgram).name, "goal_t3");
	assert.equal((hook("libero_goal_swap").load("/") as FlashProgram).name, "goal_swap_t3");
	assert.throws(() => hook("libero_90").load("/"), /cover libero_\{10,goal,object,spatial\}/);
});

test("LIBERO Flash plans are generated from standard-suite traces as well as LIBERO-Pro ones", () => {
	const dir = mkdtempSync(join(tmpdir(), "flash-gen-"));
	const recipe = `${JSON.stringify({ action: "move_to", xyz: [0.1, 0.2, 1.0] })}\n`;
	for (const [tag, suite, key] of [
		["goal_t3_s7", "libero_goal", "goal_t3"],
		["goal_swap_t3_s7", "libero_goal_swap", "goal_swap_t3"],
		["10_t2_s0", "libero_10", "10_t2"],
	]) {
		writeFileSync(
			join(dir, `${tag}.json`),
			JSON.stringify({
				terminated: true,
				suite,
				task_language: tag.startsWith("10") ? "put the black bowl on the stove" : "put the bowl on the plate",
			}),
		);
		writeFileSync(join(dir, `${tag}_recipe.jsonl`), recipe);
		const out = generateFlashPlan({
			audit: join(dir, `${tag}.json`),
			recipe: join(dir, `${tag}_recipe.jsonl`),
			destination: join(dir, "flash"),
		});
		assert.equal(`${out.family}_${out.key}`, key);
		assert.ok(existsSync(join(dir, "flash", `${key}_plan.json`)), key);
	}
	// The audit's suite must still agree with its file name.
	writeFileSync(
		join(dir, "object_t1_s0.json"),
		JSON.stringify({
			terminated: true,
			suite: "libero_object_swap",
			task_language: "pick up the ketchup and place it in the basket",
		}),
	);
	writeFileSync(join(dir, "object_t1_s0_recipe.jsonl"), recipe);
	assert.throws(
		() =>
			generateFlashPlan({
				audit: join(dir, "object_t1_s0.json"),
				recipe: join(dir, "object_t1_s0_recipe.jsonl"),
				destination: dir,
			}),
		/suite="libero_object_swap" does not match filename \(libero_object\)/,
	);
	writeFileSync(join(dir, "90_t1_s0.json"), "{}");
	assert.throws(
		() =>
			generateFlashPlan({
				audit: join(dir, "90_t1_s0.json"),
				recipe: join(dir, "90_t1_s0_recipe.jsonl"),
				destination: dir,
			}),
		/must be <10\|goal\|object\|spatial>\[_<task\|swap>\]/,
	);
});

test("a malformed model audit is read leniently, else restated by a structured re-ask, else refused with why", () => {
	const dir = mkdtempSync(join(tmpdir(), "flash-audit-"));
	const recipe = join(dir, "goal_t3_s7_recipe.jsonl");
	writeFileSync(recipe, `${JSON.stringify({ action: "move_to", xyz: [0.1, 0.2, 1.0] })}\n`);
	const audit = join(dir, "goal_t3_s7.json");
	// Muse's usual slips: a leading comment, single quotes, a trailing comma.
	writeFileSync(
		audit,
		"// solved on the first try\n{'terminated': true, 'task_language': 'put the bowl on the plate', 'seed': 7,}",
	);
	const notes: string[] = [];
	const out = generateFlashPlan({ audit, recipe, destination: join(dir, "flash"), note: (l) => notes.push(l) });
	assert.equal(out.language, "put the bowl on the plate");
	assert.match(notes.join("\n"), /is not strict JSON; read it after repairing its syntax/);
	// Beyond repair: the re-ask gets the text, the error and exactly the fields, and its reply is used.
	writeFileSync(audit, "Audit: terminated = yes. Task: put the bowl on the plate. {oops");
	const prompts: string[] = [];
	const reask = (prompt: string) => {
		prompts.push(prompt);
		return '```json\n{"terminated": true, "task_language": "put the bowl on the plate", "suite": "libero_goal", "task_id": 3, "seed": null}\n```';
	};
	const doc = readAudit(audit, reask, (l) => notes.push(l));
	assert.deepEqual(doc, {
		terminated: true,
		task_language: "put the bowl on the plate",
		suite: "libero_goal",
		task_id: 3,
	});
	assert.equal(prompts.length, 1);
	assert.match(prompts[0], /does not parse \(not JSON even leniently: /);
	assert.match(prompts[0], /terminated = yes\. Task: put the bowl on the plate/);
	for (const k of Object.keys(AUDIT_FIELDS)) assert.match(prompts[0], new RegExp(`- ${k}: `));
	assert.match(notes.at(-1) ?? "", /used the model's restatement of terminated, task_language, suite, task_id, seed/);
	assert.equal(generateFlashPlan({ audit, recipe, destination: join(dir, "flash"), reask }).key, "t3");
	// A restatement that misses a field, or no re-ask at all, refuses the audit and says why.
	assert.throws(
		() => readAudit(audit, () => '{"terminated": "yes", "task_language": "x"}'),
		/the re-ask gave bad terminated/,
	);
	assert.throws(() => readAudit(audit, () => "I cannot tell."), /the re-ask gave no JSON object/);
	assert.throws(() => readAudit(audit), /not JSON even leniently.*pass --reask-model/);
});
