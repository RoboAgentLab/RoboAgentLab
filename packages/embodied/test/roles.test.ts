import assert from "node:assert/strict";
import { mkdtempSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { test } from "node:test";
import { type AssistantMessage, createAssistantMessageEventStream, type Model } from "@earendil-works/pi-ai";
import type { ExtensionAPI } from "@earendil-works/pi-coding-agent";
import { Type } from "typebox";
import { plannerOf } from "../src/planner/kind.ts";
import {
	MAX_PASSES,
	MAX_PAST,
	parseRoles,
	ROLES_ENTRY,
	reported,
	roleNote,
	roles,
	rolesArgs,
} from "../src/planner/roles.ts";
import { defineRobot, RESULT_ENTRY } from "../src/robot.ts";
import { deployFlags } from "./helpers/deployment.ts";

const BASE = "selfhost/muse-glimmer-30b";
const OTHER = "relay/gpt-6-astra";
const ARGV = ["node", "pi", "--model", `roles/${BASE}`];
/** A scripted reply: text and a tool call, an error, or silence until aborted. */
type Script =
	| { text?: string; call?: string; args?: Record<string, string>; cost?: number }
	| { error: string; cost?: number }
	| "hang";
type Scripts = Record<string, Script | Script[]>;

const model = (ref: string): Model<any> => {
	const i = ref.indexOf("/");
	return {
		id: ref.slice(i + 1),
		provider: ref.slice(0, i),
		api: "openai-completions",
		name: ref,
		baseUrl: "",
		reasoning: true,
		input: ["text"],
		cost: { input: 1, output: 1, cacheRead: 0, cacheWrite: 0 },
		contextWindow: ref === OTHER ? 400_000 : 65_536,
		maxTokens: ref === OTHER ? 128_000 : 16_384,
	};
};

function rolesFile(t: { after: (f: () => void) => void }, data: unknown) {
	const d = mkdtempSync(join(tmpdir(), "roles-"));
	t.after(() => rmSync(d, { recursive: true, force: true }));
	const f = join(d, "roles.json");
	writeFileSync(f, typeof data === "string" ? data : JSON.stringify(data));
	return f;
}

const TWO = {
	roles: [
		{ name: "planner", prompt: "Name the next subgoal." },
		{ name: "actor", prompt: "Carry out the subgoal with one tool call." },
	],
};

/** A stub pi and registry; replies are scripted per role, read from the note's "You are the <name>". */
function fakePi(flagValues: Record<string, unknown>) {
	flagValues = deployFlags(flagValues);
	const handlers = new Map<string, ((e: any, c: any) => unknown)[]>();
	const flags: Record<string, unknown> = {};
	const providers: any[] = [];
	const entries: { type: string; data: any }[] = [];
	const tools = new Map<string, any>();
	const scripts: Scripts = {};
	const calls: { role: string; model: string; messages: any[]; options: any }[] = [];
	const pi = {
		on: (name: string, fn: any) => handlers.set(name, [...(handlers.get(name) ?? []), fn]),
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
		events: { emit: () => {}, on: () => () => {} },
	} as unknown as ExtensionAPI;
	const registry = {
		find: (provider: string, id: string) => {
			const ref = `${provider}/${id}`;
			return [BASE, OTHER].includes(ref) ? model(ref) : undefined;
		},
		streamSimple(m: Model<any>, context: { messages: any[] }, options: any) {
			const note = JSON.stringify(context.messages.at(-1)?.content ?? "");
			const role = /You are the ([a-z0-9_-]+)/.exec(note)?.[1] ?? "?";
			calls.push({ role, model: `${m.provider}/${m.id}`, messages: context.messages, options });
			const queued = scripts[role];
			const script: Script = (Array.isArray(queued) ? queued.shift() : queued) ?? {
				text: `${role} says`,
				call: role === "actor" ? "move" : undefined,
			};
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
				stopReason: "stop",
				timestamp: 1,
			};
			if (typeof script === "object" && script.cost !== undefined)
				message.usage.cost = { input: script.cost, output: 0, cacheRead: 0, cacheWrite: 0, total: script.cost };
			let settled = false;
			const settle = (fn: () => void) => {
				if (settled) return;
				settled = true;
				fn();
				stream.end();
			};
			options.signal?.addEventListener("abort", () =>
				settle(() => {
					message.stopReason = "aborted";
					message.errorMessage = "aborted";
					stream.push({ type: "error", reason: "aborted", error: message });
				}),
			);
			if (script === "hang") return stream;
			setTimeout(
				() =>
					settle(() => {
						stream.push({ type: "start", partial: message });
						if ("error" in script) {
							message.stopReason = "error";
							message.errorMessage = script.error;
							stream.push({ type: "error", reason: "error", error: message });
							return;
						}
						if (script.text) message.content.push({ type: "text", text: script.text });
						if (script.call) {
							message.content.push({
								type: "toolCall",
								id: `id_${role}`,
								name: script.call,
								arguments: script.args ?? {},
							});
							message.stopReason = "toolUse";
						}
						stream.push({ type: "done", reason: message.stopReason as "stop", message });
					}),
				3,
			);
			return stream;
		},
	};
	const ctx = {
		hasUI: false,
		cwd: "/",
		ui: { notify: () => {} },
		model: { provider: "roles", id: BASE, contextWindow: 128_000, maxTokens: 16_384 } as Record<string, unknown>,
		modelRegistry: registry,
		sessionManager: { getBranch: () => [], getSessionId: () => "s" },
	};
	const emit = async (name: string, event: Record<string, unknown> = {}) => {
		for (const fn of handlers.get(name) ?? []) await fn({ type: name, ...event }, ctx);
	};
	const turn = async (signal?: AbortSignal) => {
		const provider = providers.find((p) => p.id === "roles");
		const context = {
			messages: [{ role: "user", content: [{ type: "text", text: "Solve the task." }], timestamp: 1 }],
		};
		const stream = provider.streamSimple(provider.getModels()[0], context, {
			signal,
			reasoning: "low",
			sessionId: "s",
		});
		for await (const _ of stream);
		const message: AssistantMessage = await stream.result();
		for (const fn of handlers.get("message_end") ?? []) await fn({ type: "message_end", message }, ctx);
		return message;
	};
	const turns = () => entries.filter((e) => e.type === ROLES_ENTRY).map((e) => e.data);
	return { pi, ctx, emit, turn, providers, entries, turns, scripts, calls, tools };
}

test("rolesArgs reads the last --model; off without roles/...", () => {
	assert.deepEqual(rolesArgs(ARGV), { base: BASE });
	assert.deepEqual(rolesArgs([`--model=roles/${OTHER}`]), { base: OTHER });
	assert.deepEqual(rolesArgs(["--model", `roles/${BASE}`, "--model", OTHER]), { base: undefined });
	const f = fakePi({});
	assert.equal(roles(f.pi, ["node", "pi", "--model", BASE]), undefined);
	assert.deepEqual(f.providers, []);
});

test("a roles file is checked, and each mistake is named", () => {
	assert.deepEqual(parseRoles(JSON.stringify(TWO)), [
		{ name: "planner", prompt: "Name the next subgoal.", when: "every_turn" },
		{ name: "actor", prompt: "Carry out the subgoal with one tool call.", when: "every_turn" },
	]);
	const bad = (data: unknown, re: RegExp) =>
		assert.throws(() => parseRoles(typeof data === "string" ? data : JSON.stringify(data), "r.json"), re);
	bad("{", /roles: r\.json is not JSON/);
	bad({ roles: [] }, /must be \{"roles": \[\.\.\.\]\} with 1 to 8 roles/);
	bad({ roles: Array(9).fill({ name: "a", prompt: "p" }) }, /1 to 8 roles/);
	bad({ roles: [{ name: "Actor", prompt: "p" }] }, /r\.json role 1 needs a name of lower-case letters/);
	bad(
		{
			roles: [
				{ name: "a", prompt: "p" },
				{ name: "a", prompt: "q" },
			],
		},
		/role 2: the name a is used twice/,
	);
	bad({ roles: [{ name: "a", prompt: " " }] }, /role 1 \(a\) needs a prompt of 1 to 8000 characters/);
	bad({ roles: [{ name: "a", prompt: "p", model: "gpt" }] }, /role 1 \(a\): model must be provider\/id/);
	bad(
		{ roles: [{ name: "a", prompt: "p", when: "sometimes" }] },
		/when must be every_turn, first_turn or at_boundary/,
	);
	bad({ roles: [{ name: "a", prompt: "p", arms: ["left"] }] }, /role 1 has unknown keys: arms/);
	bad({ roles: [{ name: "a", prompt: "p", tools: [] }] }, /role 1 \(a\): tools must be a list of tool names/);
	bad({ roles: [{ name: "a", prompt: "p", tools: "move" }] }, /tools must be a list/);
	bad(
		{
			roles: [
				{ name: "a", prompt: "p" },
				{ name: "b", prompt: "q", when: "first_turn" },
			],
		},
		/the last role \(b\) acts, so it speaks every turn/,
	);
});

test("the note names the sequence, the role's place and prompt, and what the roles before it said", () => {
	const list = parseRoles(
		JSON.stringify({ roles: [{ name: "planner", prompt: "Plan.", when: "first_turn" }, ...TWO.roles] }).replace(
			'"planner","prompt":"Name',
			'"critic","prompt":"Name',
		),
	);
	const n = roleNote(
		list,
		2,
		[
			{ name: "planner", turn: 1, text: "1. open 2. pick" },
			{ name: "critic", turn: 3, text: "drawer first" },
		],
		3,
	);
	assert.match(
		n,
		/^\[roles\] The next step is decided by a fixed sequence of roles: planner → critic → actor\. You are the actor, the last: you act\.\n\nCarry out/,
	);
	assert.match(
		n,
		/<role name="planner" turn="1">\n1\. open 2\. pick\n<\/role>\n\n<role name="critic">\ndrawer first\n<\/role>/,
	);
	assert.match(n, /make the tool calls yourself\.$/);
	const first = roleNote(list, 0, [], 1);
	assert.doesNotMatch(first, /roles before you/);
	assert.match(first, /Do not call tools: none of your calls would run, the actor acts\.$/);
});

test("each role is asked in order with the transcript and its note; the last role's call is the turn, with every call's cost", async (t) => {
	const f = fakePi({ roles: rolesFile(t, TWO) });
	const ro = roles(f.pi, ARGV)!;
	await f.emit("session_start");
	f.scripts.planner = { text: "open the drawer", call: "move" }; // a call it makes anyway does not run
	f.scripts.actor = { text: "opening", call: "open_drawer" };
	const m = await f.turn();
	assert.equal(m.stopReason, "toolUse");
	assert.deepEqual(
		m.content.filter((c) => c.type === "toolCall").map((c) => c.name),
		["open_drawer"],
	);
	assert.deepEqual(
		f.calls.map((c) => c.role),
		["planner", "actor"],
	);
	assert.equal(f.calls[0].messages[0].content[0].text, "Solve the task.");
	assert.match(
		JSON.stringify(f.calls[1].messages.at(-1).content),
		/<role name=\\"planner\\">\\nopen the drawer\\n<\/role>/,
	);
	assert.equal(f.calls[1].options.reasoning, "low");
	assert.equal(Number(m.usage.cost.total.toFixed(6)), 0.04);
	assert.equal(m.usage.totalTokens, 110);
	const [entry] = f.turns();
	assert.deepEqual(
		entry.roles.map((r: any) => [r.name, r.ok, r.text, r.dropped_calls, r.reused]),
		[
			["planner", true, "open the drawer", 1, false],
			["actor", true, "opening", 0, false],
		],
	);
	assert.equal(entry.cost_usd, 0.04);
	assert.deepEqual(ro.result().roles, {
		names: ["planner", "actor"],
		models: [BASE, BASE],
		turns: 1,
		calls: 2,
		failures: 0,
		dropped_calls: 1,
		cost_usd: 0.04,
	});
	assert.equal(plannerOf(["roles"]), "roles");
});

test("a first-turn role speaks once and is shown to every later turn; a role's own model is asked", async (t) => {
	const file = rolesFile(t, {
		roles: [{ name: "planner", prompt: "Plan once.", when: "first_turn", model: OTHER }, TWO.roles[1]],
	});
	const f = fakePi({ roles: file });
	f.ctx.model.contextWindow = 1_000_000;
	roles(f.pi, ARGV);
	await f.emit("session_start");
	assert.equal(f.ctx.model.contextWindow, 65_536, "sized to the smallest role model");
	f.scripts.planner = { text: "1. open 2. pick" };
	await f.turn();
	await f.turn();
	assert.deepEqual(
		f.calls.map((c) => [c.role, c.model]),
		[
			["planner", OTHER],
			["actor", BASE],
			["actor", BASE],
		],
	);
	assert.match(
		JSON.stringify(f.calls[2].messages.at(-1).content),
		/<role name=\\"planner\\" turn=\\"1\\">\\n1\. open 2\. pick/,
	);
	assert.deepEqual(f.turns()[1].roles[0], {
		name: "planner",
		model: OTHER,
		ok: true,
		text: "1. open 2. pick",
		dropped_calls: 0,
		reused: true,
		cost_usd: 0,
		tokens: 0,
		ms: 0,
	});
	// a new session forgets it
	await f.emit("session_start");
	await f.turn();
	assert.equal(f.calls.at(-2)?.role, "planner");
});

test("a failing role fails the turn with its error and asks no later role; a failed first-turn role is asked again", async (t) => {
	const file = rolesFile(t, { roles: [{ name: "planner", prompt: "Plan once.", when: "first_turn" }, TWO.roles[1]] });
	const f = fakePi({ roles: file });
	const ro = roles(f.pi, ARGV)!;
	await f.emit("session_start");
	f.scripts.planner = { error: "Request failed (503): down", cost: 0.05 };
	const m = await f.turn();
	assert.equal(m.stopReason, "error");
	assert.equal(m.errorMessage, "Request failed (503): down (roles: the planner failed)");
	assert.equal(Number(m.usage.cost.total.toFixed(6)), 0.05);
	assert.deepEqual(
		f.calls.map((c) => c.role),
		["planner"],
	);
	delete f.scripts.planner;
	await f.turn();
	assert.deepEqual(
		f.calls.map((c) => c.role),
		["planner", "planner", "actor"],
	);
	assert.equal(ro.result().roles.failures, 1);
	// the last role failing ends the turn with its own error
	f.scripts.actor = { error: "Request failed (429): slow down" };
	const last = await f.turn();
	assert.equal(last.errorMessage, "Request failed (429): slow down");
});

test("--roles-timeout fails a role that runs too long; an abort ends the turn as aborted", async (t) => {
	const f = fakePi({ roles: rolesFile(t, TWO), "roles-timeout": "0.05" });
	roles(f.pi, ARGV);
	await f.emit("session_start");
	f.scripts.planner = "hang";
	const m = await f.turn();
	assert.equal(m.errorMessage, "timed out after 0.05 s (roles: the planner failed)");
	const abort = new AbortController();
	f.scripts.planner = { text: "ok" };
	f.scripts.actor = "hang";
	setTimeout(() => abort.abort(), 30);
	const a = await f.turn(abort.signal);
	assert.equal(a.stopReason, "aborted");
});

test("configuration errors end the turn before any role is asked: no --roles, an unknown model, a model that plays the session's episode", async (t) => {
	for (const [flags, re] of [
		[{}, /roles: --model roles\/<base> needs --roles <file>/],
		[
			{ roles: rolesFile(t, { roles: [{ name: "a", prompt: "p", model: "nowhere/x" }] }) },
			/roles: unknown model nowhere\/x \(a\)/,
		],
		[
			{ roles: rolesFile(t, { roles: [{ name: "a", prompt: "p", model: "flash/replay" }] }) },
			/roles: a flash model plays the session's own episode .* cannot be a role \(a\)/,
		],
		[{ roles: rolesFile(t, "{") }, /is not JSON/],
	] as const) {
		const f = fakePi(flags);
		roles(f.pi, ARGV);
		await f.emit("session_start");
		const m = await f.turn();
		assert.equal(m.stopReason, "error");
		assert.match(m.errorMessage ?? "", re);
		assert.deepEqual(f.calls, []);
		assert.deepEqual(f.turns(), []);
	}
});

test("defineRobot mounts it from argv; the result row carries roles and planner: roles", async (t) => {
	const f = fakePi({ roles: rolesFile(t, TWO), "max-cost": "10" });
	const argv = process.argv;
	process.argv = [...ARGV];
	t.after(() => {
		process.argv = argv;
	});
	defineRobot(f.pi, {
		name: "toy",
		task: [],
		keepImages: 1,
		start: async () => ["finish"],
		result: () => ({}),
		finish: {
			description: "finish",
			parameters: Type.Object({ status: Type.String(), summary: Type.String() }),
			result: (p) => ({ content: [{ type: "text", text: p.status }], details: p }),
		},
	});
	assert.equal(f.providers.length, 1);
	await f.emit("session_start");
	await f.emit("agent_start");
	await f.turn();
	await f.tools.get("finish").execute("1", { status: "success", summary: "ok" });
	await f.emit("agent_end");
	const [result] = f.entries.filter((e) => e.type === RESULT_ENTRY).map((e) => e.data);
	assert.equal(result.cost_usd, 0.04);
	assert.deepEqual(result.roles, {
		names: ["planner", "actor"],
		models: [BASE, BASE],
		turns: 1,
		calls: 2,
		failures: 0,
		dropped_calls: 0,
		cost_usd: 0.04,
	});
	assert.equal(result.planner, "roles");
});

const LEVELS = (every?: number) => ({
	roles: [
		{ name: "director", prompt: "Set one subgoal.", model: OTHER, when: "at_boundary", ...(every ? { every } : {}) },
		TWO.roles[1],
	],
});
const act = { text: "moving", call: "move" };
const noteOf = (c: { messages: any[] }) => c.messages.at(-1).content[0].text as string;

test("reported reads the last report line of a text", () => {
	assert.equal(reported("I moved on. The SUBGOAL DONE marker comes later."), undefined);
	assert.equal(reported("SUBGOAL DONEISH"), undefined);
	assert.deepEqual(reported("ok\n**SUBGOAL DONE**"), { why: "done", line: "**SUBGOAL DONE**" });
	assert.deepEqual(reported("SUBGOAL DONE\nno:\nSUBGOAL FAILED: it slipped"), {
		why: "failed",
		line: "SUBGOAL FAILED: it slipped",
	});
});

test("a roles file's upper role: every goes with at_boundary and is a whole number, and the last role cannot be one", () => {
	assert.deepEqual(parseRoles(JSON.stringify(LEVELS(4)))[0], {
		name: "director",
		prompt: "Set one subgoal.",
		model: OTHER,
		when: "at_boundary",
		every: 4,
	});
	const bad = (first: object, re: RegExp) =>
		assert.throws(() => parseRoles(JSON.stringify({ roles: [first, TWO.roles[1]] })), re);
	const upper = LEVELS().roles[0];
	bad({ ...upper, when: "sometimes" }, /when must be every_turn, first_turn or at_boundary/);
	bad({ ...upper, when: "first_turn", every: 2 }, /every goes with when at_boundary/);
	for (const every of [0, 1.5, "3"]) bad({ ...upper, every }, /every must be a whole number of turns, at least 1/);
	assert.throws(() => parseRoles(JSON.stringify({ roles: [upper] })), /the last role \(director\) acts/);
});

test("the upper role sets a subgoal that stands until the last role reports; a report without a call is answered in the same turn", async (t) => {
	const f = fakePi({ roles: rolesFile(t, LEVELS()) });
	const ro = roles(f.pi, ARGV)!;
	await f.emit("session_start");
	assert.equal(ro.hierarchy(), false);
	f.scripts.director = [{ text: "reach the cup" }, { text: "lift the cup" }];
	f.scripts.actor = [act, act, { text: "there\nSUBGOAL DONE" }, { text: "lifting", call: "lift" }, act];
	await f.turn();
	await f.turn();
	const m = await f.turn();
	assert.deepEqual(
		f.calls.map((c) => [c.role, c.model]),
		[
			["director", OTHER],
			["actor", BASE],
			["actor", BASE],
			["actor", BASE],
			["director", OTHER],
			["actor", BASE],
		],
	);
	assert.match(noteOf(f.calls[0]), /Set the first subgoal: the actor acts on it/);
	assert.match(noteOf(f.calls[2]), /<role name="director" turn="1">\nreach the cup/);
	assert.match(noteOf(f.calls[2]), /set by the director, who speaks again only when you report/);
	assert.match(noteOf(f.calls[4]), /The actor reported on your last subgoal: SUBGOAL DONE/);
	assert.match(noteOf(f.calls[4]), /Your subgoals so far:\n- reach the cup\n {2}ended: SUBGOAL DONE\n/);
	assert.doesNotMatch(noteOf(f.calls[4]), /<role/, "the subgoal that ended is not shown as another role's word");
	assert.match(noteOf(f.calls[5]), /lift the cup/);
	assert.doesNotMatch(noteOf(f.calls[5]), /reach the cup/);
	// The turn is the call made for the new subgoal, at the cost of all four calls.
	assert.deepEqual(
		m.content.filter((c) => c.type === "toolCall").map((c) => c.name),
		["lift"],
	);
	assert.equal(Number(m.usage.cost.total.toFixed(6)), 0.06);
	assert.deepEqual(
		f.turns()[2].roles.map((r: any) => [r.name, r.reused, r.asked, r.pass]),
		[
			["director", true, undefined, undefined],
			["actor", false, undefined, undefined],
			["director", false, "done", 2],
			["actor", false, undefined, 2],
		],
	);
	assert.deepEqual((ro.result().roles as any).subgoals, { first: 1, done: 1, failed: 0, every: 0 });
	assert.equal(ro.hierarchy(), true);
	// The next turn follows the new subgoal, not the first one.
	await f.turn();
	assert.match(noteOf(f.calls.at(-1)!), /<role name="director" turn="3">\nlift the cup/);
	// A new session starts without a subgoal.
	await f.emit("session_start");
	assert.equal(ro.hierarchy(), false);
	await f.turn();
	assert.match(noteOf(f.calls.at(-2)!), /Set the first subgoal/);
	assert.doesNotMatch(noteOf(f.calls.at(-2)!), /subgoals so far/);
});

test("a report beside a call lets the call run and asks the upper role on the next turn, with the reason", async (t) => {
	const f = fakePi({ roles: rolesFile(t, LEVELS()) });
	const ro = roles(f.pi, ARGV)!;
	await f.emit("session_start");
	f.scripts.actor = [{ text: "SUBGOAL FAILED: it is behind the box", call: "open" }, act, act];
	const m = await f.turn();
	assert.equal(m.stopReason, "toolUse");
	assert.equal(f.calls.length, 2);
	await f.turn();
	await f.turn();
	assert.deepEqual(
		f.calls.map((c) => c.role),
		["director", "actor", "director", "actor", "actor"],
	);
	assert.match(noteOf(f.calls[2]), /SUBGOAL FAILED: it is behind the box/);
	assert.deepEqual((ro.result().roles as any).subgoals, { first: 1, done: 0, failed: 1, every: 0 });
});

test("finish on a subgoal does not end the episode: the upper role is asked first, and finish after its answer runs", async (t) => {
	const f = fakePi({ roles: rolesFile(t, LEVELS()) });
	const ro = roles(f.pi, ARGV)!;
	await f.emit("session_start");
	const names = (x: any) => x.content.filter((c: any) => c.type === "toolCall").map((c: any) => c.name);
	const over = { text: "over", call: "finish", args: { status: "success", summary: "it is up" } };
	f.scripts.director = [
		{ text: "find the cup" },
		{ text: "lift the cup" },
		{ text: "hold it" },
		{ text: "finish it" },
	];
	f.scripts.actor = [{ text: "found\nSUBGOAL DONE", call: "finish" }, act, over, act, over, over];
	assert.deepEqual(names(await f.turn()), ["move"], "with a report: the turn is the next subgoal's move");
	assert.match(noteOf(f.calls[1]), /finish ends the whole episode, not the subgoal/);
	assert.match(
		noteOf(f.calls[2]),
		/on your last subgoal: SUBGOAL DONE\nThe actor called finish \(.*\): .*\nThat ends .*none of the calls of that reply ran/,
	);
	assert.deepEqual(
		f.turns()[0].roles.map((r: any) => [r.name, r.dropped_calls, r.pass]),
		[
			["director", 0, undefined],
			["actor", 1, undefined],
			["director", 0, 2],
			["actor", 0, 2],
		],
	);
	assert.deepEqual(names(await f.turn()), ["move"], "without a report line too");
	assert.match(noteOf(f.calls[5]), /\n {2}ended: finish \(success\): it is up\n/);
	assert.doesNotMatch(noteOf(f.calls[5]), /reported on your last subgoal/);
	assert.deepEqual(names(await f.turn()), ["finish"], "the upper role answered: the episode ends");
	assert.equal(f.calls.length, 10);
	assert.equal((ro.result().roles as any).dropped_calls, 3);
	assert.deepEqual((ro.result().roles as any).subgoals, { first: 1, done: 3, failed: 0, every: 0 });
});

test("finish runs at once when the upper role spoke at the start of the turn; a held failure counts as one", async (t) => {
	const f = fakePi({ roles: rolesFile(t, LEVELS(1)) });
	const ro = roles(f.pi, ARGV)!;
	await f.emit("session_start");
	const stop = { text: "", call: "finish", args: { status: "failure", summary: "stuck" } };
	f.scripts.actor = [act, stop];
	await f.turn();
	assert.equal((await f.turn()).stopReason, "toolUse");
	assert.equal(f.calls.length, 4, "director, actor, director (every), actor");
	await f.emit("session_start");
	f.scripts.actor = [stop, act];
	await f.turn();
	assert.deepEqual((ro.result().roles as any).subgoals, { first: 1, done: 0, failed: 1, every: 0 });
});

test("without an upper role finish runs at once", async (t) => {
	const f = fakePi({ roles: rolesFile(t, TWO) });
	roles(f.pi, ARGV);
	await f.emit("session_start");
	f.scripts.actor = { text: "over", call: "finish" };
	assert.equal((await f.turn()).stopReason, "toolUse");
	assert.equal(f.calls.length, 2);
});

test("an actor that reports beside finish every time ends the episode on the turn's last pass", async (t) => {
	const f = fakePi({ roles: rolesFile(t, LEVELS()) });
	const ro = roles(f.pi, ARGV)!;
	await f.emit("session_start");
	f.scripts.actor = { text: "SUBGOAL DONE", call: "finish" };
	const m = await f.turn();
	assert.equal(m.stopReason, "toolUse");
	assert.equal(f.calls.filter((c) => c.role === "actor").length, MAX_PASSES);
	assert.equal((ro.result().roles as any).dropped_calls, MAX_PASSES - 1, "the last one ran");
});

test("every asks the upper role again after that many turns without a report", async (t) => {
	const f = fakePi({ roles: rolesFile(t, LEVELS(2)) });
	const ro = roles(f.pi, ARGV)!;
	await f.emit("session_start");
	f.scripts.actor = act;
	for (let i = 0; i < 5; i++) await f.turn();
	assert.deepEqual(
		f.turns().map((e) => e.roles[0].asked),
		["first", undefined, "every", undefined, "every"],
	);
	assert.match(noteOf(f.calls[3]), /has acted 2 turns on your last subgoal without reporting/);
	assert.match(
		noteOf(f.calls[6]),
		/so far:\n- director says\n {2}ended: no report\n- director says\n {2}ended: no report\n/,
	);
	assert.deepEqual((ro.result().roles as any).subgoals, { first: 1, done: 0, failed: 0, every: 2 });
});

test("a turn answers a bounded number of reports; a failed upper role is asked again for the same report", async (t) => {
	const f = fakePi({ roles: rolesFile(t, LEVELS()) });
	roles(f.pi, ARGV);
	await f.emit("session_start");
	f.scripts.actor = { text: "SUBGOAL DONE" };
	const m = await f.turn();
	assert.equal(m.stopReason, "stop");
	assert.equal(f.calls.filter((c) => c.role === "actor").length, MAX_PASSES);
	f.scripts.director = [{ error: "overloaded" }, { text: "next" }];
	f.scripts.actor = act;
	const failed = await f.turn();
	assert.equal(failed.stopReason, "error");
	assert.match(failed.errorMessage ?? "", /overloaded \(roles: the director failed\)/);
	await f.turn();
	assert.match(noteOf(f.calls.at(-2)!), /reported on your last subgoal: SUBGOAL DONE/);
	// Three subgoals ended; the request that failed did not list the third twice.
	assert.equal(noteOf(f.calls.at(-2)!).match(/ended: SUBGOAL DONE/g)?.length, MAX_PASSES);
});

test("without an upper role a report line means nothing", async (t) => {
	const f = fakePi({ roles: rolesFile(t, TWO) });
	const ro = roles(f.pi, ARGV)!;
	await f.emit("session_start");
	f.scripts.actor = { text: "SUBGOAL DONE" };
	await f.turn();
	assert.equal(f.calls.length, 2);
	assert.equal(ro.hierarchy(), false);
	assert.doesNotMatch(noteOf(f.calls[1]), /SUBGOAL/);
});

test("a run whose upper role set a subgoal records loop/hierarchy", async (t) => {
	const f = fakePi({ roles: rolesFile(t, LEVELS()), "max-cost": "10" });
	const argv = process.argv;
	process.argv = [...ARGV];
	t.after(() => {
		process.argv = argv;
	});
	defineRobot(f.pi, {
		name: "toy",
		task: [],
		keepImages: 1,
		start: async () => ["finish"],
		result: () => ({}),
		finish: {
			description: "finish",
			parameters: Type.Object({ status: Type.String(), summary: Type.String() }),
			result: (p) => ({ content: [{ type: "text", text: p.status }], details: p }),
		},
	});
	assert.equal(f.providers.length, 1);
	await f.emit("session_start");
	await f.emit("agent_start");
	await f.turn();
	await f.tools.get("finish").execute("1", { status: "success", summary: "ok" });
	await f.emit("agent_end");
	const [result] = f.entries.filter((e) => e.type === RESULT_ENTRY).map((e) => e.data);
	assert.deepEqual(
		result.modules.filter((m: string) => m.startsWith("loop/")),
		["loop/hierarchy", "loop/roles"],
	);
	assert.deepEqual(result.roles.subgoals, { first: 1, done: 0, failed: 0, every: 0 });
});

test("the upper role is reminded of its last subgoals only, and told how many there were", () => {
	const list = parseRoles(JSON.stringify(LEVELS()));
	const past = Array.from({ length: MAX_PAST + 3 }, (_, i) => ({ text: `goal ${i}`, end: "SUBGOAL DONE" }));
	const note = roleNote(list, 0, [], 9, { why: "done", line: "SUBGOAL DONE" }, past);
	assert.match(note, new RegExp(`the last ${MAX_PAST} of ${MAX_PAST + 3}`));
	assert.equal(note.match(/^- goal/gm)?.length, MAX_PAST);
	assert.match(note, /- goal 14\n/);
	assert.doesNotMatch(note, /- goal 2\n/);
});

/** A hierarchy whose reports are judged by `verdicts`, in order. */
async function judged(
	t: { after: (f: () => void) => void },
	verdicts: ({ refused: boolean; repeated?: boolean; says: string } | Error)[],
) {
	const f = fakePi({ roles: rolesFile(t, LEVELS()) });
	const ro = roles(f.pi, ARGV)!;
	const claims: string[] = [];
	ro.check(() => async (text) => {
		claims.push(text);
		const v = verdicts.shift() ?? { refused: false, says: "complete" };
		if (v instanceof Error) throw v;
		return v;
	});
	await f.emit("session_start");
	f.scripts.director = [{ text: "reach the cup" }, { text: "lift the cup" }, { text: "hold it" }];
	return { f, ro, claims, who: () => f.calls.map((c) => c.role).join(" ") };
}
const DONE = { text: "SUBGOAL DONE" };

test("a refused SUBGOAL DONE goes back to the last role with the reason, and the upper role hears nothing", async (t) => {
	const { f, ro, claims, who } = await judged(t, [{ refused: true, says: "the cup is far" }]);
	assert.equal(ro.upper(), true);
	f.scripts.actor = [DONE, act, act];
	const m = await f.turn();
	assert.equal(m.stopReason, "toolUse");
	assert.equal(who(), "director actor actor");
	assert.deepEqual(claims, ["reach the cup"]);
	assert.match(noteOf(f.calls[2]), /Your report SUBGOAL DONE was not passed on: the cup is far\./);
	assert.match(noteOf(f.calls[2]), /<role name="director">\nreach the cup/, "its subgoal still stands");
	assert.deepEqual(f.turns()[0].roles[1].check, { refused: true, says: "the cup is far" });
	await f.turn();
	assert.equal(who(), "director actor actor actor", "the upper role is not asked on the next turn either");
	assert.doesNotMatch(noteOf(f.calls[3]), /was not passed on/, "the refusal is told once");
	assert.deepEqual((ro.result().roles as any).subgoals, { first: 1, done: 0, failed: 0, every: 0 });
});

test("a refused report beside a call: the call runs, and the last role reads the reason on the next turn", async (t) => {
	const { f, who } = await judged(t, [{ refused: true, says: "not yet" }]);
	f.scripts.actor = [{ text: "SUBGOAL DONE", call: "open" }, act];
	assert.equal((await f.turn()).stopReason, "toolUse");
	await f.turn();
	assert.equal(who(), "director actor actor");
	assert.match(noteOf(f.calls[2]), /was not passed on: not yet/);
});

test("a report taken, repeated or refused with no pass to spare reaches the upper role with what the check said", async (t) => {
	const taken = await judged(t, [{ refused: false, says: "it judged it complete" }]);
	taken.f.scripts.actor = [DONE, act];
	await taken.f.turn();
	assert.equal(taken.who(), "director actor director actor");
	assert.match(noteOf(taken.f.calls[2]), /SUBGOAL DONE\nA check of the report: it judged it complete\n/);
	assert.match(noteOf(taken.f.calls[2]), /ended: SUBGOAL DONE \(it judged it complete\)/);
	const no = { refused: true, says: "no" };
	for (const second of [{ ...no, repeated: true }, no]) {
		const x = await judged(t, [no, second]);
		x.f.scripts.actor = [DONE, DONE, act];
		assert.equal((await x.f.turn()).stopReason, "toolUse", "the loop goes on");
		assert.equal(x.who(), "director actor actor director actor");
		assert.match(noteOf(x.f.calls[3]), /A check of the report: no\n/);
	}
	const at = await judged(t, [{ ...no, repeated: true }]);
	at.f.scripts.actor = [DONE, act];
	await at.f.turn();
	assert.equal(at.who(), "director actor director actor");
});

test("only a SUBGOAL DONE line is checked: a failure, a held finish and a turn's last pass are not", async (t) => {
	const failed = await judged(t, []);
	failed.f.scripts.actor = [{ text: "SUBGOAL FAILED: stuck" }, act];
	await failed.f.turn();
	const held = await judged(t, []);
	held.f.scripts.actor = [{ text: "over", call: "finish", args: { status: "success", summary: "" } }, act];
	await held.f.turn();
	assert.deepEqual([failed.claims, held.claims], [[], []]);
	const last = await judged(t, []);
	last.f.scripts.actor = [DONE, DONE, DONE];
	await last.f.turn();
	assert.equal(last.claims.length, 2);
});

test("a refused report beside finish: neither the finish nor the report goes on", async (t) => {
	const { f, who } = await judged(t, [{ refused: true, says: "no" }]);
	f.scripts.actor = [{ text: "SUBGOAL DONE", call: "finish", args: { status: "success", summary: "" } }, act];
	const m = await f.turn();
	assert.deepEqual(
		m.content.filter((c) => c.type === "toolCall").map((c) => c.name),
		["move"],
	);
	assert.equal(who(), "director actor actor");
	assert.equal(f.turns()[0].roles[1].dropped_calls, 1);
});

test("a check that throws ends the turn, and a new session has no refusal left", async (t) => {
	const { f } = await judged(t, [new Error("aborted by hand"), { refused: true, says: "old" }]);
	f.scripts.actor = [DONE, { text: "SUBGOAL DONE", call: "open" }, act];
	const m = await f.turn();
	assert.deepEqual([m.stopReason, m.errorMessage], ["error", "aborted by hand"]);
	await f.turn();
	await f.emit("session_start");
	await f.turn();
	assert.doesNotMatch(noteOf(f.calls.at(-1)!), /was not passed on/);
});
