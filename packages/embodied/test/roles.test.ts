import assert from "node:assert/strict";
import { mkdtempSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { test } from "node:test";
import { type AssistantMessage, createAssistantMessageEventStream, type Model } from "@earendil-works/pi-ai";
import type { ExtensionAPI } from "@earendil-works/pi-coding-agent";
import { Type } from "typebox";
import { plannerOf } from "../src/planner/kind.ts";
import { parseRoles, ROLES_ENTRY, roleNote, roles, rolesArgs } from "../src/planner/roles.ts";
import { defineRobot, RESULT_ENTRY } from "../src/robot.ts";
import { deployFlags } from "./helpers/deployment.ts";

const BASE = "selfhost/muse-glimmer-30b";
const OTHER = "relay/gpt-6-astra";
const ARGV = ["node", "pi", "--model", `roles/${BASE}`];
/** A scripted reply: text and a tool call, an error, or silence until aborted. */
type Script = { text?: string; call?: string; cost?: number } | { error: string; cost?: number } | "hang";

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
	const scripts: Record<string, Script> = {};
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
			const script: Script = scripts[role] ?? { text: `${role} says`, call: role === "actor" ? "move" : undefined };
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
							message.content.push({ type: "toolCall", id: `id_${role}`, name: script.call, arguments: {} });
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
	bad({ roles: [{ name: "a", prompt: "p", when: "sometimes" }] }, /when must be every_turn or first_turn/);
	bad({ roles: [{ name: "a", prompt: "p", tools: ["move"] }] }, /role 1 has unknown keys: tools/);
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
