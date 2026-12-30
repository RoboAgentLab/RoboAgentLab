// A team of planner agents (../src/planner/team.ts) and the roles' own tools (../src/planner/roles.ts), in real pi
// sessions with a toy robot of two arms: pi's loop runs the calls, the robot base's handlers judge them.

import assert from "node:assert/strict";
import { mkdirSync, mkdtempSync, realpathSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { test } from "node:test";
import type { AssistantMessage, Message } from "@earendil-works/pi-ai";
import { fauxAssistantMessage, fauxToolCall } from "@earendil-works/pi-ai/providers/faux";
import type { ExtensionAPI, FileEntry } from "@earendil-works/pi-coding-agent";
import { Type } from "typebox";
import { episodeFromSession } from "../src/infra/episodes.ts";
import { buildReport, COMPARED, compositionDiff } from "../src/infra/eval-report.ts";
import { PLANNERS } from "../src/planner/kind.ts";
import { MAX_LOOKS, parseSetup, ROLES_ENTRY, type RolesRun, rolesError } from "../src/planner/roles.ts";
import {
	addressed,
	agrees,
	contextOf,
	MAX_IDLE,
	parseTeam,
	refuses,
	TEAM_ENTRY,
	teamError,
	withTools,
} from "../src/planner/team.ts";
import { defineRobot, RESULT_ENTRY } from "../src/robot.ts";
import { llm, PNG, type SessionOptions, vlm, withSession } from "./helpers/pi-session.ts";

type After = { after: (f: () => void) => void };
type Ran = { tool: string; arm?: string }[];

/** A toy robot with two arms: `move` takes an arm, `lift_both` none, `look` returns a picture. */
const toy = (ran: Ran, arms: string[] | undefined, named: string[] | undefined) => (pi: ExtensionAPI) => {
	const r = defineRobot(pi, {
		name: "toy",
		task: [],
		keepImages: 1,
		start: async () => ["move", "lift_both", "look", "finish"],
		result: () => ({}),
		status: () => ({ step: ran.length }),
		units: {
			vectors: { MV_FWD: [1, 0, 0], MV_BACK: [-1, 0, 0], MV_LEFT: [0, -1, 0], MV_RIGHT: [0, 1, 0], MV_UP: [0, 0, 1], MV_DOWN: [0, 0, -1] }, // biome-ignore format: one line
			stepM: 0.02,
			...(arms ? { arms } : {}),
			apply: async (m) => {
				ran.push({ tool: "act", arm: m.arm });
				return { content: [], details: {} };
			},
		},
		finish: {
			description: "finish",
			parameters: Type.Object({ status: Type.String(), summary: Type.String() }),
			result: (p: { status: string }) => ({ content: [{ type: "text" as const, text: p.status }], details: p }),
		},
	});
	r.tool(
		"move",
		"move",
		Type.Object({ arm: Type.Optional(named ? Type.Unsafe<string>({ type: "string", enum: named }) : Type.String()) }),
		async (p: { arm?: string }) => {
			ran.push({ tool: "move", arm: p.arm });
			return { content: [{ type: "text", text: `moved ${p.arm}` }], details: {} };
		},
	);
	r.tool("lift_both", "lift", Type.Object({}), async () => {
		ran.push({ tool: "lift_both" });
		return { content: [{ type: "text", text: "lifted" }], details: {} };
	});
	r.tool("look", "look", Type.Object({}), async () => {
		ran.push({ tool: "look" });
		return {
			content: [
				{ type: "text", text: "a view" },
				{ type: "image", data: PNG, mimeType: "image/png" },
			],
			details: {},
		};
	});
};

const lead = { name: "lead", prompt: "Lead." };
const left = { name: "left", prompt: "Use the left arm.", arms: ["left"] };
const right = { name: "right", prompt: "Use the right arm.", arms: ["right"] };
const HIER = { team: "hierarchical", agents: [lead, left, right] };
const FLAT = { team: "decentralised", rounds: 0, agents: [left, right] };

const say = (text: string) => fauxAssistantMessage(text);
const use = (name: string, args: Record<string, unknown> = {}, text?: string) =>
	fauxAssistantMessage([...(text ? [{ type: "text" as const, text }] : []), fauxToolCall(name, args as never)], {
		stopReason: "toolUse",
	});
const done = (status = "success") => use("finish", { status, summary: "in the bowl" });
/** What an agent answers: a reply, a list of replies in turn, or a function of the note. */
type Answers = Record<string, AssistantMessage[]>;
type Asked = { who: string; note: string; messages: Message[]; tools: string[] };

const toolsIn = (messages: Message[]) => {
	const on = new Set<string>();
	for (const m of messages)
		if (m.role === "system") {
			for (const t of m.toolsAdded ?? []) on.add(t.name);
			for (const t of m.toolsRemoved ?? []) on.delete(t.name);
		}
	return [...on].filter((t) => ["move", "lift_both", "look", "finish"].includes(t)).sort();
};

/** One prompt to a session whose --roles file is `file`; each agent answers its own list, in order. */
async function play(
	t: After,
	file: unknown,
	answers: Answers,
	o: {
		arms?: string[] | null;
		named?: string[];
		flags?: Record<string, string>;
		entries?: FileEntry[];
		prompts?: number;
		abortAt?: number;
		after?: any;
	} = {},
) {
	const base = realpathSync(mkdtempSync(join(tmpdir(), "team-")));
	t.after(() => rmSync(base, { recursive: true, force: true }));
	const path = join(base, "roles.json");
	writeFileSync(path, JSON.stringify(file));
	const ran: Ran = [];
	const asked: Asked[] = [];
	// The scripted model's reference is fixed by pi-ai's faux provider.
	const ref = "faux/faux-1";
	const opts: SessionOptions = {
		argv: ["--model", `roles/${ref}`],
		model: `roles/${ref}`,
		flags: { roles: path, ...o.flags },
		...(o.entries ? { entries: o.entries } : {}),
	};
	const arms = o.arms === null ? undefined : (o.arms ?? ["left", "right"]);
	return withSession(
		base,
		[toy(ran, arms, o.named)],
		async (s) => {
			const answer = (context: { messages: Message[] }) => {
				const last = context.messages.at(-1);
				const note = typeof last?.content === "string" ? last.content : ((last?.content[0] as any)?.text ?? "");
				const who = /You are the ([a-z0-9_-]+)/.exec(note)?.[1] ?? "?";
				asked.push({ who, note, messages: context.messages, tools: toolsIn(context.messages) });
				if (asked.length === o.abortAt) void s.session.abort();
				const next = answers[who]?.shift() ?? say(`${who} has nothing to add`);
				return typeof next === "function" ? (next as () => AssistantMessage)() : next;
			};
			s.faux.setResponses(Array.from({ length: 80 }, () => answer as never));
			for (let i = 0; i < (o.prompts ?? 1); i++) await s.session.prompt("Solve the task.");
			await o.after?.({ ...s, path });
			await s.session.extensionRunner.emit({ type: "session_shutdown", reason: "quit" });
			const entries = s.session.sessionManager.getEntries();
			const data = (type: string) =>
				entries.flatMap((e) => (e.type === "custom" && e.customType === type ? [e.data as any] : []));
			return {
				ran,
				asked,
				order: asked.map((a) => a.who),
				turns: data(TEAM_ENTRY),
				roles: data(ROLES_ENTRY),
				row: data(RESULT_ENTRY).at(-1),
				entries,
				header: s.session.sessionManager.getHeader(),
				results: s.session.messages.flatMap((m) =>
					m.role === "toolResult" ? [`${m.toolName}: ${(m.content[0] as any)?.text}`] : [],
				),
			};
		},
		opts,
	);
}

test("a team file is checked, and each mistake is named", () => {
	const bad = (data: object, why: RegExp) => assert.throws(() => parseSetup(JSON.stringify(data)), why);
	bad({ ...HIER, team: "adaptive" }, /team must be hierarchical or decentralised/);
	bad({ ...HIER, roles: [] }, /keys no team has: roles/);
	bad({ ...HIER, rounds: 1 }, /rounds goes with team decentralised/);
	bad({ ...FLAT, rounds: 4 }, /rounds must be a whole number from 0 to 3/);
	bad({ ...FLAT, replies: 0 }, /replies must be a whole number from 1 to 20/);
	bad({ ...FLAT, agents: [left] }, /2 to 8 of them/);
	bad({ ...FLAT, agents: [left, 3] }, /agent 2 is not an object/);
	bad({ ...FLAT, agents: [left, { ...right, when: "x" }] }, /agent 2 has unknown keys: when/);
	bad({ ...FLAT, agents: [left, { ...right, name: "Right" }] }, /agent 2 needs a name/);
	bad({ ...FLAT, agents: [left, { ...right, name: "left" }] }, /the name left is used twice/);
	bad({ ...FLAT, agents: [left, { ...right, prompt: " " }] }, /needs a prompt/);
	bad({ ...FLAT, agents: [left, { ...right, model: "x" }] }, /model must be provider\/id/);
	bad({ ...FLAT, agents: [left, { ...right, arms: [] }] }, /arms must be "all" or a list/);
	bad(
		{ ...FLAT, agents: [left, { ...right, arms: ["right", "right"] }] },
		/arms must be "all" or a list of different/,
	);
	bad({ ...FLAT, agents: [left, { ...right, tools: "move" }] }, /tools must be a list/);
	bad({ ...FLAT, agents: [left, { ...right, arms: ["left"] }] }, /the arm left is given to two agents/);
	bad({ ...FLAT, agents: [left, { ...right, arms: "all" }] }, /leaves no arm for another agent/);
	bad({ ...FLAT, agents: [lead, { ...lead, name: "b" }] }, /nobody could move the robot/);
	bad({ ...HIER, agents: [left, right] }, /leads the team and moves nothing/);
	assert.deepEqual(parseTeam({ team: "decentralised", agents: [left, lead] }), {
		design: "decentralised",
		rounds: 1,
		replies: 4,
		agents: [left, { ...lead, arms: [] }],
	});
	assert.ok(Array.isArray(parseSetup(JSON.stringify({ roles: [lead] }))));
	assert.throws(() => parseSetup("nope"), /is not JSON/);
	assert.throws(() => parseSetup("null"), /must be \{"roles"/);
});

const run = (over: Partial<RolesRun> = {}): RolesRun => ({
	moves: (t) => ["move", "lift_both"].includes(t),
	takesArm: (t) => t === "move",
	arms: () => ["left", "right"],
	looks: (t) => t === "look",
	...over,
});

test("an agent moves its own arms only, and names them", () => {
	const [l, r] = parseTeam(FLAT).agents;
	const none = parseTeam(HIER).agents[0];
	const both = { ...l, arms: ["right", "left"] };
	const all = { ...l, arms: "all" as const };
	assert.equal(refuses(l, "move", { arm: "left" }, run()), undefined);
	assert.match(refuses(l, "move", { arm: "right" }, run())!, /moves only left: "right" is not its arm/);
	assert.match(refuses(r, "move", {}, run())!, /moves only right: name it as move's arm/);
	assert.match(refuses(r, "move", undefined, run())!, /name it/);
	assert.match(refuses(r, "move", { arm: ["right"] }, run())!, /is not its arm/);
	assert.match(refuses(l, "lift_both", { arm: "left" }, run())!, /without naming an arm/);
	assert.match(refuses(none, "move", { arm: "left" }, run())!, /the lead moves nothing/);
	for (const a of [l, none]) assert.equal(refuses(a, "look", {}, run()), undefined);
	for (const a of [both, all]) assert.equal(refuses(a, "lift_both", {}, run()), undefined);
	// Two of three arms are not the whole robot, and a robot that names no arm is nobody's by name.
	assert.ok(refuses(both, "lift_both", {}, run({ arms: () => ["left", "right", "head"] })));
	assert.ok(refuses({ ...l, arms: [] }, "lift_both", {}, run({ arms: () => [] })));
	assert.match(
		refuses({ ...all, tools: ["look"] }, "move", {}, run())!,
		/move is not one of the left's tools \(look\)/,
	);
	assert.equal(refuses({ ...all, tools: ["look"] }, "finish", {}, run()), undefined);
});

test("a team the robot cannot play does not start", () => {
	const active = ["move", "look", "lift_both", "finish"];
	const why = (t: object, a = active, r = run()) => teamError(parseTeam(t as never), a, r);
	assert.equal(why(HIER), undefined);
	assert.match(
		why(HIER, active, run({ arms: () => ["left"] }))!,
		/right: this robot has no arm right \(its arms: left\)/,
	);
	assert.match(why(HIER, active, run({ arms: () => [] }))!, /it names none: give one agent arms "all"/);
	assert.match(why(HIER, ["lift_both", "look", "finish"])!, /left has left but no tool of this run/);
	assert.match(why({ ...HIER, agents: [lead, { ...left, tools: ["look"] }] })!, /no tool of this run/);
	assert.match(
		why({ ...HIER, agents: [{ ...lead, tools: ["peek"] }, left] })!,
		/lead: not among the tools of this run: peek/,
	);
	const one = { team: "hierarchical", agents: [lead, { ...left, arms: "all" }] };
	assert.equal(why(one, ["lift_both", "finish"], run({ arms: () => [] })), undefined);
	assert.match(why(one, ["look", "finish"])!, /has the robot but no tool of this run that it could move it with/);
	// Roles with tools of their own.
	const roles = (tools: string[], lastTools?: string[]) =>
		rolesError(
			[
				{ name: "eye", prompt: "p", when: "every_turn", tools },
				{ name: "hand", prompt: "p", when: "every_turn", ...(lastTools ? { tools: lastTools } : {}) },
			],
			active,
			run(),
		);
	assert.equal(roles(["look"], ["move"]), undefined);
	assert.match(roles(["look", "move"])!, /eye speaks before the last role, so its tools may only look: not move/);
	assert.match(roles(["finish"])!, /not finish/);
	assert.match(roles(["look"], ["grasp"])!, /hand: not among the tools of this run: grasp/);
});

test("the transcript an agent sees: its own calls whole, the others' as lines, and their newest picture", () => {
	const img = { type: "image" as const, data: PNG, mimeType: "image/png" };
	const at = (timestamp: number, id: string, name: string, text = "") =>
		({
			...use(name, { arm: "x" }, text),
			content: [...(text ? [{ type: "text", text }] : []), { type: "toolCall", id, name, arguments: { arm: "x" } }],
			timestamp,
		}) as AssistantMessage;
	const result = (toolCallId: string, text: string, image = false, isError = false) =>
		({
			role: "toolResult",
			toolCallId,
			toolName: "t",
			content: [{ type: "text", text }, ...(image ? [img] : [])],
			isError,
			timestamp: 0,
		}) as Message;
	const user = { role: "user", content: "go", timestamp: 0 } as Message;
	const messages: Message[] = [
		user,
		at(1, "a", "move", "going"),
		result("a", "ok", true),
		at(2, "b", "look"),
		result("b", "view", true),
		at(3, "c", "move"),
		result("c", "stuck", false, true),
		at(4, "d", "look"),
		result("d", "x"),
	];
	const owner = (m: AssistantMessage) => ({ 1: "left", 2: "right", 3: "left" })[m.timestamp];
	const mine = contextOf(messages, "right", owner);
	assert.deepEqual(
		mine.messages.map((m) => m.role),
		["user", "user", "assistant", "toolResult", "user", "assistant", "toolResult"],
	);
	assert.equal(
		(mine.messages[1].content[0] as any).text,
		'[team] Meanwhile:\n- left: going\n- left called move({"arm":"x"}): ok',
	);
	assert.match((mine.messages[4].content[0] as any).text, /left called move\(.*\): error: stuck/);
	assert.equal(mine.newest, undefined, "its own look is newer than the other's picture");
	const theirs = contextOf(messages, "left", owner);
	assert.deepEqual([theirs.newest?.from, theirs.newest?.images.length], ["right", 1]);
	assert.deepEqual(contextOf(messages.slice(0, 3), "left", () => undefined).messages, messages.slice(0, 3));
});

test("tools an agent may not call are not declared to it", () => {
	const tool = (name: string) => ({ name, description: name, parameters: Type.Object({}) });
	const sys = (o: object) => ({ role: "system", content: "", timestamp: 0, ...o }) as Message;
	const out = withTools(
		[
			sys({ content: "p", toolsAdded: [tool("a"), tool("b")] }),
			sys({ toolsRemoved: [{ name: "b" }] }),
			sys({ content: "more", toolsAdded: [tool("b")] }),
			sys({ toolsAdded: [tool("a")], toolsRemoved: [{ name: "a" }] }),
		],
		(t) => t === "a",
	) as any[];
	assert.deepEqual(
		out.map((m) => [m.content, m.toolsAdded?.map((x: any) => x.name), m.toolsRemoved?.map((x: any) => x.name)]),
		[
			["p", ["a"], undefined],
			["more", undefined, undefined],
			["", ["a"], ["a"]],
		],
	);
});

test("the lines a message is read for", () => {
	assert.deepEqual(addressed("Plan.\nTO right: lift\n- TO left: hold\nTO nobody: x", ["left", "right"]), [
		"left",
		"right",
	]);
	assert.deepEqual(addressed("go to left", ["left"]), []);
	assert.ok(agrees("fine\n**AGREE**"));
	assert.ok(!agrees("I do not AGREE"));
	assert.ok(!agrees("AGREED?"));
});

test("a hierarchical team: the leader assigns, the workers move their own arms in turn, the leader finishes", async (t) => {
	const s = await play(t, HIER, {
		lead: [say("TO right: lift it"), say("Both now."), done()],
		right: [use("move", { arm: "right" }, "lifting"), use("move", { arm: "right" })],
		left: [use("move", { arm: "left" })],
	});
	assert.deepEqual(s.order, ["lead", "right", "lead", "left", "right", "lead"]);
	assert.deepEqual(
		s.ran.map((r) => r.arm),
		["right", "left", "right"],
	);
	assert.equal(s.row.claimed, "success");
	assert.equal(s.row.planner, "team");
	assert.ok(s.row.modules.includes("loop/roles:team"));
	assert.match(s.row.context_version.roles_digest, /^[0-9a-f]{64}$/);
	// Each is offered only what it may call.
	const tools = (who: string) => s.asked.find((a) => a.who === who)!.tools;
	assert.deepEqual(tools("lead"), ["finish", "look"]);
	assert.deepEqual(tools("left"), ["look", "move"]);
	// The left worker was not addressed in cycle 1 and sees the right's motion as a line, not as its own call.
	const l = s.asked.find((a) => a.who === "left")!;
	assert.equal(l.messages.filter((m) => m.role === "assistant" || m.role === "toolResult").length, 0);
	assert.match(JSON.stringify(l.messages), /right called move/);
	assert.doesNotMatch(l.note, /TO right: lift it/);
	assert.match(l.note, /<message from="lead" cycle="2">\nBoth now\./);
	const r2 = s.asked.filter((a) => a.who === "right")[1];
	assert.equal(r2.messages.filter((m) => m.role === "assistant").length, 1, "its own call, whole");
	assert.match(r2.note, /TO right: lift it/);
	// The record: who was asked, what each said, whose the turn is.
	assert.deepEqual(
		s.turns.map((x) => [x.turn, x.agent, x.calls.map((c: any) => c.agent).join()]),
		[
			[1, "right", "lead,right"],
			[2, "left", "lead,left"],
			[3, "right", "right"],
			[4, "lead", "lead"],
		],
	);
	assert.deepEqual(
		s.row.team.agents.map((a: any) => [a.name, a.calls, a.turns, a.messages, a.motions, a.refused]),
		[
			["lead", 3, 1, 2, 0, 0],
			["left", 1, 1, 0, 1, 0],
			["right", 2, 2, 0, 2, 0],
		],
	);
	assert.deepEqual(
		[s.row.team.turns, s.row.team.calls, s.row.team.cycles, s.row.team.design],
		[4, 6, 3, "hierarchical"],
	);
	// Every call's tokens are in the row, those of the messages too.
	const sum = (k: string) => s.row.team.agents.reduce((n: number, a: any) => n + a.tokens[k], 0);
	assert.deepEqual([s.row.planner_tokens.input, s.row.planner_tokens.output], [sum("input"), sum("output")]);
	assert.equal(s.asked.length, 6, "nobody is asked after finish");
});

test("a call for another's arm, for both arms or by the leader does not run, and does not end the floor", async (t) => {
	const s = await play(t, HIER, {
		lead: [use("move", { arm: "left" }), say("TO left: go"), done()],
		left: [use("move", { arm: "right" }), use("move"), use("lift_both"), use("move", { arm: "left" })],
	});
	assert.deepEqual(s.ran, [{ tool: "move", arm: "left" }]);
	assert.deepEqual(s.order, ["lead", "lead", "left", "left", "left", "left", "lead"]);
	assert.match(s.results[0], /Not run: the lead moves nothing/);
	assert.match(s.results[1], /Not run: the left moves only left: "right"/);
	assert.match(s.results[2], /name it as move's arm/);
	assert.match(s.results[3], /without naming an arm/);
	assert.deepEqual(
		s.row.team.agents.map((a: any) => a.refused),
		[1, 3, 0],
	);
	assert.equal(s.row.tool_calls, 1, "a refused call is no tool call");
});

test("in units mode an agent's act names its own arm", async (t) => {
	const act = (arm?: string) => use("act", { unit: "MV_UP", steps: 1, ...(arm ? { arm } : {}) });
	const s = await play(
		t,
		FLAT,
		{ left: [act("right"), act(), act("left"), done()], right: [act("right")] },
		{ flags: { units: "true", "units-verify": "false" } },
	);
	assert.match(s.results[0], /Not run: the left moves only left/);
	assert.match(s.results[1], /arm: missing/);
	assert.deepEqual(
		s.ran.map((r) => r.arm),
		["left", "right"],
	);
});

test("a robot that lists no arms has the ones its motion tools name", async (t) => {
	const named = ["left", "right", "both"];
	const s = await play(
		t,
		FLAT,
		{
			left: [use("move", { arm: "both" }), use("move", { arm: "left" }), done()],
			right: [say("AGREE"), say("AGREE")],
		},
		{ arms: null, named },
	);
	assert.match(s.results[0], /Not run: the left moves only left: "both"/);
	assert.deepEqual(
		s.ran.map((r) => r.arm),
		["left"],
	);
	// Both arms of an agent are every arm: "both" is no third one.
	const one = await play(
		t,
		{ ...FLAT, agents: [{ ...left, arms: ["left", "right"] }, lead] },
		{ left: [use("lift_both")] },
		{ arms: null, named },
	);
	assert.equal(one.ran.length, 1);
	const none = await play(t, FLAT, {}, { arms: null });
	assert.match(none.row.error, /it names none/);
});

test("one call per turn holds for each reply of an agent", async (t) => {
	const twice = fauxAssistantMessage([fauxToolCall("move", { arm: "left" }), fauxToolCall("move", { arm: "left" })], {
		stopReason: "toolUse",
	});
	const s = await play(
		t,
		FLAT,
		{ left: [twice, done()], right: [say("AGREE"), say("AGREE")] },
		{
			flags: { "calls-per-turn": "one" },
		},
	);
	assert.equal(s.ran.length, 1);
	assert.equal(s.row.claimed, "success");
});

test("one reply with a call for each arm runs its own only, and the floor passes on once it moved", async (t) => {
	const s = await play(
		t,
		{ ...FLAT, replies: 2 },
		{
			left: [
				fauxAssistantMessage([fauxToolCall("move", { arm: "left" }), fauxToolCall("move", { arm: "right" })], {
					stopReason: "toolUse",
				}),
			],
			right: [use("look"), use("look"), use("look")],
		},
	);
	assert.deepEqual(
		s.ran.slice(0, 3).map((r) => r.arm ?? r.tool),
		["left", "look", "look"],
	);
	assert.deepEqual(
		s.order.slice(0, 5),
		["left", "right", "right", "left", "right"],
		"two looks are the right's floor",
	);
	// The left sees what the right's look showed.
	const third = s.asked[3];
	assert.match(third.note, /the newest, from the right's last call/);
	assert.equal((third.messages.at(-1)!.content as any[]).filter((c) => c.type === "image").length, 1);
});

test("a worker's finish goes to the leader as a message; the leader's ends the episode once", async (t) => {
	const s = await play(
		t,
		{ ...HIER, agents: [lead, left] },
		{
			lead: [say("TO left: go"), done("failure")],
			left: [
				fauxAssistantMessage(
					[fauxToolCall("move", { arm: "left" }), fauxToolCall("finish", { status: "success", summary: "s" })],
					{ stopReason: "toolUse" },
				),
			],
		},
	);
	assert.deepEqual(s.ran, [], "the calls beside a held finish do not run");
	assert.equal(s.row.claimed, "failure");
	assert.match(s.asked[2].note, /I would end the episode: finish \(success\): s/);
	assert.deepEqual([s.row.team.held_finishes, s.row.team.dropped_calls], [1, 2]);
	assert.equal(s.results.filter((r) => r.startsWith("finish")).length, 1);
});

test("a decentralised team talks first, until all agree, and finishes when the others agree", async (t) => {
	const s = await play(
		t,
		{ team: "decentralised", rounds: 3, agents: [left, right] },
		{
			left: [
				say("I lift.\nAGREE"),
				say("Yes.\nAGREE"),
				use("move", { arm: "left" }),
				say("AGREE"),
				done(),
				say("AGREE"),
				done(),
			],
			right: [
				say("Hold first."),
				say("Fine.\nAGREE"),
				use("move", { arm: "right" }),
				say("AGREE"),
				say("It fell."),
				say("nothing"),
				say("AGREE"),
				say("AGREE"),
			],
		},
	);
	const stages = s.turns.map((x) => x.calls.map((c: any) => `${c.agent} ${c.stage}`).join(", "));
	assert.deepEqual(stages, [
		"left talk, right talk, left talk, right talk, left floor",
		"right floor",
		"left talk, right talk, left floor, right finish, right floor, left talk, right talk, left floor, right finish",
	]);
	assert.deepEqual([s.row.claimed, s.row.team.held_finishes, s.row.team.cycles], ["success", 1, 3]);
	assert.match(s.asked.at(-1)!.note, /The episode would end now: the left called finish \(success\): in the bowl/);
	assert.match(s.asked.at(-2)!.note, /It fell[\s\S]*I would have ended the episode/);
	assert.match(s.asked[0].note, /Before anyone acts, talk it over/);
});

test("a finish the others keep refusing runs when nobody has anything left to do, and holds to the agent's arm", async (t) => {
	const both = fauxAssistantMessage(
		[fauxToolCall("move", { arm: "right" }), fauxToolCall("finish", { status: "failure", summary: "stuck" })],
		{ stopReason: "toolUse" },
	);
	const s = await play(t, FLAT, { left: [both] });
	assert.deepEqual(s.ran, [], "the other's arm stays refused");
	assert.equal(s.row.claimed, "failure");
	assert.deepEqual([s.row.team.held_finishes, s.row.team.dropped_calls], [1, 0]);
	assert.equal(s.turns.length, 1, "pi asks for no turn after it");
});

test("a team that only talks ends the run after two cycles, with the last message", async (t) => {
	const s = await play(t, HIER, {});
	assert.equal(s.order.length, MAX_IDLE * 3);
	assert.equal(s.turns.length, 1);
	assert.equal(
		s.row.team.agents.reduce((n: number, a: any) => n + a.messages, 0),
		6,
	);
	assert.deepEqual([s.row.planner_error, s.row.claimed ?? null], [null, null]);
});

test("a budget stops every agent", async (t) => {
	const moving = (arm: string) => Array.from({ length: 9 }, () => use("move", { arm }));
	const s = await play(
		t,
		FLAT,
		{ left: moving("left"), right: moving("right") },
		{ flags: { "max-tool-calls": "3" } },
	);
	assert.deepEqual(
		s.ran.map((r) => r.arm),
		["left", "right", "left"],
	);
	assert.equal(s.row.planner_budget_exhausted, "tool_calls");
	const tokens = await play(t, HIER, { left: moving("left") }, { flags: { "max-tokens": "1" } });
	assert.deepEqual(tokens.ran, []);
});

test("a failed agent fails the turn, and the next one goes on with it", async (t) => {
	const failed = fauxAssistantMessage("", { stopReason: "error", errorMessage: "down" });
	const s = await play(
		t,
		{ team: "decentralised", agents: [left, right] },
		{
			left: [say("I go."), use("move", { arm: "left" })],
			right: [failed, say("ok"), say("nothing"), say("nothing")],
		},
		{ prompts: 2 },
	);
	assert.deepEqual(
		s.order.slice(0, 4),
		["left", "right", "right", "left"],
		"the left's message is not asked for again",
	);
	assert.equal(s.turns[0].calls[1].error, "down");
	assert.equal(s.row.team.failures, 1);
});

test("requests that are no turn go to the base model and move nothing on", async (t) => {
	const s = await play(
		t,
		HIER,
		{ lead: [say("go"), done()], left: [use("move", { arm: "left" })] },
		{
			after: async ({ ctx, faux }: any) => {
				faux.setResponses([say("ok"), say("yes")]);
				assert.match(await llm(ctx()), /^ok/);
				assert.equal(await vlm(ctx()), "yes");
			},
		},
	);
	assert.equal(s.turns.length, s.row.team.turns);
	assert.equal(s.row.claimed, "success");
});

test("a resumed session knows whose reply is whose", async (t) => {
	const first = await play(t, HIER, {
		lead: [say("go"), say("stop"), say("stop")],
		left: [use("move", { arm: "left" })],
	});
	const s = await play(
		t,
		HIER,
		{ lead: [say("again"), done()], left: [use("move", { arm: "left" })] },
		{
			entries: [first.header as FileEntry, ...(first.entries as FileEntry[])],
		},
	);
	const [r] = s.asked.filter((a) => a.who === "right");
	assert.equal(
		r.messages.some((m) => m.role === "toolResult"),
		false,
	);
	assert.match(JSON.stringify(r.messages), /left called move/);
});

test("a team that cannot play the robot, or that asks itself, is refused", async (t) => {
	const none = await play(t, HIER, {}, { arms: ["left"] });
	assert.match(none.row.error, /roles: right: this robot has no arm right/);
	assert.equal(none.row.env_error, true);
	assert.equal(none.asked.length, 0);
	const self = { ...HIER, agents: [{ ...lead, model: "roles/faux/faux-1" }, left] };
	const s = await play(t, self, {});
	assert.match(s.row.planner_error, /this planner itself/);
	const player = await play(t, { ...HIER, agents: [{ ...lead, model: "flash/x" }, left] }, {});
	assert.match(player.row.planner_error, /cannot be a role \(lead\)/);
});

test("the file is the one the start read", async (t) => {
	const s = await play(
		t,
		HIER,
		{},
		{
			after: async ({ path, session }: any) => {
				writeFileSync(path, JSON.stringify({ ...HIER, agents: [lead, { ...left, arms: "all" }] }));
				await session.prompt("Again.");
			},
		},
	);
	assert.equal(s.order.filter((w) => w === "right").length, 2 * MAX_IDLE);
	assert.equal(s.row.team.agents.length, 3);
	const plain = { roles: [lead, { name: "act", prompt: "p" }] };
	const late = await play(
		t,
		plain,
		{},
		{
			prompts: 1,
			after: async ({ path, session }: any) => {
				writeFileSync(path, JSON.stringify(HIER));
				await session.prompt("Again.");
			},
		},
	);
	assert.match(late.row.planner_error, /after the session's start/);
});

test("a role before the last looks with its own tools, then speaks; the last role is held to its own", async (t) => {
	const file = {
		roles: [
			{ ...lead, tools: ["look"] },
			{ name: "hand", prompt: "Act.", tools: ["move"] },
		],
	};
	const s = await play(t, file, {
		lead: [use("look"), use("move", { arm: "left" }), say("The cube is left."), say("Done.")],
		hand: [use("lift_both"), done()],
	});
	assert.deepEqual(s.order, ["lead", "lead", "lead", "hand", "lead", "hand"]);
	assert.deepEqual(
		s.ran.map((r) => r.tool),
		["look"],
	);
	assert.match(s.results[1], /Not run: move is not one of the lead's tools \(look\)/);
	assert.match(s.results[2], /Not run: lift_both is not one of the hand's tools \(move\)/);
	assert.deepEqual([s.asked[0].tools, s.asked[3].tools], [["look"], ["finish", "move"]]);
	assert.match(s.asked[0].note, /you may call look, in at most 4 more replies/);
	assert.match(s.asked[1].note, /in at most 3 more replies/);
	assert.match(s.asked[3].note, /<role name="lead">\nThe cube is left\./);
	assert.deepEqual([s.row.planner, s.row.claimed], ["roles", "success"]);
	assert.deepEqual([s.row.roles.looks, s.row.roles.refused_calls, s.row.roles.tools], [2, 2, [["look"], ["move"]]]);
	assert.match(s.row.context_version.roles_digest, /^[0-9a-f]{64}$/);
	assert.deepEqual(
		s.roles.map((r) => r.roles.map((x: any) => [x.name, x.looked === true])),
		[
			[["lead", true]],
			[["lead", true]],
			[
				["lead", false],
				["hand", false],
			],
			[
				["lead", false],
				["hand", false],
			],
		],
	);
});

test("a role's looks are bounded, and a failure after one goes back to that role", async (t) => {
	const file = {
		roles: [
			{ name: "first", prompt: "p" },
			{ ...lead, tools: ["look"] },
			{ name: "hand", prompt: "Act." },
		],
	};
	const failed = fauxAssistantMessage("", { stopReason: "error", errorMessage: "down" });
	const s = await play(t, file, { lead: Array.from({ length: 6 }, () => use("look")), hand: [done()] });
	assert.deepEqual(s.order, ["first", ...Array.from({ length: MAX_LOOKS + 1 }, () => "lead"), "hand"]);
	assert.equal(s.ran.length, MAX_LOOKS);
	assert.deepEqual(s.asked[MAX_LOOKS + 1].tools, []);
	assert.equal(s.row.roles.dropped_calls, 1);
	const again = await play(
		t,
		file,
		{ lead: [use("look"), failed, say("ok")], hand: [done()] },
		{
			// As pi retries: without the failed reply, and with no new prompt.
			after: async ({ session }: any) => {
				session.agent.state.messages = session.agent.state.messages.slice(0, -1);
				await session.agent.continue();
			},
		},
	);
	assert.equal(again.row.roles.failures, 1);
	assert.deepEqual(again.order, ["first", "lead", "lead", "lead", "hand"], "the role before it is not asked again");
	const plain = await play(
		t,
		{
			roles: [
				{ name: "first", prompt: "p" },
				{ name: "hand", prompt: "Act." },
			],
		},
		{ hand: [done()] },
	);
	assert.equal("tools" in plain.row.roles, false);
	assert.equal("roles_digest" in plain.row.context_version, false);
	assert.deepEqual(plain.asked[0].tools, ["finish", "lift_both", "look", "move"]);
});

test("a server that numbers its calls anew in every reply: a refusal holds for its own reply only", async (t) => {
	const same = (arm: string) => {
		const m = use("move", { arm });
		(m.content[0] as { id: string }).id = "call_0";
		return m;
	};
	const s = await play(t, FLAT, { left: [same("right"), same("left")] });
	assert.deepEqual(
		s.ran.map((r) => r.arm),
		["left"],
	);
});

test("a message that takes too long fails the turn; an abort asks nobody else", async (t) => {
	const slow = (() => new Promise((r) => setTimeout(() => r(say("late")), 1500))) as never;
	const s = await play(
		t,
		{ team: "decentralised", agents: [left, right] },
		{ left: [slow] },
		{ flags: { "roles-timeout": "0.05" } },
	);
	assert.deepEqual(s.order, ["left"]);
	assert.match(s.row.planner_error, /timed out after 0\.05 s \(roles: the left failed\)/);
	const stopped = await play(t, HIER, { lead: [say("go")], left: [slow] }, { abortAt: 2 });
	assert.deepEqual(stopped.order, ["lead", "left"]);
});

test("a new prompt starts the sequence over; what was said before a look is of the same turn", async (t) => {
	const file = {
		roles: [
			{ name: "first", prompt: "p" },
			{ ...lead, tools: ["look"] },
			{ name: "hand", prompt: "Act." },
		],
	};
	const failed = fauxAssistantMessage("", { stopReason: "error", errorMessage: "down" });
	const s = await play(t, file, { lead: [use("look"), failed, say("ok")], hand: [done()] }, { prompts: 2 });
	assert.deepEqual(s.order, ["first", "lead", "lead", "first", "lead", "hand"]);
	assert.match(s.asked[2].note, /<role name="first">/);
});

test("a team is a planner of its own kind: no training data, a module, and compared by its file", async (t) => {
	assert.ok((PLANNERS as readonly string[]).includes("team"));
	const s = await play(t, HIER, { lead: [say("go"), done()], left: [use("move", { arm: "left" })] });
	const text = [s.header, ...s.entries].map((e) => JSON.stringify(e)).join("\n");
	assert.deepEqual(episodeFromSession(text, "s.jsonl"), { skip: "planned by team, not a model" });
	assert.ok(COMPARED.includes("roles"));
	const dir = mkdtempSync(join(tmpdir(), "team-report-"));
	t.after(() => rmSync(dir, { recursive: true, force: true }));
	let n = 0;
	const report = (digest?: string) => {
		const out = join(dir, String(n++));
		mkdirSync(join(out, "ep"), { recursive: true });
		const context_version = { schema: 1, ...(digest ? { roles_digest: digest } : {}) };
		writeFileSync(join(out, "ep", "result.json"), JSON.stringify({ robot: "toy", params: {}, context_version }));
		return buildReport(out).composition;
	};
	assert.equal("roles" in report(), false);
	assert.deepEqual(compositionDiff(report("a"), report("a")), {});
	assert.deepEqual(Object.keys(compositionDiff(report("a"), report("b"))), ["roles"]);
});
