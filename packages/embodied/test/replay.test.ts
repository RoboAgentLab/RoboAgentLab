import assert from "node:assert/strict";
import { mkdtempSync, readFileSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { after, test } from "node:test";
import { isContextOverflow, isRetryableAssistantError } from "@earendil-works/pi-ai";
import type { ExtensionAPI } from "@earendil-works/pi-coding-agent";
import replay, { loadRecording, REPLAY_ENTRY, taskDiff } from "../src/capabilities/replay/index.ts";
import { NON_MOTION } from "../src/planner/closed-loop.ts";
import { RELAY_ERRORS } from "../src/planner/fallback.ts";
import { strayArguments, strayRefusal } from "../src/primitives/arguments.ts";
import { WITHHOLD_EVENT } from "../src/robot.ts";
import { deployFlags } from "./helpers/deployment.ts";

type Handler = (event: any, ctx: any) => unknown;

/** A fresh folder for a recorded session, removed when this file's tests are done. */
const folders: string[] = [];
const folder = () => {
	const dir = mkdtempSync(join(tmpdir(), "replay-"));
	folders.push(dir);
	return dir;
};
after(() => {
	for (const dir of folders) rmSync(dir, { recursive: true, force: true });
});

const assistant = (id: string, parentId: string, content: unknown[], stopReason = "toolUse") => ({
	type: "message",
	id,
	parentId,
	message: { role: "assistant", content, stopReason },
});
let callIds = 0;
const call = (name: string, args: Record<string, unknown>) => ({
	type: "toolCall",
	id: `rec_${name}_${++callIds}`,
	name,
	arguments: args,
});
/** A turn and one result entry per call, chained. */
function turnWithResults(id: string, parentId: string, content: unknown[], errors: Record<string, string> = {}) {
	const a = assistant(id, parentId, content);
	const calls = content.filter((c: any) => c.type === "toolCall") as { id: string; name: string }[];
	const rs = calls.map((c, i) => ({
		type: "message",
		id: `${id}_r${i}`,
		parentId: i ? `${id}_r${i - 1}` : id,
		message: {
			role: "toolResult",
			toolCallId: c.id,
			toolName: c.name,
			content: [{ type: "text", text: errors[c.name] ?? "{}" }],
			isError: c.name in errors,
		},
	}));
	return { entries: [a, ...rs], leaf: rs.at(-1)?.id ?? id };
}
const STALE =
	"The operator took over and executed 2 step(s): FORWARD GRASP. This move call was decided on an older observation and was not executed; decide again from the current observation.";

/**
 * A recorded session: a task, an abandoned branch, an errored reply, a multi-call turn, a move the
 * operator's takeover dropped as stale, a turn refused by the robot base next to a grip that
 * really failed, a write, and (optionally) finish.
 */
function recordSession(finish = true) {
	const dir = folder();
	const t1 = turnWithResults("a1", "u", [{ type: "thinking", thinking: "look first" }, call("view", {})]);
	const t2 = turnWithResults("a2", "err", [
		{ type: "text", text: "two at once" },
		call("move", { xyz: [1, 2, 3] }),
		call("grip", { v: 1 }),
	]);
	const t3 = turnWithResults("a3", t2.leaf, [call("move", { xyz: [5, 5, 5] })], { move: STALE });
	const t4 = turnWithResults("a4", t3.leaf, [call("move", { xyz: [6, 6, 6] }), call("grip", { v: 0 })], {
		move: "Planner turns budget exhausted; the episode is over.",
		grip: "gripper jammed",
	});
	const t5 = turnWithResults("a5", t4.leaf, [call("write", { path: "/tmp/x", content: "y" })]);
	const lines: unknown[] = [
		{ type: "session", version: 3, id: "s", cwd: dir },
		{
			type: "custom",
			id: "t",
			parentId: null,
			customType: "robot_task",
			data: { robot: "arm", task: "3", seed: "1" },
		},
		{ type: "message", id: "u", parentId: "t", message: { role: "user", content: "Solve." } },
		...t1.entries,
		// Abandoned: the leaf's branch skips it. Its call looked only (a move here would have left the robot where the
		// branch's calls do not start from, and the recording would be refused).
		assistant("dead", t1.leaf, [call("read", { path: "notes.md" })]),
		assistant("err", t1.leaf, [call("move", { xyz: [8, 8, 8] })], "error"),
		...t2.entries,
		...t3.entries,
		...t4.entries,
		...t5.entries,
		...turnWithResults(
			"a6",
			t5.leaf,
			finish ? [call("finish", { status: "success", summary: "ok" })] : [call("view", {})],
		).entries,
	];
	writeFileSync(join(dir, "2026-01-01T00-00-00-000Z_s.jsonl"), `${lines.map((l) => JSON.stringify(l)).join("\n")}\n`);
	writeFileSync(join(dir, "arm_recipe.jsonl"), `${JSON.stringify({ action: "view" })}\n`);
	return dir;
}

/** The stub's first session id. pi sends a session's id with every request of that session's own loop. */
const SESSION = "session-1";

/** `gate`: another extension's tool_call handler, loaded before the replay (the robot's gate); `hasUI`: a session with a UI. */
function fakePi(flags: Record<string, unknown>, task: Record<string, string>, gate?: Handler, hasUI = false) {
	flags = deployFlags(flags);
	const handlers = new Map<string, Handler[]>();
	const entries: { type: string; data: any }[] = [];
	const published = new Map<string, unknown>();
	const stderr: string[] = [];
	/** Entries of this session's branch after its task entry: a test adds what a robot's hook would write. */
	const branch: unknown[] = [];
	/** The id of the session the stub is in: a test moves it on for a new session. */
	const session = { id: SESSION };
	let provider: any;
	const pi = {
		on: (name: string, fn: Handler) => handlers.set(name, [...(handlers.get(name) ?? []), fn]),
		registerFlag: () => {},
		getFlag: (name: string) => flags[name],
		registerProvider: (p: any) => {
			provider = p;
		},
		appendEntry: (type: string, data: any) => entries.push({ type, data }),
		// What the replay hands over on pi's event bus, by channel: the robot base's first tool_call handler asks it.
		events: { emit: (channel: string, data: unknown) => published.set(channel, data), on: () => () => {} },
	} as unknown as ExtensionAPI;
	const ctx = {
		hasUI,
		cwd: "/",
		model: { provider: "replay", id: "session" },
		ui: { notify: () => {} },
		sessionManager: {
			getBranch: () => [{ type: "custom", customType: "robot_task", data: task }, ...branch],
			getSessionId: () => session.id,
		},
	};
	/** Run `name`'s handlers; the first defined handler result. */
	const emit = async (name: string, event: Record<string, unknown> = {}) => {
		let out: unknown;
		for (const fn of handlers.get(name) ?? []) out ??= await fn({ type: name, ...event }, ctx);
		return out as { block?: boolean; reason?: string } | undefined;
	};
	const log = console.error;
	console.error = (line: string) => stderr.push(line);
	// A replay that stops without a UI sets the exit code; this process is the test runner.
	const code = process.exitCode;
	if (gate) handlers.set("tool_call", [gate]);
	replay(pi);
	const model = provider.getModels()[0];
	/** One model turn over `messages`, as pi's agent loop asks for it: with the session's id. */
	const turn = (messages: unknown[] = [], signal?: AbortSignal) =>
		provider.streamSimple(model, { messages }, { signal, sessionId: session.id }).result();
	/**
	 * A request that is not the loop's, as ctx.modelRegistry.streamSimple hands one over (the dashboard's model check,
	 * a question to a VLM): one user message unless `messages` is given, and no session id unless `options` holds one.
	 */
	const ask = (options: Record<string, unknown> = {}, messages?: unknown[]) =>
		provider.streamSimple(
			model,
			{ messages: messages ?? [{ role: "user", content: "Reply with the single word OK.", timestamp: 0 }] },
			{ maxTokens: 1, ...options },
		);
	/** The answer to such a request. */
	const side = (options: Record<string, unknown> = {}, messages?: unknown[]) => ask(options, messages).result();
	/** The answer to one from a caller that passes no options at all. */
	const bare = () => provider.streamSimple(model, { messages: [] }).result();
	return {
		emit,
		turn,
		ask,
		side,
		bare,
		session,
		entries,
		branch,
		published,
		stderr,
		model,
		restore: () => {
			console.error = log;
			process.exitCode = code;
		},
	};
}

const calls = (m: any) => m.content.filter((c: any) => c.type === "toolCall");
const text = (m: any) =>
	m.content
		.filter((c: any) => c.type === "text")
		.map((c: any) => c.text)
		.join("\n");
/** This run's results of turn `m`'s calls; `errors` maps a call name to its error text. */
const results = (m: any, errors: Record<string, string> = {}) =>
	calls(m).map((c: any) => ({
		role: "toolResult",
		toolCallId: c.id,
		toolName: c.name,
		content: [{ type: "text", text: errors[c.name] ?? "{}" }],
		isError: c.name in errors,
	}));

test("loadRecording follows the leaf's branch, drops errored replies and calls that never ran, and picks the session file in a dir", () => {
	const rec = loadRecording(recordSession());
	assert.match(rec.path, /2026-01-01T00-00-00-000Z_s\.jsonl$/);
	assert.deepEqual(rec.task, { robot: "arm", task: "3", seed: "1" });
	assert.deepEqual(
		rec.turns.map((t) => t.calls.map((c) => c.name)),
		[["view"], [], ["move", "grip"], [], ["grip"], ["write"], ["finish"]],
	);
	assert.deepEqual(
		rec.turns.map((t) => t.blocked.map((b) => b.name)),
		[[], ["move"], [], ["move"], ["move"], [], []],
	);
	assert.match(rec.turns[1].blocked[0].reason, /stopReason "error"/);
	assert.equal(rec.turns[4].calls[0].error, "gripper jammed");
	assert.equal(rec.turns[2].calls[0].error, undefined);
	assert.equal(rec.turns[0].thinking, "look first");
	assert.equal(rec.finished, true);
	assert.deepEqual(taskDiff({ robot: "arm", seed: "1" }, { robot: "arm", seed: 2 }), ["seed: 1 -> 2"]);
});

test("the memory guard's refusal of a grep or find that is not its own is a call that never ran", () => {
	const rec = loadRecording(
		sessionOf([
			{
				content: [call("grep", { pattern: "x", path: "." }), call("view", {})],
				errors: {
					grep: "file access is disabled: the session's grep is not the memory guard's, which reads no ignore files",
				},
			},
		]),
	);
	assert.deepEqual(
		rec.turns.map((t) => [t.calls.map((c) => c.name), t.blocked.map((b) => b.name)]),
		[[["view"], ["grep"]]],
	);
});

test("a recorded question to the operator is left out: a replay asks nobody, and the calls after it are sent", async () => {
	const file = sessionOf([
		{ content: [call("ask_operator", { question: "Which mug?" }), call("move", { xyz: [1, 2, 3] })] },
		{ content: [call("finish", { status: "success", summary: "ok" })], stopReason: "toolUse" },
	]);
	const p = fakePi({ replay: file }, { robot: "arm", task: "3", seed: "1" });
	try {
		const { t1, t2 } = await start(p);
		const names = (m: any) => calls(m).map((c: any) => c.name);
		assert.deepEqual([names(t1), names(t2)], [["move"], ["finish"]]);
		assert.match(
			text(t1),
			/skipped ask_operator \(the recorded run's operator was asked, and a replay asks nobody\)/,
		);
	} finally {
		p.restore();
	}
});

async function start(p: ReturnType<typeof fakePi>) {
	await p.emit("session_start");
	await p.emit("before_agent_start");
	const t1 = await p.turn();
	const history = [t1, ...results(t1)];
	const t2 = await p.turn(history);
	return { t1, t2, history };
}

test("turns replay in order with recorded arguments; blocked and stale calls and writes skipped; recorded errors continue", async () => {
	const p = fakePi({ replay: recordSession() }, { robot: "arm", task: "3", seed: "1" });
	try {
		const { t1, t2, history } = await start(p);
		assert.equal(p.model.id, "session");
		assert.equal(t1.stopReason, "toolUse");
		assert.deepEqual(t1.usage.totalTokens, 0);
		assert.deepEqual(
			calls(t1).map((c: any) => c.name),
			["view"],
		);
		assert.deepEqual(p.entries[0].type, REPLAY_ENTRY);
		assert.deepEqual(
			calls(t2).map((c: any) => [c.name, c.arguments]),
			[
				["move", { xyz: [1, 2, 3] }],
				["grip", { v: 1 }],
			],
		);
		assert.match(text(t2), /two at once/);
		// The stale-dropped move and the budget-refused move never ran in the recording: not sent.
		history.push(t2, ...results(t2));
		const t3 = await p.turn(history);
		assert.deepEqual(
			calls(t3).map((c: any) => [c.name, c.arguments]),
			[["grip", { v: 0 }]],
		);
		assert.match(text(t3), /skipped move \(it never ran in the recording: The operator took over/);
		assert.match(text(t3), /skipped move \(it never ran in the recording: Planner turns budget exhausted/);
		// The grip fails again, as it did in the recording: noted, and the replay goes on.
		history.push(t3, ...results(t3, { grip: "gripper jammed" }));
		const t4 = await p.turn(history);
		assert.deepEqual(
			calls(t4).map((c: any) => [c.name, c.arguments]),
			[["finish", { status: "success", summary: "ok" }]],
		);
		assert.match(text(t4), /grip failed, as in the recording: gripper jammed; continuing/);
		assert.match(text(t4), /skipped write/);
		assert.ok(p.stderr.some((l) => /\[replay\] grip failed/.test(l)));
		assert.ok(!p.stderr.some((l) => /differs/.test(l)));
		// pi stops after finish; if asked again, the recording is spent.
		history.push(t4, ...results(t4));
		const t5 = await p.turn(history);
		assert.equal(t5.stopReason, "stop");
		assert.equal(calls(t5).length, 0);
		await p.emit("agent_end");
		assert.match(text(await p.turn()), /already ran/);
	} finally {
		p.restore();
	}
});

for (const error of ["robot error: joint limit", "http://127.0.0.1:1/call: connect ECONNREFUSED"]) {
	test(`a call that fails where the recording's succeeded stops the replay (${error})`, async () => {
		const p = fakePi({ replay: recordSession() }, { robot: "arm", task: "3", seed: "1" });
		try {
			const { t2, history } = await start(p);
			history.push(t2, ...results(t2, { move: error }));
			const t3 = await p.turn(history);
			assert.equal(t3.stopReason, "stop");
			assert.equal(calls(t3).length, 0);
			assert.match(text(t3), /move failed: .*; it succeeded in the recording/);
			assert.match(text(t3), /Replay stopped: .*3 of 7 turns replayed/);
			// No further recorded motion, however often pi asks.
			assert.equal(calls(await p.turn([...history, t3])).length, 0);
		} finally {
			p.restore();
		}
	});
}

test("a recording without finish ends with a text turn", async () => {
	const p = fakePi({ replay: recordSession(false) }, { robot: "arm", task: "3", seed: "1" });
	try {
		await p.emit("session_start");
		let m = await p.turn();
		const history: unknown[] = [];
		for (let i = 0; i < 5 && m.stopReason === "toolUse"; i++) {
			// The recording's grip {v: 0} jammed; this run's does too.
			const jammed = calls(m).some((c: any) => c.name === "grip" && c.arguments.v === 0);
			history.push(m, ...results(m, jammed ? { grip: "gripper jammed" } : {}));
			m = await p.turn(history);
		}
		assert.equal(m.stopReason, "stop");
		assert.match(text(m), /no finish/);
	} finally {
		p.restore();
	}
});

test("an abort ends the replay, and a task mismatch is warned on stderr", async () => {
	const p = fakePi({ replay: recordSession() }, { robot: "arm", task: "3", seed: "7" });
	try {
		await p.emit("session_start");
		await p.emit("before_agent_start");
		assert.ok(p.stderr.some((l) => /differs from the recorded robot_task: seed: 1 -> 7/.test(l)));
		await p.turn();
		const ac = new AbortController();
		ac.abort();
		const aborted = await p.turn([], ac.signal);
		assert.equal(aborted.stopReason, "aborted");
		const after = await p.turn();
		assert.equal(calls(after).length, 0);
		assert.match(text(after), /already ran/);
		// A new session replays from the start.
		await p.emit("session_start");
		assert.deepEqual(
			calls(await p.turn()).map((c: any) => c.name),
			["view"],
		);
	} finally {
		p.restore();
	}
});

test("without --replay the model says so and calls nothing", async () => {
	const p = fakePi({}, { robot: "arm" });
	try {
		await p.emit("session_start");
		const m = await p.turn();
		assert.equal(m.stopReason, "stop");
		assert.match(text(m), /no --replay/);
	} finally {
		p.restore();
	}
});

/** A session of `turns` (content, stopReason, recorded errors by call name), each followed by its results. */
function sessionOf(turns: { content: unknown[]; stopReason?: string; errors?: Record<string, string> }[]) {
	const dir = folder();
	const lines: unknown[] = [
		{ type: "session", version: 3, id: "s", cwd: dir },
		{ type: "message", id: "u", parentId: null, message: { role: "user", content: "Solve." } },
	];
	let leaf = "u";
	turns.forEach((t, i) => {
		const r = turnWithResults(`x${i}`, leaf, t.content, t.errors);
		(r.entries[0] as any).message.stopReason = t.stopReason ?? "toolUse";
		lines.push(...r.entries);
		leaf = r.leaf;
	});
	writeFileSync(join(dir, "2026-01-01T00-00-00-000Z_s.jsonl"), `${lines.map((l) => JSON.stringify(l)).join("\n")}\n`);
	return dir;
}

/**
 * What a recording holds for a call: an error result (a list: one text part each), pi's time of the tool's execute()
 * (`ms`), a result whose content is `raw` as given, a result that is no error and `said` that, or no result (`none`);
 * `details` are the result's.
 */
type Outcome = { error?: string | string[]; ms?: number; none?: true; raw?: unknown; said?: string; details?: unknown };
/**
 * A session of `turns` whose calls have `outcomes` by position (default: a result "{}" without a time). `ms` on a
 * turn is pi's time of the reply. pi records how long a reply took, and how long the tool ran for every call whose
 * tool it entered; a hand-written recording has neither.
 */
function sessionWith(turns: { content: unknown[]; outcomes?: Outcome[]; ms?: number; stopReason?: string }[]) {
	const dir = folder();
	const lines: unknown[] = [
		{ type: "session", version: 3, id: "s", cwd: dir },
		{ type: "message", id: "u", parentId: null, message: { role: "user", content: "Solve." } },
	];
	let leaf = "u";
	turns.forEach((t, i) => {
		const a = assistant(`y${i}`, leaf, t.content, t.stopReason ?? "toolUse");
		if (t.ms !== undefined) Object.assign(a.message, { durationMs: t.ms });
		lines.push(a);
		leaf = a.id;
		(t.content.filter((c: any) => c.type === "toolCall") as { id: string; name: string }[]).forEach((c, k) => {
			const o = t.outcomes?.[k] ?? {};
			if (o.none) return;
			const id = `y${i}_r${k}`;
			lines.push({
				type: "message",
				id,
				parentId: leaf,
				message: {
					role: "toolResult",
					toolCallId: c.id,
					toolName: c.name,
					content: "raw" in o ? o.raw : [o.error ?? o.said ?? "{}"].flat().map((text) => ({ type: "text", text })),
					isError: o.error !== undefined,
					...(o.details === undefined ? {} : { details: o.details }),
					...(o.ms === undefined ? {} : { durationMs: o.ms }),
				},
			});
			leaf = id;
		});
	});
	writeFileSync(join(dir, "2026-01-01T00-00-00-000Z_s.jsonl"), `${lines.map((l) => JSON.stringify(l)).join("\n")}\n`);
	return dir;
}
/** What a recording's turns hold for a replay: the calls it sends and the calls it skips, by name. */
const sentAndSkipped = (dir: string) =>
	loadRecording(dir).turns.map((t) => [t.calls.map((c) => c.name), t.blocked.map((b) => b.name)]);

/**
 * Execute turn `m`'s calls as pi does for a sequential batch: tool_call hooks, then the result; `errors` fail calls
 * by name, and a call named in `details` returns a result that is no error with those details, and in `said` with that
 * text. Every call ends with tool_execution_end; one a handler blocked gets no tool_result.
 */
async function runBatch(
	p: ReturnType<typeof fakePi>,
	m: any,
	errors: Record<string, string> = {},
	details: Record<string, unknown> = {},
	said: Record<string, string> = {},
) {
	const out: any[] = [];
	const sent: string[] = [];
	for (const c of calls(m)) {
		await p.emit("tool_execution_start", { toolCallId: c.id, toolName: c.name, args: c.arguments });
		const blocked = await p.emit("tool_call", { toolCallId: c.id, toolName: c.name, input: c.arguments });
		const failed = blocked?.block ? (blocked.reason ?? "blocked") : errors[c.name];
		if (!blocked?.block) sent.push(c.name);
		const content = [{ type: "text", text: failed ?? said[c.name] ?? "{}" }];
		const more = !blocked?.block && c.name in details ? { details: details[c.name] } : {};
		if (!blocked?.block)
			await p.emit("tool_result", {
				toolCallId: c.id,
				input: c.arguments,
				content,
				...more,
				isError: failed !== undefined,
			});
		await p.emit("tool_execution_end", {
			toolCallId: c.id,
			toolName: c.name,
			result: { content, ...more },
			isError: failed !== undefined,
		});
		out.push({
			role: "toolResult",
			toolCallId: c.id,
			toolName: c.name,
			content,
			...more,
			isError: failed !== undefined,
		});
	}
	return { results: out, sent };
}

test("a call the robot's tool set refused never ran: it is skipped, not sent again; a tool failing with another's refusal ran", () => {
	const dir = sessionOf([
		{
			content: [call("codemode", { code: "return 1" }), call("view", {}), call("relay", { tool: "codemode" })],
			errors: {
				codemode: "codemode is not one of the tools arm gives the planner.",
				relay: "codemode is not one of the tools arm gives the planner.",
			},
		},
	]);
	const rec = loadRecording(dir);
	assert.deepEqual(
		rec.turns.map((t) => [t.calls.map((c) => c.name), t.blocked.map((b) => b.name)]),
		[[["view", "relay"], ["codemode"]]],
	);
});

test("a call refused for an argument its tool does not take never ran: it is skipped; a tool failing with another's refusal ran", () => {
	// The robot base's own sentence (../src/robot.ts builds it the same way), whatever the stray name holds: a line
	// separator is escaped, so the refusal stays one line.
	const key = `step${String.fromCharCode(0x2028)}m`;
	const refusal = strayRefusal("move", strayArguments({ [key]: -0.05 }, [], () => ["xyz", "gripper"]) as string);
	assert.equal(refusal, 'move has no argument "step\\u2028m"; it takes xyz, gripper.');
	const dir = sessionOf([
		{
			content: [
				call("move", { xyz: [1, 2, 3], [key]: -0.05 }),
				call("view", {}),
				call("relay", { tool: "move" }),
				call("grip", {}),
			],
			// relay failed with move's refusal, and grip with its own after other text: both ran.
			errors: { move: refusal, relay: refusal, grip: `robot error: ${refusal.replace("move", "grip")}` },
		},
	]);
	const rec = loadRecording(dir);
	assert.deepEqual(
		rec.turns.map((t) => [t.calls.map((c) => c.name), t.blocked.map((b) => b.name)]),
		[[["view", "relay", "grip"], ["move"]]],
	);
});

test("a reply cut at the output token limit (or otherwise abnormal) has its calls skipped with a note", async () => {
	const dir = sessionOf([
		// A reply that ended with "stop" and carries a call ended normally, like one that ended with "toolUse".
		{ content: [call("view", {})], stopReason: "stop" },
		{
			content: [call("move", { xyz: [1, 2] })],
			stopReason: "length",
			errors: {
				move: 'Tool call "move" was not executed: the response hit the output token limit, so its arguments may be truncated. Re-issue the tool call with complete arguments.',
			},
		},
		{ content: [call("grip", { v: 1 })], stopReason: "pause_turn" },
		{ content: [call("move", { xyz: [1, 2, 3] })] },
	]);
	const rec = loadRecording(dir);
	assert.deepEqual(
		rec.turns.map((t) => [t.calls.map((c) => c.name), t.blocked.map((b) => b.name)]),
		[
			[["view"], []],
			[[], ["move"]],
			[[], ["grip"]],
			[["move"], []],
		],
	);
	assert.match(rec.turns[1].blocked[0].reason, /stopReason "length", so its arguments may be truncated/);
	const p = fakePi({ replay: dir }, {});
	try {
		await p.emit("session_start");
		const t1 = await p.turn();
		const t2 = await p.turn([t1, ...(await runBatch(p, t1)).results]);
		// The truncated move is never sent; the next real turn is.
		assert.deepEqual(
			calls(t2).map((c: any) => [c.name, c.arguments]),
			[["move", { xyz: [1, 2, 3] }]],
		);
		assert.match(text(t2), /skipped move \(it never ran in the recording: the reply ended with stopReason "length"/);
		assert.match(
			text(t2),
			/skipped grip \(it never ran in the recording: the reply ended with stopReason "pause_turn"/,
		);
	} finally {
		p.restore();
	}
});

test("a failure inside a multi-call turn stops the replay at that call: the rest of the turn is not sent", async () => {
	const dir = sessionOf([
		{ content: [call("move", { xyz: [1, 0, 0] }), call("move", { xyz: [2, 0, 0] }), call("grasp", {})] },
		{ content: [call("finish", { status: "success" })] },
	]);
	const p = fakePi({ replay: dir }, {});
	try {
		await p.emit("session_start");
		const t1 = await p.turn();
		assert.equal(calls(t1).length, 3);
		const { results: r1, sent } = await runBatch(p, t1, { move: "robot error: IK failed" });
		assert.deepEqual(sent, ["move"]);
		assert.match(
			r1[1].content[0].text,
			/replay stopped \(move failed: robot error: IK failed; it succeeded in the recording\)/,
		);
		const t2 = await p.turn([t1, ...r1]);
		assert.equal(calls(t2).length, 0);
		assert.match(text(t2), /move not sent/);
		assert.match(text(t2), /grasp not sent/);
		assert.match(text(t2), /Replay stopped/);
		assert.equal(calls(await p.turn([t1, ...r1, t2])).length, 0);
	} finally {
		p.restore();
	}
});

test("a recorded call the robot refuses now stops the replay at that call: the rest of the turn is not sent", async () => {
	// The recording's move ran with an argument its tool no longer takes. This run's gate blocks it, and a blocked
	// call gets no tool_result: the replay learns of it when the call ends.
	const dir = sessionOf([
		{
			content: [
				call("move", { xyz: [1, 0, 0], step_m: 0.005 }),
				call("grasp", {}),
				call("move", { xyz: [2, 0, 0] }),
			],
		},
		{ content: [call("finish", { status: "success" })] },
	]);
	const refusal = 'move has no argument "step_m"; it takes xyz.';
	const p = fakePi({ replay: dir }, {}, (e) =>
		e.toolName === "move" && "step_m" in e.input ? { block: true, reason: refusal } : undefined,
	);
	try {
		await p.emit("session_start");
		const t1 = await p.turn();
		assert.equal(calls(t1).length, 3);
		const { results: r1, sent } = await runBatch(p, t1);
		assert.deepEqual(sent, []);
		assert.deepEqual(
			r1.map((r) => r.content[0].text),
			[
				refusal,
				...Array(2).fill(
					`replay stopped (move failed: ${refusal}; it succeeded in the recording); this recorded call was not sent`,
				),
			],
		);
		const t2 = await p.turn([t1, ...r1]);
		assert.equal(calls(t2).length, 0);
		assert.match(text(t2), /grasp not sent/);
		assert.match(text(t2), /Replay stopped/);
	} finally {
		p.restore();
	}
});

test("a multi-call turn whose calls end as recorded is sent whole, a failure the recording also had included", async () => {
	const dir = sessionOf([
		{ content: [call("move", { xyz: [1, 0, 0] }), call("grasp", {}), call("move", { xyz: [2, 0, 0] })] },
		{ content: [call("grip", { v: 1 }), call("move", { xyz: [3, 0, 0] })], errors: { grip: "gripper jammed" } },
		{ content: [call("finish", { status: "success" })] },
	]);
	const p = fakePi({ replay: dir }, {});
	try {
		await p.emit("session_start");
		const t1 = await p.turn();
		const { results: r1, sent } = await runBatch(p, t1);
		assert.deepEqual(sent, ["move", "grasp", "move"]);
		const t2 = await p.turn([t1, ...r1]);
		const { results: r2, sent: sent2 } = await runBatch(p, t2, { grip: "gripper jammed" });
		assert.deepEqual(sent2, ["grip", "move"]);
		const t3 = await p.turn([t1, ...r1, t2, ...r2]);
		assert.match(text(t3), /grip failed, as in the recording/);
		assert.deepEqual(
			calls(t3).map((c: any) => c.name),
			["finish"],
		);
	} finally {
		p.restore();
	}
});

test("only the recorded call's own end counts: a call it made of the same tool, refused, does not stop the turn", async () => {
	const dir = sessionOf([{ content: [call("relay", { tool: "move" }), call("move", { xyz: [1, 0, 0] })] }]);
	const p = fakePi({ replay: dir }, {});
	try {
		await p.emit("session_start");
		const [relay, move] = calls(await p.turn());
		// pi ends a nested call under the id <caller>/<n>; relay reports the refusal and succeeds, as recorded.
		await p.emit("tool_execution_end", {
			toolCallId: `${relay.id}/1`,
			parentToolCallId: relay.id,
			toolName: "move",
			result: { content: [{ type: "text", text: "refused" }] },
			isError: true,
		});
		await p.emit("tool_execution_end", {
			toolCallId: relay.id,
			toolName: "relay",
			result: { content: [{ type: "text", text: "error: refused" }] },
			isError: false,
		});
		assert.equal(
			await p.emit("tool_call", { toolCallId: move.id, toolName: "move", input: move.arguments }),
			undefined,
		);
	} finally {
		p.restore();
	}
});

test("a result without content is judged when its call ends", async () => {
	// An untyped tool may return none. It failed in the recording and succeeds now: the rest is withheld.
	const dir = sessionOf([{ content: [call("bare", {}), call("move", { xyz: [1, 0, 0] })], errors: { bare: "boom" } }]);
	const p = fakePi({ replay: dir }, {});
	try {
		await p.emit("session_start");
		const [bare, move] = calls(await p.turn());
		await p.emit("tool_execution_end", {
			toolCallId: bare.id,
			toolName: "bare",
			result: { details: {} },
			isError: false,
		});
		const blocked = await p.emit("tool_call", { toolCallId: move.id, toolName: "move", input: move.arguments });
		assert.equal(
			blocked?.reason,
			"replay stopped (bare succeeded; it failed in the recording (boom)); this recorded call was not sent",
		);
	} finally {
		p.restore();
	}
});

test("a call an earlier replay withheld never ran: replaying that replay's session does not send it", () => {
	const sentence =
		"replay stopped (move failed: robot error: IK failed; it succeeded in the recording); this recorded call was not sent";
	const dir = sessionOf([
		{
			content: [call("move", { xyz: [1, 0, 0] }), call("grasp", {}), call("relay", {}), call("grip", {})],
			// relay and grip failed with the sentence inside other text: both ran.
			errors: {
				move: "robot error: IK failed",
				grasp: sentence,
				relay: `relay failed: ${sentence}`,
				grip: `${sentence}\nmore`,
			},
		},
	]);
	assert.deepEqual(
		loadRecording(dir).turns.map((t) => [t.calls.map((c) => c.name), t.blocked.map((b) => b.name)]),
		[[["move", "relay", "grip"], ["grasp"]]],
	);
});

test("a code-mode session replays every run_code program verbatim", async () => {
	// A program with quotes, newlines, indentation and unicode, as the model wrote it.
	const program =
		'obs = get_observation()\nfor i in range(3):\n    move_to([0.1, -0.2, 0.3], gripper=+1)  # "carry"\nRESULT = {"done": True, "note": "héllo\\n"}\n';
	const dir = sessionOf([
		{ content: [call("run_code", { code: "print(get_state())" })] },
		{
			content: [call("run_code", { code: program, timeout_s: 45 })],
			errors: { run_code: 'run_code: {\n "status": "error"' },
		},
		{ content: [call("run_code", { code: "set_gripper(False)" })] },
		{ content: [call("finish", { status: "success", summary: "ok" })] },
	]);
	const rec = loadRecording(dir);
	assert.deepEqual(
		rec.turns.map((t) => t.calls.map((c) => c.name)),
		[["run_code"], ["run_code"], ["run_code"], ["finish"]],
	);
	assert.equal(rec.turns[1].calls[0].arguments.code, program);
	const p = fakePi({ replay: dir }, {});
	try {
		await p.emit("session_start");
		const t1 = await p.turn();
		assert.deepEqual(
			calls(t1).map((c: any) => c.arguments),
			[{ code: "print(get_state())" }],
		);
		const history = [t1, ...(await runBatch(p, t1)).results];
		const t2 = await p.turn(history);
		assert.deepEqual(
			calls(t2).map((c: any) => c.arguments),
			[{ code: program, timeout_s: 45 }],
			"the program is sent byte for byte, with its timeout",
		);
		// A run_code that errored in the recording (the program raised) errors again: noted, replay goes on.
		history.push(t2, ...(await runBatch(p, t2, { run_code: 'run_code: {\n "status": "error"' })).results);
		const t3 = await p.turn(history);
		assert.deepEqual(
			calls(t3).map((c: any) => c.arguments),
			[{ code: "set_gripper(False)" }],
		);
		assert.match(text(t3), /run_code failed, as in the recording/);
		history.push(t3, ...(await runBatch(p, t3)).results);
		assert.deepEqual(
			calls(await p.turn(history)).map((c: any) => c.name),
			["finish"],
		);
	} finally {
		p.restore();
	}
});

test("a call that failed in the recording but succeeds now stops the replay", async () => {
	const dir = sessionOf([
		{ content: [call("grip", { v: 1 }), call("move", { xyz: [1, 0, 0] })], errors: { grip: "gripper jammed" } },
		{ content: [call("move", { xyz: [2, 0, 0] })] },
	]);
	const p = fakePi({ replay: dir }, {});
	try {
		await p.emit("session_start");
		const t1 = await p.turn();
		const { results: r1, sent } = await runBatch(p, t1);
		assert.deepEqual(sent, ["grip"]);
		const t2 = await p.turn([t1, ...r1]);
		assert.equal(calls(t2).length, 0);
		assert.match(text(t2), /grip succeeded; it failed in the recording \(gripper jammed\)/);
		assert.match(text(t2), /Replay stopped/);
	} finally {
		p.restore();
	}
});

/**
 * What tools return, as no error, for a call that did nothing: by tool, what the result said, its details, and what the
 * replay's note quotes of it. units act (../src/modes/units), run_code (../src/modes/code), the operator's tools
 * (../src/capabilities/operator.ts), a simulator's motion tool (its observation's `result`), a robot of
 * ../src/primitives/steps.ts.
 */
const DID_NOTHING: [string, Outcome, string][] = [
	[
		"act",
		{
			said: "units: not run: every planned stage used its step cap; send a new plan or finish.",
			details: { unit: "MV_FWD", ran: 0, stage_cap_exceeded: true },
		},
		"units: not run: every planned stage used its step cap; send a new plan or finish.",
	],
	[
		"act",
		{
			said: "units: not run: the episode already ended (a terminal unit ran); call finish.",
			details: { unit: "STOP", ran: 0 },
		},
		"units: not run: the episode already ended (a terminal unit ran); call finish.",
	],
	[
		"act",
		{
			said: "video_ref failed: could not extract a demo brief from demo.mp4: no video frames in demo.mp4",
			details: {
				unit: "MV_FWD",
				error: "could not extract a demo brief from demo.mp4: no video frames in demo.mp4",
			},
		},
		"could not extract a demo brief from demo.mp4: no video frames in demo.mp4",
	],
	[
		"act",
		{
			said: "video_ref failed: could not extract a demo brief from demo.mp4: Request timed out.",
			details: { unit: "MV_FWD", error: "could not extract a demo brief from demo.mp4: Request timed out." },
		},
		"could not extract a demo brief from demo.mp4: Request timed out.",
	],
	[
		"run_code",
		{
			said: "the operator declined this program; it did not run",
			details: { status: "error", error: "the operator declined this program; it did not run" },
		},
		"the operator declined this program; it did not run",
	],
	[
		"run_code",
		{
			said: "no operator UI to confirm the program; it did not run",
			details: { status: "error", error: "no operator UI to confirm the program; it did not run" },
		},
		"no operator UI to confirm the program; it did not run",
	],
	[
		"run_code",
		{ said: "run_code: aborted before it ran", details: { status: "error" } },
		"run_code: aborted before it ran",
	],
	[
		"use_skill",
		{ said: "use_skill: aborted before it ran", details: { status: "error" } },
		"use_skill: aborted before it ran",
	],
	[
		"run_code",
		{
			said: "Episode already ended (terminated=True, truncated=False).",
			details: { status: "error", error: "Episode already ended (terminated=True, truncated=False)." },
		},
		"Episode already ended (terminated=True, truncated=False).",
	],
	[
		"request_operator_verdict",
		{
			said: '{"error":"verdict refused; no active confirmed attempt"}',
			details: { error: "verdict refused; no active confirmed attempt" },
		},
		"verdict refused; no active confirmed attempt",
	],
	[
		"request_scene_reset",
		{
			said: '{"error":"scene reset not confirmed","operator_aborted":false}',
			details: { error: "scene reset not confirmed", operator_aborted: false },
		},
		"scene reset not confirmed",
	],
	[
		"request_scene_reset",
		{
			said: '{"error":"this robot has no operator scene reset"}',
			details: { error: "this robot has no operator scene reset" },
		},
		"this robot has no operator scene reset",
	],
	[
		"request_scene_reset",
		{
			said: '{"error":"operator aborted this run; finish without further motion"}',
			details: { error: "operator aborted this run; finish without further motion" },
		},
		"operator aborted this run; finish without further motion",
	],
	[
		"move_delta",
		{
			said: '{"result":{"error":"the task is already solved; call finish"},"step":3}',
			details: { result: { error: "the task is already solved; call finish" }, step: 3, success: true },
		},
		"the task is already solved; call finish",
	],
	[
		"move_delta",
		{
			said: '{"result":{"error":"the task is solved; call finish"},"step":3}',
			details: { result: { error: "the task is solved; call finish" }, step: 3, success: true },
		},
		"the task is solved; call finish",
	],
	[
		"move_delta",
		{
			said: '{"result":{"error":"the episode is over (max steps)"},"step":300}',
			details: { result: { error: "the episode is over (max steps)" }, step: 300 },
		},
		"the episode is over (max steps)",
	],
	[
		"move_delta",
		{
			said: '{"result":{"error":"the episode is over; call finish"},"step":300}',
			details: { result: { error: "the episode is over; call finish" }, step: 300 },
		},
		"the episode is over; call finish",
	],
	[
		"move_to",
		{
			said: '{"error":"robot not initialized; see the session start error"}',
			details: { error: "robot not initialized; see the session start error" },
		},
		"robot not initialized; see the session start error",
	],
	[
		"move_delta",
		{
			said: '{"error":"ur5e is not initialized; see the session start error"}',
			details: { error: "ur5e is not initialized; see the session start error" },
		},
		"ur5e is not initialized; see the session start error",
	],
];

test("a recorded result that is no error but says its call did nothing is a call that never ran: it is skipped with what it said, with or without pi's times", () => {
	const timed = loadRecording(
		sessionWith(
			DID_NOTHING.map(([name, o]) => ({ content: [call(name, {})], outcomes: [{ ...o, ms: 5 }], ms: 900 })),
		),
	);
	assert.deepEqual(
		timed.turns.map((t) => [t.calls.map((c) => c.name), t.blocked]),
		DID_NOTHING.map(([name, , reason]) => [[], [{ name, reason }]]),
	);
	assert.deepEqual(
		sentAndSkipped(sessionWith(DID_NOTHING.map(([name, o]) => ({ content: [call(name, {})], outcomes: [o] })))),
		DID_NOTHING.map(([name]) => [[], [name]]),
	);
	// An error result is read by the texts of calls that never ran (NOT_RUN), not by what its details say.
	assert.deepEqual(
		sentAndSkipped(
			sessionWith([
				{
					content: [call("act", {}), call("act", {})],
					outcomes: [
						{ error: "robot error: blocked", details: { unit: "MV_FWD", ran: 0 }, ms: 5 },
						{ error: "video_ref failed: the robot raised it", ms: 5 },
					],
					ms: 900,
				},
			]),
		),
		[[["act", "act"], []]],
	);
});

test("a recorded result that is no error but reports a failure in its details, of a call that ran, is a failure the replay expects again; details that report none are a success", () => {
	const ran: [string, Outcome, string | undefined][] = [
		// run_code's program ran and failed, or was stopped at its timeout (../src/modes/code: `status` with the `run`).
		[
			"run_code",
			{
				said: 'run_code: {"status": "error"}',
				details: { status: "error", run: { status: "error", error: "NameError" } },
			},
			'run_code: {"status": "error"}',
		],
		[
			"run_code",
			{ said: 'run_code: {"status": "timeout"}', details: { status: "timeout", run: { status: "timeout" } } },
			'run_code: {"status": "timeout"}',
		],
		// A real arm's motion that failed: ../src/primitives/steps.ts returns it with the state the arm is in.
		[
			"move_to",
			{
				said: '{"step": 4, "error": "IK failed for the target"}',
				details: { step: 4, error: "IK failed for the target" },
			},
			"IK failed for the target",
		],
		// A simulator's motion that ran into the episode's end after it did work (BEHAVIOR's primitive), and units act
		// that ran units before its last unit met the episode's end: they moved the robot.
		[
			"navigate_to_pose",
			{
				said: '{"result":{"error":"the episode is over (max steps)","steps":3}}',
				details: {
					result: { primitive: "navigate", ok: false, steps: 3, error: "the episode is over (max steps)" },
				},
			},
			"the episode is over (max steps)",
		],
		[
			"act",
			{
				said: "units: MV_FWD x2 of 3",
				details: { unit: "MV_FWD", ran: 2, result: { error: "the episode is over" } },
			},
			"the episode is over",
		],
		// A simulator's motion refused for a reason that is not the episode's end.
		[
			"move_delta",
			{ said: '{"result":{"error":"joint limit"}}', details: { result: { error: "joint limit" } } },
			"joint limit",
		],
		// The operator confirmed the scene and the robot's reset failed.
		[
			"request_scene_reset",
			{
				said: '{"error":"robot reset failed"}',
				details: { error: "robot reset failed", robot_reset: "Error: timeout" },
			},
			"robot reset failed",
		],
		// An outcome that timed out or is unknown.
		["move_to", { said: "timed out", details: { timed_out: true } }, "timed out"],
		["move_to", { said: "{}", details: { timeout: true } }, "{}"],
		["move_to", { said: "{}", details: { status: "unknown" } }, "{}"],
		["move_to", { said: "{}", details: { outcome: "unknown" } }, "{}"],
		// Halting an arm acts on it, as no look does: a halt that failed is a failure, and one that timed out has an
		// unknown outcome.
		["halt_arm", { said: '{"error":"no reply"}', details: { error: "no reply" } }, "no reply"],
		["halt_arm", { said: "{}", details: { timed_out: true } }, "{}"],
		// What a failure says: the error its details give, the outer one first; a blank one says nothing.
		["move_to", { said: "{}", details: { error: "outer", result: { error: "inner" } } }, "outer"],
		["move_to", { said: "move refused", details: { error: "  ", status: "error" } }, "move refused"],
		// units act that ran a unit whose motion returned its failure (../src/modes/units: the unit's details, ran 1).
		[
			"act",
			{ said: "units: MV_FWD x1", details: { unit: "MV_FWD", ran: 1, executed: "MV_FWD", error: "IK failed" } },
			"IK failed",
		],
		// No failure reported: a unit ran; a field that names no failure; what a look-only tool could not see or check.
		["act", { said: "MV_FWD -> moved", details: { unit: "MV_FWD", ran: 2 } }, undefined],
		[
			"check_attached",
			{ said: '{"attached":null}', details: { attached: null, error: "attachment check unavailable" } },
			undefined,
		],
		["segment", { said: '{"error":"no mask"}', details: { error: "no mask" } }, undefined],
		["view_env_state", { said: "{}", details: { result: { error: "render failed" } } }, undefined],
		["move_to", { said: "{}", details: { error: null, status: "ran", timeout: 30 } }, undefined],
		["move_to", { said: "{}", details: { error: "", result: { error: false }, outcome: "success" } }, undefined],
		// A real arm's motion that returned, whose state step could not be recorded after it: the capture failed, not the
		// motion.
		[
			"move_to",
			{
				said: '{"moved":true}',
				details: {
					moved: true,
					state_capture_error: "camera wrist: timed out waiting for a frame",
					error: "failed to capture state after move_to: camera wrist: timed out waiting for a frame",
				},
			},
			undefined,
		],
		// Its own reply's fields are read as a recorded step holds them (under `result`): the UR5e's motion stopped at its
		// own time limit (`timed_out`) is no unknown outcome, with or without a capture.
		[
			"move_delta",
			{
				said: "{}",
				details: {
					ok: true,
					timed_out: true,
					state_capture_error: "camera read failed: wrist: no frame",
					error: "failed to capture state after move_delta: camera read failed: wrist: no frame",
				},
			},
			undefined,
		],
		// units act ends at a unit whose capture failed (its halted() reads `error`): the later units never ran, and the act
		// is a recorded failure.
		[
			"act",
			{
				said: "units: MV_LEFT x1 of 3 (stopped early)",
				details: {
					unit: "MV_LEFT",
					ran: 1,
					executed: "MV_LEFT",
					state_capture_error: "camera read failed: wrist: no frame",
					error: "failed to capture state after act: camera read failed: wrist: no frame",
				},
			},
			"failed to capture state after act: camera read failed: wrist: no frame",
		],
		// The did-nothing readings are whole: run_code's alone; a listed refusal, the episode's end and video_ref's
		// failure as the whole error or text, not inside a longer one.
		["move_to", { said: "{}", details: { status: "error" } }, "{}"],
		[
			"request_scene_reset",
			{ said: "{}", details: { error: "scene reset not confirmed by the safety check after it ran" } },
			"scene reset not confirmed by the safety check after it ran",
		],
		[
			"request_scene_reset",
			{ said: "{}", details: { error: "robot reset failed: verdict refused; no active confirmed attempt" } },
			"robot reset failed: verdict refused; no active confirmed attempt",
		],
		[
			"move_delta",
			{ said: "{}", details: { result: { error: "arm stopped: the episode is over" } } },
			"arm stopped: the episode is over",
		],
		[
			"act",
			{ said: "units: MV_FWD x1; video_ref failed: earlier", details: { unit: "MV_FWD", ran: 1, error: "tilt" } },
			"tilt",
		],
		// A look-only tool's report of a robot not up moves nothing either way: it is no failure, and it is sent.
		["segment", { said: "{}", details: { error: "robot not initialized; see the session start error" } }, undefined],
		// Tools that change nothing of the robot: finish (its details are the claim), pi's own and the web tools.
		["finish", { said: "error", details: { status: "error", summary: "stuck" } }, undefined],
		["web_fetch", { said: "{}", details: { error: "fetch failed", timed_out: true } }, undefined],
		["read", { said: "{}", details: { error: "ENOENT" } }, undefined],
		["finish", { said: "failure", details: { status: "failure", summary: "the cube fell" } }, undefined],
		// A simulator's motion reports the episode's state with it (../src/robots/robodojo, ../src/robots/behavior): an
		// unsolved step, the step that reached the step limit.
		[
			"move_delta",
			{ said: "{}", details: { result: {}, success: false, ended: false, truncated: false, step: 4 } },
			undefined,
		],
		[
			"move_delta",
			{ said: "{}", details: { result: {}, success: false, ended: true, truncated: true, step: 300 } },
			undefined,
		],
	];
	const rec = loadRecording(
		sessionWith(ran.map(([name, o]) => ({ content: [call(name, {})], outcomes: [{ ...o, ms: 5 }], ms: 900 }))),
	);
	assert.deepEqual(
		rec.turns.map((t) => [t.blocked, t.calls.map((c) => [c.name, c.error])]),
		ran.map(([name, , error]) => [[], [[name, error]]]),
	);
	// Of those, the ones whose outcome is unknown: a timeout, or an outcome the result says it does not know.
	assert.deepEqual(
		rec.turns.flatMap((t) => t.calls.filter((c) => c.unknown).map((c) => [c.name, c.error])),
		[
			["run_code", 'run_code: {"status": "timeout"}'],
			["move_to", "timed out"],
			["move_to", "{}"],
			["move_to", "{}"],
			["move_to", "{}"],
			["halt_arm", "{}"],
		],
	);
});

test("RoboTwin's and LIBERO's answer once the episode is over did nothing: recorded, it is skipped; at replay, where the recorded call ran, it stops the replay", async () => {
	const ended: [string, Record<string, unknown>][] = [
		["Episode is terminal (eval_success=true, budget_exhausted=false); call finish.", {}],
		["Episode already ended (terminated=true, truncated=false).", { terminated: true, truncated: false }],
		["Episode already ended (terminated=false).", { terminated: false, truncated: true }],
	];
	assert.deepEqual(
		sentAndSkipped(
			sessionWith(ended.map(([said, details]) => ({ content: [call("move", {})], outcomes: [{ said, details }] }))),
		),
		ended.map(() => [[], ["move"]]),
	);
	assert.deepEqual(
		loadRecording(sessionWith([{ content: [call("move", {})], outcomes: [{ said: ended[0][0], details: {} }] }]))
			.turns[0].blocked,
		[{ name: "move", reason: ended[0][0] }],
	);
	// The same answer as a geometry tool gives it (an error in its details), and a LIBERO motion refused before any
	// step: calls that did nothing too. A refused motion that had stepped ran, and is a recorded failure.
	const refusal = (steps: number) => ({
		said: "{}",
		details: { result: { name: "move", refused: "refused: target is out of reach", steps_used: steps } },
	});
	assert.deepEqual(
		sentAndSkipped(
			sessionWith([
				{ content: [call("move", {})], outcomes: [{ said: '{"error":"x"}', details: { error: ended[1][0] } }] },
				{ content: [call("move", {})], outcomes: [refusal(0)] },
				{ content: [call("move", {})], outcomes: [refusal(3)] },
			]),
		),
		[
			[[], ["move"]],
			[[], ["move"]],
			[["move"], []],
		],
	);
	assert.match(
		String(
			loadRecording(sessionWith([{ content: [call("move", {})], outcomes: [refusal(3)] }])).turns[0].calls[0].error,
		),
		/out of reach|refused/,
	);
	// A move that ended the episode itself (LIBERO's terminated), a text that holds the answer among others, and a
	// look-only tool's answer: calls that ran, as recorded.
	assert.deepEqual(
		sentAndSkipped(
			sessionWith([
				{ content: [call("move", {})], outcomes: [{ said: '{"terminated":true}', details: { terminated: true } }] },
				{ content: [call("move", {})], outcomes: [{ said: `${ended[1][0]} Then: 2 steps.`, details: {} }] },
				{ content: [call("view_env_state", {})], outcomes: [{ said: ended[1][0], details: ended[1][1] }] },
			]),
		),
		[
			[["move"], []],
			[["move"], []],
			[["view_env_state"], []],
		],
	);
	for (const [said, details] of ended) {
		const p = fakePi(
			{
				replay: sessionOf([
					{ content: [call("move", { xyz: [1, 0, 0] }), call("grip", { v: 1 })] },
					{ content: [call("finish", { status: "success", summary: "ok" })] },
				]),
			},
			{},
		);
		try {
			await p.emit("session_start");
			const t1 = await p.turn();
			const { results, sent } = await runBatch(p, t1, {}, { move: details }, { move: said });
			assert.deepEqual(sent, ["move"], said);
			const t2 = await p.turn([t1, ...results]);
			assert.equal(calls(t2).length, 0, said);
			assert.deepEqual(
				text(t2).split("\n").slice(0, 2),
				[`replay: move failed: ${said}; it succeeded in the recording`, "replay: grip not sent"],
				said,
			);
		} finally {
			p.restore();
		}
	}
});

test("a replayed result that is no error but reports a failure in its details is a failure: where the recorded call succeeded, the replay stops at it and withholds the rest of its turn", async () => {
	// What each result reports, and the replay's note: a failure, or one after which the robot's state is unknown.
	const failed = (said: string) => `move failed: ${said}`;
	const unknown = (said: string) => `move's outcome is unknown: ${said}`;
	const reported: [string, unknown, string][] = [
		[
			"a real arm's failed motion",
			{ step: 4, error: "IK failed for the target" },
			failed("IK failed for the target"),
		],
		[
			"a simulator's refused motion",
			{ result: { error: "the task is already solved; call finish" } },
			failed("the task is already solved; call finish"),
		],
		["run_code's failed program", { status: "error", run: {} }, failed("{}")],
		["run_code's timeout", { status: "timeout", run: {} }, unknown("{}")],
		["an unknown status", { status: "unknown" }, unknown("{}")],
		["an unknown outcome", { outcome: "unknown" }, unknown("{}")],
		["a timeout flag", { timed_out: true }, unknown("{}")],
		["a timeout mark", { timeout: true }, unknown("{}")],
		["a timed-out error", { error: "env.step: timed out after 30 s" }, unknown("env.step: timed out after 30 s")],
		["no unit ran", { unit: "MV_FWD", ran: 0 }, failed("{}")],
		[
			"no demo brief",
			{ unit: "MV_FWD", error: "could not extract a demo brief" },
			failed("could not extract a demo brief"),
		],
	];
	const recording = () =>
		sessionOf([
			{ content: [call("move", { xyz: [1, 0, 0] }), call("grip", { v: 1 })] },
			{ content: [call("finish", { status: "success", summary: "ok" })] },
		]);
	for (const [what, details, said] of reported) {
		const p = fakePi({ replay: recording() }, {});
		try {
			await p.emit("session_start");
			const t1 = await p.turn();
			const { results, sent } = await runBatch(p, t1, {}, { move: details });
			assert.deepEqual(sent, ["move"], what);
			const t2 = await p.turn([t1, ...results]);
			assert.equal(calls(t2).length, 0, what);
			const lines = text(t2).split("\n");
			assert.deepEqual(
				lines.slice(0, 2),
				[`replay: ${said}; it succeeded in the recording`, "replay: grip not sent"],
				what,
			);
			assert.match(lines.at(-1) ?? "", /^Replay stopped: /, what);
		} finally {
			p.restore();
		}
	}
	// A look-only tool (closed-loop's NON_MOTION) reports what it could not see or check, and moves nothing: the turn
	// goes on. Halting an arm acts on it, as no look does: a halt that failed stops the replay.
	for (const [tool, details, goes] of [
		["check_attached", { attached: null, error: "attachment check unavailable" }, true],
		["suggest_grasp", { decision: "abstain", error: "grasp advisor unavailable" }, true],
		["segment", { error: "no mask" }, true],
		["view_env_state", { result: { error: "render failed" } }, true],
		["halt_arm", { error: "no reply" }, false],
		// Nor do tools that are not the robot's, a timeout of theirs included; nor a motion whose state capture failed.
		["web_fetch", { error: "fetch failed", timed_out: true }, true],
		[
			"move_to",
			{
				moved: true,
				state_capture_error: "camera wrist: timed out",
				error: "failed to capture state after move_to: camera wrist: timed out",
			},
			true,
		],
		[
			"move_to",
			{
				ok: true,
				timed_out: true,
				state_capture_error: "camera read failed",
				error: "failed to capture state after move_to: camera read failed",
			},
			true,
		],
		// But units act that a failed capture ended after its first unit did less than the recorded one.
		[
			"act",
			{
				unit: "MV_LEFT",
				ran: 1,
				executed: "MV_LEFT",
				state_capture_error: "camera read failed",
				error: "failed to capture state after act: camera read failed",
			},
			false,
		],
	] as const) {
		const p = fakePi(
			{
				replay: sessionOf([
					{ content: [call(tool, {}), call("move", { xyz: [1, 0, 0] })] },
					{ content: [call("finish", { status: "success", summary: "ok" })] },
				]),
			},
			{},
		);
		try {
			await p.emit("session_start");
			const t1 = await p.turn();
			const { results, sent } = await runBatch(p, t1, {}, { [tool]: details });
			assert.deepEqual(sent, goes ? [tool, "move"] : [tool], tool);
			const t2 = await p.turn([t1, ...results]);
			assert.deepEqual(
				calls(t2).map((c: any) => c.name),
				goes ? ["finish"] : [],
				tool,
			);
		} finally {
			p.restore();
		}
	}
	// Every look-only tool alike; a question to the operator and a search of the libraries are not sent at all.
	for (const tool of [...NON_MOTION].filter(
		(t) => !["halt_arm", "ask_operator", "recall", "load_skill", "find_skills", "save_skill"].includes(t),
	)) {
		const p = fakePi(
			{
				replay: sessionOf([
					{ content: [call(tool, {}), call("move", { xyz: [1, 0, 0] })] },
					{ content: [call("finish", { status: "success", summary: "ok" })] },
				]),
			},
			{},
		);
		try {
			await p.emit("session_start");
			const t1 = await p.turn();
			const { results, sent } = await runBatch(p, t1, {}, { [tool]: { error: "unavailable", status: "timeout" } });
			assert.deepEqual(sent, [tool, "move"], tool);
			const t2 = await p.turn([t1, ...results]);
			assert.deepEqual(
				calls(t2).map((c: any) => c.name),
				["finish"],
				tool,
			);
		} finally {
			p.restore();
		}
	}
	// Details that report no failure: the turn ends as recorded and the replay goes on.
	for (const details of [
		{ error: null },
		{ error: "" },
		{ status: "ran" },
		{ timeout: 30 },
		{ ran: 2 },
		{ result: { error: "" } },
		{ outcome: "success" },
		{ result: {}, success: false, ended: false, truncated: false, step: 4 },
		{ result: {}, success: false, ended: true, truncated: true, step: 300 },
	]) {
		const p = fakePi({ replay: recording() }, {});
		try {
			await p.emit("session_start");
			const t1 = await p.turn();
			const { results, sent } = await runBatch(p, t1, {}, { move: details });
			assert.deepEqual(sent, ["move", "grip"], JSON.stringify(details));
			const t2 = await p.turn([t1, ...results]);
			assert.deepEqual(
				calls(t2).map((c: any) => c.name),
				["finish"],
				JSON.stringify(details),
			);
		} finally {
			p.restore();
		}
	}
});

test("a recorded failure a result reported in its details: reported again, it is noted and the replay goes on; a success now stops the replay", async () => {
	const recording = () =>
		sessionWith([
			{
				content: [call("move", { xyz: [1, 0, 0] })],
				outcomes: [{ said: '{"error":"IK failed"}', details: { error: "IK failed" }, ms: 5 }],
				ms: 900,
			},
			{ content: [call("finish", { status: "success", summary: "ok" })], outcomes: [{ ms: 5 }], ms: 900 },
		]);
	for (const [details, next, note] of [
		[
			{ error: "IK failed again" },
			["finish"],
			"replay: move failed, as in the recording: IK failed again; continuing",
		],
		[{}, [], "replay: move succeeded; it failed in the recording (IK failed)"],
	] as const) {
		const p = fakePi({ replay: recording() }, {});
		try {
			await p.emit("session_start");
			const t1 = await p.turn();
			const { results } = await runBatch(p, t1, {}, { move: details });
			const t2 = await p.turn([t1, ...results]);
			assert.deepEqual(
				calls(t2).map((c: any) => c.name),
				next,
			);
			assert.equal(text(t2).split("\n")[0], note);
		} finally {
			p.restore();
		}
	}
});

test("a failure after which the robot's state is unknown is an outcome of its own: a replay stops where the recording's and this run's differ in that, and goes on where both are unknown", async () => {
	const TIMED_OUT = "env.step: timed out after 30 s; the server is still running it";
	// The recording: a move whose outcome is unknown (an error that timed out), a move that failed (IK), then finish.
	const recording = () =>
		sessionWith([
			{ content: [call("move", { xyz: [1, 0, 0] })], outcomes: [{ error: TIMED_OUT, ms: 30_000 }], ms: 900 },
			{
				content: [call("move", { xyz: [2, 0, 0] })],
				outcomes: [{ error: "robot error: IK failed", ms: 5 }],
				ms: 900,
			},
			{ content: [call("finish", { status: "success", summary: "ok" })], outcomes: [{ ms: 5 }], ms: 900 },
		]);
	const turns = loadRecording(recording()).turns;
	assert.deepEqual(
		turns.map((t) => t.calls.map((c) => [c.error, c.unknown])),
		[[[TIMED_OUT, true]], [["robot error: IK failed", undefined]], [[undefined, undefined]]],
	);
	/** The replay's note after the first move ends with `first`, and after the second with `second` when it gets there. */
	const replayed = async (
		first: { error?: string; details?: unknown },
		second?: { error?: string; details?: unknown },
	) => {
		const p = fakePi({ replay: recording() }, {});
		try {
			await p.emit("session_start");
			const t1 = await p.turn();
			const r1 = (
				await runBatch(
					p,
					t1,
					first.error ? { move: first.error } : {},
					"details" in first ? { move: first.details } : {},
				)
			).results;
			const t2 = await p.turn([t1, ...r1]);
			if (!second) return [text(t2).split("\n")[0], calls(t2).length];
			const r2 = (
				await runBatch(
					p,
					t2,
					second.error ? { move: second.error } : {},
					"details" in second ? { move: second.details } : {},
				)
			).results;
			const t3 = await p.turn([t1, ...r1, t2, ...r2]);
			return [text(t2).split("\n")[0], text(t3).split("\n")[0], calls(t3).map((c: any) => c.name)];
		} finally {
			p.restore();
		}
	};
	// A definite failure where the recording's outcome was unknown, and the other way round: the replay stops.
	assert.deepEqual(await replayed({ error: "robot error: IK failed" }), [
		`replay: move failed: robot error: IK failed; its outcome was unknown in the recording (${TIMED_OUT})`,
		0,
	]);
	assert.deepEqual(
		await replayed({ error: "env.step: timed out after 30 s" }, { error: "env.step: timed out after 30 s" }),
		[
			"replay: move's outcome is unknown, as in the recording: env.step: timed out after 30 s; continuing",
			"replay: move's outcome is unknown: env.step: timed out after 30 s; it failed in the recording (robot error: IK failed)",
			[],
		],
	);
	// A success where the recording's outcome was unknown stops it too; unknown both times, and a failure both times,
	// go on to finish. A result that reports its timeout in its details is unknown as well.
	assert.deepEqual(await replayed({}), [
		`replay: move succeeded; its outcome was unknown in the recording (${TIMED_OUT})`,
		0,
	]);
	assert.deepEqual(await replayed({ details: { status: "timeout" } }, { error: "robot error: IK failed again" }), [
		"replay: move's outcome is unknown, as in the recording: {}; continuing",
		"replay: move failed, as in the recording: robot error: IK failed again; continuing",
		["finish"],
	]);
	// The robot's look-only tools move nothing: a timeout of theirs is a failure as any other.
	const looking = sessionWith([
		{
			content: [call("view_env_state", {}), call("move", { xyz: [1, 0, 0] })],
			outcomes: [{ error: "env.render: timed out after 10 s", ms: 5 }, { ms: 5 }],
			ms: 900,
		},
		{ content: [call("finish", { status: "success", summary: "ok" })], outcomes: [{ ms: 5 }], ms: 900 },
	]);
	assert.deepEqual(
		loadRecording(looking).turns[0].calls.map((c) => [c.name, c.unknown]),
		[
			["view_env_state", undefined],
			["move", undefined],
		],
	);
	const p = fakePi({ replay: looking }, {});
	try {
		await p.emit("session_start");
		const t1 = await p.turn();
		const { results, sent } = await runBatch(p, t1, { view_env_state: "env.render: timed out after 10 s" });
		assert.deepEqual(sent, ["view_env_state", "move"]);
		const t2 = await p.turn([t1, ...results]);
		assert.deepEqual(
			calls(t2).map((c: any) => c.name),
			["finish"],
		);
		assert.equal(
			text(t2).split("\n")[0],
			"replay: view_env_state failed, as in the recording: env.render: timed out after 10 s; continuing",
		);
	} finally {
		p.restore();
	}
	// Inside a multi-call turn: where the two differ in that, the rest of the turn is withheld; where both are unknown it
	// is sent. Halting an arm is no look-only tool: a halt that timed out where the recorded one failed differs too.
	for (const [what, tool, recorded, errors, details, goes] of [
		["unknown, then failed", "move", { error: TIMED_OUT, ms: 5 }, { move: "robot error: IK failed" }, {}, false],
		[
			"failed, then unknown",
			"move",
			{ error: "robot error: IK failed", ms: 5 },
			{},
			{ move: { timed_out: true } },
			false,
		],
		["unknown both times", "move", { error: TIMED_OUT, ms: 5 }, {}, { move: { status: "timeout" } }, true],
		[
			"a halt",
			"halt_arm",
			{ error: "robot error: halt refused", ms: 5 },
			{ halt_arm: "halt_arm: timed out after 5 s" },
			{},
			false,
		],
	] as [string, string, Outcome, Record<string, string>, Record<string, unknown>, boolean][]) {
		const q = fakePi(
			{
				replay: sessionWith([
					{ content: [call(tool, {}), call("grip", { v: 1 })], outcomes: [recorded, { ms: 5 }], ms: 900 },
					{ content: [call("finish", { status: "success", summary: "ok" })], outcomes: [{ ms: 5 }], ms: 900 },
				]),
			},
			{},
		);
		try {
			await q.emit("session_start");
			const t1 = await q.turn();
			const { results, sent } = await runBatch(q, t1, errors, details);
			assert.deepEqual(sent, goes ? [tool, "grip"] : [tool], what);
			const t2 = await q.turn([t1, ...results]);
			assert.deepEqual(
				calls(t2).map((c: any) => c.name),
				goes ? ["finish"] : [],
				what,
			);
		} finally {
			q.restore();
		}
	}
});

test("a recorded policy_goal that ran is not sent: the replay stops before its turn, and sends nothing of that turn or after it", async () => {
	const goal = { goal_id: "reach-001", goal: "Complete the current MetaWorld reach task", event_id: "start" };
	const dir = sessionOf([
		{ content: [call("move", { xyz: [1, 0, 0] })] },
		{ content: [call("move", { xyz: [2, 0, 0] }), call("policy_goal", goal)] },
		{ content: [call("finish", { status: "success", summary: "ok" })] },
	]);
	const p = fakePi({ replay: dir }, {});
	try {
		await p.emit("session_start");
		const t1 = await p.turn();
		assert.deepEqual(
			calls(t1).map((c: any) => c.name),
			["move"],
		);
		const { results } = await runBatch(p, t1);
		const t2 = await p.turn([t1, ...results]);
		assert.equal(calls(t2).length, 0);
		assert.equal(t2.stopReason, "stop");
		assert.deepEqual(text(t2).split("\n"), [
			"Replay stopped at the recording's policy_goal: its policy chooses each move with the session's model while it runs, and a replay runs none; no further recorded motion is sent (1 of 3 turns replayed).",
		]);
		assert.deepEqual(text(await p.turn([t1, ...results, t2])).split("\n"), [
			"The replay already ran in this session.",
		]);
	} finally {
		p.restore();
	}
	// One that ran and failed may have moved the robot before it failed (the policy moves while the call runs): the
	// replay stops before it too. One that never ran is skipped as any such call is, and the replay goes on.
	const failed = sessionWith([
		{ content: [call("policy_goal", goal)], outcomes: [{ error: "policy cancelled", ms: 3 }], ms: 900 },
		{ content: [call("finish", { status: "success", summary: "ok" })], outcomes: [{ ms: 5 }], ms: 900 },
	]);
	const never = sessionWith([
		{
			content: [call("policy_goal", goal)],
			outcomes: [{ error: "Planner turns budget exhausted; the episode is over." }],
			ms: 900,
		},
		{ content: [call("finish", { status: "success", summary: "ok" })], outcomes: [{ ms: 5 }], ms: 900 },
	]);
	for (const [dir, first] of [
		[failed, []],
		[never, ["finish"]],
	] as const) {
		const q = fakePi({ replay: dir }, {});
		try {
			await q.emit("session_start");
			const t1 = await q.turn();
			assert.deepEqual(
				calls(t1).map((c: any) => c.name),
				first,
			);
			if (!first.length) assert.match(text(t1), /^Replay stopped at the recording's policy_goal: /m);
			else
				assert.match(
					text(t1),
					/^replay: skipped policy_goal \(it never ran in the recording: Planner turns budget/m,
				);
		} finally {
			q.restore();
		}
	}
});

test("the closing text at a recorded policy_goal holds the earlier notes and the notes of its turn's calls that never ran, also for a policy_goal first in a turn with text and with no finish after it", async () => {
	const goal = { goal_id: "reach-001", goal: "Complete the current MetaWorld reach task", event_id: "start" };
	const refused = "move was not approved by the operator: no. It did not run.";
	const dir = sessionWith([
		{ content: [call("grip", { v: 1 })], outcomes: [{ error: "gripper jammed", ms: 4 }], ms: 900 },
		{
			content: [
				{ type: "text", text: "Handing the task to the policy." },
				call("policy_goal", goal),
				call("write", { path: "notes.txt", content: "x" }),
				call("move", { xyz: [1, 0, 0] }),
			],
			outcomes: [{ ms: 7 }, { ms: 1 }, { error: refused }],
			ms: 900,
		},
	]);
	const p = fakePi({ replay: dir }, {});
	try {
		await p.emit("session_start");
		const t1 = await p.turn();
		const { results } = await runBatch(p, t1, { grip: "gripper jammed" });
		const t2 = await p.turn([t1, ...results]);
		assert.equal(calls(t2).length, 0);
		assert.deepEqual(text(t2).split("\n"), [
			"replay: grip failed, as in the recording: gripper jammed; continuing",
			`replay: skipped move (it never ran in the recording: ${refused})`,
			"Replay stopped at the recording's policy_goal: its policy chooses each move with the session's model while it runs, and a replay runs none; no further recorded motion is sent (1 of 2 turns replayed).",
		]);
	} finally {
		p.restore();
	}
});

test("a recorded policy_goal the recording holds no result for stops the replay too: it may have moved the robot before the run was cut", async () => {
	const goal = { goal_id: "reach-001", goal: "Complete the current MetaWorld reach task", event_id: "start" };
	const dir = sessionWith([
		{ content: [call("policy_goal", goal)], outcomes: [{ none: true }], ms: 900 },
		{ content: [call("finish", { status: "success", summary: "ok" })], outcomes: [{ ms: 5 }], ms: 900 },
	]);
	const p = fakePi({ replay: dir }, {});
	try {
		await p.emit("session_start");
		const t1 = await p.turn();
		assert.equal(calls(t1).length, 0);
		assert.deepEqual(text(t1).split("\n").slice(1), [
			"replay: skipped policy_goal (the recording holds no result for it)",
			"Replay stopped at the recording's policy_goal: its policy chooses each move with the session's model while it runs, and a replay runs none; no further recorded motion is sent (0 of 2 turns replayed).",
		]);
		// The replay ended before the recording's end.
		assert.equal(process.exitCode, 1);
	} finally {
		p.restore();
	}
});

test("without a UI, a replay that ends before the recording's end (it stops at a diverging call, or pi ends the run first), or has no recording to replay, sets the exit code to 1; one that runs to the end does not", async () => {
	/** The exit code the replay left after `run`, in a session with or without a UI (the stub restores the code). */
	const exitAfter = async (
		flags: Record<string, unknown>,
		run: (p: ReturnType<typeof fakePi>) => Promise<unknown>,
		hasUI = false,
	) => {
		const p = fakePi(flags, {}, undefined, hasUI);
		try {
			await p.emit("session_start");
			await run(p);
			return process.exitCode;
		} finally {
			p.restore();
		}
	};
	const diverging = async (p: ReturnType<typeof fakePi>) => {
		const t1 = await p.turn();
		const { results } = await runBatch(p, t1, { move: "robot error: IK failed" });
		const t2 = await p.turn([t1, ...results]);
		assert.match(text(t2), /^Replay stopped: /m);
	};
	const recording = () =>
		sessionOf([
			{ content: [call("move", { xyz: [1, 0, 0] }), call("grip", { v: 1 })] },
			{ content: [call("finish", { status: "success", summary: "ok" })] },
		]);
	assert.equal(await exitAfter({ replay: recording() }, diverging), 1);
	// A later session of the process leaves the code a stop set, whatever its own replay does.
	assert.equal(
		await exitAfter({ replay: recording() }, async (p) => {
			await diverging(p);
			p.session.id = "session-2";
			await p.emit("session_start");
		}),
		1,
	);
	// With a UI there is no exit code to set: the session goes on.
	assert.equal(await exitAfter({ replay: recording() }, diverging, true), undefined);
	// Nothing to replay: no --replay, or one that cannot be read; with a UI, no code either.
	for (const flags of [{}, { replay: join(folder(), "none.jsonl") }])
		for (const hasUI of [false, true])
			assert.equal(
				await exitAfter(
					flags,
					async (p) => {
						assert.equal(calls(await p.turn()).length, 0);
					},
					hasUI,
				),
				hasUI ? undefined : 1,
				JSON.stringify({ ...flags, hasUI }),
			);
	// pi ends the run before the replay's end, without asking for another turn: a refusal that ends the batch (a spent
	// budget) after a call that diverged, or an end with recorded calls left unsent.
	assert.equal(
		await exitAfter({ replay: recording() }, async (p) => {
			const t1 = await p.turn();
			await runBatch(p, t1, { grip: "Planner tool_calls budget exhausted; the episode is over." });
			await p.emit("agent_end");
		}),
		1,
	);
	assert.equal(
		await exitAfter({ replay: recording() }, async (p) => {
			await runBatch(p, await p.turn());
			await p.emit("agent_end");
		}),
		1,
	);
	assert.equal(
		await exitAfter({ replay: sessionOf([{ content: [call("move", { xyz: [1, 0, 0] })] }]) }, async (p) => {
			await runBatch(p, await p.turn(), { move: "Planner turns budget exhausted; the episode is over." });
			await p.emit("agent_end");
		}),
		1,
	);
	// A replay that runs to the end leaves the exit code as it is, a failure the recording also had included, and so
	// does a second prompt once the replay is over.
	const failing = () =>
		sessionOf([
			{ content: [call("grip", { v: 1 })], errors: { grip: "gripper jammed" } },
			{ content: [call("finish", { status: "success", summary: "ok" })] },
		]);
	const toTheEnd = async (p: ReturnType<typeof fakePi>) => {
		// Requests that are not the session's turn, before and between its turns, change nothing.
		assert.equal((await p.side()).stopReason, "error");
		const t1 = await p.turn();
		const r1 = (await runBatch(p, t1, { grip: "gripper jammed" })).results;
		assert.equal((await p.side({ sessionId: SESSION, cacheRetention: "none" })).stopReason, "error");
		const t2 = await p.turn([t1, ...r1]);
		assert.deepEqual(
			calls(t2).map((c: any) => c.name),
			["finish"],
		);
		const r2 = (await runBatch(p, t2)).results;
		const t3 = await p.turn([t1, ...r1, t2, ...r2]);
		assert.match(text(t3), /^Replay complete: /m);
		await p.emit("agent_end");
		assert.match(text(await p.turn()), /The replay already ran in this session\./);
	};
	assert.equal(await exitAfter({ replay: failing() }, toTheEnd), undefined);
	// As in pi, where the finish ends the run as recorded without another turn.
	assert.equal(
		await exitAfter({ replay: failing() }, async (p) => {
			const t1 = await p.turn();
			const r1 = (await runBatch(p, t1, { grip: "gripper jammed" })).results;
			await runBatch(p, await p.turn([t1, ...r1]));
			await p.emit("agent_end");
		}),
		undefined,
	);
	// An abort with recorded calls left ends the replay short; one after the last recorded call does not.
	const aborted = new AbortController();
	aborted.abort();
	assert.equal(
		await exitAfter({ replay: recording() }, async (p) => {
			const t1 = await p.turn();
			const r1 = (await runBatch(p, t1)).results;
			assert.equal((await p.turn([t1, ...r1], aborted.signal)).stopReason, "aborted");
			await p.emit("agent_end");
		}),
		1,
	);
	assert.equal(
		await exitAfter({ replay: sessionOf([{ content: [call("move", { xyz: [1, 0, 0] })] }]) }, async (p) => {
			const t1 = await p.turn();
			const r1 = (await runBatch(p, t1)).results;
			assert.equal((await p.turn([t1, ...r1], aborted.signal)).stopReason, "aborted");
			await p.emit("agent_end");
			assert.match(text(await p.turn()), /The replay already ran in this session\./);
		}),
		undefined,
	);
	// An abort ends a batch at the call it lands in: pi runs none of the batch's later calls, so the recorded finish
	// after that call never runs, though no recorded turn is left. So with the run ended there, or with the aborted
	// request that follows.
	const cut = () =>
		sessionOf([
			{ content: [call("move", { xyz: [1, 0, 0] }), call("finish", { status: "success", summary: "ok" })] },
		]);
	const firstOnly = async (p: ReturnType<typeof fakePi>) => {
		const t1 = await p.turn();
		const [c] = calls(t1);
		assert.equal(await p.emit("tool_call", { toolCallId: c.id, toolName: c.name, input: c.arguments }), undefined);
		const content = [{ type: "text", text: "{}" }];
		await p.emit("tool_execution_end", { toolCallId: c.id, toolName: c.name, result: { content }, isError: false });
		return [t1, { role: "toolResult", toolCallId: c.id, toolName: c.name, content, isError: false }];
	};
	assert.equal(
		await exitAfter({ replay: cut() }, async (p) => {
			await firstOnly(p);
			await p.emit("agent_end");
		}),
		1,
	);
	assert.equal(
		await exitAfter({ replay: cut() }, async (p) => {
			assert.equal((await p.turn(await firstOnly(p), aborted.signal)).stopReason, "aborted");
			await p.emit("agent_end");
		}),
		1,
	);
});

test("the replay hands the robot base its check at every session start: it withholds nothing before a call diverged, then the rest of the turn in flight, and never a call it did not send", async () => {
	// The grip failed in the recording: the rest of the turn is withheld all the same.
	const dir = sessionOf([
		{
			content: [call("move", { xyz: [1, 0, 0] }), call("grip", { v: 1 }), call("move", { xyz: [2, 0, 0] })],
			errors: { grip: "gripper jammed" },
		},
		{ content: [call("finish", { status: "success", summary: "ok" })] },
	]);
	const p = fakePi({ replay: dir }, {});
	try {
		await p.emit("session_start");
		const check = p.published.get(WITHHOLD_EVENT) as (id: string) => string | undefined;
		assert.equal(typeof check, "function");
		const t1 = await p.turn();
		const [move, grip, again] = calls(t1).map((c: any) => c.id);
		// Before an outcome diverged it withholds nothing, the calls in flight included.
		assert.deepEqual([check(move), check(grip), check(again)], [undefined, undefined, undefined]);
		await p.emit("tool_execution_end", {
			toolCallId: move,
			toolName: "move",
			result: { content: [{ type: "text", text: "robot error: IK failed" }] },
			isError: true,
		});
		const reason =
			"replay stopped (move failed: robot error: IK failed; it succeeded in the recording); this recorded call was not sent";
		assert.deepEqual([check(grip), check(again)], [reason, reason]);
		// Never a call the replay did not send: an id it never gave, a recorded one.
		assert.deepEqual([check("replay_9"), check("rec_move_1")], [undefined, undefined]);
		// The robot's own handler and the replay's give the same refusal.
		assert.deepEqual(await p.emit("tool_call", { toolCallId: grip, toolName: "grip", input: { v: 1 } }), {
			block: true,
			reason,
		});
		// A new session: handed over again.
		p.published.clear();
		p.session.id = "session-2";
		await p.emit("session_start");
		assert.equal(typeof p.published.get(WITHHOLD_EVENT), "function");
	} finally {
		p.restore();
	}
});

/** What a request gets that is not a turn of the session's own loop. */
const NOT_A_TURN =
	"replay/session replays recorded turns and answers no other request; --aux-model names a model for the checks that take one";
/**
 * `m` is that answer: an error of the replay's own model, with nothing of the recording and nothing of the replay's
 * own report.
 */
function assertNotATurn(m: any) {
	assert.equal(m.stopReason, "error");
	assert.equal(m.errorMessage, NOT_A_TURN);
	assert.deepEqual(m.content, []);
	assert.deepEqual([m.api, m.provider, m.model], ["replay", "replay", "session"]);
	assert.equal(m.usage.totalTokens, 0);
}
/** One call of a sequential batch as pi runs it: its hook, `during` while it runs, then its end; `error` fails it. */
async function runCall(p: ReturnType<typeof fakePi>, c: any, error?: string, during?: () => Promise<unknown>) {
	const blocked = await p.emit("tool_call", { toolCallId: c.id, toolName: c.name, input: c.arguments });
	if (!blocked?.block) await during?.();
	const said = blocked?.block ? (blocked.reason ?? "blocked") : (error ?? "{}");
	await p.emit("tool_execution_end", {
		toolCallId: c.id,
		toolName: c.name,
		result: { content: [{ type: "text", text: said }] },
		isError: blocked?.block === true || error !== undefined,
	});
	return said;
}
const twoTurns = () =>
	sessionOf([
		{ content: [call("move", { xyz: [1, 0, 0] }), call("grip", { v: 1 })] },
		{ content: [{ type: "text", text: "two at once" }, call("move", { xyz: [2, 0, 0] }), call("finish", {})] },
	]);

test("a request that is not the session's turn, before the first turn: the replay has not started and its first turn is whole", async () => {
	const p = fakePi({ replay: recordSession() }, { robot: "arm", task: "3", seed: "7" });
	try {
		await p.emit("session_start");
		assertNotATurn(await p.side());
		assert.equal(p.entries.length, 0);
		assert.equal(p.stderr.length, 0);
		// The warning of a task that differs belongs to the replay's start: a request before it does not skip it.
		await p.emit("before_agent_start");
		assert.ok(p.stderr.some((l) => /differs from the recorded robot_task: seed: 1 -> 7/.test(l)));
		assertNotATurn(await p.side());
		const t1 = await p.turn();
		assert.deepEqual(
			calls(t1).map((c: any) => [c.id, c.name]),
			[["replay_1", "view"]],
		);
		assert.match(text(t1), /^replay: 7 recorded turns from /);
		assert.deepEqual(
			p.entries.map((e) => e.type),
			[REPLAY_ENTRY],
		);
	} finally {
		p.restore();
	}
});

/**
 * What the replay takes for no turn of its session: a request without an id, under another id, or with pi's mark on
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
for (const [kind, options] of NOT_TURNS) {
	test(`a request that is not the session's turn (${kind}) leaves the replay as it is: before the first turn, while a call of a batch runs and behind it; the call's divergence still withholds the rest and stops the replay`, async () => {
		const p = fakePi({ replay: twoTurns() }, {});
		try {
			await p.emit("session_start");
			assertNotATurn(await p.side(options));
			assert.equal(p.entries.length, 0);
			assert.equal(p.stderr.length, 0);
			// The replay starts with the session's own first turn: its opening note, its entry, the recording's first calls.
			const t1 = await p.turn();
			assert.match(text(t1), /^replay: 2 recorded turns from /);
			assert.deepEqual(
				p.entries.map((e) => e.type),
				[REPLAY_ENTRY],
			);
			const [move, grip] = calls(t1);
			assert.deepEqual(
				[move, grip].map((c: any) => [c.id, c.name]),
				[
					["replay_1", "move"],
					["replay_2", "grip"],
				],
			);
			// A request while the move runs; the move then fails where the recording's succeeded.
			const failed = "robot error: IK failed";
			await runCall(p, move, failed, async () => assertNotATurn(await p.side(options)));
			// One more request once the call has ended, before the next call is prepared. Its transcript is like the
			// loop's (the prompt, the replay's own turn, the move's result): the transcript is not read.
			const prompt = { role: "user", content: "Replay the session.", timestamp: 0 };
			assertNotATurn(await p.side(options, [prompt, t1, results(t1, { move: failed })[0]]));
			// Nor does one that brings a result for both calls before the second has run undo the stop.
			assertNotATurn(await p.side(options, [prompt, t1, ...results(t1, { move: failed })]));
			const withheld = `replay stopped (move failed: ${failed}; it succeeded in the recording); this recorded call was not sent`;
			assert.equal(await runCall(p, grip), withheld);
			// And one with the very transcript the session's next request brings.
			const next = [prompt, t1, ...results(t1, { move: failed, grip: withheld })];
			assertNotATurn(await p.side(options, next));
			const t2 = await p.turn(next);
			assert.deepEqual(calls(t2), []);
			assert.deepEqual(text(t2).split("\n"), [
				`replay: move failed: ${failed}; it succeeded in the recording`,
				"replay: grip not sent",
				"Replay stopped: a call's outcome diverged from the recording's; no further recorded motion is sent (1 of 2 turns replayed).",
			]);
			// The replay printed its opening note and these two and wrote its one entry: nothing for the other requests.
			assert.equal(p.stderr.length, 3);
			assert.deepEqual(
				p.entries.map((e) => e.type),
				[REPLAY_ENTRY],
			);
		} finally {
			p.restore();
		}
	});
}

test("a request that is not the session's turn, between two turns: the next turn is the recording's next, with the notes of the turn before", async () => {
	const dir = sessionOf([
		{ content: [call("grip", { v: 1 })], errors: { grip: "gripper jammed" } },
		{ content: [{ type: "text", text: "two at once" }, call("move", { xyz: [2, 0, 0] })] },
		{ content: [call("finish", {})] },
	]);
	const p = fakePi({ replay: dir }, {});
	try {
		await p.emit("session_start");
		const t1 = await p.turn();
		const history = [t1, ...results(t1, { grip: "gripper jammed" })];
		// The request brings the transcript of the session's next one.
		assertNotATurn(await p.side({}, history));
		// The grip failed as in the recording: the session's next turn says so, not the other request's answer.
		const t2 = await p.turn(history);
		assert.deepEqual(
			calls(t2).map((c: any) => [c.id, c.name, c.arguments]),
			[["replay_2", "move", { xyz: [2, 0, 0] }]],
		);
		assert.deepEqual(text(t2).split("\n"), [
			"replay: grip failed, as in the recording: gripper jammed; continuing",
			"two at once",
		]);
		// A call that diverged still stops the replay at the session's next turn.
		assertNotATurn(await p.side());
		const t3 = await p.turn([...history, t2, ...results(t2, { move: "robot error: IK failed" })]);
		assert.deepEqual(calls(t3), []);
		assert.match(
			text(t3),
			/^replay: move failed: robot error: IK failed; it succeeded in the recording\nReplay stopped: /,
		);
		assert.match(text(t3), /\(2 of 3 turns replayed\)\.$/);
	} finally {
		p.restore();
	}
});

test("a request that is not the session's turn gets the same answer before a session starts, before the replay's first turn, between turns and once the replay is over", async () => {
	const p = fakePi({ replay: twoTurns() }, {});
	try {
		// No session yet: no request is a session's turn, of whatever kind, with or without options.
		for (const [, options] of NOT_TURNS) assertNotATurn(await p.side(options));
		assertNotATurn(await p.bare());
		assertNotATurn(await p.turn());
		await p.emit("session_start");
		assertNotATurn(await p.side());
		const t1 = await p.turn();
		assert.deepEqual(
			calls(t1).map((c: any) => [c.id, c.name]),
			[
				["replay_1", "move"],
				["replay_2", "grip"],
			],
		);
		assertNotATurn(await p.side());
		assertNotATurn(await p.bare());
		const t2 = await p.turn([t1, ...results(t1)]);
		assert.deepEqual(
			calls(t2).map((c: any) => [c.id, c.name]),
			[
				["replay_3", "move"],
				["replay_4", "finish"],
			],
		);
		await p.turn([t1, ...results(t1), t2, ...results(t2)]);
		await p.emit("agent_end");
		for (const [, options] of NOT_TURNS) assertNotATurn(await p.side(options));
		assertNotATurn(await p.bare());
		assert.deepEqual(
			p.entries.map((e) => e.type),
			[REPLAY_ENTRY],
		);
		// The session's own request after the end is still told that the replay ran.
		assert.match(text(await p.turn()), /already ran/);
	} finally {
		p.restore();
	}
});

test("a request that is not the session's turn, once a run has ended with calls in flight, prints and writes nothing and leaves them remembered", async () => {
	const p = fakePi({ replay: twoTurns() }, {});
	try {
		await p.emit("session_start");
		await p.turn();
		await p.emit("agent_end");
		const printed = p.stderr.length;
		for (const [, options] of NOT_TURNS) assertNotATurn(await p.side(options));
		assert.equal(p.stderr.length, printed);
		assert.deepEqual(
			p.entries.map((e) => e.type),
			[REPLAY_ENTRY],
		);
		assert.deepEqual(text(await p.turn()).split("\n"), [
			"replay: move: no result; continuing",
			"replay: grip: no result; continuing",
			"The replay already ran in this session.",
		]);
	} finally {
		p.restore();
	}
});

test("a request under another id is not the session's turn, nor is a one-off summary pi sends under the session's id", async () => {
	const p = fakePi({ replay: twoTurns() }, {});
	try {
		await p.emit("session_start");
		// pi's compaction and branch summaries send a fresh id each; its bug-report summary sends the session's.
		// pi marks them all as not to be cached.
		const other = { sessionId: "0193e1c0-0000-7000-8000-000000000000" };
		const summary = { sessionId: SESSION, cacheRetention: "none" };
		assertNotATurn(await p.side(other));
		assertNotATurn(await p.side(summary));
		const t1 = await p.turn();
		assertNotATurn(await p.side(other));
		assertNotATurn(await p.side(summary));
		// pi's compaction and branch summaries carry both, an id of their own and the mark; nor does the mark need an id.
		assertNotATurn(await p.side({ ...other, cacheRetention: "none" }));
		assertNotATurn(await p.side({ cacheRetention: "none" }));
		// A request of the session's own loop is its turn whatever else it carries: here a retention that is not the mark.
		// It brings the move's result alone, and the turn says so before the recording's text.
		const t2 = await p.side({ sessionId: SESSION, cacheRetention: "long" }, [t1, results(t1)[0]]);
		assert.deepEqual(text(t2).split("\n"), ["replay: grip: no result; continuing", "two at once"]);
		assert.deepEqual(
			[t1, t2].map((m) => calls(m).map((c: any) => c.id)),
			[
				["replay_1", "replay_2"],
				["replay_3", "replay_4"],
			],
		);
		// So is one with yet another retention. This one brings no result of the two calls in flight, and the replay
		// notes that before it closes.
		assert.deepEqual(text(await p.side({ sessionId: SESSION, cacheRetention: "short" })).split("\n"), [
			"replay: move: no result; continuing",
			"replay: finish: no result; continuing",
			"Replay complete: all recorded turns were replayed.",
		]);
		// A new session has an id of its own: a request under the one before is not its turn.
		p.session.id = "session-2";
		await p.emit("session_start");
		assertNotATurn(await p.side({ sessionId: SESSION }));
		assert.deepEqual(
			calls(await p.turn()).map((c: any) => c.id),
			["replay_1", "replay_2"],
		);
	} finally {
		p.restore();
	}
});

test("a request that is not the session's turn and arrives aborted does not end the replay", async () => {
	const p = fakePi({ replay: twoTurns() }, {});
	try {
		await p.emit("session_start");
		const t1 = await p.turn();
		const gone = new AbortController();
		gone.abort();
		assertNotATurn(await p.side({ signal: gone.signal }));
		for (const [kind, options] of NOT_TURNS) if (kind.endsWith("aborted")) assertNotATurn(await p.side(options));
		assert.deepEqual(
			calls(await p.turn([t1, ...results(t1)])).map((c: any) => [c.id, c.name]),
			[
				["replay_3", "move"],
				["replay_4", "finish"],
			],
		);
	} finally {
		p.restore();
	}
});

test("the answer to a request that is not the session's turn is no error pi sends again, and none the fallback planner by default changes models for", async () => {
	const p = fakePi({ replay: twoTurns() }, {});
	try {
		await p.emit("session_start");
		const m = await p.side();
		assertNotATurn(m);
		// pi sends a request again after an error it takes for a passing one, and after one it takes for a full context.
		assert.equal(isRetryableAssistantError(m), false);
		assert.equal(isContextOverflow(m, p.model.contextWindow), false);
		assert.doesNotMatch(m.errorMessage, RELAY_ERRORS);
	} finally {
		p.restore();
	}
});

test("the answer to a request that is not the session's turn reaches its asker as one error event", async () => {
	const p = fakePi({ replay: twoTurns() }, {});
	try {
		await p.emit("session_start");
		const stream = p.ask();
		const events: any[] = [];
		for await (const event of stream) events.push(event);
		assert.deepEqual(
			events.map((e) => [e.type, e.reason]),
			[["error", "error"]],
		);
		assertNotATurn(events[0].error);
		assert.equal(await stream.result(), events[0].error);
		// A caller that passes no options at all gets the same answer.
		assertNotATurn(await p.bare());
	} finally {
		p.restore();
	}
});

test("a request that is not the session's turn gets the same answer when there is nothing to replay, and the session's own turn still says why, in a later session too", async () => {
	for (const [flags, why] of [
		[{}, /^no --replay session given/],
		[{ replay: join(folder(), "gone.jsonl") }, /^cannot read --replay /],
	] as const) {
		const p = fakePi(flags, {});
		try {
			await p.emit("session_start");
			for (const [, options] of NOT_TURNS) assertNotATurn(await p.side(options));
			const m = await p.turn();
			assert.equal(m.stopReason, "stop");
			assert.match(text(m), why);
			p.session.id = "session-2";
			await p.emit("session_start");
			for (const [, options] of NOT_TURNS) assertNotATurn(await p.side(options));
			assert.match(text(await p.turn()), why);
		} finally {
			p.restore();
		}
	}
});

test("an id that only resembles the session's is another id, and a one-off summary is told by its mark alone", async () => {
	const p = fakePi({ replay: twoTurns() }, {});
	try {
		await p.emit("session_start");
		for (const sessionId of [
			`${SESSION}0`,
			SESSION.toUpperCase(),
			SESSION.slice(0, -1),
			SESSION.slice(1),
			` ${SESSION}`,
			`${SESSION} `,
			"",
		])
			assertNotATurn(await p.side({ sessionId }));
		// The stub's other requests set a token limit; pi's mark counts without one.
		assertNotATurn(await p.side({ sessionId: SESSION, cacheRetention: "none", maxTokens: undefined }));
		assert.deepEqual(
			calls(await p.turn()).map((c: any) => c.id),
			["replay_1", "replay_2"],
		);
	} finally {
		p.restore();
	}
});

const NO_RESULT = "the recording holds no result for it";

test("a call the recording holds no result for is not sent: the replay stops there when recorded calls it sends move the robot after it, and skips it when none does", async () => {
	const dir = sessionWith([
		{ content: [call("view", {})] },
		// The run was cut inside this batch: the recording does not say whether the second move started.
		{
			content: [call("move", { xyz: [1, 0, 0] }), call("move", { xyz: [2, 0, 0] }), call("grip", { v: 1 })],
			outcomes: [{}, { none: true }, { none: true }],
		},
		// The session went on. These calls start from wherever the second move left the robot.
		{
			content: [call("grip", { v: 0 }), call("move", { xyz: [3, 0, 0] }), call("view", {})],
			outcomes: [{}, { none: true }, {}],
		},
		// The run was cut while finish ran: a finish without a result is no finish.
		{ content: [call("finish", { status: "success" })], outcomes: [{ none: true }] },
	]);
	const rec = loadRecording(dir);
	assert.deepEqual(sentAndSkipped(dir), [
		[["view"], []],
		[["move"], ["move", "grip"]],
		[["grip", "view"], ["move"]],
		[[], ["finish"]],
	]);
	assert.deepEqual(rec.turns[1].blocked, [
		{ name: "move", reason: NO_RESULT, unfinished: true },
		{ name: "grip", reason: NO_RESULT, unfinished: true },
	]);
	assert.deepEqual(
		rec.turns.map((t) => t.cut),
		[
			undefined,
			{ at: 1, name: "move", reason: NO_RESULT },
			{ at: 1, name: "move", reason: NO_RESULT },
			{ at: 0, name: "finish", reason: NO_RESULT },
		],
	);
	assert.equal(rec.finished, false);
	// In a recording with pi's times too: the loader looks for the result before it reads the times.
	const cut = sessionWith([
		{
			content: [call("move", { xyz: [1, 0, 0] }), call("grip", { v: 1 })],
			outcomes: [{ ms: 4 }, { none: true }],
			ms: 900,
		},
	]);
	assert.deepEqual(sentAndSkipped(cut), [[["move"], ["grip"]]]);
	assert.deepEqual(loadRecording(cut).turns[0].blocked, [{ name: "grip", reason: NO_RESULT, unfinished: true }]);
	const p = fakePi({ replay: dir }, {});
	try {
		await p.emit("session_start");
		const t1 = await p.turn();
		const b1 = await runBatch(p, t1);
		const t2 = await p.turn([t1, ...b1.results]);
		// The calls of the turn before the one without a result are sent.
		assert.deepEqual(
			calls(t2).map((c: any) => [c.name, c.arguments]),
			[["move", { xyz: [1, 0, 0] }]],
		);
		// The stop names the call it stops at; the turn's other call without a result is noted as skipped. The note
		// does not say such a call never ran: the recording does not tell.
		assert.deepEqual(text(t2).split("\n"), [`replay: skipped grip (${NO_RESULT})`]);
		assert.equal(process.exitCode ?? 0, 0);
		const b2 = await runBatch(p, t2);
		const t3 = await p.turn([t1, ...b1.results, t2, ...b2.results]);
		assert.equal(calls(t3).length, 0);
		assert.equal(
			text(t3),
			`Replay stopped at the recording's move (${NO_RESULT}): the recording does not say how far it ran, and recorded calls after it start from where it left the robot; no further recorded motion is sent (1 of 4 turns replayed).`,
		);
		assert.equal(process.exitCode, 1);
		assert.deepEqual([...b1.sent, ...b2.sent], ["view", "move"]);
		const t4 = await p.turn([t1, ...b1.results, t2, ...b2.results, t3]);
		assert.equal(text(t4), "The replay already ran in this session.");
	} finally {
		p.restore();
	}
	// With no recorded call after it that a replay sends and that moves the robot or finishes, such a call is skipped
	// and the replay runs to the recording's end: a later call that only looks (pi's read, the robot's view of its
	// geometry), one a replay does not send (bash), and one that never ran start from nothing the call left.
	const tail = sessionWith([
		{ content: [call("move", { xyz: [1, 0, 0] }), call("move", { xyz: [2, 0, 0] })], outcomes: [{}, { none: true }] },
		{ content: [call("read", { path: "notes.md" }), call("view_points", {}), call("bash", { command: "ls" })] },
		{ content: [call("move", { xyz: [3, 0, 0] })], outcomes: [{ error: "The episode is finished." }] },
		{ content: [call("finish", { status: "success" })], outcomes: [{ none: true }] },
	]);
	const q = fakePi({ replay: tail }, {});
	try {
		await q.emit("session_start");
		const t1 = await q.turn();
		assert.deepEqual(
			calls(t1).map((c: any) => c.name),
			["move"],
		);
		assert.ok(text(t1).includes(`replay: skipped move (${NO_RESULT})`), text(t1));
		const b1 = await runBatch(q, t1);
		const t2 = await q.turn([t1, ...b1.results]);
		assert.deepEqual(
			calls(t2).map((c: any) => c.name),
			["read", "view_points"],
		);
		const b2 = await runBatch(q, t2);
		const t3 = await q.turn([t1, ...b1.results, t2, ...b2.results]);
		assert.equal(calls(t3).length, 0);
		assert.ok(text(t3).includes(`replay: skipped finish (${NO_RESULT})`), text(t3));
		assert.match(text(t3), /Replay complete: the recording has no finish/);
		assert.equal(process.exitCode ?? 0, 0);
	} finally {
		q.restore();
	}
});

test("in a recording with pi's times, a result without one is read as a call pi answered itself: skipped whatever its text says", async () => {
	// The approval gate's and the closed-loop gate's refusals, a failed validation and a hook that threw: none is
	// a text of the replay's list, and none entered its tool.
	const denied = "move was not approved by the operator: the operator declined this motion. It did not run.";
	const unknown =
		"move refused: the last motion (move) has an unknown outcome (the call timed out). Re-observe with view before issuing another motion.";
	const invalid =
		'Validation failed for tool "grip":\n  - v: must be number\n\nReceived arguments:\n{\n  "v": "tight"\n}';
	/** One reply: four calls pi answered itself, a relay that entered its tool and failed with the same words, a grip that ran. */
	const reply = (ms?: number) => ({
		content: [
			call("move", { xyz: [1, 0, 0] }),
			call("move", { xyz: [2, 0, 0] }),
			call("grip", { v: "tight" }),
			call("view", {}),
			call("relay", { tool: "move" }),
			call("grip", { v: 1 }),
		],
		outcomes: [
			{ error: denied },
			{ error: unknown },
			{ error: invalid },
			{ error: "fetch failed" },
			{ error: denied, ms },
			{ ms },
		],
	});
	const timed = sessionWith([{ ...reply(12), ms: 900 }]);
	assert.deepEqual(sentAndSkipped(timed), [
		[
			["relay", "grip"],
			["move", "move", "grip", "view"],
		],
	]);
	const turn = loadRecording(timed).turns[0];
	assert.deepEqual(
		turn.blocked.map((b) => [b.reason, b.unfinished]),
		[
			[denied, undefined],
			[unknown, undefined],
			[invalid.replace(/\s+/g, " "), undefined],
			["fetch failed", undefined],
		],
	);
	assert.deepEqual([turn.calls[0].error, turn.calls[1].error], [denied, undefined]);
	// A timed result marks the recording by itself, and so does the reply's own time: a recording whose every call
	// was refused has no timed result.
	assert.deepEqual(sentAndSkipped(sessionWith([reply(12)])), sentAndSkipped(timed));
	const refused = { content: [call("move", { xyz: [1, 0, 0] })], outcomes: [{ error: denied }] };
	assert.deepEqual(sentAndSkipped(sessionWith([{ ...refused, ms: 900 }])), [[[], ["move"]]]);
	// The times are read for every result, error or not; a result that says nothing still gets a reason.
	assert.deepEqual(loadRecording(sessionWith([{ content: [call("view", {})], ms: 900 }])).turns[0].blocked, [
		{ name: "view", reason: "{}" },
	]);
	const mute = sessionWith([{ content: [call("view", {})], outcomes: [{ error: " " }], ms: 900 }]);
	assert.deepEqual(loadRecording(mute).turns[0].blocked, [{ name: "view", reason: "its result says nothing" }]);
	// A result that is no error and whose content is no list of parts (a recording written by hand) says nothing
	// either.
	const bare = sessionWith([
		{
			content: [call("move", { xyz: [1, 0, 0] }), call("grip", { v: 1 }), call("turn", {}), call("view", {})],
			outcomes: [{ raw: "moved" }, { raw: null }, { raw: undefined }, { raw: [null] }],
			ms: 900,
		},
	]);
	assert.deepEqual(
		loadRecording(bare).turns[0].blocked,
		["move", "grip", "turn", "view"].map((name) => ({ name, reason: "its result says nothing" })),
	);
	// A result's text parts are read as one text, a space between them: as a reason, and as a recorded error.
	const parts = sessionWith([
		{
			content: [call("move", { xyz: [1, 0, 0] }), call("grip", { v: 1 })],
			outcomes: [
				{ error: ["move was not approved by the operator:", "too close."] },
				{ error: ["gripper", "jammed"], ms: 7 },
			],
			ms: 900,
		},
	]);
	assert.deepEqual(
		[loadRecording(parts).turns[0].blocked[0].reason, loadRecording(parts).turns[0].calls[0].error],
		["move was not approved by the operator: too close.", "gripper jammed"],
	);
	// The texts are read in a recording with times too: a listed refusal that a tool raised itself has a time and
	// is still skipped by its text; a tool that failed with another's refusal is sent. A time of 0 ms is a time.
	const stray = 'move has no argument "step_m"; it takes xyz, gripper.';
	const inside = sessionWith([
		{
			content: [
				call("move", { xyz: [1, 0, 0] }),
				call("move", { xyz: [2, 0, 0], step_m: 0.005 }),
				call("relay", { tool: "move" }),
				call("grip", { v: 1 }),
			],
			outcomes: [
				{ error: "operator submitted a terminal verdict; stopping", ms: 3 },
				{ error: stray, ms: 2 },
				{ error: stray, ms: 2 },
				{ ms: 0 },
			],
			ms: 900,
		},
	]);
	assert.deepEqual(sentAndSkipped(inside), [
		[
			["relay", "grip"],
			["move", "move"],
		],
	]);
	// A result's 0 ms marks the recording by itself, and a time anywhere on the branch marks every turn of it: the
	// turns before it and the turns behind it.
	const zero = {
		content: [call("move", { xyz: [1, 0, 0] }), call("grip", { v: 1 })],
		outcomes: [{ error: denied }, { ms: 0 }],
	};
	assert.deepEqual(sentAndSkipped(sessionWith([zero])), [[["grip"], ["move"]]]);
	assert.deepEqual(
		sentAndSkipped(sessionWith([refused, { content: [call("grip", { v: 1 })], outcomes: [{ ms: 5 }] }])),
		[
			[[], ["move"]],
			[["grip"], []],
		],
	);
	assert.deepEqual(
		sentAndSkipped(sessionWith([{ content: [call("grip", { v: 1 })], outcomes: [{ ms: 5 }] }, refused])),
		[
			[["grip"], []],
			[[], ["move"]],
		],
	);
	// A recording without any time (written by hand, or by a pi that recorded none) is read by the texts alone, as
	// before: none of these is on the list.
	assert.deepEqual(sentAndSkipped(sessionWith([reply()])), [[["move", "move", "grip", "view", "relay", "grip"], []]]);
	assert.deepEqual(sentAndSkipped(sessionWith([refused])), [[["move"], []]]);
	const p = fakePi({ replay: timed }, {});
	try {
		await p.emit("session_start");
		const t1 = await p.turn();
		assert.deepEqual(
			calls(t1).map((c: any) => [c.name, c.arguments]),
			[
				["relay", { tool: "move" }],
				["grip", { v: 1 }],
			],
		);
		assert.ok(text(t1).includes(`replay: skipped move (it never ran in the recording: ${denied})`), text(t1));
		assert.ok(text(t1).includes("replay: skipped view (it never ran in the recording: fetch failed)"), text(t1));
	} finally {
		p.restore();
	}
});

test("a call whose arguments did not parse is never sent: pi stored {} for it", () => {
	const cut = {
		...call("open", {}),
		argumentsError: 'Unterminated string in JSON at position 12\n\nReceived arguments:\n{"force": "lo',
	};
	const said = `Invalid arguments for tool "open": ${cut.argumentsError}`;
	// In a recording without times too: the call itself says so.
	const dir = sessionWith([{ content: [cut, call("view", {})], outcomes: [{ error: said }, {}] }]);
	assert.deepEqual(sentAndSkipped(dir), [[["view"], ["open"]]]);
	assert.equal(loadRecording(dir).turns[0].blocked[0].reason, said.replace(/\s+/g, " "));
	// Whatever its result is: one that is no error, with a list of parts or (written by hand) without one; one with
	// a time in a recording with times; or none, noted as a call without a result.
	assert.deepEqual(sentAndSkipped(sessionWith([{ content: [cut, call("view", {})] }])), [[["view"], ["open"]]]);
	const bare = sessionWith([{ content: [cut, call("view", {})], outcomes: [{ raw: "opened" }, {}] }]);
	assert.deepEqual(sentAndSkipped(bare), [[["view"], ["open"]]]);
	assert.equal(loadRecording(bare).turns[0].blocked[0].reason, "its result says nothing");
	const clocked = { content: [cut, call("view", {})], outcomes: [{ error: said, ms: 3 }, { ms: 3 }], ms: 900 };
	assert.deepEqual(sentAndSkipped(sessionWith([clocked])), [[["view"], ["open"]]]);
	assert.deepEqual(loadRecording(sessionWith([{ content: [cut], outcomes: [{ none: true }] }])).turns[0].blocked, [
		{ name: "open", reason: NO_RESULT, unfinished: true },
	]);
});

test("a result that is no error and reports no failure is sent whatever its text, but the episode's-end answer: a content that is no list of parts does not matter", () => {
	// A recording written by hand; pi writes a list of parts.
	const dir = sessionWith([
		{
			content: [call("move", { xyz: [1, 0, 0] }), call("grip", { v: 1 }), call("view", {})],
			outcomes: [{ raw: "moved" }, { raw: null }, { raw: undefined, details: { step: 1, error: null } }],
		},
	]);
	assert.deepEqual(sentAndSkipped(dir), [[["move", "grip", "view"], []]]);
	// One whose details report a failure says nothing with such a content, and its details say the failure.
	const failing = sessionWith([
		{
			content: [call("move", { xyz: [1, 0, 0] }), call("act", { unit: "MV_UP" })],
			outcomes: [
				{ raw: "moved", details: { error: "IK failed" } },
				{ raw: null, details: { ran: 0 } },
			],
		},
	]);
	const turn = loadRecording(failing).turns[0];
	assert.deepEqual(
		turn.calls.map((c) => [c.name, c.error]),
		[["move", "IK failed"]],
	);
	assert.deepEqual(turn.blocked, [{ name: "act", reason: "its result says nothing" }]);
});

test("a call's result is its own turn's: a result under its id in another turn is not taken for it", () => {
	const first = call("move", { xyz: [1, 0, 0] });
	const again = { ...call("move", { xyz: [2, 0, 0] }), id: first.id };
	// The first ran; the second, under the same id, was refused.
	assert.deepEqual(
		sentAndSkipped(
			sessionWith([{ content: [first] }, { content: [again], outcomes: [{ error: "The episode is finished." }] }]),
		),
		[
			[["move"], []],
			[[], ["move"]],
		],
	);
	// The first has no result; the second's is not taken for it.
	const rec = loadRecording(sessionWith([{ content: [first], outcomes: [{ none: true }] }, { content: [again] }]));
	assert.deepEqual(
		rec.turns.map((t) => [t.calls.map((c) => c.arguments), t.blocked.map((b) => b.unfinished)]),
		[
			[[], [true]],
			[[{ xyz: [2, 0, 0] }], []],
		],
	);
	// The second has no result; the first's, a refusal in the turn before, is not taken for it.
	const late = loadRecording(
		sessionWith([
			{ content: [first], outcomes: [{ error: "The episode is finished." }] },
			{ content: [again], outcomes: [{ none: true }] },
		]),
	);
	assert.deepEqual(
		late.turns.map((t) => t.blocked.map((b) => [b.reason, b.unfinished])),
		[[["The episode is finished.", undefined]], [[NO_RESULT, true]]],
	);
	// Nor is a result that is not on the leaf's branch: the loader reads the leaf's branch, and on it the call has
	// no result. (A look-only call here: a move with a result off the branch makes the recording one that is refused.)
	const dir = folder();
	const moved = call("read", { path: "notes.md" });
	const lines = [
		{ type: "session", version: 3, id: "s", cwd: dir },
		{ type: "message", id: "u", parentId: null, message: { role: "user", content: "Solve." } },
		assistant("a", "u", [moved]),
		{
			type: "message",
			id: "r",
			parentId: "a",
			message: { role: "toolResult", toolCallId: moved.id, toolName: "read", content: [], isError: false },
		},
		{ type: "message", id: "u2", parentId: "a", message: { role: "user", content: "Go on." } },
	];
	writeFileSync(join(dir, "2026-01-01T00-00-00-000Z_s.jsonl"), `${lines.map((l) => JSON.stringify(l)).join("\n")}\n`);
	assert.deepEqual(loadRecording(dir).turns[0].blocked, [{ name: "read", reason: NO_RESULT, unfinished: true }]);
	assert.equal(loadRecording(dir).turns[0].cut, undefined);
	// An entry a hook wrote before a call's result (the approval gate's as the call was prepared, the closed-loop
	// gate's as the result came in) sits between a reply and its results: it ends nothing.
	const gated = folder();
	const [approved, gripped] = [call("move", { xyz: [5, 0, 0] }), call("grip", { v: 1 })];
	const result = (id: string, parentId: string, c: { id: string; name: string }, error?: string) => ({
		type: "message",
		id,
		parentId,
		message: {
			role: "toolResult",
			toolCallId: c.id,
			toolName: c.name,
			content: [{ type: "text", text: error ?? "{}" }],
			isError: error !== undefined,
		},
	});
	const between = [
		{ type: "session", version: 3, id: "s", cwd: gated },
		{ type: "message", id: "u", parentId: null, message: { role: "user", content: "Solve." } },
		assistant("a", "u", [approved, gripped]),
		{ type: "custom", id: "c1", parentId: "a", customType: "approval", data: { decision: "approve" } },
		result("r1", "c1", approved),
		{ type: "custom", id: "c2", parentId: "r1", customType: "closed_loop", data: { kind: "unknown_outcome" } },
		result("r2", "c2", gripped, "robot error: the call timed out"),
	];
	writeFileSync(
		join(gated, "2026-01-01T00-00-00-000Z_s.jsonl"),
		`${between.map((l) => JSON.stringify(l)).join("\n")}\n`,
	);
	assert.deepEqual(
		loadRecording(gated).turns.map((t) => [t.calls.map((c) => [c.name, c.error]), t.blocked]),
		[
			[
				[
					["move", undefined],
					["grip", "robot error: the call timed out"],
				],
				[],
			],
		],
	);
});

test("in a recording without times, a call whose result is an error is also not sent when the last result under its id is a listed refusal", () => {
	const first = call("move", { xyz: [1, 0, 0] });
	const again = { ...call("move", { xyz: [2, 0, 0] }), id: first.id };
	const denied = "move was not approved by the operator: the operator declined this motion. It did not run.";
	const over = "The episode is finished.";
	// In a later turn and in the same reply. The note of each call is its own result's.
	const twice = [
		{ content: [first], outcomes: [{ error: denied }] },
		{ content: [again], outcomes: [{ error: over }] },
	];
	assert.deepEqual(sentAndSkipped(sessionWith(twice)), [
		[[], ["move"]],
		[[], ["move"]],
	]);
	assert.deepEqual(
		loadRecording(sessionWith(twice)).turns.map((t) => t.blocked.map((b) => b.reason)),
		[[denied], [over]],
	);
	assert.deepEqual(
		sentAndSkipped(sessionWith([{ content: [first, again], outcomes: [{ error: denied }, { error: over }] }])),
		[[[], ["move", "move"]]],
	);
	// Not in a recording with pi's times: there the first call's result has one, so its tool ran and failed.
	assert.deepEqual(
		sentAndSkipped(
			sessionWith([
				{ content: [first], outcomes: [{ error: denied, ms: 3 }] },
				{ content: [again], outcomes: [{ error: over }] },
			]),
		),
		[
			[["move"], []],
			[[], ["move"]],
		],
	);
	// Nor when the last result under the id is no error, whatever it says.
	assert.deepEqual(
		sentAndSkipped(
			sessionWith([
				{ content: [first], outcomes: [{ error: "gripper jammed" }] },
				{ content: [again], outcomes: [{ raw: [{ type: "text", text: over }] }] },
			]),
		),
		[
			[["move"], []],
			[["move"], []],
		],
	);
	// The id's last result, not its last error: here a call that ran comes behind the refusal, and the call that
	// failed before the refusal is sent. And the call's own id, whatever the tool: a refusal of the same tool under
	// another id does not touch the call, a refusal of another tool under its id does.
	const failed = { content: [first], outcomes: [{ error: "gripper jammed" }] };
	const third = { ...call("move", { xyz: [3, 0, 0] }), id: first.id };
	assert.deepEqual(
		sentAndSkipped(sessionWith([failed, { content: [again], outcomes: [{ error: over }] }, { content: [third] }])),
		[
			[["move"], []],
			[[], ["move"]],
			[["move"], []],
		],
	);
	const other = call("move", { xyz: [2, 0, 0] });
	assert.deepEqual(sentAndSkipped(sessionWith([failed, { content: [other], outcomes: [{ error: over }] }])), [
		[["move"], []],
		[[], ["move"]],
	]);
	const grip = { ...call("grip", { v: 1 }), id: first.id };
	assert.deepEqual(sentAndSkipped(sessionWith([twice[0], { content: [grip], outcomes: [{ error: over }] }])), [
		[[], ["move"]],
		[[], ["grip"]],
	]);
	// The last result's text is read as a call's own is: with white space around it, and a refusal that names a
	// tool counts for a call of that tool only.
	const ungranted = (tool: string) => `${tool} is not one of the tools arm gives the planner.`;
	const under = (name: string) => ({
		content: [{ ...call(name, {}), id: first.id }],
		outcomes: [{ error: ungranted(name) }],
	});
	assert.deepEqual(
		[
			[twice[0], { content: [again], outcomes: [{ error: `  ${over}\n` }] }],
			[twice[0], under("move")],
			[failed, under("codemode")],
		].map((turns) => sentAndSkipped(sessionWith(turns))),
		[
			[
				[[], ["move"]],
				[[], ["move"]],
			],
			[
				[[], ["move"]],
				[[], ["move"]],
			],
			[
				[["move"], []],
				[[], ["codemode"]],
			],
		],
	);
	// Every call of the id whose result is an error, one that says nothing too, and whatever the id is: here the
	// empty one of a server that sends none.
	const bare = [first, again, third].map((c) => ({ ...c, id: "" }));
	const all = sessionWith([{ content: bare, outcomes: [{ error: "" }, { error: denied }, { error: over }] }]);
	assert.deepEqual(
		loadRecording(all).turns[0].blocked.map((b) => b.reason),
		["its result says nothing", denied, over],
	);
});

test("calls of one reply that share an id take that id's results in the order of the calls", () => {
	// A server whose stream carries no tool-call ids: pi stores "" for every call of the reply and writes their
	// results under that id, in the order of the calls.
	const moves = [1, 2, 3].map((x) => ({ ...call("move", { xyz: [x, 0, 0] }), id: "" }));
	const own = call("grip", { v: 1 });
	const read = (turn: Parameters<typeof sessionWith>[0][number]) => {
		const t = loadRecording(sessionWith([turn])).turns[0];
		return { sent: t.calls.map((c) => [c.arguments.xyz ?? c.name, c.error]), blocked: t.blocked };
	};
	// The run was aborted after the first move: the other two have no result, and the first's is not theirs.
	assert.deepEqual(read({ content: moves, outcomes: [{ ms: 5 }, { none: true }, { none: true }], ms: 900 }), {
		sent: [[[1, 0, 0], undefined]],
		blocked: [
			{ name: "move", reason: NO_RESULT, unfinished: true },
			{ name: "move", reason: NO_RESULT, unfinished: true },
		],
	});
	// Whatever the shared id is, and behind the reply's own text.
	for (const id of ["", "call_0"]) {
		const twins = [1, 2].map((x) => ({ ...call("move", { xyz: [x, 0, 0] }), id }));
		const content = [{ type: "text", text: "two moves" }, ...twins];
		assert.deepEqual(read({ content, outcomes: [{ ms: 5 }, { none: true }], ms: 900 }), {
			sent: [[[1, 0, 0], undefined]],
			blocked: [{ name: "move", reason: NO_RESULT, unfinished: true }],
		});
	}
	// Each call reads its own result, a call with an id of its own between them too: the first ran, the second
	// was refused, the third failed inside its tool. With pi's times, and by the texts alone.
	for (const ms of [5, undefined]) {
		assert.deepEqual(
			read({
				content: [moves[0], moves[1], own, moves[2]],
				outcomes: [{ ms }, { error: "The episode is finished." }, { ms }, { error: "gripper jammed", ms }],
			}),
			{
				sent: [
					[[1, 0, 0], undefined],
					["grip", undefined],
					[[3, 0, 0], "gripper jammed"],
				],
				blocked: [{ name: "move", reason: "The episode is finished." }],
			},
		);
	}
	// The first was refused with words the list does not hold; the two behind it ran and are sent.
	const denied = "move was not approved by the operator: the operator declined this motion. It did not run.";
	assert.deepEqual(read({ content: moves, outcomes: [{ error: denied }, { ms: 5 }, { ms: 5 }], ms: 900 }), {
		sent: [
			[[2, 0, 0], undefined],
			[[3, 0, 0], undefined],
		],
		blocked: [{ name: "move", reason: denied }],
	});
});

test("the texts of calls that never ran, read in a recording without times: each one whole, with white space around it, after other text and before other text", () => {
	// [the call's tool, the text, the pattern is tied to the text's start, to its end]
	const TEXTS: [string, string, boolean, boolean][] = [
		[
			"move",
			"replay stopped (grip failed: jammed; it succeeded in the recording); this recorded call was not sent",
			true,
			true,
		],
		["move", "Tool execution was blocked", true, true],
		["move", "Operation aborted", true, true],
		["nosuch", "Tool nosuch not found", true, true],
		["move", 'Tool call "move" was not executed: the response hit the output token limit', true, false],
		["move", "arm is not available.", true, true],
		["move", "The robot failed: env.step: timed out. The episode is over.", true, true],
		["move", "The episode is finished.", true, true],
		["move", "Planner tool_calls budget exhausted; the episode is over.", true, true],
		["move", "aborted while another robot call ran", true, true],
		["move", "aborted while the operator had the robot", true, true],
		["move", "operator submitted a terminal verdict; the run is closing", true, false],
		["move", "operator aborted this run; finish without further motion", true, false],
		["move", "refused; request_scene_reset and obtain operator confirmation first", true, false],
		[
			"finish",
			"finish refused: the verifier judged the task NOT complete (the cube is beside the bowl).",
			true,
			false,
		],
		["move", STALE, false, true],
		["grep", "file access is disabled: the memory guard has no memory, output dir or cell", true, false],
		["read", "file access denied: /etc/passwd cannot be named", true, false],
		["codemode", "codemode is not one of the tools arm gives the planner.", true, true],
		["move", 'move has no argument "step_m"; it takes xyz, gripper.', true, true],
	];
	/** Whether a call of `tool` whose error result says `error` is read as one that never ran. */
	const skipped = (tool: string, error: string) =>
		sentAndSkipped(sessionWith([{ content: [call(tool, {})], outcomes: [{ error }] }]))[0][1].length === 1;
	for (const [tool, said, start, end] of TEXTS) {
		assert.equal(skipped(tool, said), true, said);
		assert.equal(skipped(tool, `  ${said}\n`), true, `with white space around it: ${said}`);
		assert.equal(skipped(tool, `robot error: ${said}`), !start, `after other text: ${said}`);
		assert.equal(skipped(tool, `${said} (again)`), !end, `before other text: ${said}`);
	}
});

/** The closing text of a replay that stops at recorded call `name`, cut for `reason`, after `done` of `all` turns. */
const stoppedAt = (name: string, reason: string, done: number, all: number) =>
	`Replay stopped at the recording's ${name} (${reason}): the recording does not say how far it ran, and recorded calls after it start from where it left the robot; no further recorded motion is sent (${done} of ${all} turns replayed).`;

test("a call an abort cut while it ran is not sent again: the replay stops there when recorded motion follows it", async () => {
	// What the robots and the env servers' client say of an abort inside a tool, as pi records it: an error result
	// with pi's time, or (the real arms, RoboCasa) a result that is no error whose details hold the error.
	const CUTS: [Outcome, string][] = [
		[{ error: "tool operation interrupted", ms: 40 }, "tool operation interrupted"],
		[{ error: "interrupted", ms: 40 }, "interrupted"],
		[{ error: "xpolicy_act interrupted", ms: 40 }, "xpolicy_act interrupted"],
		[{ error: "lerobot_act interrupted", ms: 40 }, "lerobot_act interrupted"],
		[{ error: "env.step: aborted", ms: 40 }, "env.step: aborted"],
		[
			{ error: "env.move_to: aborted; the server is still running it", ms: 40 },
			"env.move_to: aborted; the server is still running it",
		],
		[
			{ error: "env.step: aborted waiting for env.reset, which the server is still running", ms: 40 },
			"env.step: aborted waiting for env.reset, which the server is still running",
		],
		[
			{ error: "env.step: aborted waiting for the server, which the server is still running", ms: 40 },
			"env.step: aborted waiting for the server, which the server is still running",
		],
		[{ ms: 40, details: { error: "tool operation interrupted" } }, "tool operation interrupted"],
		[
			{
				ms: 40,
				details: {
					result: { error: "env.move_to: aborted; the server is still running it", interrupted: true },
				},
			},
			"env.move_to: aborted; the server is still running it",
		],
		[{ ms: 40, details: { result: { error: "episode step failed", interrupted: true } } }, "interrupted"],
		// White space around the text is not part of it.
		[{ error: " interrupted\n", ms: 40 }, "interrupted"],
		// Code mode waits an aborted program out and returns what it ran of it.
		[{ ms: 40, details: { status: "error", run: { status: "error", cancelled: true, stdout: "" } } }, "cancelled"],
		// A recording without pi's times reads the same texts.
		[{ error: "tool operation interrupted" }, "tool operation interrupted"],
	];
	for (const [cut, said] of CUTS) {
		const reason = `an abort cut it while it ran: ${said}`;
		const dir = sessionWith([
			{
				content: [call("move", { xyz: [1, 0, 0] }), call("move", { xyz: [2, 0, 0] })],
				outcomes: [cut.ms ? { ms: 30 } : {}, cut],
				...(cut.ms ? { ms: 900 } : {}),
			},
			{ content: [call("move", { xyz: [3, 0, 0] })], outcomes: [cut.ms ? { ms: 30 } : {}] },
		]);
		const rec = loadRecording(dir);
		assert.deepEqual(rec.turns[0].blocked, [{ name: "move", reason, unfinished: true }], said);
		assert.deepEqual(rec.turns[0].cut, { at: 1, name: "move", reason }, said);
		const p = fakePi({ replay: dir }, {});
		try {
			await p.emit("session_start");
			const t1 = await p.turn();
			assert.deepEqual(
				calls(t1).map((c: any) => c.arguments),
				[{ xyz: [1, 0, 0] }],
				said,
			);
			const b1 = await runBatch(p, t1);
			const t2 = await p.turn([t1, ...b1.results]);
			assert.equal(text(t2), stoppedAt("move", reason, 0, 2), said);
			assert.equal(calls(t2).length, 0);
			assert.equal(process.exitCode, 1);
			assert.deepEqual(b1.sent, ["move"]);
		} finally {
			p.restore();
		}
	}
	// Other text around one of them is not an abort's.
	for (const error of [
		"robot error: interrupted",
		"interrupted by the operator",
		"env.step: aborted twice",
		"the tool operation interrupted",
		"tool operation interrupted by x",
		"no xpolicy_act interrupted",
		"xpolicy_act interrupted here",
		"lerobot_act interrupted after 3 steps",
		"the env.step: aborted",
		"env.move_to: aborted; the server is still running it now",
		"env.step: aborted waiting for env.reset, which the server is still running now",
	])
		assert.deepEqual(
			sentAndSkipped(
				sessionWith([
					{ content: [call("move", {})], outcomes: [{ error, ms: 40 }], ms: 900 },
					{ content: [call("move", {})] },
				]),
			)[0],
			[["move"], []],
			error,
		);
	// Nor is a result that is no error and says the word, an `interrupted` that is no `true` (the UR5e server's
	// "safety_stop"), or a program that was not cancelled: such a call ran, and failed or not as its result says.
	for (const o of [
		{ said: "interrupted", ms: 40 },
		{ ms: 40, details: { result: { error: "x", interrupted: "safety_stop" } } },
		{ ms: 40, details: { status: "error", run: { status: "error", cancelled: false } } },
	] as Outcome[])
		assert.deepEqual(
			sentAndSkipped(
				sessionWith([
					{ content: [call("move", {})], outcomes: [o], ms: 900 },
					{ content: [call("move", {})], outcomes: [{ ms: 30 }], ms: 900 },
				]),
			)[0],
			[["move"], []],
			JSON.stringify(o),
		);
	// An abort's text comes before what else the details say: units' act that ran no unit because it was cut.
	assert.deepEqual(
		loadRecording(
			sessionWith([
				{
					content: [call("act", {})],
					outcomes: [{ ms: 40, details: { ran: 0, error: "tool operation interrupted" } }],
					ms: 900,
				},
			]),
		).turns[0].blocked,
		[{ name: "act", reason: "an abort cut it while it ran: tool operation interrupted", unfinished: true }],
	);
	// The stop names its call alone: the turn's other calls without a result are noted as skipped, a look-only one
	// before it too; and a look-only call after a cut one at the recording's end is sent.
	const noted = sessionWith([
		{
			content: [call("view_points", {}), call("move", { xyz: [1, 0, 0] }), call("move", { xyz: [2, 0, 0] })],
			outcomes: [{ none: true }, { none: true }, { none: true }],
		},
		{ content: [call("move", { xyz: [3, 0, 0] })] },
	]);
	const n = fakePi({ replay: noted }, {});
	try {
		await n.emit("session_start");
		assert.deepEqual(
			text(await n.turn())
				.split("\n")
				.slice(1),
			[
				`replay: skipped view_points (${NO_RESULT})`,
				`replay: skipped move (${NO_RESULT})`,
				stoppedAt("move", NO_RESULT, 0, 2),
			],
		);
	} finally {
		n.restore();
	}
	const looks = sessionWith([
		{
			content: [call("move", { xyz: [1, 0, 0] }), call("view_points", {})],
			outcomes: [{ error: "interrupted", ms: 40 }, { ms: 3 }],
			ms: 900,
		},
	]);
	const k = fakePi({ replay: looks }, {});
	try {
		await k.emit("session_start");
		const t1 = await k.turn();
		assert.deepEqual(
			calls(t1).map((c: any) => c.name),
			["view_points"],
		);
		assert.ok(text(t1).includes("replay: skipped move (an abort cut it while it ran: interrupted)"), text(t1));
		assert.equal(process.exitCode ?? 0, 0);
	} finally {
		k.restore();
	}
	// The turn's first call is the cut one: nothing of the turn is sent, and the replay stops at once.
	const first = sessionWith([
		{ content: [call("view", {})], outcomes: [{ ms: 3 }], ms: 900 },
		{ content: [call("move", { xyz: [2, 0, 0] })], outcomes: [{ error: "interrupted", ms: 40 }], ms: 900 },
		{ content: [call("finish", { status: "success" })], outcomes: [{ ms: 1 }] },
	]);
	const p = fakePi({ replay: first }, {});
	try {
		await p.emit("session_start");
		const t1 = await p.turn();
		const b1 = await runBatch(p, t1);
		const t2 = await p.turn([t1, ...b1.results]);
		assert.equal(calls(t2).length, 0);
		assert.equal(text(t2), stoppedAt("move", "an abort cut it while it ran: interrupted", 1, 3));
		assert.equal(process.exitCode, 1);
	} finally {
		p.restore();
	}
});

test("an operator request an abort cancelled: the verdict is not sent and the replay goes on, the scene reset is a cut call", async () => {
	const CANCELLED = "operator request cancelled";
	// With pi's times and without: the tool raised the text itself, so both read it.
	for (const ms of [40, undefined]) {
		const o: Outcome = ms ? { error: CANCELLED, ms } : { error: CANCELLED };
		const after = ms ? { ms: 30 } : {};
		const verdict = sessionWith([
			{ content: [call("request_operator_verdict", {})], outcomes: [o], ...(ms ? { ms: 900 } : {}) },
			{ content: [call("move", { xyz: [1, 0, 0] })], outcomes: [after] },
		]);
		const v = loadRecording(verdict);
		assert.deepEqual(v.turns[0].calls, []);
		assert.deepEqual(v.turns[0].blocked, [{ name: "request_operator_verdict", reason: CANCELLED }]);
		assert.equal(v.turns[0].cut, undefined);
		assert.deepEqual(sentAndSkipped(verdict)[1], [["move"], []]);

		const reason = `an abort ended its wait for the operator, who may have changed the scene: ${CANCELLED}`;
		const reset = sessionWith([
			{ content: [call("request_scene_reset", { reason: "again" })], outcomes: [o], ...(ms ? { ms: 900 } : {}) },
			{ content: [call("move", { xyz: [1, 0, 0] })], outcomes: [after] },
		]);
		const r = loadRecording(reset);
		assert.deepEqual(r.turns[0].calls, []);
		assert.deepEqual(r.turns[0].blocked, [{ name: "request_scene_reset", reason, unfinished: true }]);
		assert.deepEqual(r.turns[0].cut, { at: 0, name: "request_scene_reset", reason });
		const p = fakePi({ replay: reset }, {});
		try {
			await p.emit("session_start");
			const t1 = await p.turn();
			assert.equal(calls(t1).length, 0);
			assert.equal(text(t1).split("\n").at(-1), stoppedAt("request_scene_reset", reason, 0, 2));
			assert.equal(process.exitCode, 1);
		} finally {
			p.restore();
		}
	}
	// The text alone, and as an error: other text around it, or a result that is no error, is a call that ran.
	for (const o of [
		{ error: "operator request cancelled by x", ms: 40 },
		{ error: "the operator request cancelled", ms: 40 },
		{ said: CANCELLED, ms: 40 },
	] as Outcome[])
		for (const tool of ["request_operator_verdict", "request_scene_reset"])
			assert.deepEqual(
				sentAndSkipped(
					sessionWith([
						{ content: [call(tool, {})], outcomes: [o], ms: 900 },
						{ content: [call("move", {})], outcomes: [{ ms: 30 }], ms: 900 },
					]),
				)[0],
				[[tool], []],
				`${tool} ${JSON.stringify(o)}`,
			);
	// Exploration's reset asks the operator too: cut the same way. White space around the text is not part of it.
	for (const error of [CANCELLED, ` ${CANCELLED}\n`])
		assert.deepEqual(
			loadRecording(
				sessionWith([
					{ content: [call("reset", {})], outcomes: [{ error, ms: 40 }], ms: 900 },
					{ content: [call("move", {})], outcomes: [{ ms: 30 }], ms: 900 },
				]),
			).turns[0].cut,
			{
				at: 0,
				name: "reset",
				reason: `an abort ended its wait for the operator, who may have changed the scene: ${CANCELLED}`,
			},
		);
});

test("a scene reset whose wait an abort ended is no stop when the next recorded motion is a scene reset that ran", async () => {
	const cancelled: Outcome = { error: "operator request cancelled", ms: 40 };
	const reset = (o: Outcome, tool = "request_scene_reset") => ({
		content: [call(tool, { reason: "again" })],
		outcomes: [o],
		ms: 900,
	});
	const move = { content: [call("move", { xyz: [1, 0, 0] })], outcomes: [{ ms: 30 }], ms: 900 };
	const look = { content: [call("view_points", {})], outcomes: [{ ms: 3 }], ms: 900 };
	const cuts = (turns: Parameters<typeof sessionWith>[0]) =>
		loadRecording(sessionWith(turns)).turns.map((t) => !!t.cut);
	// The retry ran: no stop. A look between them changes nothing; either reset tool restores.
	assert.deepEqual(cuts([reset(cancelled), reset({ ms: 30 }), move]), [false, false, false]);
	assert.deepEqual(cuts([reset(cancelled), look, reset({ ms: 30 }, "reset"), move]), [false, false, false, false]);
	// Motion first, a retry that failed, one with an unknown outcome, one cancelled again, or no retry: the stop stays.
	assert.deepEqual(cuts([reset(cancelled), move, reset({ ms: 30 })]), [true, false, false]);
	assert.deepEqual(cuts([reset(cancelled), reset({ error: "robot reset failed", ms: 30 }), move]), [
		true,
		false,
		false,
	]);
	assert.deepEqual(cuts([reset(cancelled), reset({ error: "env.reset timed out", ms: 30 }), move]), [
		true,
		false,
		false,
	]);
	assert.deepEqual(cuts([reset(cancelled), reset(cancelled), move]), [true, true, false]);
	assert.deepEqual(cuts([reset(cancelled), look]), [true, false]);
	// Twice cancelled, then one that ran: neither is a stop.
	assert.deepEqual(cuts([reset(cancelled), reset(cancelled), reset({ ms: 30 }), move]), [false, false, false, false]);
	// Another cut call before the retry keeps the stop.
	assert.deepEqual(
		cuts([
			reset(cancelled),
			{ content: [call("move", {})], outcomes: [{ error: "interrupted", ms: 40 }], ms: 900 },
			reset({ ms: 30 }),
		]),
		[true, true, false],
	);
	// The replay skips the cancelled reset with its note, sends the retry and goes on to the motion.
	const dir = sessionWith([reset(cancelled), reset({ ms: 30 }), move]);
	const p = fakePi({ replay: dir }, {});
	try {
		await p.emit("session_start");
		const t1 = await p.turn();
		assert.deepEqual(
			calls(t1).map((c: any) => c.name),
			["request_scene_reset"],
		);
		assert.ok(
			text(t1).includes("replay: skipped request_scene_reset (an abort ended its wait for the operator"),
			text(t1),
		);
		const b1 = await runBatch(p, t1);
		const t2 = await p.turn([t1, ...b1.results]);
		assert.deepEqual(
			calls(t2).map((c: any) => c.name),
			["move"],
		);
		assert.equal(process.exitCode ?? 0, 0);
	} finally {
		p.restore();
	}
});

test("pi's own record comes before an abort's text; a look-only call an abort cut is skipped; a call before the stop that diverges, or a run that ends there, ends the replay short", async () => {
	// In a recording with pi's times a result without one never entered its tool, whatever its text says.
	const untimed = sessionWith([
		{ content: [call("view", {})], outcomes: [{ ms: 3 }], ms: 900 },
		{ content: [call("move", {})], outcomes: [{ error: "tool operation interrupted" }], ms: 900 },
		{ content: [call("move", { xyz: [3, 0, 0] })], outcomes: [{ ms: 30 }], ms: 900 },
	]);
	assert.deepEqual(loadRecording(untimed).turns[1], {
		text: "",
		thinking: "",
		calls: [],
		blocked: [{ name: "move", reason: "tool operation interrupted" }],
	});
	// A look-only call moved nothing however far it ran: it is skipped and the replay goes on.
	const looked = sessionWith([
		{ content: [call("view_points", {})], outcomes: [{ error: "env.render: aborted", ms: 40 }], ms: 900 },
		{ content: [call("move", { xyz: [3, 0, 0] })], outcomes: [{ ms: 30 }], ms: 900 },
	]);
	assert.deepEqual(loadRecording(looked).turns[0], {
		text: "",
		thinking: "",
		calls: [],
		blocked: [{ name: "view_points", reason: "an abort cut it while it ran: env.render: aborted", unfinished: true }],
	});
	const l = fakePi({ replay: looked }, {});
	try {
		await l.emit("session_start");
		const t1 = await l.turn();
		assert.deepEqual(
			calls(t1).map((c: any) => c.name),
			["move"],
		);
		assert.ok(
			text(t1).includes("replay: skipped view_points (an abort cut it while it ran: env.render: aborted)"),
			text(t1),
		);
	} finally {
		l.restore();
	}
	const dir = sessionWith([
		{
			content: [call("grip", { v: 1 }), call("move", { xyz: [2, 0, 0] })],
			outcomes: [
				{ error: "gripper jammed", ms: 30 },
				{ error: "interrupted", ms: 40 },
			],
			ms: 900,
		},
		{ content: [call("move", { xyz: [3, 0, 0] })], outcomes: [{ ms: 30 }], ms: 900 },
	]);
	// A call before the stop that fails as recorded: its note does not say the replay goes on.
	const same = fakePi({ replay: dir }, {});
	try {
		await same.emit("session_start");
		const t1 = await same.turn();
		const b1 = await runBatch(same, t1, { grip: "gripper jammed" });
		const t2 = await same.turn([t1, ...b1.results]);
		assert.deepEqual(text(t2).split("\n"), [
			"replay: grip failed, as in the recording: gripper jammed",
			stoppedAt("move", "an abort cut it while it ran: interrupted", 0, 2),
		]);
	} finally {
		same.restore();
	}
	// One that diverges: the replay stops for that, as anywhere.
	const other = fakePi({ replay: dir }, {});
	try {
		await other.emit("session_start");
		const t1 = await other.turn();
		const b1 = await runBatch(other, t1);
		const t2 = await other.turn([t1, ...b1.results]);
		assert.match(text(t2), /^replay: grip succeeded; it failed in the recording \(gripper jammed\)$/m);
		assert.match(text(t2), /^Replay stopped: a call's outcome diverged from the recording's; /m);
		assert.doesNotMatch(text(t2), /Replay stopped at the recording's/);
		assert.equal(process.exitCode, 1);
	} finally {
		other.restore();
	}
	// A new session begins between the calls before the stop and the stop: it starts at the recording's first call.
	const anew = fakePi({ replay: dir }, {});
	try {
		await anew.emit("session_start");
		await runBatch(anew, await anew.turn(), { grip: "gripper jammed" });
		anew.session.id = "session-2";
		await anew.emit("session_start");
		const t1 = await anew.turn();
		assert.deepEqual(
			calls(t1).map((c: any) => c.name),
			["grip"],
		);
	} finally {
		anew.restore();
	}
	// The run ends after the calls before the stop (pi ends it; the model is not asked again): the replay ended
	// short, although no recorded turn is left, and says why on stderr.
	const last = sessionWith([
		{
			content: [call("grip", { v: 1 }), call("move", { xyz: [2, 0, 0] }), call("finish", { status: "success" })],
			outcomes: [{ ms: 30 }, { error: "interrupted", ms: 40 }, { ms: 1 }],
			ms: 900,
		},
	]);
	const ended = fakePi({ replay: last }, {});
	try {
		await ended.emit("session_start");
		const t1 = await ended.turn();
		assert.deepEqual(
			calls(t1).map((c: any) => c.name),
			["grip"],
		);
		await runBatch(ended, t1);
		assert.equal(process.exitCode ?? 0, 0);
		await ended.emit("agent_end");
		assert.equal(process.exitCode, 1);
		assert.deepEqual(ended.stderr.slice(-1), [
			`[replay] ${stoppedAt("move", "an abort cut it while it ran: interrupted", 0, 1)}`,
		]);
	} finally {
		ended.restore();
	}
});

test("a line of the recording that does not parse is left out, as pi leaves it out; a file with no line that parses, or one whose entries no longer join, is refused", async () => {
	const dir = sessionWith([
		{ content: [call("move", { xyz: [1, 0, 0] })] },
		{ content: [call("move", { xyz: [2, 0, 0] })] },
	]);
	const file = join(dir, "2026-01-01T00-00-00-000Z_s.jsonl");
	const lines = readFileSync(file, "utf8").trimEnd().split("\n");
	// A run killed while pi appended the second move's result: the file's last line is cut.
	writeFileSync(file, `${lines.slice(0, -1).join("\n")}\n${lines.at(-1)?.slice(0, 50)}`);
	const killed = loadRecording(dir);
	assert.equal(killed.unread, 1);
	assert.deepEqual(
		killed.turns.map((t) => [t.calls.length, t.blocked]),
		[
			[1, []],
			[0, [{ name: "move", reason: NO_RESULT, unfinished: true }]],
		],
	);
	const p = fakePi({ replay: dir }, {});
	try {
		await p.emit("session_start");
		const t1 = await p.turn();
		assert.match(
			text(t1),
			/^replay: 1 line of the recording does not parse \(a run killed while pi wrote an entry leaves one\) and is left out, as pi leaves them out$/m,
		);
		assert.equal(calls(t1).length, 1);
	} finally {
		p.restore();
	}
	// pi closes the cut line when the session is opened again and writes on after it: the cut line is in the middle,
	// and the call whose result it held has none. Recorded motion follows it: the replay stops there.
	const more = [
		{ type: "message", id: "u2", parentId: "y1", message: { role: "user", content: "Go on." } },
		assistant("z", "u2", [call("move", { xyz: [3, 0, 0] })]),
	];
	const z = more[1] as ReturnType<typeof assistant>;
	const zr = {
		type: "message",
		id: "zr",
		parentId: "z",
		message: {
			role: "toolResult",
			toolCallId: (z.message.content[0] as { id: string }).id,
			toolName: "move",
			content: [{ type: "text", text: "{}" }],
			isError: false,
		},
	};
	writeFileSync(
		file,
		`${lines.slice(0, -1).join("\n")}\n${lines.at(-1)?.slice(0, 50)}\n${[...more, zr].map((l) => JSON.stringify(l)).join("\n")}\n`,
	);
	const resumed = loadRecording(dir);
	assert.equal(resumed.unread, 1);
	assert.deepEqual(
		resumed.turns.map((t) => [t.calls.length, t.cut?.at]),
		[
			[1, undefined],
			[0, 0],
			[1, undefined],
		],
	);
	// Two lines: the note's plural.
	writeFileSync(file, `${lines.slice(0, -1).join("\n")}\n{"type":"mess\n[1,\n`);
	const two = fakePi({ replay: dir }, {});
	try {
		await two.emit("session_start");
		assert.match(text(await two.turn()), /^replay: 2 lines of the recording do not parse .* and are left out, /m);
	} finally {
		two.restore();
	}
	// No line parses: not an empty recording.
	writeFileSync(file, '{"type":"session","version":3,"id":"s"');
	assert.throws(() => loadRecording(file), SyntaxError);
	// Nor is the session's first line alone, with the cut one after it.
	writeFileSync(file, `${lines[0]}\n{"type":"message","id":"u","par`);
	assert.throws(() => loadRecording(file), SyntaxError);
	// A file damaged otherwise: a line in the middle of the branch is gone, and the entries after it hang.
	writeFileSync(
		file,
		`${lines.slice(0, 2).join("\n")}\n{"type":"message","id":"y0_r0","par\n${lines.slice(4).join("\n")}\n`,
	);
	assert.throws(
		() => loadRecording(dir),
		/1 of its lines do not parse, and the entry before y1 \(y0_r0\) is not in the file/,
	);
	const bad = fakePi({ replay: dir }, {});
	try {
		await bad.emit("session_start");
		const t1 = await bad.turn();
		assert.match(text(t1), /^cannot read --replay .*: 1 of its lines do not parse, and the entry before y1 /);
		assert.equal(process.exitCode, 1);
	} finally {
		bad.restore();
	}
});

test("a session that branches (pi's /tree) with a call off the replayed branch that ran, or may have, is refused; one whose other branches moved nothing is replayed", async () => {
	/** A session whose first reply `side` (with `results` after it) was abandoned for the branch [move 6][finish]. */
	const branched = (side: unknown[], results: (c: { id: string; name: string }) => unknown[], ms?: number) => {
		const dir = folder();
		const dead = assistant("dead", "u", side);
		const live = turnWithResults("a", "u", [call("move", { xyz: [6, 0, 0] })]);
		const done = turnWithResults("b", live.leaf, [call("finish", { status: "success" })]);
		// pi's times on the branch's replies and results.
		if (ms !== undefined)
			for (const e of [...live.entries, ...done.entries]) Object.assign(e.message, { durationMs: ms });
		const lines = [
			{ type: "session", version: 3, id: "s", cwd: dir },
			{ type: "message", id: "u", parentId: null, message: { role: "user", content: "Solve." } },
			dead,
			...(side as { id: string; name: string }[]).flatMap(results),
			...live.entries,
			...done.entries,
		];
		writeFileSync(
			join(dir, "2026-01-01T00-00-00-000Z_s.jsonl"),
			`${lines.map((l) => JSON.stringify(l)).join("\n")}\n`,
		);
		return dir;
	};
	let n = 0;
	const result = (c: { id: string; name: string }, more: Record<string, unknown> = {}, parentId = "dead") => ({
		type: "message",
		id: `dr${n++}`,
		parentId,
		message: {
			role: "toolResult",
			toolCallId: c.id,
			toolName: c.name,
			content: [{ type: "text", text: "{}" }],
			isError: false,
			...more,
		},
	});
	const REFUSED =
		/the session branches \(pi's \/tree\), and 1 call off the branch ending at its last entry ran, or may have \(the first: move\): the robot went where this branch's calls do not start from, and a replay follows one branch$/;
	// The abandoned move ran: its result is there (with pi's time, and in a recording without times).
	assert.throws(
		() => loadRecording(branched([call("move", { xyz: [9, 0, 0] })], (c) => [result(c, { durationMs: 30 })], 900)),
		REFUSED,
	);
	assert.throws(() => loadRecording(branched([call("move", { xyz: [9, 0, 0] })], (c) => [result(c)])), REFUSED);
	// It has no result: the run ended while it ran, or before it.
	assert.throws(() => loadRecording(branched([call("move", { xyz: [9, 0, 0] })], () => [])), REFUSED);
	// An abort cut it.
	assert.throws(
		() =>
			loadRecording(
				branched(
					[call("move", { xyz: [9, 0, 0] })],
					(c) => [result(c, { durationMs: 30, isError: true, content: [{ type: "text", text: "interrupted" }] })],
					900,
				),
			),
		REFUSED,
	);
	// Two of them, and one that failed while it ran.
	assert.throws(
		() =>
			loadRecording(
				branched([call("grip", { v: 1 }), call("move", { xyz: [9, 0, 0] })], (c) => [
					result(c, c.name === "grip" ? { isError: true, content: [{ type: "text", text: "jammed" }] } : {}),
				]),
			),
		/and 2 calls off the branch ending at its last entry ran, or may have \(the first: grip\)/,
	);
	// Replayed: the abandoned call never ran (pi answered it itself; a listed refusal; a reply that did not end
	// normally), looked only, or wrote a file.
	const fine = [
		branched([call("move", { xyz: [9, 0, 0] })], (c) => [result(c, { isError: true })], 900),
		branched([call("move", { xyz: [9, 0, 0] })], (c) => [
			result(c, { isError: true, content: [{ type: "text", text: "The episode is finished." }] }),
		]),
		branched([call("read", { path: "notes.md" }), call("view_points", {}), call("bash", { command: "ls" })], (c) =>
			c.name === "read" ? [] : [result(c)],
		),
	];
	for (const dir of fine)
		assert.deepEqual(
			loadRecording(dir).turns.map((t) => t.calls.map((c) => c.name)),
			[["move"], ["finish"]],
		);
	// An abandoned reply that did not end normally ran none of its calls.
	const aborted = folder();
	const live = turnWithResults("a", "u", [call("move", { xyz: [6, 0, 0] })]);
	writeFileSync(
		join(aborted, "2026-01-01T00-00-00-000Z_s.jsonl"),
		`${[
			{ type: "session", version: 3, id: "s", cwd: aborted },
			{ type: "message", id: "u", parentId: null, message: { role: "user", content: "Solve." } },
			assistant("dead", "u", [call("move", { xyz: [9, 0, 0] })], "aborted"),
			...live.entries,
		]
			.map((l) => JSON.stringify(l))
			.join("\n")}\n`,
	);
	assert.deepEqual(sentAndSkipped(aborted), [[["move"], []]]);
	// A reply on the branch with a look-only result off it and a move without a result: the move is the branch's
	// own unfinished call, not one that ran off it.
	const mixed = folder();
	const [looked, unmoved] = [call("read", { path: "notes.md" }), call("move", { xyz: [4, 0, 0] })];
	writeFileSync(
		join(mixed, "2026-01-01T00-00-00-000Z_s.jsonl"),
		`${[
			{ type: "session", version: 3, id: "s", cwd: mixed },
			{ type: "message", id: "u", parentId: null, message: { role: "user", content: "Solve." } },
			assistant("a", "u", [looked, unmoved]),
			result(looked, {}, "a"),
			{ type: "message", id: "u2", parentId: "a", message: { role: "user", content: "Go on." } },
		]
			.map((l) => JSON.stringify(l))
			.join("\n")}\n`,
	);
	assert.deepEqual(sentAndSkipped(mixed), [[[], ["read", "move"]]]);
	// The tree was left between a reply and its result: the result off the branch says the reply's call ran.
	const dir = folder();
	const moved = call("move", { xyz: [4, 0, 0] });
	const lines = [
		{ type: "session", version: 3, id: "s", cwd: dir },
		{ type: "message", id: "u", parentId: null, message: { role: "user", content: "Solve." } },
		assistant("a", "u", [moved]),
		{ type: "custom", id: "c", parentId: "a", customType: "approval", data: { decision: "approve" } },
		result(moved, {}, "c"),
		{ type: "message", id: "u2", parentId: "a", message: { role: "user", content: "Go on." } },
	];
	writeFileSync(join(dir, "2026-01-01T00-00-00-000Z_s.jsonl"), `${lines.map((l) => JSON.stringify(l)).join("\n")}\n`);
	assert.throws(() => loadRecording(dir), REFUSED);
	// A replay of a refused recording has nothing to replay: it says why, and ends short.
	const p = fakePi({ replay: dir }, {});
	try {
		await p.emit("session_start");
		const t1 = await p.turn();
		assert.match(text(t1), /^cannot read --replay .*: the session branches \(pi's \/tree\), and 1 call /);
		assert.equal(calls(t1).length, 0);
		assert.equal(process.exitCode, 1);
	} finally {
		p.restore();
	}
});

test("a finish that never ran after the units verifier's lift is sent again and refused again; the replay stops there when this run lifted nothing, or its verifier had no model of its own", async () => {
	const NOT_COMPLETE =
		"finish refused: the verifier judged the task NOT complete (the cube is beside the bowl). Replan and continue.";
	/** A units_verify entry as the verifier writes one after its retreat lifted the arm. */
	const LIFTED = {
		status: "success",
		replans: 0,
		retreat: [{ arm: "arm", ran: "MV_UP x5" }],
		cameras: 1,
		refused: true,
	};
	const done = call("finish", { status: "success", summary: "done" });
	/** A timed recording [move] [finishes, each refused with `refusals[i]` after entry `checks[i]`] [move] [finish]. */
	const verified = (checks: (object | undefined)[], refusals: string[], claim: object = done, ends = true) => {
		const dir = folder();
		const lines: any[] = [
			{ type: "session", version: 3, id: "s", cwd: dir },
			{ type: "message", id: "u", parentId: null, message: { role: "user", content: "Solve." } },
		];
		let leaf = "u";
		const add = (entry: object) => {
			const id = `e${lines.length}`;
			lines.push({ id, parentId: leaf, ...entry });
			leaf = id;
		};
		const reply = (content: any[]) => {
			const a = assistant(`r${lines.length}`, leaf, content);
			Object.assign(a.message, { durationMs: 900 });
			lines.push(a);
			leaf = a.id;
		};
		const result = (c: { id: string; name: string }, error?: string) =>
			add({
				type: "message",
				message: {
					role: "toolResult",
					toolCallId: c.id,
					toolName: c.name,
					content: [{ type: "text", text: error ?? "{}" }],
					isError: error !== undefined,
					...(error === undefined ? { durationMs: 30 } : {}),
				},
			});
		const first = call("move", { xyz: [1, 0, 0] });
		reply([first]);
		result(first);
		const finishes = refusals.map(() => ({ ...(claim as { id: string; name: string }), id: `f${Math.random()}` }));
		reply(finishes);
		finishes.forEach((f, i) => {
			if (checks[i]) add({ type: "custom", customType: "units_verify", data: checks[i] });
			result(f, refusals[i]);
		});
		const second = call("move", { xyz: [2, 0, 0] });
		reply([second]);
		result(second);
		const last = call("finish", { status: "success", summary: "done" });
		if (ends) {
			reply([last]);
			result(last);
		}
		writeFileSync(
			join(dir, "2026-01-01T00-00-00-000Z_s.jsonl"),
			`${lines.map((l) => JSON.stringify(l)).join("\n")}\n`,
		);
		return dir;
	};
	const dir = verified([LIFTED], [NOT_COMPLETE]);
	const rec = loadRecording(dir);
	assert.deepEqual(rec.turns[1].calls, [
		{ name: "finish", arguments: { status: "success", summary: "done" }, error: NOT_COMPLETE, lifted: ["arm"] },
	]);
	assert.deepEqual(rec.turns[1].blocked, []);
	assert.equal(rec.finished, true);
	// A recording whose only finish is such a one has no finish.
	assert.equal(loadRecording(verified([LIFTED], [NOT_COMPLETE], done, false)).finished, false);
	// A finish without a status makes the success claim too; the arms are those whose lift ran, sorted.
	assert.deepEqual(
		loadRecording(
			verified(
				[
					{
						...LIFTED,
						retreat: [
							{ arm: "right", ran: "MV_UP x5" },
							{ arm: "mid", refused: "gate" },
							{ arm: "left", ran: "MV_UP x5" },
						],
					},
				],
				[NOT_COMPLETE],
				call("finish", { summary: "done" }),
			),
		).turns[1].calls.map((c) => c.lifted),
		[["left", "right"]],
	);
	// Whoever refused it after the lift: a later hook's refusal (the verifier let it through), a replay's own.
	const LATER = "finish refused: the exploration guard holds the episode open.";
	for (const [check, refusal] of [
		[{ ...LIFTED, refused: false }, LATER],
		[{ ...LIFTED, refused: false }, `replay refused this call, as the recording's did not run (${NOT_COMPLETE})`],
	] as const)
		assert.deepEqual(
			loadRecording(verified([check], [refusal])).turns[1].calls.map((c) => c.lifted),
			[["arm"]],
			refusal,
		);
	// No lift that ran: a hold refusal, a retreat that lifted nothing (a closed gripper) or whose lift was refused, no
	// entry at all (the verifier off; the refusal another hook's). The finish moved nothing: skipped, as any call
	// that never ran.
	const HOLD = "finish refused: the gripper is still closed on the object.";
	for (const [check, refusal] of [
		[{ status: "success", replans: 0, holding: ["arm"], refused: "holding" }, HOLD],
		[
			{ ...LIFTED, retreat: [{ arm: "arm", skipped: "gripper closed: a held object stays where it is" }] },
			NOT_COMPLETE,
		],
		[{ ...LIFTED, retreat: [{ arm: "arm", refused: "the operator's gate" }] }, NOT_COMPLETE],
		[{ ...LIFTED, retreat: [] }, NOT_COMPLETE],
		[{ ...LIFTED, retreat: "MV_UP" }, NOT_COMPLETE],
		[undefined, LATER],
	] as const) {
		const turns = loadRecording(verified([check], [refusal])).turns;
		assert.deepEqual(turns[1].calls, [], JSON.stringify(check));
		assert.deepEqual(turns[1].blocked, [{ name: "finish", reason: refusal }], JSON.stringify(check));
	}
	// A finish's entry is the one written right before its result. Of two refused finishes of one reply, the first
	// held (no lift) and the second lifted, the second is the one to send; so it is when the first was refused
	// before the verifier saw it and has no entry.
	const two = loadRecording(
		verified([{ status: "success", replans: 0, holding: ["arm"], refused: "holding" }, LIFTED], [HOLD, NOT_COMPLETE]),
	).turns[1];
	assert.deepEqual(two.blocked, [{ name: "finish", reason: HOLD }]);
	assert.deepEqual(
		two.calls.map((c) => [c.error, c.lifted]),
		[[NOT_COMPLETE, ["arm"]]],
	);
	const STRAY = 'finish has no argument "extra"; it takes status, summary.';
	const unseen = loadRecording(verified([undefined, LIFTED], [STRAY, NOT_COMPLETE])).turns[1];
	assert.deepEqual(unseen.blocked, [{ name: "finish", reason: STRAY }]);
	assert.deepEqual(
		unseen.calls.map((c) => [c.error, c.lifted]),
		[[NOT_COMPLETE, ["arm"]]],
	);
	// And an entry is no later finish's: the last finish here ran, and has none.
	assert.equal(loadRecording(verified([LIFTED], [NOT_COMPLETE])).turns[3].calls[0].lifted, undefined);
	// Off the replayed branch such a finish moved the robot too: the session is refused.
	const forked = folder();
	const [dead, live] = [call("finish", { status: "success", summary: "done" }), call("move", { xyz: [1, 0, 0] })];
	writeFileSync(
		join(forked, "2026-01-01T00-00-00-000Z_s.jsonl"),
		`${[
			{ type: "session", version: 3, id: "s", cwd: forked },
			{ type: "message", id: "u", parentId: null, message: { role: "user", content: "Solve." } },
			assistant("d", "u", [dead]),
			{ type: "custom", id: "v", parentId: "d", customType: "units_verify", data: LIFTED },
			{ type: "custom", id: "st", parentId: "v", customType: "units_state", data: {} },
			{
				type: "message",
				id: "dr",
				parentId: "st",
				message: {
					role: "toolResult",
					toolCallId: dead.id,
					toolName: "finish",
					content: [{ type: "text", text: NOT_COMPLETE }],
					isError: true,
				},
			},
			...turnWithResults("a", "u", [live]).entries,
		]
			.map((l) => JSON.stringify(l))
			.join("\n")}\n`,
	);
	assert.throws(
		() => loadRecording(forked),
		/1 call off the branch ending at its last entry ran, or may have \(the first: finish\)/,
	);
	/** Replay `dir`; at the recorded refused finish the robot's hook does `robot` (the verifier), then the replay's. */
	const replayed = async (robot: (p: ReturnType<typeof fakePi>) => { block: true; reason: string } | undefined) => {
		let p: ReturnType<typeof fakePi>;
		let finishes = 0;
		const gate: Handler = (event: any) => (event.toolName === "finish" && finishes++ === 0 ? robot(p) : undefined);
		p = fakePi({ replay: dir }, {}, gate);
		try {
			await p.emit("session_start");
			const said: string[] = [];
			const sent: string[] = [];
			const messages: unknown[] = [];
			for (let i = 0; i < 6; i++) {
				const t = await p.turn(messages);
				said.push(...text(t).split("\n"));
				if (!calls(t).length) break;
				const b = await runBatch(p, t);
				sent.push(...b.sent);
				messages.push(t, ...b.results);
			}
			return {
				said,
				sent,
				results: messages.filter((m: any) => m.role === "toolResult") as any[],
				code: process.exitCode,
			};
		} finally {
			p.restore();
		}
	};
	const lift = (p: ReturnType<typeof fakePi>) =>
		p.branch.push({ type: "custom", customType: "units_verify", data: LIFTED });
	// This run's verifier lifts and refuses, as recorded: the replay goes on to the recording's end.
	const same = await replayed((p) => {
		lift(p);
		return { block: true, reason: NOT_COMPLETE };
	});
	assert.deepEqual(same.sent, ["move", "move", "finish"]);
	assert.ok(
		same.said.includes(`replay: finish failed, as in the recording: ${NOT_COMPLETE}; continuing`),
		same.said.join("\n"),
	);
	assert.equal(same.said.at(-1), "Replay complete: all recorded turns were replayed.");
	assert.equal(same.code ?? 0, 0);
	// It lifts and lets the finish through: the replay refuses it itself, and goes on.
	const through = await replayed((p) => {
		lift(p);
		return undefined;
	});
	assert.deepEqual(through.sent, ["move", "move", "finish"]);
	assert.equal(
		through.results[1].content[0].text,
		`replay refused this call, as the recording's did not run (${NOT_COMPLETE})`,
	);
	assert.equal(through.said.at(-1), "Replay complete: all recorded turns were replayed.");
	// No lift in this run (the verifier is off; one that refused without lifting; a lift of an earlier call only):
	// the replay stops at that finish.
	const UNLIFTED =
		"replay: finish was refused as in the recording, but before it this run's units verifier lifted no gripper where the recording's lifted the arm gripper (the verifier is off, its lift did not run, or the finish was refused before the verifier saw it: replay with the units verifier on as the recorded run had it, and the replay loaded after the robot)";
	const STOPPED =
		"Replay stopped: a call's outcome diverged from the recording's; no further recorded motion is sent (2 of 4 turns replayed).";
	for (const robot of [
		() => undefined,
		() => ({ block: true as const, reason: NOT_COMPLETE }),
		(p: ReturnType<typeof fakePi>) => {
			p.branch.push({
				type: "custom",
				customType: "units_verify",
				data: { ...LIFTED, retreat: [{ skipped: "closed" }] },
			});
			return { block: true as const, reason: NOT_COMPLETE };
		},
	]) {
		const off = await replayed(robot);
		assert.deepEqual(off.sent, ["move"]);
		assert.deepEqual(off.said.slice(-2), [UNLIFTED, STOPPED]);
		assert.equal(off.code, 1);
	}
	let p: ReturnType<typeof fakePi>;
	let seen = 0;
	p = fakePi({ replay: dir }, {}, (event: any) =>
		event.toolName === "finish" && seen++ === 0 ? { block: true, reason: NOT_COMPLETE } : undefined,
	);
	try {
		// A lift this session's verifier made before the call started is not this call's.
		p.branch.push({ type: "custom", customType: "units_verify", data: LIFTED });
		await p.emit("session_start");
		const t1 = await p.turn();
		const b1 = await runBatch(p, t1);
		const t2 = await p.turn([t1, ...b1.results]);
		const b2 = await runBatch(p, t2);
		const t3 = await p.turn([t1, ...b1.results, t2, ...b2.results]);
		assert.deepEqual(text(t3).split("\n"), [UNLIFTED, STOPPED]);
	} finally {
		p.restore();
	}
	// The verifier lifted, and had no model of its own: it asked the replay's, which answers no such request.
	const asked = `finish refused: the verifier is unavailable (${NOT_A_TURN}), so the task could not be checked. Call \`finish\` again to retry the check.`;
	const unnamed = await replayed((p) => {
		lift(p);
		return { block: true, reason: asked };
	});
	assert.deepEqual(unnamed.sent, ["move"]);
	assert.deepEqual(unnamed.said.slice(-2), [
		"replay: finish was refused as in the recording, but the units verifier had no model of its own to judge it (name one: --aux-model, or the deployment's aux.verify)",
		STOPPED,
	]);
	assert.equal(unnamed.code, 1);
});

test("a replayed finish after the verifier's lift: the arms lifted are the recording's, and the replay's own refusal is not read for what it quotes", async () => {
	const NOT_COMPLETE =
		"finish refused: the verifier judged the task NOT complete (beside the bowl). Replan and continue.";
	const asked = `finish refused: the verifier is unavailable (${NOT_A_TURN}), so the task could not be checked.`;
	const both = [
		{ arm: "left", ran: "MV_UP x5" },
		{ arm: "right", ran: "MV_UP x5" },
	];
	/** A recording [finish refused with \`refusal\` after a lift of both arms] [move], and its replay against \`robot\`. */
	const run = async (
		refusal: string,
		robot: (p: ReturnType<typeof fakePi>) => { block: true; reason: string } | undefined,
	) => {
		const dir = folder();
		const f = call("finish", { status: "success", summary: "done" });
		const lines = [
			{ type: "session", version: 3, id: "s", cwd: dir },
			{ type: "message", id: "u", parentId: null, message: { role: "user", content: "Solve." } },
			assistant("a", "u", [f]),
			{
				type: "custom",
				id: "v",
				parentId: "a",
				customType: "units_verify",
				data: { status: "success", retreat: both },
			},
			{
				type: "message",
				id: "r",
				parentId: "v",
				message: {
					role: "toolResult",
					toolCallId: f.id,
					toolName: "finish",
					content: [{ type: "text", text: refusal }],
					isError: true,
				},
			},
			...turnWithResults("b", "r", [call("move", { xyz: [1, 0, 0] })]).entries,
		];
		writeFileSync(
			join(dir, "2026-01-01T00-00-00-000Z_s.jsonl"),
			`${lines.map((l) => JSON.stringify(l)).join("\n")}\n`,
		);
		let p: ReturnType<typeof fakePi>;
		p = fakePi({ replay: dir }, {}, (event: any) => (event.toolName === "finish" ? robot(p) : undefined));
		try {
			await p.emit("session_start");
			const t1 = await p.turn();
			const b1 = await runBatch(p, t1);
			const t2 = await p.turn([t1, ...b1.results]);
			return { text: text(t2), next: calls(t2).map((c: any) => c.name), code: process.exitCode };
		} finally {
			p.restore();
		}
	};
	const lift = (p: ReturnType<typeof fakePi>, retreat: object[]) =>
		p.branch.push({ type: "custom", customType: "units_verify", data: { status: "success", retreat } });
	// Both arms lifted, as recorded: the replay goes on.
	const same = await run(NOT_COMPLETE, (p) => {
		lift(p, [...both].reverse());
		return { block: true, reason: NOT_COMPLETE };
	});
	assert.deepEqual(same.next, ["move"]);
	// The right arm's lift was refused in this run: the right arm is not where the recording's was.
	const one = await run(NOT_COMPLETE, (p) => {
		lift(p, [both[0], { arm: "right", refused: "the approval gate" }]);
		return { block: true, reason: NOT_COMPLETE };
	});
	assert.deepEqual(one.next, []);
	assert.match(
		one.text,
		/this run's units verifier lifted the left gripper where the recording's lifted the left and right grippers \(/,
	);
	assert.equal(one.code, 1);
	// The recorded refusal was the verifier's without a model. In this run the verifier has one and lets the finish
	// through: the replay's own refusal quotes the recorded text, and is not read as this run's verifier's.
	const quoted = await run(asked, (p) => {
		lift(p, both);
		return undefined;
	});
	assert.deepEqual(quoted.next, ["move"]);
	assert.equal(quoted.code ?? 0, 0);
});
