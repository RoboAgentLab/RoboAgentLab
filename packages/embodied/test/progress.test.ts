import assert from "node:assert/strict";
import test from "node:test";
import type { ExtensionAPI } from "@earendil-works/pi-coding-agent";
import {
	checked,
	MAX_SUBTASKS,
	MAX_TEXT,
	PROGRESS_ENTRY,
	progress,
	render,
	replay,
	type Subtask,
} from "../src/capabilities/progress.ts";
import { runModules } from "../src/infra/modules/run.ts";
import { EXTRAS, extrasInPureMode } from "../src/primitives/optional.ts";

type Entry = { type: string; customType: string; data: unknown };

function fakePi(flagValues: Record<string, unknown> = {}, entries: Entry[] = []) {
	const flags: Record<string, unknown> = {};
	const tools = new Map<string, any>();
	const handlers = new Map<string, ((event: unknown, ctx: unknown) => unknown)[]>();
	const pi = {
		on: (name: string, fn: (event: unknown, ctx: unknown) => unknown) =>
			handlers.set(name, [...(handlers.get(name) ?? []), fn]),
		registerFlag: (name: string, o: { default?: unknown }) => {
			flags[name] = name in flagValues ? flagValues[name] : o.default;
		},
		getFlag: (name: string) => flags[name],
		registerTool: (t: any) => tools.set(t.name, t),
		appendEntry: (customType: string, data: unknown) => entries.push({ type: "custom", customType, data }),
	} as unknown as ExtensionAPI;
	const start = () => {
		for (const fn of handlers.get("session_start") ?? []) fn({}, { sessionManager: { getBranch: () => entries } });
	};
	return { pi, tools, entries, start };
}

const LIST: Subtask[] = [
	{ text: "open the drawer", status: "done" },
	{ text: "put the bowl in the drawer", status: "doing" },
	{ text: "close the drawer", status: "pending" },
];

test("without --progress nothing is registered, activated or recorded", () => {
	const f = fakePi();
	const p = progress(f.pi);
	f.start();
	assert.equal(p.on(), false);
	assert.deepEqual(p.tools(), []);
	assert.equal(f.tools.size, 0);
	assert.deepEqual(p.result(), {});
});

test("update_progress replaces the list, returns it as text and the result records the last one", async () => {
	const f = fakePi({ progress: true });
	const p = progress(f.pi);
	f.start();
	assert.deepEqual(p.tools(), ["update_progress"]);
	assert.deepEqual(p.tools(), ["update_progress"]);
	assert.equal(f.tools.size, 1);
	assert.deepEqual(p.result(), { progress: { subtasks: [], done: 0, updates: 0 } });
	const tool = f.tools.get("update_progress");
	const first = await tool.execute("1", { subtasks: LIST });
	assert.equal(
		first.content[0].text,
		"Progress 1/3 done:\n[x] 1. open the drawer\n[>] 2. put the bowl in the drawer\n[ ] 3. close the drawer",
	);
	const second = await tool.execute("2", {
		subtasks: [LIST[0], { text: "  put the bowl\n in the drawer ", status: "failed" }],
	});
	assert.equal(
		second.content[0].text,
		"Progress 1/2 done:\n[x] 1. open the drawer\n[!] 2. put the bowl in the drawer",
	);
	assert.deepEqual(p.result(), {
		progress: {
			subtasks: [LIST[0], { text: "put the bowl in the drawer", status: "failed" }],
			done: 1,
			updates: 2,
		},
	});
	assert.deepEqual(
		f.entries.map((e) => e.customType),
		[PROGRESS_ENTRY, PROGRESS_ENTRY],
	);
});

test("a refused list changes nothing and says why", async () => {
	const f = fakePi({ progress: true });
	const p = progress(f.pi);
	f.start();
	p.tools();
	const tool = f.tools.get("update_progress");
	await tool.execute("1", { subtasks: LIST });
	const cases: [Subtask[], RegExp][] = [
		[[], /subtasks must not be empty/],
		[Array.from({ length: MAX_SUBTASKS + 1 }, () => LIST[0]), /at most 20 subtasks/],
		[[{ text: "   ", status: "done" }], /subtask 1: text must be non-empty/],
		[[LIST[0], { text: "x".repeat(MAX_TEXT + 1), status: "done" }], /subtask 2: text is over 200 characters/],
		[[{ text: "a", status: "skipped" as never }], /subtask 1: status must be one of pending, doing, done, failed/],
		[[{ text: 3 as never, status: "done" }], /subtask 1: text must be non-empty/],
	];
	for (const [subtasks, why] of cases) {
		const r = await tool.execute("2", { subtasks });
		assert.match(r.details.error, why);
		assert.match(r.content[0].text, why);
	}
	assert.equal(f.entries.length, 1);
	assert.deepEqual(p.result().progress?.subtasks, LIST);
	assert.equal(p.result().progress?.updates, 1);
	assert.ok("subtasks" in checked(Array.from({ length: MAX_SUBTASKS }, () => LIST[0])));
	assert.ok("subtasks" in checked([{ text: "x".repeat(MAX_TEXT), status: "pending" }]));
});

test("a resumed session has its list back; a session without the flag starts empty", () => {
	const earlier: Entry[] = [
		{ type: "custom", customType: PROGRESS_ENTRY, data: { subtasks: [LIST[2]] } },
		{ type: "custom", customType: "object_record", data: { subtasks: [] } },
		{ type: "message", customType: PROGRESS_ENTRY, data: { subtasks: [] } },
		{ type: "custom", customType: PROGRESS_ENTRY, data: { subtasks: LIST } },
	];
	assert.deepEqual(replay(earlier), { subtasks: LIST, updates: 2 });
	assert.deepEqual(replay([]), { subtasks: [], updates: 0 });
	const f = fakePi({ progress: true }, [...earlier]);
	const p = progress(f.pi);
	f.start();
	assert.deepEqual(p.result(), { progress: { subtasks: LIST, done: 1, updates: 2 } });
	const off = fakePi({}, [...earlier]);
	const q = progress(off.pi);
	off.start();
	assert.deepEqual(q.result(), {});
	assert.equal(render([]), "Progress 0/0 done:");
});

test("--progress is an extra: recorded, refused where only a mode's own tools are mounted, and a module of the run", () => {
	assert.ok((EXTRAS as readonly string[]).includes("progress"));
	const pure = fakePi({ progress: true, units: "true" });
	progress(pure.pi);
	pure.pi.registerFlag("units", { type: "string", default: "false" } as never);
	assert.match(extrasInPureMode(pure.pi) ?? "", /--progress cannot run in pure --units mode/);
	const both = fakePi({ progress: true, units: "both" });
	progress(both.pi);
	both.pi.registerFlag("units", { type: "string", default: "false" } as never);
	assert.equal(extrasInPureMode(both.pi), undefined);
	const facts = {
		robot: "toy",
		units: false,
		vdm: false,
		privileged: false,
		anchored: false,
		xpolicy: false,
		motormind: false,
		verified: false,
		keepImages: 0,
		memory: false,
		planner: "model",
		requires: [],
		tools: [],
	};
	assert.ok(runModules({ ...facts, progress: true }).includes("mem/progress"));
	assert.ok(!runModules(facts).includes("mem/progress"));
});

test("a check of the items newly marked done: one refused stays doing, one done before is not checked again", async () => {
	const f = fakePi({ progress: true });
	const asked: string[] = [];
	let on = true;
	const p = progress(f.pi, () =>
		on
			? async (text) => {
					asked.push(text);
					return { refused: text.startsWith("put"), says: `seen ${text}` };
				}
			: undefined,
	);
	f.start();
	p.tools();
	const tool = f.tools.get("update_progress");
	assert.match(tool.description, /one judged not complete stays doing\.$/);
	const all = LIST.map((s) => ({ ...s, status: s.status === "pending" ? "pending" : "done" }));
	const r = await tool.execute("1", { subtasks: all });
	assert.equal(
		r.content[0].text,
		"Progress 1/3 done:\n[x] 1. open the drawer\n[>] 2. put the bowl in the drawer\n[ ] 3. close the drawer\n" +
			"Marked done: 1. seen open the drawer\nNot marked done: 2. seen put the bowl in the drawer",
	);
	assert.deepEqual(f.entries.at(-1)?.data, { subtasks: LIST });
	assert.deepEqual(p.result().progress?.done, 1);
	await tool.execute("2", { subtasks: all });
	assert.deepEqual(asked, ["open the drawer", "put the bowl in the drawer", "put the bowl in the drawer"]);
	on = false;
	assert.match((await tool.execute("3", { subtasks: all })).content[0].text, /^Progress 2\/3 done:[^M]*$/);
});
