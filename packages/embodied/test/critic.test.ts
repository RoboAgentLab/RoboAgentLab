import assert from "node:assert/strict";
import test from "node:test";
import type { ExtensionAPI } from "@earendil-works/pi-coding-agent";
import { runModules } from "../src/infra/modules/run.ts";
import { VLM_COST_EVENT } from "../src/modes/units/vlm.ts";
import {
	CRITIC_ENTRY,
	type CriticOptions,
	critic,
	criticPrompt,
	failed,
	HEADER,
	MAX_CRITIQUES,
} from "../src/planner/critic.ts";

type Reply = string | Error;
const img = (data: string) => ({ type: "image" as const, data, mimeType: "image/png" });
const txt = (text: string) => ({ type: "text" as const, text });

function setup(flagValues: Record<string, unknown>, replies: Reply[] = [], over: Partial<CriticOptions> = {}) {
	const flags: Record<string, unknown> = {};
	const entries: { customType: string; data: Record<string, unknown> }[] = [];
	const handlers = new Map<string, ((event: unknown, ctx: unknown) => unknown)[]>();
	const costs: number[] = [];
	const asked: { system: string; texts: string[]; images: string[]; model: string }[] = [];
	const pi = {
		on: (name: string, fn: (event: unknown, ctx: unknown) => unknown) =>
			handlers.set(name, [...(handlers.get(name) ?? []), fn]),
		registerFlag: (name: string, o: { default?: unknown }) => {
			flags[name] = name in flagValues ? flagValues[name] : o.default;
		},
		getFlag: (name: string) => flags[name],
		getThinkingLevel: () => "off",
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
			) => ({
				result: async () => {
					const content = c.messages[0].content;
					asked.push({
						system: c.systemPrompt ?? "",
						texts: content.filter((x) => x.type === "text").map((x) => x.text ?? ""),
						images: content.filter((x) => x.type === "image").map((x) => x.data ?? ""),
						model: `${m.provider}/${m.id}`,
					});
					const r = replies.shift() ?? new Error("no reply left");
					if (r instanceof Error) throw r;
					return { stopReason: "stop", content: [txt(r)], usage: { cost: { total: 0.5 } } };
				},
			}),
		},
	};
	for (const name of ["aux-model", "deployment"]) pi.registerFlag(name, { type: "string", default: "" } as never);
	const c = critic(pi, {
		views: () => ({ views: 2 }),
		tools: () => ["pick", "reset"],
		task: () => "put the bowl in the drawer",
		...over,
	});
	const emit = async (name: string, event: Record<string, unknown> = {}) => {
		let out: unknown;
		for (const fn of handlers.get(name) ?? []) out = (await fn(event, ctx)) ?? out;
		return out as { content: { type: string; text?: string }[] } | undefined;
	};
	const result = (event: Record<string, unknown>) =>
		emit("tool_result", { toolName: "pick", isError: false, content: [txt("ok")], ...event });
	const hooks = (name: string) => handlers.get(name)?.length ?? 0;
	return { c, emit, result, entries, costs, asked, ctx, hooks };
}

test("a result is a failure when the call ended in an error or its details say so", () => {
	assert.equal(failed({ isError: true }), true);
	assert.equal(failed({ isError: false, details: { success: false } }), true);
	assert.equal(failed({ isError: false, details: { ok: false } }), true);
	assert.equal(failed({ isError: false, details: { error: "no grasp found" } }), true);
	for (const details of [
		undefined,
		null,
		"error",
		[{ success: false }],
		{},
		{ success: true },
		{ ok: true },
		{ error: "" },
		{ error: 0 },
		{ success: null },
	])
		assert.equal(failed({ isError: false, details }), false, JSON.stringify(details));
});

test("without --critic nothing is hooked, asked or recorded; an unknown mode is refused at start", async () => {
	const f = setup({});
	await f.emit("session_start");
	assert.equal(f.hooks("tool_result"), 0);
	assert.deepEqual(f.c.result(), {});
	assert.equal(f.c.configError(), undefined);
	assert.equal(setup({ critic: "after_failure" }).c.configError(), undefined);
	assert.match(setup({ critic: "always" }).c.configError() ?? "", /^--critic always: must be one of after_failure$/);
	assert.match(
		setup({ critic: "before_action" }).c.configError() ?? "",
		/must be one of after_failure \(a review before each motion is --approval reviewed\)/,
	);
	const off = setup({ critic: "before_action" });
	await off.emit("session_start");
	assert.equal(off.hooks("tool_result"), 0);
});

test("a failed robot call gets the critic's diagnosis appended, from the call, its result and the latest views", async () => {
	const f = setup({ critic: "after_failure", "aux-model": "lab/critic" }, [
		"  The gripper closed above the bowl's rim.\n",
	]);
	await f.emit("session_start");
	await f.emit("session_start");
	assert.equal(f.hooks("tool_result"), 1);
	// A successful call is not criticised; its views are kept for the next failure.
	assert.equal(await f.result({ content: [txt("ok"), img("a"), img("w")] }), undefined);
	assert.equal(f.asked.length, 0);
	const out = await f.result({
		input: { object: "bowl" },
		content: [txt("grasp failed: nothing between the fingers")],
		details: { success: false },
	});
	assert.deepEqual(out?.content, [
		txt("grasp failed: nothing between the fingers"),
		txt(`${HEADER}\nThe gripper closed above the bowl's rim.`),
	]);
	const q = f.asked[0];
	assert.equal(q.model, "lab/critic");
	assert.deepEqual(q.images, ["a", "w"]);
	assert.deepEqual(q.texts, [
		"TASK: put the bowl in the drawer",
		'FAILED CALL: pick({"object":"bowl"})',
		"RESULT: grasp failed: nothing between the fingers",
		"The 2 image(s) are the robot's latest camera views.",
	]);
	assert.match(q.system, /at most three sentences.*if they do not show the cause, say so/);
	assert.deepEqual(f.costs, [0.5]);
	assert.deepEqual(f.c.result(), { critic: "after_failure", critic_calls: 1, critic_errors: 0, critic_cost_usd: 0.5 });
	assert.equal(f.entries[0].customType, CRITIC_ENTRY);
	assert.deepEqual(
		[f.entries[0].data.tool, f.entries[0].data.cameras, f.entries[0].data.model, f.entries[0].data.text],
		["pick", 2, "lab/critic", "The gripper closed above the bowl's rim."],
	);
});

test("the failed result's own views are the ones the critic sees; without views it judges from the text", async () => {
	const f = setup({ critic: "after_failure" }, ["a", "b"]);
	await f.emit("session_start");
	await f.result({ isError: true, content: [txt("collision"), img("now"), img("now-w")] });
	assert.deepEqual(f.asked[0].images, ["now", "now-w"]);
	const g = setup({ critic: "after_failure" }, ["a"], { views: () => undefined });
	await g.emit("session_start");
	await g.result({ isError: true, content: [txt("collision"), img("x")] });
	assert.deepEqual(g.asked[0].images, []);
	assert.equal(g.asked[0].texts[3], "No camera view is available: judge from the text alone.");
	assert.equal(
		(criticPrompt("t", "pick", undefined, "", 0).content[1] as { text: string }).text,
		"FAILED CALL: pick({})",
	);
	assert.equal((criticPrompt("t", "pick", {}, "", 0).content[2] as { text: string }).text, "RESULT: (no text)");
	const long = (criticPrompt("t", "pick", {}, "y".repeat(2000), 0).content[2] as { text: string }).text;
	assert.equal(long.length, "RESULT: ".length + 1500 + " ... (cut)".length);
});

test("another tool's failure, a result that is no list, and a failure past the budget are left alone", async () => {
	const f = setup(
		{ critic: "after_failure" },
		Array.from({ length: MAX_CRITIQUES + 1 }, (_, i) => `note ${i}`),
	);
	await f.emit("session_start");
	assert.equal(await f.result({ toolName: "read", isError: true }), undefined);
	assert.equal(await f.result({ isError: true, content: "text" }), undefined);
	assert.equal(f.asked.length, 0);
	for (let i = 0; i < MAX_CRITIQUES; i++) assert.ok(await f.result({ isError: true }));
	assert.equal(await f.result({ isError: true }), undefined);
	assert.equal(f.asked.length, MAX_CRITIQUES);
	assert.equal(f.c.result().critic_calls, MAX_CRITIQUES);
	// A new session has its budget back.
	await f.emit("session_start");
	assert.ok(await f.result({ toolName: "reset", isError: true }));
	assert.equal(f.c.result().critic_calls, 1);
});

test("a critic call that fails or says nothing adds nothing and is counted; an aborted one throws", async () => {
	const f = setup({ critic: "after_failure" }, [new Error("500"), " ", new Error("aborted")]);
	await f.emit("session_start");
	assert.equal(await f.result({ isError: true }), undefined);
	assert.equal(f.entries[0].data.error, "500");
	assert.equal(await f.result({ isError: true }), undefined);
	assert.deepEqual(f.c.result(), { critic: "after_failure", critic_calls: 2, critic_errors: 2, critic_cost_usd: 0.5 });
	const c = new AbortController();
	c.abort();
	f.ctx.signal = c.signal;
	await assert.rejects(() => f.result({ isError: true }), /aborted/);
	assert.equal(f.c.result().critic_errors, 2);
});

test("a run with the critic lists loop/critic among its modules", () => {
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
	assert.ok(runModules({ ...facts, critic: true }).includes("loop/critic"));
	assert.ok(!runModules(facts).includes("loop/critic"));
});
