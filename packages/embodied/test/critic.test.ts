import assert from "node:assert/strict";
import test, { mock } from "node:test";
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
	JUDGED_HEADER,
	judgePrompt,
	MAX_CRITIQUES,
	MAX_JUDGED,
	readVerdict,
	still,
	TIMEOUT_S,
} from "../src/planner/critic.ts";

/** A reply, an error the call throws, or HANG: no reply until the call's signal aborts. */
const HANG = Symbol("hang");
type Reply = string | Error | typeof HANG;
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
				opts: { signal?: AbortSignal } = {},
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
					if (r === HANG)
						return new Promise((done) =>
							opts.signal?.addEventListener("abort", () =>
								done({ stopReason: "aborted", content: [], errorMessage: "Request was aborted" }),
							),
						);
					return { stopReason: "stop", content: [txt(r)], usage: { cost: { total: 0.5 } } };
				},
			}),
		},
	};
	for (const name of ["aux-model", "deployment"]) pi.registerFlag(name, { type: "string", default: "" } as never);
	const c = critic(pi, {
		views: () => ({ views: 2 }),
		tools: () => ["pick", "look", "reset"],
		moves: (t) => t !== "look",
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

test("a result is a failure when the call ended in an error or its details say the call failed", () => {
	assert.equal(failed({ isError: true }), true);
	for (const details of [
		{ ok: false },
		{ error: "no grasp found" },
		// RoboTwin's pixel lookups: an error object.
		{ success: false, error: { code: "pixel_out_of_bounds", message: "Pixel outside this view." } },
		// An env server's method refused (ManiSkill: the method's reply is `result`, next to the task's success).
		{ result: { error: "the task is already solved; call finish" }, step: 3, success: true },
		{ result: { ok: false }, success: false },
		{ error: ["no path"] },
		// A program of code mode that raised, or was stopped at its time limit.
		{
			result: { status: "error", env_steps: 0 },
			success: false,
			status: "error",
			run: { status: "error", move_m: 0 },
		},
		{ status: "timeout", run: { status: "timeout", move_m: 0.1 } },
	])
		assert.equal(failed({ isError: false, details }), true, JSON.stringify(details));
	for (const details of [
		undefined,
		null,
		"error",
		[{ ok: false }],
		{},
		{ ok: true },
		{ error: "" },
		{ error: "  " },
		{ error: 0 },
		{ error: null },
		{ error: {} },
		{ error: [] },
		{ result: "error" },
		{ result: { error: "" } },
		// The task's success, not the call's: a ManiSkill step that moved as asked, and a VLA run that has not solved it.
		{ result: { commanded_m: [0, 0, -0.05], moved_m: [0, 0, -0.0497] }, step: 15, success: false, terminated: false },
		{ result: { tool: "pi0", chunks: 3, success: false } },
		{ result: { status: "ran", env_steps: 58 }, success: false, status: "ran", run: { status: "ran", move_m: 0.3 } },
		{ success: false },
		{ success: true },
	])
		assert.equal(failed({ isError: false, details }), false, JSON.stringify(details));
	// The robot's own reading (RoboTwin: a motion's report carries the call's success).
	const own = (d: Record<string, unknown>) => d.success === false;
	assert.equal(failed({ isError: false, details: { success: false, stop_reason: "plan_failed" } }, own), true);
	assert.equal(failed({ isError: false, details: { success: true } }, own), false);
	assert.equal(
		failed({ isError: false, details: "plan failed" }, () => true),
		false,
	);
});

test("without --critic nothing is hooked, asked or recorded; an unknown mode is refused at start", async () => {
	const f = setup({});
	await f.emit("session_start");
	assert.equal(f.hooks("tool_result"), 0);
	assert.deepEqual(f.c.result(), {});
	assert.equal(f.c.configError(), undefined);
	assert.equal(setup({ critic: "after_failure" }).c.configError(), undefined);
	assert.match(
		setup({ critic: "always" }).c.configError() ?? "",
		/^--critic always: must be one of after_failure, after_action$/,
	);
	assert.match(
		setup({ critic: "before_action" }).c.configError() ?? "",
		/must be one of after_failure, after_action \(a review before each motion is --approval reviewed\)/,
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
		details: { error: "nothing between the fingers" },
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

test("a robot's own failure reading reaches the hook; without one a task's success: false is no failure", async () => {
	const step = { details: { result: { moved_m: [0, 0, 0.02] }, step: 30, success: false } };
	const plain = setup({ critic: "after_failure" }, ["unused"]);
	await plain.emit("session_start");
	assert.equal(await plain.result(step), undefined);
	assert.equal(plain.asked.length, 0);
	const own = setup({ critic: "after_failure" }, ["The plan found no path."], {
		failedCall: (d) => d.success === false && d.stop_reason === "plan_failed",
	});
	await own.emit("session_start");
	assert.equal(await own.result(step), undefined);
	const out = await own.result({ details: { success: false, stop_reason: "plan_failed" } });
	assert.match(out?.content.at(-1)?.text ?? "", /The plan found no path\./);
	assert.equal(own.c.result().critic_calls, 1);
});

test("a critic call past TIMEOUT_S stops waiting, adds nothing and is counted as an error", async () => {
	mock.timers.enable({ apis: ["setTimeout"] });
	try {
		const f = setup({ critic: "after_failure" }, [HANG, "Later failure: the cube slipped."]);
		await f.emit("session_start");
		const pending = f.result({ isError: true });
		mock.timers.tick(TIMEOUT_S * 1000 - 1);
		await Promise.resolve();
		assert.equal(f.entries.length, 0);
		mock.timers.tick(1);
		assert.equal(await pending, undefined);
		assert.equal(f.entries[0].data.error, `no answer within ${TIMEOUT_S} s`);
		assert.deepEqual([f.c.result().critic_calls, f.c.result().critic_errors], [1, 1]);
		// The next failure is asked as usual.
		const out = await f.result({ isError: true });
		assert.match(out?.content.at(-1)?.text ?? "", /the cube slipped/);
	} finally {
		mock.timers.reset();
	}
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

const VIEWS = [
	[img("a1"), img("w1")],
	[img("a2"), img("w2")],
	[img("a3"), img("w3")],
];

test("after_action judges each motion that reported no failure from the views before and after it, and tells the planner only of a FAILED one", async () => {
	const f = setup({ critic: "after_action" }, [
		"FAILED\nThe fingers are empty; the bowl has not moved.",
		"WORKED",
		"unclear.",
		"FAILED",
		"The bowl was lifted.",
		new Error("busy"),
	]);
	assert.equal(f.c.configError(), undefined);
	await f.emit("session_start");
	const pick = (i: number) => f.result({ input: { object: "bowl" }, content: [txt("done"), ...VIEWS[i]] });
	// A look is not judged; its views are the ones before the next motion.
	assert.equal(await f.result({ toolName: "look", content: [txt("seen"), ...VIEWS[0]] }), undefined);
	assert.equal(f.asked.length, 0);
	const out = await pick(1);
	assert.deepEqual(out?.content.at(-1), txt(`${JUDGED_HEADER}\nThe fingers are empty; the bowl has not moved.`));
	assert.deepEqual(out?.content.slice(0, -1), [txt("done"), ...VIEWS[1]]);
	assert.deepEqual(f.asked[0].images, ["a1", "w1", "a2", "w2"]);
	assert.deepEqual(f.asked[0].texts, [
		"TASK: put the bowl in the drawer",
		'CALL: pick({"object":"bowl"})',
		"RESULT: done",
		"The first 2 image(s) are the camera views before the call, the next 2 the same views after it.",
	]);
	assert.match(f.asked[0].system, /the whole task need not be done.*WORKED, FAILED or UNCLEAR/);
	// The views after one motion are those before the next.
	assert.equal(await pick(2), undefined);
	assert.deepEqual(f.asked[1].images, ["a2", "w2", "a3", "w3"]);
	assert.equal(await pick(0), undefined);
	assert.deepEqual((await pick(1))?.content.at(-1), txt(JUDGED_HEADER));
	// A reply without a verdict, and a call that fails, add nothing and are counted.
	assert.equal(await pick(1), undefined);
	assert.equal(await pick(1), undefined);
	assert.deepEqual(f.c.result(), {
		critic: "after_action",
		critic_calls: 0,
		critic_judged: 6,
		critic_verdicts: { worked: 1, failed: 2, unclear: 1 },
		critic_unseen: 0,
		critic_still: 0,
		critic_errors: 2,
		critic_cost_usd: 2.5,
	});
	assert.deepEqual(
		f.entries.map((e) => [e.customType, e.data.kind, e.data.verdict]),
		[
			[CRITIC_ENTRY, "judgement", "failed"],
			[CRITIC_ENTRY, "judgement", "worked"],
			[CRITIC_ENTRY, "judgement", "unclear"],
			[CRITIC_ENTRY, "judgement", "failed"],
			[CRITIC_ENTRY, "judgement", null],
			[CRITIC_ENTRY, "judgement", undefined],
		],
	);
	// A new session starts its counts, and has no views from the one before.
	await f.emit("session_start");
	assert.equal(await pick(1), undefined);
	assert.deepEqual([f.c.result().critic_judged, f.c.result().critic_unseen], [0, 1]);
	assert.deepEqual(f.c.result().critic_verdicts, { worked: 0, failed: 0, unclear: 0 });
});

test("after_action: a program that moved nothing is not judged, and one that raised is diagnosed", async () => {
	const ran = (status: string, move_m: number, env_steps?: number) => ({
		result: { name: "run_code", status, ...(env_steps === undefined ? {} : { env_steps }) },
		status,
		run: { status, move_m },
	});
	assert.equal(still(ran("ran", 0, 0)), true);
	// A gripper that closed took steps; a robot that counts none does not say it stood still; a primitive is no program.
	for (const d of [ran("ran", 0, 12), ran("ran", 0.2, 0), ran("ran", 0), { result: { env_steps: 0 } }, undefined])
		assert.equal(still(d), false, JSON.stringify(d));
	const f = setup({ critic: "after_action" }, ["the service is down", "WORKED"]);
	await f.emit("session_start");
	await f.result({ toolName: "look", content: VIEWS[0] });
	assert.equal(await f.result({ content: VIEWS[1], details: ran("ran", 0, 0) }), undefined);
	assert.equal(f.asked.length, 0);
	const out = await f.result({ content: [txt("RpcError"), ...VIEWS[1]], details: ran("error", 0, 0) });
	assert.deepEqual(out?.content.at(-1), txt(`${HEADER}\nthe service is down`));
	// What the look-only program saw is what the next motion is compared with.
	await f.result({ content: VIEWS[2], details: ran("ran", 0.2, 40) });
	assert.deepEqual(f.asked[1].images, ["a2", "w2", "a3", "w3"]);
	const r = f.c.result();
	assert.deepEqual([r.critic_calls, r.critic_judged, r.critic_still, r.critic_unseen], [1, 1, 1, 0]);
	await f.emit("session_start");
	assert.equal(f.c.result().critic_still, 0);
});

test("after_action does not judge a reset or a motion without views on both sides, and diagnoses a failed call as after_failure does", async () => {
	const f = setup({ critic: "after_action" }, ["the drawer is shut", "WORKED"]);
	await f.emit("session_start");
	assert.equal(await f.result({ content: [txt("no views at all")] }), undefined);
	assert.equal(await f.result({ content: [txt("no views yet"), ...VIEWS[0]] }), undefined);
	assert.equal(await f.result({ content: [txt("a crop"), img("crop")] }), undefined);
	assert.equal(await f.result({ content: [txt("text only")] }), undefined);
	assert.equal(await f.result({ toolName: "reset", content: [txt("reset"), ...VIEWS[1]] }), undefined);
	assert.equal(await f.result({ toolName: "other", content: [txt("x"), ...VIEWS[1]] }), undefined);
	assert.equal(f.asked.length, 0);
	const out = await f.result({ isError: true, content: [txt("collision")] });
	assert.deepEqual(out?.content.at(-1), txt(`${HEADER}\nthe drawer is shut`));
	assert.deepEqual(f.asked[0].images, ["a2", "w2"]);
	assert.ok(!("verdict" in f.entries[0].data) && !("kind" in f.entries[0].data));
	// The failed call returned no views either: a look brings them up to date for the next motion, and a text-only one
	// (or a crop) after it does not undo that.
	await f.result({ toolName: "look", content: VIEWS[1] });
	await f.result({ toolName: "look", content: [img("crop")] });
	await f.result({ content: [txt("done"), ...VIEWS[2]] });
	assert.deepEqual(f.asked[1].images, ["a2", "w2", "a3", "w3"]);
	const r = f.c.result();
	assert.deepEqual([r.critic_calls, r.critic_judged, r.critic_unseen], [1, 1, 4]);
	// A motion that returns no views leaves the last ones out of date: the next is not judged against them, a look is
	// what brings them up to date.
	const g = setup({ critic: "after_action" }, ["WORKED"]);
	await g.emit("session_start");
	await g.result({ toolName: "look", content: VIEWS[0] });
	await g.result({ content: [txt("moved")] });
	await g.result({ toolName: "look", content: [txt("text")] });
	await g.result({ content: VIEWS[1] });
	assert.deepEqual([g.asked.length, g.c.result().critic_unseen], [0, 2]);
	await g.result({ isError: true, content: [txt("collision")] });
	await g.result({ toolName: "look", content: VIEWS[2] });
	await g.result({ content: VIEWS[0] });
	assert.deepEqual(g.asked.at(-1)?.images, ["a3", "w3", "a1", "w1"]);
	// after_failure judges no motion and has no such counts.
	const plain = setup({ critic: "after_failure" });
	await plain.emit("session_start");
	for (const v of VIEWS) await plain.result({ content: [txt("done"), ...v] });
	assert.equal(plain.asked.length, 0);
	assert.ok(!("critic_judged" in plain.c.result()));
});

test("after_action has its own bound, and a robot without camera views refuses it", async () => {
	const f = setup({ critic: "after_action" }, [...Array(MAX_JUDGED).fill("WORKED"), "look closer", "never asked"]);
	await f.emit("session_start");
	await f.result({ toolName: "look", content: VIEWS[0] });
	for (let i = 0; i <= MAX_JUDGED; i++) await f.result({ content: VIEWS[1] });
	assert.equal(f.asked.length, MAX_JUDGED);
	assert.equal(f.c.result().critic_judged, MAX_JUDGED);
	assert.ok(await f.result({ isError: true }), "a failure is still diagnosed");
	const blind = setup({ critic: "after_action" }, [], { views: () => undefined });
	assert.match(blind.c.configError() ?? "", /^--critic after_action compares the camera views .* declares none$/);
	assert.equal(setup({ critic: "after_failure" }, [], { views: () => undefined }).c.configError(), undefined);
});

test("a verdict is the reply's first word, whatever marks it wears; anything else is none", () => {
	assert.deepEqual(readVerdict("**FAILED**: empty hand"), { verdict: "failed", note: "empty hand" });
	assert.deepEqual(readVerdict(" Verdict: Worked"), { verdict: "worked", note: "" });
	assert.deepEqual(readVerdict("UNCLEAR - hidden"), { verdict: "unclear", note: "hidden" });
	for (const no of ["", "It FAILED", "failedly", "not worked", "The step WORKED"])
		assert.equal(readVerdict(no), undefined, no);
	assert.equal((judgePrompt("t", "pick", undefined, "", 1).content[2] as { text: string }).text, "RESULT: (no text)");
});
