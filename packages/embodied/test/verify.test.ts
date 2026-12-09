import assert from "node:assert/strict";
import test from "node:test";
import type { ExtensionAPI } from "@earendil-works/pi-coding-agent";
import { VLM_COST_EVENT } from "../src/modes/units/vlm.ts";
import { MAX_ERRORS, replay, VERIFY_ENTRY, type VerifyOptions, verify } from "../src/planner/verify.ts";

type Entry = { type: string; customType: string; data: Record<string, unknown> };
type Reply = string | Error;
const img = (data: string) => ({ type: "image" as const, data, mimeType: "image/png" });
const txt = (text: string) => ({ type: "text" as const, text });

/** A robot with two views and one tool; `replies` are the model's answers in order. */
function setup(flagValues: Record<string, unknown>, replies: Reply[] = [], over: Partial<VerifyOptions> = {}) {
	const flags: Record<string, unknown> = {};
	const entries: Entry[] = [];
	const handlers = new Map<string, ((event: unknown, ctx: unknown) => unknown)[]>();
	const costs: number[] = [];
	const asked: { text: string; images: number; model: string }[] = [];
	const pi = {
		on: (name: string, fn: (event: unknown, ctx: unknown) => unknown) =>
			handlers.set(name, [...(handlers.get(name) ?? []), fn]),
		registerFlag: (name: string, o: { default?: unknown }) => {
			flags[name] = name in flagValues ? flagValues[name] : o.default;
		},
		getFlag: (name: string) => flags[name],
		getThinkingLevel: () => "off",
		appendEntry: (customType: string, data: Record<string, unknown>) =>
			entries.push({ type: "custom", customType, data }),
		events: {
			emit: (channel: string, data: unknown) => {
				if (channel === VLM_COST_EVENT) costs.push(data as number);
			},
			on: () => () => {},
		},
	} as unknown as ExtensionAPI;
	const model = { provider: "p", id: "session", reasoning: false };
	const ctx = {
		model,
		signal: undefined as AbortSignal | undefined,
		sessionManager: { getBranch: () => entries },
		modelRegistry: {
			find: (provider: string, id: string) => ({ provider, id, reasoning: false }),
			streamSimple: (
				m: { provider: string; id: string },
				c: { messages: { content: { type: string; text?: string }[] }[] },
			) => ({
				result: async () => {
					const content = c.messages[0].content;
					asked.push({
						text: content.find((x) => x.type === "text")?.text ?? "",
						images: content.filter((x) => x.type === "image").length,
						model: `${m.provider}/${m.id}`,
					});
					const r = replies.shift() ?? new Error("no reply left");
					if (r instanceof Error) throw r;
					return { stopReason: "stop", content: [txt(r)], usage: { cost: { total: 0.25 } } };
				},
			}),
		},
	};
	// The flags the check reads beside its own (../src/infra/config.ts auxModel).
	for (const name of ["aux-model", "deployment"]) pi.registerFlag(name, { type: "string", default: "" } as never);
	const v = verify(pi, {
		robot: "toy",
		views: () => ({ views: 2, wrist: 1 }),
		tools: () => ["move", "reset"],
		task: () => "put the bowl in the drawer",
		arms: () => [],
		ownCheck: () => undefined,
		...over,
	});
	const emit = async (name: string, event: Record<string, unknown> = {}) => {
		let out: unknown;
		for (const fn of handlers.get(name) ?? []) out = (await fn(event, ctx)) ?? out;
		return out as { block?: boolean; reason?: string } | undefined;
	};
	const observe = (toolName = "move", content: unknown[] = [txt("ok"), img("a"), img("w")], isError = false) =>
		emit("tool_result", { toolName, isError, content });
	const finish = (status?: string) =>
		emit("tool_call", { toolName: "finish", input: status === undefined ? {} : { status } });
	const ran = (isError = false) => emit("tool_execution_end", { toolName: "finish", isError });
	const hooks = (name: string) => handlers.get(name)?.length ?? 0;
	return { v, emit, observe, finish, ran, entries, costs, asked, ctx, flags, hooks };
}
const YES = '{"complete":true,"reason":"the bowl is in the drawer"}';
const NO = '{"complete":false,"reason":"the bowl is beside the drawer"}';

test("without --verify a finish is not checked and the result has no verifier field", async () => {
	const f = setup({}, [NO]);
	await f.emit("session_start");
	await f.observe();
	assert.equal(await f.finish("success"), undefined);
	assert.deepEqual([f.asked.length, f.entries.length], [0, 0]);
	assert.deepEqual(f.v.result(), {});
	assert.equal(f.v.configError(), undefined);
	assert.equal(f.hooks("tool_result"), 0);
	const on = setup({ verify: true });
	assert.equal(on.hooks("tool_result"), 0);
	await on.emit("session_start");
	await on.emit("session_start");
	assert.equal(on.hooks("tool_result"), 1);
});

test("a success finish judged complete runs, verified, on the latest observation", async () => {
	const f = setup({ verify: true }, [YES]);
	await f.emit("session_start");
	await f.observe("move", [txt("ok"), img("old"), img("old-w")]);
	await f.observe();
	assert.equal(await f.finish("success"), undefined);
	await f.ran();
	assert.deepEqual(f.v.result(), {
		finish_verified: true,
		verifier_complete: true,
		verifier_reason: "the bowl is in the drawer",
	});
	assert.equal(f.asked.length, 1);
	assert.equal(f.asked[0].images, 2);
	assert.equal(f.asked[0].model, "p/session");
	assert.match(f.asked[0].text, /^TASK: put the bowl in the drawer\n/);
	assert.match(f.asked[0].text, /the third-person view first, then the wrist view\)/);
	assert.deepEqual(f.costs, [0.25]);
	const e = f.entries[0];
	assert.equal(e.customType, VERIFY_ENTRY);
	assert.deepEqual(
		[e.data.status, e.data.cameras, e.data.complete, e.data.refused, e.data.model],
		["success", 2, true, false, "p/session"],
	);
});

test("NOT complete refuses the finish once; the next success claim runs whatever its verdict", async () => {
	const f = setup({ verify: true }, [NO, NO]);
	await f.emit("session_start");
	await f.observe();
	const first = await f.finish();
	assert.equal(first?.block, true);
	assert.match(first?.reason ?? "", /judged the task NOT complete \(the bowl is beside the drawer\)/);
	assert.deepEqual(f.v.result(), { verifier_refusals: 1 });
	assert.equal(await f.finish("success"), undefined);
	await f.ran();
	assert.deepEqual(f.v.result(), {
		finish_verified: true,
		verifier_complete: false,
		verifier_reason: "the bowl is beside the drawer",
		verifier_refusals: 1,
	});
	assert.deepEqual(
		f.entries.map((e) => e.data.refused),
		["verdict", false],
	);
});

test("a finish that claims failure, another tool's call and a call before any observation are not judged", async () => {
	const f = setup({ verify: true }, [NO]);
	await f.emit("session_start");
	assert.equal(await f.finish("failure"), undefined);
	assert.equal(await f.emit("tool_call", { toolName: "move", input: {} }), undefined);
	assert.equal(f.entries.length, 0);
	// No camera views yet: the finish runs unverified, and the entry says why.
	assert.equal(await f.finish("success"), undefined);
	await f.ran();
	assert.equal(f.asked.length, 0);
	assert.equal(f.entries[0].data.skipped, "no camera views yet");
	assert.deepEqual(f.v.result(), { finish_verified: false });
});

test("only a robot tool's result with the robot's number of views is an observation", async () => {
	const f = setup({ verify: true }, [YES]);
	await f.emit("session_start");
	await f.observe("segment", [img("mask"), img("mask2")]);
	await f.observe("move", [txt("ok"), img("only-one")]);
	await f.observe("move", [txt("failed"), img("a"), img("w")], true);
	await f.observe("move", "not a list" as never);
	assert.equal(await f.finish("success"), undefined);
	assert.equal(f.entries[0].data.skipped, "no camera views yet");
	await f.observe("reset");
	await f.finish("success");
	assert.equal(f.asked[0].images, 2);
});

test("a failed call is asked once more, then refuses the finish while the error budget lasts", async () => {
	const down = new Error("503 overloaded");
	const f = setup({ verify: true }, [down, YES, down, down, down, down, down, down]);
	await f.emit("session_start");
	await f.observe();
	// The retry answers: verified, and the entry keeps the first error.
	assert.equal(await f.finish("success"), undefined);
	await f.ran(true);
	assert.equal(f.entries[0].data.retried, "503 overloaded");
	// A later hook refused that finish: no finish ran, so nothing is verified.
	assert.deepEqual(f.v.result(), {});
	for (let i = 0; i < MAX_ERRORS; i++) {
		const r = await f.finish("success");
		assert.equal(r?.block, true);
		assert.match(r?.reason ?? "", /the check is unavailable \(503 overloaded\).*This is not a NOT complete verdict/);
	}
	// The budget is spent: the finish runs unverified, with the error in the result.
	assert.equal(await f.finish("success"), undefined);
	await f.ran();
	assert.deepEqual(f.v.result(), { finish_verified: false, verifier_error: "503 overloaded" });
	assert.deepEqual(
		f.entries.map((e) => e.data.refused),
		[false, "error", "error", false],
	);
	assert.equal(f.asked.length, 2 + 2 * (MAX_ERRORS + 1));
});

test("a reply that is no verdict accepts the completion and counts as unverified", async () => {
	const f = setup({ verify: true }, ["I cannot tell from these images."]);
	await f.emit("session_start");
	await f.observe();
	assert.equal(await f.finish("success"), undefined);
	await f.ran();
	assert.deepEqual(f.v.result(), { finish_verified: false });
	assert.equal(f.entries[0].data.unavailable, true);
});

test("an aborted check records itself and stops; nothing is verified", async () => {
	const f = setup({ verify: true }, [new Error("aborted")]);
	await f.emit("session_start");
	await f.observe();
	const c = new AbortController();
	c.abort();
	f.ctx.signal = c.signal;
	await assert.rejects(() => f.finish("success"), /aborted/);
	assert.equal(f.entries[0].data.aborted, true);
	assert.equal(f.asked.length, 1);
	assert.deepEqual(f.v.result(), {});
});

test("a resumed session has its refusal and error counts back; a new session starts clean", async () => {
	const f = setup({ verify: true }, [NO, new Error("down"), new Error("down"), NO]);
	await f.emit("session_start");
	await f.observe();
	await f.finish("success");
	await f.finish("success");
	assert.deepEqual(replay(f.entries), {
		refusals: 1,
		errors: 1,
		error: "down",
		verified: undefined,
		complete: undefined,
		reason: undefined,
	});
	// Resumed: the views are gone until the robot is observed again, the refusal budget is still spent.
	await f.emit("session_start");
	assert.deepEqual(f.v.result(), { verifier_refusals: 1, verifier_error: "down" });
	await f.observe();
	assert.equal(await f.finish("success"), undefined);
	await f.ran();
	assert.equal(f.v.result().verifier_complete, false);
	f.entries.length = 0;
	await f.emit("session_start");
	assert.deepEqual(f.v.result(), {});
	assert.deepEqual(replay([{ type: "custom", customType: "units_verify", data: { refused: "verdict" } }]).refusals, 0);
});

test("--verify is refused beside a mode with its own check and on a robot that declares no views", () => {
	assert.match(
		setup({ verify: true }, [], { ownCheck: () => "--units" }).v.configError() ?? "",
		/--verify cannot run with --units: units mode has its own finish check \(--units-verify\)/,
	);
	assert.match(
		setup({ verify: true }, [], { views: () => undefined }).v.configError() ?? "",
		/--verify needs toy to declare its camera views/,
	);
	assert.equal(setup({ verify: true }).v.configError(), undefined);
	assert.equal(setup({}, [], { ownCheck: () => "--units", views: () => undefined }).v.configError(), undefined);
});

test("the auxiliary model and two arms reach the question", async () => {
	const f = setup({ verify: true, "aux-model": "lab/judge" }, [YES], {
		arms: () => ["left", "right"],
		views: () => ({ views: 2 }),
	});
	await f.emit("session_start");
	await f.observe();
	await f.finish("success");
	assert.equal(f.asked[0].model, "lab/judge");
	assert.match(f.asked[0].text, /Both robot arms have finished their plans\./);
	assert.match(f.asked[0].text, /third-person: this robot has no wrist view/);
});
