import assert from "node:assert/strict";
import test, { mock } from "node:test";
import type { ExtensionContext } from "@earendil-works/pi-coding-agent";
import { askVlm } from "../src/modes/units/vlm.ts";

/** A context whose session model answers with `answer(signal)`; `seen` is the signal each request got. */
function model(answer: (signal: AbortSignal | undefined) => Promise<unknown>) {
	const seen: (AbortSignal | undefined)[] = [];
	const ctx = {
		model: { provider: "p", id: "m", reasoning: false },
		modelRegistry: {
			find: () => undefined,
			streamSimple: (_m: unknown, _c: unknown, o: { signal?: AbortSignal }) => {
				seen.push(o.signal);
				return { result: () => answer(o.signal) };
			},
		},
	} as unknown as ExtensionContext;
	return { ctx, seen };
}
/** A provider that answers only when the request is aborted, as pi's providers do. */
const untilAborted = (signal?: AbortSignal) =>
	new Promise((done) =>
		signal?.addEventListener("abort", () =>
			done({ stopReason: "aborted", content: [], errorMessage: "Request was aborted" }),
		),
	);
const says = (text: string) =>
	Promise.resolve({ stopReason: "stop", content: [{ type: "text", text }], usage: { cost: { total: 0 } } });

test("deadlineMs bounds the whole call; the caller's abort and a reply in time are as before", async () => {
	mock.timers.enable({ apis: ["setTimeout"] });
	try {
		// Past the deadline the call fails with the deadline's message.
		const late = model(untilAborted);
		const a = askVlm(late.ctx, "", "off", "q", [], undefined, { deadlineMs: 5000 });
		mock.timers.tick(4999);
		assert.equal(late.seen[0]?.aborted, false);
		mock.timers.tick(1);
		await assert.rejects(a, /no answer within 5 s/);
		// A provider that throws when its request is aborted: the deadline's message too.
		const throws = model(
			(s) => new Promise((_, fail) => s?.addEventListener("abort", () => fail(new Error("socket closed")))),
		);
		const b = askVlm(throws.ctx, "", "off", "q", [], undefined, { deadlineMs: 2000 });
		mock.timers.tick(2000);
		await assert.rejects(b, /no answer within 2 s/);
		// The caller's abort stays the caller's, deadline or not.
		const user = new AbortController();
		const mine = model(untilAborted);
		const c = askVlm(mine.ctx, "", "off", "q", [], user.signal, { deadlineMs: 5000 });
		user.abort();
		await assert.rejects(c, /Request was aborted/);
		// A reply in time: its text, and its request is not aborted later.
		const quick = model(() => says("a cube"));
		assert.equal((await askVlm(quick.ctx, "", "off", "q", [], undefined, { deadlineMs: 5000 })).text, "a cube");
		mock.timers.tick(5000);
		assert.equal(quick.seen[0]?.aborted, false);
		// Without deadlineMs the caller's signal is passed as it is.
		const plain = model(() => says("x"));
		const own = new AbortController();
		await askVlm(plain.ctx, "", "off", "q", [], own.signal);
		assert.equal(plain.seen[0], own.signal);
	} finally {
		mock.timers.reset();
	}
});

test("a side call reasons at the session's level: off is off where the model has it, else the lowest it has", async () => {
	const asked = async (model: Record<string, unknown>, level: string) => {
		let sent: Record<string, unknown> = {};
		const ctx = {
			model: { provider: "p", id: "m", ...model },
			modelRegistry: {
				find: () => undefined,
				streamSimple: (_m: unknown, _c: unknown, o: Record<string, unknown>) => {
					sent = o;
					return { result: () => says("x") };
				},
			},
		} as unknown as ExtensionContext;
		await askVlm(ctx, "", level, "q", []);
		return "reasoning" in sent ? sent.reasoning : "none sent";
	};
	const can = { reasoning: true };
	const always = { reasoning: true, thinkingLevelMap: { off: null } };
	const high = { reasoning: true, thinkingLevelMap: { off: null, minimal: null, low: null } };
	assert.equal(await asked(can, "off"), "none sent");
	assert.equal(await asked(can, "high"), "high");
	assert.equal(await asked(can, ""), "low");
	assert.equal(await asked(always, "off"), "minimal");
	assert.equal(await asked(high, "off"), "medium");
	assert.equal(await asked({ reasoning: false }, "off"), "none sent");
	assert.equal(await asked({ reasoning: false }, "high"), "none sent");
	assert.equal(await asked({ reasoning: false }, ""), "none sent");
});
