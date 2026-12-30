import assert from "node:assert/strict";
import { createHash } from "node:crypto";
import test from "node:test";
import type { ExtensionAPI } from "@earendil-works/pi-coding-agent";
import { VLM_COST_EVENT } from "../src/modes/units/vlm.ts";
import {
	MAX_ERRORS,
	MAX_SUBGOAL,
	parseRefusals,
	replay,
	SUBGOAL_ENTRY,
	subgoalPrompt,
	VERIFY_ENTRY,
	type VerifyOptions,
	verify,
} from "../src/planner/verify.ts";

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

test("--verify-refusals: as many refusals as it says, and 0 records the verdict and refuses nothing", async () => {
	assert.deepEqual(["0", "1", 20, undefined, "21", "-1", "1.5", ""].map(parseRefusals), [
		0,
		1,
		20,
		1,
		undefined,
		undefined,
		undefined,
		undefined,
	]);
	const f = setup({ verify: true, "verify-refusals": "2" }, [NO, NO, NO]);
	await f.emit("session_start");
	await f.observe();
	assert.equal((await f.finish("success"))?.block, true);
	assert.equal((await f.finish("success"))?.block, true);
	assert.equal(await f.finish("success"), undefined);
	assert.equal(f.v.result().verifier_refusals, 2);
	const none = setup({ verify: true, "verify-refusals": "0" }, [NO]);
	await none.emit("session_start");
	await none.observe();
	assert.equal(await none.finish("success"), undefined);
	assert.deepEqual(none.v.result(), {
		finish_verified: true,
		verifier_complete: false,
		verifier_reason: "the bowl is beside the drawer",
	});
});

test("--verify-evidence names the views judged, by digest, call and image; without it the entry has none", async () => {
	const seen = (on: boolean) => async () => {
		const f = setup({ verify: true, "verify-evidence": on }, [YES]);
		await f.emit("session_start");
		await f.emit("tool_result", {
			toolName: "move",
			toolCallId: "call-7",
			isError: false,
			content: [txt("ok"), img("aW1n"), img("d3Jpc3Q=")],
		});
		await f.finish("success");
		return f.entries[0].data;
	};
	const sha = (x: string) => createHash("sha256").update(x).digest("hex");
	assert.deepEqual((await seen(true)()).views, [
		{ sha256: sha("img"), bytes: 3, mime: "image/png", call: "call-7", image: 0 },
		{ sha256: sha("wrist"), bytes: 5, mime: "image/png", call: "call-7", image: 1 },
	]);
	assert.ok(!("views" in (await seen(false)())));
	assert.ok(!JSON.stringify(await seen(true)()).includes("aW1n"), "no picture is stored again");
});

const SUB = { "verify-subgoals": true };
/** `setup` with subgoals checked, and the check as its callers make it. */
function subs(flags: Record<string, unknown>, replies: Reply[] = []) {
	const f = setup({ ...SUB, ...flags }, replies, { subgoals: () => "--progress", moves: (t) => t === "move" });
	const claim = (text: string, signal?: AbortSignal) =>
		f.v.checkSubgoal(text, "progress", f.ctx as never, signal ?? f.ctx.signal);
	return { ...f, claim };
}

test("a subgoal judged NOT complete is refused once, by its text, and never settles the finish", async () => {
	const f = subs({}, [NO, NO, YES, NO]);
	await f.emit("session_start");
	await f.observe();
	assert.deepEqual(await f.claim("open the drawer"), {
		refused: true,
		says: "the check judged it NOT complete: the bowl is beside the drawer",
	});
	// The same claim with nothing observed since: as before, and nobody is asked.
	const again = await f.claim(" Open  the drawer");
	assert.deepEqual([again.refused, again.repeated, f.asked.length], [true, true, 1]);
	await f.observe();
	assert.equal((await f.claim("open the drawer")).refused, false, "the budget is spent");
	assert.equal((await f.claim("close the drawer")).says, "the check judged it complete: the bowl is in the drawer");
	assert.equal((await f.claim("push it in")).refused, true, "another subgoal has a budget of its own");
	assert.deepEqual(f.v.result(), {
		verifier_subgoals: { checked: 4, complete: 1, refused: 2, unverified: 0, errors: 0 },
	});
	assert.deepEqual(
		f.entries.map((e) => [e.customType, e.data.subgoal, e.data.by, e.data.refusals, e.data.refused]),
		[
			[SUBGOAL_ENTRY, "open the drawer", "progress", 0, "verdict"],
			[SUBGOAL_ENTRY, "open the drawer", "progress", 1, false],
			[SUBGOAL_ENTRY, "close the drawer", "progress", 0, false],
			[SUBGOAL_ENTRY, "push it in", "progress", 0, "verdict"],
		],
	);
	assert.equal((f.entries[0].data.views as unknown[]).length, 2, "a subgoal's evidence is always kept");
	assert.deepEqual(f.costs, [0.25, 0.25, 0.25, 0.25]);
	assert.equal(await f.finish("success"), undefined, "without --verify the finish is not checked");
	// The branch gives a resumed session its counts and budgets back.
	await f.emit("session_start");
	assert.equal((f.v.result().verifier_subgoals as { checked: number }).checked, 4);
	await f.observe();
	assert.equal(f.asked.length, 4);
});

test("a resumed session has the spent budgets back", async () => {
	const f = subs({}, [NO, NO]);
	await f.emit("session_start");
	await f.observe();
	assert.equal((await f.claim("open it")).refused, true);
	await f.emit("session_start");
	await f.observe();
	assert.equal((await f.claim("open it")).refused, false);
});

test("a subgoal whose check fails is refused while the error budget lasts, then taken unverified", async () => {
	const f = subs({}, Array(6).fill(new Error("503")));
	await f.emit("session_start");
	await f.observe();
	for (let i = 0; i < MAX_ERRORS; i++) {
		const v = await f.claim("open it");
		assert.deepEqual([v.refused, v.repeated], [true, undefined], "nothing new was seen, but no verdict stands");
		assert.match(v.says, /unavailable \(503\).*report it again to retry \(this is not a NOT complete verdict\)/);
	}
	const last = await f.claim("open it");
	assert.equal(last.refused, false);
	assert.equal(last.says, "the check is unavailable (503), so it was not checked");
	assert.deepEqual(f.v.result().verifier_subgoals, {
		checked: 3,
		complete: 0,
		refused: 0,
		unverified: 3,
		errors: 2,
	});
});

test("a subgoal that nothing can judge is taken, and the reply says that it was not checked", async () => {
	const f = subs({}, ["no idea"]);
	await f.emit("session_start");
	assert.deepEqual(await f.claim("open it"), {
		refused: false,
		says: "it was not checked (no camera views yet)",
	});
	await f.observe();
	assert.match((await f.claim("open it")).says, /^it was not checked \(the check gave no verdict\)$/);
	assert.equal((f.v.result().verifier_subgoals as { unverified: number }).unverified, 2);
});

test("an abort during a subgoal's check records it and refuses nothing", async () => {
	const f = subs({}, [new Error("aborted")]);
	await f.emit("session_start");
	await f.observe();
	await assert.rejects(f.claim("open it", AbortSignal.abort()), /aborted/);
	assert.deepEqual([f.entries.length, f.entries[0].data.aborted], [1, true]);
	assert.equal((f.v.result().verifier_subgoals as { checked: number }).checked, 0);
	await f.emit("session_start");
	assert.equal((f.v.result().verifier_subgoals as { checked: number }).checked, 0, "nor when it is read back");
});

test("the subgoal's prompt asks for that part alone, and is cut at its limit", () => {
	const p = subgoalPrompt("tidy up", "open the drawer", ["left", "right"], 2, true);
	assert.match(p, /TASK: tidy up|tidy up/);
	assert.match(p, /\nSUBGOAL: open the drawer\n/);
	assert.match(p, /The rest of the task may still be open/);
	assert.doesNotMatch(p, /finished their plans/);
	assert.ok(subgoalPrompt("t", "x".repeat(MAX_SUBGOAL + 500), [], 1, false).length < MAX_SUBGOAL + 1500);
});

test("--verify-subgoals with a roles/ planner needs a model of its own for the check", () => {
	const roles = { provider: "roles" };
	assert.match(subs({}).v.configError(roles) ?? "", /needs a model of its own for the check/);
	assert.equal(subs({ "aux-model": "p/eyes" }).v.configError(roles), undefined);
	assert.equal(subs({}).v.configError({ provider: "p" }), undefined);
});

test("in units mode any view of act's is judged, and point's marked image is not", async () => {
	const f = setup({ ...SUB }, [YES, YES], {
		ownCheck: () => "--units",
		subgoals: () => "--progress",
		tools: () => ["act", "point"],
	});
	await f.emit("session_start");
	await f.observe("point", [img("marked")]);
	assert.match((await f.v.checkSubgoal("a", "progress", f.ctx as never, undefined)).says, /no camera views yet/);
	await f.observe("act", [img("a")]);
	await f.v.checkSubgoal("b", "progress", f.ctx as never, undefined);
	assert.equal(f.asked[0].images, 1);
});

test("a call that --replan-on stopped is an observation, and an operator's answer is none", async () => {
	const f = subs({ verify: true }, [NO, NO, YES]);
	await f.emit("session_start");
	await f.observe("move", [txt('{"replan":{"trigger":"stall"}}'), img("a"), img("w")]);
	assert.equal((await f.finish("success"))?.block, true, "the stop is no verdict: the views are judged");
	await f.claim("open it");
	await f.observe("ask_operator", [txt('{"answer":"yes, it is done"}')]);
	assert.equal((await f.claim("open it")).repeated, true);
	assert.equal(f.asked.length, 2);
});

test("a resumed session has the error budget back too", async () => {
	const f = subs({}, Array(8).fill(new Error("503")));
	await f.emit("session_start");
	await f.observe();
	for (let i = 0; i < MAX_ERRORS; i++) assert.equal((await f.claim("open it")).refused, true);
	await f.emit("session_start");
	await f.observe();
	assert.equal((await f.claim("open it")).refused, false);
});

test("units mode's auto check is known once the robot is up, so flags that need a check are judged then", () => {
	let checks = false;
	const { v } = setup({ "verify-refusals": "2" }, [], { ownCheck: () => "--units", unitsVerify: () => checks });
	assert.equal(v.configError(), undefined);
	assert.match(v.startError([]) ?? "", /--verify-refusals: nothing is checked in this run/);
	checks = true;
	assert.equal(v.startError([]), undefined);
	const mm = setup(SUB, [], { ownCheck: () => "--mm", subgoals: () => "--progress" });
	assert.match(mm.v.configError() ?? "", /--verify-subgoals cannot run with --mm/);
});
