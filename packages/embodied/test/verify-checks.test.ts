import assert from "node:assert/strict";
import { spawnSync } from "node:child_process";
import { mkdirSync, mkdtempSync, realpathSync, rmSync, writeFileSync } from "node:fs";
import { homedir, tmpdir } from "node:os";
import { join } from "node:path";
import test, { type TestContext } from "node:test";
import { fileURLToPath } from "node:url";
import type { ExtensionAPI } from "@earendil-works/pi-coding-agent";
import { Type } from "typebox";
import { buildReport, compositionDiff } from "../src/infra/eval-report.ts";
import { undeclarable } from "../src/infra/harness.ts";
import {
	anyReadsSimulator,
	anyReadsVerdict,
	checkFor,
	judgeByCheck,
	MAX_FILE_BYTES,
	type Predicate,
	parseVerifyChecks,
	readsSimulator,
	readVerifyChecks,
	toolsRead,
	unknownFields,
	type World,
} from "../src/infra/verify-checks.ts";
import { SUBGOAL_ENTRY, VERIFY_ENTRY } from "../src/planner/verify.ts";
import { defineRobot, RESULT_ENTRY } from "../src/robot.ts";
import { deployFlags } from "./helpers/deployment.ts";

function tmp(t: TestContext) {
	const d = realpathSync(mkdtempSync(join(tmpdir(), "verify-checks-")));
	t.after(() => rmSync(d, { recursive: true, force: true }));
	return d;
}
function put(dir: string, value: unknown, name = "checks.json") {
	const file = join(dir, name);
	writeFileSync(file, typeof value === "string" ? value : JSON.stringify(value));
	return file;
}
const one = (all: unknown[], more: Record<string, unknown> = {}) => ({ checks: [{ claim: "finish", all, ...more }] });
const parse = (v: unknown) => parseVerifyChecks(v, "f");
const world = (o: Partial<World> = {}): World => ({
	shown: [],
	poses: async () => ({}),
	solved: () => undefined,
	...o,
});
const judge = (all: unknown[], w: Partial<World> = {}, more: Record<string, unknown> = {}) =>
	judgeByCheck(parse(one(all, more)).checks[0], world(w));

test("a checks file is read whole or refused, naming what is wrong", () => {
	const v = { value: "a", min: 0 };
	const bad: [unknown, RegExp][] = [
		[[], /f: not a JSON object/],
		[{ checks: [] }, /checks is not a non-empty list/],
		[{ checks: [1] }, /checks\[0\] is not an object/],
		[{ ...one([v]), more: 1 }, /unknown key more \(known: source, checks\)/],
		[{ ...one([v]), source: 1 }, /source is not a non-empty string/],
		[{ checks: [{ claim: "start", all: [v] }] }, /claim must be finish or subgoal/],
		[one([]), /all is not a list of 1 to 32 predicates/],
		[one(Array(33).fill(v)), /all is not a list of 1 to 32/],
		[one([v], { settles: "no" }), /settles must be both or refusal/],
		[one([v], { pattern: "x" }), /pattern goes with claim subgoal/],
		[{ checks: [{ claim: "subgoal", pattern: "(", all: [v] }] }, /checks\[0\]\.pattern: /],
		[one([v], { task: {} }), /task is not an object of task fields/],
		[one([v], { task: { seed: true } }), /task\.seed is not a string or a number/],
		[one([v], { extra: 1 }), /checks\[0\]: unknown key extra/],
		[one([1]), /all\[0\] is not an object/],
		[one([{}]), /must have value, object or environment/],
		[one([{ value: "a" }]), /either equals, or min and\/or max/],
		[one([{ value: "a", equals: 1, min: 0 }]), /either equals, or min/],
		[one([{ value: "a", equals: [] }]), /equals is not a string, a number, true or false/],
		[one([{ value: "a", min: 2, max: 1 }]), /min is above max/],
		[one([{ value: "a", min: "1" }]), /min is not a finite number/],
		[one([{ value: "a", min: 1, object: "b" }]), /unknown key object/],
		[one([{ environment: "done" }]), /environment must be "success"/],
		[one([{ object: "a" }]), /must have inside, near or on/],
		[one([{ object: "a", inside: 1 }]), /inside is not \{"min", "max"\}/],
		[one([{ object: "a", inside: { min: [0, 0], max: [1, 1, 1] } }]), /inside\.min is not \[x, y, z\]/],
		[one([{ object: "a", inside: { min: [2, 0, 0], max: [1, 1, 1] } }]), /inside: min is above max/],
		[one([{ object: "a", near: "b", within: 0 }]), /within is not above 0/],
		[one([{ object: "a", near: [1], within: 1 }]), /near is not \[x, y, z\]/],
		[one([{ object: "a", on: "b", xy: 0.1, above: [1, 0] }]), /above is not \[least, most\]/],
	];
	for (const [value, why] of bad) assert.throws(() => parse(value), why);
});

test("the digest is the checks' own: not the spacing, the key order or the source", (t) => {
	const d = tmp(t);
	const a = put(d, { source: "me", checks: [{ claim: "finish", all: [{ value: "a", min: 0 }] }] }, "a.json");
	const b = put(d, '{"checks": [ {"all":[{"min":0,"value":"a"}], "settles":"both", "claim":"finish"}]}', "b.json");
	const c = put(d, one([{ value: "a", min: 1 }]), "c.json");
	assert.equal(readVerifyChecks(a).digest, readVerifyChecks(b).digest);
	assert.notEqual(readVerifyChecks(a).digest, readVerifyChecks(c).digest);
	assert.throws(() => readVerifyChecks(join(d, "none.json")), /none\.json: no such file/);
	mkdirSync(join(d, "folder"));
	assert.throws(() => readVerifyChecks(join(d, "folder")), /folder: not a file/);
	assert.throws(() => readVerifyChecks(put(d, "{", "bad.json")), /bad\.json: not JSON/);
	assert.throws(
		() => readVerifyChecks(put(d, " ".repeat(MAX_FILE_BYTES + 1), "big.json")),
		/big\.json: over \d+ bytes/,
	);
	assert.throws(() => readVerifyChecks(join(homedir(), ".pi", "x.json")), /verify checks/);
});

test("what a predicate reads decides its tier: a shown value is the planner's, a verdict wherever shown is not", () => {
	const sim = (p: Predicate) => readsSimulator(p);
	assert.equal(sim({ value: "gripper.width", min: 0 }), false);
	assert.equal(sim({ value: "abandoned", equals: false }), false);
	for (const value of ["success", "info.is_success", "terminated", "reward", "task_progress", "done", "env.is_done"])
		assert.equal(sim({ value, equals: true }), true, value);
	assert.equal(sim({ object: "a", near: "b", within: 1 }), true);
	assert.equal(sim({ environment: "success" }), true);
	const pose = parse(one([{ object: "a", near: "b", within: 1 }]));
	assert.deepEqual([anyReadsSimulator(pose), anyReadsVerdict(pose)], [true, false]);
	const verdict = parse(one([{ value: "result.success", equals: true }]));
	assert.deepEqual([anyReadsSimulator(verdict), anyReadsVerdict(verdict)], [true, true]);
	assert.equal(anyReadsSimulator(parse(one([{ value: "z", min: 0 }]))), false);
});

test("a claim is judged by the first check that fits its kind, its text and the episode's task", () => {
	const all = [{ value: "a", min: 0 }];
	const c = parse({
		checks: [
			{ claim: "subgoal", pattern: "open .* drawer", all },
			{ claim: "finish", task: { task: 3 }, all },
			{ claim: "finish", all: [{ value: "b", tool: "look", min: 0 }] },
			{ claim: "subgoal", task: { scene: "x" }, all },
		],
	});
	assert.equal(checkFor(c, { kind: "subgoal", text: "OPEN the top Drawer" }, {}), 0);
	assert.equal(checkFor(c, { kind: "subgoal", text: "close it" }, {}), -1);
	assert.equal(checkFor(c, { kind: "subgoal", text: "close it" }, { scene: "x" }), 3);
	assert.equal(checkFor(c, { kind: "finish" }, { task: "3" }), 1);
	assert.equal(checkFor(c, { kind: "finish" }, { task: "4" }), 2);
	assert.deepEqual(unknownFields(c, ["task"]), ["scene"]);
	assert.deepEqual(toolsRead(c), ["look"]);
});

test("a shown value: the newest result that has it, its bounds, and nothing without one", async () => {
	const shown = [
		{ tool: "look", call: "1", json: { g: { w: 0.01 }, s: "open" } },
		{ tool: "read", call: "2", json: { g: { w: 0.05 } } },
	];
	const p = (over: Record<string, unknown>) => ({ value: "g.w", ...over });
	const yes = await judge([p({ min: 0.04 })], { shown });
	assert.deepEqual(yes, {
		complete: true,
		reason: "holds: g.w >= 0.04",
		readings: [{ check: "g.w >= 0.04", reads: "shown", holds: true, read: 0.05, call: "2" }],
	});
	const no = await judge([p({ tool: "look", min: 0.04, max: 0.06, name: undefined })], { shown });
	assert.equal(no.complete, false);
	assert.equal(no.reason, "does not hold: look g.w >= 0.04 and <= 0.06 (read 0.01)");
	assert.equal((await judge([p({ max: 0.05 })], { shown })).complete, true, "a bound is included");
	assert.equal((await judge([p({ min: 0.05 })], { shown })).complete, true, "at either end");
	assert.equal((await judge([{ value: "s", equals: "open" }], { shown })).complete, true);
	assert.equal((await judge([{ value: "s", equals: "shut" }], { shown })).complete, false);
	const word = await judge([{ value: "s", min: 0 }], { shown });
	assert.deepEqual([word.complete, word.readings[0].why], [undefined, "it is no number"]);
	const none = await judge([{ value: "g.constructor", equals: 1 }], { shown });
	assert.deepEqual([none.complete, none.readings[0].holds], [undefined, null]);
});

test("poses: inside, near and on, with no number of the simulator's in the reason", async () => {
	const at = { cup: { pos: [0.1, 0, 0.5] }, plate: { pos: [0.1, 0.03, 0.45] }, odd: { pos: [1, 2] } };
	const asked: string[][] = [];
	const poses = async (names: string[]) => {
		asked.push(names);
		return at as Record<string, { pos?: unknown }>;
	};
	const is = async (p: unknown) => (await judge([p], { poses })).complete;
	assert.equal(await is({ object: "cup", inside: { min: [0, 0, 0.5], max: [0.1, 0, 1] } }), true);
	assert.equal(await is({ object: "cup", inside: { min: [0, 0, 0.51], max: [1, 1, 1] } }), false);
	assert.equal(await is({ object: "cup", near: [0.1, 0, 0.4], within: 0.11 }), true);
	assert.equal(await is({ object: "cup", near: "plate", within: 0.05 }), false);
	assert.equal(await is({ object: "cup", on: "plate", xy: 0.04, above: [0, 0.1] }), true);
	assert.equal(await is({ object: "cup", on: "plate", xy: 0.02, above: [0, 0.1] }), false, "beside it");
	assert.equal(await is({ object: "cup", on: "plate", xy: 0.04, above: [0.06, 0.1] }), false, "too low");
	assert.equal(await is({ object: "cup", on: "plate", xy: 0.04, above: [0, 0.04] }), false, "too high");
	assert.equal(await is({ object: "odd", near: "cup", within: 9 }), undefined);
	assert.equal(await is({ object: "cup", near: "odd", within: 9 }), undefined);
	assert.deepEqual(asked[0], ["cup"]);
	assert.deepEqual(asked[3], ["cup", "plate"]);
	const no = await judge([{ object: "cup", near: "plate", within: 0.05 }], { poses });
	assert.equal(no.reason, "does not hold: cup near plate");
	assert.deepEqual(no.readings[0].read, [at.cup.pos, at.plate.pos]);
	const down = await judge([{ object: "cup", near: "plate", within: 1 }], {
		poses: async () => {
			throw new Error("no such object");
		},
	});
	assert.deepEqual([down.complete, down.readings[0].why], [undefined, "no such object"]);
});

test("one that fails settles a claim, an unreadable one does not, and a necessary check never completes it", async () => {
	const holds = { value: "a", equals: 1 };
	const fails = { value: "a", equals: 2, name: "the lid is shut" };
	const blank = { value: "b", equals: 1 };
	const w = { shown: [{ tool: "look", json: { a: 1 } }] };
	assert.equal((await judge([blank, fails], w)).complete, false);
	assert.equal((await judge([blank, fails], w)).reason, "does not hold: the lid is shut (read 1)");
	assert.equal((await judge([holds, blank], w)).complete, undefined);
	assert.equal((await judge([holds], w, { settles: "refusal" })).complete, undefined);
	assert.equal((await judge([fails], w, { settles: "refusal" })).complete, false);
	const env = [{ environment: "success" }];
	assert.equal((await judge(env, { solved: () => true })).complete, true);
	assert.equal((await judge(env, { solved: () => false })).reason, "does not hold: the environment's success");
	assert.equal((await judge(env)).complete, undefined);
});

// ---------------------------------------------------------------------------
// Through defineRobot

const YES = '{"complete":true,"reason":"it is there"}';
const NO = '{"complete":false,"reason":"it is beside it"}';
/** A toy simulator with one camera, a `move`, and `ground_truth_poses` under --privileged. */
async function toy(
	values: Record<string, unknown>,
	replies: string[] = [],
	o: { cup?: number[]; solved?: boolean; views?: boolean; truth?: boolean } = {},
) {
	const handlers = new Map<string, ((e: any, c: any) => any)[]>();
	const flags: Record<string, unknown> = {};
	const given = deployFlags(values);
	const entries: { type: string; data: any }[] = [];
	const tools = new Map<string, any>();
	const notes: string[] = [];
	const asked: string[] = [];
	let active: string[] = [];
	const pi = {
		on: (name: string, fn: any) => handlers.set(name, [...(handlers.get(name) ?? []), fn]),
		registerFlag: (name: string, spec: { default?: unknown }) => {
			flags[name] = name in given ? given[name] : spec.default;
		},
		getFlag: (name: string) => (name in flags ? flags[name] : given[name]),
		registerProvider: () => {},
		registerTool: (tool: any) => tools.set(tool.name, tool),
		registerCommand: () => {},
		setActiveTools: (names: string[]) => {
			active = names;
		},
		getActiveTools: () => active,
		getThinkingLevel: () => "off",
		appendEntry: (type: string, data: any) => entries.push({ type, data }),
		events: { emit: () => {}, on: () => () => {} },
	} as unknown as ExtensionAPI;
	const ctx = {
		hasUI: false,
		cwd: "/",
		model: { provider: "p", id: "m", reasoning: false },
		modelRegistry: {
			find: (provider: string, id: string) => ({ provider, id, reasoning: false }),
			streamSimple: (_m: unknown, c: any) => ({
				result: async () => {
					asked.push(c.messages[0].content.find((x: any) => x.type === "text").text);
					const text = replies.shift();
					if (text === undefined) throw new Error("no reply left");
					return { stopReason: "stop", content: [{ type: "text", text }], usage: { cost: { total: 0 } } };
				},
			}),
		},
		sessionManager: { getBranch: () => [], getSessionId: () => "s" },
		abort: () => {},
		shutdown: () => {},
	};
	const error = console.error;
	console.error = (...a: unknown[]) => notes.push(a.map(String).join(" "));
	const quietly = async <T>(run: () => Promise<T>) => {
		console.error = (...a: unknown[]) => notes.push(a.map(String).join(" "));
		try {
			return await run();
		} finally {
			console.error = error;
			process.exitCode = undefined;
		}
	};
	const emit = async (name: string, e: Record<string, unknown> = {}) => {
		let out: any;
		for (const fn of handlers.get(name) ?? []) {
			out = (await fn({ type: name, ...e }, ctx)) ?? out;
			if (out?.block) return out;
		}
		return out;
	};
	await quietly(async () => {
		const robot = defineRobot(pi, {
			name: "toy",
			task: ["task", "seed"],
			keepImages: 1,
			prompt: () => "TOY PROMPT",
			start: async () => ["move", "finish"],
			result: () => ({}),
			status: () => ({ solved: o.solved ?? false }),
			...(o.views === false ? {} : { vdm: { views: 1 } }),
			...(o.truth === false
				? {}
				: { groundTruth: async () => ({ frame: "world", poses: { cup: { pos: o.cup ?? [0, 0, 0] } } }) }),
			finish: {
				description: "finish",
				parameters: Type.Object({ status: Type.String(), summary: Type.String() }),
				result: (p: any) => ({ content: [{ type: "text", text: p.status }], details: p }),
			},
		} as any);
		robot.tool("move", "Move.", Type.Object({}), async () => ({ content: [], details: {} }));
		await emit("session_start");
	});
	let n = 0;
	return {
		notes,
		asked,
		active: () => active,
		tools,
		refused: notes.find((l) => l.includes("[toy] unavailable")),
		look: (json: unknown) =>
			emit("tool_result", {
				toolName: "move",
				toolCallId: `c${++n}`,
				isError: false,
				input: {},
				content: [
					{ type: "text", text: JSON.stringify(json) },
					{ type: "image", data: "aW1n", mimeType: "image/png" },
				],
			}),
		finish: () =>
			emit("tool_call", { toolName: "finish", toolCallId: "f", input: { status: "success", summary: "" } }),
		update: (subtasks: unknown[]) =>
			tools.get("update_progress").execute("u", { subtasks }, undefined, undefined, ctx),
		of: (type: string) => entries.filter((e) => e.type === type).map((e) => e.data),
		result: () =>
			quietly(async () => {
				await emit("agent_start");
				await emit("session_shutdown");
				return entries.find((e) => e.type === RESULT_ENTRY)?.data;
			}),
	};
}
const GRIP = one([{ value: "gripper", min: 0.04, name: "the gripper is open" }]);
const ON = one([{ object: "cup", near: [0, 0, 0], within: 0.1 }]);
const CELL = { task: "a", seed: "1" };

test("a robot's run: a predicate settles the finish without the model, and an unread one leaves it to the model", async (t) => {
	const d = tmp(t);
	const f = await toy({ ...CELL, verify: true, "verify-checks": put(d, GRIP) }, [YES]);
	assert.equal(f.refused, undefined, f.notes.join("\n"));
	await f.look({ gripper: 0.01 });
	assert.match((await f.finish()).reason, /NOT complete \(does not hold: the gripper is open \(read 0\.01\)\)/);
	assert.equal(f.asked.length, 0);
	// A motion since: what was shown before it is not read again.
	await f.look({ other: 1 });
	assert.equal(await f.finish(), undefined);
	assert.equal(f.asked.length, 1);
	const [first, second] = f.of(VERIFY_ENTRY);
	assert.deepEqual([first.judge, first.check, first.refused, first.readings[0].call], ["checks", 0, "verdict", "c1"]);
	assert.deepEqual([second.judge, second.model, second.readings[0].holds], ["model", "p/m", null]);
	const r = await f.result();
	assert.match(r.context_version.verify_checks_digest, /^[0-9a-f]{64}$/);
	assert.deepEqual([r.privileged === true, r.modules.includes("obs/gt_poses")], [false, false]);
	assert.ok(r.modules.includes("loop/verifier"));
	assert.equal(r.verifier_refusals, 1);
});

test("the simulator's state needs --privileged, which marks the run; its verdict is a module of its own", async (t) => {
	const d = tmp(t);
	const poses = { ...CELL, verify: true, "verify-checks": put(d, ON) };
	const env = { ...CELL, verify: true, "verify-checks": put(d, one([{ environment: "success" }]), "env.json") };
	const shown = put(d, one([{ value: "info.success", equals: true }]), "shown.json");
	for (const flags of [poses, env, { ...env, "verify-checks": shown }])
		assert.match((await toy(flags)).refused ?? "", /that needs --privileged, which marks the run/);
	assert.match((await toy({ ...poses, privileged: true }, [], { truth: false })).refused ?? "", /needs --privileged/);
	const far = await toy({ ...poses, privileged: true }, [], { cup: [0.123, 1, 0] });
	assert.equal(far.refused, undefined, far.notes.join("\n"));
	const no = await far.finish();
	assert.match(no.reason, /does not hold: cup near its place\)/);
	assert.doesNotMatch(no.reason, /0\.123/);
	assert.deepEqual(far.of(VERIFY_ENTRY)[0].readings[0].read[0], [0.123, 1, 0]);
	const r = await far.result();
	assert.equal(r.privileged, true);
	assert.deepEqual(
		["obs/gt_poses", "obs/success_query"].map((m) => r.modules.includes(m)),
		[true, false],
	);
	const solved = await toy({ ...env, privileged: true }, [], { solved: true });
	assert.equal(await solved.finish(), undefined);
	assert.ok((await solved.result()).modules.includes("obs/success_query"));
	assert.match((await (await toy({ ...env, privileged: true })).finish()).reason, /the environment's success/);
});

test("a configuration the check cannot honour stops the start", async (t) => {
	const d = tmp(t);
	const on = { ...CELL, verify: true };
	const checks = put(d, GRIP);
	const cases: [Record<string, unknown>, RegExp, Record<string, unknown>?][] = [
		[{ "verify-checks": checks }, /^.*--verify-checks: nothing is checked in this run/],
		[{ "verify-refusals": "2", "verify-evidence": true }, /--verify-refusals, --verify-evidence: nothing is checked/],
		[{ verify: true, "verify-refusals": "many" }, /--verify-refusals many: must be a whole number from 0 to 20/],
		[{ verify: true, "verify-refusals": "21" }, /must be a whole number from 0 to 20/],
		[{ "verify-subgoals": true }, /--verify-subgoals has nothing to check/],
		[{ "verify-subgoals": true, progress: true }, /needs toy to declare its camera views/, { views: false }],
		[{ ...on, "verify-checks": join(d, "none.json") }, /--verify-checks: .*none\.json: no such file/],
		[
			{ ...on, "verify-checks": put(d, one([{ value: "a", min: 0 }], { task: { scene: "1" } }), "s.json") },
			/no task field of this robot: scene \(it has task, seed\)/,
		],
		[
			{ ...on, "verify-checks": put(d, one([{ value: "a", tool: "touch", min: 0 }]), "t.json") },
			/reads the results of touch, which is no tool of the robot in this run/,
		],
	];
	for (const [flags, why, o] of cases) assert.match((await toy({ ...CELL, ...flags }, [], o)).refused ?? "", why);
});

test("the progress list through a robot: a refused item stays doing, and a run without the flags says nothing of it", async () => {
	const f = await toy({ ...CELL, progress: true, "verify-subgoals": true }, [NO, YES]);
	assert.equal(f.refused, undefined, f.notes.join("\n"));
	assert.match(f.tools.get("update_progress").description, /checked against the camera views/);
	await f.look({});
	const item = [{ text: "put the cup down", status: "done" }];
	assert.match((await f.update(item)).content[0].text, /\[>\] 1\. put the cup down\nNot marked done: 1\. the check/);
	await f.look({});
	assert.match(
		(await f.update(item)).content[0].text,
		/\[x\] 1\. put the cup down\nMarked done: 1\. the check judged/,
	);
	assert.match(f.asked[0], /SUBGOAL: put the cup down/);
	assert.equal(f.of(SUBGOAL_ENTRY).length, 2);
	const r = await f.result();
	assert.deepEqual(r.verifier_subgoals, { checked: 2, complete: 1, refused: 1, unverified: 0, errors: 0 });
	assert.ok(r.modules.includes("loop/verifier"));
	const off = await toy({ ...CELL, progress: true });
	assert.doesNotMatch(off.tools.get("update_progress").description, /checked against the camera/);
	assert.equal((await off.update(item)).content[0].text, "Progress 1/1 done:\n[x] 1. put the cup down");
	const plain = await off.result();
	assert.ok(!("verifier_subgoals" in plain) && !("verify_checks_digest" in plain.context_version));
	assert.ok(!plain.modules.includes("loop/verifier"));
});

const FLAGS = ["verify-subgoals", "verify-refusals", "verify-checks", "verify-evidence"];
function evalDir(t: TestContext, r: Record<string, unknown>) {
	const d = tmp(t);
	mkdirSync(join(d, "cell"));
	put(join(d, "cell"), { ...r, status: "success" }, "result.json");
	return d;
}

test("the report, a resumed eval and a harness know the flags; a result from before them is as one without them", async (t) => {
	const d = tmp(t);
	const run = async (flags: Record<string, unknown>) => (await toy({ ...CELL, verify: true, ...flags })).result();
	const report = (r: Record<string, unknown>) => buildReport(evalDir(t, r));
	const plain = await run({});
	const params = Object.fromEntries(Object.entries(plain.params).filter(([k]) => !FLAGS.includes(k)));
	assert.equal(Object.keys(plain.params).length - Object.keys(params).length, FLAGS.length);
	assert.equal(JSON.stringify(report(plain)), JSON.stringify(report({ ...plain, params })));
	const base = report(plain).composition;
	const [a, moved, other] = [
		await run({ "verify-checks": put(d, GRIP, "a.json") }),
		await run({ "verify-checks": put(d, GRIP, "b.json") }),
		await run({ "verify-checks": put(d, one([{ value: "gripper", min: 0.05 }]), "c.json") }),
	].map((r) => report(r).composition);
	assert.deepEqual(compositionDiff(a, moved), {}, "the same checks at another path");
	assert.deepEqual(Object.keys(compositionDiff(a, other)), ["verify_checks"]);
	assert.deepEqual(Object.keys(compositionDiff(base, a)), ["verify_checks"]);
	for (const [k, v] of [
		["verify-refusals", "3"],
		["verify-evidence", true],
	] as const)
		assert.deepEqual(compositionDiff(base, report(await run({ [k]: v })).composition), { params: [k] });

	const script = fileURLToPath(new URL("../src/scripts/params-match.mjs", import.meta.url));
	const match = (r: Record<string, unknown>, args: string[]) =>
		spawnSync(process.execPath, [script, put(d, r, "result.json")], {
			encoding: "utf8",
			env: { ...process.env, PI_ARGS_JSON: JSON.stringify(args) },
		});
	const file = join(d, "a.json");
	const ran = {
		params: { "verify-checks": file },
		params_default: { "verify-checks": "" },
		context_version: { verify_checks_digest: readVerifyChecks(file).digest },
	};
	assert.equal(match(ran, ["--verify-checks", file]).status, 0);
	assert.equal(match(ran, []).status, 2);
	put(d, ON, "a.json");
	assert.match(match(ran, ["--verify-checks", file]).stderr, /ran checks of digest [0-9a-f]{64}, now [0-9a-f]{64}/);
	const old = { params: { verify: true }, params_default: { verify: false } };
	assert.equal(match(old, ["--verify"]).status, 0);
	for (const more of [["--verify-subgoals"], ["--verify-refusals", "2"], ["--verify-evidence"]])
		assert.equal(match(old, ["--verify", ...more]).status, 2, more.join(" "));

	assert.match(undeclarable("verify-checks") ?? "", /^it belongs to the evaluation/);
	for (const name of FLAGS.filter((n) => n !== "verify-checks")) assert.equal(undeclarable(name), undefined, name);
});
