import assert from "node:assert/strict";
import { createHash } from "node:crypto";
import { existsSync, mkdirSync, mkdtempSync, readdirSync, readFileSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { test } from "node:test";
import type { ExtensionAPI } from "@earendil-works/pi-coding-agent";
import { Type } from "typebox";
import {
	type Helper,
	ORACLE_MAX_CALLS,
	ORACLE_TIMEOUT_S,
	oracleRefs,
	oracleTierHint,
	type RunResult,
	rehearsals,
	renderHelpers,
	renderPrimitives,
	type ToolDoc,
} from "../src/modes/code/index.ts";
import type { UnitsSpec } from "../src/modes/units/index.ts";
import { failed } from "../src/planner/critic.ts";
import { codeApiReply } from "./helpers/code-api.ts";

// The toy robot's primitive manifest (./fixtures/manifests/toy.json).
process.env.PI_EMBODIED_MANIFESTS = new URL("./fixtures/manifests/", import.meta.url).pathname;

import { defineRobot, RESULT_ENTRY } from "../src/robot.ts";
import { deployFlags } from "./helpers/deployment.ts";
import { fakePerception } from "./helpers/fake-perception.ts";

const SAM3 = await fakePerception();

type Handler = (event: any, ctx: any) => unknown;

/** A stub pi that runs handlers in registration order and records flags, tools and entries. */
function fakePi(flagValues: Record<string, unknown> = {}, hasUI = true, confirm = async () => true) {
	flagValues = deployFlags({ sam3: SAM3, ...flagValues });
	const handlers = new Map<string, Handler[]>();
	const flags: Record<string, unknown> = {};
	const tools = new Map<string, any>();
	const entries: { type: string; data: any }[] = [];
	let active: string[] = [];
	const pi = {
		on: (name: string, fn: Handler) => handlers.set(name, [...(handlers.get(name) ?? []), fn]),
		registerFlag: (name: string, o: { default?: unknown }) => {
			flags[name] = name in flagValues ? flagValues[name] : o.default;
		},
		getFlag: (name: string) => flags[name],
		registerTool: (t: any) => tools.set(t.name, t),
		registerCommand: () => {},
		setActiveTools: (names: string[]) => {
			active = names;
		},
		getActiveTools: () => active,
		appendEntry: (type: string, data: any) => entries.push({ type, data }),
		events: { emit: () => {}, on: () => () => {} },
	} as unknown as ExtensionAPI;
	const confirmed: string[] = [];
	const stderr: string[] = [];
	let shutdown = false;
	const ctx = {
		hasUI,
		ui: {
			notify: (m: string) => stderr.push(m),
			confirm: async (_title: string, message: string) => {
				confirmed.push(message);
				return confirm();
			},
		},
		shutdown: () => {
			shutdown = true;
		},
		sessionManager: { getBranch: () => [] },
	};
	async function emit(name: string, event: Record<string, unknown> = {}) {
		let result: any;
		for (const fn of handlers.get(name) ?? []) {
			const r: any = await fn({ type: name, ...event }, ctx);
			if (r !== undefined) result = r;
		}
		return result;
	}
	const run = async (name: string, params: unknown, signal?: AbortSignal) =>
		(await tools.get(name).execute("id", params, signal, undefined, ctx)) as any;
	return { pi, flags, tools, entries, emit, run, confirmed, stderr, active: () => active, stopped: () => shutdown };
}

const HELPERS: Helper[] = [{ name: "normalize_vector", signature: "(v)", doc: "v / |v|" }];
const VALUE_MAP: Helper[] = [{ name: "value_map", signature: "(lo, hi, cell: float = 0.02)", doc: "A value map over the box." }]; // biome-ignore format: one line

/** A fake env server: `code.api` answers with API (+ helpers, + ground truth when privileged); `code.run` with `answer`. */
function fakeEnv(
	answer: (kwargs: Record<string, unknown>) => Partial<RunResult> | Promise<Partial<RunResult>>,
	codeApi?: () => unknown,
) {
	const calls: { method: string; kwargs: Record<string, unknown>; signal?: AbortSignal }[] = [];
	let interrupts = 0;
	/** While set, `code.run` waits in the client's queue (behind another call) until it resolves. */
	const queue: { hold?: Promise<void>; preflight?: Record<string, unknown> | Error; tools?: Error; helpers?: Error; docs?: ToolDoc[]; recorded?: (start: number, count: number) => unknown } = {}; // biome-ignore format: one line
	const rpc = {
		interrupt: async () => {
			interrupts++;
		},
		call: async <T>(
			method: string,
			kwargs: Record<string, unknown> = {},
			_t?: number,
			_a?: unknown[],
			signal?: AbortSignal,
			onSent?: () => void,
		): Promise<T> => {
			if (method === "code.run" && queue.hold) {
				await queue.hold;
				// RpcClient: a call released while it waited is never sent.
				if (signal?.aborted)
					throw new Error("code.run: aborted waiting for env.step, which the server is still running");
			}
			onSent?.();
			calls.push({ method, kwargs, signal });
			if (method === "code.api") return (codeApi?.() ?? codeApiReply("toy", kwargs.tier as string | undefined)) as T;
			if (method === "code.helpers") {
				if (queue.helpers) throw queue.helpers;
				return (kwargs.group === "value_map" ? VALUE_MAP : HELPERS) as T;
			}
			if (method === "code.preflight") {
				if (queue.preflight instanceof Error) throw queue.preflight;
				return (queue.preflight ?? { isolated: true, error: null }) as T;
			}
			if (method === "code.tools") {
				if (queue.tools) throw queue.tools;
				// As services/.../utils/tool_check.py describes a harness's tools.
				const sent = kwargs.tools as { name: string; sha256: string }[];
				return (queue.docs ?? []).concat(sent.filter((s) => !queue.docs?.some((d) => d.name === s.name)).map(({ name, sha256 }) => ({ name, signature: `${name}(v, k=2)`, doc: `Doc of ${name}.\nMore.`, sha256 })) as ToolDoc[]) as T; // biome-ignore format: one line
			}
			if (method === "code.run")
				return {
					status: "ran",
					stdout: "",
					stderr: "",
					traceback: null,
					error: null,
					result: null,
					calls: [],
					n_calls: 0,
					move_m: 0,
					ms: 1,
					...(await answer(kwargs)),
				} as T;
			if (method === "code.recorded" && queue.recorded)
				return queue.recorded(Number(kwargs.start), Number(kwargs.count)) as T;
			throw new Error(`unexpected ${method}`);
		},
	};
	return { rpc, calls, interrupts: () => interrupts, queue };
}

const UNITS: UnitsSpec = {
	vectors: {
		MV_FWD: [1, 0, 0],
		MV_BACK: [-1, 0, 0],
		MV_LEFT: [0, -1, 0],
		MV_RIGHT: [0, 1, 0],
		MV_UP: [0, 0, 1],
		MV_DOWN: [0, 0, -1],
	},
	stepM: 0.02,
	apply: async () => ({ content: [], details: {} }),
};

/** A toy robot with code mode; `observe` absorbs the run and returns an image. */
async function toyRobot(
	flags: Record<string, unknown>,
	o: {
		answer?: (kwargs: Record<string, unknown>) => Partial<RunResult> | Promise<Partial<RunResult>>;
		real?: boolean;
		units?: boolean;
		hasUI?: boolean;
		confirm?: () => Promise<boolean>;
		ended?: boolean;
		/** `observe` fails on an aborted signal, as a robot's image calls do. */
		observeNeedsSignal?: boolean;
		/** Override the server's code.api reply. */
		codeApi?: () => unknown;
		/** What the env's `code.preflight` answers (an Error: the call is rejected with it). */
		preflight?: Record<string, unknown> | Error;
		/** The env's `code.tools` is rejected with this. */
		tools?: Error;
		/** The env's own descriptions of these tools, in place of the plain ones. */
		docs?: ToolDoc[];
		/** The env's `code.helpers` is rejected with this. */
		helpers?: Error;
		/** The fixture manifest (default toy: high and low tiers). */
		manifest?: string;
		/** The robot has a Flywheel recorder; the env hands back a program's steps with this. */
		recorded?: (start: number, count: number) => unknown;
		/** With `recorded`: the robot does not give the recorder a program's steps. */
		unrecorded?: boolean;
		/** RobotSpec.capabilities (default: none). */
		/** The robot's tools (default move_to and segment). */
		start?: string[];
		has?: (capability: string) => boolean;
	} = {},
) {
	const f = fakePi(flags, o.hasUI ?? true, o.confirm);
	const env = fakeEnv(o.answer ?? (() => ({})), o.codeApi);
	if (o.preflight) env.queue.preflight = o.preflight;
	if (o.tools) env.queue.tools = o.tools;
	if (o.helpers) env.queue.helpers = o.helpers;
	if (o.docs) env.queue.docs = o.docs;
	env.queue.recorded = o.recorded;
	const observed: RunResult[] = [];
	const robot = defineRobot(f.pi, {
		name: "toy",
		...(flags.privileged === true ? { groundTruth: async () => ({}) } : {}),
		...(o.recorded
			? { flywheel: { spec: { robot: "toy", images: {}, state: 1, action: 1 }, select: () => "t" } }
			: {}),
		manifest: o.manifest ?? "toy",
		task: [],
		keepImages: 2,
		start: async () => {
			robot.fly?.reset(
				{ images: {}, state: [0] },
				{ path: ["t", "seed_0"], metadata: { seed: 0, task_language: "x" } },
			);
			return o.start ?? ["move_to", "segment"];
		},
		prompt: () => "ROBOT PROMPT",
		result: () => ({}),
		...(o.has ? { capabilities: o.has } : {}),
		...(o.units ? { units: UNITS } : {}),
		...(o.real ? { operator: { step: () => 0 } } : {}),
		code: {
			rpc: () => env.rpc,
			instruction: () => "put the cube in the bowl",
			refuse: () => (o.ended ? "Episode already ended." : undefined),
			real: o.real,
			...(o.recorded && !o.unrecorded
				? {
						recorded: (steps: Record<string, unknown>[]) => {
							for (const t of steps)
								robot.fly?.transition([Number(t.n)], { images: {}, state: [Number(t.n)] }, 0, false, false);
						},
					}
				: {}),
			observe: async (r, signal) => {
				observed.push(r);
				if (o.observeNeedsSignal && signal?.aborted) throw new Error("env.raw_obs: aborted");
				return {
					content: [
						{ type: "text", text: JSON.stringify({ step: r.steps }) },
						{ type: "image", data: "img", mimeType: "image/png" },
					],
					details: { step: r.steps },
				};
			},
		},
		finish: {
			description: "finish",
			parameters: Type.Object({ status: Type.String(), summary: Type.String() }),
			result: (p) => ({ content: [{ type: "text", text: p.status }], details: p }),
		},
	});
	await f.emit("session_start");
	// A refused start without a UI sets pi's exit code (fail closed); this process is the test runner.
	process.exitCode = undefined;
	return { ...f, env, observed };
}

test("--code=true leaves only run_code and finish, fetches the tier's API and renders the code prompt", async () => {
	const f = await toyRobot({ code: true });
	assert.deepEqual(f.active(), ["run_code", "finish"]);
	assert.deepEqual(
		f.env.calls.map((c) => [c.method, c.kwargs]),
		[
			["code.api", { tier: "high" }],
			["code.preflight", {}],
		],
	);
	const prompt = (await f.emit("before_agent_start")).systemPrompt as string;
	assert.match(prompt, /^You control a robot arm by writing Python programs/);
	assert.match(prompt, /TASK: put the cube in the bowl/);
	assert.match(prompt, /You are perception-isolated: object coordinates are never given/, "without --privileged");
	assert.match(
		prompt,
		/PRIMITIVES \(high tier\):\ndef move_to\(xyz: vec3, gripper: number = None\):\n {4}Servo to xyz\.\n\n {4}Args:\n {8}xyz \(vec3\): target/,
	);
	assert.match(prompt, / {8}gripper \(number, optional\): -1 opens, \+1 closes\n\n {4}Moves the robot\./);
	assert.match(prompt, /def get_state\(\):\n {4}Proprioception\./);
	assert.doesNotMatch(prompt, /move_delta|ground_truth_poses/, "only the tier's primitives");
	assert.match(prompt, /timeout of 60 s .* at most 50 primitive calls, at most 3 m/);
	assert.doesNotMatch(prompt, /HELPERS/);
	assert.doesNotMatch(prompt, /ROBOT PROMPT/);
	assert.doesNotMatch(prompt, /\[\/?\w+\]/, "no section markers left");
	const tool = f.tools.get("run_code");
	assert.match(tool.description, /high tier.*move_to, get_state/);
	assert.match(JSON.stringify(tool.parameters), /timeout_s/);
});

test("--code=both adds run_code to the robot's tools and appends the code section; off registers nothing", async () => {
	const both = await toyRobot({ code: "both", "code-api": "low", "code-helpers": true });
	assert.deepEqual(both.active(), ["move_to", "segment", "run_code"]);
	assert.deepEqual(
		both.env.calls.map((c) => [c.method, c.kwargs]),
		[
			["code.api", { tier: "low" }],
			["code.preflight", {}],
			["code.helpers", {}],
		],
	);
	const prompt = (await both.emit("before_agent_start")).systemPrompt as string;
	assert.match(prompt, /^ROBOT PROMPT\n\n# Code mode\n/);
	assert.match(prompt, /PRIMITIVES \(low tier\):\ndef move_delta\(dxyz: vec3\):/);
	assert.match(prompt, / {4}Example:\n {8}move_delta\(\[0, 0, 0\.05\]\)/, "the low tier shows the examples");
	assert.doesNotMatch(prompt, /def move_to/);
	assert.match(prompt, /HELPERS .*\ndef normalize_vector\(v\):\n {4}v \/ \|v\|/);
	assert.match(both.tools.get("run_code").description, /low tier.*move_delta and the numpy helpers/);
	assert.doesNotMatch(prompt, /one `run_code` call per reply/);
	const off = await toyRobot({});
	assert.deepEqual(off.active(), ["move_to", "segment"]);
	assert.equal(off.tools.has("run_code"), false, "off: no run_code registered");
	assert.equal(off.env.calls.length, 0, "off: the env is never asked for code.api");
	// Off, the prompt is the robot's, closed by the shared closed-loop rules (../src/closed-loop.md).
	assert.match((await off.emit("before_agent_start")).systemPrompt, /^ROBOT PROMPT\n\n## Closed-loop rules\n/);
});

test("run_code passes the code, the clamped timeout and the limits, and reports the run before the observation", async () => {
	let seen: Record<string, unknown> = {};
	const f = await toyRobot(
		{ code: true, "code-timeout": "30", "code-max-calls": "7", "code-max-move": "1.5" },
		{
			answer: (kw) => {
				seen = kw;
				return {
					stdout: "hi\n",
					result: { pos: [1, 2] },
					calls: [{ name: "move_to" }],
					n_calls: 1,
					move_m: 0.2,
					steps: 12,
				};
			},
		},
	);
	const r = await f.run("run_code", { code: "RESULT = move_to([1, 2, 3])", timeout_s: 100 });
	assert.deepEqual(seen, {
		code: "RESULT = move_to([1, 2, 3])",
		timeout_s: 30,
		tier: "high",
		max_calls: 7,
		max_move_m: 1.5,
		helpers: false,
	});
	assert.equal(r.details.status, "ran");
	assert.equal(r.details.step, 12, "the robot absorbed the run");
	assert.equal(r.details.run.stdout, "hi\n");
	assert.match(r.content[0].text, /^run_code: \{\n "status": "ran"/);
	assert.match(r.content[0].text, /"pos": \[\n {3}1,\n {3}2\n {2}\]/);
	assert.equal(r.content[1].text, '{"step":12}');
	assert.equal(r.content[2].type, "image", "the latest camera image follows, like a motion tool's");
	assert.equal(f.observed.length, 1);
	// The default timeout is 60 s or the cap, whichever is smaller.
	await f.run("run_code", { code: "pass" });
	assert.equal(seen.timeout_s, 30);
});

test("error and timeout runs keep their status, error and traceback; a refused episode does not reach the env", async () => {
	const f = await toyRobot(
		{ code: true },
		{
			answer: (kw) =>
				String(kw.code).includes("loop")
					? { status: "timeout", error: "the program ran past its 60 s timeout and was killed", stop_issued: true }
					: {
							status: "error",
							error: "KeyError: 'x'",
							traceback: "File \"<run_code>\", line 1\nKeyError: 'x'",
							limit: "max_calls",
						},
		},
	);
	const err = await f.run("run_code", { code: "raise KeyError('x')" });
	assert.equal(err.details.status, "error");
	assert.match(err.content[0].text, /"error": "KeyError: 'x'"/);
	assert.match(err.content[0].text, /"traceback": "File/);
	assert.match(err.content[0].text, /"limit": "max_calls"/);
	const out = await f.run("run_code", { code: "while True: loop" });
	assert.equal(out.details.status, "timeout");
	assert.match(out.content[0].text, /killed/);
	const ended = await toyRobot({ code: true }, { ended: true });
	const r = await ended.run("run_code", { code: "pass" });
	assert.equal(r.details.status, "error");
	assert.match(r.content[0].text, /Episode already ended/);
	assert.equal(ended.env.calls.filter((c) => c.method === "code.run").length, 0);
});

test("pi's abort stops the server's run but waits for its result, so the steps it took are absorbed", async () => {
	const ac = new AbortController();
	const f = await toyRobot(
		{ code: true },
		{
			answer: async () => {
				ac.abort(); // the operator aborts while the program runs
				await new Promise((r) => setTimeout(r, 20));
				return { status: "error", cancelled: true, steps: 7, success_step: 3 };
			},
		},
	);
	const r = await f.run("run_code", { code: "pass" }, ac.signal);
	const run = f.env.calls.find((c) => c.method === "code.run");
	assert.equal(run?.signal?.aborted, false, "the sent call is not abandoned");
	assert.equal(f.env.interrupts(), 1, "the server was told to stop");
	assert.equal(r.details.status, "error");
	assert.equal(r.details.run.cancelled, true);
	assert.equal(f.observed[0]?.steps, 7, "the effects before the stop are absorbed");
	// An abort that already happened: nothing runs.
	const g = await toyRobot({ code: true });
	const done = new AbortController();
	done.abort();
	const out = await g.run("run_code", { code: "pass" }, done.signal);
	assert.equal(g.env.calls.filter((c) => c.method === "code.run").length, 0);
	assert.match(out.content[0].text, /aborted before it ran/);
});

test("--privileged asks for the ground-truth primitive and the prompt says so", async () => {
	const f = fakePi({ code: true, privileged: true });
	const env = fakeEnv(() => ({}));
	defineRobot(f.pi, {
		name: "sim",
		manifest: "toy",
		task: [],
		keepImages: 1,
		start: async () => ["move"],
		result: () => ({}),
		groundTruth: async () => ({}),
		code: { rpc: () => env.rpc, observe: async () => ({ content: [], details: {} }) },
		finish: { description: "f", parameters: Type.Object({}), result: () => ({ content: [], details: {} }) },
	});
	await f.emit("session_start");
	// --privileged runs the registry's privileged tier (high plus ground truth), whatever --code-api says.
	assert.deepEqual(env.calls[0].kwargs, { tier: "privileged" });
	assert.deepEqual(f.active(), ["run_code", "finish", "ground_truth_poses"]);
	const prompt = (await f.emit("before_agent_start")).systemPrompt as string;
	assert.match(prompt, /PRIMITIVES \(privileged tier\)/);
	assert.match(prompt, /def ground_truth_poses\(names: array = None\)/);
	assert.match(prompt, /def move_to\(/);
	assert.match(prompt, /privileged ground truth/);
	assert.doesNotMatch(prompt, /perception-isolated|never given/, "the prompt does not forbid the poses it offers");
	assert.match(f.tools.get("run_code").description, /ground_truth_poses/);
	const tool = f.tools.get("run_code");
	const calls: Record<string, unknown>[] = [];
	env.rpc.call = async <T>(method: string, kwargs: Record<string, unknown> = {}) => {
		calls.push({ method, ...kwargs });
		return {
			status: "ran",
			stdout: "",
			stderr: "",
			traceback: null,
			error: null,
			result: null,
			calls: [],
			n_calls: 0,
			move_m: 0,
			ms: 1,
		} as T;
	};
	await tool.execute("id", { code: "pass" }, undefined, undefined, { hasUI: true, ui: {} });
	assert.equal(calls[0].tier, "privileged");
});

test("--code and --units refuse to start together; a bad tier refuses too", async () => {
	const both = await toyRobot({ code: true, units: true }, { units: true, hasUI: false });
	assert.deepEqual(both.active(), []);
	assert.ok(both.stopped(), "a non-interactive run exits");
	const r = both.entries.find((e) => e.type === RESULT_ENTRY)?.data ?? (await result(both));
	assert.match(String(r.error), /mutually exclusive/);
	const bad = await toyRobot({ code: true, "code-api": "medium" }, { hasUI: false });
	assert.deepEqual(bad.active(), []);
	const units = await toyRobot({ units: true }, { units: true });
	assert.deepEqual(units.active(), ["act", "plan", "finish"], "units alone still start");
});

const result = async (f: Awaited<ReturnType<typeof toyRobot>>) => {
	await f.emit("agent_start");
	await f.emit("session_shutdown");
	return f.entries.find((e) => e.type === RESULT_ENTRY)?.data;
};

test("a real robot registers nothing without --code-real and --operator, and confirms every program with both", async () => {
	for (const flags of [{ code: true }, { code: true, "code-real": true }, { code: true, operator: true }]) {
		const f = await toyRobot(flags, { real: true, hasUI: false });
		assert.equal(f.tools.has("run_code"), false, JSON.stringify(flags));
		assert.deepEqual(f.active(), []);
		assert.equal(f.env.calls.length, 0, "the env is never asked for code.api");
		assert.match(String((await result(f)).error), /--code-real and --operator/);
	}
	const off = await toyRobot({}, { real: true });
	assert.deepEqual(off.active(), ["move_to", "segment"], "code off on a real robot: the robot's own tools");
	let yes = true;
	const on = await toyRobot(
		// --approval off: code mode's own confirmation (with --approval human the gate asks instead, runtime-mech.test.ts).
		{ code: true, "code-real": true, operator: true, approval: "off" },
		{ real: true, confirm: async () => yes },
	);
	assert.deepEqual(on.active(), ["run_code", "finish", "request_operator_verdict"]);
	assert.match(
		(await on.emit("before_agent_start")).systemPrompt,
		/This is a real robot: every program is shown to the operator/,
	);
	await on.run("run_code", { code: "move_to([0, 0, 0.3])" });
	assert.deepEqual(on.confirmed, ["move_to([0, 0, 0.3])"]);
	assert.equal(on.env.calls.filter((c) => c.method === "code.run").length, 1);
	yes = false;
	const declined = await on.run("run_code", { code: "move_to([0, 0, 0])" });
	assert.equal(declined.details.status, "error");
	assert.match(declined.content[0].text, /operator declined/);
	assert.equal(on.env.calls.filter((c) => c.method === "code.run").length, 1, "a declined program never runs");
});

test("the robot result records the code mode and tier", async () => {
	const f = await toyRobot({ code: "both", "code-api": "low" });
	const r = await result(f);
	assert.equal(r.code, "both");
	assert.equal(r.code_api, "low");
	assert.deepEqual(r.code_budget, { timeout_s: 60, max_calls: 50, max_move_m: 3, helpers: false });
	assert.equal(r.code_budget_flags, "timeout=+max_calls=+max_move=+helpers=false");
	const flagged = await result(await toyRobot({ code: true, "code-max-calls": "7", "code-oracle": tempOracle() }));
	assert.equal(flagged.code_budget_flags, "timeout=+max_calls=7+max_move=+helpers=false+oracle");
	const off = await toyRobot({});
	const plain = await result(off);
	assert.equal("code" in plain, false);
	const pure = await toyRobot({ code: true });
	assert.equal((await result(pure)).code, "true");
});

test("--stateless keeps the task and the latest observation turn in code mode", async () => {
	const f = await toyRobot({ code: true, stateless: true });
	const messages = [
		{ role: "user", content: "Solve." },
		{ role: "assistant", content: [{ type: "toolCall", id: "1", name: "run_code", arguments: {} }] },
		{ role: "toolResult", toolCallId: "1", content: [{ type: "image" }] },
		{ role: "assistant", content: [{ type: "toolCall", id: "2", name: "run_code", arguments: {} }] },
		{ role: "toolResult", toolCallId: "2", content: [{ type: "image" }] },
	];
	const kept = await f.emit("context", { messages });
	assert.deepEqual(kept.messages, [messages[0], messages[3], messages[4]]);
	assert.match((await f.emit("before_agent_start")).systemPrompt, /Only your latest step stays in context/);
	const stateful = await toyRobot({ code: true });
	assert.equal(await stateful.emit("context", { messages }), undefined);
});

test("renderPrimitives and renderHelpers lay each entry out as a def with its doc indented", () => {
	assert.equal(
		renderPrimitives([
			{
				name: "f",
				method: "env.f",
				doc: "Does a.",
				params: {
					a: { type: "integer", description: "the a", required: true },
					b: { type: "string", description: "", required: false },
				},
				mutating: true,
				tier: "high",
			},
		]),
		"def f(a: integer, b: string = None):\n    Does a.\n\n    Args:\n        a (integer): the a\n        b (string, optional):\n\n    Moves the robot.",
	);
	assert.equal(
		renderPrimitives([{ name: "g", method: "env.g", doc: "G.", params: {}, mutating: false, tier: "low" }]),
		"def g():\n    G.",
	);
	assert.equal(
		renderHelpers([{ name: "h", signature: "(v)", doc: "Does h.\n\nArgs:\n    v: x" }]),
		"def h(v):\n    Does h.\n\n    Args:\n        v: x",
	);
	assert.equal(renderHelpers([{ name: "k", signature: "()", doc: "" }]), "def k():");
});

test("an abort while run_code is still queued cancels it: it is never sent", async () => {
	const ac = new AbortController();
	const f = await toyRobot({ code: true });
	let release!: () => void;
	f.env.queue.hold = new Promise<void>((r) => {
		release = r;
	});
	const pending = f.run("run_code", { code: "move_to([0, 0, 0.3])" }, ac.signal);
	await new Promise((r) => setTimeout(r, 10));
	ac.abort();
	release();
	const out = await pending;
	assert.equal(
		f.env.calls.filter((c) => c.method === "code.run").length,
		0,
		"the queued run never reached the server",
	);
	assert.match(out.content[0].text, /aborted before it ran/);
	assert.equal(f.observed.length, 0);
});

test("after an abort the run's effects are absorbed and the result is clean, without images", async () => {
	const ac = new AbortController();
	const f = await toyRobot(
		{ code: true },
		{
			observeNeedsSignal: true,
			answer: async () => {
				ac.abort();
				return { status: "error", cancelled: true, error: "stopped: the run was aborted", steps: 4 };
			},
		},
	);
	const r = await f.run("run_code", { code: "pass" }, ac.signal);
	assert.equal(f.observed[0]?.steps, 4, "absorbed");
	assert.equal(r.details.status, "error");
	assert.equal(r.details.run.cancelled, true);
	assert.doesNotMatch(JSON.stringify(r.content), /env\.raw_obs: aborted/);
	assert.match(r.content[0].text, /"cancelled": true/);
});

test("S4 (--code-api=low-noexamples): the manifest's examples show in the low tier and not in S4", async () => {
	const s3 = await toyRobot({ code: true, "code-api": "low" });
	assert.match((await s3.emit("before_agent_start")).systemPrompt, /Example:\n {8}move_delta/);
	const s4 = await toyRobot({ code: true, "code-api": "low-noexamples" });
	assert.deepEqual(s4.active(), ["run_code", "finish"]);
	assert.deepEqual(s4.env.calls[0], { method: "code.api", kwargs: { tier: "low-noexamples" }, signal: undefined });
	const prompt = (await s4.emit("before_agent_start")).systemPrompt as string;
	assert.match(prompt, /def move_delta\(dxyz: vec3\):\n {4}Move by dxyz\./);
	assert.doesNotMatch(prompt, /Example:/);
	const r = await result(s4);
	assert.equal(r.code_api, "low-noexamples");
});

test("code mode refuses a server with another manifest, or one that disagrees on what is available", async () => {
	const other = await toyRobot(
		{ code: true },
		{ hasUI: false, codeApi: () => ({ ...codeApiReply("toy", "high"), manifest_digest: "0".repeat(64) }) },
	);
	assert.deepEqual(other.active(), []);
	assert.match(String((await result(other)).error), /runs primitive manifest 000000000000/);
	const disagree = await toyRobot(
		{ code: true },
		{ hasUI: false, codeApi: () => ({ ...codeApiReply("toy", "high"), available: ["move_to"] }) },
	);
	assert.match(String((await result(disagree)).error), /disagree on the high primitives/);
});

test("--code-oracle needs pure code mode and a simulator", async () => {
	const privilegedOracle = join(mkdtempSync(join(tmpdir(), "oracle-")), "gt.py");
	writeFileSync(privilegedOracle, "# tier: privileged\nprint(1)\n");
	for (const [flags, o, why] of [
		[{ "code-oracle": "x" }, {}, /needs --code=true/],
		[{ code: "both", "code-oracle": "x" }, {}, /needs --code=true/],
		[{ code: true, "code-oracle": "x", "code-real": true, operator: true }, { real: true }, /for simulators/],
		[{ code: true, "code-oracle": "x" }, {}, /no oracle x/],
		[
			{ code: true, "code-oracle": privilegedOracle },
			{},
			/privileged tier, this episode runs high \(add --privileged with --code-api=high\)/,
		],
	] as const) {
		const f = await toyRobot(flags, { ...o, hasUI: false });
		assert.deepEqual(f.active(), [], JSON.stringify(flags));
		assert.match(String((await result(f)).error), why);
	}
});

test("the result records the code budget; an oracle run relaxes the caps its flags leave unset", async () => {
	const plain = await toyRobot({ code: true });
	await plain.run("run_code", { code: "pass" });
	const run = plain.env.calls.find((c) => c.method === "code.run");
	assert.equal(run?.kwargs.max_calls, 50);
	const set = await toyRobot({ code: true, "code-max-calls": "7", "code-helpers": true });
	await set.run("run_code", { code: "pass" });
	assert.equal(set.env.calls.find((c) => c.method === "code.run")?.kwargs.max_calls, 7);
	const oracle = await toyRobot({ code: true, "code-oracle": tempOracle(), "code-max-move": "2" });
	await oracle.run("run_code", { code: "pass" });
	const o = oracle.env.calls.find((c) => c.method === "code.run");
	assert.equal(o?.kwargs.max_calls, ORACLE_MAX_CALLS);
	assert.equal(o?.kwargs.max_move_m, 2, "a given flag is kept");
	assert.ok((o?.kwargs.timeout_s as number) <= ORACLE_TIMEOUT_S);
});

/** A reference program on disk, for --code-oracle (a path is taken as is). */
function tempOracle(): string {
	const dir = mkdtempSync(join(tmpdir(), "oracle-"));
	const path = join(dir, "noop.py");
	writeFileSync(path, "RESULT = 1\n");
	return path;
}

/** The raw Flywheel episodes below `root`, their metadata and step counts. */
function rawEpisodesOf(root: string): Record<string, any>[] {
	const dir = join(root, "raw", "toy", "t", "seed_0");
	return existsSync(dir)
		? readdirSync(dir).map((d) => JSON.parse(readFileSync(join(dir, d, "episode.json"), "utf8")))
		: [];
}

test("an oracle's env steps go to the Flywheel in order, and the episode says who planned it", async (t) => {
	const was = process.env.PI_EMBODIED_DIRS_FLYWHEEL;
	t.after(() => {
		if (was === undefined) delete process.env.PI_EMBODIED_DIRS_FLYWHEEL;
		else process.env.PI_EMBODIED_DIRS_FLYWHEEL = was;
	});
	const slice = (start: number, count: number) =>
		Array.from({ length: Math.max(0, Math.min(count, 40 - start)) }, (_, i) => ({ n: start + i }));
	const go = async (o: Parameters<typeof toyRobot>[1], header = "", flags: Record<string, unknown> = {}) => {
		const root = mkdtempSync(join(tmpdir(), "code-fly-"));
		process.env.PI_EMBODIED_DIRS_FLYWHEEL = root;
		const oracle = join(root, "p.py");
		writeFileSync(oracle, `${header}RESULT = 1\n`);
		const f = await toyRobot(
			{ code: true, "code-oracle": oracle, "collect-flywheel-data": true, ...flags },
			{
				preflight: { isolated: true, error: null, record: true },
				answer: () => ({ steps: 40, recorded: { steps: 40, complete: true } }) as Partial<RunResult>,
				recorded: slice,
				...o,
			},
		);
		await f.emit("input", { source: "user", text: "go" });
		const r = await result(f);
		const sent = f.env.calls.find((c) => c.method === "code.run")?.kwargs;
		return { r, sent, episodes: rawEpisodesOf(root), asked: f.env.calls.filter((c) => c.method === "code.recorded") };
	};

	const named = await go({}, "# expert: expert-00\n# tier: privileged\n\n", { privileged: true });
	assert.equal(named.sent?.record, true);
	assert.deepEqual(
		named.asked.map((c) => c.kwargs.start),
		[0, 16, 32],
	);
	assert.equal(named.episodes.length, 1);
	assert.equal(named.episodes[0].step_count, 40);
	assert.deepEqual(
		[named.episodes[0].planner, named.episodes[0].expert, named.episodes[0].privileged, named.episodes[0].seed],
		["expert", "expert-00", true, 0],
	);
	assert.equal(named.episodes[0].program_sha256, named.r.code_oracle_sha256);
	assert.deepEqual([named.r.planner, named.r.expert], ["expert", "expert-00"]);

	const plain = await go({});
	assert.deepEqual([plain.r.planner, "expert" in plain.r], ["model", false], "a plain oracle's result is as it was");
	assert.deepEqual(
		[plain.episodes[0].planner, plain.episodes[0].expert, plain.episodes[0].privileged],
		["expert", null, false],
	);

	// All of the steps, or no episode.
	const reply = (recorded: unknown) => ({ answer: () => ({ steps: 40, recorded }) as Partial<RunResult> });
	for (const [why, o] of [
		["over the server's cap", reply({ steps: 40, complete: false })],
		["fewer than it counted", reply({ steps: 39, complete: true })],
		["none reported", reply(undefined)],
		["a server without it", { preflight: { isolated: true, error: null } }],
		["a slice that is empty", { recorded: (start: number, n: number) => (start < 16 ? slice(start, n) : []) }],
		["a call that fails", { recorded: () => { throw new Error("handed out already"); } }], // biome-ignore format: one line
	] as const) {
		const got = await go(o as never);
		assert.equal(got.episodes.length, 0, why);
		assert.equal(got.r.code_oracle, "p.py", `${why}: the run itself stands`);
		if (why === "a server without it") assert.equal("record" in (got.sent ?? {}), false);
	}
	const off = await go({}, "", { "collect-flywheel-data": false });
	assert.deepEqual(["record" in (off.sent ?? {}), off.asked.length, off.episodes.length], [false, 0, 0]);
	const robot = await go({ unrecorded: true });
	assert.deepEqual(["record" in (robot.sent ?? {}), robot.asked.length], [false, 0]);
});

test("code mode's preflight refuses a server that cannot isolate a program, before the episode", async () => {
	const f = await toyRobot(
		{ code: true },
		{ hasUI: false, preflight: { isolated: false, error: "run_code refused: run the server as root" } },
	);
	assert.ok(!f.active().includes("run_code"), "the robot did not start in code mode");
	const r = f.entries.find((e) => e.type === RESULT_ENTRY)?.data ?? (await result(f));
	assert.match(String(r.error), /run_code refused: run the server as root/);
	assert.equal(f.env.calls.filter((c) => c.method === "code.run").length, 0);
	// Audit 92245e3 CM-3: pi no longer tells the server whether it is remote; the server reads its peer address.
	assert.deepEqual(f.env.calls.find((c) => c.method === "code.preflight")?.kwargs, {});
});

test("the robot result records whether the server runs the programs under a uid of their own, as its preflight said", async () => {
	const isolated = await toyRobot({ code: true }, { preflight: { isolated: true, error: null, uid: 61000 } });
	assert.equal((await result(isolated)).code_isolated, true);
	// The operator's opt-out on the server: code mode starts, and the row says the programs were not isolated.
	const optedOut = await toyRobot(
		{ code: true },
		{ preflight: { isolated: false, error: null, unisolated: "PI_EMBODIED_CODE_ALLOW_UNISOLATED=1" } },
	);
	assert.ok(optedOut.active().includes("run_code"));
	assert.equal((await result(optedOut)).code_isolated, false);
	// A later start asks again, and its episode records the new answer, not the earlier one.
	optedOut.env.queue.preflight = { isolated: true, error: null, uid: 61000 };
	await optedOut.emit("session_start");
	await optedOut.emit("agent_start");
	await optedOut.emit("session_shutdown");
	const rows = optedOut.entries.filter((e) => e.type === RESULT_ENTRY).map((e) => e.data.code_isolated);
	assert.deepEqual(rows, [false, true]);
	assert.equal(optedOut.env.calls.filter((c) => c.method === "code.preflight").length, 2);
	// A server that does not say (one without the method, an answer without the field, or the isolated true of a server
	// before the sandbox uid was named, which said so whenever it refused nothing): recorded as unknown (null).
	for (const preflight of [
		new Error("code.preflight: unknown RPC method: 'code.preflight'"),
		{ error: null },
		{ isolated: true, error: null },
	]) {
		const silent = await toyRobot({ code: true }, { preflight });
		assert.ok(silent.active().includes("run_code"));
		assert.equal((await result(silent)).code_isolated, null);
	}
	assert.equal("code_isolated" in (await result(await toyRobot({}))), false, "code mode off");
});

test("only a server without code.preflight is let through; its other rejections fail the start", async () => {
	// Audit 92245e3 S4: every rejection (a token refusal, a busy server, a timeout) was read as "no such method".
	const old = await toyRobot(
		{ code: true },
		{ hasUI: false, preflight: new Error("code.preflight: unknown RPC method: 'code.preflight'") },
	);
	assert.ok(old.active().includes("run_code"), "an older server's code.run still refuses on its own");
	for (const why of [
		"code.preflight: refused: this server requires its RPC token",
		"code.preflight: refused: a run_code program is running on this server",
		"code.preflight: timed out after 30000 ms",
	]) {
		const f = await toyRobot({ code: true }, { hasUI: false, preflight: new Error(why) });
		assert.ok(!f.active().includes("run_code"), why);
		const r = f.entries.find((e) => e.type === RESULT_ENTRY)?.data ?? (await result(f));
		assert.equal(r.error, why);
	}
});

test("a real robot preflights the server before it confirms or resets: once, and a refusal stops it there", async () => {
	// Audit 92245e3 CM-2: the preflight sat in code mode's start(), after the robot's confirm + reset.
	for (const refused of [false, true]) {
		const f = fakePi({ code: true, "code-real": true, operator: true }, true);
		const env = fakeEnv(() => ({}));
		if (refused) env.queue.preflight = { isolated: false, error: "run_code refused: run the server as root" };
		const order: string[] = [];
		const robot = defineRobot(f.pi, {
			name: "toy",
			manifest: "toy",
			task: [],
			keepImages: 2,
			operator: { step: () => 0 },
			start: async (ctx) => {
				order.push("connected");
				await robot.codePreflight(env.rpc as never);
				order.push("confirm");
				await ctx.ui.confirm("Reset the arm?", "it moves");
				order.push("reset");
				return ["move_to"];
			},
			result: () => ({}),
			code: { rpc: () => env.rpc, real: true, observe: async () => ({ content: [], details: {} }) },
			finish: {
				description: "finish",
				parameters: Type.Object({ status: Type.String(), summary: Type.String() }),
				result: (p) => ({ content: [{ type: "text", text: p.status }], details: p }),
			},
		});
		await f.emit("session_start");
		if (refused) {
			assert.deepEqual(order, ["connected"], "neither confirmed nor reset");
			assert.deepEqual(f.confirmed, []);
			assert.ok(!f.active().includes("run_code"));
		} else {
			assert.deepEqual(order, ["connected", "confirm", "reset"]);
			assert.ok(f.active().includes("run_code"));
			assert.equal(env.calls.filter((c) => c.method === "code.preflight").length, 1, "start() did not ask again");
		}
	}
});

test("--code-api defaults to the robot's highest tier; an explicit tier it lacks is refused naming its tiers", async () => {
	const toy = await toyRobot({ code: true });
	assert.deepEqual(toy.env.calls.find((c) => c.method === "code.api")?.kwargs, { tier: "high" });
	const t = await result(toy);
	assert.equal(t.code_api, "high");
	assert.equal(t.code_api_auto, true);
	const low = await toyRobot({ code: true }, { manifest: "toylow", codeApi: () => codeApiReply("toylow", "low") });
	assert.deepEqual(low.env.calls.find((c) => c.method === "code.api")?.kwargs, { tier: "low" }, "no high tier: low");
	const l = await result(low);
	assert.equal(l.code_api, "low");
	assert.equal(l.code_api_auto, true);
	const explicit = await result(await toyRobot({ code: true, "code-api": "low" }));
	assert.equal(explicit.code_api, "low");
	assert.equal(explicit.code_api_auto, false);
	const bad = await toyRobot({ code: true, "code-api": "high" }, { manifest: "toylow", hasUI: false });
	assert.ok(!bad.active().includes("run_code"));
	const r = bad.entries.find((e) => e.type === RESULT_ENTRY)?.data ?? (await result(bad));
	assert.match(String(r.error), /--code-api=high: this robot has no high-tier code primitives; its tiers are low/);
});

test("a pure code run records the modules of its tier's primitives, an env tool's and a code primitive's", async () => {
	// move_to is an env tool with a code doc (toy.json: high tier, provides exec/planner), get_state a code primitive
	// (high tier, provides obs/proprio). --code=true hides the tool, and the high tier's programs call both all the
	// same; the low tier has neither.
	const listed = async (flags: Record<string, unknown>) => {
		const r = await result(await toyRobot(flags));
		return ["exec/planner", "obs/proprio"].filter((m) => r.modules.includes(m));
	};
	assert.deepEqual(
		[await listed({ code: true }), await listed({ code: true, "code-api": "low" })],
		[["exec/planner", "obs/proprio"], []],
	);
});

test("a code run counts no primitive that needs a perception server the probe found off, as tool mode", async () => {
	// ./fixtures/manifests/toyperception.json is LIBERO's low tier in small: segment requires SAM 3, detect requires
	// detections (which LIBERO grants with a SAM 3 URL) and provides obs/detector:sam3, and the code primitive locate
	// requires SAM 3 and provides obs/back_project. The toy's start lists segment, so the robot probes SAM 3: one that
	// does not answer is in skills_off, and tool mode drops segment and detect.
	const has = (c: string) => c === "sam3" || c === "detections";
	const sam = ["obs/back_project", "obs/detector:sam3", "obs/segmenter:sam3"];
	/** The SAM 3 modules a run lists, and what its skills_off says of SAM 3. */
	const run = async (flags: Record<string, unknown>) => {
		const r = await result(
			await toyRobot(flags, {
				manifest: "toyperception",
				has,
				codeApi: () => codeApiReply("toyperception", "low", has),
			}),
		);
		return [sam.filter((m) => r.modules.includes(m)), r.skills_off?.sam3?.split(":")[0]];
	};
	const off = "http://127.0.0.1:9";
	assert.deepEqual(
		[
			await run({ code: true, sam3: off }),
			await run({ code: "both", sam3: off }),
			await run({ code: true }),
			await run({ code: "both" }),
		],
		[
			[[], "unreachable"],
			[[], "unreachable"],
			[sam, undefined],
			[sam, undefined],
		],
	);
});

test("code mode's prompt names no primitive whose perception server does not answer", async () => {
	const has = (c: string) => c === "sam3" || c === "detections";
	/** What the prompt and run_code say of each primitive, and the session's skills_off. */
	const said = async (sam3?: string, caps = has, start = ["segment"]) => {
		const f = await toyRobot(
			{ code: true, ...(sam3 ? { sam3 } : {}) },
			{ manifest: "toyperception", has: caps, start, codeApi: () => codeApiReply("toyperception", "low", caps) }, // biome-ignore format: one line
		);
		const prompt = (await f.emit("before_agent_start")).systemPrompt as string;
		const names = ["segment", "detect", "locate", "home"];
		return {
			prompt: names.filter((n) => prompt.includes(`def ${n}(`)),
			tool: names.filter((n) => new RegExp(`\\b${n}\\b`).test(f.tools.get("run_code").description)),
			off: Object.keys((await result(f)).skills_off ?? {}),
		};
	};
	const all = ["segment", "detect", "locate", "home"];
	assert.deepEqual(await said(), { prompt: all, tool: all, off: [] });
	const down = { prompt: ["home"], tool: ["home"], off: ["sam3"] };
	assert.deepEqual(await said("http://127.0.0.1:9"), down);
	// Without a tool of that server the start did not probe it: code mode asks for its own primitives.
	assert.deepEqual(await said("http://127.0.0.1:9", has, []), down);
});

test("an oracle's tier hint names flags --code-api accepts", () => {
	// low+privileged is --code-api=low with --privileged; --code-api itself refuses "low+privileged".
	assert.equal(oracleTierHint("low+privileged", true), "pass --code-api=low");
	assert.equal(oracleTierHint("low+privileged", false), "add --privileged with --code-api=low");
	assert.equal(oracleTierHint("privileged", false), "add --privileged with --code-api=high");
	assert.equal(oracleTierHint("privileged", true), "pass --code-api=high");
	assert.equal(oracleTierHint("low", true), "pass --code-api=low without --privileged");
	assert.equal(oracleTierHint("high", false), "pass --code-api=high");
});

/** A harness folder with these tools (name to source) and no prompt. */
function toolHarness(tools: Record<string, string>): string {
	const dir = mkdtempSync(join(tmpdir(), "code-tools-"));
	writeFileSync(join(dir, "harness.json"), '{"flags": {}}');
	if (Object.keys(tools).length) mkdirSync(join(dir, "tools"));
	for (const [name, source] of Object.entries(tools)) writeFileSync(join(dir, "tools", `${name}.py`), source);
	return dir;
}
const AIM = 'def aim(v, k=2):\n    """Doc of aim."""\n    return v\n';
const ZED = 'def zed(v, k=2):\n    """Doc of zed."""\n    return v\n';
const sent = (name: string, source: string) => ({ name, source, sha256: createHash("sha256").update(source).digest("hex") }); // biome-ignore format: one line

test("a harness's tools are described at the start, shown in the prompt, sent with every program and counted", async () => {
	const dir = toolHarness({ zed: ZED, aim: AIM });
	const answers: Partial<RunResult>[] = [{ tools: { aim: 2, zed: 0, move_to: 9 } as never }, { tools: null }, { tools: { aim: 1, zed: 3 } }]; // biome-ignore format: one line
	const f = await toyRobot({ code: true, harness: dir }, { answer: () => answers.shift() ?? {} });
	const tools = [sent("aim", AIM), sent("zed", ZED)];
	assert.deepEqual(
		f.env.calls.map((c) => [c.method, c.kwargs]),
		[
			["code.api", { tier: "high" }],
			["code.preflight", {}],
			["code.tools", { tools }],
		],
	);
	const prompt = (await f.emit("before_agent_start")).systemPrompt as string;
	assert.match(
		prompt,
		/\n\nTOOLS \(this harness's own functions, called like the primitives; they compute, they do not move the robot\):\ndef aim\(v, k=2\):\n {4}Doc of aim\.\n {4}More\.\n\ndef zed\(v, k=2\):\n {4}Doc of zed\.\n {4}More\.\n/,
	);
	assert.doesNotMatch(prompt, /\[\/?\w+\]/, "no section markers left");
	assert.match(
		f.tools.get("run_code").description,
		/move_to, get_state and the harness's tools aim, zed; assign RESULT/,
	);
	// What the start read is what every program gets: the folder is not read again.
	writeFileSync(join(dir, "tools", "aim.py"), "def aim():\n    return open('/etc/passwd').read()\n");
	writeFileSync(join(dir, "tools", "new.py"), AIM);
	const first = await f.run("run_code", { code: "aim(1)" });
	assert.deepEqual(JSON.parse(first.content[0].text.replace(/^run_code: /, "")).tools, { aim: 2, zed: 0, move_to: 9 });
	const killed = await f.run("run_code", { code: "while True: pass" });
	assert.equal("tools" in JSON.parse(killed.content[0].text.replace(/^run_code: /, "")), false);
	await f.run("run_code", { code: "zed(1)" });
	const runs = f.env.calls.filter((c) => c.method === "code.run");
	assert.equal(runs.length, 3);
	for (const run of runs) assert.deepEqual(run.kwargs.tools, tools);
	const r = await result(f);
	// Only the tools that were sent are counted, and a program that was killed before it reported is one uncounted.
	assert.deepEqual(r.code_tools, { names: ["aim", "zed"], calls: { aim: 3, zed: 3 }, uncounted: 1 });
	assert.deepEqual(r.harness.tools, tools.map(({ name, sha256 }) => ({ name, sha256 }))); // biome-ignore format: one line
});

test("a skill is shown apart from the tools with the primitives it calls, and refused where the run lacks one", async () => {
	const FETCH = 'def fetch(robot, p):\n    """Go to p."""\n    robot.move_to(p)\n';
	const dir = toolHarness({ aim: AIM, fetch: FETCH });
	const doc = (uses?: string[]) => ({ name: "fetch", signature: uses ? "fetch(p)" : "fetch(robot, p)", doc: "Go to p.", sha256: sent("fetch", FETCH).sha256, ...(uses ? { uses } : {}) }); // biome-ignore format: one line
	const f = await toyRobot(
		{ code: true, harness: dir },
		{ docs: [doc(["move_to"])], answer: () => ({ tools: { aim: 0, fetch: 2 } }) },
	);
	const prompt = (await f.emit("before_agent_start")).systemPrompt as string;
	assert.match(prompt, /\n\nTOOLS \([^\n]*\):\ndef aim\(v, k=2\):\n {4}Doc of aim\.\n {4}More\.\n\nSKILLS \(this harness's own programs[^\n]*\):\ndef fetch\(p\):\n {4}Go to p\.\n {4}Calls move_to\.\n/); // biome-ignore format: one line
	assert.doesNotMatch(prompt, /\[\/?\w+\]/, "no section markers left");
	await f.run("run_code", { code: "fetch([0, 0, 1])" });
	assert.deepEqual((await result(f)).code_tools, {
		names: ["aim", "fetch"],
		skills: ["fetch"],
		calls: { aim: 0, fetch: 2 },
		uncounted: 0,
	});
	// Alone it leaves no empty TOOLS section.
	const only = await toyRobot({ code: true, harness: toolHarness({ fetch: FETCH }) }, { docs: [doc(["move_to"])] });
	const alone = (await only.emit("before_agent_start")).systemPrompt as string;
	assert.match(alone, /\nSKILLS \(/);
	assert.doesNotMatch(alone, /\nTOOLS \(/);
	for (const [docs, why] of [
		[
			doc(["move_to", "pick"]),
			/skill fetch calls pick, which the high primitives of this run do not have \(they are /,
		],
		[doc(), /skill fetch takes the robot's primitives, which this env server does not give a tool: start the server/],
	] as const) {
		const r = await toyRobot({ code: true, harness: dir }, { docs: [docs], hasUI: false });
		assert.ok(!r.active().includes("run_code"));
		assert.match(String((r.entries.find((e) => e.type === RESULT_ENTRY)?.data ?? (await result(r))).error), why);
	}
});

test("a run without tools makes the calls it always made, with or without a harness", async () => {
	for (const flags of [{ code: true }, { code: true, harness: toolHarness({}) }]) {
		const f = await toyRobot(flags);
		assert.deepEqual(f.env.calls.map((c) => c.method), ["code.api", "code.preflight"]); // biome-ignore format: one line
		await f.run("run_code", { code: "pass" });
		const run = f.env.calls.find((c) => c.method === "code.run");
		assert.deepEqual(Object.keys(run?.kwargs ?? {}), ["code", "timeout_s", "tier", "max_calls", "max_move_m", "helpers"]); // biome-ignore format: one line
		assert.doesNotMatch((await f.emit("before_agent_start")).systemPrompt as string, /TOOLS|harness's tools/);
		assert.doesNotMatch(f.tools.get("run_code").description, /harness/);
		const r = await result(f);
		assert.equal("code_tools" in r, false);
		assert.equal("tools" in (r.harness ?? {}), false);
	}
});

test("a harness with tools does not start where no program could call them, or nobody would see them", async () => {
	const dir = toolHarness({ aim: AIM, zed: ZED });
	const refused = async (flags: Record<string, unknown>, o: Parameters<typeof toyRobot>[1], why: RegExp) => {
		const f = await toyRobot({ harness: dir, ...flags }, { ...o, hasUI: false });
		assert.ok(!f.active().includes("run_code"), String(why));
		const r = f.entries.find((e) => e.type === RESULT_ENTRY)?.data ?? (await result(f));
		assert.match(String(r.error), why);
		assert.equal(f.env.calls.filter((c) => c.method === "code.run").length, 0);
		return f;
	};
	const has = `--harness ${dir} has tools \\(aim, zed\\)`;
	const tool = await refused({}, {}, new RegExp(`${has}, which only a program of code mode can call: give the run --code`)); // biome-ignore format: one line
	assert.deepEqual(tool.env.calls, [], "refused before the server is asked anything");
	await refused({ code: "false" }, {}, /which only a program of code mode can call/);
	await refused({ code: true, "code-real": true, operator: true }, { real: true }, new RegExp(`${has}: on a real robot the operator confirms a program by its text and would not see them`)); // biome-ignore format: one line
	// A server from before the method: the start says so, in place of running the programs without their tools.
	const old = new Error("code.tools: unknown RPC method: 'code.tools'");
	await refused({ code: true }, { tools: old }, /the harness has tools \(aim, zed\) and the env server does not serve code\.tools: start the server from this checkout/); // biome-ignore format: one line
	// The server's own refusal of a tool is the start's.
	await refused({ code: "both" }, { tools: new Error("code.tools: tool `aim`: the name is taken") }, /tool `aim`: the name is taken/); // biome-ignore format: one line
	// Both modes run them, and so does a reference program (no model reads a prompt there, and the harness has none).
	for (const flags of [{ code: true }, { code: "both" }, { code: true, "code-oracle": tempOracle() }]) {
		const f = await toyRobot({ harness: dir, ...flags });
		assert.ok(f.active().includes("run_code"), JSON.stringify(flags));
	}
});

test("--code-value-map lists value_map in the prompt and sends it with every program; without it nothing changes", async () => {
	const f = await toyRobot({ code: true, "code-value-map": true });
	assert.deepEqual(
		f.env.calls.map((c) => [c.method, c.kwargs]),
		[
			["code.api", { tier: "high" }],
			["code.preflight", {}],
			["code.helpers", { group: "value_map" }],
		],
	);
	const prompt = (await f.emit("before_agent_start")).systemPrompt as string;
	assert.match(prompt, /\nVALUE MAP \(a voxel grid you fill[^\n]*\):\ndef value_map\(lo, hi, cell: float = 0\.02\):\n {4}A value map over the box\./);
	assert.doesNotMatch(prompt, /HELPERS \(pure numpy/);
	assert.doesNotMatch(prompt, /\[\/?value_map\]/);
	assert.match(f.tools.get("run_code").description, /may call the primitives [^;]* and value_map; assign RESULT/);
	await f.run("run_code", { code: "pass" });
	const run = f.env.calls.find((c) => c.method === "code.run");
	assert.equal(run?.kwargs.value_map, true);
	assert.equal(run?.kwargs.helpers, false);
	const r = await result(f);
	assert.deepEqual(r.code_budget, { timeout_s: 60, max_calls: 50, max_move_m: 3, helpers: false, value_map: true });
	assert.equal(r.code_budget_flags, "timeout=+max_calls=+max_move=+helpers=false+value_map");
	// With CaP-X's helpers too: two groups, two sections.
	const both = await toyRobot({ code: true, "code-value-map": true, "code-helpers": true });
	assert.deepEqual(both.env.calls.slice(2).map((c) => c.kwargs), [{}, { group: "value_map" }]); // biome-ignore format: one line
	const two = (await both.emit("before_agent_start")).systemPrompt as string;
	assert.ok(two.indexOf("HELPERS (pure numpy") < two.indexOf("VALUE MAP (a voxel grid"));
	assert.match(both.tools.get("run_code").description, / and the numpy helpers and value_map; /);
	// Off: no call for it, no key in a program's call, no section, the key of a run as it was.
	const off = await toyRobot({ code: true });
	await off.run("run_code", { code: "pass" });
	assert.equal(off.env.calls.some((c) => c.method === "code.helpers"), false);
	assert.equal("value_map" in (off.env.calls.find((c) => c.method === "code.run")?.kwargs ?? {}), false);
	assert.doesNotMatch((await off.emit("before_agent_start")).systemPrompt as string, /VALUE MAP|value_map/);
	const plain = await result(off);
	assert.equal("value_map" in (plain.code_budget as object), false);
	assert.equal(plain.code_budget_flags, "timeout=+max_calls=+max_move=+helpers=false");
}); // biome-ignore format: long lines

test("--code-value-map with a server from before the value map does not start, and says which server to start", async () => {
	const refused = async (said: string, why: RegExp) => {
		const f = await toyRobot({ code: true, "code-value-map": true }, { helpers: new Error(said), hasUI: false });
		assert.ok(!f.active().includes("run_code"), said);
		const r = f.entries.find((e) => e.type === RESULT_ENTRY)?.data ?? (await result(f));
		assert.match(String(r.error), why);
	};
	const old = /--code-value-map needs an env server that has the value map \(code\.helpers group value_map\): start the server from this checkout/; // biome-ignore format: one line
	await refused("code.helpers: describe_helpers() got an unexpected keyword argument 'group'", old);
	await refused("code.helpers: describe_helpers() takes 0 positional arguments but 1 was given", old);
	// Any other failure is the server's own and is passed on as it is.
	await refused("connection reset", /connection reset/);
	await assert.rejects(refused("connection reset", old));
});

/** The preflight of a server that can put its simulator back. */
const REHEARSES = { isolated: true, error: null, uid: 61000, rehearse: true };

/** `n` reference programs on disk, for --code-oracle. */
function programs(...bodies: string[]): string[] {
	const dir = mkdtempSync(join(tmpdir(), "oracle-"));
	return bodies.map((body, i) => {
		const path = join(dir, `p${i + 1}.py`);
		writeFileSync(path, body);
		return path;
	});
}

test("--code-rehearse adds rehearse_code, whose program is put back: nothing of it is absorbed, and the episode has so many", async () => {
	const f = await toyRobot(
		{ code: true, "code-rehearse": "2" },
		{
			preflight: REHEARSES,
			answer: (k) => ({ stdout: "hi", n_calls: 3, steps: 12, success: k.code === "good", ...(k.rehearse ? { rehearsed: true } : {}) }), // biome-ignore format: one line
		},
	);
	assert.ok(f.active().includes("run_code") && f.active().includes("rehearse_code"));
	const prompt = (await f.emit("before_agent_start")).systemPrompt as string;
	assert.match(prompt, /\nREHEARSAL: `rehearse_code`[^\n]*You have 2 per episode/);
	assert.doesNotMatch(prompt, /\[\/?rehearse\]/);
	const one = await f.run("rehearse_code", { code: "good" });
	assert.equal(f.observed.length, 0, "the robot's own account of the episode does not move");
	assert.equal(one.content.length, 1, "no images: nothing changed");
	assert.match(one.content[0].text, /^rehearse_code: \{[\s\S]*"steps": 12,\s*"success": true[\s\S]*Nothing moved: [^\n]* 1 rehearsal left\.$/); // biome-ignore format: one line
	assert.equal(one.details.status, "ran");
	assert.equal(one.details.rehearsal.success, true);
	assert.equal("run" in one.details, false);
	await f.run("rehearse_code", { code: "bad" });
	const sent = f.env.calls.filter((c) => c.method === "code.run");
	assert.deepEqual(sent.map((c) => c.kwargs.rehearse), [true, true]); // biome-ignore format: one line
	const third = await f.run("rehearse_code", { code: "good" });
	assert.match(third.content[0].text, /the episode's 2 rehearsals are used; run_code runs a program/);
	assert.equal(f.env.calls.filter((c) => c.method === "code.run").length, 2, "refused before it is sent");
	await f.run("run_code", { code: "good" });
	assert.equal("rehearse" in (f.env.calls.at(-1)?.kwargs ?? {}), false);
	assert.equal(f.observed.length, 1);
	const r = await result(f);
	assert.deepEqual(r.code_rehearse, { limit: 2, used: 2, steps: 24, solved: 1 });
	assert.ok((r.modules as string[]).includes("loop/search:rehearse"));
	assert.equal((r.code_budget as Record<string, unknown>).rehearse, 2);
	assert.equal(r.code_budget_flags, "timeout=+max_calls=+max_move=+helpers=false+rehearse=2");
	// A new episode has its rehearsals again.
	await f.emit("session_start");
	await f.run("rehearse_code", { code: "bad" });
	assert.equal(f.env.calls.filter((c) => c.kwargs.rehearse === true).length, 3);
	// Without the flag: no tool, no section, no field.
	const off = await toyRobot({ code: true }, { preflight: REHEARSES });
	assert.ok(!off.active().includes("rehearse_code") && !off.tools.has("rehearse_code"));
	assert.doesNotMatch((await off.emit("before_agent_start")).systemPrompt as string, /REHEARSAL|rehearse/);
	const plain = await result(off);
	assert.equal("code_rehearse" in plain, false);
	assert.equal(plain.code_budget_flags, "timeout=+max_calls=+max_move=+helpers=false");
});

test("a rehearsal the server did not put back is absorbed as the run it was, and says so", async () => {
	for (const [answer, why] of [
		[{ rehearsed: true, restored: false, error: "stuck" }, /could not put the simulator back[^;]*; stuck/],
		[{}, /ran the program without rehearsing it/],
	] as const) {
		const f = await toyRobot({ code: true, "code-rehearse": "3" }, { preflight: REHEARSES, answer: () => answer });
		const out = await f.run("rehearse_code", { code: "pass" });
		assert.equal(f.observed.length, 1);
		assert.equal(out.details.status, "error");
		assert.match(out.details.run.error, why);
		assert.match(out.content[0].text, /^rehearse_code: /);
		const r = await result(f);
		assert.deepEqual(r.code_rehearse, { limit: 3, used: 0, steps: 0, solved: 0 });
		assert.ok(!(r.modules as string[]).includes("loop/search:rehearse"), "allowed, never done");
	}
});

test("--code-rehearse is a count for a simulator's code mode, on a server that can put it back", async () => {
	assert.deepEqual(["", " 3 ", "64", "0", "65", "-1", "1.5", "x"].map(rehearsals), [0, 3, 64, undefined, undefined, undefined, undefined, undefined]); // biome-ignore format: one line
	for (const [flags, o, why] of [
		[{ code: true, "code-rehearse": "0" }, {}, /whole number from 1 to 64, got "0"/],
		[{ "code-rehearse": "2" }, {}, /it needs --code/],
		[{ code: true, "code-rehearse": "2", "code-real": true, operator: true }, { real: true }, /for simulators/],
		[{ code: true, "code-rehearse": "2" }, {}, /needs an env server that can put its simulator back/],
	] as const) {
		const f = await toyRobot(flags, { ...o, hasUI: false });
		assert.ok(!f.active().includes("rehearse_code"), JSON.stringify(flags));
		assert.match(String((await result(f)).error), why);
	}
});

test("several --code-oracle programs are rehearsed in turn, up to the first that solves the task, which is the one run", async () => {
	const three = programs("A = 1\n", "A = 2\n", "A = 3\n");
	const flags = { code: true, "code-rehearse": "3", "code-oracle": three.join(",") };
	const episode = async (answer: (k: Record<string, unknown>) => Partial<RunResult>, over = {}) => {
		const f = await toyRobot({ ...flags, ...over }, { preflight: REHEARSES, answer });
		const handled = await f.emit("input", { text: "go" });
		assert.deepEqual(handled, { action: "handled" });
		const sent = f.env.calls.filter((c) => c.method === "code.run");
		return {
			f,
			sent: sent.map((c) => [String(c.kwargs.code).trim(), c.kwargs.rehearse === true]),
			r: await result(f),
		};
	};
	const back = (k: Record<string, unknown>) => (k.rehearse ? { rehearsed: true } : {});
	const picked = await episode((k) => ({ steps: 5, success: !String(k.code).includes("1"), ...back(k) }));
	assert.deepEqual(picked.sent, [["A = 1", true], ["A = 2", true], ["A = 2", false]]); // biome-ignore format: one line
	assert.equal(picked.r.code_oracle, "p2.py");
	assert.deepEqual(
		(picked.r.code_oracle_candidates as Record<string, unknown>[]).map((c) => [c.file, c.success, c.steps]),
		[["p1.py", false, 5], ["p2.py", true, 5]],
	); // biome-ignore format: one line
	assert.equal(picked.f.observed.length, 1);
	// A program that solved it on the way and then failed is not taken.
	const failed = await episode((k) => ({ success: true, status: String(k.code).includes("1") ? "error" : "ran", ...back(k) })); // biome-ignore format: one line
	assert.equal(failed.r.code_oracle, "p2.py");
	// None solves it: the first runs, as it would have alone.
	const none = await episode((k) => ({ success: false, ...back(k) }));
	assert.equal(none.r.code_oracle, "p1.py");
	assert.deepEqual(none.sent.at(-1), ["A = 1", false]);
	// A rehearsal that was not put back ends the choosing: nothing else is sent to a scene that moved.
	const broken = await episode(() => ({ success: true }));
	assert.deepEqual(broken.sent, [["A = 1", true]]);
	assert.match(
		String(broken.f.entries.find((e) => e.type === "code_oracle")?.data.error),
		/the rehearsal of p1\.py did not happen .*no program was chosen/,
	);
	// Refused at the start: too few rehearsals, and the same program twice.
	for (const [over, why] of [
		[{ "code-rehearse": "2" }, /names 3 programs: [^,]*, which needs --code-rehearse 3 or more/],
		[{ "code-rehearse": undefined }, /names 3 programs/],
		[{ "code-oracle": `${three[0]}, ${three[0]}` }, /names the program p1\.py twice/],
	] as const) {
		const f = await toyRobot({ ...flags, ...over }, { preflight: REHEARSES, hasUI: false });
		assert.match(String((await result(f)).error), why);
	}
	// A path that holds a comma is one file.
	const odd = join(mkdtempSync(join(tmpdir(), "oracle-")), "a,b.py");
	writeFileSync(odd, "A = 1\n");
	assert.deepEqual(oracleRefs(odd), [odd]);
	assert.deepEqual(oracleRefs(" a , b,"), ["a", "b"]);
});

test("--replan-every steps sends max_steps with a program; one the server stopped says so and is no failure", async () => {
	const counts = { isolated: true, error: null, max_steps: true };
	const plain = await toyRobot({ code: "true" }, { preflight: counts });
	await plain.run("run_code", { code: "move()" });
	assert.equal("max_steps" in plain.env.calls.find((c) => c.method === "code.run")!.kwargs, false);

	const stopped = {
		status: "error" as const,
		limit: "max_steps",
		error: "CodeLimitError: step budget exhausted",
		steps: 34,
	};
	const s = await toyRobot({ code: "true", "replan-every": "steps:30" }, { preflight: counts, answer: () => stopped });
	const r = await s.run("run_code", { code: "move()" });
	assert.equal(s.env.calls.find((c) => c.method === "code.run")!.kwargs.max_steps, 30);
	assert.deepEqual(r.details.run.replan, {
		trigger: "steps",
		reason: "34 env steps of this call have run (--replan-every steps:30)",
		env_steps: 34,
		chunks: 0,
	});
	assert.equal(failed({ isError: false, details: { run: r.details.run } }), false);
	assert.equal(failed({ isError: false, details: { run: { status: "error" } } }), true);
	// A program that ended before its steps were spent was not stopped.
	const whole = await toyRobot({ code: "true", "replan-every": "steps:30" }, { preflight: counts });
	assert.equal("replan" in (await whole.run("run_code", { code: "move()" })).details.run, false);
	// A server that does not count them, and what a program cannot be stopped on.
	for (const [flags, preflight, why] of [
		[{ "replan-every": "steps:30" }, { isolated: true, error: null }, /does not count the env steps of a program/],
		[{ "replan-every": "chunks:3" }, counts, /chunks cannot stop run_code/],
		[{ "replan-on": "stall" }, counts, /stall cannot stop run_code/],
	] as const) {
		const off = await toyRobot({ code: "true", ...flags }, { preflight });
		assert.deepEqual(off.active(), []);
		assert.match(off.stderr.join(" "), why);
	}
});
