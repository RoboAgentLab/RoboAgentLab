import assert from "node:assert/strict";
import { createHash } from "node:crypto";
import { chmodSync, mkdirSync, mkdtempSync, readFileSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { test } from "node:test";
import { NdArray } from "../src/infra/rpc.ts";
import { actionValues, LEROBOT_ENTRY, LEROBOT_VENV, MAX_STEPS, parseRename } from "../src/primitives/lerobot.ts";
import gymBridge from "../src/robots/gym_bridge/index.ts";
import { codeApiReply } from "./helpers/code-api.ts";
import { type Call, fakeEnv, nd, rgb, stubPi } from "./sim-stub.ts";

/** PushT as the bridge serves it: a Box of two pixel coordinates, 300 steps. */
const META = {
	task: "gym_pusht/PushT-v0",
	seed: 0,
	instruction: "push the T onto the target",
	// PushT has no task text of its own: the policy gets none, as lerobot-eval gives it.
	policy_task: "",
	action_space: { type: "box", size: 2, shape: [2], low: [0, 0], high: [512, 512] },
	action_doc: "2 numbers (Box [2], float32), each in [0, 512]",
	cameras: ["render", "pixels"],
	state_keys: ["agent_pos"],
	max_steps: null,
	env_max_steps: 300,
	success_rule: "auto",
	success_doc: "the environment's info flag `is_success`",
	reward_threshold: null,
	embodiment: "arm",
	kwargs: { obs_type: "pixels_agent_pos" },
	imports: ["gym_pusht"],
	gym: "gymnasium 1.4.0",
};
const INFO = {
	service: "lerobot-policy",
	model: "lerobot/diffusion_pusht",
	revision: "046fc281",
	rename: {},
	type: "diffusion",
	lerobot: "0.7.0",
	device: "cuda",
	inputs: {
		"observation.image": { type: "VISUAL", shape: [3, 96, 96] },
		"observation.state": { type: "STATE", shape: [2] },
	},
	action: { shape: [2] },
	n_action_steps: 8,
};
const CHECKED = { ok: true, problems: [], provided: { "observation.image": [3, 96, 96], "observation.state": [2] } };

/**
 * The bridge's env server on PushT. With `limits` (the server's counts) it refuses, as --limits does, an action whose
 * x is above `refuseAbove`: counted, nothing steps. `crashAt` fails that step with another error.
 */
async function fakeBridge(
	o: {
		meta?: Record<string, unknown>;
		solveAt?: number;
		endAt?: number;
		onStep?: (n: number) => void;
		limits?: { mode: string; clamped: number; refused: number };
		refuseAbove?: number;
		crashAt?: number;
	} = {},
) {
	let steps = 0;
	const packet = () => ({
		state: { agent_pos: [256 + steps, 300] },
		reward: steps ? 0.1 : null,
		return: steps * 0.1,
		env_steps: steps,
		success: o.solveAt !== undefined && steps >= o.solveAt,
		success_known: true,
		terminated: o.solveAt !== undefined && steps >= o.solveAt,
		truncated: o.endAt !== undefined && steps >= o.endAt,
		ended:
			o.solveAt !== undefined && steps >= o.solveAt
				? "terminated"
				: o.endAt !== undefined && steps >= o.endAt
					? "truncated"
					: null,
		info: { is_success: false },
		...(o.limits ? { limits: { ...o.limits } } : {}),
		images: { render: rgb(4, 6), pixels: rgb(2, 2) },
	});
	return fakeEnv((c: Call) => {
		if (c.method === "env.get_env_meta") return { ...META, ...o.meta };
		if (c.method === "code.api") return codeApiReply("gym_bridge", c.kwargs.tier as string | undefined);
		if (c.method === "env.reset") {
			steps = 0;
			return [packet(), { seed: 0 }];
		}
		if (c.method === "env.observation") return { pixels: rgb(2, 2), agent_pos: [256 + steps, 300] };
		if (c.method === "env.state") {
			const { images: _images, ...state } = packet();
			return state;
		}
		if (c.method === "env.step") {
			const x = Number((c.kwargs.action as number[])[0]);
			if (o.limits && o.refuseAbove !== undefined && x > o.refuseAbove) {
				o.limits.refused++;
				throw new Error(`action[0] = ${x} is outside the limits' [0, ${o.refuseAbove}] (--limits)`);
			}
			if (o.crashAt !== undefined && steps + 1 >= o.crashAt) throw new Error("the simulator crashed");
			steps++;
			o.onStep?.(steps);
			return [packet(), 0.1, false, false, {}];
		}
		return undefined;
	});
}

/** A policy server: `policy.*` with `info` and `check` replies, an action that counts the calls (`onAction` sees each). */
async function fakePolicy(
	o: { info?: Record<string, unknown>; check?: Record<string, unknown>; onAction?: (n: number) => void } = {},
) {
	let n = 0;
	return fakeEnv((c: Call) => {
		if (c.method === "policy.info") return { ...INFO, ...o.info };
		if (c.method === "policy.check") return o.check ?? CHECKED;
		if (c.method === "policy.reset") return { ok: true };
		if (c.method === "policy.select_action") {
			n++;
			o.onAction?.(n);
			return nd("float32", [2], Buffer.from(Float32Array.from([100 + n, 200]).buffer));
		}
		return undefined;
	});
}

/** Start the bridge with these flags; returns the stub and the start's error lines. */
async function start(flags: Record<string, unknown>) {
	const s = stubPi({
		task: "gym_pusht/PushT-v0",
		"gym-import": "gym_pusht",
		"gym-kwargs": '{"obs_type": "pixels_agent_pos"}',
		...flags,
	});
	gymBridge(s.pi);
	const lines: string[] = [];
	const log = console.error;
	console.error = (line: string) => lines.push(String(line));
	try {
		await s.emit("session_start");
	} finally {
		console.error = log;
	}
	return { s, lines };
}

test("parseRename takes a JSON object of names; actionValues takes finite numbers of the size", () => {
	assert.deepEqual(parseRename(""), {});
	assert.deepEqual(parseRename(' {"observation.obs": "observation.state"} '), {
		"observation.obs": "observation.state",
	});
	for (const bad of ["[1]", "[]", '{"a": 1}', "null", "{"]) assert.throws(() => parseRename(bad), /--lerobot-rename/);
	assert.deepEqual(actionValues(NdArray.f32([1.5, 2]), 2), [1.5, 2]);
	assert.deepEqual(actionValues([1, 2], 2), [1, 2]);
	assert.throws(() => actionValues([1], 2), /no 2 finite action values/);
	assert.throws(() => actionValues([1, Number.NaN], 2), /finite/);
	assert.throws(() => actionValues("x", 2), /finite/);
});

test("without a policy only the flags exist; a policy's options alone refuse the start", async (t) => {
	const env = await fakeBridge();
	t.after(env.close);
	const off = await start({ "env-url": env.url });
	for (const f of ["lerobot-policy", "lerobot-revision", "lerobot-rename", "lerobot-device", "lerobot-url"])
		assert.ok(f in off.s.flags, f);
	assert.ok(off.s.active().includes("step"));
	assert.equal(off.s.active().includes("lerobot_act"), false);
	process.exitCode = undefined;
	const stray = await start({ "env-url": env.url, "lerobot-rename": '{"a": "b"}' });
	assert.deepEqual(stray.s.active(), []);
	assert.ok(
		stray.lines.some((l) => /--lerobot-rename configure --lerobot-policy: it needs one/.test(l)),
		stray.lines.join(" | "),
	);
	process.exitCode = undefined;
});

test("lerobot_act runs the policy in closed loop: one observation and one action per step, to success", async (t) => {
	const env = await fakeBridge({ solveAt: 3 });
	t.after(env.close);
	const policy = await fakePolicy();
	t.after(policy.close);
	const { s, lines } = await start({ "env-url": env.url, "lerobot-url": policy.url });
	assert.ok(s.active().includes("lerobot_act"), lines.join(" | "));
	process.exitCode = undefined;
	// The start checked the robot's observation against the checkpoint.
	const check = policy.calls.find((c) => c.method === "policy.check");
	assert.ok(check, "policy.check ran at the start");
	assert.deepEqual(Object.keys(check.kwargs.obs as object).sort(), ["agent_pos", "pixels"]);
	const started = s.entries.find((e) => e.type === LEROBOT_ENTRY)?.data;
	assert.equal(started.kind, "start");
	assert.equal(started.model, "lerobot/diffusion_pusht");
	await s.emit("agent_start");

	const r = await s.run("lerobot_act", { steps: 5 });
	assert.deepEqual(r.details.result.lerobot, {
		requested_steps: 5,
		executed_steps: 3,
		stop_reason: "success",
		policy_ms: r.details.result.lerobot.policy_ms,
		seed: 0,
	});
	assert.equal(r.details.success, true);
	assert.equal(r.details.step, 3);
	// One fresh start, then per step an observation and the policy's action on the environment.
	assert.deepEqual(
		policy.calls
			.filter((c) => c.method.startsWith("policy.") && !["policy.info", "policy.check"].includes(c.method))
			.map((c) => c.method),
		["policy.reset", "policy.select_action", "policy.select_action", "policy.select_action"],
	);
	const ask = policy.calls.find((c) => c.method === "policy.select_action")!;
	assert.equal(ask.args[1], "", "the environment's own task (none), not the planner's instruction");
	assert.deepEqual(policy.calls.find((c) => c.method === "policy.reset")?.kwargs, { seed: 0 });
	assert.deepEqual(
		env.calls.filter((c) => c.method === "env.step").map((c) => c.kwargs.action),
		[
			[101, 200],
			[102, 200],
			[103, 200],
		],
	);
	assert.equal(
		env.calls.filter((c) => c.method === "env.observation").length,
		3 + 1,
		"the start's check, then one a step",
	);
	const act = s.entries.filter((e) => e.type === LEROBOT_ENTRY).at(-1)?.data;
	assert.equal(act.kind, "act");
	assert.equal(act.executed_steps, 3);
	// Solved: the bridge's own refusal applies to the planner's tools and to the policy's.
	const again = await s.run("step", { action: [1, 1] });
	assert.match(again.details.result.error, /already solved/);
	const more = await s.run("lerobot_act", {});
	assert.match(more.details.result.error, /already solved/);
	assert.equal(policy.calls.filter((c) => c.method === "policy.reset").length, 1, "nothing more reached the policy");
	await s.run("finish", { status: "success", summary: "pushed" });
	await s.emit("agent_end", { messages: [] });
	const result = s.entries.find((e) => e.type === "robot_result")?.data;
	assert.equal(result.success, true);
	assert.deepEqual(
		[result.lerobot, result.lerobot_revision, result.lerobot_type, result.lerobot_version],
		["lerobot/diffusion_pusht", "046fc281", "diffusion", "0.7.0"],
	);
	assert.deepEqual([result.lerobot_calls, result.lerobot_steps], [1, 3]);
	assert.ok(result.modules.includes("exec/policy:lerobot"), String(result.modules));
});

test("an interrupt stops the call between steps or in a step's call; the steps it took are counted", async (t) => {
	// Between steps: the loop's own check. The signal turns aborted while the second env step runs, after that call
	// passed its own check, and fires nothing, so the check between steps is what stops the call.
	let stopped = false;
	const quiet = {
		get aborted() {
			return stopped;
		},
		addEventListener() {},
		removeEventListener() {},
	} as unknown as AbortSignal;
	const env = await fakeBridge({
		solveAt: 50,
		onStep: (n) => {
			stopped = n >= 2;
		},
	});
	t.after(env.close);
	const policy = await fakePolicy();
	t.after(policy.close);
	const { s } = await start({ "env-url": env.url, "lerobot-url": policy.url });
	process.exitCode = undefined;
	await s.emit("agent_start");
	await assert.rejects(s.run("lerobot_act", { steps: 10 }, quiet), /^Error: lerobot_act interrupted$/);
	assert.equal(env.calls.filter((c) => c.method === "env.step").length, 2, "the second action was applied");
	const entry = s.entries.filter((e) => e.type === LEROBOT_ENTRY).at(-1)?.data;
	assert.deepEqual(
		[entry.kind, entry.executed_steps, entry.stop_reason, entry.error, entry.seed],
		["act", 2, "error", "lerobot_act interrupted", 0],
	);
	// In a step's call: the call in flight is cut (a message --replay reads as a cut call).
	const ac = new AbortController();
	const other = await fakeBridge({ solveAt: 50 });
	t.after(other.close);
	const inflight = await fakePolicy({ onAction: (n) => n === 3 && ac.abort() });
	t.after(inflight.close);
	const b = await start({ "env-url": other.url, "lerobot-url": inflight.url });
	process.exitCode = undefined;
	await b.s.emit("agent_start");
	await assert.rejects(b.s.run("lerobot_act", { steps: 10 }, ac.signal), /^Error: policy\.select_action: aborted/);
	const midEntry = b.s.entries.filter((e) => e.type === LEROBOT_ENTRY).at(-1)?.data;
	assert.deepEqual([midEntry.executed_steps, midEntry.stop_reason], [2, "error"]);
	// The next call is the episode's second: counted, and seeded past the cut one.
	const next = await b.s.run("lerobot_act", { steps: 1 });
	assert.equal(next.details.result.lerobot.seed, 1);
	await b.s.run("finish", { status: "failure", summary: "cut" });
	await b.s.emit("agent_end", { messages: [] });
	const result = b.s.entries.find((e) => e.type === "robot_result")?.data;
	assert.deepEqual([result.lerobot_calls, result.lerobot_steps], [2, 3]);
});

test("a call's budget defaults to what the episode has left and stops at its end", async (t) => {
	const env = await fakeBridge({ endAt: 4 });
	t.after(env.close);
	const policy = await fakePolicy();
	t.after(policy.close);
	const { s } = await start({ "env-url": env.url, "lerobot-url": policy.url });
	process.exitCode = undefined;
	await s.emit("agent_start");
	await s.run("step", { action: [1, 1] });
	const r = await s.run("lerobot_act", {});
	assert.deepEqual(
		[
			r.details.result.lerobot.requested_steps,
			r.details.result.lerobot.executed_steps,
			r.details.result.lerobot.stop_reason,
		],
		[299, 3, "episode_over"],
	);
	assert.equal(MAX_STEPS, 1000);
	// Ended: refused like step, before the policy is asked.
	const over = await s.run("lerobot_act", { steps: 2 });
	assert.match(over.details.result.error, /the episode is over \(truncated\); call finish/);
});

test("a budget that ends on the solving step stops with success; --gym-max-steps bounds the default budget", async (t) => {
	const env = await fakeBridge({ meta: { max_steps: 10 }, solveAt: 2 });
	t.after(env.close);
	const policy = await fakePolicy();
	t.after(policy.close);
	const { s } = await start({ "env-url": env.url, "lerobot-url": policy.url, "gym-max-steps": "10" });
	process.exitCode = undefined;
	await s.emit("agent_start");
	const r = await s.run("lerobot_act", { steps: 2 });
	assert.deepEqual([r.details.result.lerobot.executed_steps, r.details.result.lerobot.stop_reason], [2, "success"]);
	const late = await fakeBridge({ meta: { max_steps: 10 } });
	t.after(late.close);
	const b = await start({ "env-url": late.url, "lerobot-url": policy.url, "gym-max-steps": "10" });
	process.exitCode = undefined;
	await b.s.emit("agent_start");
	await b.s.run("step", { action: [1, 1] });
	assert.equal(
		(await b.s.run("lerobot_act", {})).details.result.lerobot.requested_steps,
		9,
		"10 steps less the one taken",
	);
});

test("a checkpoint whose action has the robot's size starts", async (t) => {
	const box = { type: "box", size: 14, shape: [14], low: Array(14).fill(-1), high: Array(14).fill(1) };
	const env = await fakeBridge({ meta: { action_space: box } });
	t.after(env.close);
	const policy = await fakePolicy({ info: { action: { shape: [14] } } });
	t.after(policy.close);
	const { s, lines } = await start({ "env-url": env.url, "lerobot-url": policy.url });
	assert.ok(s.active().includes("lerobot_act"), lines.join(" | "));
	process.exitCode = undefined;
});

test("a call's steps are a whole number from 1 to MAX_STEPS", async (t) => {
	const env = await fakeBridge();
	t.after(env.close);
	const policy = await fakePolicy();
	t.after(policy.close);
	const { s } = await start({ "env-url": env.url, "lerobot-url": policy.url });
	process.exitCode = undefined;
	await s.emit("agent_start");
	for (const steps of [0, MAX_STEPS + 1, 1.5])
		await assert.rejects(s.run("lerobot_act", { steps }), /steps must be a whole number from 1 to 1000/);
	assert.equal(env.calls.filter((c) => c.method === "env.step").length, 0);
});

test("each call seeds the policy with the episode's seed plus the call's index; the task is the policy's", async (t) => {
	const env = await fakeBridge({ meta: { seed: 7, policy_task: "push it" } });
	t.after(env.close);
	const policy = await fakePolicy();
	t.after(policy.close);
	const { s } = await start({ "env-url": env.url, "lerobot-url": policy.url, seed: "7" });
	process.exitCode = undefined;
	await s.emit("agent_start");
	for (const want of [7, 8])
		assert.equal((await s.run("lerobot_act", { steps: 1 })).details.result.lerobot.seed, want);
	assert.deepEqual(
		policy.calls.filter((c) => c.method === "policy.reset").map((c) => c.kwargs.seed),
		[7, 8],
	);
	assert.deepEqual(
		s.entries.filter((e) => e.type === LEROBOT_ENTRY && e.data.kind === "act").map((e) => e.data.seed),
		[7, 8],
	);
	assert.ok(policy.calls.filter((c) => c.method === "policy.select_action").every((c) => c.args[1] === "push it"));
});

test("the start refuses a checkpoint the robot cannot feed or run, and a server that runs another", async (t) => {
	const cases: [Record<string, unknown>, Record<string, unknown>, Record<string, unknown>, RegExp][] = [
		[{ action: { shape: [14] } }, {}, {}, /predicts 14 action values, but this robot's action has 2/],
		[
			{},
			{ ok: false, problems: ["observation.state [2] is missing"], provided: { "observation.obs": [4] } },
			{},
			/does not fit lerobot\/diffusion_pusht: observation\.state \[2\] is missing\. The environment gives observation\.obs \[4\]; --lerobot-rename maps names/,
		],
		[
			{},
			{},
			{ "lerobot-policy": "lerobot/act_aloha" },
			/runs policy lerobot\/diffusion_pusht \(flags: lerobot\/act_aloha\)/,
		],
		[{}, {}, { "lerobot-revision": "main" }, /revision 046fc281 \(flags: main\)/],
		[{}, {}, { "lerobot-rename": '{"a": "b"}' }, /rename \{\}/],
		[{}, {}, { "lerobot-device": "cpu" }, /device cuda \(flags: cpu\)/],
	];
	for (const [info, check, flags, why] of cases) {
		const env = await fakeBridge();
		t.after(env.close);
		const policy = await fakePolicy({ info, check: Object.keys(check).length ? check : undefined });
		t.after(policy.close);
		const { s, lines } = await start({ "env-url": env.url, "lerobot-url": policy.url, ...flags });
		assert.deepEqual(s.active(), [], `${why}: no tools`);
		assert.ok(
			lines.some((l) => why.test(l)),
			`${why}: ${lines.join(" | ")}`,
		);
		assert.equal(process.exitCode, 1);
		process.exitCode = undefined;
	}
});

test("--vla-alone lerobot runs the policy to the episode's end without the planner", async (t) => {
	const env = await fakeBridge({ solveAt: 5 });
	t.after(env.close);
	// Without a checkpoint there is nothing to run: refused before the environment starts.
	const none = await start({ "env-url": env.url, "vla-alone": "lerobot" });
	assert.deepEqual(none.s.active(), []);
	assert.ok(
		none.lines.some((l) => /--vla-alone lerobot: .*pass --lerobot-policy <checkpoint>/.test(l)),
		none.lines.join(" | "),
	);
	assert.equal(env.calls.filter((c) => c.method === "env.reset").length, 0);
	process.exitCode = undefined;

	const policy = await fakePolicy();
	t.after(policy.close);
	const { s, lines } = await start({ "env-url": env.url, "lerobot-url": policy.url, "vla-alone": "lerobot" });
	assert.ok(s.active().includes("lerobot_act"), lines.join(" | "));
	const log = console.error;
	const said: string[] = [];
	console.error = (line: string) => said.push(String(line));
	let handled: unknown;
	try {
		handled = await s.emit("input", { text: "Solve the task.", source: "interactive" });
		await s.emit("session_shutdown");
	} finally {
		console.error = log;
	}
	process.exitCode = 0;
	assert.deepEqual(handled, { action: "handled" }, said.join("\n"));
	const result = s.entries.find((e) => e.type === "robot_result")?.data;
	assert.equal(result.planner, "vla");
	assert.equal(result.success, true);
	assert.deepEqual(result.vla_alone, {
		skill: "lerobot",
		tool: "lerobot_act",
		instruction: "",
		steps_budget: 300,
		env_steps: 5,
		stop_reason: "success",
		success: true,
	});
	process.exitCode = undefined;
});

test("--vla-alone runs a long episode in one policy run, never reset in between; --vla-alone-steps bounds it", async (t) => {
	const meta = { env_max_steps: 1500 };
	const env = await fakeBridge({ meta, solveAt: 1200 });
	t.after(env.close);
	const policy = await fakePolicy();
	t.after(policy.close);
	const quiet = async (flags: Record<string, unknown>) => {
		const { s } = await start({ "env-url": env.url, "lerobot-url": policy.url, "vla-alone": "lerobot", ...flags });
		const log = console.error;
		console.error = () => {};
		try {
			await s.emit("input", { text: "Solve the task.", source: "interactive" });
			await s.emit("session_shutdown");
		} finally {
			console.error = log;
		}
		process.exitCode = undefined;
		return s.entries.find((e) => e.type === "robot_result")?.data;
	};
	const whole = await quiet({});
	assert.deepEqual(
		[whole.vla_alone.steps_budget, whole.vla_alone.env_steps, whole.vla_alone.stop_reason, whole.success],
		[1500, 1200, "success", true],
	);
	assert.equal(policy.calls.filter((c) => c.method === "policy.reset").length, 1, "one fresh start for the episode");
	const bounded = await quiet({ "vla-alone-steps": "50" });
	assert.deepEqual(
		[bounded.vla_alone.steps_budget, bounded.vla_alone.env_steps, bounded.vla_alone.stop_reason, bounded.success],
		[50, 50, "budget", false],
	);
});

test("--vla-alone lerobot: a policy action --gym-limits refuses ends the episode as a scored one", async (t) => {
	const dir = mkdtempSync(join(tmpdir(), "lerobot-limits-"));
	t.after(() => rmSync(dir, { recursive: true, force: true }));
	const file = join(dir, "limits.yaml");
	const text = "action_low: 0\naction_high: 102.5\n";
	writeFileSync(file, text);
	const sha256 = createHash("sha256").update(text).digest("hex");
	const run = async (o: { crashAt?: number }) => {
		const limits = { mode: "refuse", clamped: 0, refused: 0 };
		const meta = { limits: { mode: "refuse", file, sha256 } };
		const env = await fakeBridge({ meta, limits, refuseAbove: 102.5, ...o });
		t.after(env.close);
		// The policy's actions are [101, 200], [102, 200], [103, 200], ...: the third is past the limits.
		const policy = await fakePolicy();
		t.after(policy.close);
		const flags = { "env-url": env.url, "lerobot-url": policy.url, "vla-alone": "lerobot", "gym-limits": file };
		const { s, lines } = await start(flags);
		assert.ok(s.active().includes("lerobot_act"), lines.join(" | "));
		const log = console.error;
		console.error = () => {};
		try {
			await s.emit("input", { text: "Solve the task.", source: "interactive" });
			await s.emit("session_shutdown");
		} finally {
			console.error = log;
		}
		process.exitCode = undefined;
		return s.entries.find((e) => e.type === "robot_result")?.data;
	};
	const refused = await run({});
	// The filter stopped the policy: a scored episode (eval.sh's status: failure), judged by the environment, with the
	// refusal recorded.
	assert.equal(refused.env_error, false);
	assert.equal(refused.error, undefined);
	assert.ok(!refused.planner_error);
	assert.equal(refused.success, false);
	assert.deepEqual(refused.limits, {
		mode: "refuse",
		sha256,
		clamped: 0,
		refused: 1,
		stopped: "env.step: action[0] = 103 is outside the limits' [0, 102.5] (--limits)",
	});
	assert.deepEqual(refused.vla_alone, {
		skill: "lerobot",
		tool: "lerobot_act",
		instruction: "",
		steps_budget: 300,
		env_steps: 2,
		stop_reason: "limits",
		success: false,
	});
	// Any other failure broke the run: an env_error, as without limits.
	const crashed = await run({ crashAt: 2 });
	assert.equal(crashed.env_error, true);
	assert.match(crashed.vla_alone.error, /env\.step: the simulator crashed/);
	assert.deepEqual(crashed.limits, { mode: "refuse", sha256, clamped: 0, refused: 0 });
});

test("the policy server starts in LeRobot's Python with the flags as its arguments", async (t) => {
	const dir = mkdtempSync(join(tmpdir(), "lerobot-py-"));
	t.after(() => rmSync(dir, { recursive: true, force: true }));
	const py = join(dir, "python");
	writeFileSync(py, `#!/usr/bin/env bash\nprintf '%s\\n' "$@" > "${dir}/argv"\nexit 3\n`);
	chmodSync(py, 0o755);
	const saved = ["PI_EMBODIED_LEROBOT_PYTHON", "PI_EMBODIED_CUDA_DEVICE"].map((k) => [k, process.env[k]] as const);
	t.after(() => {
		for (const [k, v] of saved) {
			if (v === undefined) delete process.env[k];
			else process.env[k] = v;
		}
	});
	process.env.PI_EMBODIED_LEROBOT_PYTHON = py;
	process.env.PI_EMBODIED_CUDA_DEVICE = "5";
	const env = await fakeBridge();
	t.after(env.close);
	const { s, lines } = await start({
		"env-url": env.url,
		"lerobot-policy": "lerobot/diffusion_pusht",
		"lerobot-revision": "046fc281",
		"lerobot-rename": '{"observation.obs": "observation.state"}',
		"lerobot-device": "cuda:0",
	});
	assert.deepEqual(s.active(), []);
	assert.ok(
		lines.some((l) => /exited \(3\)/.test(l)),
		lines.join(" | "),
	);
	process.exitCode = undefined;
	const argv = readFileSync(join(dir, "argv"), "utf8").trimEnd().split("\n");
	assert.deepEqual(argv.slice(0, argv.indexOf("--transport")), [
		...["-m", "pi_embodied_services.components.lerobot_policy_server"],
		...["--policy", "lerobot/diffusion_pusht", "--revision", "046fc281"],
		...["--rename", '{"observation.obs":"observation.state"}', "--device", "cuda:0", "--cuda-device", "5"],
	]);
});

test("LeRobot's Python: its own setting, else the venv setup.sh made, before the robot's generic one", async (t) => {
	const dir = mkdtempSync(join(tmpdir(), "lerobot-venv-"));
	t.after(() => rmSync(dir, { recursive: true, force: true }));
	const venv = join(dir, LEROBOT_VENV, "bin", "python");
	mkdirSync(join(dir, LEROBOT_VENV, "bin"), { recursive: true });
	for (const [path, name] of [
		[venv, "venv"],
		[join(dir, "own"), "own"],
		[join(dir, "generic"), "generic"],
	]) {
		writeFileSync(path, `#!/usr/bin/env bash\necho ${name} > "${dir}/which"\nexit 3\n`);
		chmodSync(path, 0o755);
	}
	const saved = ["PI_EMBODIED_LEROBOT_PYTHON", "PI_EMBODIED_PYTHON", "PI_EMBODIED_SERVICES"].map(
		(k) => [k, process.env[k]] as const,
	);
	t.after(() => {
		for (const [k, v] of saved) {
			if (v === undefined) delete process.env[k];
			else process.env[k] = v;
		}
	});
	process.env.PI_EMBODIED_SERVICES = dir;
	process.env.PI_EMBODIED_PYTHON = join(dir, "generic");
	const which = async () => {
		const env = await fakeBridge();
		t.after(env.close);
		const { s } = await start({ "env-url": env.url, "lerobot-policy": "lerobot/diffusion_pusht" });
		assert.deepEqual(s.active(), [], "the server exited: no tools");
		process.exitCode = undefined;
		return readFileSync(join(dir, "which"), "utf8").trim();
	};
	delete process.env.PI_EMBODIED_LEROBOT_PYTHON;
	assert.equal(await which(), "venv", "the venv setup.sh made, not the robot's generic Python");
	process.env.PI_EMBODIED_LEROBOT_PYTHON = join(dir, "own");
	assert.equal(await which(), "own");
	delete process.env.PI_EMBODIED_LEROBOT_PYTHON;
	rmSync(join(dir, LEROBOT_VENV), { recursive: true });
	assert.equal(await which(), "generic", "without that venv, the generic Python");
});

test("--replan-every steps ends lerobot_act; chunks and the signals do not start", async (t) => {
	const env = await fakeBridge({});
	t.after(env.close);
	const policy = await fakePolicy();
	t.after(policy.close);
	const urls = { "env-url": env.url, "lerobot-url": policy.url };
	const { s } = await start({ ...urls, "replan-every": "steps:3" });
	process.exitCode = undefined;
	const r = (await s.run("lerobot_act", { steps: 5 })).details.result.lerobot;
	assert.deepEqual([r.executed_steps, r.stop_reason, r.replan.trigger], [3, "replan", "steps"]);
	// A call that spends its own budget on that step was not cut.
	const whole = (await s.run("lerobot_act", { steps: 3 })).details.result.lerobot;
	assert.deepEqual([whole.stop_reason, "replan" in whole], ["budget", false]);
	for (const bad of [{ "replan-every": "chunks:3" }, { "replan-on": "stall" }, { "replan-on": "monitor" }]) {
		const { s: off, lines } = await start({ ...urls, ...bad });
		process.exitCode = undefined;
		assert.ok(!off.active().includes("lerobot_act"));
		assert.match(lines.join(" "), /cannot stop lerobot_act while it runs/);
	}
});
