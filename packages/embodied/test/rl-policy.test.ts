import assert from "node:assert/strict";
import { mkdirSync, mkdtempSync, readdirSync, readFileSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join, resolve } from "node:path";
import { test } from "node:test";
import { buildReport } from "../src/infra/eval-report.ts";
import { INTRODUCED, RL_POLICY_OFF } from "../src/infra/params.ts";
import { RL_POLICY } from "../src/primitives/lerobot.ts";
import gymBridge from "../src/robots/gym_bridge/index.ts";
import { codeApiReply } from "./helpers/code-api.ts";
import { type Call, fakeEnv, nd, stubPi } from "./sim-stub.ts";

const SHA = "a".repeat(64);
const META = {
	task: "CartPole-v1",
	seed: 3,
	instruction: "balance the pole",
	policy_task: "",
	action_space: { type: "discrete", size: 1, n: 2, start: 0 },
	action_doc: "one of 2",
	cameras: [],
	state_keys: ["obs"],
	max_steps: null,
	env_max_steps: 5,
	success_rule: "auto",
	success_doc: "the return",
	reward_threshold: 475,
	embodiment: "arm",
	kwargs: {},
	imports: [],
	gym: "gymnasium 1.4.0",
};
const FILE = "runs/cartpole/policy.npz";
const INFO = {
	service: "rl-policy",
	model: resolve(FILE),
	revision: SHA,
	rename: {},
	type: "pi-mlp/1",
	device: "cpu",
	inputs: { obs: { type: "STATE", shape: [4] } },
	action: { shape: [1] },
	n_action_steps: 1,
};

async function servers(t: { after: (f: () => void) => void }, over: { info?: object; check?: object } = {}) {
	let steps = 0;
	const packet = () => ({
		state: { obs: [0, 0, 0, 0] },
		reward: 1,
		return: steps,
		env_steps: steps,
		success: false,
		success_known: true,
		terminated: false,
		truncated: steps >= 5,
		ended: steps >= 5 ? "truncated" : null,
		info: {},
		images: {},
	});
	const env = await fakeEnv((c: Call) => {
		if (c.method === "env.get_env_meta") return META;
		if (c.method === "code.api") return codeApiReply("gym_bridge", c.kwargs.tier as string | undefined);
		if (c.method === "env.reset") {
			steps = 0;
			return [packet(), {}];
		}
		if (c.method === "env.observation") return { obs: [0, 0, 0, steps] };
		if (c.method === "env.step") {
			steps++;
			return [packet(), 1, false, false, {}];
		}
		return undefined;
	});
	const policy = await fakeEnv((c: Call) => {
		if (c.method === "policy.info") return { ...INFO, ...over.info };
		if (c.method === "policy.check") return over.check ?? { ok: true, problems: [], provided: { obs: [4] } };
		if (c.method === "policy.reset") return { ok: true };
		if (c.method === "policy.select_action") return nd("float32", [1], Buffer.from(Float32Array.from([1]).buffer));
		return undefined;
	});
	t.after(env.close);
	t.after(policy.close);
	return { env, policy };
}

/** The params a report of one episode with these flags compares runs by. */
function compared(params: Record<string, unknown>) {
	const out = mkdtempSync(join(tmpdir(), "rl-policy-"));
	try {
		mkdirSync(join(out, "e_s0"));
		const row = { robot: "gym_bridge", status: "success", success: true, params };
		writeFileSync(join(out, "e_s0", "result.json"), JSON.stringify(row));
		return buildReport(out).composition.params;
	} finally {
		rmSync(out, { recursive: true });
	}
}

async function start(flags: Record<string, unknown>) {
	const s = stubPi({ task: "CartPole-v1", seed: "3", ...flags });
	gymBridge(s.pi);
	const lines: string[] = [];
	const log = console.error;
	console.error = (line: string) => lines.push(String(line));
	try {
		await s.emit("session_start");
	} finally {
		console.error = log;
	}
	const failed = process.exitCode;
	process.exitCode = undefined;
	return { s, lines, failed };
}

test("without --rl-policy only its flags exist, at the defaults a report leaves out", async (t) => {
	const { env } = await servers(t);
	const { s } = await start({ "env-url": env.url });
	assert.equal(s.active().includes("rl_policy_act"), false);
	for (const [name, off] of Object.entries(RL_POLICY_OFF)) {
		assert.equal(String(s.flags[name] ?? ""), off, name);
		assert.deepEqual(INTRODUCED[name], { introduced: off, default: off }, name);
	}
	const flags = Object.fromEntries(Object.keys(RL_POLICY_OFF).map((k) => [k, s.flags[k]]));
	assert.deepEqual(compared({ "gym-success": "auto", ...flags }), { "gym-success": "auto" });
	assert.deepEqual(compared({ "rl-policy": FILE, "rl-trust": true }), { "rl-policy": FILE, "rl-trust": true });
});

test("no manifest names the tool: a manifest's digest is part of every run's record, with the policy or without", () => {
	const dir = new URL("../src/primitives/manifests/", import.meta.url);
	const files = readdirSync(dir, { recursive: true, encoding: "utf8" }).filter((f) => f.endsWith(".json"));
	assert.ok(files.length > 20);
	for (const f of files) assert.ok(!readFileSync(new URL(f, dir), "utf8").includes(RL_POLICY.tool), f);
});

test("rl_policy_act runs a policy file in closed loop, and the result names the file by its SHA-256", async (t) => {
	const { env, policy } = await servers(t);
	const { s, lines } = await start({
		"env-url": env.url,
		"rl-policy": FILE,
		"rl-revision": SHA,
		"rl-url": policy.url,
	});
	assert.ok(s.active().includes("rl_policy_act"), lines.join(" | "));
	assert.equal(s.active().includes("lerobot_act"), false);
	await s.emit("agent_start");
	const r = await s.run("rl_policy_act", { steps: 2 });
	assert.equal(r.details.result.rl_policy.executed_steps, 2);
	const rest = await s.run("rl_policy_act", {});
	assert.deepEqual(
		[rest.details.result.rl_policy.executed_steps, rest.details.result.rl_policy.stop_reason],
		[3, "episode_over"],
	);
	assert.deepEqual(env.calls.filter((c) => c.method === "env.step").map((c) => c.kwargs.action), Array(5).fill([1])); // biome-ignore format: one line
	await s.run("finish", { status: "failure", summary: "over" });
	await s.emit("agent_end", { messages: [] });
	const result = s.entries.find((e) => e.type === "robot_result")?.data;
	assert.deepEqual(
		[
			result.rl_policy,
			result.rl_policy_revision,
			result.rl_policy_type,
			result.rl_policy_calls,
			result.rl_policy_steps,
		],
		[resolve(FILE), SHA, "pi-mlp/1", 2, 5],
	);
	assert.equal("lerobot" in result || "rl_policy_version" in result, false);
	assert.ok(result.modules.includes("exec/policy:rl"), String(result.modules));
	assert.equal(result.modules.includes("exec/policy:lerobot"), false);
	assert.ok(s.entries.some((e) => e.type === RL_POLICY.entry && e.data.kind === "start"));
});

test("--vla-alone rl-policy runs the file to the episode's end without a planner", async (t) => {
	const { env, policy } = await servers(t);
	const none = await start({ "env-url": env.url, "vla-alone": "rl-policy" });
	assert.ok(none.failed && none.lines.some((l) => /pass --rl-policy <file>/.test(l)), none.lines.join(" | "));
	const { s } = await start({ "env-url": env.url, "rl-url": policy.url, "vla-alone": "rl-policy" });
	const log = console.error;
	console.error = () => {};
	try {
		await s.emit("input", { text: "Solve the task.", source: "interactive" });
		await s.emit("session_shutdown");
	} finally {
		console.error = log;
		process.exitCode = undefined;
	}
	const result = s.entries.find((e) => e.type === "robot_result")?.data;
	assert.equal(result.env_steps, 5);
	assert.equal(result.rl_policy_steps, 5);
	assert.equal(env.calls.filter((c) => c.method === "env.step").length, 5);
});

test("a policy that is not the file named, does not fit, or an option without one stops the start", async (t) => {
	const cases: [object, object, RegExp][] = [
		[
			{ info: { revision: "b".repeat(64) } },
			{ "rl-revision": SHA },
			/RL policy server runs revision b+ \(flags: a+\)/,
		],
		[{ info: { action: { shape: [3] } } }, {}, /predicts 3 action values, but this robot's action has 1/],
		[
			{
				check: {
					ok: false,
					problems: ["the policy reads 8 numbers, the observation has 4"],
					provided: { obs: [4] },
				},
			},
			{},
			/the policy reads 8 numbers, the observation has 4\. The environment gives obs \[4\]\.$/,
		],
	];
	for (const [over, flags, why] of cases) {
		const { env, policy } = await servers(t, over);
		const r = await start({ "env-url": env.url, "rl-url": policy.url, ...flags });
		assert.ok(r.failed && r.lines.some((l) => why.test(l)), `${why}: ${r.lines.join(" | ")}`);
	}
	const { env } = await servers(t);
	const stray = await start({ "env-url": env.url, "rl-trust": true });
	assert.ok(
		stray.lines.some((l) => /--rl-trust configure --rl-policy: it needs one/.test(l)),
		stray.lines.join(" | "),
	);
});
