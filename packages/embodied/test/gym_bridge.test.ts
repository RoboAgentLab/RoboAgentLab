import assert from "node:assert/strict";
import { chmodSync, mkdtempSync, readFileSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { delimiter, join } from "node:path";
import { test } from "node:test";
import gymBridge, {
	BACKENDS,
	cellTag,
	EMBODIMENTS,
	parseKwargs,
	safeName,
	TOOLS,
} from "../src/robots/gym_bridge/index.ts";
import { codeApiReply } from "./helpers/code-api.ts";
import { type Call, checkSimExplore, fakeEnv, rgb, stubPi } from "./sim-stub.ts";

const META = {
	task: "CartPole-v1",
	seed: 0,
	instruction: "balance the pole",
	action_space: { type: "discrete", n: 2, start: 0, size: 1 },
	action_doc: "one integer from 0 to 1 (Discrete 2)",
	cameras: ["render", "wrist"],
	state_keys: ["obs"],
	max_steps: null,
	env_max_steps: 500,
	success_rule: "auto",
	success_doc: "the episode's return (its total reward) reaching 475 when the episode ends: keep acting until it ends",
	reward_threshold: 475,
	embodiment: "arm",
	kwargs: {},
	imports: [],
	gym: "gymnasium 1.2.0",
};

/**
 * A fake gym bridge env server running CartPole-v1 at seed 0: each step adds a reward of 1; with `solveAt` the episode
 * succeeds at that step, with `endAt` it is truncated there.
 */
async function fakeBridge(o: { meta?: Record<string, unknown>; solveAt?: number; endAt?: number } = {}) {
	let steps = 0;
	const packet = () => ({
		state: { obs: [0.012345678, -0.5, 0, 1] },
		reward: steps ? 1 : null,
		return: steps,
		env_steps: steps,
		success: o.solveAt !== undefined && steps >= o.solveAt,
		success_known: true,
		terminated: false,
		truncated: o.endAt !== undefined && steps >= o.endAt,
		ended: o.endAt !== undefined && steps >= o.endAt ? "truncated" : null,
		info: { distance: 0.25 },
		images: { render: rgb(4, 6), wrist: rgb(2, 2) },
	});
	return fakeEnv((c: Call) => {
		if (c.method === "env.get_env_meta") return { ...META, ...o.meta };
		if (c.method === "code.api") return codeApiReply("gym_bridge", c.kwargs.tier as string | undefined);
		if (c.method === "env.reset") {
			steps = 0;
			return [packet(), { seed: 0 }];
		}
		if (c.method === "env.step") {
			steps++;
			return [packet(), 1, false, false, {}];
		}
		if (c.method === "env.chunk_step") {
			const n = c.kwargs.actions.length;
			steps += n;
			return [packet(), Array(n).fill(1), false, false, { executed: n, info: {}, stopped: "success" }];
		}
		if (c.method === "code.run")
			return {
				status: "ran",
				steps: 3,
				success: true,
				result: null,
				calls: [],
				frames: [rgb(4, 6)],
				obs: { ...packet(), env_steps: 3, success: true },
			};
		return undefined;
	});
}

test("the flags: the environment, its arguments, its success rule and embodiment", () => {
	const s = stubPi();
	gymBridge(s.pi);
	for (const name of [
		"task",
		"seed",
		"gym-import",
		"gym-kwargs",
		"gym-success",
		"gym-max-steps",
		"gym-instruction",
		"gym-embodiment",
		"gym-render",
		"gym-backend",
		"env-url",
	])
		assert.ok(name in s.flags, name);
	assert.equal(s.flags.task, "CartPole-v1");
	assert.equal(s.flags["gym-success"], "auto");
	assert.equal(s.flags["gym-backend"], "gym");
	assert.deepEqual(BACKENDS, ["gym", "isaaclab"]);
	assert.ok(EMBODIMENTS.includes("quadruped"));
	assert.equal(safeName("my_pkg.envs:make_env"), "my_pkg.envs_make_env");
	assert.equal(safeName("ALE/Pong-v5"), "ALE_Pong-v5");
	// The memory cell of a callable is named as eval.sh names its directory.
	assert.equal(cellTag("my_pkg.envs:make_env", "2"), "gym_my_pkg.envs_make_env_s2");
	assert.deepEqual(parseKwargs(' {"level": 2} '), { level: 2 });
	assert.deepEqual(parseKwargs(""), {});
	assert.throws(() => parseKwargs("[1]"), /must be a JSON object/);
	assert.throws(() => parseKwargs("{"), /is not JSON/);
});

test("step and chunk_step run the env server's methods; the observation, its images and the result", async (t) => {
	const env = await fakeBridge({ solveAt: 3 });
	t.after(env.close);
	const s = stubPi({ "env-url": env.url });
	gymBridge(s.pi);
	await s.emit("session_start");
	process.exitCode = undefined;
	assert.deepEqual(
		TOOLS.filter((n) => !s.active().includes(n)),
		[],
	);
	const prompt = (await s.emit("before_agent_start", { systemPrompt: "base" })).systemPrompt as string;
	assert.match(prompt, /Task: balance the pole/);
	assert.match(
		prompt,
		/Environment: CartPole-v1\. .* Success: the episode's return \(its total reward\) reaching 475 when the episode ends: keep acting until it ends\. The task/,
	);
	assert.match(prompt, /An action is one integer from 0 to 1 \(Discrete 2\)/);
	assert.match(prompt, /\(at most 500 steps\)/);
	assert.match(prompt, /\(render, wrist\)/);
	assert.doesNotMatch(prompt, /\{\{\w+\}\}/);
	await s.emit("agent_start");

	const v = await s.run("view_env_state", {});
	assert.equal(v.details.step, 0);
	assert.deepEqual(v.details.images, ["render 6x4", "wrist 2x2"]);
	assert.deepEqual(
		v.content.map((c: { type: string }) => c.type),
		["text", "image", "image"],
	);
	// The planner's text rounds the numbers; nothing of the images is in it.
	assert.deepEqual(JSON.parse(v.content[0].text).observation.state.obs, [0.012346, -0.5, 0, 1]);
	assert.equal(JSON.parse(v.content[0].text).observation.images, undefined);

	const r = await s.run("step", { action: [1] });
	assert.deepEqual(env.calls.find((c) => c.method === "env.step")!.kwargs, { action: [1] });
	assert.equal(r.details.result.reward, 1);
	assert.equal(r.details.step, 1);
	assert.deepEqual(r.details.episode, { terminated: false, truncated: false, ended: null });
	// An argument the manifest does not declare never reaches the server.
	await assert.rejects(s.run("step", { action: [1], render: true }), /render/);
	assert.equal(env.calls.filter((c) => c.method === "env.step").length, 1);
	// All frames of a chunk are a program's option only.
	await assert.rejects(s.run("chunk_step", { actions: [[0]], return_all_frames: true }), /return_all_frames/);
	assert.equal(env.calls.filter((c) => c.method === "env.chunk_step").length, 0);

	const c = await s.run("chunk_step", { actions: [[0], [1]] });
	assert.deepEqual(env.calls.find((x) => x.method === "env.chunk_step")!.kwargs, { actions: [[0], [1]] });
	assert.equal(c.details.result.executed, 2);
	assert.equal(c.details.result.stopped, "success");
	assert.equal(c.details.success, true);
	assert.equal(c.details.terminated, true, "exploration's success signal is the environment's success");

	// Solved: both refuse and nothing reaches the server.
	const again = await s.run("step", { action: [0] });
	assert.match(again.details.result.error, /already solved/);
	assert.equal(env.calls.filter((x) => x.method === "env.step").length, 1);
	await s.run("finish", { status: "success", summary: "balanced" });
	await s.emit("agent_end", { messages: [] });
	const result = s.entries.find((e) => e.type === "robot_result")?.data;
	assert.equal(result.robot, "gym_bridge");
	assert.equal(result.task, "CartPole-v1");
	assert.equal(result.success, true);
	assert.equal(result.success_rule, "auto");
	assert.equal(result.env_steps, 3);
	assert.equal(result.return, 3);
	assert.equal(result.gym, "gymnasium 1.2.0");
	assert.ok(result.modules.includes("env/gym-bridge"), String(result.modules));
	assert.ok(!result.modules.includes("env/isaac-lab"), String(result.modules));
});

test("an Isaac Lab task: the run records env/isaac-lab under the bridge", async (t) => {
	const env = await fakeBridge({ meta: { task: "Isaac-Reach-Franka", backend: "isaaclab" }, solveAt: 1 });
	t.after(env.close);
	const s = stubPi({ "env-url": env.url, task: "Isaac-Reach-Franka", "gym-backend": "isaaclab" });
	gymBridge(s.pi);
	await s.emit("session_start");
	assert.equal(process.exitCode, undefined);
	await s.emit("agent_start");
	await s.run("step", { action: [1] });
	await s.run("finish", { status: "success", summary: "reached" });
	await s.emit("agent_end", { messages: [] });
	const result = s.entries.find((e) => e.type === "robot_result")?.data;
	assert.equal(result.success, true);
	assert.ok(
		result.modules.includes("env/isaac-lab") && result.modules.includes("env/gym-bridge"),
		String(result.modules),
	);
});

test("after the episode ended, step and chunk_step refuse without calling the server", async (t) => {
	const env = await fakeBridge({ endAt: 1 });
	t.after(env.close);
	const s = stubPi({ "env-url": env.url });
	gymBridge(s.pi);
	await s.emit("session_start");
	process.exitCode = undefined;
	await s.run("step", { action: [1] });
	for (const [name, params] of [
		["step", { action: [1] }],
		["chunk_step", { actions: [[1]] }],
	] as const) {
		const r = await s.run(name, params);
		assert.match(r.details.result.error, /the episode is over \(truncated\); call finish/);
	}
	assert.equal(env.calls.filter((c) => c.method === "env.step").length, 1);
	assert.equal(env.calls.filter((c) => c.method === "env.chunk_step").length, 0);
});

test("a server that runs something else than the flags ask for, and bad flags, refuse the start", async (t) => {
	const cases: [Record<string, unknown>, Record<string, unknown>, RegExp][] = [
		[{ task: "Pendulum-v1" }, {}, /runs the environment Pendulum-v1, not what the flags ask for/],
		[{ seed: 3 }, {}, /runs seed 3, not what the flags ask for/],
		[{ success_rule: "none" }, {}, /--gym-success none/],
		[{ kwargs: { level: 1 } }, { "gym-kwargs": '{"level": 2}' }, /--gym-kwargs \{"level":1\}/],
		[{ imports: ["a"] }, {}, /--gym-import a/],
		[{ embodiment: "quadruped" }, {}, /--gym-embodiment quadruped/],
		[{ max_steps: 5 }, {}, /--gym-max-steps 5/],
		[{}, { "gym-instruction": "swing up" }, /the instruction "balance the pole"/],
		[{}, { "gym-kwargs": "[]" }, /--gym-kwargs must be a JSON object/],
		[{}, { "gym-max-steps": "-1" }, /--gym-max-steps must be a whole number/],
		[{}, { "gym-embodiment": "boat" }, /unknown --gym-embodiment boat/],
		[{ backend: "isaaclab" }, {}, /runs --gym-backend isaaclab, not what the flags ask for/],
		// A server from before the backends serves gym environments only.
		[{}, { "gym-backend": "isaaclab" }, /runs --gym-backend gym, not what the flags ask for/],
		[{}, { "gym-backend": "mujoco" }, /unknown --gym-backend mujoco; one of gym, isaaclab/],
		[{}, { seed: "x" }, /--seed must be a number/],
	];
	for (const [meta, flags, why] of cases) {
		const env = await fakeBridge({ meta });
		t.after(env.close);
		const s = stubPi({ "env-url": env.url, ...flags });
		gymBridge(s.pi);
		const lines: string[] = [];
		const log = console.error;
		console.error = (line: string) => lines.push(String(line));
		try {
			await s.emit("session_start");
		} finally {
			console.error = log;
		}
		assert.deepEqual(s.active(), [], `${JSON.stringify(flags)} ${JSON.stringify(meta)}: no tools`);
		assert.equal(process.exitCode, 1);
		assert.ok(
			lines.some((l) => why.test(l)),
			`${why}: ${lines.join(" | ")}`,
		);
		assert.equal(env.calls.filter((c) => c.method === "env.reset").length, 0, "nothing was reset");
		process.exitCode = undefined;
	}
});

test("the env server starts in the environment's Python with the flags as its arguments", async (t) => {
	const dir = mkdtempSync(join(tmpdir(), "gym-bridge-py-"));
	t.after(() => rmSync(dir, { recursive: true, force: true }));
	// A Python that records how it was started, then exits: the robot's start fails closed.
	const py = join(dir, "python");
	writeFileSync(
		py,
		`#!/usr/bin/env bash\nprintf '%s\\n' "$@" > "${dir}/argv"\nprintf '%s\\n' "$PYTHONPATH" "\${MUJOCO_GL-unset}" > "${dir}/env"\nexit 3\n`,
	);
	chmodSync(py, 0o755);
	const saved = ["PI_EMBODIED_GYM_PYTHON", "PI_EMBODIED_GYM_PATH", "MUJOCO_GL"].map(
		(k) => [k, process.env[k]] as const,
	);
	t.after(() => {
		for (const [k, v] of saved) {
			if (v === undefined) delete process.env[k];
			else process.env[k] = v;
		}
	});
	process.env.PI_EMBODIED_GYM_PYTHON = py;
	process.env.PI_EMBODIED_GYM_PATH = ["/repo/src", "/repo/extra"].join(delimiter);
	delete process.env.MUJOCO_GL;
	const s = stubPi({
		task: "my_pkg.envs:make_env",
		seed: "3",
		"gym-import": " pkg_a, pkg_b ,",
		"gym-kwargs": '{"level": 2, "goal": [1, 2]}',
		"gym-success": "info:goal_reached",
		"gym-max-steps": "40",
		"gym-instruction": "reach the goal",
		"gym-embodiment": "quadruped",
		"gym-render": false,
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
	assert.deepEqual(s.active(), []);
	assert.ok(
		lines.some((l) => /env server exited \(3\)/.test(l)),
		lines.join(" | "),
	);
	process.exitCode = undefined;
	const argv = readFileSync(join(dir, "argv"), "utf8").trimEnd().split("\n");
	assert.deepEqual(argv.slice(0, argv.indexOf("--transport")), [
		...["-m", "pi_embodied_services.robots.gym_bridge.env_server"],
		...["--env", "my_pkg.envs:make_env", "--seed", "3", "--kwargs", '{"level":2,"goal":[1,2]}'],
		...["--import", "pkg_a", "--import", "pkg_b"],
		...["--success", "info:goal_reached", "--max-steps", "40", "--embodiment", "quadruped"],
		...["--instruction", "reach the goal", "--no-render"],
	]);
	const [pythonPath, gl] = readFileSync(join(dir, "env"), "utf8").trimEnd().split("\n");
	assert.deepEqual(
		pythonPath.split(delimiter).slice(1),
		["/repo/src", "/repo/extra"],
		"the services tree, then the repository's",
	);
	assert.match(pythonPath.split(delimiter)[0], /services$/);
	assert.equal(gl, process.platform === "linux" ? "egl" : "unset", "MuJoCo renders through EGL on Linux");
});

test("--gym-backend isaaclab starts the env server in Isaac Lab's Python, its EULA accepted", async (t) => {
	const dir = mkdtempSync(join(tmpdir(), "gym-bridge-isaac-"));
	t.after(() => rmSync(dir, { recursive: true, force: true }));
	const py = join(dir, "python");
	writeFileSync(
		py,
		`#!/usr/bin/env bash\nprintf '%s\\n' "$@" > "${dir}/argv"\nprintf '%s\\n' "\${OMNI_KIT_ACCEPT_EULA-unset}" > "${dir}/env"\nexit 3\n`,
	);
	chmodSync(py, 0o755);
	const saved = ["PI_EMBODIED_GYM_PYTHON", "PI_EMBODIED_ISAACLAB_PYTHON", "OMNI_KIT_ACCEPT_EULA"].map(
		(k) => [k, process.env[k]] as const,
	);
	t.after(() => {
		for (const [k, v] of saved) {
			if (v === undefined) delete process.env[k];
			else process.env[k] = v;
		}
	});
	// The gym Python must not start an Isaac Lab task.
	process.env.PI_EMBODIED_GYM_PYTHON = join(dir, "no-such-python");
	process.env.PI_EMBODIED_ISAACLAB_PYTHON = py;
	delete process.env.OMNI_KIT_ACCEPT_EULA;
	const s = stubPi({ task: "Isaac-Reach-Franka", "gym-backend": "isaaclab", "gym-kwargs": '{"episode_length_s": 4}' });
	gymBridge(s.pi);
	const log = console.error;
	console.error = () => {};
	try {
		await s.emit("session_start");
	} finally {
		console.error = log;
	}
	assert.deepEqual(s.active(), []);
	process.exitCode = undefined;
	const argv = readFileSync(join(dir, "argv"), "utf8").trimEnd().split("\n");
	assert.deepEqual(argv.slice(0, argv.indexOf("--transport")), [
		...["-m", "pi_embodied_services.robots.gym_bridge.env_server"],
		...["--env", "Isaac-Reach-Franka", "--seed", "0", "--kwargs", '{"episode_length_s":4}'],
		...["--success", "auto", "--max-steps", "0", "--embodiment", "arm"],
		...["--backend", "isaaclab"],
	]);
	assert.equal(readFileSync(join(dir, "env"), "utf8").trim(), "YES");
});

test("memory and exploration: reset restarts the seeded start, the cell is gym_<env>_s<seed>", async (t) => {
	const env = await fakeBridge();
	t.after(env.close);
	await checkSimExplore({
		load: gymBridge,
		values: { "env-url": env.url, task: "CartPole-v1", seed: "0" },
		tag: "gym_CartPole-v1_s0",
		resets: () => env.calls.filter((c) => c.method === "env.reset").length,
		observe: "view_env_state",
		distil: true,
	});
});

test("--code=true: run_code runs on the env server; its observation becomes the state and the result's", async (t) => {
	const env = await fakeBridge();
	t.after(env.close);
	const s = stubPi({ "env-url": env.url, code: "true", "code-api": "low" });
	gymBridge(s.pi);
	await s.emit("session_start");
	process.exitCode = undefined;
	assert.ok(s.active().includes("run_code"), String(s.active()));
	await s.emit("agent_start");
	const r = await s.run("run_code", { code: "chunk_step([[1]] * 3)" });
	const run = env.calls.find((c) => c.method === "code.run")!;
	assert.equal(run.kwargs.tier, "low");
	assert.equal(r.details.success, true);
	assert.equal(r.details.step, 3, "the server's step count, from the run's observation");
	const again = await s.run("run_code", { code: "step([1])" });
	assert.match(again.content[0].text, /already solved/);
	assert.equal(env.calls.filter((c) => c.method === "code.run").length, 1);
	await s.run("finish", { status: "success", summary: "balanced" });
	await s.emit("agent_end", { messages: [] });
	const result = s.entries.find((e) => e.type === "robot_result")?.data;
	assert.equal(result.success, true);
	assert.equal(result.env_steps, 3);
	assert.equal(result.code, "true");
});
