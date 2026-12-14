import assert from "node:assert/strict";
import { chmodSync, mkdtempSync, readFileSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { test } from "node:test";
import navSim, { cellTag, TASKS, TOOLS } from "../src/robots/nav_sim/index.ts";
import { codeApiReply } from "./helpers/code-api.ts";
import { type Call, checkSimExplore, fakeEnv, rgb, stubPi } from "./sim-stub.ts";

const META = {
	task: "objectnav",
	scene: "FloorPlan_Train1_1",
	target: "Television",
	seed: 0,
	instruction: "Find a Television and stop with it in view, within 1 m of it.",
	cameras: ["rgb"],
	env_max_steps: 500,
	success_doc: "calling `stop_here` with a Television in view, within 1 m of it",
	success_distance: 1,
	step_m: 0.25,
	turn_deg: 30,
	look_deg: 30,
	backend: "ai2thor",
	simulator: "ai2thor 5.0.0",
};

/**
 * A fake nav-sim env server: every navigation call is one action; `stop_here` ends the episode, a success when
 * `near`; with `endAt` the episode is truncated at that step. The record's distances are never in an observation
 * but on the ending step's info, as the env server gives them.
 */
async function fakeNav(o: { meta?: Record<string, unknown>; near?: boolean; endAt?: number } = {}) {
	let steps = 0;
	let stopped = false;
	const ended = () => (stopped ? "terminated" : o.endAt !== undefined && steps >= o.endAt ? "truncated" : null);
	const success = () => stopped && o.near === true;
	const metrics = () => ({
		success: success(),
		spl: success() ? 0.8 : 0,
		path_length: 0.25 * steps,
		shortest_path_length: 2,
		distance_to_goal: 1.2345678,
	});
	const packet = () => ({
		state: { pose: [0, 0.25 * steps, 0.012345678], horizon: [0] },
		reward: steps ? 0 : null,
		return: 0,
		env_steps: steps,
		success: success(),
		success_known: true,
		terminated: stopped,
		truncated: ended() === "truncated",
		ended: ended(),
		info: { success: success(), last_action_success: true, ...(ended() ? metrics() : {}) },
		images: { rgb: rgb(4, 6) },
	});
	return fakeEnv((c: Call) => {
		if (c.method === "env.get_env_meta") return { ...META, ...o.meta };
		if (c.method === "code.api") return codeApiReply("nav_sim", c.kwargs.tier as string | undefined);
		if (c.method === "env.nav_metrics") return metrics();
		if (c.method === "env.reset") {
			steps = 0;
			stopped = false;
			return [packet(), { seed: 0 }];
		}
		if (["env.move_ahead", "env.turn", "env.tilt_camera", "env.stop_here"].includes(c.method)) {
			steps++;
			if (c.method === "env.stop_here") stopped = true;
			const collided = c.method === "env.move_ahead" && c.kwargs.distance === 5;
			return [
				packet(),
				[0],
				stopped,
				false,
				{ executed: 1, info: {}, ...(collided ? { stopped: "collided" } : ended() ? { stopped: ended() } : {}) },
			];
		}
		if (c.method === "code.run") {
			steps += 3;
			stopped = true;
			return {
				status: "ran",
				steps: 3,
				success: success(),
				result: null,
				calls: [],
				frames: [rgb(4, 6)],
				obs: packet(),
			};
		}
		return undefined;
	});
}

test("the flags and the memory cell", () => {
	const s = stubPi();
	navSim(s.pi);
	for (const name of ["task", "scene", "target", "seed", "nav-max-steps", "env-url"]) assert.ok(name in s.flags, name);
	assert.equal(s.flags.task, "objectnav");
	assert.equal(s.flags.scene, "FloorPlan_Train1_1");
	assert.equal(s.flags["nav-max-steps"], "500");
	assert.deepEqual(TASKS, ["objectnav", "pointnav"]);
	assert.deepEqual(TOOLS, ["view_env_state", "move_ahead", "turn", "tilt_camera", "stop_here", "finish"]);
	assert.equal(cellTag("objectnav", "FloorPlan_Train1_1", "2"), "nav_objectnav_FloorPlan_Train1_1_s2");
	assert.equal(cellTag("pointnav", "a/b c", "0"), "nav_pointnav_a_b_c_s0");
});

test("the navigation tools run the env server's methods; stop_here ends the episode; the result records SPL", async (t) => {
	const env = await fakeNav({ near: true });
	t.after(env.close);
	const s = stubPi({ "env-url": env.url });
	navSim(s.pi);
	await s.emit("session_start");
	process.exitCode = undefined;
	assert.deepEqual(
		TOOLS.filter((n) => !s.active().includes(n)),
		[],
	);
	const prompt = (await s.emit("before_agent_start", { systemPrompt: "base" })).systemPrompt as string;
	assert.match(prompt, /Task: Find a Television and stop with it in view, within 1 m of it\./);
	assert.match(prompt, /Scene: FloorPlan_Train1_1\. .* Success: calling `stop_here` with a Television in view/);
	assert.match(prompt, /ends after 500 actions, as a failure/);
	assert.match(prompt, /moves on the floor in 0\.25 m steps and turns 30 degrees at a time/);
	assert.match(prompt, /tilts the camera 30 degrees/);
	assert.doesNotMatch(prompt, /pointgoal/);
	assert.doesNotMatch(prompt, /\{\{\w+\}\}/);
	await s.emit("agent_start");

	const v = await s.run("view_env_state", {});
	assert.equal(v.details.step, 0);
	assert.deepEqual(v.details.images, ["rgb 6x4"]);
	assert.deepEqual(
		v.content.map((c: { type: string }) => c.type),
		["text", "image"],
	);
	assert.deepEqual(JSON.parse(v.content[0].text).observation.state.pose, [0, 0, 0.012346]);

	const m = await s.run("move_ahead", { distance: 1 });
	assert.deepEqual(env.calls.find((c) => c.method === "env.move_ahead")!.kwargs, { distance: 1 });
	assert.deepEqual(m.details.result, { executed: 1 });
	assert.equal(m.details.step, 1);
	const blocked = await s.run("move_ahead", { distance: 5 });
	assert.equal(blocked.details.result.stopped, "collided");
	await s.run("turn", { direction: "left", degrees: 90 });
	assert.deepEqual(env.calls.find((c) => c.method === "env.turn")!.kwargs, { direction: "left", degrees: 90 });
	await s.run("tilt_camera", { direction: "down" });
	assert.deepEqual(env.calls.find((c) => c.method === "env.tilt_camera")!.kwargs, { direction: "down" });
	// What the manifest does not declare never reaches the server.
	await assert.rejects(s.run("move_ahead", { distance: 1, speed: 2 }), /speed/);
	await assert.rejects(s.run("turn", { direction: "left", times: 3 }), /times/);
	assert.equal(env.calls.filter((c) => c.method === "env.turn").length, 1);
	assert.equal(env.calls.filter((c) => c.method === "env.move_ahead").length, 2);

	const done = await s.run("stop_here", {});
	assert.equal(done.details.success, true);
	assert.equal(done.details.terminated, true, "exploration's success signal is the simulator's success");
	assert.deepEqual(done.details.episode, { terminated: true, truncated: false, ended: "terminated" });
	// The record's distances are never the planner's, not even on the ending step.
	for (const r of [v, m, blocked, done]) {
		assert.doesNotMatch(r.content[0].text, /distance_to_goal|spl|path_length|1\.2345/);
		assert.equal(r.details.observation.info.last_action_success, true);
	}

	// Ended: every action refuses and nothing reaches the server.
	const before = env.calls.length;
	for (const [name, params] of [
		["move_ahead", {}],
		["turn", { direction: "left" }],
		["tilt_camera", { direction: "up" }],
		["stop_here", {}],
	] as const) {
		const r = await s.run(name, params);
		assert.match(r.details.result.error, /the episode is over \(terminated\); call finish/);
	}
	assert.equal(env.calls.length, before);
	await s.run("finish", { status: "success", summary: "found it" });
	await s.emit("agent_end", { messages: [] });
	const result = s.entries.find((e) => e.type === "robot_result")?.data;
	assert.equal(result.robot, "nav_sim");
	assert.deepEqual(
		[result.task, result.scene, result.target, result.seed, result.success, result.env_steps, result.ended],
		["objectnav", "FloorPlan_Train1_1", "Television", 0, true, 5, "terminated"],
	);
	assert.deepEqual(
		[result.spl, result.path_length, result.shortest_path_length, result.distance_to_goal, result.simulator],
		[0.8, 1.25, 2, 1.2345678, "ai2thor 5.0.0"],
	);
	for (const mod of ["env/nav-sim", "env/ai2-thor", "act/nav", "act/tools", "obs/rgb"])
		assert.ok(result.modules.includes(mod), `${mod}: ${result.modules}`);
});

test("an episode that never stopped is a failure, with its distance left on record", async (t) => {
	const env = await fakeNav({ meta: { task: "pointnav", target: "" } });
	t.after(env.close);
	const s = stubPi({ "env-url": env.url, task: "pointnav" });
	navSim(s.pi);
	await s.emit("session_start");
	process.exitCode = undefined;
	const prompt = (await s.emit("before_agent_start", { systemPrompt: "base" })).systemPrompt as string;
	assert.match(prompt, /`pointgoal` the goal as \[metres away, degrees to turn right to face it\]/);
	await s.emit("agent_start");
	await s.run("move_ahead", {});
	const fin = await s.run("finish", { status: "success", summary: "there" });
	assert.match(fin.content[0].text, /success=false/);
	await s.emit("agent_end", { messages: [] });
	const result = s.entries.find((e) => e.type === "robot_result")?.data;
	assert.deepEqual(
		[result.success, result.ended, result.spl, result.path_length, result.distance_to_goal, result.target],
		[false, null, 0, 0.25, 1.2345678, ""],
	);
});

test("the step limit ends the episode: the tools refuse after it", async (t) => {
	const env = await fakeNav({ endAt: 1 });
	t.after(env.close);
	const s = stubPi({ "env-url": env.url });
	navSim(s.pi);
	await s.emit("session_start");
	process.exitCode = undefined;
	const r = await s.run("turn", { direction: "right" });
	assert.equal(r.details.result.stopped, "truncated");
	const again = await s.run("stop_here", {});
	assert.match(again.details.result.error, /the episode is over \(truncated\); call finish/);
	assert.equal(env.calls.filter((c) => c.method === "env.stop_here").length, 0);
});

test("a server that runs something else than the flags ask for, and bad flags, refuse the start", async (t) => {
	const cases: [Record<string, unknown>, Record<string, unknown>, RegExp][] = [
		[{ task: "pointnav" }, {}, /runs the task pointnav, not what the flags ask for/],
		[{ scene: "FloorPlan1" }, {}, /runs the scene FloorPlan1/],
		[{ seed: 3 }, {}, /runs seed 3/],
		[{}, { target: "Mug" }, /runs the target Television/],
		[{ target: "" }, { target: "Mug" }, /runs the target \(none\)/],
		[{ env_max_steps: 50 }, {}, /--nav-max-steps 50/],
		[{}, { task: "vln" }, /unknown --task vln; one of objectnav, pointnav/],
		[{}, { scene: " " }, /--scene names the AI2-THOR scene/],
		[{}, { task: "pointnav", target: "Mug" }, /--target names ObjectNav's target type/],
		[{}, { "nav-max-steps": "0" }, /--nav-max-steps must be a whole number of 1 or more/],
		[{}, { seed: "x" }, /--seed must be a number/],
	];
	for (const [meta, flags, why] of cases) {
		const env = await fakeNav({ meta });
		t.after(env.close);
		const s = stubPi({ "env-url": env.url, ...flags });
		navSim(s.pi);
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
	// A drawn target is whatever the seed gave: no --target, no comparison.
	const env = await fakeNav({ meta: { target: "Mug" } });
	t.after(env.close);
	const s = stubPi({ "env-url": env.url });
	navSim(s.pi);
	await s.emit("session_start");
	assert.equal(process.exitCode, undefined);
	assert.ok(s.active().includes("stop_here"));
});

test("the env server starts in AI2-THOR's Python with the flags as its arguments", async (t) => {
	const dir = mkdtempSync(join(tmpdir(), "nav-sim-py-"));
	t.after(() => rmSync(dir, { recursive: true, force: true }));
	// A Python that records how it was started, then exits: the robot's start fails closed.
	const py = join(dir, "python");
	writeFileSync(
		py,
		`#!/usr/bin/env bash\nprintf '%s\\n' "$@" > "${dir}/argv"\nprintf '%s\\n' "$PYTHONPATH" > "${dir}/env"\nexit 3\n`,
	);
	chmodSync(py, 0o755);
	const saved = process.env.PI_EMBODIED_NAV_PYTHON;
	t.after(() => {
		if (saved === undefined) delete process.env.PI_EMBODIED_NAV_PYTHON;
		else process.env.PI_EMBODIED_NAV_PYTHON = saved;
	});
	process.env.PI_EMBODIED_NAV_PYTHON = py;
	for (const [flags, tail] of [
		[{ scene: "FloorPlan_Val2_3", seed: "4", target: " Mug ", "nav-max-steps": "200" }, ["--target", "Mug"]],
		[{ scene: "FloorPlan_Val2_3", seed: "4", task: "pointnav", "nav-max-steps": "200" }, []],
	] as const) {
		const s = stubPi(flags);
		navSim(s.pi);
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
			...["-m", "pi_embodied_services.robots.nav_sim.env_server"],
			...["--task", "task" in flags ? "pointnav" : "objectnav", "--scene", "FloorPlan_Val2_3"],
			...["--seed", "4", "--max-steps", "200"],
			...tail,
		]);
		assert.match(readFileSync(join(dir, "env"), "utf8").trimEnd(), /services$/);
	}
});

test("memory and exploration: reset restarts the episode, the cell is nav_<task>_<scene>_s<seed>", async (t) => {
	const env = await fakeNav();
	t.after(env.close);
	await checkSimExplore({
		load: navSim,
		values: { "env-url": env.url, task: "objectnav", scene: "FloorPlan_Train1_1", seed: "0" },
		tag: "nav_objectnav_FloorPlan_Train1_1_s0",
		resets: () => env.calls.filter((c) => c.method === "env.reset").length,
		observe: "view_env_state",
		distil: true,
	});
});

test("--code=true: run_code runs on the env server; its observation and the record become the result's", async (t) => {
	const env = await fakeNav({ near: true });
	t.after(env.close);
	const s = stubPi({ "env-url": env.url, code: "true", "code-api": "low" });
	navSim(s.pi);
	await s.emit("session_start");
	process.exitCode = undefined;
	assert.ok(s.active().includes("run_code"), String(s.active()));
	await s.emit("agent_start");
	const r = await s.run("run_code", { code: "move_ahead(0.5)\nstop_here()" });
	assert.equal(env.calls.find((c) => c.method === "code.run")!.kwargs.tier, "low");
	assert.equal(r.details.success, true);
	assert.equal(r.details.step, 3);
	assert.doesNotMatch(r.content[0].text, /distance_to_goal|1\.2345/);
	const again = await s.run("run_code", { code: "move_ahead()" });
	assert.match(again.content[0].text, /the episode is over/);
	assert.equal(env.calls.filter((c) => c.method === "code.run").length, 1);
	await s.run("finish", { status: "success", summary: "found" });
	await s.emit("agent_end", { messages: [] });
	const result = s.entries.find((e) => e.type === "robot_result")?.data;
	assert.deepEqual([result.success, result.env_steps, result.code, result.spl], [true, 3, "true", 0.8]);
	assert.ok(result.modules.includes("act/code") && result.modules.includes("env/ai2-thor"), String(result.modules));
});

test("a run that takes no action still records the episode's shortest path", async (t) => {
	const env = await fakeNav();
	t.after(env.close);
	const s = stubPi({ "env-url": env.url });
	navSim(s.pi);
	await s.emit("session_start");
	process.exitCode = undefined;
	await s.emit("agent_start");
	await s.run("finish", { status: "failure", summary: "nothing to do" });
	await s.emit("agent_end", { messages: [] });
	const result = s.entries.find((e) => e.type === "robot_result")?.data;
	assert.deepEqual(
		[result.success, result.env_steps, result.path_length, result.shortest_path_length],
		[false, 0, 0, 2],
	);
});
