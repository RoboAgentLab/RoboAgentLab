import assert from "node:assert/strict";
import { chmodSync, mkdtempSync, readFileSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { test } from "node:test";
import { loadRegistry } from "../src/infra/modules/index.ts";
import { cellOf } from "../src/infra/modules/run.ts";
import navSim, {
	cellTag,
	GRAPH_TOOL,
	MAP_TOOLS,
	PROJECT_TOOL,
	SCAN_TOOL,
	TASKS,
	TOOLS,
} from "../src/robots/nav_sim/index.ts";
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
 * but on the ending step's info, as the env server gives them. With `meta.scan` every observation carries the range
 * scan's summary, as the env server's does under --scan.
 */
async function fakeNav(o: { meta?: Record<string, unknown>; near?: boolean; endAt?: number } = {}) {
	let steps = 0;
	let stopped = false;
	const ended = () => (stopped ? "terminated" : o.endAt !== undefined && steps >= o.endAt ? "truncated" : null);
	const success = () => stopped && o.near === true;
	const mapped = () => o.meta?.map === true;
	const scanning = () => o.meta?.scan === true;
	/** The summary of a scan whose nearest return is 1.23456789 m ahead (env_server `scan` minus its beams). */
	const summary = () => ({
		sectors: [
			{ from_deg: -37.58908946, to_deg: 0, min_m: null },
			{ from_deg: 0, to_deg: 37.58908946, min_m: 1.23456789 },
		],
		nearest: { range_m: 1.23456789, angle_deg: 0.7 },
		ahead_m: 1.23456789,
		blind_m: 0,
		low_m: 0.66792893,
		status: "clear",
	});
	const metrics = () => ({
		success: success(),
		spl: success() ? 0.8 : 0,
		path_length: 0.25 * steps,
		shortest_path_length: 2,
		distance_to_goal: 1.2345678,
	});
	const packet = () => ({
		state: { pose: [0, 0.25 * steps, 0.012345678], horizon: [0], ...(scanning() ? { scan: summary() } : {}) },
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
		if (c.method === "code.api")
			return codeApiReply(
				"nav_sim",
				c.kwargs.tier as string | undefined,
				(cap) =>
					(cap === "nav_map" && mapped()) ||
					(cap === "scene_graph" && o.meta?.scene_graph === true) ||
					(cap === "lidar" && scanning()) ||
					(cap === "back_project" && o.meta?.back_project === true),
			);
		if (c.method === "env.back_project")
			return { pixel: [c.kwargs.row, c.kwargs.col], right: 0.5, ahead: 2.123456789, height: 0.4, distance_m: 2.18 };
		if (c.method === "env.scan") {
			const beams = Number(c.kwargs.beams ?? 2);
			return {
				angles_deg: Array.from({ length: beams }, (_, i) => -37.58908946 + (i + 0.5) * (75.17817892 / beams)),
				ranges_m: Array.from({ length: beams }, (_, i) => (i ? 1.23456789 : null)),
				fov_deg: 75.17817892,
				max_range_m: 5,
				band_m: [0.15, 1.5],
				// As the env server's: a RoboTHOR scene's LoCoBot leaves out its own base, iTHOR's agent nothing.
				body: String(o.meta?.scene ?? META.scene).startsWith("FloorPlan_") ? { radius_m: 0.25, top_m: 0.3 } : null,
				source: "depth",
				step: steps,
				...summary(),
			};
		}
		if (c.method === "env.scene_graph") {
			const objects = [
				{
					name: "Sofa_1",
					type: "Sofa",
					right: 1.123456789,
					ahead: 2,
					height: 0.4,
					first_seen: 0,
					last_seen: steps,
					in_view: true,
				},
				{
					name: "Television_1",
					type: "Television",
					right: -1,
					ahead: 3.5,
					height: 1.1,
					first_seen: 2,
					last_seen: 2,
					in_view: false,
				},
			];
			const types = c.kwargs.types as string[] | undefined;
			return {
				objects: types ? objects.filter((x) => types.includes(x.type)) : objects,
				relations: [],
				types: { Sofa: 1, Television: 1 },
				step: steps,
			};
		}
		if (c.method === "env.nav_map")
			return {
				cell_m: 0.25,
				free_cells: 40,
				occupied_cells: 12,
				extent: { right: [-1, 2.123456789], ahead: [0, 3] },
				agent: { right: 0, ahead: 0.25 * steps, heading: 0 },
				frontiers: [{ right: 1.5, ahead: 2, cells: 6 }],
				frames: steps + 1,
				image: rgb(8, 12),
			};
		if (c.method === "env.go_to") {
			steps += 7;
			return [
				packet(),
				[0],
				false,
				false,
				{
					executed: 7,
					arrived: c.kwargs.right !== 9,
					at: { right: 1.5, ahead: 2 },
					goal: { right: 1.5, ahead: 2 },
					plans: 2,
					info: { distance_to_goal: 1.2345678 },
					...(c.kwargs.right === 9 ? { stopped: "no_path" } : ended() ? { stopped: ended() } : {}),
				},
			];
		}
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
	for (const name of [
		"task",
		"scene",
		"target",
		"seed",
		"nav-max-steps",
		"nav-map",
		"nav-scene-graph",
		"nav-scan",
		"nav-back-project",
		"env-url",
	])
		assert.ok(name in s.flags, name);
	assert.equal(s.flags["nav-map"], false, "the map is off by default");
	assert.equal(s.flags["nav-scene-graph"], false, "the scene graph is off by default");
	assert.equal(s.flags["nav-scan"], false, "the range scan is off by default");
	assert.equal(s.flags["nav-back-project"], false, "back_project is off by default");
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

test("--nav-map: view_map shows the floor map, go_to walks it; a run without the flag has neither", async (t) => {
	const env = await fakeNav({ meta: { map: true } });
	t.after(env.close);
	const s = stubPi({ "env-url": env.url, "nav-map": true });
	navSim(s.pi);
	await s.emit("session_start");
	process.exitCode = undefined;
	const tools = s.active().filter((n) => [...TOOLS, ...MAP_TOOLS].includes(n as never));
	assert.deepEqual(tools, [
		"view_env_state",
		"move_ahead",
		"turn",
		"tilt_camera",
		"stop_here",
		"view_map",
		"go_to",
		"finish",
	]);
	const prompt = (await s.emit("before_agent_start", { systemPrompt: "base" })).systemPrompt as string;
	assert.match(prompt, /`view_map` shows it from above/);
	assert.match(prompt, /`go_to` walks to a point of the map/);
	assert.match(prompt, /`go_to` a frontier you have not tried/);
	assert.doesNotMatch(prompt, /\[\/?tool:/);
	await s.emit("agent_start");

	const map = await s.run("view_map", {});
	assert.deepEqual(
		map.content.map((c: { type: string }) => c.type),
		["text", "image"],
	);
	assert.deepEqual(map.details.images, ["map 12x8"]);
	assert.deepEqual(map.details.map.frontiers, [{ right: 1.5, ahead: 2, cells: 6 }]);
	assert.deepEqual(map.details.map.extent.right, [-1, 2.1235], "numbers are rounded for the planner");
	assert.equal("image" in map.details.map, false);
	assert.deepEqual(env.calls.find((c) => c.method === "env.nav_map")!.kwargs, {});
	await assert.rejects(s.run("view_map", { pixels: 4 }), /pixels/);

	const went = await s.run("go_to", { right: 1.5, ahead: 2, max_actions: 30 });
	assert.deepEqual(env.calls.find((c) => c.method === "env.go_to")!.kwargs, { right: 1.5, ahead: 2, max_actions: 30 });
	assert.deepEqual(went.details.result, {
		executed: 7,
		arrived: true,
		at: { right: 1.5, ahead: 2 },
		goal: { right: 1.5, ahead: 2 },
		plans: 2,
	});
	assert.equal(went.details.step, 7);
	assert.doesNotMatch(went.content[0].text, /distance_to_goal|1\.2345/, "the call's info is never shown");
	const none = await s.run("go_to", { right: 9, ahead: 0 });
	assert.deepEqual([none.details.result.arrived, none.details.result.stopped], [false, "no_path"]);
	await assert.rejects(s.run("go_to", { right: 1, ahead: 1, speed: 2 }), /speed/);
	assert.equal(env.calls.filter((c) => c.method === "env.go_to").length, 2);

	// After the end go_to refuses; the map, which moves nothing, is still there.
	await s.run("stop_here", {});
	const late = await s.run("go_to", { right: 0, ahead: 0 });
	assert.match(late.details.result.error, /the episode is over/);
	assert.equal(env.calls.filter((c) => c.method === "env.go_to").length, 2);
	assert.ok((await s.run("view_map", {})).details.map);
	await s.run("finish", { status: "failure", summary: "not found" });
	await s.emit("agent_end", { messages: [] });
	const result = s.entries.find((e) => e.type === "robot_result")?.data;
	assert.equal(result.nav_map, true);
	for (const mod of ["obs/map", "mem/map", "exec/nav", "act/nav"])
		assert.ok(result.modules.includes(mod), `${mod}: ${result.modules}`);

	// Without the flag: no map tools, no map modules, no map lines in the prompt.
	const plainEnv = await fakeNav();
	t.after(plainEnv.close);
	const plain = stubPi({ "env-url": plainEnv.url });
	navSim(plain.pi);
	await plain.emit("session_start");
	process.exitCode = undefined;
	assert.deepEqual(
		plain.active().filter((n) => (MAP_TOOLS as readonly string[]).includes(n)),
		[],
	);
	const plainPrompt = (await plain.emit("before_agent_start", { systemPrompt: "base" })).systemPrompt as string;
	assert.doesNotMatch(plainPrompt, /view_map|go_to|frontier/);
	await plain.emit("agent_start");
	await plain.run("finish", { status: "failure", summary: "none" });
	await plain.emit("agent_end", { messages: [] });
	const plainResult = plain.entries.find((e) => e.type === "robot_result")?.data;
	assert.equal(plainResult.nav_map, false);
	for (const mod of ["obs/map", "mem/map", "exec/nav"]) assert.equal(plainResult.modules.includes(mod), false, mod);
});

test("--nav-map and the env server must agree; the server is started with --map", async (t) => {
	for (const [meta, flags, why] of [
		[{}, { "nav-map": true }, /runs without a map \(--nav-map asks for one\)/],
		[{ map: true }, {}, /runs with its map, not what the flags ask for/],
	] as const) {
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
		assert.deepEqual(s.active(), []);
		assert.ok(
			lines.some((l) => why.test(l)),
			lines.join(" | "),
		);
		process.exitCode = undefined;
	}
	const dir = mkdtempSync(join(tmpdir(), "nav-map-py-"));
	t.after(() => rmSync(dir, { recursive: true, force: true }));
	const py = join(dir, "python");
	writeFileSync(py, `#!/usr/bin/env bash\nprintf '%s\\n' "$@" > "${dir}/argv"\nexit 3\n`);
	chmodSync(py, 0o755);
	const saved = process.env.PI_EMBODIED_NAV_PYTHON;
	t.after(() => {
		if (saved === undefined) delete process.env.PI_EMBODIED_NAV_PYTHON;
		else process.env.PI_EMBODIED_NAV_PYTHON = saved;
	});
	process.env.PI_EMBODIED_NAV_PYTHON = py;
	for (const [flags, has] of [
		[{ "nav-map": true }, true],
		[{}, false],
	] as const) {
		const s = stubPi(flags);
		navSim(s.pi);
		const log = console.error;
		console.error = () => {};
		try {
			await s.emit("session_start");
		} finally {
			console.error = log;
		}
		process.exitCode = undefined;
		const argv = readFileSync(join(dir, "argv"), "utf8").trimEnd().split("\n");
		assert.equal(argv.slice(0, argv.indexOf("--transport")).includes("--map"), has);
	}
});

test("--nav-map in code mode: a program reads the map's numbers and walks with go_to", async (t) => {
	const env = await fakeNav({ meta: { map: true } });
	t.after(env.close);
	const s = stubPi({ "env-url": env.url, code: "true", "code-api": "low", "nav-map": true });
	navSim(s.pi);
	await s.emit("session_start");
	process.exitCode = undefined;
	const prompt = (await s.emit("before_agent_start", { systemPrompt: "base" })).systemPrompt as string;
	assert.match(prompt, /view_map\(\)/);
	assert.match(prompt, /go_to\(/);
	const off = await fakeNav();
	t.after(off.close);
	const plain = stubPi({ "env-url": off.url, code: "true", "code-api": "low" });
	navSim(plain.pi);
	await plain.emit("session_start");
	process.exitCode = undefined;
	const plainPrompt = (await plain.emit("before_agent_start", { systemPrompt: "base" })).systemPrompt as string;
	assert.doesNotMatch(plainPrompt, /view_map|go_to|view_scene_graph/);
	// The runs record the modules of the primitives their programs may call, though none of them is an active tool.
	const navModules = async (run: typeof s) => {
		await run.emit("agent_start");
		await run.run("finish", { status: "failure", summary: "not found" });
		await run.emit("agent_end", { messages: [] });
		const result = run.entries.find((e) => e.type === "robot_result")?.data;
		return ["obs/map", "mem/map", "exec/nav", "act/nav"].filter((m) => result.modules.includes(m));
	};
	assert.deepEqual(
		[await navModules(s), await navModules(plain)],
		[["obs/map", "mem/map", "exec/nav", "act/nav"], ["act/nav"]],
	);
});

test("--nav-scene-graph: view_scene_graph lists what the camera has shown; a run without the flag has no such tool", async (t) => {
	const env = await fakeNav({ meta: { scene_graph: true } });
	t.after(env.close);
	const s = stubPi({ "env-url": env.url, "nav-scene-graph": true });
	navSim(s.pi);
	await s.emit("session_start");
	process.exitCode = undefined;
	const mine = [...TOOLS, ...MAP_TOOLS, GRAPH_TOOL] as readonly string[];
	assert.deepEqual(
		s.active().filter((n) => mine.includes(n)),
		["view_env_state", "move_ahead", "turn", "tilt_camera", "stop_here", "view_scene_graph", "finish"],
	);
	const prompt = (await s.emit("before_agent_start", { systemPrompt: "base" })).systemPrompt as string;
	assert.match(prompt, /`view_scene_graph` gives each one's type/);
	assert.match(prompt, /A listed target is not yet a success/);
	assert.doesNotMatch(prompt, /view_map|go_to|\[\/?tool:/);
	await s.emit("agent_start");

	const all = await s.run("view_scene_graph", {});
	assert.deepEqual(env.calls.find((c) => c.method === "env.scene_graph")!.kwargs, {});
	assert.deepEqual(
		all.content.map((c: { type: string }) => c.type),
		["text"],
	);
	const graph = all.details.scene_graph;
	assert.deepEqual(
		graph.objects.map((x: { name: string }) => x.name),
		["Sofa_1", "Television_1"],
	);
	assert.equal(graph.objects[0].right, 1.1235, "numbers are rounded for the planner");
	assert.deepEqual(graph.types, { Sofa: 1, Television: 1 });
	assert.deepEqual(JSON.parse(all.content[0].text), all.details);
	const some = await s.run("view_scene_graph", { types: ["Television"] });
	assert.deepEqual(env.calls.filter((c) => c.method === "env.scene_graph")[1].kwargs, { types: ["Television"] });
	assert.deepEqual(
		some.details.scene_graph.objects.map((x: { name: string }) => x.name),
		["Television_1"],
	);
	await assert.rejects(s.run("view_scene_graph", { names: ["Sofa_1"] }), /names/);

	// It moves nothing: no step is counted, and it is there after the episode's end.
	assert.equal((await s.run("view_env_state", {})).details.step, 0);
	await s.run("stop_here", {});
	assert.ok((await s.run("view_scene_graph", {})).details.scene_graph);
	await s.run("finish", { status: "failure", summary: "not found" });
	await s.emit("agent_end", { messages: [] });
	const result = s.entries.find((e) => e.type === "robot_result")?.data;
	assert.deepEqual([result.nav_scene_graph, result.nav_map], [true, false]);
	// The graph is the simulator's segmentation of what was seen, not perception: simulator truth, an O3 run.
	assert.ok(result.modules.includes("obs/gt_scene_graph"), String(result.modules));
	assert.equal(result.modules.includes("obs/scene_graph"), false);
	assert.equal(result.modules.includes("obs/map"), false);
	// The graph is kept across steps, so the run keeps a map too, without --nav-map.
	assert.ok(result.modules.includes("mem/map"), String(result.modules));
	assert.equal(cellOf(result.modules, loadRegistry()).o, "O3");
	// The registry keeps the two apart: ground truth on nav_sim, and the graph from perception of --spatial.
	const state = (id: string) => loadRegistry().find((m) => m.id === id)?.state;
	assert.deepEqual([state("obs/gt_scene_graph"), state("obs/scene_graph")], ["partial", "partial"]);

	// Without the flag: no tool, no module, no line in the prompt.
	const plainEnv = await fakeNav();
	t.after(plainEnv.close);
	const plain = stubPi({ "env-url": plainEnv.url });
	navSim(plain.pi);
	await plain.emit("session_start");
	process.exitCode = undefined;
	assert.equal(plain.active().includes(GRAPH_TOOL), false);
	const plainPrompt = (await plain.emit("before_agent_start", { systemPrompt: "base" })).systemPrompt as string;
	assert.doesNotMatch(plainPrompt, /scene_graph|camera has shown/);
	await plain.emit("agent_start");
	await plain.run("finish", { status: "failure", summary: "none" });
	await plain.emit("agent_end", { messages: [] });
	const plainResult = plain.entries.find((e) => e.type === "robot_result")?.data;
	assert.equal(plainResult.nav_scene_graph, false);
	for (const mod of ["obs/gt_scene_graph", "obs/scene_graph", "mem/map"])
		assert.equal(plainResult.modules.includes(mod), false, mod);
	assert.equal(cellOf(plainResult.modules, loadRegistry()).o, "O1");

	// With the map too: both sets of tools, the map's first.
	const bothEnv = await fakeNav({ meta: { scene_graph: true, map: true } });
	t.after(bothEnv.close);
	const both = stubPi({ "env-url": bothEnv.url, "nav-scene-graph": true, "nav-map": true });
	navSim(both.pi);
	await both.emit("session_start");
	process.exitCode = undefined;
	assert.deepEqual(
		both
			.active()
			.filter((n) => mine.includes(n))
			.slice(-4),
		["view_map", "go_to", "view_scene_graph", "finish"],
	);
});

test("--nav-scene-graph and the env server must agree; the server is started with --scene-graph; code mode", async (t) => {
	for (const [meta, flags, why] of [
		[{}, { "nav-scene-graph": true }, /runs without a scene graph \(--nav-scene-graph asks for one\)/],
		[{ scene_graph: true }, {}, /runs with its scene graph, not what the flags ask for/],
	] as const) {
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
		assert.deepEqual(s.active(), []);
		assert.ok(
			lines.some((l) => why.test(l)),
			lines.join(" | "),
		);
		process.exitCode = undefined;
	}
	const dir = mkdtempSync(join(tmpdir(), "nav-graph-py-"));
	t.after(() => rmSync(dir, { recursive: true, force: true }));
	const py = join(dir, "python");
	writeFileSync(py, `#!/usr/bin/env bash\nprintf '%s\\n' "$@" > "${dir}/argv"\nexit 3\n`);
	chmodSync(py, 0o755);
	const saved = process.env.PI_EMBODIED_NAV_PYTHON;
	t.after(() => {
		if (saved === undefined) delete process.env.PI_EMBODIED_NAV_PYTHON;
		else process.env.PI_EMBODIED_NAV_PYTHON = saved;
	});
	process.env.PI_EMBODIED_NAV_PYTHON = py;
	for (const [flags, has] of [
		[{ "nav-scene-graph": true }, true],
		[{ "nav-map": true }, false],
	] as const) {
		const s = stubPi(flags);
		navSim(s.pi);
		const log = console.error;
		console.error = () => {};
		try {
			await s.emit("session_start");
		} finally {
			console.error = log;
		}
		process.exitCode = undefined;
		const argv = readFileSync(join(dir, "argv"), "utf8").trimEnd().split("\n");
		assert.equal(argv.slice(0, argv.indexOf("--transport")).includes("--scene-graph"), has);
	}
	delete process.env.PI_EMBODIED_NAV_PYTHON;

	const env = await fakeNav({ meta: { scene_graph: true } });
	t.after(env.close);
	const code = stubPi({ "env-url": env.url, code: "true", "code-api": "low", "nav-scene-graph": true });
	navSim(code.pi);
	await code.emit("session_start");
	process.exitCode = undefined;
	const prompt = (await code.emit("before_agent_start", { systemPrompt: "base" })).systemPrompt as string;
	assert.match(prompt, /view_scene_graph\(/);
	assert.doesNotMatch(prompt, /view_map\(/);
	// The graph gives each seen object's position from the simulator, so the prompt does not claim that no object
	// coordinates are given; a code run without the graph keeps that rule.
	assert.doesNotMatch(prompt, /perception-isolated/);
	const plainEnv = await fakeNav();
	t.after(plainEnv.close);
	const plain = stubPi({ "env-url": plainEnv.url, code: "true", "code-api": "low" });
	navSim(plain.pi);
	await plain.emit("session_start");
	process.exitCode = undefined;
	const plainPrompt = (await plain.emit("before_agent_start", { systemPrompt: "base" })).systemPrompt as string;
	assert.match(plainPrompt, /perception-isolated: object coordinates are never given/);
	// A pure code run records the graph its programs may call, though view_scene_graph is no active tool: an O3 run.
	await code.emit("agent_start");
	await code.run("finish", { status: "failure", summary: "not found" });
	await code.emit("agent_end", { messages: [] });
	const result = code.entries.find((e) => e.type === "robot_result")?.data;
	assert.deepEqual(code.active().includes("view_scene_graph"), false);
	assert.ok(
		result.modules.includes("obs/gt_scene_graph") && result.modules.includes("mem/map"),
		String(result.modules),
	);
	assert.equal(cellOf(result.modules, loadRegistry()).o, "O3");
});

test("a CaP-X tier without ground truth refuses the scene graph its programs could call; without the graph it starts", async (t) => {
	// No M tier runs on nav_sim (M1 to M3 need high-tier primitives, M4 the VDM), so an M tier beside such a
	// primitive, which starts and records it among its modules, is ./tiers.test.ts's toytruth robot.
	/** The robot under `flags`, its server keeping a graph when they ask for one; the start's refusal, if it refused. */
	const start = async (flags: Record<string, unknown>) => {
		const env = await fakeNav({ meta: { scene_graph: flags["nav-scene-graph"] === true } });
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
		process.exitCode = undefined;
		const refused = lines.find((l) => l.startsWith("[nav_sim] unavailable: "));
		return { s, refused: refused?.slice("[nav_sim] unavailable: ".length) };
	};
	for (const [choice, flag] of [
		[{ tier: "S3" }, "--tier S3"],
		[{ preset: "capx-S3" }, "--preset capx-S3"],
		[{ tier: "S4" }, "--tier S4"],
	] as const) {
		const { s, refused } = await start({ ...choice, "nav-scene-graph": true });
		assert.equal(
			refused,
			`${flag} runs without the simulator's ground truth, but its programs may call view_scene_graph, which gives them obs/gt_scene_graph (simulator truth)`,
		);
		assert.deepEqual(s.active(), []);
		// The run records the refused start, not the tier.
		const log = console.error;
		console.error = () => {};
		try {
			await s.emit("session_shutdown");
		} finally {
			console.error = log;
		}
		const r = s.entries.find((e) => e.type === "robot_result")?.data;
		assert.deepEqual([r.env_error, r.error, r.tier, r.preset], [true, refused, undefined, undefined]);
	}
	// Without the graph it is CaP-X's S3 on nav_sim: it starts, and its prompt keeps the perception-isolation rule.
	const { s, refused } = await start({ tier: "S3" });
	assert.equal(refused, undefined);
	assert.ok(s.active().includes("run_code"), String(s.active()));
	const prompt = (await s.emit("before_agent_start", { systemPrompt: "base" })).systemPrompt as string;
	assert.match(prompt, /perception-isolated: object coordinates are never given/);
	await s.emit("agent_start");
	await s.run("finish", { status: "failure", summary: "not found" });
	await s.emit("agent_end", { messages: [] });
	const result = s.entries.find((e) => e.type === "robot_result")?.data;
	assert.equal(result.tier, "S3");
	assert.deepEqual(result.axes, { turns: "single", feedback: "none", api: "low", privileged: false });
	assert.equal(result.modules.includes("obs/gt_scene_graph"), false, String(result.modules));
});

test("--nav-scene-graph at the raw tier: no primitive of the tier gives the graph, so the prompt keeps the isolation rule", async (t) => {
	const env = await fakeNav({ meta: { scene_graph: true } });
	t.after(env.close);
	const s = stubPi({ "env-url": env.url, code: "true", "code-api": "raw", "nav-scene-graph": true });
	navSim(s.pi);
	await s.emit("session_start");
	process.exitCode = undefined;
	// The raw tier is step and chunk_step; view_scene_graph is in the manifest's low tier, which the programs never reach.
	const prompt = (await s.emit("before_agent_start", { systemPrompt: "base" })).systemPrompt as string;
	assert.match(prompt, /def step\(/);
	assert.doesNotMatch(prompt, /view_scene_graph/);
	assert.match(prompt, /perception-isolated: object coordinates are never given/);
	await s.emit("agent_start");
	await s.run("finish", { status: "failure", summary: "not found" });
	await s.emit("agent_end", { messages: [] });
	const result = s.entries.find((e) => e.type === "robot_result")?.data;
	assert.equal(result.code_api, "raw");
	for (const mod of ["obs/gt_scene_graph", "mem/map"]) assert.equal(result.modules.includes(mod), false, mod);
});

test("--nav-scan: view_scan reads the range scan of the current frame, every observation its summary; a run without the flag has neither", async (t) => {
	const env = await fakeNav({ meta: { scan: true } });
	t.after(env.close);
	const s = stubPi({ "env-url": env.url, "nav-scan": true });
	navSim(s.pi);
	await s.emit("session_start");
	process.exitCode = undefined;
	const mine = [...TOOLS, ...MAP_TOOLS, GRAPH_TOOL, SCAN_TOOL] as readonly string[];
	assert.deepEqual(
		s.active().filter((n) => mine.includes(n)),
		["view_env_state", "move_ahead", "turn", "tilt_camera", "stop_here", "view_scan", "finish"],
	);
	const prompt = (await s.emit("before_agent_start", { systemPrompt: "base" })).systemPrompt as string;
	assert.match(prompt, /`state\.scan` sums up a range scan read from the depth frame, over the camera's view only/);
	// The way ahead is the robot's path, not the beam straight ahead, and each status says what a move would meet.
	assert.match(
		prompt,
		/`ahead_m` how far ahead the nearest thing in your path is \(within 0\.2 m to either side of where you face, measured along your heading/,
	);
	assert.match(prompt, /`blind_m` how far ahead the camera sees nothing 0\.15 to 1\.5 m above the floor/);
	assert.match(prompt, /`low_m` the lowest height above the floor it sees 0\.35 m ahead/);
	assert.match(
		prompt,
		/`status`: unknown while `blind_m` is null or beyond 0\.35 m \(the camera does not see what a move would meet\), else blocked when `ahead_m` is within 0\.35 m \(a move ahead would be blocked\), slow within 0\.5 m \(it may be\), clear otherwise \(nothing seen in your path\)/,
	);
	assert.match(prompt, /`view_scan` gives every beam's range/);
	assert.match(
		prompt,
		/its `ahead_m` and `status` are read from the depth points, not the beams, so they are the same whatever `beams` you ask for/,
	);
	// What clear leaves out: what is under the camera's view, which tilting it down lowers, and the path's near sides.
	assert.match(
		prompt,
		/Clear means nothing seen, not nothing there: something lower than `low_m` within 0\.35 m ahead is not in the scan \(tilting the camera down lowers `low_m`\)/,
	);
	assert.match(
		prompt,
		/the sides of your path are out of view nearer than about 0\.26 m on the LoCoBot \(0\.15 m on iTHOR's agent\)/,
	);
	assert.doesNotMatch(prompt, /view_map|view_scene_graph|\[\/?(tool:|nav-scan\])/);
	await s.emit("agent_start");

	// Every observation carries the summary, rounded like the rest.
	const v = await s.run("view_env_state", {});
	assert.deepEqual(v.details.observation.state.scan.nearest, { range_m: 1.2346, angle_deg: 0.7 });
	assert.deepEqual(
		[v.details.observation.state.scan.low_m, v.details.observation.state.scan.status],
		[0.66793, "clear"],
	);
	const scan = await s.run("view_scan", {});
	assert.deepEqual(env.calls.find((c) => c.method === "env.scan")!.kwargs, {});
	assert.deepEqual(
		scan.content.map((c: { type: string }) => c.type),
		["text"],
	);
	assert.deepEqual(scan.details.scan.ranges_m, [null, 1.2346], "numbers are rounded for the planner");
	assert.deepEqual([scan.details.scan.fov_deg, scan.details.scan.status], [75.178, "clear"]);
	assert.deepEqual(JSON.parse(scan.content[0].text), scan.details);
	// What the ranges left out as the LoCoBot's own reaches the planner; the observations' summary does not repeat it.
	assert.deepEqual(scan.details.scan.body, { radius_m: 0.25, top_m: 0.3 });
	assert.equal("body" in v.details.observation.state.scan, false);
	const fine = await s.run("view_scan", { beams: 9, sectors: 3 });
	assert.deepEqual(env.calls.filter((c) => c.method === "env.scan")[1].kwargs, { beams: 9, sectors: 3 });
	assert.equal(fine.details.scan.ranges_m.length, 9);
	await assert.rejects(s.run("view_scan", { fov: 360 }), /fov/);

	// It moves nothing: no step is counted, and it is there after the episode's end.
	assert.equal((await s.run("view_env_state", {})).details.step, 0);
	await s.run("stop_here", {});
	assert.ok((await s.run("view_scan", {})).details.scan);
	await s.run("finish", { status: "failure", summary: "not found" });
	await s.emit("agent_end", { messages: [] });
	const result = s.entries.find((e) => e.type === "robot_result")?.data;
	assert.deepEqual([result.nav_scan, result.nav_map, result.nav_scene_graph], [true, false, false]);
	// The scan is read from the camera's own depth, a sensor the robot has: an O1 run.
	assert.ok(result.modules.includes("obs/lidar:depth_scan"), String(result.modules));
	assert.equal(
		result.modules.includes("obs/lidar"),
		false,
		"the implementation named makes the bare module redundant",
	);
	assert.equal(cellOf(result.modules, loadRegistry()).o, "O1");
	const lidar = loadRegistry().find((m) => m.id === "obs/lidar");
	assert.deepEqual([lidar?.state, lidar?.tier], ["partial", "O1"]);

	// Without the flag: no tool, no module, no line in the prompt.
	const plainEnv = await fakeNav();
	t.after(plainEnv.close);
	const plain = stubPi({ "env-url": plainEnv.url });
	navSim(plain.pi);
	await plain.emit("session_start");
	process.exitCode = undefined;
	assert.equal(plain.active().includes(SCAN_TOOL), false);
	const plainPrompt = (await plain.emit("before_agent_start", { systemPrompt: "base" })).systemPrompt as string;
	assert.doesNotMatch(plainPrompt, /scan/);
	await plain.emit("agent_start");
	assert.equal("scan" in (await plain.run("view_env_state", {})).details.observation.state, false);
	await plain.run("finish", { status: "failure", summary: "none" });
	await plain.emit("agent_end", { messages: [] });
	const plainResult = plain.entries.find((e) => e.type === "robot_result")?.data;
	assert.equal(plainResult.nav_scan, false);
	assert.equal(
		plainResult.modules.some((m: string) => m.startsWith("obs/lidar")),
		false,
		String(plainResult.modules),
	);

	// With the map and the graph: every set of tools, the scan's last before finish.
	const allEnv = await fakeNav({ meta: { scene_graph: true, map: true, scan: true } });
	t.after(allEnv.close);
	const all = stubPi({ "env-url": allEnv.url, "nav-scene-graph": true, "nav-map": true, "nav-scan": true });
	navSim(all.pi);
	await all.emit("session_start");
	process.exitCode = undefined;
	assert.deepEqual(
		all
			.active()
			.filter((n) => mine.includes(n))
			.slice(-5),
		["view_map", "go_to", "view_scene_graph", "view_scan", "finish"],
	);

	// iTHOR's agent never sees itself: its scan says it left nothing out.
	const ithorEnv = await fakeNav({ meta: { scan: true, scene: "FloorPlan1" } });
	t.after(ithorEnv.close);
	const ithor = stubPi({ "env-url": ithorEnv.url, scene: "FloorPlan1", "nav-scan": true });
	navSim(ithor.pi);
	await ithor.emit("session_start");
	process.exitCode = undefined;
	await ithor.emit("agent_start");
	const bare = await ithor.run("view_scan", {});
	assert.ok("body" in bare.details.scan && bare.details.scan.body === null, JSON.stringify(bare.details.scan));
});

test("--nav-scan and the env server must agree; the server is started with --scan; a code run records the scan too", async (t) => {
	for (const [meta, flags, why] of [
		[{}, { "nav-scan": true }, /runs without a range scan \(--nav-scan asks for one\)/],
		[{ scan: true }, {}, /runs with its range scan, not what the flags ask for/],
	] as const) {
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
		assert.deepEqual(s.active(), []);
		assert.ok(
			lines.some((l) => why.test(l)),
			lines.join(" | "),
		);
		assert.equal(env.calls.filter((c) => c.method === "env.reset").length, 0, "nothing was reset");
		process.exitCode = undefined;
	}
	const dir = mkdtempSync(join(tmpdir(), "nav-scan-py-"));
	t.after(() => rmSync(dir, { recursive: true, force: true }));
	const py = join(dir, "python");
	writeFileSync(py, `#!/usr/bin/env bash\nprintf '%s\\n' "$@" > "${dir}/argv"\nexit 3\n`);
	chmodSync(py, 0o755);
	const saved = process.env.PI_EMBODIED_NAV_PYTHON;
	t.after(() => {
		if (saved === undefined) delete process.env.PI_EMBODIED_NAV_PYTHON;
		else process.env.PI_EMBODIED_NAV_PYTHON = saved;
	});
	process.env.PI_EMBODIED_NAV_PYTHON = py;
	for (const [flags, has] of [
		[{ "nav-scan": true }, true],
		[{ "nav-map": true }, false],
	] as const) {
		const s = stubPi(flags);
		navSim(s.pi);
		const log = console.error;
		console.error = () => {};
		try {
			await s.emit("session_start");
		} finally {
			console.error = log;
		}
		process.exitCode = undefined;
		const argv = readFileSync(join(dir, "argv"), "utf8").trimEnd().split("\n");
		assert.equal(argv.slice(0, argv.indexOf("--transport")).includes("--scan"), has);
	}
	delete process.env.PI_EMBODIED_NAV_PYTHON;

	const env = await fakeNav({ meta: { scan: true } });
	t.after(env.close);
	const code = stubPi({ "env-url": env.url, code: "true", "code-api": "low", "nav-scan": true });
	navSim(code.pi);
	await code.emit("session_start");
	process.exitCode = undefined;
	const prompt = (await code.emit("before_agent_start", { systemPrompt: "base" })).systemPrompt as string;
	assert.match(prompt, /view_scan\(/);
	assert.doesNotMatch(prompt, /view_map\(|view_scene_graph\(/);
	// Ranges from the camera's depth name no object: the isolation rule stays.
	assert.match(prompt, /perception-isolated: object coordinates are never given/);
	const plainEnv = await fakeNav();
	t.after(plainEnv.close);
	const plain = stubPi({ "env-url": plainEnv.url, code: "true", "code-api": "low" });
	navSim(plain.pi);
	await plain.emit("session_start");
	process.exitCode = undefined;
	const plainPrompt = (await plain.emit("before_agent_start", { systemPrompt: "base" })).systemPrompt as string;
	assert.doesNotMatch(plainPrompt, /view_scan/);
	// A pure code run records the scan its programs may call, though view_scan is no active tool; still O1.
	const lidar = async (run: typeof code) => {
		await run.emit("agent_start");
		await run.run("finish", { status: "failure", summary: "not found" });
		await run.emit("agent_end", { messages: [] });
		const result = run.entries.find((e) => e.type === "robot_result")?.data;
		return [
			result.modules.filter((m: string) => m.startsWith("obs/lidar")),
			cellOf(result.modules, loadRegistry()).o,
		];
	};
	assert.equal(code.active().includes(SCAN_TOOL), false);
	assert.deepEqual(
		[await lidar(code), await lidar(plain)],
		[
			[["obs/lidar:depth_scan"], "O1"],
			[[], "O1"],
		],
	);
	// No simulator truth either: CaP-X's S3 (no ground truth) starts with it and lists it.
	const s3Env = await fakeNav({ meta: { scan: true } });
	t.after(s3Env.close);
	const s3 = stubPi({ "env-url": s3Env.url, tier: "S3", "nav-scan": true });
	navSim(s3.pi);
	await s3.emit("session_start");
	assert.equal(process.exitCode, undefined);
	assert.ok(s3.active().includes("run_code"), String(s3.active()));
	assert.deepEqual(await lidar(s3), [["obs/lidar:depth_scan"], "O1"]);
});

test("--nav-scan: a run whose tools or code tier leave out view_scan still records the scan its observations carry", async (t) => {
	/** The run's lidar modules and its O tier, after one step; the step's observation is the planner's. */
	const ended = async (run: ReturnType<typeof stubPi>, step: () => Promise<{ details: unknown }>) => {
		await run.emit("agent_start");
		const seen = JSON.stringify((await step()).details);
		await run.run("finish", { status: "failure", summary: "not found" });
		await run.emit("agent_end", { messages: [] });
		const result = run.entries.find((e) => e.type === "robot_result")?.data;
		return {
			seen: seen.includes('"scan":'),
			lidar: result.modules.filter((m: string) => m.startsWith("obs/lidar")),
			o: cellOf(result.modules, loadRegistry()).o,
			modules: result.modules as string[],
		};
	};
	const start = async (flags: Record<string, unknown>, scan: boolean) => {
		const env = await fakeNav({ meta: scan ? { scan: true } : {} });
		t.after(env.close);
		const run = stubPi({ "env-url": env.url, ...flags, ...(scan ? { "nav-scan": true } : {}) });
		navSim(run.pi);
		await run.emit("session_start");
		assert.equal(process.exitCode, undefined, JSON.stringify(flags));
		const prompt = (await run.emit("before_agent_start", { systemPrompt: "base" })).systemPrompt as string;
		return { run, prompt };
	};
	for (const scan of [true, false]) {
		// The raw tier is step and chunk_step: no view_scan, but every observation it returns carries state.scan.
		const raw = await start({ code: "true", "code-api": "raw" }, scan);
		assert.equal(raw.run.active().includes(SCAN_TOOL), false);
		assert.doesNotMatch(raw.prompt, /view_scan/);
		const r = await ended(raw.run, () => raw.run.run("run_code", { code: "step(0)" }));
		assert.deepEqual([r.seen, r.lidar, r.o], [scan, scan ? ["obs/lidar:depth_scan"] : [], "O1"], "raw tier");

		// A fixed skill list without view_scan: the tool is gone, the summary and its explanation are not.
		const only = await start({ "only-tools": "move_ahead,turn" }, scan);
		const mine = [...TOOLS, ...MAP_TOOLS, GRAPH_TOOL, SCAN_TOOL] as readonly string[];
		assert.deepEqual(
			only.run.active().filter((n) => mine.includes(n)),
			["move_ahead", "turn", "finish"],
		);
		assert.doesNotMatch(only.prompt, /view_scan|\[\/?(tool:|nav-scan\])/);
		if (scan) {
			assert.match(only.prompt, /`state\.scan` sums up a range scan read from the depth frame/);
			assert.match(only.prompt, /status`: unknown while `blind_m` is null or beyond 0\.35 m/);
			assert.match(only.prompt, /something lower than `low_m` within 0\.35 m ahead is not in the scan/);
		} else assert.doesNotMatch(only.prompt, /scan|blind_m|low_m/);
		const o = await ended(only.run, () => only.run.run("move_ahead", { distance: 0.25 }));
		assert.deepEqual([o.seen, o.lidar, o.o], [scan, scan ? ["obs/lidar:depth_scan"] : [], "O1"], "--only-tools");
		assert.ok(o.modules.includes("act/skills"), String(o.modules));
	}
});

test("--nav-back-project: back_project says where a pixel is; a run without the flag has neither tool nor paragraph", async (t) => {
	const start = async (metaOf: Record<string, unknown>, flags: Record<string, unknown>) => {
		const env = await fakeNav({ meta: metaOf });
		t.after(env.close);
		const s = stubPi({ "env-url": env.url, ...flags });
		navSim(s.pi);
		await s.emit("session_start");
		process.exitCode = undefined;
		const prompt = (await s.emit("before_agent_start", { systemPrompt: "base" })).systemPrompt as string;
		return { env, s, prompt };
	};
	const { env, s, prompt } = await start({ back_project: true }, { "nav-back-project": true });
	assert.deepEqual(
		s
			.active()
			.filter((n) =>
				([...TOOLS, ...MAP_TOOLS, GRAPH_TOOL, SCAN_TOOL, PROJECT_TOOL] as readonly string[]).includes(n),
			),
		[...TOOLS.slice(0, -1), PROJECT_TOOL, "finish"],
	);
	assert.match(prompt, /`back_project` says where a pixel of the current image is, from the depth/);
	assert.doesNotMatch(prompt, /`go_to`|\[\/?tool:/, "the walk to a point needs --nav-map");
	await s.emit("agent_start");
	const r = await s.run("back_project", { row: 120, col: 200 });
	assert.deepEqual(env.calls.find((c) => c.method === "env.back_project")!.kwargs, { row: 120, col: 200 });
	assert.deepEqual(r.details.back_project, {
		pixel: [120, 200],
		right: 0.5,
		ahead: 2.1235,
		height: 0.4,
		distance_m: 2.18,
	});
	await s.run("finish", { status: "failure", summary: "not found" });
	await s.emit("agent_end", { messages: [] });
	const result = s.entries.find((e) => e.type === "robot_result")?.data;
	assert.equal(result.nav_back_project, true);
	assert.ok(result.modules.includes("obs/back_project"));

	const both = await start({ back_project: true, map: true }, { "nav-back-project": true, "nav-map": true });
	assert.match(both.prompt, /`go_to` takes the same `right` and `ahead`/);
	const plain = await start({}, {});
	assert.equal(plain.s.active().includes(PROJECT_TOOL), false);
	assert.doesNotMatch(plain.prompt, /back_project/);
	// In code mode a program has it as a primitive.
	const code = await start({ back_project: true }, { "nav-back-project": true, code: "true", "code-api": "low" });
	assert.match(code.prompt, /back_project\(/);
	assert.equal(code.s.active().includes(PROJECT_TOOL), false);
});

test("--nav-back-project and the env server must agree; the server is started with --back-project", async (t) => {
	const failed = async (flags: Record<string, unknown>) => {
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
		process.exitCode = undefined;
		assert.deepEqual(s.active(), []);
		return lines.join(" | ");
	};
	for (const [metaOf, flags, why] of [
		[{}, { "nav-back-project": true }, /runs without back_project \(--nav-back-project asks for it\)/],
		[{ back_project: true }, {}, /runs with back_project, not what the flags ask for/],
	] as const) {
		const env = await fakeNav({ meta: metaOf });
		t.after(env.close);
		assert.match(await failed({ "env-url": env.url, ...flags }), why);
	}
	const dir = mkdtempSync(join(tmpdir(), "nav-project-py-"));
	t.after(() => rmSync(dir, { recursive: true, force: true }));
	const py = join(dir, "python");
	writeFileSync(py, `#!/usr/bin/env bash\nprintf '%s\\n' "$@" > "${dir}/argv"\nexit 3\n`);
	chmodSync(py, 0o755);
	const saved = process.env.PI_EMBODIED_NAV_PYTHON;
	t.after(() => {
		if (saved === undefined) delete process.env.PI_EMBODIED_NAV_PYTHON;
		else process.env.PI_EMBODIED_NAV_PYTHON = saved;
	});
	process.env.PI_EMBODIED_NAV_PYTHON = py;
	for (const [flags, has] of [
		[{ "nav-back-project": true }, true],
		[{ "nav-map": true }, false],
	] as const) {
		await failed(flags);
		assert.equal(readFileSync(join(dir, "argv"), "utf8").split("\n").includes("--back-project"), has);
	}
});
