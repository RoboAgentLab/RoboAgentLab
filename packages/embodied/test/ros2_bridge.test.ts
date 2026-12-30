import assert from "node:assert/strict";
import { spawnSync } from "node:child_process";
import { createHash } from "node:crypto";
import { chmodSync, mkdtempSync, readFileSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { test } from "node:test";
import { fileURLToPath } from "node:url";
import { buildReport } from "../src/infra/eval-report.ts";
import { loadRegistry } from "../src/infra/modules/index.ts";
import { cellOf } from "../src/infra/modules/run.ts";
import { NON_MOTION } from "../src/planner/closed-loop.ts";
import ros2Bridge, {
	CODE_MAX_MOVE_M,
	CODE_TIMEOUT_S,
	isProfilePath,
	LIMITS_MODES,
	ROSBRIDGE_URL,
	TOOLS,
} from "../src/robots/ros2_bridge/index.ts";
import { codeApiReply } from "./helpers/code-api.ts";
import { evalDir } from "./helpers/results.ts";
import { type Call, fakeEnv, stubPi } from "./sim-stub.ts";

const SCRIPTS = fileURLToPath(new URL("../src/scripts/", import.meta.url));
const PROFILE_FILE = "/srv/services/pi_embodied_services/robots/ros2_bridge/profiles/turtlesim.json";
const PROFILE_SHA = "a".repeat(64);

const META = {
	task: "reach_goal",
	profile: "turtlesim",
	profile_file: PROFILE_FILE,
	profile_sha256: PROFILE_SHA,
	rosbridge: ROSBRIDGE_URL,
	seed: 0,
	start: { x: 3, y: 3, heading_deg: 0 },
	goal: { x: 8, y: 3 },
	goal_given: false,
	tolerance: 0.3,
	max_steps: 40,
	instruction: "Drive the robot to the goal at x 8.00 m, y 3.00 m and stop there, within 0.3 m of it.",
	success_doc:
		"calling `stop_here` at most 0.3 m from the goal. `stop_here` ends the episode; the episode also ends after 40 moves and turns, as a failure",
	rate_hz: 20,
	workspace: { min: [0.5, 0.5], max: [10.5, 10.5] },
	speeds: { linear_mps: 0.5, angular_radps: 1 },
	topics: { cmd_vel: "/turtle1/cmd_vel", pose: "/turtle1/pose" },
	services: { reset: "/reset", teleport: "/turtle1/teleport_absolute" },
	real: false,
	limits: { mode: "refuse", file: PROFILE_FILE, sha256: PROFILE_SHA },
};

/**
 * A fake ROS 2 bridge env server: a turtle on a plane that moves exactly as asked. A speed above 1 m/s (or 1.5 rad/s)
 * is refused and counted, or under the clamp mode runs at the cap and is named in the reply, as the server's limits do;
 * `stop_here` ends the episode, judged on the pose; with `endAt` the episode is truncated at that step. `hold` keeps
 * env.move_ahead's reply back until it settles (a call interrupted mid-flight).
 */
async function fakeRos(o: { meta?: Record<string, unknown>; endAt?: number; hold?: Promise<void> } = {}) {
	const meta = { ...META, ...o.meta } as typeof META;
	const pose = { x: 3, y: 3, heading_deg: 0 };
	let steps = 0;
	let ended: string | null = null;
	let distance: number | null = null;
	const counts = { clamped: 0, refused: 0 };
	const toGoal = () => Math.hypot(pose.x - meta.goal.x, pose.y - meta.goal.y);
	const packet = () => ({
		state: { pose: { ...pose }, pose_age_s: 0.012345, goal: meta.goal },
		env_steps: steps,
		success: ended === "terminated" && (distance as number) <= meta.tolerance,
		success_known: ended === "terminated",
		terminated: ended === "terminated",
		truncated: ended !== null && ended !== "terminated",
		ended,
		limits: { mode: meta.limits.mode, ...counts },
	});
	/** The velocity a call runs at, through the limits: refused (an error), or clamped (named in the reply). */
	const limited = (speed: number, cap: number, unit: string) => {
		if (speed <= cap) return { speed, applied: [] };
		if (meta.limits.mode === "refuse") {
			counts.refused++;
			throw new Error(
				`the ${unit === "m/s" ? "linear" : "angular"} speed ${speed} ${unit} is above the limit ${cap} ${unit}; nothing moved`,
			);
		}
		counts.clamped++;
		const reason = `clamped: the linear speed ${speed} to ${cap} ${unit} (max_linear_mps)`;
		return { speed: cap, applied: [{ index: 0, action: [cap, 0], reason }] };
	};
	const moved = (out: Record<string, unknown>) => {
		steps++;
		if (o.endAt !== undefined && steps >= o.endAt && !ended) ended = `--max-steps ${o.endAt}`;
		return { ...packet(), ...out };
	};
	return {
		...(await fakeEnv(async (c: Call) => {
			if (c.method === "env.get_env_meta") return meta;
			if (c.method === "code.api") return codeApiReply("ros2_bridge", c.kwargs.tier as string | undefined);
			if (c.method === "env.reset") {
				Object.assign(pose, { x: 3, y: 3, heading_deg: 0 });
				steps = 0;
				ended = null;
				distance = null;
				counts.clamped = counts.refused = 0;
				return [packet(), { seed: meta.seed, instruction: meta.instruction }];
			}
			if (c.method === "env.state") return packet();
			if (c.method === "env.verdict")
				return {
					success: packet().success,
					known: ended === "terminated",
					source: "pose",
					rule: `stop_here at most ${meta.tolerance} m from the goal`,
					distance_m: distance ?? Number(toGoal().toFixed(4)),
					tolerance_m: meta.tolerance,
				};
			if (c.method === "env.move_ahead") {
				if (o.hold) await o.hold;
				const { speed, applied } = limited(Number(c.kwargs.speed ?? 0.5), 1, "m/s");
				const d = Number(c.kwargs.distance);
				const rad = (pose.heading_deg * Math.PI) / 180;
				pose.x = Number((pose.x + d * Math.cos(rad)).toFixed(4));
				pose.y = Number((pose.y + d * Math.sin(rad)).toFixed(4));
				return moved({
					moved: { distance_m: d },
					...(applied.length ? { limits_applied: applied } : {}),
					...(speed < 0.05 ? { stopped: "timeout" } : {}),
				});
			}
			if (c.method === "env.turn") {
				limited((Number(c.kwargs.speed ?? 57.3) * Math.PI) / 180, 1.5, "rad/s");
				pose.heading_deg = (pose.heading_deg + Number(c.kwargs.degrees)) % 360;
				return moved({ moved: { turned_deg: Number(c.kwargs.degrees) } });
			}
			if (c.method === "env.navigate_to") {
				if (Number(c.kwargs.x) > 9)
					return moved({ moved: { distance_m: 0, navigation: "aborted" }, stopped: "navigation aborted" });
				Object.assign(pose, { x: c.kwargs.x, y: c.kwargs.y, heading_deg: c.kwargs.heading_deg ?? 0 });
				return moved({ moved: { distance_m: 5, navigation: "succeeded", remaining_m: 0.01 } });
			}
			if (c.method === "env.stop_here") {
				distance = Number(toGoal().toFixed(4));
				ended = "terminated";
				return { ...packet(), distance_m: distance };
			}
			if (c.method === "code.run") {
				pose.x = 7.9;
				steps += 2;
				distance = Number(toGoal().toFixed(4));
				ended = "terminated";
				return { status: "ran", steps: 2, success: true, result: null, calls: [], frames: [], obs: packet() };
			}
			return undefined;
		})),
		counts,
	};
}

/** Start a session on the fake server; the flags `values` on top. */
async function started(env: { url: string }, values: Record<string, unknown> = {}) {
	const s = stubPi({ "env-url": env.url, ...values });
	ros2Bridge(s.pi);
	await s.emit("session_start");
	process.exitCode = undefined;
	return s;
}

const result = (s: ReturnType<typeof stubPi>) => s.entries.find((e) => e.type === "robot_result")?.data;

test("the flags, the tools and code mode's defaults", () => {
	const s = stubPi();
	ros2Bridge(s.pi);
	assert.deepEqual(
		[
			"ros-url",
			"ros-profile",
			"seed",
			"ros-goal",
			"ros-tolerance",
			"ros-max-steps",
			"ros-limits",
			"ros-limits-mode",
		].map((f) => s.flags[f]),
		[ROSBRIDGE_URL, "turtlesim", "0", "", "0.3", "40", "", "refuse"],
	);
	assert.ok("env-url" in s.flags);
	assert.equal(ROSBRIDGE_URL, "ws://127.0.0.1:9090");
	assert.deepEqual(TOOLS, ["view_env_state", "move_ahead", "turn", "stop_here", "finish"]);
	assert.deepEqual(LIMITS_MODES, ["refuse", "clamp"]);
	// Reading the pose moves nothing: the closed loop never asks for an observation after it.
	assert.ok(NON_MOTION.has("view_env_state"));
	for (const t of ["move_ahead", "turn", "stop_here"]) assert.ok(!NON_MOTION.has(t), t);
	// Two of move_ahead's longest moves per program, and the minutes a slow move takes.
	assert.deepEqual([CODE_MAX_MOVE_M, CODE_TIMEOUT_S], [30, 300]);
	assert.deepEqual(["turtlesim", "my_robot.json", "./turtlesim", "/abs/robot"].map(isProfilePath), [
		false,
		true,
		true,
		true,
	]);
});

test("the tools run the env server's methods; stop_here ends the episode; the result records the distance", async (t) => {
	const env = await fakeRos();
	t.after(env.close);
	const s = await started(env);
	assert.deepEqual(s.active(), [...TOOLS]);
	const prompt = (await s.emit("before_agent_start", { systemPrompt: "base" })).systemPrompt as string;
	assert.match(
		prompt,
		/Task: Drive the robot to the goal at x 8\.00 m, y 3\.00 m and stop there, within 0\.3 m of it\./,
	);
	assert.match(prompt, /Robot: turtlesim, on a plane, inside the workspace x 0\.5 to 10\.5 m, y 0\.5 to 10\.5 m\./);
	assert.match(prompt, /Success: calling `stop_here` at most 0\.3 m from the goal\./);
	assert.match(prompt, /0\.5 m\/s forward and 57\.3 degrees per second turning/);
	assert.doesNotMatch(prompt, /\{\{\w+\}\}|\[\/?tool:/);
	await s.emit("agent_start");

	const v = await s.run("view_env_state", {});
	assert.deepEqual(v.details.observation.state.pose, { x: 3, y: 3, heading_deg: 0 });
	assert.equal(v.details.observation.state.pose_age_s, 0.012345);
	assert.deepEqual(v.details.result, {});
	assert.deepEqual(
		v.content.map((c: { type: string }) => c.type),
		["text"],
		"no camera: the pose is the observation",
	);
	const m = await s.run("move_ahead", { distance: 2.5 });
	assert.deepEqual(env.calls.find((c) => c.method === "env.move_ahead")!.kwargs, { distance: 2.5 });
	assert.deepEqual(m.details.result, { moved: { distance_m: 2.5 } });
	assert.deepEqual([m.details.step, m.details.observation.state.pose.x], [1, 5.5]);
	const r = await s.run("turn", { degrees: -30, speed: 20 });
	assert.deepEqual(env.calls.find((c) => c.method === "env.turn")!.kwargs, { degrees: -30, speed: 20 });
	assert.deepEqual(r.details.result, { moved: { turned_deg: -30 } });
	await s.run("turn", { degrees: 30 });
	// What the manifest does not declare never reaches the server.
	await assert.rejects(s.run("move_ahead", { distance: 1, direction: "left" }), /direction/);
	await assert.rejects(s.run("turn", { degrees: 90, times: 2 }), /times/);
	assert.equal(env.calls.filter((c) => c.method === "env.turn").length, 2);
	await s.run("move_ahead", { distance: 2.45 });

	const done = await s.run("stop_here", {});
	assert.equal(done.details.success, true);
	assert.deepEqual(done.details.result, { distance_m: 0.05 });
	assert.deepEqual(done.details.episode, { terminated: true, truncated: false, ended: "terminated" });
	// Ended: every motion refuses and nothing reaches the server.
	const before = env.calls.length;
	for (const [name, params] of [
		["move_ahead", { distance: 1 }],
		["turn", { degrees: 10 }],
		["stop_here", {}],
	] as const) {
		const x = await s.run(name, params);
		assert.match(x.details.result.error, /the episode is over \(terminated\); call finish/);
	}
	assert.equal(env.calls.length, before);
	await s.run("finish", { status: "success", summary: "there" });
	await s.emit("agent_end", { messages: [] });
	const res = result(s);
	assert.equal(res.robot, "ros2_bridge");
	assert.deepEqual(
		[res.profile, res.profile_sha256, res.seed, res.goal, res.tolerance, res.success, res.success_known],
		["turtlesim", PROFILE_SHA, 0, { x: 8, y: 3 }, 0.3, true, true],
	);
	assert.deepEqual([res.distance_m, res.env_steps, res.ended], [0.05, 4, "terminated"]);
	// The profile's own limits held every velocity: the run used exec/safety, and counted nothing against them.
	assert.deepEqual(res.limits, { mode: "refuse", sha256: PROFILE_SHA, clamped: 0, refused: 0 });
	for (const mod of ["env/ros2-bridge", "obs/proprio", "act/nav", "act/tools", "exec/safety", "mem/history"])
		assert.ok(res.modules.includes(mod), `${mod}: ${res.modules}`);
	assert.ok(!res.modules.includes("obs/rgb"), "no camera frames");
	// The pose is the robot's own state and the planner calls typed tools: the wizard's O1 x A2.
	assert.deepEqual(cellOf(res.modules, loadRegistry()), { o: "O1", a: "A2" });
	// Every robot flag is a parameter; where the graph runs is not.
	assert.deepEqual(
		["ros-profile", "ros-goal", "ros-tolerance", "ros-max-steps", "ros-limits", "ros-limits-mode"].map(
			(f) => res.params[f],
		),
		["turtlesim", "", "0.3", "40", "", "refuse"],
	);
	assert.ok(!("ros-url" in res.params) && !("env-url" in res.params), Object.keys(res.params).join(","));
});

test("navigate_to is there only when the profile names a navigation action", async (t) => {
	const plain = await fakeRos({ meta: { navigate: null } });
	t.after(plain.close);
	const without = await started(plain);
	assert.deepEqual(without.active(), [...TOOLS]);
	const said = async (s: typeof without) =>
		(await s.emit("before_agent_start", { systemPrompt: "base" })).systemPrompt as string;
	assert.doesNotMatch(await said(without), /navigate_to|navigation stack/);

	const env = await fakeRos({ meta: { navigate: "/navigate_to_pose" } });
	t.after(env.close);
	const s = await started(env);
	assert.deepEqual(s.active(), [...TOOLS, "navigate_to"]);
	const prompt = await said(s);
	assert.match(prompt, /`navigate_to` sends the robot's own navigation stack to a point/);
	assert.doesNotMatch(prompt, /\[\/?tool:/);
	assert.ok(!NON_MOTION.has("navigate_to"));
	await s.emit("agent_start");
	const bad = await s.run("navigate_to", { x: 9.5, y: 3 });
	assert.deepEqual(bad.details.result, {
		moved: { distance_m: 0, navigation: "aborted" },
		stopped: "navigation aborted",
	});
	const r = await s.run("navigate_to", { x: 7.9, y: 3, heading_deg: 90 });
	assert.deepEqual(env.calls.findLast((c) => c.method === "env.navigate_to")!.kwargs, {
		x: 7.9,
		y: 3,
		heading_deg: 90,
	});
	assert.deepEqual(r.details.result, { moved: { distance_m: 5, navigation: "succeeded", remaining_m: 0.01 } });
	assert.deepEqual(r.details.observation.state.pose, { x: 7.9, y: 3, heading_deg: 90 });
	await s.run("stop_here", {});
	const over = await s.run("navigate_to", { x: 3, y: 3 });
	assert.match(over.details.result.error, /the episode is over/);
	await s.run("finish", { status: "success", summary: "there" });
	await s.emit("agent_end", { messages: [] });
	const res = result(s);
	assert.equal(res.success, true);
	assert.ok(res.modules.includes("exec/nav") && res.modules.includes("act/nav"), res.modules.join(" "));
});

test("an episode that never stopped is a failure, with the distance of its last pose on record", async (t) => {
	const env = await fakeRos();
	t.after(env.close);
	const s = await started(env);
	await s.emit("agent_start");
	await s.run("move_ahead", { distance: 1 });
	const fin = await s.run("finish", { status: "success", summary: "close enough" });
	assert.match(fin.content[0].text, /success=false/);
	await s.emit("agent_end", { messages: [] });
	const res = result(s);
	assert.deepEqual([res.success, res.success_known, res.ended, res.distance_m], [false, false, null, 4]);
});

test("the step limit ends the episode: the tools refuse after it", async (t) => {
	const env = await fakeRos({ endAt: 1 });
	t.after(env.close);
	const s = await started(env);
	const r = await s.run("turn", { degrees: 45 });
	assert.equal(r.details.observation.ended, "--max-steps 1");
	const again = await s.run("stop_here", {});
	assert.match(again.details.result.error, /the episode is over \(--max-steps 1\); call finish/);
	assert.equal(env.calls.filter((c) => c.method === "env.stop_here").length, 0);
});

test("a velocity above the cap: refused and counted, or clamped with what ran in a line", async (t) => {
	for (const mode of LIMITS_MODES) {
		const env = await fakeRos({ meta: { limits: { ...META.limits, mode } } });
		t.after(env.close);
		const s = await started(env, { "ros-limits-mode": mode });
		assert.equal(process.exitCode, undefined, mode);
		await s.emit("agent_start");
		if (mode === "refuse") {
			// The server's refusal reaches the planner as an error and nothing moved; the counts are read again.
			await assert.rejects(s.run("move_ahead", { distance: 1, speed: 2 }), /above the limit 1 m\/s; nothing moved/);
			assert.equal(env.calls.filter((c) => c.method === "env.state").length, 1);
			const v = await s.run("view_env_state", {});
			assert.deepEqual([v.details.step, v.details.observation.limits.refused], [0, 1]);
		} else {
			const r = await s.run("move_ahead", { distance: 1, speed: 2 });
			assert.deepEqual(r.details.result.clamped, [
				"ran at [1, 0] (clamped: the linear speed 2 to 1 m/s (max_linear_mps))",
			]);
			assert.equal(
				r.details.observation.limits_applied,
				undefined,
				"the episode's observation keeps no call's list",
			);
			assert.deepEqual(r.details.observation.limits, { mode, clamped: 1, refused: 0 });
			assert.equal(
				env.calls.filter((c) => c.method === "env.state").length,
				0,
				"a call that ran reads nothing again",
			);
		}
		await s.run("finish", { status: "failure", summary: "held" });
		await s.emit("agent_end", { messages: [] });
		const res = result(s);
		assert.deepEqual(
			res.limits,
			mode === "clamp"
				? { mode, sha256: PROFILE_SHA, clamped: 1, refused: 0 }
				: { mode, sha256: PROFILE_SHA, clamped: 0, refused: 1 },
		);
		assert.equal(res.params["ros-limits-mode"], mode);
		assert.ok(res.modules.includes("exec/safety"), String(res.modules));
	}
});

test("a motion call interrupted mid-flight reads nothing again", async (t) => {
	let release = () => {};
	const hold = new Promise<void>((r) => {
		release = r;
	});
	const env = await fakeRos({ hold });
	t.after(env.close);
	const s = await started(env);
	await s.emit("agent_start");
	const ac = new AbortController();
	const call = s.run("move_ahead", { distance: 1 }, ac.signal);
	while (!env.calls.some((c) => c.method === "env.move_ahead")) await new Promise((r) => setTimeout(r, 5));
	ac.abort();
	release();
	await assert.rejects(call, /env\.move_ahead: aborted/);
	await new Promise((r) => setTimeout(r, 100));
	assert.equal(env.calls.filter((c) => c.method === "env.state").length, 0, "an interrupt is no refusal to count");
});

test("--ros-limits: the server must hold that file, and the eval tooling tells two files at one path apart", async (t) => {
	const dir = mkdtempSync(join(tmpdir(), "ros2-limits-"));
	t.after(() => rmSync(dir, { recursive: true, force: true }));
	const file = join(dir, "limits.yaml");
	const text = "max_linear_mps: 0.4\nmax_angular_radps: 1\ncommand_expiry_s: 0.5\n";
	writeFileSync(file, text);
	const sha256 = createHash("sha256").update(text).digest("hex");
	// A server that holds the profile's own limits is not what --ros-limits asks for.
	const own = await fakeRos();
	t.after(own.close);
	const lines: string[] = [];
	const log = console.error;
	console.error = (line: string) => lines.push(String(line));
	try {
		const refused = await started(own, { "ros-limits": file });
		assert.deepEqual(refused.active(), []);
	} finally {
		console.error = log;
	}
	assert.ok(
		lines.some((l) => /runs the limits of \/srv\/\S+turtlesim\.json, not what the flags ask for/.test(l)),
		lines.join(" | "),
	);
	process.exitCode = undefined;

	const env = await fakeRos({ meta: { limits: { mode: "refuse", file, sha256 } } });
	t.after(env.close);
	const s = await started(env, { "ros-limits": file });
	assert.deepEqual(s.active(), [...TOOLS]);
	await s.emit("agent_start");
	await s.run("finish", { status: "failure", summary: "nothing" });
	await s.emit("agent_end", { messages: [] });
	const res = result(s);
	assert.deepEqual([res.limits.sha256, res.params["ros-limits"]], [sha256, file]);
	const kept = join(dir, "result.json");
	writeFileSync(kept, JSON.stringify(res));
	const match = () =>
		spawnSync(process.execPath, [join(SCRIPTS, "params-match.mjs"), kept], {
			encoding: "utf8",
			env: { ...process.env, PI_ARGS_JSON: JSON.stringify(["--ros-limits", file]) },
		});
	assert.equal(match().status, 0, match().stderr);
	writeFileSync(file, "max_linear_mps: 2\nmax_angular_radps: 1\ncommand_expiry_s: 0.5\n");
	const edited = match();
	assert.equal(edited.status, 2);
	assert.match(
		edited.stderr,
		new RegExp(`--ros-limits \\S+limits\\.yaml ran a file of sha256 ${sha256}, now [0-9a-f]{64}`),
	);
});

test("an eval report tells two profile files apart under one --ros-limits file", async (t) => {
	const dir = mkdtempSync(join(tmpdir(), "ros2-report-"));
	t.after(() => rmSync(dir, { recursive: true, force: true }));
	const file = join(dir, "limits.yaml");
	const text = "max_linear_mps: 0.4\nmax_angular_radps: 1\ncommand_expiry_s: 0.5\n";
	writeFileSync(file, text);
	const sha256 = createHash("sha256").update(text).digest("hex");
	/** One episode's row on a server that ran the profile file of digest `profile`, held to the file's limits. */
	const episode = async (profile: string) => {
		const env = await fakeRos({ meta: { profile_sha256: profile, limits: { mode: "refuse", file, sha256 } } });
		t.after(env.close);
		const s = await started(env, { "ros-limits": file });
		await s.emit("agent_start");
		await s.run("finish", { status: "failure", summary: "nothing" });
		await s.emit("agent_end", { messages: [] });
		return { ...result(s), status: "failure" };
	};
	const here = await episode(PROFILE_SHA);
	// Another file named turtlesim (an attached server reads its own): the flags and the limits' digest are the same,
	// and only the profile's digest tells the episodes apart.
	const other = await episode("b".repeat(64));
	assert.deepEqual([here.limits.sha256, other.limits.sha256, other.params], [sha256, sha256, here.params]);
	assert.throws(
		() => buildReport(evalDir({ turtlesim_s0: here, turtlesim_s1: other }, join(dir, "mixed"))),
		/mixes compositions: turtlesim_s1 differs from turtlesim_s0 in profile \("a{64}" -> "b{64}"\)$/,
	);
	const one = buildReport(evalDir({ turtlesim_s0: here, turtlesim_s1: here }, join(dir, "one"))).composition;
	assert.deepEqual([one.profile, one.limits], [PROFILE_SHA, sha256]);
});

test("a server that runs something else than the flags ask for, and bad flags, refuse the start", async (t) => {
	const dir = mkdtempSync(join(tmpdir(), "ros2-profile-"));
	t.after(() => rmSync(dir, { recursive: true, force: true }));
	const mine = join(dir, "my_robot.json");
	writeFileSync(mine, "{}\n");
	const cases: [Record<string, unknown>, Record<string, unknown>, RegExp][] = [
		[{ profile: "other" }, {}, /runs the profile other, not what the flags ask for/],
		[{}, { "ros-profile": mine }, /runs the profile \/srv\/\S+turtlesim\.json \(another file\)/],
		[{ seed: 3 }, {}, /runs seed 3/],
		// The meta's seed is the launch seed's even after a reset with another (5): --seed 5 is refused.
		[{ seed: 3 }, { seed: "5" }, /runs seed 3/],
		[{}, { "ros-goal": "8,3" }, /runs the goal 8,3, not/],
		[{ goal_given: true }, {}, /runs the goal 8,3 \(--goal\)/],
		[{ tolerance: 0.5 }, {}, /--tolerance 0\.5/],
		[{ max_steps: 10 }, {}, /--max-steps 10/],
		[{ limits: { mode: "clamp", file: PROFILE_FILE, sha256: PROFILE_SHA } }, {}, /--limits-mode clamp/],
		[{}, { seed: "x" }, /--seed must be a number/],
		[{}, { seed: "1e3" }, /--seed must be a whole number, not 1e3/],
		[{}, { "ros-goal": "8" }, /--ros-goal must be X,Y in metres, not 8/],
		[{}, { "ros-goal": "8,y" }, /--ros-goal must be X,Y in metres/],
		[{}, { "ros-tolerance": "0" }, /--ros-tolerance must be a positive number of metres/],
		[{}, { "ros-max-steps": "1.5" }, /--ros-max-steps must be a whole number of 1 or more/],
		[{}, { "ros-limits-mode": "warn" }, /unknown --ros-limits-mode warn; one of refuse, clamp/],
		[{}, { "ros-limits": join(dir, "missing.yaml") }, /--ros-limits \S+missing\.yaml: ENOENT/],
		[{}, { "ros-profile": " " }, /--ros-profile names the robot's profile/],
	];
	for (const [meta, flags, why] of cases) {
		const env = await fakeRos({ meta });
		t.after(env.close);
		const lines: string[] = [];
		const log = console.error;
		console.error = (line: string) => lines.push(String(line));
		let s: ReturnType<typeof stubPi>;
		try {
			s = await started(env, flags);
		} finally {
			console.error = log;
		}
		assert.deepEqual(s.active(), [], `${JSON.stringify(flags)} ${JSON.stringify(meta)}: no tools`);
		assert.ok(
			lines.some((l) => why.test(l)),
			`${why}: ${lines.join(" | ")}`,
		);
		assert.equal(env.calls.filter((c) => c.method === "env.reset").length, 0, "nothing was reset");
	}
	// The same goal named on both sides, and a profile file the server holds (by its digest), start.
	const goal = await fakeRos({ meta: { goal_given: true } });
	t.after(goal.close);
	assert.deepEqual((await started(goal, { "ros-goal": " 8, 3 " })).active(), [...TOOLS]);
	// The meta's seed is the server's launch seed, whose episode the reset pi sends (with no seed) starts: a server
	// launched with seed 3 takes --seed 3, and refuses any other (above).
	const seeded = await fakeRos({ meta: { seed: 3 } });
	t.after(seeded.close);
	assert.deepEqual((await started(seeded, { seed: "3" })).active(), [...TOOLS]);
	assert.deepEqual(
		seeded.calls.filter((c) => c.method === "env.reset").map((c) => c.kwargs),
		[{}],
	);
	const sha = createHash("sha256").update("{}\n").digest("hex");
	const file = await fakeRos({
		meta: { profile: "my_robot", profile_file: mine, profile_sha256: sha, limits: { ...META.limits, sha256: sha } },
	});
	t.after(file.close);
	assert.deepEqual((await started(file, { "ros-profile": mine })).active(), [...TOOLS]);
});

test("the env server starts in the bridge's Python with the flags as its arguments", async (t) => {
	const dir = mkdtempSync(join(tmpdir(), "ros2-py-"));
	t.after(() => rmSync(dir, { recursive: true, force: true }));
	// A Python that records how it was started, then exits: the robot's start fails closed.
	const py = join(dir, "python");
	writeFileSync(
		py,
		`#!/usr/bin/env bash\nprintf '%s\\n' "$@" > "${dir}/argv"\nprintf '%s\\n' "$PYTHONPATH" > "${dir}/env"\nexit 3\n`,
	);
	chmodSync(py, 0o755);
	const limits = join(dir, "limits.yaml");
	writeFileSync(limits, "max_linear_mps: 0.4\ncommand_expiry_s: 0.5\n");
	const saved = process.env.PI_EMBODIED_ROS2_PYTHON;
	t.after(() => {
		if (saved === undefined) delete process.env.PI_EMBODIED_ROS2_PYTHON;
		else process.env.PI_EMBODIED_ROS2_PYTHON = saved;
	});
	process.env.PI_EMBODIED_ROS2_PYTHON = py;
	for (const [flags, tail] of [
		[{ seed: "4" }, ["--tolerance", "0.3", "--max-steps", "40", "--limits-mode", "refuse"]],
		[
			{
				seed: "4",
				"ros-url": "ws://10.0.0.2:9090",
				"ros-goal": "8, 3.5",
				"ros-tolerance": "0.2",
				"ros-max-steps": "12",
				"ros-limits": limits,
				"ros-limits-mode": "clamp",
			},
			["--goal", "8,3.5", "--tolerance", "0.2", "--max-steps", "12", "--limits", limits, "--limits-mode", "clamp"],
		],
	] as const) {
		const s = stubPi(flags);
		ros2Bridge(s.pi);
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
			...["-m", "pi_embodied_services.robots.ros2_bridge.env_server"],
			...["--rosbridge", "ros-url" in flags ? flags["ros-url"] : ROSBRIDGE_URL],
			...["--profile", "turtlesim", "--seed", "4"],
			...tail,
		]);
		assert.match(readFileSync(join(dir, "env"), "utf8").trimEnd(), /services$/);
	}
});

test("--code=true: run_code runs on the env server; its observation becomes the state and the result's", async (t) => {
	const env = await fakeRos();
	t.after(env.close);
	const s = await started(env, { code: "true", "code-api": "low" });
	assert.ok(s.active().includes("run_code"), String(s.active()));
	await s.emit("agent_start");
	const r = await s.run("run_code", { code: "move_ahead(4.9)\nstop_here()" });
	const run = env.calls.find((c) => c.method === "code.run")!;
	assert.equal(run.kwargs.tier, "low");
	assert.equal(run.kwargs.max_move_m, CODE_MAX_MOVE_M);
	assert.equal(r.details.success, true);
	assert.equal(r.details.step, 2);
	const again = await s.run("run_code", { code: "turn(10)" });
	assert.match(again.content[0].text, /the episode is over/);
	assert.equal(env.calls.filter((c) => c.method === "code.run").length, 1);
	await s.run("finish", { status: "success", summary: "there" });
	await s.emit("agent_end", { messages: [] });
	const res = result(s);
	assert.deepEqual([res.success, res.env_steps, res.distance_m, res.code], [true, 2, 0.1, "true"]);
	assert.ok(res.modules.includes("act/code") && res.modules.includes("exec/safety"), String(res.modules));
	// A program over the pose: the wizard's O1 x A3.
	assert.deepEqual(cellOf(res.modules, loadRegistry()), { o: "O1", a: "A3" });
});

test("--preset ros-mcp-server: the tools in a loop, the pose as text, recorded as the preset", async (t) => {
	const env = await fakeRos();
	t.after(env.close);
	const s = await started(env, { preset: "ros-mcp-server" });
	assert.deepEqual(s.active(), [...TOOLS]);
	assert.equal(s.pi.getFlag("keep-images"), "0");
	await s.emit("agent_start");
	await s.run("finish", { status: "failure", summary: "nothing" });
	await s.emit("agent_end", { messages: [] });
	const res = result(s);
	assert.equal(res.preset, "ros-mcp-server");
	assert.deepEqual(res.axes, { turns: "multi", feedback: "text", api: "low", privileged: false });
	assert.ok(res.modules.includes("env/ros2-bridge") && !res.modules.includes("obs/rgb"), String(res.modules));
	assert.deepEqual(cellOf(res.modules, loadRegistry()), { o: "O1", a: "A2" });
	// Code mode is not the preset's.
	const coded = await fakeRos();
	t.after(coded.close);
	const lines: string[] = [];
	const log = console.error;
	console.error = (line: string) => lines.push(String(line));
	try {
		const refused = await started(coded, { preset: "ros-mcp-server", code: "true" });
		assert.deepEqual(refused.active(), []);
	} finally {
		console.error = log;
	}
	assert.ok(
		lines.some((l) => /--preset ros-mcp-server leaves --code at its default, but --code=true was given/.test(l)),
		lines.join(" | "),
	);
	process.exitCode = undefined;
});
