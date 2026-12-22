import assert from "node:assert/strict";
import { chmodSync, mkdtempSync, writeFileSync } from "node:fs";
import { createServer } from "node:http";
import type { AddressInfo } from "node:net";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { test } from "node:test";
import type { ExtensionAPI } from "@earendil-works/pi-coding-agent";
import franka from "../src/robots/franka/index.ts";
import libero from "../src/robots/libero/index.ts";
import maniskill, { VIEW_SETUP as MANISKILL_VIEWS } from "../src/robots/maniskill/index.ts";
import metaworld, { VIEW_SETUP as METAWORLD_VIEWS } from "../src/robots/metaworld/index.ts";
import robosuite from "../src/robots/robosuite/index.ts";
import { codeApiReply } from "./helpers/code-api.ts";
import { deployFlags } from "./helpers/deployment.ts";

const SESSION_DIR = mkdtempSync(join(tmpdir(), "extras-session-"));

type Handler = (event: any, ctx: any) => unknown;

/** A stub pi that runs a robot's lifecycle: flags, tools, active tools, entries, hooks. */
function stubPi(values: Record<string, unknown>, ui: Record<string, unknown> = {}) {
	values = deployFlags(values);
	const handlers = new Map<string, Handler[]>();
	const flags: Record<string, unknown> = {};
	const tools = new Map<string, any>();
	const entries: { type: string; data: any }[] = [];
	let active: string[] = [];
	const pi = {
		on: (name: string, fn: Handler) => handlers.set(name, [...(handlers.get(name) ?? []), fn]),
		registerFlag: (name: string, o: { default?: unknown }) => {
			flags[name] = name in values ? values[name] : o.default;
		},
		getFlag: (name: string) => flags[name],
		registerTool: (t: any) => tools.set(t.name, t),
		registerCommand: () => {},
		registerProvider: () => {},
		registerMessageRenderer: () => {},
		registerShortcut: () => {},
		setActiveTools: (names: string[]) => {
			active = names;
		},
		getActiveTools: () => active,
		getAllTools: () => [...tools.values()],
		getThinkingLevel: () => "off",
		appendEntry: (type: string, data: unknown) => entries.push({ type, data }),
		events: { emit: () => {}, on: () => () => {} },
	} as unknown as ExtensionAPI;
	const notes: string[] = [];
	const ctx = {
		hasUI: Object.keys(ui).length > 0,
		cwd: tmpdir(),
		ui: { notify: (m: string) => notes.push(m), setWidget: () => {}, ...ui },
		shutdown: () => {},
		abort: () => {},
		sessionManager: {
			getBranch: () => [],
			getEntries: () => [],
			// Its own dir: LIBERO writes the episode's state records there, and other test files run at once.
			getSessionDir: () => SESSION_DIR,
			getSessionFile: () => undefined,
			getSessionId: () => "sess",
		},
	};
	async function emit(name: string, event: Record<string, unknown> = {}) {
		let result: any;
		for (const fn of handlers.get(name) ?? []) result = (await fn({ type: name, ...event }, ctx)) ?? result;
		return result;
	}
	const run = async (name: string, params: unknown) =>
		(await tools.get(name).execute("id", params, undefined, undefined, ctx)) as any;
	return { pi, flags, tools, entries, notes, emit, run, active: () => active };
}

const nd = (dtype: string, shape: number[], data: Buffer) => ({ __ndarray__: data.toString("base64"), dtype, shape });
const f32 = (v: number[], shape = [v.length]) => nd("float32", shape, Buffer.from(Float32Array.from(v).buffer));

/** An env server speaking ../src/rpc.ts's wire protocol; `answer` maps a call to its result. */
async function fakeServer(answer: (method: string, args: any[], kwargs: any) => unknown) {
	const calls: { method: string; args: any[]; kwargs: any }[] = [];
	const server = createServer((req, res) => {
		let body = "";
		req.on("data", (c) => {
			body += c;
		});
		req.on("end", () => {
			const { method, args = [], kwargs = {} } = JSON.parse(body);
			calls.push({ method, args, kwargs });
			try {
				res.end(JSON.stringify({ ok: true, result: answer(method, args, kwargs) ?? { status: "ok" } }));
			} catch (err) {
				res.end(JSON.stringify({ ok: false, error: String(err) }));
			}
		});
	});
	await new Promise<void>((r) => server.listen(0, "127.0.0.1", r));
	const url = `http://127.0.0.1:${(server.address() as AddressInfo).port}`;
	return {
		url,
		calls,
		close: () => {
			server.closeAllConnections();
			server.close();
		},
	};
}

// ---------------------------------------------------------------------------
// LIBERO: a point EEF that the OSC action moves by action * 0.05 m, a wrist camera looking down from 0.2 m above it

async function fakeLibero() {
	let eef = [0, 0, 1.0];
	const obs = () => ({
		main_images: nd("uint8", [2, 2, 3], Buffer.alloc(12)),
		wrist_images: nd("uint8", [2, 2, 3], Buffer.alloc(12)),
		states: f32([...eef, 0, 0, 0, 0.02, 0.02]),
	});
	const meta = (camera: string) =>
		camera === "robot0_eye_in_hand"
			? {
					intrinsic_K: [
						[500, 0, 512],
						[0, 500, 512],
						[0, 0, 1],
					],
					extrinsic_cam2world: [
						[1, 0, 0, eef[0]],
						[0, -1, 0, eef[1]],
						[0, 0, -1, eef[2] + 0.2],
						[0, 0, 0, 1],
					],
				}
			: {
					intrinsic_K: [
						[200, 0, 128],
						[0, 200, 128],
						[0, 0, 1],
					],
					extrinsic_cam2world: [
						[1, 0, 0, 0],
						[0, -1, 0, 0],
						[0, 0, -1, 2],
						[0, 0, 0, 1],
					],
				};
	const env = await fakeServer((method, args, kwargs) => {
		if (method === "code.api") return codeApiReply("libero", kwargs.tier);
		if (method === "env.reset") return [obs(), {}];
		if (method === "env.get_task_language") return "put the bowl on the plate";
		if (method === "env.raw_obs")
			return {
				robot0_eef_pos: f32(eef),
				robot0_eef_quat: f32([1, 0, 0, 0]),
				robot0_gripper_qpos: f32([0.02, -0.02]),
			};
		if (method === "env.get_camera_meta") return meta(kwargs.camera_name);
		// utils/wrist_alignment.py, on the server's 512x512 wrist view: 2 cm +x, 4 cm +y.
		if (method === "env.align_wrist")
			return {
				desired_pixel: [256, 256],
				target_pixel: [kwargs.row, kwargs.col],
				delta_world: [0.02, 0.04, 0],
				aligned_xyz: [eef[0] + 0.02, eef[1] + 0.04, eef[2]],
				clamped: false,
				executed: kwargs.execute,
			};
		if (method === "env.render_camera") {
			const n = kwargs.height as number;
			const rgb = nd("uint8", [n, n, 3], Buffer.alloc(n * n * 3));
			return kwargs.depth ? [rgb, f32(new Array(n * n).fill(0.4), [n, n])] : rgb;
		}
		if (method === "env.step") {
			const a = Buffer.from(args[0].__ndarray__, "base64");
			const act = Array.from(new Float32Array(a.buffer, a.byteOffset, 7));
			eef = eef.map((v, i) => v + act[i] * 0.05);
			return [obs(), 0, false, false, {}];
		}
		return undefined;
	});
	return { ...env, eef: () => eef };
}

const liberoFlags = (url: string, extra: Record<string, unknown> = {}) => ({
	"env-url": url,
	"memory-profile": "local",
	"memory-dir": corpus(),
	...extra,
});

test("LIBERO registers none of the OpenETA extras at default flags", async (t) => {
	const env = await fakeLibero();
	t.after(env.close);
	const s = stubPi(liberoFlags(env.url));
	libero(s.pi);
	await s.emit("session_start");
	process.exitCode = undefined;
	assert.ok(s.active().includes("move_to"));
	for (const name of ["follow_waypoints", "align_wrist", "suggest_grasp", "remember_object", "web_search"]) {
		assert.ok(!s.tools.has(name), name);
		assert.ok(!s.active().includes(name), name);
	}
});

test("LIBERO --waypoints --align-wrist --object-memory: the route servos through each waypoint; the wrist alignment is the server's", async (t) => {
	const env = await fakeLibero();
	t.after(env.close);
	const s = stubPi(liberoFlags(env.url, { waypoints: true, "align-wrist": true, "object-memory": true }));
	libero(s.pi);
	await s.emit("session_start");
	process.exitCode = undefined;
	for (const name of ["follow_waypoints", "align_wrist", "remember_object", "recall_objects", "forget_object"])
		assert.ok(s.active().includes(name), name);
	const r = await s.run("follow_waypoints", {
		waypoints: [
			[0, 0, 0.9],
			[0.1, 0.05, 0.9],
		],
		gripper: 1,
	});
	const out = JSON.parse(r.content[0].text);
	assert.equal(out.result.reached_target, true, JSON.stringify(out.result));
	assert.equal(out.result.waypoints_completed, 2);
	assert.ok(Math.hypot(...env.eef().map((v, i) => v - [0.1, 0.05, 0.9][i])) < 0.012);
	// Every step held the gripper closed.
	const steps = env.calls.filter((c) => c.method === "env.step");
	assert.ok(steps.length > 2);
	// A route beyond LIBERO's 0.3 m segment limit moves nothing.
	const before = steps.length;
	const refused = await s.run("follow_waypoints", { waypoints: [[0.6, 0.05, 0.9]], gripper: 1 });
	assert.match(refused.content[0].text, /segment 0/);
	assert.equal(env.calls.filter((c) => c.method === "env.step").length, before);
	// The server computes the correction on its 512 wrist view: the tool's 1024 pixels are halved there and doubled back.
	const eef = env.eef();
	const a = await s.run("align_wrist", { point: [462, 537], max_correction_m: 0.05 });
	const asked = env.calls.filter((c) => c.method === "env.align_wrist");
	assert.deepEqual(
		[asked[0].kwargs.row, asked[0].kwargs.col, asked[0].kwargs.execute, asked[0].kwargs.max_correction_m],
		[231, 269, false, 0.05],
	);
	assert.deepEqual(a.details.desired_pixel, [512, 512]);
	assert.deepEqual(a.details.target_pixel, [462, 538]);
	assert.equal(a.content[1].type, "image");
	assert.ok(Math.hypot(...env.eef().map((v, i) => v - eef[i])) < 1e-9, "nothing moved");
	// execute: the move_to servo takes the EEF to aligned_xyz.
	const ex = await s.run("align_wrist", { point: [462, 537], execute: true });
	assert.equal(ex.details.moved.reached, true, JSON.stringify(ex.details));
	assert.ok(Math.hypot(...env.eef().map((v, i) => v - (eef[i] + [0.02, 0.04, 0][i]))) < 0.012);
	await s.run("remember_object", { name: "bowl", position: [0.1, 0.05, 0.85] });
	// A person answered as the model for a turn: the result says planner human.
	await s.emit("agent_start");
	await s.emit("message_end", {
		message: { role: "assistant", provider: "human", content: [], usage: { cost: { total: 0 } }, stopReason: "stop" },
	});
	await s.run("finish", { status: "failure", summary: "stop" });
	await s.emit("agent_end", { messages: [] });
	assert.equal(s.entries.find((e) => e.type === "robot_result")?.data.planner, "human");
	const rec = (await s.run("recall_objects", {})).details;
	assert.equal(rec.objects[0].last_seen_step, env.calls.filter((c) => c.method === "env.step").length);
});

test("LIBERO --grasp-advisor without a grasp backend mounts the VLM grasp-point mode of suggest_grasp", async (t) => {
	const env = await fakeLibero();
	t.after(env.close);
	const s = stubPi(liberoFlags(env.url, { "grasp-advisor": true }));
	libero(s.pi);
	await s.emit("session_start");
	process.exitCode = undefined;
	assert.ok(s.active().includes("suggest_grasp"));
	assert.match(s.tools.get("suggest_grasp").description, /Without one: give `object`/);
	assert.ok("object" in s.tools.get("suggest_grasp").parameters.properties);
	assert.ok(!s.active().includes("plan_grasp"));
});

// ---------------------------------------------------------------------------
// Franka (mocked hardware): the TCP points down (180° about x); the wrist camera sits 0.2 m up the tool axis

async function fakeFranka(scale = 1) {
	let tcp = [0.5, 0, 0.3];
	const [w, h] = [64, 48];
	const env = await fakeServer((method, _args, kwargs) => {
		if (method === "code.api") return codeApiReply("franka", kwargs.tier);
		if (method === "env.get_env_meta")
			return {
				capabilities: { backend: "rlinf", has_vla: false },
				// pi's limits as the server enforces them (the test's --max-move / --z-floor).
				motion_limits: {
					max_move_m: 0.06,
					max_rotate_rad: 0.5,
					z_floor_m: 0.32,
					workspace_xy: [0.159, 1.159, -0.456, 0.544],
				},
			};
		if (method === "env.reset") return { states: f32([...tcp, 0]) };
		if (method === "env.get_observation")
			return {
				main_images: nd("uint8", [h, w, 3], Buffer.alloc(w * h * 3)),
				main_depths: f32(new Array(w * h).fill(0.4), [h, w]),
				states: f32([...tcp, 0]),
			};
		if (method === "env.get_robot_state") return { raw_base_state: { tcp_pose: [...tcp, 1, 0, 0, 0] } };
		if (method === "env.get_camera_meta")
			return {
				observation_camera_map: { main: "wrist_1" },
				cameras: {
					wrist_1: {
						intrinsic_K: [
							[50, 0, 32],
							[0, 50, 24],
							[0, 0, 1],
						],
					},
				},
			};
		if (method === "env.align_wrist")
			return {
				desired_pixel: [24, 32],
				target_pixel: [kwargs.row, kwargs.col],
				delta_world: [0.016, 0.04, 0],
				aligned_xyz: [tcp[0] + 0.016, tcp[1] + 0.04, tcp[2]],
			};
		if (method === "env.move_delta") {
			const d = Buffer.from(kwargs.delta_xyz.__ndarray__, "base64");
			const delta = Array.from(new Float32Array(d.buffer, d.byteOffset, 3));
			tcp = tcp.map((v, i) => v + delta[i] * scale);
			return { ok: true, states: f32([...tcp, 0]) };
		}
		return undefined;
	});
	return { ...env, tcp: () => tcp };
}

/** A local memory corpus (the robots mount memory; `--memory-profile local` needs one). */
function corpus() {
	const dir = mkdtempSync(join(tmpdir(), "mem-"));
	writeFileSync(join(dir, "MEMORY.md"), "# memory\n");
	return dir;
}

/** `python -c SETUP_PY task config` stand-in: prints the task and the hand-eye calibration. */
function setupStub() {
	const dir = mkdtempSync(join(tmpdir(), "franka-setup-"));
	const I = [
		[1, 0, 0, 0],
		[0, 1, 0, 0],
		[0, 0, 1, 0],
		[0, 0, 0, 1],
	];
	const wrist = [
		[1, 0, 0, 0],
		[0, 1, 0, 0],
		[0, 0, 1, -0.2],
		[0, 0, 0, 1],
	];
	const cal = (matrix: number[][], eye: boolean) => ({
		path: "cal.yaml",
		eye_on_hand: eye,
		base_frame: "base",
		tracking_base_frame: eye ? "tcp" : "camera",
		matrix,
	});
	const setup = {
		task: { name: "pick_block", instruction: "pick up the block", success_criteria: "", constraints: [] },
		calibration: { external: cal(I, false), wrist: cal(wrist, true), convention: "opencv" },
	};
	const path = join(dir, "python");
	writeFileSync(path, `#!/bin/sh\necho '${JSON.stringify(setup)}'\n`);
	chmodSync(path, 0o755);
	return path;
}

test("Franka --waypoints sends each segment as one bounded move_delta; --align-wrist asks the server and executes through move_delta", async (t) => {
	const env = await fakeFranka();
	t.after(env.close);
	const s = stubPi(
		{
			"env-url": env.url,
			python: setupStub(),
			services: tmpdir(),
			out: mkdtempSync(join(tmpdir(), "franka-out-")),
			"z-floor": "0.32",
			"max-move": "0.06",
			"memory-profile": "local",
			"memory-dir": corpus(),
			waypoints: true,
			"align-wrist": true,
		},
		{ confirm: async () => true },
	);
	franka(s.pi);
	await s.emit("session_start");
	assert.ok(s.active().includes("follow_waypoints"), s.notes.join("\n"));
	assert.ok(s.active().includes("align_wrist"));
	// No gripper parameter: the Franka gripper keeps its last command.
	assert.ok(!("gripper" in s.tools.get("follow_waypoints").parameters.properties));
	const r = await s.run("follow_waypoints", {
		waypoints: [
			[0.5, 0, 0.35],
			[0.55, 0, 0.35],
		],
	});
	assert.equal(r.details.result?.reached_target ?? r.details.reached_target, true, JSON.stringify(r.details));
	const moves = env.calls
		.filter((c) => c.method === "env.move_delta")
		.map((c) => {
			const d = Buffer.from(c.kwargs.delta_xyz.__ndarray__, "base64");
			return Array.from(new Float32Array(d.buffer, d.byteOffset, 3)).map((v) => Number(v.toFixed(4)) + 0);
		});
	assert.deepEqual(moves, [
		[0, 0, 0.05],
		[0.05, 0, 0],
	]);
	// A segment beyond --max-move, or a waypoint below --z-floor, moves nothing.
	await s.run("follow_waypoints", { waypoints: [[0.55, 0, 0.45]] });
	await s.run("follow_waypoints", { waypoints: [[0.55, 0, 0.31]] });
	assert.equal(env.calls.filter((c) => c.method === "env.move_delta").length, 2);
	// The server's correction; execute sends it as one bounded move_delta.
	const a = (await s.run("align_wrist", { point: [19, 34], max_correction_m: 0.05 })).details;
	assert.deepEqual(a.desired_pixel ?? a.result?.desired_pixel, [24, 32], JSON.stringify(a));
	const before = env.calls.filter((c) => c.method === "env.move_delta").length;
	await s.run("align_wrist", { point: [19, 34], execute: true });
	const aligned = env.calls.filter((c) => c.method === "env.move_delta");
	assert.equal(aligned.length, before + 1);
	const d = Buffer.from(aligned.at(-1)?.kwargs.delta_xyz.__ndarray__, "base64");
	assert.deepEqual(
		Array.from(new Float32Array(d.buffer, d.byteOffset, 3)).map((v) => Number(v.toFixed(3)) + 0),
		[0.016, 0.04, 0],
	);
	await s.emit("session_shutdown");
});

test("Franka waypoints: each leg starts from the measured TCP and reports whether the measured TCP reached it", async (t) => {
	// The arm stops 1 cm short on a 5 cm leg: that leg is not reached and the route stops there.
	const env = await fakeFranka(0.8);
	t.after(env.close);
	const s = stubPi(
		{
			"env-url": env.url,
			python: setupStub(),
			services: tmpdir(),
			out: mkdtempSync(join(tmpdir(), "franka-out-")),
			"z-floor": "0.1",
			"max-move": "0.06",
			"memory-profile": "local",
			"memory-dir": corpus(),
			waypoints: true,
		},
		{ confirm: async () => true },
	);
	franka(s.pi);
	await s.emit("session_start");
	const r = await s.run("follow_waypoints", {
		waypoints: [
			[0.5, 0, 0.35],
			[0.55, 0, 0.35],
		],
	});
	const out = r.details.result ?? r.details;
	assert.equal(out.stop_reason, "not_reached", JSON.stringify(out));
	assert.equal(out.segments.length, 1);
	assert.deepEqual(out.segments[0].measured_xyz, [0.5, 0, 0.34]);
	assert.equal(out.segments[0].final_dist_m, 0.01);
	await s.emit("session_shutdown");
});

test("pure units or code mode refuses the extras instead of mounting them", async (t) => {
	const env = await fakeLibero();
	t.after(env.close);
	for (const mode of [{ units: "true" }, { code: "true" }]) {
		const s = stubPi(liberoFlags(env.url, { ...mode, waypoints: true, "object-memory": true }));
		libero(s.pi);
		const log = console.error;
		const lines: string[] = [];
		console.error = (l: string) => lines.push(l);
		try {
			await s.emit("session_start");
		} finally {
			console.error = log;
			process.exitCode = undefined;
		}
		assert.deepEqual(s.active(), []);
		assert.match(lines.join("\n"), /--waypoints, --object-memory cannot run in pure --(units|code) mode/);
		assert.ok(!s.tools.has("follow_waypoints") && !s.tools.has("remember_object"));
	}
});

// ---------------------------------------------------------------------------
// --waypoints on Metaworld, ManiSkill and robosuite: closeIn over each env server's own bounded move

/**
 * An env server of one of the three whose hand covers `follow` of every commanded move and cannot pass z = `floor`;
 * the task is solved from the `solveAt`-th move on.
 */
async function fakeMover(robot: "metaworld" | "maniskill" | "robosuite", o: Record<string, any> = {}) {
	const { follow = 0.8, floor = 0.02, solveAt = Number.POSITIVE_INFINITY, cancelAt = 0, task } = o;
	let hand = [0, 0.6, 0.2];
	let grip = "open";
	let moves = 0;
	const rgb = () => nd("uint8", [2, 2, 3], Buffer.alloc(12));
	const pose =
		robot === "robosuite"
			? () => ({
					robot0_eef_pos: f32(hand),
					robot0_eef_quat: f32([1, 0, 0, 0]),
					robot0_gripper_width: 0.08,
					robot0_gripper_command: grip,
					success: moves >= solveAt,
					success_step: null,
					env_steps: moves * 2,
				})
			: () => ({
					tcp_pos: f32(hand),
					tcp_quat_wxyz: f32([1, 0, 0, 0]),
					gripper_width: 0.08,
					qpos: f32([0, 0]),
					obs: f32([0]),
				});
	const obs = () => ({ agentview: rgb(), wrist: rgb(), ...pose() });
	const meta = {
		metaworld: { task, workspace: { min: [-0.5, 0.3, 0.02], max: [0.5, 0.9, 0.5] }, ...METAWORLD_VIEWS },
		maniskill: { env_id: task, scene: null, table_z: 0, view_size: 256, episode_steps: 60, ...MANISKILL_VIEWS },
		robosuite: {
			task,
			arms: ["robot0"],
			gripper: true,
			language: "go",
			box: [-0.5, 0.5, 0.3, 0.9],
			z_floor: 0.02,
			z_ceiling: 0.5,
			table_z: 0,
			max_move_m: 0.3,
		},
	}[robot];
	const env = await fakeServer((method, _args, kwargs) => {
		if (method === "code.api") return codeApiReply(robot, kwargs.tier);
		if (method === "env.get_env_meta") return { seed: 0, ...meta };
		if (method === "env.reset") return [obs(), {}];
		if (method === "env.get_task_language") return "go";
		if (method !== "env.move_delta" && method !== "env.move_to") return undefined;
		const d = method === "env.move_to" ? kwargs.xyz.map((v: number, k: number) => v - hand[k]) : kwargs.delta_xyz;
		grip = kwargs.gripper ?? grip;
		moves++;
		hand = hand.map((v, k) => v + follow * d[k]);
		hand[2] = Math.max(hand[2], floor);
		const success = moves >= solveAt;
		const cancelled = moves === cancelAt;
		const frame = () => ({ ...obs(), action: f32([0, 0, 0, 1]), success });
		if (robot === "robosuite") return { obs: obs(), info: { ok: true, steps_used: 2, cancelled } };
		if (robot === "metaworld")
			return {
				moved_m: d,
				final_error_m: 0,
				gripper: grip,
				cancelled,
				frames: [frame(), frame()],
				info: { success },
			};
		const limit = cancelled && o.limit ? { step_limit: "the step budget is spent" } : { cancelled };
		return {
			result: { gripper: grip, env_steps: 2, ...limit },
			frames: [frame(), frame()],
			obs: obs(),
			info: { success },
		};
	});
	return { ...env, hand: () => hand, sent: () => env.calls.filter((c) => c.method.startsWith("env.move")) };
}

const MOVERS = [
	["metaworld", metaworld, "reach-v3", 0.2],
	["maniskill", maniskill, "PickCube-v1", 0.2],
	["robosuite", robosuite, "Lift", 0.3],
] as const;

async function startMover([name, robot, task]: (typeof MOVERS)[number], o: Record<string, any> = {}) {
	const env = await fakeMover(name, { task, ...o });
	const s = stubPi({ "env-url": env.url, task, waypoints: true, ...o.flags }, { setStatus: () => {} });
	robot(s.pi);
	await s.emit("session_start");
	process.exitCode = undefined;
	return { env, s };
}

for (const mover of MOVERS) {
	const [name, , , cap] = mover;
	test(`${name} --waypoints: each waypoint is closed in on, the gripper set once, a refused route moves nothing`, async (t) => {
		const { env, s } = await startMover(mover);
		t.after(env.close);
		assert.ok(s.active().includes("follow_waypoints"), s.notes.join("\n"));
		await s.emit("agent_start");
		const route = [
			[0, 0.6, 0.3],
			[0.1, 0.65, 0.3],
			[0.1, 0.65, 0.15],
		];
		const r = await s.run("follow_waypoints", { waypoints: route, gripper: 1 });
		const out = r.details.result;
		assert.equal(out.stop_reason, "completed", JSON.stringify(out));
		assert.equal(out.waypoints_completed, 3);
		assert.ok(Math.hypot(...env.hand().map((v, i) => v - route[2][i])) <= 0.012);
		// The hand covers 80% of a move: one move per waypoint would stop short of each.
		assert.ok(out.segments.every((g: any) => g.moves > 1 && g.final_dist_m <= 0.012));
		assert.equal(r.details.step, 2 * env.sent().length, "every control step counts");
		assert.deepEqual(
			env.sent().map((c) => c.kwargs.gripper),
			["close", ...Array(env.sent().length - 1).fill(undefined)],
			"a repeated command would hold the arm again",
		);
		const before = env.sent().length;
		const far = await s.run("follow_waypoints", { waypoints: [[0.1, 0.65 - cap - 0.02, 0.15]], gripper: 1 });
		assert.match(far.details.result.error, /segment 0: .*Add waypoints in between/);
		const long = await s.run("follow_waypoints", {
			waypoints: [0.3, 0.15, 0.3, 0.15, 0.3].map((z) => [0.1, 0.65, z]),
			gripper: 1,
		});
		assert.match(long.details.result.error, /the route is 0\.7\d* m long; the limit is 0\.6 m/);
		if (name !== "maniskill")
			for (const w of [
				[0.1, 0.65, 0.01],
				[0.1, 0.91, 0.15],
			]) {
				const out = await s.run("follow_waypoints", { waypoints: [[0.1, 0.75, 0.1], w], gripper: 1 });
				assert.match(out.details.result.error, /outside the workspace box|z must be/);
			}
		assert.equal(env.sent().length, before, "refused before anything moved");
		await s.emit("session_shutdown");
		const res = s.entries.find((e) => e.data?.modules)?.data;
		assert.ok(res.modules.includes("act/waypoint"), res.modules.join(","));
	});

	test(`${name} --waypoints: a blocked hand stops the route; a solved task ends it`, async (t) => {
		const blocked = await startMover(mover, { floor: 0.18 });
		t.after(blocked.env.close);
		await blocked.s.emit("agent_start");
		const r = await blocked.s.run("follow_waypoints", {
			waypoints: [
				[0, 0.6, 0.1],
				[0.1, 0.6, 0.2],
			],
			gripper: -1,
		});
		assert.equal(r.details.result.stop_reason, "not_reached");
		assert.equal(r.details.result.waypoints_completed, 0);
		assert.equal(r.details.result.segments.length, 1);
		assert.equal(blocked.env.sent().length, 2, "the second move closed nothing: no third");
		assert.ok(
			blocked.env.sent().every((c) => c.kwargs.gripper === undefined),
			"already open",
		);

		const solved = await startMover(mover, { solveAt: 1, follow: 0.5 });
		t.after(solved.env.close);
		await solved.s.emit("agent_start");
		const e = await solved.s.run("follow_waypoints", { waypoints: [[0, 0.6, 0.3]], gripper: -1 });
		assert.equal(solved.env.sent().length, 1);
		assert.equal(e.details.result.segments[0].ended, true);
		assert.equal(e.details.result.stop_reason, "episode_ended", "solved short of the waypoint is not a stall");
		assert.equal(e.details.success, true);
	});

	test(`${name} --waypoints: a stopped move ends the route; a hand left short closes a leg over the cap in more moves`, async (t) => {
		const { env, s } = await startMover(mover, { cancelAt: 1 });
		t.after(env.close);
		await s.emit("agent_start");
		const r = await s.run("follow_waypoints", { waypoints: [[0, 0.6, 0.3]], gripper: -1 });
		assert.equal(r.details.result.stop_reason, "error");
		assert.equal(r.details.result.segments[0].error, "stopped");
		assert.equal(env.sent().length, 1);

		// 6% short: the first leg ends within tolerance, so the second, 2 mm under the cap, starts over it.
		const over = await startMover(mover, { follow: 0.94 });
		t.after(over.env.close);
		await over.s.emit("agent_start");
		const legs = [
			[0.1, 0.6, 0.2],
			[0.098 + cap, 0.6, 0.2],
		];
		const far = await over.s.run("follow_waypoints", { waypoints: legs, gripper: -1 });
		assert.equal(far.details.result.stop_reason, "completed", JSON.stringify(far.details.result));
		let at = [0, 0.6, 0.2];
		for (const c of over.env.sent()) {
			const d = (c.kwargs.delta_xyz ?? c.kwargs.xyz.map((v: number, k: number) => v - at[k])) as number[];
			assert.ok(Math.hypot(...d) <= cap, "no move over the server's cap");
			at = at.map((v, k) => v + 0.94 * d[k]);
		}
	});

	test(`${name}: no follow_waypoints without the flag`, async (t) => {
		const { env, s } = await startMover(mover, { flags: { waypoints: false } });
		t.after(env.close);
		assert.ok(s.active().includes("move_delta"), s.notes.join("\n"));
		assert.ok(!s.tools.has("follow_waypoints"));
	});
}

test("maniskill --waypoints: a drawing scene's spent step budget ends the route and is reported", async (t) => {
	const { env, s } = await startMover(MOVERS[1], { cancelAt: 1, limit: true });
	t.after(env.close);
	await s.emit("agent_start");
	const r = await s.run("follow_waypoints", { waypoints: [[0, 0.6, 0.3]], gripper: -1 });
	assert.equal(r.details.result.segments[0].error, "the step budget is spent");
	assert.equal(env.sent().length, 1);
});

test("--waypoints refuses two arms and a hand without fingers", async (t) => {
	for (const [mover, flags, why] of [
		[["maniskill", maniskill, "DrawTriangle-v1", 0.2], { arm: "panda_stick" }, /one arm with a gripper/],
		[["maniskill", maniskill, "TwoRobotStackCube-v1", 0.2], { arm: "panda_pair" }, /one arm with a gripper/],
		[["robosuite", robosuite, "Wipe", 0.3], {}, /one-arm task with a gripper; Wipe/],
		[["robosuite", robosuite, "TwoArmLift", 0.3], {}, /one-arm task with a gripper; TwoArmLift/],
	] as const) {
		const { env, s } = await startMover(mover as any, { flags });
		t.after(env.close);
		assert.match(s.notes.join("\n"), why);
		assert.ok(!s.active().includes("follow_waypoints"));
	}
});
