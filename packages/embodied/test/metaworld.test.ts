import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { createServer } from "node:http";
import type { AddressInfo } from "node:net";
import { test } from "node:test";
import type { ExtensionAPI } from "@earendil-works/pi-coding-agent";
import { ground, MOVE_UNITS } from "../src/modes/units/index.ts";
import { RESULT_ENTRY } from "../src/robot.ts";
import metaworld, {
	EMPTY_WIDTH_M,
	STEP_M,
	TASKS,
	VECTORS,
	VIEW_SETUP,
	VLA_ALONE,
} from "../src/robots/metaworld/index.ts";
import { codeApiReply } from "./helpers/code-api.ts";
import { deployFlags } from "./helpers/deployment.ts";
import {
	checkDetections,
	checkPoint,
	checkSimExplore,
	f32,
	fakeEnv,
	nd,
	perceptionAnswers,
	rgb,
	withPerception,
} from "./sim-stub.ts";

type Handler = (event: any, ctx: any) => unknown;

/** A stub pi that records flags, tools and handlers; `values` override flag defaults. */
function stubPi(values: Record<string, unknown> = {}) {
	values = deployFlags(values);
	const handlers = new Map<string, Handler[]>();
	const flags: Record<string, unknown> = {};
	const tools = new Map<string, any>();
	const entries: { type: string; data: any }[] = [];
	let active: string[] = [];
	const api: Record<string, unknown> = {
		on: (name: string, fn: Handler) => handlers.set(name, [...(handlers.get(name) ?? []), fn]),
		registerFlag: (name: string, o: { default?: unknown }) => {
			flags[name] = name in values ? values[name] : o.default;
		},
		getFlag: (name: string) => flags[name],
		registerTool: (t: any) => tools.set(t.name, t),
		getAllTools: () => [...tools.values()],
		registerCommand: () => {},
		setActiveTools: (names: string[]) => {
			active = names;
		},
		getActiveTools: () => active,
		appendEntry: (type: string, data: any) => entries.push({ type, data }),
		events: { emit: () => {}, on: () => () => {} },
	};
	const pi = new Proxy(api, { get: (t, k: string) => t[k] ?? (() => {}) }) as unknown as ExtensionAPI;
	const errors: string[] = [];
	// A UI context: a failed start notifies instead of setting the process exit code.
	const ctx = {
		hasUI: true,
		ui: { notify: (msg: string) => errors.push(msg) },
		shutdown: () => {},
		sessionManager: {
			getBranch: () => [],
			getSessionFile: () => undefined,
			getSessionDir: () => undefined,
			getSessionId: () => "s",
		},
	};
	async function emit(name: string, event: Record<string, unknown> = {}) {
		for (const fn of handlers.get(name) ?? []) await fn({ type: name, ...event }, ctx);
	}
	const run = async (name: string, params: unknown) =>
		(await tools.get(name).execute("id", params, undefined, undefined, ctx)) as any;
	return { pi, flags, tools, entries, emit, run, errors, active: () => active };
}

const close = (a: number[], b: number[]) => a.every((x, k) => Math.abs(x - b[k]) < 1e-9);

test("the task table is Metaworld's MT50: 50 distinct *-v3 names, matching the env server's", () => {
	assert.equal(TASKS.length, 50);
	assert.equal(new Set(TASKS).size, 50);
	for (const t of TASKS) assert.match(t, /^[a-z-]+-v3$/);
	const server = readFileSync(
		new URL("../../../services/pi_embodied_services/robots/metaworld/env_server.py", import.meta.url),
		"utf8",
	);
	const table = server.slice(
		server.indexOf("INSTRUCTIONS: dict[str, str] = {"),
		server.indexOf("TASKS = list(INSTRUCTIONS)"),
	);
	const names = [...table.matchAll(/^ {4}"([a-z-]+-v3)": "/gm)].map((m) => m[1]);
	assert.deepEqual(names, [...TASKS]);
	// The three tasks the box runs are in the table.
	for (const t of ["reach-v3", "pick-place-v3", "button-press-v3"])
		assert.ok((TASKS as readonly string[]).includes(t));
});

test("flags: --task and --seed name the episode, --privileged is registered, nothing is active before start", () => {
	const f = stubPi();
	metaworld(f.pi);
	assert.equal(f.flags.task, "reach-v3");
	assert.equal(f.flags.seed, "0");
	assert.equal(f.flags.privileged, false);
	assert.equal(f.flags.units, "false");
	assert.ok(!("sam3" in f.flags), "SAM3's endpoint is deployment config");
	assert.deepEqual(f.active(), []);
	for (const name of [
		"view_env_state",
		"get_camera_meta",
		"segment",
		"back_project",
		"move_delta",
		"set_gripper",
		"finish",
		"act",
	])
		assert.ok(f.tools.has(name), name);
	assert.equal(f.tools.has("ground_truth_poses"), false, "registered only with --privileged at start");
});

test("tool schemas (manifests/metaworld.json): enums for the gripper command, cameras and resolutions; a 3-vector delta", () => {
	const f = stubPi();
	metaworld(f.pi);
	const schema = (name: string) => JSON.stringify(f.tools.get(name).parameters);
	assert.match(schema("move_delta"), /"enum":\["open","close"\]/);
	assert.match(schema("move_delta"), /"minItems":3,"maxItems":3/);
	assert.match(schema("set_gripper"), /"close":\{"type":"boolean"/);
	assert.deepEqual(f.tools.get("set_gripper").parameters.required, ["close"]);
	assert.equal(f.tools.get("back_project").parameters.properties.pixels, undefined, "a program-only argument");
	assert.match(f.tools.get("move_delta").description, /at most 0\.2 m per call/);
	assert.match(schema("segment"), /"enum":\["agentview","wrist"\]/);
	assert.match(schema("back_project"), /"enum":\["low","high"\]/);
	assert.match(schema("finish"), /"enum":\["success","failure"\]/);
});

test("an unknown --task fails the start closed: no tools, an error notice", async () => {
	const f = stubPi({ task: "reach-v9" });
	metaworld(f.pi);
	await f.emit("session_start");
	assert.deepEqual(f.active(), []);
	assert.match(f.errors.join("\n"), /unknown Metaworld task "reach-v9"/);
});

test("units grounding: each MV_* is one 2 cm step along the Sawyer's world axes (+y away, -x = robot-left)", () => {
	for (const unit of MOVE_UNITS) {
		const move = ground({ vectors: VECTORS, stepM: STEP_M }, unit)!;
		assert.ok(
			close(
				move.delta,
				VECTORS[unit].map((x) => x * 0.02),
			),
			`${unit} ${move.delta}`,
		);
		assert.equal(Math.hypot(...move.delta), STEP_M);
	}
	assert.deepEqual(VECTORS.MV_FWD, [0, 1, 0]);
	assert.deepEqual(VECTORS.MV_LEFT, [-1, 0, 0]);
	assert.deepEqual(VECTORS.MV_UP, [0, 0, 1]);
	assert.ok(EMPTY_WIDTH_M > 0.023 && EMPTY_WIDTH_M < 0.04, "above the empty-close pad distance, below a held puck");
});

/** What the server gives for a pixel (row 75) that shows the background. */
const FAR = [-73.99, 89.86, -32.42];

/** A fake Metaworld env server running reach-v3 seed 0, with the perception primitives when `perception`. */
async function fakeMetaworld(perception = false) {
	const obs = () => ({
		agentview: rgb(),
		wrist: rgb(),
		tcp_pos: f32([0, 0.6, 0.2]),
		gripper_width: 0.09,
		obs: f32([0]),
	});
	return fakeEnv((c) => {
		const p = perception ? perceptionAnswers(c) : undefined;
		if (p !== undefined) return p;
		if (c.method === "env.get_env_meta") {
			const meta = {
				task: "reach-v3",
				seed: 0,
				metaworld: "3.1.1",
				workspace: { min: [0, 0, 0], max: [1, 1, 1] },
				...VIEW_SETUP,
			};
			return perception ? withPerception(meta) : meta;
		}
		if (c.method === "env.reset") return [obs(), {}];
		if (c.method === "env.state")
			return {
				tcp_pos: [0.1, 0.5, 0.3],
				gripper_width: 0.03,
				gripper_command: "close",
				success_once: true,
				info: { success: true },
			};
		if (c.method === "env.render_camera") return rgb();
		if (c.method === "env.get_task_language") return "reach the goal";
		if (c.method === "env.back_project")
			return c.kwargs.pixels
				? c.kwargs.pixels.map(() => [1, 1, 1])
				: {
						camera: "agentview",
						resolution: "low",
						pixel: [3, 4],
						world_xyz: c.kwargs.row === 75 ? FAR : [1, 1, 1],
					};
		if (c.method === "env.segment")
			return { found: true, camera: "agentview", world_xyz: [1, 1, 1], mask: [[true]], overlay_png_base64: "AAAA" };
		if (["env.push", "env.pull", "env.pick", "env.place"].includes(c.method)) {
			const frame = (success: boolean) => ({ ...obs(), action: f32([0, 0, 0, 1]), success });
			return {
				name: c.method.slice(4),
				status: "solved",
				legs: [{ to: "lift", gripper: "close", final_dist_m: 0 }],
				waypoints: { lift: [0, 0.6, 0.15] },
				gripper: "close",
				gripper_width: 0.05,
				steps_used: 2,
				frames: [frame(false), frame(true)],
				info: { success: true },
			};
		}
		if (c.method === "env.set_gripper" || c.method === "env.move_delta") {
			const frame = { ...obs(), action: f32([0, 0, 0, 1]), success: false };
			return {
				ok: true,
				final_tcp_pos: [0, 0.6, 0.2],
				final_error_m: 0,
				moved_m: [0, 0, 0],
				gripper: "close",
				gripper_width: 0.03,
				steps_used: 2,
				frames: [frame, frame],
				info: { success: false },
			};
		}
		return undefined;
	});
}

test("--vla-alone pi0: the first prompt runs Pi0.5 as RLinf's reference evaluation does, asks no model, and records planner vla", async (t) => {
	// A fake env that counts raw steps and succeeds once `solveAt` policy actions ran (the 15 settle steps are no policy's).
	const sim = async (solveAt?: number) => {
		let steps = 0;
		const solved = () => solveAt !== undefined && steps - VLA_ALONE.settle >= solveAt;
		const frame = () => ({
			agentview: rgb(),
			wrist: rgb(),
			tcp_pos: f32([0, 0.6, 0.2]),
			gripper_width: 0.09,
			obs: f32([0]),
		});
		return fakeEnv((c) => {
			if (c.method === "env.get_env_meta")
				return {
					task: "reach-v3",
					seed: 0,
					metaworld: "3.1.1",
					workspace: { min: [0, 0, 0], max: [1, 1, 1] },
					...VIEW_SETUP,
				};
			if (c.method === "env.reset") return [frame(), {}];
			if (c.method === "env.get_task_language") return "reach the goal";
			if (c.method === "env.vla_obs")
				return { image: rgb(480, 480), state: f32([0, 0.6, 0.2, 1]), instruction: "Reach a goal position" };
			if (c.method === "env.chunk_step") {
				const n = (c.args[0] as { shape: number[] }).shape[0];
				const frames = [];
				const terms: number[] = [];
				for (let k = 0; k < n; k++) {
					steps++;
					frames.push(frame());
					terms.push(solved() ? 1 : 0);
					if (solved()) break;
				}
				const flags = nd("bool", [terms.length], Buffer.from(Uint8Array.from(terms)));
				return [
					frames,
					f32(terms),
					flags,
					nd("bool", [terms.length], Buffer.alloc(terms.length)),
					{ success: solved() },
				];
			}
			return undefined;
		});
	};
	// A fake Pi0.5 server: `embodiment` is what vla.info answers; every predict returns five 4-D actions.
	const policy = (embodiment?: string) =>
		fakeEnv((c) => {
			if (c.method === "healthz") return { status: "ok", service: "pi05-vla" };
			if (c.method === "vla.info") {
				if (!embodiment) throw new Error("unknown method vla.info");
				return { embodiment, config_name: "pi05_metaworld", action_dim: 4, action_chunk: 5 };
			}
			if (c.method === "vla.predict")
				return nd("float32", [1, 5, 4], Buffer.from(Float32Array.from(Array(20).fill(0.5)).buffer));
			return undefined;
		});
	const run = async (
		solveAt: number | undefined,
		values: Record<string, unknown> = {},
		embodiment: string | null = "metaworld",
	) => {
		const env = await sim(solveAt);
		t.after(env.close);
		const vla = await policy(embodiment ?? undefined);
		t.after(vla.close);
		const s = stubPi({
			"env-url": env.url,
			task: "reach-v3",
			seed: "0",
			metaworld_vla: vla.url,
			"vla-alone": "pi0",
			...values,
		});
		metaworld(s.pi);
		await s.emit("session_start");
		process.exitCode = undefined;
		const log = console.error;
		console.error = () => {};
		try {
			await s.emit("input", { text: "Solve the task.", source: "interactive" });
			// A second prompt runs nothing more.
			await s.emit("input", { text: "again", source: "interactive" });
			await s.emit("session_shutdown");
		} finally {
			console.error = log;
		}
		process.exitCode = undefined;
		const chunks = env.calls.filter((c) => c.method === "env.chunk_step").map((c) => (c.args[0] as any).shape[0]);
		return { s, env, vla, chunks, result: s.entries.find((e) => e.type === "robot_result")?.data };
	};
	// Success at the twelfth policy action: 15 settle steps, then chunks of five, the third stopped by the env.
	const solved = await run(12);
	assert.match(solved.s.errors[0] ?? "", /^vla-alone pi0: \{"skill":"pi0"/);
	assert.deepEqual(solved.chunks, [15, 5, 5, 5]);
	const sent = solved.vla.calls.find((c) => c.method === "vla.predict")!.args as any[];
	assert.deepEqual(sent[0].main_images.shape, [1, 480, 480, 3]);
	assert.deepEqual(sent[0].states.shape, [1, 4]);
	assert.deepEqual([sent[0].wrist_images, sent[0].extra_view_images], [null, null]);
	// The training prompt of the task, not the planner's instruction.
	assert.deepEqual(sent[0].task_descriptions, ["Reach a goal position"]);
	assert.equal(sent[1].mode, "eval");
	assert.equal(typeof sent[1].seed, "number");
	assert.equal(solved.result.planner, "vla");
	assert.equal(solved.result.turns, 0);
	assert.equal(solved.result.success, true);
	assert.equal(solved.result.env_error, false);
	assert.deepEqual(solved.result.vla, { pi0: "pi05-vla" });
	const { vla_seeds, ...rest } = solved.result.vla_alone;
	assert.deepEqual(rest, {
		skill: "pi0",
		tool: "pi0",
		instruction: "Reach a goal position",
		steps_budget: 160,
		settle_steps: 15,
		env_steps: 12,
		chunks: 3,
		success: true,
	});
	assert.equal(vla_seeds.length, 3);
	// The default budget is the reference evaluation's 160 actions; --vla-alone-steps cuts the last chunk.
	const spent = await run(undefined, { "vla-alone-steps": "8" });
	assert.deepEqual(spent.chunks, [15, 5, 3]);
	assert.equal(spent.result.success, false);
	assert.equal(spent.result.vla_alone.env_steps, 8);
	const full = await run(undefined);
	assert.equal(full.result.vla_alone.env_steps, 160);
	assert.equal(full.result.vla_alone.chunks, 32);
	// A Pi0.5 server holding another policy (LIBERO's), or one from before vla.info: an env_error, no action runs.
	for (const [embodiment, why] of [
		["libero", /holds the libero policy, not metaworld's/],
		[null, /holds the unnamed \(a server without vla\.info\) policy/],
	] as const) {
		const wrong = await run(undefined, {}, embodiment);
		assert.deepEqual(wrong.chunks, []);
		assert.equal(wrong.result.env_error, true);
		assert.match(JSON.stringify(wrong.result), why);
	}
	// No server at services.metaworld_vla: the start is refused before the simulator is asked for anything.
	const env = await sim();
	t.after(env.close);
	const s = stubPi({ "env-url": env.url, task: "reach-v3", metaworld_vla: "http://127.0.0.1:9", "vla-alone": "pi0" });
	metaworld(s.pi);
	await s.emit("session_start");
	process.exitCode = undefined;
	assert.match(s.errors.join("\n"), /--vla-alone pi0: the pi0 server is unreachable at http:\/\/127\.0\.0\.1:9/);
	assert.deepEqual(env.calls, []);
	await s.emit("session_shutdown");
});

test("memory and exploration: reset restarts the seeded layout, the cell is metaworld_<task>_s<seed>", async (t) => {
	const env = await fakeMetaworld();
	t.after(env.close);
	await checkSimExplore({
		load: metaworld,
		values: { "env-url": env.url, task: "reach-v3", seed: "0" },
		tag: "metaworld_reach-v3_s0",
		resets: () => env.calls.filter((c) => c.method === "env.reset").length,
		observe: "view_env_state",
		distil: true,
	});
});

test("segment, back_project and set_gripper run the env server's methods with the manifest's parameters", async (t) => {
	const env = await fakeMetaworld();
	t.after(env.close);
	const s = stubPi({ "env-url": env.url, task: "reach-v3" });
	metaworld(s.pi);
	await s.emit("session_start");
	process.exitCode = undefined;
	const r = await s.run("segment", { prompt: "puck", resolution: "high" });
	assert.deepEqual(env.calls.find((c) => c.method === "env.segment")!.kwargs, { prompt: "puck", resolution: "high" });
	assert.deepEqual(r.details.world_xyz, [1, 1, 1]);
	assert.equal(r.details.mask, undefined);
	assert.deepEqual(
		r.content.map((c: { type: string }) => c.type),
		["text", "image"],
	);
	const b = await s.run("back_project", { row_range: [1, 5], col_range: [2, 6] });
	assert.deepEqual(env.calls.find((c) => c.method === "env.back_project")!.kwargs, {
		row_range: [1, 5],
		col_range: [2, 6],
	});
	assert.deepEqual(b.details.world_xyz, [1, 1, 1]);
	assert.equal(b.details.note, undefined);
	const far = await s.run("back_project", { row: 75, col: 198 });
	assert.deepEqual(far.details.world_xyz, FAR, "the point itself is still given");
	assert.match(far.details.note, /well outside the workspace: the pixel shows the floor or the background/);
	const g = await s.run("set_gripper", { close: true });
	assert.deepEqual(env.calls.find((c) => c.method === "env.set_gripper")!.kwargs, { close: true });
	assert.equal(g.details.result.gripper, "close");
	assert.equal(g.details.step, 2, "every control step the server ran");
	// 0.8 - 0.6 is a little more than 0.2: a move exactly at the limit is sent.
	await s.run("move_delta", { delta_xyz: [0.8 - 0.6, 0, 0] });
	assert.equal(env.calls.filter((c) => c.method === "env.move_delta").length, 1);
});

test("--scripted: push, pull, pick and place run on the env server, count its steps and latch its success", async (t) => {
	const env = await fakeMetaworld();
	t.after(env.close);
	const names = ["push", "pull", "pick", "place"];
	const off = stubPi({ "env-url": env.url, task: "reach-v3" });
	metaworld(off.pi);
	await off.emit("session_start");
	process.exitCode = undefined;
	assert.ok(!off.active().some((n) => names.includes(n)), off.active().join(","));
	const s = stubPi({ "env-url": env.url, task: "reach-v3", scripted: true });
	metaworld(s.pi);
	await s.emit("session_start");
	process.exitCode = undefined;
	assert.deepEqual(
		names.filter((n) => s.active().includes(n)),
		names,
	);
	await s.emit("agent_start");
	const r = await s.run("pick", { point: [0, 0.6, 0.05], hover: 0.1 });
	assert.deepEqual(env.calls.find((c) => c.method === "env.pick")!.kwargs, { point: [0, 0.6, 0.05], hover: 0.1 });
	assert.deepEqual(r.details.result, {
		name: "pick",
		status: "solved",
		legs: [{ to: "lift", gripper: "close", final_dist_m: 0 }],
		waypoints: { lift: [0, 0.6, 0.15] },
		gripper: "close",
		env_steps: 2,
	});
	assert.equal(r.details.step, 2, "every control step the server ran");
	const again = await s.run("place", { point: [0, 0.6, 0.05] });
	assert.match(again.details.result.error, /already solved/);
	assert.ok(!env.calls.some((c) => c.method === "env.place"), "a solved task runs nothing");
	await s.emit("session_shutdown");
	const res = s.entries.find((e) => e.type === RESULT_ENTRY)?.data;
	assert.equal(res.success, true);
	assert.ok(res.modules.includes("exec/primitive"), res.modules.join(","));
});

test("--units with --units-verify=true: the lift before the finish check says it is one, a model's own move does not", async (t) => {
	const env = await fakeMetaworld();
	t.after(env.close);
	const s = stubPi({ "env-url": env.url, task: "reach-v3", units: "true", "units-verify": "true" });
	metaworld(s.pi);
	await s.emit("session_start");
	process.exitCode = undefined;
	const moves = () => env.calls.filter((c) => c.method === "env.move_delta");
	await s.run("act", { unit: "MV_UP", n: 2 });
	// A model cannot make its move one: `retreat` is not act's to pass on, and the move runs without it.
	const before = moves().length;
	await s.run("act", { unit: "MV_UP", retreat: true });
	const own = moves();
	assert.equal(own.length, before + 1);
	assert.ok(own.every((c) => !("retreat" in c.kwargs)));
	// The fake server answers every move with a closed gripper: opened again, the finish check lifts it
	// (this stub has no verifier model: the claim's own result is not asserted).
	await s.run("act", { unit: "RELEASE" });
	const sent = moves().length;
	await s.emit("tool_call", { toolName: "finish", input: { status: "success", summary: "" } });
	const lifted = moves().slice(sent);
	// The fake server reports no travel, which ends the lift at its first call.
	assert.equal(lifted.length, 1);
	for (const c of lifted) {
		const [dx, dy, dz] = c.kwargs.delta_xyz as number[];
		assert.deepEqual([c.kwargs.retreat, "gripper" in c.kwargs, dx, dy], [true, false, 0, 0]);
		assert.ok(dz > 0);
	}
});

test("--detections / --unidepth: the env server's perception primitives; detect locates the centroid through the server's depth", async (t) => {
	const env = await fakeMetaworld(true);
	t.after(env.close);
	const s = await checkDetections({
		load: metaworld,
		values: { "env-url": env.url, task: "reach-v3" },
		calls: env.calls,
		camera: "wrist",
	});
	const r = await s.run("detect", { prompt: "puck" });
	assert.deepEqual(r.details.detections[0].centroid_world_xyz, [1, 1, 1]);
});

test("--point: Molmo on the current images; the pixel's world xyz where the robot has depth", async (t) => {
	const env = await fakeMetaworld(true);
	t.after(env.close);
	const { one } = await checkPoint({
		load: metaworld,
		values: { "env-url": env.url, task: "reach-v3" },
		url: env.url,
		calls: env.calls,
		cameras: ["agentview", "wrist"],
	});
	assert.deepEqual(one.details.world_xyz, [1, 1, 1]);
});

/** A fake Metaworld env server (`--env`): reach-v3 seed 0, and a `code.run` that reports `run`'s fields. */
async function fakeCodeEnv(run: Record<string, unknown>) {
	const calls: { method: string; kwargs: Record<string, unknown> }[] = [];
	const nd = (dtype: string, shape: number[], data: Buffer) => ({
		__ndarray__: data.toString("base64"),
		dtype,
		shape,
	});
	const f32 = (v: number[]) => nd("float32", [v.length], Buffer.from(Float32Array.from(v).buffer));
	const obs = (z: number) => ({
		agentview: nd("uint8", [2, 2, 3], Buffer.alloc(12)),
		wrist: nd("uint8", [2, 2, 3], Buffer.alloc(12)),
		tcp_pos: f32([0, 0.6, z]),
		gripper_width: 0.03,
		obs: f32(new Array(39).fill(0)),
	});
	const server = createServer((req, res) => {
		let body = "";
		req.on("data", (c) => {
			body += c;
		});
		req.on("end", () => {
			const { method, kwargs = {} } = JSON.parse(body);
			calls.push({ method, kwargs });
			let result: unknown = { ok: true };
			if (method === "code.api") result = codeApiReply("metaworld", kwargs.tier, (c) => c === "sam3");
			else if (method === "env.get_env_meta")
				result = {
					task: "reach-v3",
					seed: 0,
					metaworld: "3.1.1",
					agentview: "corner4",
					wrist: "gripperPOV",
					view_size: 256,
				};
			else if (method === "env.reset") result = [obs(0.2), { success: false }];
			else if (method === "env.get_task_language") result = "reach the red ball";
			else if (method === "code.run")
				result = {
					status: "ran",
					stdout: "",
					stderr: "",
					traceback: null,
					error: null,
					result: null,
					calls: [],
					n_calls: 2,
					move_m: 0.1,
					ms: 5,
					steps: 23,
					success: true,
					obs: obs(0.1),
					info: { success: true, success_once: true, grasp_success: true },
					gripper: "close",
					frames: [nd("uint8", [2, 4, 3], Buffer.alloc(24))],
					...run,
				};
			res.end(JSON.stringify({ ok: true, result }));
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

test("--code=true: run_code runs on the env server and its result becomes the observation and the success", async (t) => {
	const env = await fakeCodeEnv({});
	t.after(env.close);
	const s = stubPi({ "env-url": env.url, task: "reach-v3", code: "true", "code-api": "low" });
	metaworld(s.pi);
	await s.emit("session_start");
	process.exitCode = undefined;
	assert.deepEqual(s.errors, []);
	assert.deepEqual(s.active(), ["run_code", "read", "ls", "grep", "find", "write", "finish"]);
	assert.deepEqual(
		env.calls.filter((c) => c.method === "code.api").map((c) => c.kwargs.tier),
		[undefined, "low"],
		"the episode's registry, then code mode's tier",
	);
	await s.emit("agent_start");
	const r = await s.run("run_code", { code: "move_delta([0, 0, -0.1])" });
	const run = env.calls.find((c) => c.method === "code.run")!;
	assert.equal(run.kwargs.tier, "low");
	assert.equal(r.details.status, "ran");
	assert.equal(r.details.success, true);
	assert.equal(r.details.step, 23, "the run's control steps");
	assert.deepEqual(r.details.state.tcp_pos, [0, 0.6, 0.1], "the run's new observation");
	assert.equal(r.details.state.gripper_command, "close");
	assert.equal(r.details.state.grasp_success, true);
	assert.deepEqual(
		r.content.map((c: { type: string }) => c.type),
		["text", "text", "image", "image"],
	);
	// The episode is solved: the next program is refused, as the motion tools refuse.
	const again = await s.run("run_code", { code: "state()" });
	assert.match(again.content[0].text, /already solved/);
	assert.equal(env.calls.filter((c) => c.method === "code.run").length, 1);
	await s.run("finish", { status: "success", summary: "reached" });
	await s.emit("agent_end", { messages: [] });
	const result = s.entries.find((e) => e.type === "robot_result")?.data;
	assert.equal(result.success, true);
	assert.equal(result.env_steps, 23);
	assert.equal(result.code, "true");
	assert.equal(result.code_api, "low");
});

test("fresh observation reads server state and both cameras after an unacknowledged world change", async (t) => {
	const env = await fakeMetaworld();
	t.after(env.close);
	const s = stubPi({ "env-url": env.url, task: "reach-v3" });
	metaworld(s.pi);
	await s.emit("session_start");
	assert.deepEqual(s.errors, []);
	const cached = await s.run("view_env_state", {});
	assert.equal(cached.details.result.refreshed, false);
	assert.equal(env.calls.filter((c) => c.method === "env.state").length, 0);
	const fresh = await s.run("view_env_state", { fresh: true });
	assert.equal(fresh.details.result.refreshed, true);
	assert.equal(fresh.details.success, true);
	assert.equal(fresh.details.state.gripper_command, "close");
	assert.ok(fresh.details.state.tcp_pos.every((v: number, i: number) => Math.abs(v - [0.1, 0.5, 0.3][i]) < 1e-6));
	assert.equal(fresh.content.filter((c: { type: string }) => c.type === "image").length, 2);
	assert.deepEqual(
		env.calls.filter((c) => c.method === "env.render_camera").map((c) => c.kwargs.camera_name),
		["agentview", "wrist"],
	);
});
