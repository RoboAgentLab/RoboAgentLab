import assert from "node:assert/strict";
import {
	chmodSync,
	existsSync,
	mkdirSync,
	mkdtempSync,
	readdirSync,
	readFileSync,
	rmSync,
	writeFileSync,
} from "node:fs";
import { createServer, type Server } from "node:http";
import type { AddressInfo } from "node:net";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { test } from "node:test";
import type { ExtensionAPI } from "@earendil-works/pi-coding-agent";
import { loadRegistry } from "../src/infra/modules/index.ts";
import { cellOf } from "../src/infra/modules/run.ts";
import { encodePng } from "../src/infra/png.ts";
import { TOUCH_MODULE, TOUCH_TOOL, touchPrompt } from "../src/primitives/touch.ts";
import { RESULT_ENTRY, toolSections } from "../src/robot.ts";
import { generateFlashPlan } from "../src/robots/libero/flash-generate.ts";
import libero, { GUIDES, packDepth, renderRpent, unpackDepth, vlaAloneSteps } from "../src/robots/libero/index.ts";
import { codeApiReply } from "./helpers/code-api.ts";
import { deployFlags } from "./helpers/deployment.ts";
import { fakeIk } from "./helpers/fake-ik.ts";

type Handler = (event: any, ctx: any) => unknown;
const src = (path: string) => readFileSync(new URL(`../src/robots/libero/${path}`, import.meta.url), "utf8");
const FIXTURE = JSON.parse(readFileSync(new URL("./fixtures/libero-rpent-prompt.json", import.meta.url), "utf8"));

/** A stub pi that runs handlers in registration order; like pi, it activates only registered tools. */
function stubPi(values: Record<string, unknown>, cwd: string) {
	values = deployFlags(values);
	const handlers = new Map<string, Handler[]>();
	const flags: Record<string, unknown> = {};
	const tools = new Map<string, any>();
	const entries: { type: string; data: any }[] = [];
	let active: string[] = [];
	/** What the robot told the user (ctx.ui.notify). */
	const notices: string[] = [];
	const api: Record<string, unknown> = {
		on: (name: string, fn: Handler) => handlers.set(name, [...(handlers.get(name) ?? []), fn]),
		registerFlag: (name: string, o: { default?: unknown }) => {
			flags[name] = name in values ? values[name] : o.default;
		},
		getFlag: (name: string) => flags[name],
		registerTool: (t: any) => tools.set(t.name, t),
		getAllTools: () => [...tools.values()],
		setActiveTools: (names: string[]) => {
			active = names.filter((n) => tools.has(n) || ["read", "ls", "grep", "find", "write"].includes(n));
		},
		getActiveTools: () => active,
		appendEntry: (type: string, data: any) => entries.push({ type, data }),
		events: { emit: () => {}, on: () => () => {} },
	};
	const pi = new Proxy(api, { get: (t, k: string) => t[k] ?? (() => {}) }) as unknown as ExtensionAPI;
	const ctx = {
		hasUI: true,
		cwd,
		ui: { notify: (m: string) => notices.push(m) },
		shutdown: () => {},
		abort: () => {},
		sessionManager: {
			getBranch: () => [],
			getSessionDir: () => (values.noSessionDir ? "" : cwd),
			getSessionFile: () => undefined,
			getSessionId: () => "s",
		},
		...(values.ctx as object | undefined),
	};
	async function emit(name: string, event: Record<string, unknown> = {}) {
		let result: any;
		for (const fn of handlers.get(name) ?? []) result = (await fn({ type: name, ...event }, ctx)) ?? result;
		return result;
	}
	const run = async (name: string, params: unknown) =>
		(await tools.get(name).execute("id", params, undefined, undefined, ctx)) as any;
	return { pi, flags, tools, entries, notices, emit, run, active: () => active };
}

const nd = (dtype: string, shape: number[], data: Buffer) => ({ __ndarray__: data.toString("base64"), dtype, shape });
const f32 = (v: number[], shape = [v.length]) => nd("float32", shape, Buffer.from(Float32Array.from(v).buffer));

const stop = (server: Server) => () => {
	server.closeAllConnections();
	server.close();
};

async function listen(server: Server) {
	// The client keeps connections alive; a server closing an idle one (Node's 5 s default) while the
	// next call reuses it is an ECONNRESET, and 1024 renders under a loaded test run leave such gaps.
	server.keepAliveTimeout = 120_000;
	await new Promise<void>((r) => server.listen(0, "127.0.0.1", r));
	return `http://127.0.0.1:${(server.address() as AddressInfo).port}`;
}

/**
 * A fake LIBERO env server: the eef moves by action * 0.05 per step, and every camera sees a flat
 * surface whose depth grows 0.1 m per env step, so a past state's world map differs from the current one.
 * It also stands in for the Pi0.5 server: `vla.predict` answers a chunk of `chunk` zero actions, and
 * `env.chunk_step` reports LIBERO's success at env step `successAt` (never without it). With `touch` it reads touch as
 * a server started with --touch does: its meta says so, `env.get_state` carries the summary, `env.touch_state` and its
 * privileged twin answer, and its code API has the `tactile` capability.
 */
async function fakeEnv(o: { chunk?: number; successAt?: number; touch?: boolean; record?: boolean } = {}) {
	const s = { steps: 0, eef: [0, 0, 1] };
	const calls: string[] = [];
	const kwargsOf: Record<string, Record<string, unknown>> = {};
	// The recorder takes the 256 px images the real server returns.
	const px = o.record ? 256 : 4;
	const obs = () => ({
		main_images: nd("uint8", [px, px, 3], Buffer.alloc(px * px * 3)),
		wrist_images: nd("uint8", [px, px, 3], Buffer.alloc(px * px * 3)),
		states: f32([...s.eef, 0, 0, 0, 0.02, -0.02]),
	});
	const server = createServer((req, res) => {
		let body = "";
		req.on("data", (c) => {
			body += c;
		});
		req.on("end", () => {
			const { method, args = [], kwargs = {} } = JSON.parse(body);
			calls.push(method);
			kwargsOf[method] = kwargs;
			let result: unknown = { status: "ok" };
			// The capabilities a session here has: SAM 3 (its fake answers), and touch when the server reads it.
			if (method === "code.api")
				result = codeApiReply(
					"libero",
					kwargs.tier,
					(c) => c === "sam3" || c === "detections" || (o.touch === true && c === "tactile"),
				);
			else if (method === "env.get_env_meta") result = o.touch ? { touch: true } : {};
			else if (method === "env.get_state" && o.touch) result = { eef_pos: s.eef, touch: TOUCH_SUMMARY };
			else if (method === "env.touch_state" && o.touch) result = TOUCH;
			else if (method === "env.touch_state_privileged" && o.touch)
				result = { ...TOUCH, pads: TOUCH.pads.map((p) => ({ ...p, touching: ["akita_black_bowl_1_g0"] })) };
			else if (method === "code.run")
				result = {
					...{ status: "ran", stdout: "", stderr: "", result: null, calls: [], n_calls: 1, steps: 1 },
					// A program of three env steps that solves the task, kept for the recorder.
					...(o.record
						? { steps: 3, success: true, success_step: 3, recorded: { steps: 3, complete: true } }
						: {}),
				};
			else if (method === "code.preflight" && o.record) result = { isolated: true, error: null, record: true };
			else if (method === "code.recorded" && o.record)
				result = [0, 1, 2].map((k) => ({
					action: f32(new Array(7).fill(k)),
					obs: obs(),
					reward: k === 2 ? 1 : 0,
					terminated: k === 2,
					truncated: false,
				}));
			else if (method === "env.reset") {
				s.steps = 0;
				s.eef = [0, 0, 1];
				result = [obs(), {}];
			} else if (method === "env.get_task_language") result = "put the black bowl on the stove";
			else if (method === "env.raw_obs")
				result = {
					robot0_eef_pos: f32(s.eef),
					robot0_eef_quat: f32([1, 0, 0, 0]),
					robot0_gripper_qpos: f32([0.02, -0.02]),
					akita_black_bowl_1_pos: f32([0.1, 0.1, 0.9]),
				};
			else if (method === "env.render_camera") {
				const n = kwargs.height as number;
				const rgb = Buffer.alloc(n * n * 3, 40 + s.steps);
				result = kwargs.depth
					? [nd("uint8", [n, n, 3], rgb), f32(new Array(n * n).fill(1 + 0.1 * s.steps), [n, n])]
					: nd("uint8", [n, n, 3], rgb);
			} else if (method === "env.get_camera_meta") {
				const n = kwargs.height as number;
				result = {
					intrinsic_K: [
						[n / 2, 0, n / 2],
						[0, n / 2, n / 2],
						[0, 0, 1],
					],
					extrinsic_cam2world: [
						[1, 0, 0, 0],
						[0, 1, 0, 0],
						[0, 0, 1, 0],
						[0, 0, 0, 1],
					],
				};
			} else if (method === "env.step") {
				const a = (args[0] as { __ndarray__: string }).__ndarray__;
				const act = Array.from(new Float32Array(Uint8Array.from(Buffer.from(a, "base64")).buffer));
				s.eef = s.eef.map((v, i) => v + act[i] * 0.05);
				s.steps++;
				result = [obs(), 0, false, false, {}];
			} else if (method === "vla.predict") {
				const n = o.chunk ?? 5;
				result = f32(new Array(n * 7).fill(0), [1, n, 7]);
			} else if (method === "env.chunk_step") {
				const [n] = (args[0] as { shape: number[] }).shape;
				const term: number[] = [];
				for (let i = 0; i < n; i++) term.push(++s.steps >= (o.successAt ?? Infinity) ? 1 : 0);
				const zeros = new Array(n).fill(0);
				result = [Array.from({ length: n }, obs), f32(zeros), f32(term), f32(zeros), {}];
			} else if (method === "env.push" || method === "env.pull") {
				// The server's scripted path (utils/primitives.py over move_delta, tested in Python): two env steps
				// here, each returned for pi's video and recorder.
				const transitions = [0, 1].map(() => {
					s.steps++;
					return {
						action: f32([0, 0, 0, 0, 0, 0, 1]),
						obs: obs(),
						reward: 0,
						terminated: false,
						truncated: false,
					};
				});
				result = {
					name: method.slice(4),
					eef_pos: s.eef,
					steps_used: transitions.length,
					terminated: false,
					truncated: false,
					status: "done",
					legs: [{ to: "end", gripper: "close", final_dist_m: 0 }],
					waypoints: { end: [0.1, 0, 0.9] },
					...(kwargs.tool_call ? { transitions } : {}),
				};
			} else if (method === "env.move_to") {
				// The server's servo: one env step per 2.5 cm, each returned for pi's video and recorder.
				const target = kwargs.xyz as number[];
				const transitions = [];
				while (Math.hypot(...target.map((v, i) => v - s.eef[i])) > 0.012 && transitions.length < 80) {
					const act = target.map((v, i) => Math.max(-0.5, Math.min(0.5, (v - s.eef[i]) / 0.05)));
					s.eef = s.eef.map((v, i) => v + act[i] * 0.05);
					s.steps++;
					transitions.push({
						action: f32([...act, 0, 0, 0, -1]),
						obs: obs(),
						reward: 0,
						terminated: false,
						truncated: false,
					});
				}
				result = {
					name: "move_to",
					eef_pos: s.eef,
					final_dist_m: 0,
					steps_used: transitions.length,
					...(kwargs.tool_call ? { transitions } : {}),
				};
			}
			res.end(JSON.stringify({ ok: true, result }));
		});
	});
	return { url: await listen(server), calls, kwargsOf, state: s, close: stop(server) };
}

/** The summary a LIBERO env server under --touch puts in its get_state, and what its touch_state answers. */
const TOUCH_SUMMARY = {
	pads: [
		{ pad: "finger1", in_contact: true, normal_N: 12.5 },
		{ pad: "finger2", in_contact: false, normal_N: 0 },
	],
	wrist_force_N: 6.9,
};
const TOUCH = {
	pads: [
		{
			pad: "finger1",
			geom: "gripper0_finger1_pad_collision",
			in_contact: true,
			normal_N: 12.5,
			tangential_N: 0.7,
			contacts: 2,
		},
		{
			pad: "finger2",
			geom: "gripper0_finger2_pad_collision",
			in_contact: false,
			normal_N: 0,
			tangential_N: 0,
			contacts: 0,
		},
	],
	wrist: { force_N: [0.4, -0.1, 6.9], torque_Nm: [0, 0.03, 0], frame: "gripper0_ft_frame" },
};

/** A fake SAM3 server whose mask is the 100x100 square at rows/cols 400-500. */
async function fakeSam3() {
	const mask = Buffer.alloc(1024 * 1024 * 3);
	for (let r = 400; r < 500; r++) mask.fill(255, (r * 1024 + 400) * 3, (r * 1024 + 500) * 3);
	const png = encodePng(mask, 1024, 1024).toString("base64");
	const server = createServer((req, res) => {
		req.resume();
		req.on("end", () =>
			res.end(
				JSON.stringify({
					ok: true,
					result: { found: true, score: 0.8, box: [400, 400, 500, 500], mask_png_base64: png },
				}),
			),
		);
	});
	return { url: await listen(server), close: stop(server) };
}

/** A LIBERO session on the fake servers with a local memory corpus; `values` add flags. */
async function session(
	t: { after: (fn: () => void) => void },
	values: Record<string, unknown> = {},
	fake: Parameters<typeof fakeEnv>[0] = {},
) {
	const [env, sam3] = [await fakeEnv(fake), await fakeSam3()];
	t.after(env.close);
	t.after(sam3.close);
	const root = mkdtempSync(join(tmpdir(), "libero-prompt-"));
	const [memoryDir, out] = [join(root, "memory"), join(root, "out")];
	mkdirSync(memoryDir);
	writeFileSync(join(memoryDir, "MEMORY.md"), "# index\n");
	const s = stubPi(
		{
			"env-url": env.url,
			sam3: sam3.url,
			// Any server that answers healthz stands in for Pi0.5: the RPent prompt describes the pi0 tools.
			vla: sam3.url,
			suite: "libero_10_task",
			task: "2",
			"memory-profile": "local",
			"memory-dir": memoryDir,
			"output-dir": out,
			...values,
			// `vla: "env"`: the fake env server answers Pi0.5's vla.predict too.
			...(values.vla === "env" ? { vla: env.url } : {}),
		},
		root,
	);
	libero(s.pi);
	await s.emit("session_start");
	return { ...s, env, out, memoryDir, steps: join(out, "10_task_t2_s0_steps") };
}

const text = (r: any) => JSON.parse(r.content[0].text);
const phrases = (group: Record<string, string[]>) => Object.entries(group).flatMap(([k, v]) => v.map((p) => [k, p]));
function assertPhrases(prompt: string, ...groups: Record<string, string[]>[]) {
	for (const [section, phrase] of groups.flatMap(phrases))
		assert.ok(prompt.includes(phrase), `${section}: missing ${JSON.stringify(phrase)}`);
}
/** Every tool a LIBERO session can mount, as the prompts' `[tool:x]` blocks name them. */
const ALL = [
	...new Set(
		src("SYSTEM.md")
			.concat(src("explore.md"))
			.match(/(?<=\[tool:)[\w|]+/g)!
			.flatMap((m) => m.split("|")),
	),
	// RPent's prompts are the perception-isolated ones: --privileged's tool is not among them.
].filter((n) => n !== "ground_truth_poses");

test("the RPent evaluate prompt keeps every original section's key rules, for both memory profiles", () => {
	for (const profile of ["hf", "local"]) {
		const prompt = toolSections(renderRpent(src("SYSTEM.md"), profile), ALL);
		assertPhrases(prompt, FIXTURE.evaluate, profile === "hf" ? FIXTURE.evaluate_hf : FIXTURE.evaluate_local);
		assert.doesNotMatch(prompt, /\[(\/)?(part|include|memory|tool):|^#\. /m);
		// The workflow is numbered in order: nine steps with the HF profile, eight with the local one.
		const steps = [...prompt.matchAll(/^(\d+)\. [A-Z]{3,}/gm)].map((m) => Number(m[1]));
		assert.deepEqual(
			steps.slice(-(profile === "hf" ? 9 : 8)),
			[...Array(profile === "hf" ? 9 : 8).keys()].map((i) => i + 1),
		);
	}
	assert.doesNotMatch(renderRpent(src("SYSTEM.md"), "hf"), /LOCAL SUITE \+ TASK \+ GLOBAL/);
	assert.doesNotMatch(renderRpent(src("SYSTEM.md"), "local"), /READ MEMORY FIRST — a general skill library/);
});

test("the RPent explore prompt and DISTIL keep theirs; explore takes evaluate's shared sections", () => {
	const prompt = toolSections(renderRpent(src("explore.md"), "local"), [...ALL, "reset"]);
	assertPhrases(prompt, FIXTURE.explore);
	assert.doesNotMatch(prompt, /SINGLE ATTEMPT, NO RESET|READ EACH AVAILABLE LOCAL MEMORY LAYER/);
	assert.doesNotMatch(prompt, /\[(\/)?(part|include|memory|tool):/);
	assertPhrases(toolSections(src("distil.md"), ALL), FIXTURE.distil);
	assert.throws(() => renderRpent("[include:nope]\n", "local"), /names no \[part:nope\]/);
});

test("without Pi0 the RPent prompt falls back to tool-neutral wording and never names it", () => {
	const tools = ALL.filter((n) => !n.startsWith("pi0"));
	for (const [file, profile] of [
		["SYSTEM.md", "hf"],
		["explore.md", "local"],
	]) {
		const prompt = toolSections(renderRpent(src(file), profile), tools);
		assert.doesNotMatch(prompt, /pi0|Pi0/);
		assert.match(prompt, /grasp policy never places|re-grasp a missed grasp/);
	}
	assert.equal(toolSections("[tool:x]A[/tool:x][tool:!x]B[/tool:!x]", ["x"]), "A");
	assert.equal(toolSections("[tool:x]A[/tool:x][tool:!x]B[/tool:!x]", []), "B");
});

test("--libero-prompt defaults to rpent: the session's system prompt is the filled RPent prompt, and the result records it", async (t) => {
	const s = await session(t);
	assert.equal(s.flags["libero-prompt"], "rpent");
	const { systemPrompt } = await s.emit("before_agent_start", { systemPrompt: "base" });
	assertPhrases(systemPrompt, FIXTURE.evaluate, FIXTURE.evaluate_local);
	// Its WORKFLOW step is the only memory-reading instruction: memory's generic section is not added.
	assert.doesNotMatch(systemPrompt, /Reading memory is a required step|# Memory\nCell/);
	assert.equal(systemPrompt.split("READ EACH AVAILABLE LOCAL MEMORY LAYER FIRST").length, 2);
	assert.doesNotMatch(systemPrompt, /\{\{\w+\}\}/);
	assert.ok(systemPrompt.includes(`${GUIDES}/strict_hybrid_guide.md`));
	assert.ok(systemPrompt.includes(`${s.memoryDir}/suite/suite_libero10_<regime>_t2.md`));
	assert.match(systemPrompt, /- suite: {6}libero_10_task\n- task: {7}2\n- seed: {7}0/);
	// The guides are readable with the file tools; the state history is served by the tools only.
	const guard = async (path: string, toolName = "read") =>
		(await s.emit("tool_call", { toolName, input: { path } }))?.block ?? false;
	assert.equal(await guard(join(GUIDES, "env_calibration.md")), false);
	assert.equal(await guard(join(GUIDES, "x.md"), "write"), true);
	assert.equal(await guard(join(s.steps, "step_000", "state.json")), true);
	await s.emit("agent_start");
	await s.emit("session_shutdown");
	assert.equal(s.entries.find((e) => e.type === RESULT_ENTRY)?.data.libero_prompt, "rpent");
});

test("--scripted: push, pull, pick and place are LIBERO tools run on the env server as move_to is, and the run lists exec/primitive", async (t) => {
	const off = await session(t);
	assert.ok(!off.active().includes("push") && !off.active().includes("pull"), off.active().join(","));
	const s = await session(t, { scripted: true });
	for (const name of ["push", "pull", "pick", "place"]) assert.ok(s.active().includes(name), s.active().join(","));
	await s.emit("agent_start");
	const o = text(await s.run("push", { point: [0.1, 0, 0.9], direction: [1, 0], distance: 0.05 }));
	assert.deepEqual(s.env.kwargsOf["env.push"], {
		point: [0.1, 0, 0.9],
		direction: [1, 0],
		distance: 0.05,
		tool_call: true,
	});
	assert.deepEqual(o.result, {
		name: "push",
		final_eef_pos: [0, 0, 1],
		status: "done",
		steps_used: 2,
		legs: [{ to: "end", gripper: "close", final_dist_m: 0 }],
		waypoints: { end: [0.1, 0, 0.9] },
	});
	assert.equal(o.step, 2, "the env steps it ran count as the episode's");
	await s.emit("session_shutdown");
	const res = s.entries.find((e) => e.type === RESULT_ENTRY)?.data;
	assert.ok(res.modules.includes("exec/primitive"), res.modules.join(","));
});

test("--ik: a LIBERO run names the ik service's planner, since its env server plans the moves through it", async (t) => {
	const ik = await fakeIk("curobo");
	const s = await session(t, { ik: ik.url });
	await s.emit("agent_start");
	await s.emit("session_shutdown");
	const r = s.entries.find((e) => e.type === RESULT_ENTRY)?.data;
	assert.equal(r.ik_backend, "curobo");
	assert.ok(r.modules.includes("exec/planner:curobo"), r.modules.join(","));
});

test("--libero-prompt compact keeps the short prompt; an unknown variant fails the start", async (t) => {
	const s = await session(t, { "libero-prompt": "compact" });
	const { systemPrompt } = await s.emit("before_agent_start", { systemPrompt: "base" });
	assert.match(systemPrompt, /^You control a Franka arm in the LIBERO simulator/);
	assert.match(systemPrompt, /Task: put the black bowl on the stove/);
	assert.doesNotMatch(systemPrompt, /PROVEN LEVERS/);
	await s.emit("agent_start");
	await s.emit("session_shutdown");
	assert.equal(s.entries.find((e) => e.type === RESULT_ENTRY)?.data.libero_prompt, "compact");
	const bad = await session(t, { "libero-prompt": "long" });
	assert.deepEqual(bad.active(), []);
});

test("--memory-profile off: neither prompt reads memory, points to it or asks for the audit; no file tools", async (t) => {
	for (const variant of ["rpent", "compact"]) {
		const s = await session(t, { "libero-prompt": variant, "memory-profile": "off" });
		const { systemPrompt } = await s.emit("before_agent_start", { systemPrompt: "base" });
		assert.doesNotMatch(
			systemPrompt,
			/write_audit|see Memory|# Memory|MEMORY PROFILE|READ MEMORY FIRST|LOCAL MEMORY LAYER|MEMORY\.md|READ THE GUIDES|write the audit|\{\{\w+\}\}/,
			variant,
		);
		assert.ok(!systemPrompt.includes(s.memoryDir), variant);
		assert.match(
			systemPrompt,
			variant === "rpent" ? /call `finish`/ : /^1\. Inspect, then act\. Start with `view_env_state`\./m,
		);
		// The workflow is still numbered 1..n.
		const steps = [...systemPrompt.matchAll(/^(\d+)\. [A-Z]{3,}/gm)].map((m) => Number(m[1]));
		const workflow = steps.slice(steps.lastIndexOf(1));
		assert.deepEqual(
			workflow,
			workflow.map((_, i) => i + 1),
			variant,
		);
		assert.deepEqual(
			s.active().filter((n) => ["read", "ls", "grep", "find", "write", "write_audit"].includes(n)),
			[],
		);
		// Nothing reaches the file tools either (no guard roots: refused).
		assert.equal(
			(await s.emit("tool_call", { toolName: "read", input: { path: join(s.memoryDir, "MEMORY.md") } }))?.block,
			true,
		);
	}
	// Exploration writes memory: it cannot run without it.
	assert.deepEqual((await session(t, { explore: true, "memory-profile": "off" })).active(), []);
});

test("--explore with the RPent prompt: the robot's own prompt is empty and exploration's is RPent's explore", async (t) => {
	const s = await session(t, { explore: true });
	const { systemPrompt } = await s.emit("before_agent_start", { systemPrompt: "" });
	assertPhrases(systemPrompt, FIXTURE.explore);
	assert.match(systemPrompt, /YOU ARE AGENT 1 OF UP TO 3 ON THIS CELL/);
	assert.doesNotMatch(systemPrompt, /\{\{\w+\}\}|SINGLE ATTEMPT, NO RESET/);
});

test("state history: every state is recorded; view_env_state, back_project and segment look back by step", async (t) => {
	const s = await session(t);
	let d = text(await s.run("view_env_state", {}));
	assert.equal(d.state_step, 0);
	assert.equal(d.step, 0);
	// A read-only look at the same state records nothing new.
	assert.equal(text(await s.run("view_env_state", {})).state_step, 0);
	const before = text(await s.run("back_project", { row: 512, col: 512 }));
	assert.deepEqual(before.world_xyz, [0, 0, 1]);
	assert.equal(before.step, 0);
	d = text(await s.run("move_to", { xyz: [0.1, 0, 1] }));
	assert.equal(d.state_step, 1);
	assert.ok(d.step > 0);
	assert.deepEqual(readdirSync(s.steps).sort(), ["segments", "step_000", "step_001"]);
	assert.deepEqual(readdirSync(join(s.steps, "step_000")).sort(), [
		"agentview_depth_high.u16.gz",
		"agentview_high.png",
		"agentview_meta.json",
		"state.json",
		"wrist_depth_high.u16.gz",
		"wrist_high.png",
		"wrist_meta.json",
	]);
	// The current map has moved on; step 0's is the one the pixel was picked in.
	const now = text(await s.run("back_project", { row: 512, col: 512 }));
	assert.ok(now.world_xyz[2] > 1.1);
	const then = text(await s.run("back_project", { row: 512, col: 512, step: 0 }));
	assert.deepEqual(then.world_xyz, [0, 0, 1]);
	assert.equal(then.step, 0);
	await assert.rejects(s.run("back_project", { row: 1, col: 1, step: 0, resolution: "low" }), /keeps only the 1024/);
	const old = await s.run("view_env_state", { step: 0 });
	const o = text(old);
	assert.equal(o.state_step, 0);
	assert.equal(o.latest_state_step, 1);
	assert.equal(old.content.filter((c: any) => c.type === "image").length, 2);
	assert.equal(text(await s.run("view_camera_meta", { step: 0 })).step, 0);
	await assert.rejects(s.run("view_env_state", { step: 7 }), /step 7 is not recorded \(have 0\.\.1\)/);
	// A segment reading of step 0 is saved as segment_01.json with its overlay in step 0's record.
	const seg = text(await s.run("segment", { prompt: "the black bowl", step: 0 }));
	assert.equal(seg.step, 0);
	assert.equal(seg.segment_artifact, "segment_01.json");
	assert.deepEqual(seg.world_xyz, [-0.1221, -0.1221, 1]);
	const saved = JSON.parse(readFileSync(join(s.steps, "segments", "segment_01.json"), "utf8"));
	assert.equal(saved.mode, "text");
	assert.equal(saved.prompt, "the black bowl");
	assert.equal(saved.found, true);
	assert.ok(existsSync(join(s.steps, "step_000", "segment_overlay_01.png")));
	assert.equal(text(await s.run("segment", { point: [450, 450] })).segment_artifact, "segment_02.json");
	// flash-generate finds the readings next to the run's audit and anchors on them.
	const audit = join(s.out, "10_task_t2_s0.json");
	writeFileSync(audit, JSON.stringify({ terminated: true, task_language: "put the black bowl on the stove" }));
	writeFileSync(
		join(s.out, "10_task_t2_s0_recipe.jsonl"),
		`${JSON.stringify({ action: "move_to", xyz: [-0.05, -0.05, 1.1] })}\n`,
	);
	generateFlashPlan({ audit, recipe: join(s.out, "10_task_t2_s0_recipe.jsonl"), destination: join(s.out, "flash") });
	const anchors = JSON.parse(readFileSync(join(s.out, "flash", "10_task_t2_anchors.json"), "utf8")).anchors;
	assert.equal(anchors[0].phrase, "the black bowl");
	assert.equal(anchors[0].locator, "segment");
	// --step-history clean (default): the session's end removes the records and keeps the anchors.
	await s.emit("session_shutdown");
	assert.deepEqual(readdirSync(s.steps), ["segments"]);
	assert.equal(readdirSync(join(s.steps, "segments")).length, 2);
});

test("--step-history keep keeps an earlier episode beside the new one; off records nothing and refuses look-back", async (t) => {
	const k = await session(t, { "step-history": "keep" });
	await k.run("view_env_state", {});
	await k.run("move_to", { xyz: [0.1, 0, 1] });
	await k.emit("session_start");
	assert.deepEqual(readdirSync(k.steps), ["segments"]);
	assert.deepEqual(readdirSync(`${k.steps}.1`).sort(), ["segments", "step_000", "step_001"]);
	await k.emit("session_shutdown");
	assert.deepEqual(readdirSync(`${k.steps}.1`).sort(), ["segments", "step_000", "step_001"]);
	const o = await session(t, { "step-history": "off" });
	assert.equal(text(await o.run("view_env_state", {})).state_step, 0);
	await o.run("move_to", { xyz: [0.1, 0, 1] });
	assert.equal(existsSync(o.steps), false);
	await assert.rejects(o.run("back_project", { row: 1, col: 1, step: 0 }), /--step-history off/);
	assert.equal(text(await o.run("segment", { prompt: "the black bowl" })).segment_artifact, undefined);
	assert.deepEqual((await session(t, { "step-history": "all" })).active(), []);
});

test("without an output dir the history is a temp dir, removed at the session's end", async (t) => {
	const s = await session(t, { "output-dir": "", noSessionDir: true });
	await s.run("view_env_state", {});
	const dir = join(tmpdir(), `pi-embodied-libero-${process.pid}`);
	assert.ok(existsSync(dir));
	await s.emit("session_shutdown");
	assert.equal(existsSync(dir), false);
});

test("LIBERO's audit is a write_audit call with the cell and the latest state filled in, and Flash plans read it", async (t) => {
	const s = await session(t);
	assert.ok(s.active().includes("write_audit"));
	await s.run("view_env_state", {});
	await s.run("write_audit", {
		terminated: false,
		strategy_notes: "looked, did not move",
		memory_files_read: [],
	});
	const audit = JSON.parse(readFileSync(join(s.out, "10_task_t2_s0.json"), "utf8"));
	assert.deepEqual(
		[audit.suite, audit.task_id, audit.seed, audit.regime, audit.libero_terminated, audit.terminated],
		["libero_10_task", 2, 0, "strict_perception", false, false],
	);
	// Bug 42: the audit carries the episode's task text, so flash-generate needs no --language.
	assert.equal(audit.task_language, "put the black bowl on the stove");
	assert.ok(Array.isArray(audit.final_state.robot0_eef_pos), "final_state is the latest state");
	// Flash plan generation reads it as written (strict JSON, the suite matching the file name).
	await s.run("write_audit", { terminated: true, strategy_notes: "solved", memory_files_read: [] });
	writeFileSync(
		join(s.out, "10_task_t2_s0_recipe.jsonl"),
		`${JSON.stringify({ action: "move_to", xyz: [0, 0, 1.1] })}\n`,
	);
	const plan = generateFlashPlan({
		audit: join(s.out, "10_task_t2_s0.json"),
		recipe: join(s.out, "10_task_t2_s0_recipe.jsonl"),
		destination: join(s.out, "flash"),
	});
	assert.equal(`${plan.family}_${plan.key}`, "10_task_t2");
});

test("persisted depth round-trips within 0.1 mm; missing depth stays missing", () => {
	const depth = Float32Array.from([0.5, 1.23456, 3, Number.NaN, -1]);
	const back = unpackDepth(packDepth(depth));
	for (const i of [0, 1, 2]) assert.ok(Math.abs(back[i] - depth[i]) <= 5e-5);
	assert.ok(Number.isNaN(back[3]) && Number.isNaN(back[4]));
});

test("the motion tools run the env server's methods with the manifest's parameters; CaP-X's functions are tools too", async (t) => {
	const s = await session(t);
	const props = (name: string) => s.tools.get(name).parameters.properties;
	// manifests/libero.json: the TS tools' parameters and defaults, now the server method's.
	for (const k of ["xyz", "gripper", "tol", "step_clip", "max_steps", "action_scale", "target_yaw", "yaw_step_clip"])
		assert.ok(k in props("move_to"), `move_to.${k}`);
	assert.deepEqual(s.tools.get("move_to").parameters.required, ["xyz"]);
	assert.equal(props("set_gripper").gripper.minimum, -1);
	assert.ok("step" in props("back_project") && "step" in props("segment"), "the tools look back by step");
	for (const name of [
		"get_object_pose",
		"sample_grasp_pose",
		"goto_pose",
		"home_pose",
		"open_gripper",
		"close_gripper",
	]) {
		assert.ok(s.tools.has(name), name);
		assert.ok(!s.active().includes(name), `${name} is the high tier's (not a default tool)`);
	}
	assert.ok(!s.active().includes("preview_reach"), "requires --ik");
	const r = text(await s.run("set_gripper", { gripper: 1, steps: 8 }));
	assert.deepEqual(s.env.kwargsOf["env.set_gripper"], { gripper: 1, steps: 8, tool_call: true });
	assert.equal(r.result.name, "set_gripper");
	await s.run("rotate_pitch", { delta_pitch: 0.2 });
	assert.deepEqual(s.env.kwargsOf["env.rotate_pitch"], { delta_pitch: 0.2, tool_call: true });
	assert.ok(!s.env.calls.includes("env.step"), "no servo loop steps the env from pi");
	// The server's steps are pi's episode steps: move_to returns them and the state step advances.
	const before = text(await s.run("view_env_state", {})).step;
	const moved = text(await s.run("move_to", { xyz: [0.05, 0, 1] }));
	assert.ok(moved.step > before);
	assert.equal(moved.result.steps_used, moved.step - before);
	assert.deepEqual(moved.result.final_eef_pos, [0.05, 0, 1]);
});

test("--vla-alone pi0: the first prompt runs Pi0.5 until LIBERO's success or the suite's budget, asks no model, and records planner vla", async (t) => {
	const run = async (fake: Parameters<typeof fakeEnv>[0], values: Record<string, unknown> = {}) => {
		const s = await session(
			t,
			{ vla: "env", "vla-alone": "pi0", suite: "libero_spatial_swap", task: "0", ...values },
			fake,
		);
		const log = console.error;
		console.error = () => {};
		let handled: unknown;
		try {
			handled = await s.emit("input", { text: "Solve the task.", source: "interactive" });
			// A second prompt runs nothing more.
			await s.emit("input", { text: "again", source: "interactive" });
			await s.emit("session_shutdown");
		} finally {
			console.error = log;
		}
		const result = s.entries.find((e) => e.type === "robot_result")?.data;
		return { handled, result, chunks: s.env.calls.filter((c) => c === "env.chunk_step").length };
	};
	const solved = await run({ successAt: 12 });
	assert.deepEqual(solved.handled, { action: "handled" });
	assert.equal(solved.chunks, 3, "stops at success");
	assert.equal(solved.result.planner, "vla");
	assert.equal(solved.result.terminated, true);
	assert.equal(solved.result.turns, 0);
	assert.equal(solved.result.env_error, false);
	const { vla_seeds, ...rest } = solved.result.vla_alone;
	assert.deepEqual(rest, {
		skill: "pi0",
		tool: "pi0",
		instruction: "put the black bowl on the stove",
		// A LIBERO-Pro perturbation keeps its base suite's budget (libero_spatial: 220).
		steps_budget: 220,
		env_steps: 15,
		chunks: 3,
		success: true,
	});
	assert.equal(vla_seeds.length, 3);
	assert.ok("pi0" in solved.result.vla, "the VLA that answered is recorded");
	// The budget bounds a run that never succeeds; the last chunk is cut to what is left of it.
	const spent = await run({ chunk: 4 }, { "vla-alone-steps": "10" });
	assert.equal(spent.result.terminated, false);
	assert.equal(spent.result.vla_alone.env_steps, 10);
	assert.equal(spent.chunks, 3);
	// A suite without a standard budget needs --vla-alone-steps: the run is an env_error, not a failure.
	const unknown = await run({}, { suite: "my_suite" });
	assert.equal(unknown.result.env_error, true);
	assert.match(unknown.result.vla_alone.error, /my_suite has no standard episode length; pass --vla-alone-steps/);
});

test("--vla-alone refuses to start without its VLA: Pi0.5 off, or a name that is neither the skill nor a mounted adapter", async (t) => {
	const off = await session(t, { vla: "off", "vla-alone": "pi0" });
	const other = await session(t, { "vla-alone": "openvla" });
	process.exitCode = undefined;
	assert.deepEqual(off.active(), [], "the robot did not start");
	assert.match(off.notices.join("\n"), /--vla-alone pi0: the pi0 server is switched off/);
	assert.deepEqual(other.active(), []);
	assert.match(
		other.notices.join("\n"),
		/--vla-alone openvla runs a mounted adapter or this robot's VLA skill \(pi0\): add it to --vla-adapter/,
	);
	assert.deepEqual(
		[
			vlaAloneSteps("libero_10_task"),
			vlaAloneSteps("libero_goal"),
			vlaAloneSteps("libero_object_lan"),
			vlaAloneSteps("x"),
		],
		[520, 300, 280, 0],
	);
});

test("Pi0.5 is optional: without it the pi0 tools stay inactive and the result notes it; --require-skills pi0 refuses", async (t) => {
	const s = await session(t, { vla: "off" });
	assert.ok(s.active().includes("move_to"), "the robot started");
	assert.ok(!s.active().includes("pi0_pick") && !s.active().includes("pi0_doubled"));
	assert.doesNotMatch((await s.emit("before_agent_start", { systemPrompt: "" })).systemPrompt, /`pi0_pick`/);
	await s.emit("agent_start");
	await s.run("finish", { status: "failure", summary: "x" });
	await s.emit("agent_end", { messages: [] });
	const result = s.entries.find((e) => e.type === "robot_result")?.data;
	assert.deepEqual(result?.skills_off, { pi0: "switched off" });

	const r = await session(t, { vla: "http://127.0.0.1:9", "require-skills": "pi0" });
	process.exitCode = undefined;
	assert.deepEqual(r.active(), [], "a run that needs Pi0.5 does not start without it");
});

/** Run `fn` with console.error collected: the lines a refused start prints. */
async function quiet<T>(fn: () => Promise<T>): Promise<[T, string[]]> {
	const lines: string[] = [];
	const log = console.error;
	console.error = (line: string) => lines.push(String(line));
	try {
		return [await fn(), lines];
	} finally {
		console.error = log;
		process.exitCode = undefined;
	}
}
const tactile = (modules: string[]) => modules.filter((m) => m.startsWith("obs/tactile"));
const ABOUT_TOUCH = /state\.touch|`touch`|touch_state|wrist_force_N|\[\/?touch\]/;

test("--touch: touch_state reads the pads and the wrist, every state carries the summary, and both prompts explain it; a run without the flag has neither", async (t) => {
	for (const variant of ["rpent", "compact"]) {
		const s = await session(t, { touch: true, "libero-prompt": variant }, { touch: true });
		assert.ok(s.active().includes(TOUCH_TOOL), s.active().join(","));
		const { systemPrompt } = await s.emit("before_agent_start", { systemPrompt: "base" });
		assert.match(systemPrompt, /With touch on, (every state's `touch`|`state\.touch`) sums up what the fingers feel/);
		assert.match(systemPrompt, /compare it with its value before\s+contact rather than with zero/);
		assert.match(systemPrompt, /`touch_state` adds each pad's friction and number of\s+contacts/);
		assert.doesNotMatch(systemPrompt, /\[\/?touch\]|\[\/?tool:/);
		await s.emit("agent_start");
		const seen = text(await s.run("view_env_state", {}));
		assert.deepEqual(seen.state.touch, TOUCH_SUMMARY);
		const moved = text(await s.run("move_to", { xyz: [0, 0, 1.05], gripper: -1 }));
		assert.deepEqual(moved.state.touch, TOUCH_SUMMARY, "a motion's observation carries it too");
		assert.deepEqual(text(await s.run(TOUCH_TOOL, {})).touch, TOUCH);
		assert.ok(s.env.calls.includes("env.touch_state") && !s.env.calls.includes("env.touch_state_privileged"));
		assert.equal(text(await s.run("view_env_state", {})).step, moved.step, "touch_state stepped nothing");
		await s.emit("session_shutdown");
		const result = s.entries.find((e) => e.type === RESULT_ENTRY)?.data;
		assert.equal(result.touch, true);
		assert.equal(result.params.touch, true, "a tracked param");
		assert.deepEqual(tactile(result.modules), [TOUCH_MODULE], result.modules.join(","));
		assert.ok(!result.modules.includes("obs/sim_state"), "no object is named without --privileged");

		const off = await session(t, { "libero-prompt": variant });
		assert.ok(!off.active().includes(TOUCH_TOOL));
		const plain = (await off.emit("before_agent_start", { systemPrompt: "base" })).systemPrompt as string;
		assert.doesNotMatch(plain, ABOUT_TOUCH);
		await off.emit("agent_start");
		assert.equal("touch" in text(await off.run("view_env_state", {})).state, false);
		assert.ok(!off.env.calls.includes("env.get_state"), "no touch is read without the flag");
		await off.emit("session_shutdown");
		const offResult = off.entries.find((e) => e.type === RESULT_ENTRY)?.data;
		assert.equal(offResult.touch, false);
		assert.deepEqual(tactile(offResult.modules), []);
		// Touch is the robot's own sensing: it leaves the run's observation tier where it was.
		assert.equal(cellOf(result.modules, loadRegistry()).o, cellOf(offResult.modules, loadRegistry()).o);
	}
	assert.equal(cellOf([TOUCH_MODULE], loadRegistry()).o, "O1");
	// The explore prompt takes the same paragraph from the evaluate prompt's shared sections, or leaves it out.
	assert.doesNotMatch(renderRpent(src("explore.md"), "local"), ABOUT_TOUCH);
	assert.doesNotMatch(renderRpent(src("explore.md"), "local", src("SYSTEM.md"), true), /\[\/?touch\]/);
	assert.equal(touchPrompt("a[touch] b[/touch] c[touch]d[/touch]", true), "a b cd");
	assert.equal(touchPrompt("a[touch] b[/touch] c[touch]d[/touch]", false), "a c");

	// --privileged: the twin names what each pad touches, and the run records the simulator's knowledge.
	const priv = await session(t, { touch: true, privileged: true }, { touch: true });
	await priv.emit("agent_start");
	assert.deepEqual(
		text(await priv.run(TOUCH_TOOL, {})).touch.pads.map((p: { touching: string[] }) => p.touching),
		[["akita_black_bowl_1_g0"], ["akita_black_bowl_1_g0"]],
	);
	assert.ok(priv.env.calls.includes("env.touch_state_privileged") && !priv.env.calls.includes("env.touch_state"));
	await priv.emit("session_shutdown");
	const privResult = priv.entries.find((e) => e.type === RESULT_ENTRY)?.data;
	assert.deepEqual(tactile(privResult.modules), [TOUCH_MODULE]);
	assert.ok(privResult.modules.includes("obs/sim_state"), privResult.modules.join(","));
});

test("--touch and the LIBERO env server must agree; the server is started with --touch; the modes that show no state refuse it", async (t) => {
	for (const [touch, flags, why] of [
		[false, { touch: true }, /the env server runs without touch \(--touch asks for it\), not what the flags ask for/],
		[true, {}, /the env server runs with touch, not what the flags ask for/],
	] as const) {
		const [s, lines] = await quiet(() => session(t, flags, { touch }));
		assert.deepEqual(s.active(), []);
		assert.ok(
			[...lines, ...s.notices].some((l) => why.test(l)),
			[...lines, ...s.notices].join(" | "),
		);
		assert.ok(!s.env.calls.includes("env.reset"), "nothing was reset");
	}
	for (const [flags, why] of [
		[{ mm: "true" }, /--touch cannot run in MotorMind mode/],
		[{ units: "true" }, /--touch cannot run in pure --units mode/],
		[{ "vla-alone": "pi0" }, /--touch feeds the planner's observations, and a VLA-alone run/],
	] as const) {
		const [s, lines] = await quiet(() => session(t, { touch: true, ...flags }, { touch: true }));
		assert.deepEqual(s.active(), [], JSON.stringify(flags));
		assert.ok(
			[...lines, ...s.notices].some((l) => why.test(l)),
			[...lines, ...s.notices].join(" | "),
		);
		assert.ok(!s.env.calls.includes("env.reset"), JSON.stringify(flags));
	}
	const [both] = await quiet(() => session(t, { touch: true, units: "both" }, { touch: true }));
	assert.ok(both.active().includes(TOUCH_TOOL) && both.active().includes("act"), both.active().join(","));

	// A server this robot starts gets --touch exactly with the flag.
	const dir = mkdtempSync(join(tmpdir(), "touch-py-"));
	t.after(() => rmSync(dir, { recursive: true, force: true }));
	const py = join(dir, "python");
	writeFileSync(py, `#!/usr/bin/env bash\nprintf '%s\\n' "$@" > "${dir}/argv"\nexit 3\n`);
	chmodSync(py, 0o755);
	const saved = process.env.PI_EMBODIED_PYTHON;
	t.after(() => {
		if (saved === undefined) delete process.env.PI_EMBODIED_PYTHON;
		else process.env.PI_EMBODIED_PYTHON = saved;
	});
	process.env.PI_EMBODIED_PYTHON = py;
	for (const [flags, has] of [
		[{ touch: true }, true],
		[{}, false],
	] as const) {
		await quiet(() => session(t, { "env-url": undefined, ...flags }));
		const argv = readFileSync(join(dir, "argv"), "utf8").trimEnd().split("\n");
		assert.equal(argv.includes("--touch"), has, argv.join(" "));
		rmSync(join(dir, "argv"));
	}
});

test("--touch: a LIBERO run whose tools or code tier leave out touch_state still records the touch its observations carry", async (t) => {
	const ended = async (s: Awaited<ReturnType<typeof session>>, step: () => Promise<any>) => {
		await s.emit("agent_start");
		// The observation is the last text block (run_code puts the program's own report before it).
		const shown = (await step()).content.filter((c: { type: string }) => c.type === "text");
		const seen = JSON.parse(shown.at(-1).text);
		await s.emit("session_shutdown");
		const result = s.entries.find((e) => e.type === RESULT_ENTRY)?.data;
		return [seen.state?.touch !== undefined, tactile(result.modules)];
	};
	for (const touch of [true, false]) {
		const flags = touch ? { touch: true } : {};
		const want = [touch, touch ? [TOUCH_MODULE] : []];
		// The raw tier has no touch_state, but the observation shown after a program's run carries the summary.
		const raw = await session(t, { ...flags, code: "true", "code-api": "raw" }, { touch });
		assert.deepEqual(raw.active().includes("run_code") && !raw.active().includes(TOUCH_TOOL), true);
		const rawPrompt = (await raw.emit("before_agent_start", { systemPrompt: "base" })).systemPrompt as string;
		assert.doesNotMatch(rawPrompt, /touch_state/);
		assert.deepEqual(await ended(raw, () => raw.run("run_code", { code: "step([0] * 7)" })), want, "raw");

		// The low tier lists touch_state as a primitive only with the flag.
		const low = await session(t, { ...flags, code: "true", "code-api": "low" }, { touch });
		const lowPrompt = (await low.emit("before_agent_start", { systemPrompt: "base" })).systemPrompt as string;
		assert.equal(/touch_state\(/.test(lowPrompt), touch);
		assert.deepEqual(await ended(low, () => low.run("run_code", { code: "get_state()" })), want, "low");

		// A fixed tool list without touch_state: the tool is gone, the summary and its explanation are not.
		const only = await session(t, { ...flags, "only-tools": "move_to" }, { touch });
		assert.ok(only.active().includes("move_to") && !only.active().includes(TOUCH_TOOL), only.active().join(","));
		const onlyPrompt = (await only.emit("before_agent_start", { systemPrompt: "base" })).systemPrompt as string;
		assert.doesNotMatch(onlyPrompt, /touch_state|\[\/?touch\]|\[\/?tool:/);
		assert.equal(/`state\.touch` sums up what the fingers feel/.test(onlyPrompt), touch);
		assert.deepEqual(await ended(only, () => only.run("move_to", { xyz: [0, 0, 1.05], gripper: -1 })), want, "only");
	}
});

test("--touch: LIBERO's pure code prompt explains state.touch at every tier, the raw one included; without the flag it says nothing of touch", async (t) => {
	const prompt = async (flags: Record<string, unknown>, touch: boolean) => {
		const s = await session(t, { ...flags, ...(touch ? { touch: true } : {}) }, { touch });
		return (await s.emit("before_agent_start", { systemPrompt: "base" })).systemPrompt as string;
	};
	for (const tier of ["raw", "low"]) {
		// Pure code mode drops the robot's own prompt, and at the raw tier no primitive's doc mentions touch.
		const on = await prompt({ code: "true", "code-api": tier }, true);
		assert.doesNotMatch(
			on,
			/`state\.touch` sums up|every state's `touch` sums up/,
			"the robot's own prompt is not shown",
		);
		assert.match(on, /\nSTATE:\n- With touch on, the `state` every result returns has `touch`/, tier);
		assert.match(
			on,
			/`normal_N`, the force in newtons pressing it against anything but the robot itself, summed over/,
		);
		assert.match(on, /not tared: it includes the gripper's own weight, about 5 N with nothing held or touched/);
		assert.match(on, /compare it with its value before contact rather than with zero/);
		assert.doesNotMatch(on, /\[\/?notes\]|\{\{notes\}\}/);
		const off = await prompt({ code: "true", "code-api": tier }, false);
		assert.doesNotMatch(off, /touch|STATE:|\[\/?notes\]|\{\{notes\}\}/, tier);
	}
	// --code=both keeps the robot's prompt, whose own paragraph says the same: no second copy.
	for (const variant of ["rpent", "compact"]) {
		const both = await prompt({ code: "both", "code-api": "raw", "libero-prompt": variant }, true);
		assert.match(both, /(`state\.touch`|every state's `touch`) sums up what the fingers feel/, variant);
		assert.match(
			both,
			/summed over the pad's contacts[\s\S]*not tared: it includes the\s+hand's own weight, about 5 N/,
		);
		assert.doesNotMatch(both, /\nSTATE:\n- With touch|the `state` every result returns has `touch`/, variant);
	}
});

test("--record-dir is refused for a server pi did not start: that one records by its own flag", async (t) => {
	const dir = join(mkdtempSync(join(tmpdir(), "record-")), "records");
	const s = await session(t, { "record-dir": dir });
	assert.deepEqual(s.active(), []);
	assert.ok(s.notices.some((n) => n.includes("start that one with its own --record-dir")));
	assert.equal(existsSync(dir), false);
});

/** A vision model for --replan-on monitor that answers every look with `level`. */
const eyes = (level: string) => ({
	model: { provider: "p", id: "eyes", reasoning: false, input: ["text", "image"] },
	modelRegistry: {
		streamSimple: () => ({
			result: async () => ({
				content: [
					{
						type: "text",
						text: JSON.stringify({ level, finding: "wrong_object", because: "it holds the plate" }),
					},
				],
				stopReason: "stop",
			}),
		}),
	},
});

test("--replan-every and --replan-on end pi0_pick between env steps, and nothing is sent after the stop", async (t) => {
	const run = async (values: Record<string, unknown>, fake: Parameters<typeof fakeEnv>[0] = {}) => {
		const s = await session(t, { vla: "env", ...values }, fake);
		assert.deepEqual(
			s.notices.filter((n) => /unavailable/.test(n)),
			[],
		);
		const r = await s.run("pi0_pick", { prompt: "pick up the bowl", max_chunks: 6 });
		return { s, out: text(r).result, chunks: s.env.calls.filter((c) => c === "env.chunk_step").length };
	};
	const off = await run({});
	assert.deepEqual([off.out.chunks_used, off.chunks, off.s.env.state.steps], [6, 6, 30]);
	assert.equal("replan" in off.out, false);
	// The third chunk is sent no longer than what is left of the twelve steps.
	const steps = await run({ "replan-every": "steps:12" });
	assert.deepEqual([steps.chunks, steps.s.env.state.steps], [3, 12]);
	assert.equal(steps.out.success, false);
	assert.deepEqual(steps.out.replan, {
		trigger: "steps",
		reason: "12 env steps of this call have run (--replan-every steps:12)",
		env_steps: 12,
		chunks: 3,
	});
	const chunks = await run({ "replan-every": "chunks:2" });
	assert.deepEqual([chunks.chunks, chunks.out.replan.trigger], [2, "chunks"]);
	// The fake arm never moves under Pi0.5's zero actions.
	const stall = await run({ "replan-on": "stall:8" });
	assert.deepEqual([stall.s.env.state.steps, stall.out.replan.trigger], [10, "stall"]);
	// Under the monitor a chunk goes one action a call, so a stop leaves the rest of it unsent.
	const seen = await run({ "replan-on": "monitor", ctx: eyes("stop") });
	assert.equal(seen.out.replan.trigger, "monitor");
	assert.match(seen.out.replan.reason, /^the monitor stopped the policy \(wrong object\): it holds the plate$/);
	assert.equal(seen.chunks, seen.s.env.state.steps, "one env step a call");
	assert.equal(seen.s.env.state.steps, seen.out.replan.env_steps);
	assert.ok(seen.s.env.state.steps < 30, `${seen.s.env.state.steps} of 30 steps`);
	await seen.s.emit("agent_start");
	await seen.s.run("finish", { status: "failure", summary: "stop" });
	await seen.s.emit("agent_end", { messages: [] });
	const result = seen.s.entries.find((e) => e.type === RESULT_ENTRY)?.data;
	assert.equal(result.replan_stops.monitor, 1);
	assert.ok(result.modules.includes("loop/monitor"));
	// A task solved on the way is a success, whatever would have fired next.
	const solved = await run({ "replan-every": "steps:10" }, { successAt: 10 });
	assert.deepEqual([solved.out.success, "replan" in solved.out], [true, false]);
	// The doubled tool is the same loop.
	const d = await session(t, { vla: "env", "replan-every": "steps:7" });
	assert.equal(text(await d.run("pi0_doubled", { prompt: "both", max_chunks: 3 })).result.replan.env_steps, 7);
});

test("--replan-every does not start a LIBERO run whose policy tools are left out, nor a VLA-alone one", async (t) => {
	const none = await session(t, { vla: "off", "replan-every": "steps:5" });
	assert.match(none.notices.join(" "), /no tool of this run can be stopped while it runs/);
	const alone = await session(t, { vla: "env", "vla-alone": "pi0", "replan-every": "steps:5" });
	assert.match(alone.notices.join(" "), /--replan-every cannot run with --vla-alone/);
});

test("--code-oracle with --collect-flywheel-data: the env steps of the program are LIBERO's episode, marked as the expert's", async (t) => {
	const root = mkdtempSync(join(tmpdir(), "libero-expert-"));
	const oracle = join(root, "p.py");
	writeFileSync(oracle, "# expert: expert-00\n\nRESULT = 1\n");
	const s = await session(
		t,
		{ code: "true", "code-api": "high", "code-oracle": oracle, "collect-flywheel-data": true, "flywheel-root": root },
		{ record: true },
	);
	await s.emit("input", { source: "user", text: "go" });
	assert.equal(s.env.kwargsOf["code.run"].record, true);
	await s.emit("session_shutdown");
	process.exitCode = undefined;
	const raw = readdirSync(join(root, "raw"), { recursive: true }).map(String);
	const file = raw.filter((f) => f.endsWith("episode.json"));
	assert.equal(file.length, 1);
	const meta = JSON.parse(readFileSync(join(root, "raw", file[0]), "utf8"));
	assert.deepEqual(
		[meta.step_count, meta.is_success, meta.planner, meta.expert, meta.privileged],
		[3, true, "expert", "expert-00", false],
	);
});
