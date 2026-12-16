import assert from "node:assert/strict";
import { test } from "node:test";
import type { ExtensionAPI } from "@earendil-works/pi-coding-agent";
import { Type } from "typebox";
import { defineRobot, RESULT_ENTRY } from "../src/robot.ts";
import dualFranka from "../src/robots/dual_franka/index.ts";
import franka from "../src/robots/franka/index.ts";
import libero from "../src/robots/libero/index.ts";
import maniskill from "../src/robots/maniskill/index.ts";
import metaworld from "../src/robots/metaworld/index.ts";
import piper from "../src/robots/piper/index.ts";
import robocasa from "../src/robots/robocasa/index.ts";
import robodojo from "../src/robots/robodojo/index.ts";
import robolab from "../src/robots/robolab/index.ts";
import robosuite from "../src/robots/robosuite/index.ts";
import robotwin from "../src/robots/robotwin/index.ts";
import { codeApiReply } from "./helpers/code-api.ts";
import { deployFlags } from "./helpers/deployment.ts";
import { withFixtureManifests } from "./helpers/fixture-manifests.ts";

type Handler = (event: any, ctx: any) => unknown;

/** A stub pi that runs handlers in registration order and records flags, tools and entries. */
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
		registerCommand: () => {},
		setActiveTools: (names: string[]) => {
			active = names;
		},
		getActiveTools: () => active,
		appendEntry: (type: string, data: any) => entries.push({ type, data }),
		events: { emit: () => {}, on: () => () => {} },
	};
	// Loading a whole robot also registers providers, renderers and the like: no-ops here.
	const pi = new Proxy(api, { get: (t, k: string) => t[k] ?? (() => {}) }) as unknown as ExtensionAPI;
	const ctx = { hasUI: true, ui: { notify: () => {} }, sessionManager: { getBranch: () => [] } };
	async function emit(name: string, event: Record<string, unknown> = {}) {
		for (const fn of handlers.get(name) ?? []) await fn({ type: name, ...event }, ctx);
	}
	return { pi, flags, tools, entries, emit, active: () => active };
}

/** A simulated toy robot whose env answers `env.ground_truth_poses` with the names it was asked for. */
function sim(values: Record<string, unknown>) {
	const f = stubPi(values);
	const asked: (string[] | undefined)[] = [];
	f.pi.registerFlag("seed", { type: "string", default: "0" });
	defineRobot(f.pi, {
		name: "toy",
		task: ["seed"],
		keepImages: 1,
		start: async () => ["move"],
		result: () => ({ success: false }),
		groundTruth: async (names) => {
			asked.push(names);
			return { frame: "world", poses: { cube: { pos: [0.1, 0, 0.02], quat_xyzw: [0, 0, 0, 1] } } };
		},
		finish: {
			description: "finish",
			parameters: Type.Object({ status: Type.String(), summary: Type.String() }),
			result: (p) => ({ content: [{ type: "text", text: p.status }], details: p }),
		},
	});
	return { ...f, asked };
}

const result = async (f: ReturnType<typeof stubPi>) => {
	await f.emit("agent_start");
	await f.emit("session_shutdown");
	return f.entries.find((e) => e.type === RESULT_ENTRY)?.data;
};

/**
 * A simulated toy robot whose get_object_pose has two manifest entries, as LIBERO's and robosuite's: the SAM 3 one and
 * the privileged one (./fixtures/manifests/toytwins.json, which marks it obs/sim_state). It has SAM 3 unless `o.sam3`
 * is false, and code mode over a fake env server whose code.api is read from the same file. It is started.
 */
async function twins(values: Record<string, unknown>, o: { sam3?: boolean } = {}) {
	const f = stubPi(values);
	const has = (c: string) => c === "sam3" && o.sam3 !== false;
	const rpc = {
		interrupt: async () => {},
		call: async <T>(method: string, kwargs: Record<string, unknown> = {}): Promise<T> => {
			if (method === "code.api")
				return withFixtureManifests(codeApiReply)("toytwins", kwargs.tier as string | undefined, has) as T;
			if (method === "code.preflight") return { isolated: true, error: null } as T;
			throw new Error(`unexpected ${method}`);
		},
	};
	const robot = withFixtureManifests(defineRobot)(f.pi, {
		name: "toy",
		manifest: "toytwins",
		task: [],
		keepImages: 1,
		start: async () => ["get_object_pose"],
		result: () => ({ success: false }),
		capabilities: has,
		groundTruth: async () => ({ frame: "world", poses: {} }),
		code: { rpc: () => rpc, observe: async () => ({ content: [], details: {} }) },
		finish: {
			description: "finish",
			parameters: Type.Object({ status: Type.String(), summary: Type.String() }),
			result: (p) => ({ content: [{ type: "text", text: p.status }], details: p }),
		},
	});
	robot.primitive("get_object_pose", async () => ({ content: [], details: {} }));
	await f.emit("session_start");
	return f;
}

test("--privileged off: no ground_truth_poses tool, and the result is not marked", async () => {
	const f = sim({});
	assert.equal(f.flags.privileged, false);
	await f.emit("session_start");
	assert.equal(f.tools.has("ground_truth_poses"), false);
	assert.deepEqual(f.active(), ["move"]);
	const r = await result(f);
	assert.equal(r.success, false);
	assert.equal("privileged" in r, false);
});

test("--privileged on: ground_truth_poses is registered and active, calls the env, and the result is marked", async () => {
	const f = sim({ privileged: true });
	await f.emit("session_start");
	assert.deepEqual(f.active(), ["move", "ground_truth_poses"]);
	const tool = f.tools.get("ground_truth_poses");
	const out = await tool.execute("id", { names: ["cube"] }, undefined, undefined, {});
	assert.deepEqual(f.asked, [["cube"]]);
	assert.deepEqual(out.details.poses.cube.pos, [0.1, 0, 0.02]);
	assert.equal(out.details.frame, "world");
	await tool.execute("id", {}, undefined, undefined, {});
	assert.deepEqual(f.asked[1], undefined, "no names: every object");
	// A second session start does not register it again.
	await f.emit("session_start");
	assert.deepEqual(f.active(), ["move", "ground_truth_poses"]);
	assert.equal((await result(f)).privileged, true);
});

test("a tool with a privileged twin counts the twin in force among the run's modules, not both", async () => {
	// The SAM 3 entry is the one registered without --privileged; under it the privileged entry, which needs no SAM 3.
	/** Whether the episode had get_object_pose, and whether its result lists SAM 3 and the privileged twin's mark. */
	const episode = async (values: Record<string, unknown>) => {
		const f = await twins(values);
		const active = f.active().includes("get_object_pose");
		const { modules } = await result(f);
		return [active, modules.includes("obs/segmenter:sam3"), modules.includes("obs/sim_state")];
	};
	assert.deepEqual(
		[await episode({}), await episode({ privileged: true })],
		[
			[true, true, false],
			[true, false, true],
		],
	);
});

test("a code run under --privileged counts the privileged twin of its tier, not the SAM 3 entry it replaces", async () => {
	// The privileged tier has the privileged get_object_pose in place of the high tier's SAM 3 one: the two share a
	// name, and only the one the programs call counts.
	/** A pure code run's tools, and whether its result lists SAM 3 and the privileged twin's mark. */
	const run = async (values: Record<string, unknown>) => {
		const f = await twins({ code: true, ...values });
		const { modules } = await result(f);
		return [f.active(), modules.includes("obs/segmenter:sam3"), modules.includes("obs/sim_state")];
	};
	assert.deepEqual(
		[await run({}), await run({ privileged: true })],
		[
			[["run_code", "finish"], true, false],
			[["run_code", "finish", "ground_truth_poses"], false, true],
		],
	);
});

test("without SAM 3 a tool is served under --privileged from its privileged twin, which needs none", async () => {
	// The manifest lists the SAM 3 entry first: the tool is served by the entry it is registered from.
	const served = async (values: Record<string, unknown>) =>
		(await twins(values, { sam3: false })).active().includes("get_object_pose");
	assert.deepEqual([await served({}), await served({ privileged: true })], [false, true]);
});

test("only the simulated robots register --privileged; the real ones have no such flag", () => {
	for (const [name, robot, sim] of [
		["libero", libero, true],
		["robocasa", robocasa, true],
		["maniskill", maniskill, true],
		["metaworld", metaworld, true],
		["robosuite", robosuite, true],
		["robotwin", robotwin, true],
		["robolab", robolab, true],
		["robodojo", robodojo, true],
		["franka", franka, false],
		["dual_franka", dualFranka, false],
		["piper", piper, false],
	] as const) {
		const f = stubPi();
		robot(f.pi);
		assert.equal("privileged" in f.flags, sim, name);
		assert.equal(f.tools.has("ground_truth_poses"), false, `${name} registers nothing at load`);
	}
});

test("every robot registers --vdm (visual differencing is not tied to the simulator)", () => {
	for (const [name, robot] of [
		["libero", libero],
		["robocasa", robocasa],
		["maniskill", maniskill],
		["robosuite", robosuite],
		["robotwin", robotwin],
		["robolab", robolab],
		["robodojo", robodojo],
		["franka", franka],
		["dual_franka", dualFranka],
		["piper", piper],
	] as const) {
		const f = stubPi();
		robot(f.pi);
		assert.ok("vdm" in f.flags && "vdm-wrist" in f.flags, name);
	}
});

test("every robot mounts memory and exploration (the real ones reset through the operator)", () => {
	for (const [name, robot] of [
		["libero", libero],
		["robocasa", robocasa],
		["maniskill", maniskill],
		["robotwin", robotwin],
		["robolab", robolab],
		["robodojo", robodojo],
		["franka", franka],
		["dual_franka", dualFranka],
		["piper", piper],
	] as const) {
		const f = stubPi();
		robot(f.pi);
		assert.ok("explore" in f.flags && "memory-profile" in f.flags, name);
	}
});

test("every robot mounts the action units (so GUMI and the fine-tuned model drive it too)", () => {
	for (const [name, robot] of [
		["libero", libero],
		["robocasa", robocasa],
		["maniskill", maniskill],
		["robosuite", robosuite],
		["robotwin", robotwin],
		["robolab", robolab],
		["robodojo", robodojo],
		["franka", franka],
		["dual_franka", dualFranka],
		["piper", piper],
	] as const) {
		const f = stubPi();
		robot(f.pi);
		assert.ok("units" in f.flags && "units-plugins" in f.flags, name);
	}
});
