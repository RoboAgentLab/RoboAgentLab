import assert from "node:assert/strict";
import { existsSync, mkdirSync, mkdtempSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { test } from "node:test";
import type { ExtensionAPI } from "@earendil-works/pi-coding-agent";
import { buildReport, COMPARED, compositionDiff } from "../src/infra/eval-report.ts";
import { undeclarable } from "../src/infra/harness.ts";
import { loadRegistry, moduleOf } from "../src/infra/modules/index.ts";
import { cellOf } from "../src/infra/modules/run.ts";
import { INTRODUCED, SPATIAL_OFF } from "../src/infra/params.ts";
import { NON_MOTION } from "../src/planner/closed-loop.ts";
import { type DetectionRig, detectionArgs } from "../src/primitives/detections.ts";
import { mountDetector } from "../src/primitives/detector.ts";
import {
	checkSpatial,
	PARTS,
	POSED,
	type SpatialCaps,
	spatial,
	spatialArgs,
	spatialParts,
	spatialTools,
} from "../src/primitives/spatial.ts";
import { RESULT_ENTRY } from "../src/robot.ts";
import robosuite from "../src/robots/robosuite/index.ts";
import { fakeRobosuite } from "./robosuite.test.ts";
import { type Call, stubPi, withPerception } from "./sim-stub.ts";

const flagged = (more: Record<string, unknown> = {}) =>
	({ getFlag: (n: string) => more[n] ?? SPATIAL_OFF[n], on: () => {} }) as unknown as ExtensionAPI;
const dir = mkdtempSync(join(tmpdir(), "spatial-"));
const file = join(dir, "map.npz");
writeFileSync(file, "x");

const NEW = ["update_spatial", "query_voxel_map", "view_objects", "estimate_pose", "track_points"];

test("--spatial: its parts in one order, an unknown one refused, off by default", () => {
	assert.deepEqual(spatialParts(flagged()), []);
	assert.deepEqual(spatialParts(flagged({ spatial: "points, map" })), ["map", "points"]);
	for (const bad of ["slam", "map,", ",", "map;graph"])
		assert.throws(
			() => spatialParts(flagged({ spatial: bad })),
			/comma-separated list of map, graph, pose, points/,
			bad,
		);
	for (const [name, value] of Object.entries(SPATIAL_OFF))
		assert.deepEqual(INTRODUCED[name], { introduced: value, default: value }, name);
	assert.match(undeclarable("map-save") ?? "", /keeps what its runs write/);
	assert.equal(undeclarable("spatial"), undefined);
});

test("the env server's arguments: none without the flag; what does not go together is refused", () => {
	const args = (more: Record<string, unknown> = {}) => spatialArgs(flagged(more));
	assert.deepEqual(args(), []);
	assert.deepEqual(args({ spatial: "graph" }), ["--spatial", "graph"]);
	assert.deepEqual(detectionArgs(flagged({ spatial: "graph" }), { sam3: true }), ["--spatial", "graph"]);
	assert.deepEqual(
		args({ spatial: "graph,map", "map-bounds": "-1, -1,0,1,1,1", "map-load": file, "map-save": file }),
		[
			"--spatial",
			"map,graph",
			"--map-voxel",
			"0.02",
			"--map-bounds=-1,-1,0,1,1,1",
			"--map-load",
			file,
			"--map-save",
			file,
		],
	);
	assert.deepEqual(args({ spatial: "pose", "object-models": dir }), ["--spatial", "pose", "--object-models", dir]);
	for (const [more, why] of [
		[{ spatial: "graph", "map-voxel": "0.05" }, /--map-voxel goes with --spatial map/],
		[{ spatial: "graph", "map-save": file }, /--map-save goes with/],
		[{ spatial: "pose" }, /needs --object-models/],
		[{ spatial: "map", "object-models": dir }, /goes with --spatial pose/],
		[{ spatial: "map", "map-voxel": "0" }, /a length in m/],
		[{ spatial: "map", "map-voxel": "fine" }, /a length in m/],
		[{ spatial: "map", "map-bounds": "0,0,0,1,1" }, /the low corner first/],
		[{ spatial: "map", "map-bounds": "0,0,0,1,,1" }, /the low corner first/],
		[{ spatial: "map", "map-bounds": "0,0,2,1,1,1" }, /the low corner first/],
		[{ spatial: "map", "map-load": join(dir, "none.npz") }, /no such file/],
	] as const)
		assert.throws(() => args(more), why, JSON.stringify(more));
});

test("a start whose env server keeps something else is refused", () => {
	const check = (v: string, caps?: SpatialCaps) => checkSpatial(flagged({ spatial: v }), caps);
	check("");
	check("map", { parts: ["map"] });
	assert.throws(() => check("map"), /started without --spatial/);
	assert.throws(() => check("map,graph", { parts: ["map"] }), /started with --spatial map/);
	assert.throws(() => check("", { parts: ["map"] }), /this run does not ask for/);
});

test("the robots it runs on, the modes it does not, and a flag given without it", () => {
	const error = (robot: string, more: Record<string, unknown>, rig = true) => {
		const pi = flagged(more);
		if (rig) mountDetector(pi, { cameras: ["a"], call: async () => ({}) });
		return spatial(pi, { robot, exclusive: (_s, run) => run(), report: () => ({ expired: () => {} }) }).configError();
	};
	for (const robot of POSED) {
		assert.ok(existsSync(new URL(`../src/robots/${robot}/index.ts`, import.meta.url)), robot);
		assert.equal(error(robot, { spatial: "map" }), undefined);
	}
	assert.equal(error("robocasa", {}), undefined);
	assert.match(error("robocasa", { spatial: "map" }) ?? "", /camera poses of robocasa do not reach/);
	assert.match(error("libero", { spatial: "map" }, false) ?? "", /no detection tools/);
	assert.match(error("libero", { spatial: "all" }) ?? "", /comma-separated/);
	assert.match(error("libero", { "map-load": file }) ?? "", /--map-load goes with --spatial map/);
	assert.match(error("libero", { spatial: "map", units: "true" }) ?? "", /pure --units mode.*--units=both/);
	assert.match(
		error("libero", { spatial: "map", mm: "pure" }) ?? "",
		/pure --mm mode \(its tools are not mounted there\) or/,
	);
	assert.equal(error("libero", { spatial: "map", code: "both" }), undefined);
});

test("each part brings its own tools, none of which moves the robot", () => {
	const names = (...parts: (typeof PARTS)[number][]) => spatialTools(parts, ["a", "b"]).map((t) => t.name);
	assert.deepEqual(names("map"), ["update_spatial", "query_voxel_map"]);
	assert.deepEqual(names("graph"), ["update_spatial", "view_objects"]);
	assert.deepEqual(names("pose"), ["estimate_pose"]);
	assert.deepEqual(names("points"), ["update_spatial", "track_points"]);
	assert.deepEqual(names(...PARTS), NEW);
	for (const n of NEW) assert.ok(NON_MOTION.has(n), n);
	const properties = (t: { parameters: unknown }) => (t.parameters as any).properties;
	const update = (...parts: (typeof PARTS)[number][]) => spatialTools(parts, ["a"])[0];
	// The points need no detection, so their update names none.
	assert.deepEqual(Object.keys(properties(update("points"))), ["cameras"]);
	assert.doesNotMatch(update("points").description, /Detect with masks/);
	assert.deepEqual(Object.keys(properties(update("map"))), ["cameras", "ids", "ignore_ids"]);
	assert.doesNotMatch(update("map").description, /objects of the current detections|points followed/);
	const model = (shapes?: string[]) => properties(spatialTools(["pose"], ["a"], shapes)[0]).model;
	assert.deepEqual(model(["mug", "can"]).enum, ["mug", "can"]);
	assert.equal(model().enum, undefined);
});

const CAPS: SpatialCaps = {
	parts: [...PARTS],
	cameras: ["agentview", "wrist"],
	voxel: 0.02,
	bounds: null,
	loaded: null,
	pose: "registration",
	models: { mug: "ab" },
};

async function start(
	t: { after: (fn: () => void) => void },
	values: Record<string, unknown>,
	caps: SpatialCaps | undefined,
	answer: (c: Call) => unknown = () => undefined,
) {
	const env = await fakeRobosuite("Lift", (c) => {
		const own = answer(c);
		if (own !== undefined) return own;
		if (c.method !== "env.get_env_meta") return undefined;
		const meta = withPerception({
			task: "Lift",
			seed: 0,
			arms: ["robot0"],
			gripper: true,
			language: "lift the cube",
			box: [],
			z_floor: 0.8,
			table_z: 0.8,
			max_move_m: 0.3,
		});
		Object.assign(meta.capabilities.perception, caps ? { spatial: caps } : {});
		return meta;
	});
	t.after(env.close);
	const s = stubPi({ "env-url": env.url, task: "Lift", ...values });
	robosuite(s.pi);
	const lines: string[] = [];
	const log = console.error;
	console.error = (line: string) => lines.push(String(line));
	try {
		await s.emit("session_start");
	} finally {
		console.error = log;
		process.exitCode = undefined;
	}
	return { s, env, lines: lines.join("\n") };
}

const ended = async (s: ReturnType<typeof stubPi>) => {
	await s.emit("agent_start");
	await s.emit("session_shutdown");
	return s.entries.find((e) => e.type === RESULT_ENTRY)?.data;
};

test("a run without the flag registers, activates and records nothing", async (t) => {
	const { s } = await start(t, {}, undefined);
	assert.ok(s.active().includes("finish"));
	assert.ok(!NEW.some((n) => s.tools.has(n) || s.active().includes(n)));
	const r = await ended(s);
	assert.ok(!("spatial" in r) && !("spatial_digest" in r.context_version));
	assert.ok(!r.modules.some((m: string) => /^(obs|mem)\/(map|scene_graph|pose6d|tracker)/.test(m)), String(r.modules));
});

test("every part: the calls, what the planner reads, and the records", async (t) => {
	const { s, env, lines } = await start(t, { spatial: PARTS.join(","), "object-models": dir }, CAPS, (c) => {
		if (c.method === "env.estimate_pose")
			return { found: true, source: "camera", position: [0.123456, 1, 0], fit: 0.98765, matrix: [[1]] };
		if (c.method === "env.update_spatial") return { observation: 4, invalidated: ["d0"], views: [] };
		if (c.method === "env.view_objects") throw new Error("no object cup_1");
		if (/^env\.(query_map|track_points)$/.test(c.method)) return { source: "camera" };
		return undefined;
	});
	for (const n of NEW) assert.ok(s.active().includes(n), `${n}: ${lines}`);
	const sent = (method: string) => env.calls.find((c) => c.method === method)?.kwargs;
	const pose = (await s.run("estimate_pose", { id: "d1", model: "mug", above_z: 0.8 })).details;
	assert.deepEqual(pose, { found: true, source: "camera", position: [0.1235, 1, 0], fit: 0.9877 });
	assert.deepEqual(sent("env.estimate_pose"), { id: "d1", model: "mug", above_z: 0.8 });
	await s.run("update_spatial", { cameras: ["wrist"], ignore_ids: ["d2"] });
	assert.deepEqual(sent("env.update_spatial"), { cameras: ["wrist"], ignore_ids: ["d2"] });
	assert.ok(s.entries.some((e) => JSON.stringify(e.data).includes('"d0"')));
	await s.run("query_voxel_map", { ask: "where", label: "mug" });
	assert.deepEqual(sent("env.query_map"), { ask: "where", label: "mug" });
	await s.run("track_points", { points: [[1, 2]] });
	assert.deepEqual(sent("env.track_points"), { points: [[1, 2]] });
	assert.match((await s.run("view_objects", { name: "cup_1" })).details.error, /no object cup_1/);
	const r = await ended(s);
	const { cameras: _cameras, ...kept } = CAPS;
	assert.deepEqual(r.spatial, {
		...kept,
		calls: { estimate_pose: 1, update_spatial: 1, query_voxel_map: 1, track_points: 1, view_objects: 1 },
		errors: 1,
	});
	assert.match(r.context_version.spatial_digest, /^[0-9a-f]{64}$/);
	const own = ["mem/map:voxels", "obs/map:voxels", "obs/pose6d:registration", "obs/scene_graph:detections", "obs/tracker:optical-flow"]; // biome-ignore format: one line
	for (const m of own) assert.ok(r.modules.includes(m), m);
	// Derived from the cameras: an O2 run, never simulator truth.
	const registry = loadRegistry();
	assert.equal(cellOf(own, registry).o, "O2");
	for (const m of own) assert.equal(registry.find((x) => x.id === moduleOf(m))?.state, "partial", m);
});

test("a start whose flags or env server do not fit is refused", async (t) => {
	for (const [values, caps, why] of [
		[{ spatial: "map" }, undefined, /started without --spatial/],
		[{ spatial: "pose" }, undefined, /needs --object-models/],
		[{ spatial: "map", units: "true" }, { parts: ["map"] }, /cannot run in pure --units mode/],
		[{}, { parts: ["map"] }, /does not ask for/],
	] as const) {
		const { s, lines } = await start(t, values, caps as SpatialCaps | undefined);
		assert.deepEqual(s.active(), [], JSON.stringify(values));
		assert.match(lines, why);
	}
});

test("the report compares what was kept by digest, not by path, and older results as they were", () => {
	assert.ok(COMPARED.includes("spatial"));
	let n = 0;
	const report = (params: Record<string, unknown>, digest?: string) => {
		const out = join(dir, String(n++));
		mkdirSync(join(out, "ep"), { recursive: true });
		const context_version = { schema: 1, ...(digest ? { spatial_digest: digest } : {}) };
		writeFileSync(join(out, "ep", "result.json"), JSON.stringify({ robot: "libero", params, context_version }));
		return buildReport(out).composition;
	};
	const diff = (a: Parameters<typeof report>, b: Parameters<typeof report>) =>
		Object.keys(compositionDiff(report(...a), report(...b))).sort();
	assert.deepEqual(diff([{}], [{ ...SPATIAL_OFF }]), []);
	const on = { ...SPATIAL_OFF, spatial: "map", "map-load": "/a", "map-save": "/b" };
	assert.deepEqual(diff([{}], [on, "a"]), ["params", "spatial"]);
	assert.deepEqual(diff([on, "a"], [{ ...on, "map-load": "/c", "map-save": "/d", "object-models": "/e" }, "a"]), []);
	assert.deepEqual(diff([on, "a"], [on, "b"]), ["spatial"]);
	assert.deepEqual(diff([on, "a"], [{ ...on, "map-voxel": "0.05" }, "a"]), ["params"]);
});

test("a rig without fixed cameras takes the env server's", () => {
	const s = stubPi({ ...SPATIAL_OFF, spatial: "points" });
	for (const [k, v] of Object.entries({ ...SPATIAL_OFF, spatial: "points" }))
		s.pi.registerFlag(k, { type: "string", default: v });
	const rig: DetectionRig = { cameras: [], call: async () => ({}) };
	mountDetector(s.pi, rig);
	const part = spatial(s.pi, {
		robot: "libero",
		exclusive: (_s, run) => run(),
		report: () => ({ expired: () => {} }),
	});
	assert.deepEqual([part.tools(), part.modules(), part.digest()], [[], [], undefined], "not checked yet");
	checkSpatial(s.pi, { parts: ["points"], cameras: ["front"] });
	assert.deepEqual(part.tools(), ["update_spatial", "track_points"]);
	assert.deepEqual(s.tools.get("track_points").parameters.properties.camera.enum, ["front"]);
	assert.deepEqual(part.modules(), ["obs/tracker:optical-flow"]);
});
