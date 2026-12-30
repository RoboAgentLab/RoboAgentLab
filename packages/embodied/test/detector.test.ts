import assert from "node:assert/strict";
import { existsSync, mkdirSync, mkdtempSync, readdirSync, readFileSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { test } from "node:test";
import type { ExtensionAPI } from "@earendil-works/pi-coding-agent";
import { buildReport, COMPARED, compositionDiff } from "../src/infra/eval-report.ts";
import { INTRODUCED } from "../src/infra/params.ts";
import { parseLocateReply } from "../src/modes/motormind/locate.ts";
import {
	boxPrompt,
	checkDetector,
	DETECTOR,
	DETECTOR_MODEL_ENTRY,
	DETECTORS,
	type DetectorCaps,
	detectorArgs,
	detectorChoice,
	detectorSchemas,
	modelBoxes,
	servedDetector,
} from "../src/primitives/detector.ts";
import { RESULT_ENTRY } from "../src/robot.ts";
import robosuite from "../src/robots/robosuite/index.ts";
import { useDeployment } from "./helpers/deployment.ts";
import { fakeRobosuite } from "./robosuite.test.ts";
import { type Call, rgb, stubPi, withPerception } from "./sim-stub.ts";

const flagged = (detector?: string, more: Record<string, unknown> = {}) =>
	({ getFlag: (n: string) => (n === "detector" ? detector : more[n]) }) as unknown as ExtensionAPI;

const DINO: DetectorCaps = {
	provider: "grounding-dino",
	model: "tiny@0",
	box_threshold: 0.4,
	text_threshold: 0.3,
	nms_iou: 0.5,
};

test("--detector: its values, and an unknown one", () => {
	assert.equal(detectorChoice(flagged()), undefined);
	assert.equal(detectorChoice(flagged("sam3")), undefined);
	assert.deepEqual(detectorChoice(flagged("sam3-prompts")), { sam3: true });
	assert.deepEqual(detectorChoice(flagged("owlv2")), { boxes: "owlv2", sam3: false });
	assert.deepEqual(detectorChoice(flagged("aux-model+sam3")), { boxes: "aux-model", sam3: true });
	for (const bad of ["yolo", "sam3+sam3", "owlv2+", "owlv2+sam2"])
		assert.throws(() => detectorChoice(flagged(bad)), /--detector .*: one of sam3, sam3-prompts/, bad);
	assert.equal(DETECTORS.length, 8);
	assert.equal(INTRODUCED.detector.default, "sam3");
	assert.deepEqual(
		["sam3", "sam3-prompts", "owlv2+sam3", "aux-model"].map((v) => servedDetector(flagged(v))),
		[undefined, undefined, "owlv2", undefined],
	);
});

test("the env server's arguments: none without the flag, SAM 3's address only when the robot has not passed it", (t) => {
	t.after(() => useDeployment({}));
	useDeployment({ services: { sam3: "http://h:1", detector: "http://h:2" } });
	const args = (v: string | undefined, sam3 = true) => detectorArgs(flagged(v), { sam3 });
	assert.deepEqual(args(undefined), []);
	assert.deepEqual(args("sam3"), []);
	assert.deepEqual(args("sam3-prompts"), ["--sam3", "http://h:1", "--detector", "sam3"]);
	assert.deepEqual(args("owlv2"), ["--detector", "http://h:2"]);
	assert.deepEqual(args("owlv2+sam3"), ["--sam3", "http://h:1", "--detector", "http://h:2"]);
	assert.deepEqual(args("owlv2+sam3", false), ["--detector", "http://h:2"]);
	assert.deepEqual(args("aux-model"), ["--detector", "given"]);
	useDeployment({ services: { sam3: "off", detector: "off" } });
	assert.throws(() => args("owlv2"), /detector/);
	assert.throws(() => args("sam3-prompts", false), /sam3/, "needed even when the robot passes it");
});

test("a start whose env server finds with something else, or whose servers do not answer, is refused", () => {
	const check = (v: string | undefined, caps?: DetectorCaps) => checkDetector(flagged(v), caps);
	assert.equal(check(undefined), false);
	assert.equal(check("grounding-dino", DINO), false);
	assert.equal(check("grounding-dino+sam3", { ...DINO, sam3_model: "sam3.pt@1" }), true);
	assert.equal(check("sam3-prompts", { provider: "sam3", sam3_model: "sam3.pt@1" }), true);
	assert.equal(check("aux-model", { provider: "given" }), false);
	assert.throws(() => check(undefined, DINO), /this run does not ask for/);
	assert.throws(() => check("owlv2"), /started without --detector/);
	assert.throws(() => check("owlv2", DINO), /detector is grounding-dino, not owlv2/);
	assert.throws(() => check("aux-model", DINO), /not given/);
	assert.throws(() => check("owlv2", { error: "refused" }), /does not answer \(refused\)/);
	assert.throws(() => check("grounding-dino+sam3", DINO), /started without --sam3/);
	assert.throws(() => check("grounding-dino+sam3", { ...DINO, sam3_error: "old server" }), /old server/);
});

test("the detector's model service runs the flag's provider with DETECTOR_MODEL and DETECTOR_DEVICE", (t) => {
	const saved = [process.env.DETECTOR_MODEL, process.env.DETECTOR_DEVICE];
	t.after(() => {
		for (const [i, k] of ["DETECTOR_MODEL", "DETECTOR_DEVICE"].entries())
			if (saved[i] === undefined) delete process.env[k];
			else process.env[k] = saved[i];
	});
	delete process.env.DETECTOR_MODEL;
	delete process.env.DETECTOR_DEVICE;
	const s = DETECTOR(flagged("owlv2+sam3"));
	assert.deepEqual(
		[s.name, s.service, s.module, s.pythonEnv, s.inAll?.()],
		["detector", "detector", "pi_embodied_services.components.detector_server", "PI_EMBODIED_DETECTOR_PYTHON", true],
	);
	assert.deepEqual(s.args?.(), ["--provider", "owlv2"]);
	assert.equal(DETECTOR(flagged("aux-model")).inAll?.(), false);
	assert.equal(DETECTOR(flagged()).inAll?.(), false);
	process.env.DETECTOR_MODEL = "/w/owl";
	process.env.DETECTOR_DEVICE = "cpu";
	assert.deepEqual(s.args?.(), ["--provider", "owlv2", "--model", "/w/owl", "--device", "cpu"]);
});

test("every robot that has the flag starts its env server with it, checks what came up and gives it the cameras", () => {
	const dir = new URL("../src/robots/", import.meta.url);
	const has = (f: string, src: string) => src.split(`${f}(`).length - 1;
	let robots = 0;
	for (const name of readdirSync(dir)) {
		const file = new URL(`${name}/index.ts`, dir);
		if (!existsSync(file)) continue;
		const src = readFileSync(file, "utf8");
		if (!has("registerDetectionFlags", src)) continue;
		robots++;
		for (const f of ["detectionArgs", "detectionActive", "detectionTools"])
			assert.equal(has(f, src), 1, `${name}: ${f}`);
	}
	assert.equal(robots, 12);
});

test("a model's boxes: 0-1000 to pixels of each side, labels as asked, the rest counted", () => {
	const o = (label: string, bbox_2d: unknown) => ({ label, bbox_2d });
	const read = (objects: unknown, all = true) =>
		modelBoxes(`Here:\n\`\`\`json\n${JSON.stringify({ objects })}\n\`\`\``, ["Red mug", "plate"], 200, 100, all);
	assert.deepEqual(read([o("red  mug.", [100, 200, 500, 600]), o("plate", [0, 0, 1000, 1000])]), {
		boxes: [
			{ box: [20, 20, 100, 60], phrase: "Red mug" },
			{ box: [0, 0, 200, 100], phrase: "plate" },
		],
		other: 0,
	});
	// A label nobody asked for, and a box without an area, are counted; a second instance is not when one was asked for.
	const many = [
		o("spoon", [1, 1, 50, 50]),
		o("plate", [500, 500, 500, 900]),
		o("plate", [100, 100, 300, 300]),
		o("plate", [400, 400, 600, 600]),
	];
	assert.deepEqual([read(many).boxes.length, read(many).other], [2, 2]);
	assert.deepEqual([read(many, false).boxes.length, read(many, false).other], [1, 2]);
	assert.deepEqual(read([]), { boxes: [], other: 0 });
	for (const bad of ["I see a mug.", '{"mug": [1, 2, 3, 4]}'])
		assert.throws(() => modelBoxes(bad, ["mug"], 200, 100, true), /no boxes as JSON/);
	const text = String((boxPrompt(["red mug"], 200, 100, false).content[0] as { text: string }).text);
	assert.match(text, /200 x 100/);
	assert.match(text, /"red mug"/);
	assert.match(text, /one best match of each/);
	assert.match(String((boxPrompt(["m"], 2, 1, true).content[0] as { text: string }).text), /every instance/);
	// MotorMind's own reading, unchanged, is what this one rests on.
	assert.equal(parseLocateReply({ objects: [o("a", [1, 2, 3, 4])] }).inventory.length, 1);
});

test("the schemas: min_score only where the detector scores, and the description says whether there is a mask", () => {
	const of = (boxes: string, masks: boolean) =>
		detectorSchemas({ cameras: ["a", "b"] }, { boxes, masks }).detect_objects;
	assert.ok("min_score" in of("owlv2", true).parameters.properties);
	assert.ok(!("min_score" in of("aux-model", true).parameters.properties));
	assert.match(of("owlv2", true).description, /a mask cut out of the box/);
	assert.match(of("owlv2", false).description, /There is no mask/);
});

/** What the env server answers `env.detect_objects` / `env.segment_at` with. */
const found = (region: "box" | "mask") => ({
	found: true,
	observation: 3,
	ids: ["d1"],
	invalidated: ["d0"],
	overlay: rgb(),
	left_out: 2,
	detections: [
		{
			id: "d1",
			phrase: "red cube",
			text: "cube",
			score: 0.91234,
			region,
			box: [0, 0, 1, 1],
			area_px: region === "mask" ? 4 : null,
			centroid_rc: [1, 1],
			depth_m: 0.5,
			...(region === "mask" ? { mask_png_base64: "x" } : {}),
		},
	],
});

async function start(
	t: { after: (fn: () => void) => void },
	values: Record<string, unknown>,
	caps: Record<string, unknown> | undefined,
	answer: (c: Call) => unknown = () => undefined,
) {
	const env = await fakeRobosuite("Lift", (c) => {
		const own = answer(c);
		if (own !== undefined) return own;
		if (c.method === "env.get_env_meta") {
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
			Object.assign(meta.capabilities.perception, caps ? { detector: caps } : {});
			return meta;
		}
		return undefined;
	});
	t.after(env.close);
	t.after(() => useDeployment({}));
	const s = stubPi({ "env-url": env.url, task: "Lift", sam3: env.url, detector: undefined, ...values });
	// `detector` is the flag here, not the address the helper would take it for.
	const flag = values.flag as string | undefined;
	if (flag !== undefined) {
		const get = s.pi.getFlag.bind(s.pi);
		s.pi.getFlag = ((n: string) => (n === "detector" ? flag : get(n))) as typeof s.pi.getFlag;
	}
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

const NEW = ["detect_objects", "segment_at"];

test("a run without the flag registers, activates and records nothing", async (t) => {
	const { s, env } = await start(t, { detections: true }, undefined);
	assert.ok(s.active().includes("detect"));
	assert.ok(!NEW.some((n) => s.tools.has(n) || s.active().includes(n)));
	await s.emit("agent_start");
	await s.emit("session_shutdown");
	const r = s.entries.find((e) => e.type === RESULT_ENTRY)?.data;
	assert.ok(!("detector" in r) && !("detector_digest" in r.context_version));
	assert.equal(r.params.detector, "sam3");
	assert.ok(!env.calls.some((c) => /detect_objects|segment_at|detector_frame/.test(c.method)));
});

test("grounding-dino+sam3: the tools, their arguments, what the planner reads, and the records", async (t) => {
	let reply: unknown = found("mask");
	const { s, env, lines } = await start(
		t,
		{ flag: "grounding-dino+sam3" },
		{ ...DINO, sam3_model: "sam3.pt@1" },
		(c) => (["env.detect_objects", "env.segment_at"].includes(c.method) ? reply : undefined),
	);
	assert.ok(s.active().includes("finish"), lines);
	for (const n of [...NEW, "select_detection", "reject_detection"]) assert.ok(s.active().includes(n), n);
	assert.ok(!s.active().includes("detect"), "--detections is its own flag");
	const r = await s.run("detect_objects", { phrases: ["red cube", "Red  cube.", "bowl"], all: true, min_score: 0.3 });
	assert.deepEqual(env.calls.find((c) => c.method === "env.detect_objects")?.kwargs, {
		camera: "agentview",
		all: true,
		masks: true,
		phrases: ["Red  cube.", "bowl"],
		min_score: 0.3,
	});
	const [d] = r.details.detections;
	assert.deepEqual(
		[d.id, d.phrase, d.matched, d.score, d.centroid_pixel, d.region, d.mask_png_base64],
		["d1", "red cube", "cube", 0.912, [1, 1], undefined, undefined],
	);
	assert.equal(r.details.left_out, 2);
	assert.equal(r.content.filter((c: { type: string }) => c.type === "image").length, 1);
	assert.ok(
		s.entries.some((e) => JSON.stringify(e.data).includes('"d0"')),
		"the expired id is recorded",
	);
	await s.run("segment_at", { points: [[1, 2]], labels: [0], prompt: " cube ", camera: "wrist" });
	assert.deepEqual(env.calls.find((c) => c.method === "env.segment_at")?.kwargs, {
		camera: "wrist",
		points: [[1, 2]],
		labels: [0],
		prompt: "cube",
		min_score: 0.2,
	});
	reply = { found: false, observation: 3, ids: [], invalidated: [], reason: "no box", unsegmented: 1 };
	assert.deepEqual((await s.run("detect_objects", { phrases: ["bowl"] })).details, {
		found: false,
		camera: "agentview",
		error: "no box",
		unsegmented: 1,
	});
	assert.deepEqual((await s.run("detect_objects", { phrases: [" . "] })).details, {
		error: "each phrase must be non-empty",
	});
	await s.emit("agent_start");
	await s.emit("session_shutdown");
	const result = s.entries.find((e) => e.type === RESULT_ENTRY)?.data;
	assert.deepEqual(result.detector, {
		...DINO,
		masks: "sam3.pt@1",
		calls: { detect_objects: 3, segment_at: 1 },
		errors: 1,
	});
	assert.match(result.context_version.detector_digest, /^[0-9a-f]{64}$/);
	assert.match(JSON.stringify(result.modules), /obs\/detector:grounding-dino/);
	assert.match(JSON.stringify(result.modules), /obs\/segmenter:sam3/);
});

test("boxes alone: said to be boxes, and nothing to choose a mask with", async (t) => {
	const { s } = await start(t, { flag: "grounding-dino" }, DINO as Record<string, unknown>, (c) =>
		c.method === "env.detect_objects" ? found("box") : undefined,
	);
	assert.ok(s.active().includes("detect_objects"));
	for (const n of ["segment_at", "select_detection", "detect"]) assert.ok(!s.active().includes(n), n);
	assert.equal((await s.run("detect_objects", { phrases: ["cube"] })).details.detections[0].region, "box");
});

test("aux-model: the frame, the question, the boxes on that frame's observation, and its record", async (t) => {
	let answer: string | Error =
		'{"objects": [{"label": "cube", "bbox_2d": [0, 0, 500, 1000]}, {"label": "x", "bbox_2d": [0, 0, 9, 9]}]}';
	const { s, env } = await start(t, { flag: "aux-model", "aux-model": "p/eyes" }, { provider: "given" }, (c) => {
		if (c.method === "env.detector_frame") return { observation: 7, rgb: rgb(10, 20), invalidated: [] };
		return c.method === "env.detect_objects" ? found("box") : undefined;
	});
	const asked: string[] = [];
	const ctx = {
		model: { provider: "p", id: "session" },
		modelRegistry: {
			find: (provider: string, id: string) => ({ provider, id }),
			streamSimple: (m: { id: string }) => ({
				result: async () => {
					asked.push(m.id);
					if (answer instanceof Error) throw answer;
					return {
						stopReason: "stop",
						content: [{ type: "text", text: answer }],
						usage: { cost: { total: 0.1 } },
					};
				},
			}),
		},
	};
	const run = async (p: unknown) =>
		(await s.tools.get("detect_objects").execute("id", p, undefined, undefined, ctx)).details;
	const r = await run({ phrases: ["cube"] });
	assert.equal(r.boxes_not_asked_for, 1);
	assert.deepEqual(asked, ["eyes"]);
	assert.deepEqual(env.calls.find((c) => c.method === "env.detect_objects")?.kwargs, {
		camera: "agentview",
		all: false,
		masks: false,
		boxes: [{ box: [0, 0, 10, 10], phrase: "cube" }],
		observation: 7,
	});
	answer = "no idea";
	assert.match((await run({ phrases: ["cube"] })).error, /no boxes as JSON/);
	answer = new Error("overloaded");
	assert.match((await run({ phrases: ["cube"] })).error, /overloaded/);
	assert.equal(env.calls.filter((c) => c.method === "env.detect_objects").length, 1, "nothing is registered then");
	const asks = s.entries.filter((e) => e.type === DETECTOR_MODEL_ENTRY).map((e) => e.data);
	assert.equal(asks[0].model, "p/eyes");
	assert.deepEqual(asks[0].phrases, ["cube"]);
	assert.match(asks.at(-1).error, /overloaded/);
	await s.emit("agent_start");
	await s.emit("session_shutdown");
	const result = s.entries.find((e) => e.type === RESULT_ENTRY)?.data;
	assert.deepEqual(result.detector, {
		provider: "aux-model",
		model: "p/eyes",
		masks: null,
		calls: { detect_objects: 3 },
		errors: 2,
	});
});

test("a start the detector cannot serve gives no tools at all", async (t) => {
	for (const [values, caps, why] of [
		[{ flag: "owlv2" }, DINO, /detector is grounding-dino, not owlv2/],
		[{ flag: "owlv2" }, undefined, /started without --detector/],
		[{ flag: "yolo" }, undefined, /--detector yolo: one of/],
		[{ flag: "owlv2", units: "true" }, DINO, /cannot run in pure --units mode/],
	] as const) {
		const { s, lines } = await start(t, values, caps as Record<string, unknown> | undefined);
		assert.deepEqual(s.active(), [], JSON.stringify(values));
		assert.match(lines, why);
	}
});

test("the report compares the detector, and keeps results from before the flag as they were", () => {
	assert.ok(COMPARED.includes("detector"));
	const dir = mkdtempSync(join(tmpdir(), "detector-report-"));
	let n = 0;
	const report = (params: Record<string, unknown>, digest?: string) => {
		const out = join(dir, String(n++));
		mkdirSync(join(out, "ep"), { recursive: true });
		const context_version = { schema: 1, ...(digest ? { detector_digest: digest } : {}) };
		writeFileSync(join(out, "ep", "result.json"), JSON.stringify({ robot: "libero", params, context_version }));
		return buildReport(out).composition;
	};
	const old = report({ units: "" });
	assert.deepEqual(compositionDiff(old, report({ units: "", detector: "sam3" })), {});
	assert.deepEqual(Object.keys(compositionDiff(old, report({ units: "", detector: "owlv2" }, "a"))).sort(), [
		"detector",
		"params",
	]);
	const owl = { units: "", detector: "owlv2" };
	assert.deepEqual(Object.keys(compositionDiff(report(owl, "a"), report(owl, "b"))), ["detector"]);
});
