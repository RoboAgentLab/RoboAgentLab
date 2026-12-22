import assert from "node:assert/strict";
import { spawnSync } from "node:child_process";
import { createHash } from "node:crypto";
import {
	chmodSync,
	existsSync,
	mkdirSync,
	mkdtempSync,
	readdirSync,
	readFileSync,
	realpathSync,
	rmSync,
	writeFileSync,
} from "node:fs";
import { tmpdir } from "node:os";
import { join, relative } from "node:path";
import test, { type TestContext } from "node:test";
import { fileURLToPath } from "node:url";
import { EXIT_REFUSED, type SceneAccount, type SceneBody, sceneRecord } from "../src/infra/gen-scene.ts";
import {
	accountError,
	capturedFrom,
	FORMAT,
	type Reconstruction,
	readReconstruction,
	shortfalls,
	viewsOf,
	viewsText,
} from "../src/infra/real2sim.ts";
import { artifactError, listArtifacts, makeArtifact, readArtifact, writeArtifact } from "../src/infra/records.ts";

const SCRIPT = fileURLToPath(new URL("../src/scripts/reconstruct.mjs", import.meta.url));
const sha = (s: string | Buffer) => createHash("sha256").update(s).digest("hex");
const tmp = (t: TestContext) => {
	const d = realpathSync(mkdtempSync(join(tmpdir(), "real2sim-")));
	t.after(() => rmSync(d, { recursive: true, force: true }));
	return d;
};

const spec = (name: string) => ({
	version: 1,
	name,
	world: { size: [2, 2, 1] },
	bodies: [
		{ name: "can", pos: [0, 0, 0.05], geoms: [{ type: "cylinder", radius: 0.03, length: 0.1 }] },
		{ name: "box", pos: [0.2, 0, 0.05], geoms: [{ type: "box", size: [0.1, 0.1, 0.1] }] },
	],
});
const text = (name: string) => `${JSON.stringify(spec(name), null, 2)}\n`;

/** A reconstruction's account of `spec(name)`, seen by two cameras. */
const account = (name = "table", over: (a: Reconstruction) => void = () => {}): Reconstruction => {
	const body = (name: string, form: string, open: string[], assumed: Record<string, string | number>) => ({
		name,
		object: name === "can" ? "Can" : name,
		form,
		on: "ground",
		verdict: "good" as const,
		explained: 0.9912,
		overreach: 0.001,
		median_error: 0.00021,
		open,
		assumed: { ...assumed, density: 1000, friction: 1 },
		moved_apart: [0, 0],
	});
	const a: Reconstruction = {
		format: 1,
		fitted: true,
		views: {
			sha256: "a".repeat(64),
			cameras: ["view_1", "view_2"],
			depth_from: "simulator",
			ids_from: "simulator",
			source: { scene: { name: "true_table", sha256: "b".repeat(64) } },
		},
		spec: { file: "spec.json", sha256: sha(text(name)) },
		scene_from_source: [[1, 0, 0, -0.4], [0, 1, 0, 0], [0, 0, 1, -0.7], [0, 0, 0, 1]], // biome-ignore format: a matrix
		objects: [body("can", "standing cylinder", [], {}), body("box", "box", ["+x"], { size_x: "as wide" })],
		left_out: [{ name: null, reason: "large", why: "it is 0.90 m long; at most 0.5 m is taken for an object", pixels: 812 }], // biome-ignore format: one line
		check: { pixels: 9000, agree: 0.987, scene_in_front: 0.005, scene_behind: 0.008 },
		options: { name },
		constants: { within: 0.01 },
	};
	over(a);
	return a;
};
const FIDELITY: NonNullable<Reconstruction["fidelity"]> = {
	matched_by: "name",
	objects: [
		{ object: "Can", body: "can", type: "standing cylinder", true_type: "standing cylinder", type_right: true, centre_error: 0.0004, iou: 0.98, size_errors: { radius: 0.0001 }, approximate: false },
		{ object: "box", body: "box", type: "box", true_type: "tilted box", type_right: false, centre_error: 0.0123, iou: 0.7, approximate: false },
	],
	missed: ["ball"],
	unmatched: [],
}; // biome-ignore format: a table

/** The scene job's account of `spec(name)`. */
const sceneOf = (name = "table", over: Partial<SceneAccount["audit"]> = {}): SceneAccount => {
	const audit: SceneAccount["audit"] = {
		mujoco: "3.3.0", settle_s: 2, penetration_tolerance: 0.001, loads: true, error: null, passed: true, reasons: [], steps: 1000,
		start: { deepest: 0, count: 0 }, non_finite: false, left_world: [],
		bodies: { can: { pos: [0, 0, 0.05], quat: [1, 0, 0, 0], moved: 0.0002 }, box: { pos: [0.2, 0, 0.05], quat: [1, 0, 0, 0], moved: 0 } },
		energy: { potential: 1, kinetic: 0 }, at_rest: true, ...over,
	}; // biome-ignore format: a report
	const xml = `<mujoco model="${name}"/>\n`;
	return {
		format: 1, name, bodies: 2, spec: { file: "spec.json", sha256: sha(text(name)) },
		xml: { file: audit.passed ? "scene.xml" : "rejected.xml", sha256: sha(xml) }, mujoco: "3.3.0", audit, passed: audit.passed,
	}; // biome-ignore format: one object
};

test("a reconstruction is read only when its account holds and the spec beside it is the one it names", (t) => {
	const work = tmp(t);
	const put = (a: unknown, body = text("table")) => {
		writeFileSync(join(work, "reconstruction.json"), typeof a === "string" ? a : JSON.stringify(a));
		writeFileSync(join(work, "spec.json"), body);
	};
	assert.throws(() => readReconstruction(work), /no such file \(the reconstruction job writes it last\)/);
	put(account());
	assert.deepEqual(readReconstruction(work), account());
	put(account(), text("other"));
	assert.throws(() => readReconstruction(work), /spec\.json is not the spec .* names \(its SHA-256 differs\)/);
	rmSync(join(work, "spec.json"));
	assert.throws(() => readReconstruction(work), /spec\.json: no such file, though .* names it/);
	put("{");
	assert.throws(() => readReconstruction(work), /reconstruction\.json: /);
	put({ ...account(), format: 2 });
	assert.throws(() => readReconstruction(work), /reconstruction\.json: format is not 1/);
});

test("an account that is no reconstruction's is refused, field by field", () => {
	assert.equal(accountError(account()), undefined);
	assert.equal(accountError(account("table", (a) => { a.fidelity = FIDELITY; delete a.views.source; })), undefined); // biome-ignore format: one line
	const views = "views does not name the file's SHA-256 and its cameras";
	const from = "views does not say where the depth and the masks came from";
	const spec_ = "spec is not spec.json with its SHA-256";
	const frame = "scene_from_source is not a 4x4 matrix";
	const list = "objects is not a list of 1 to 64 bodies";
	const left = "left_out is not a list of things with the reason";
	const cases: [(a: any) => void, string][] = [
		[(a) => { a.format = 0; }, "format is not 1"],
		[(a) => { a.fitted = false; }, "it scores a scene and reconstructs none"],
		[(a) => { a.views = null; }, views],
		[(a) => { a.views.sha256 = "abc"; }, views],
		[(a) => { a.views.cameras = []; }, views],
		[(a) => { a.views.cameras = [1]; }, views],
		[(a) => { delete a.views.depth_from; }, from],
		[(a) => { a.views.ids_from = 0; }, from],
		[(a) => { a.views.source = "a file"; }, "views.source is not an object"],
		[(a) => { a.spec.file = "../spec.json"; }, spec_],
		[(a) => { a.spec.sha256 = ""; }, spec_],
		[(a) => { a.scene_from_source.pop(); }, frame],
		[(a) => { a.scene_from_source[2] = [0, 0, 1]; }, frame],
		[(a) => { a.scene_from_source[2][3] = null; }, frame],
		[(a) => { a.objects = []; }, list],
		[(a) => { a.objects = Array.from({ length: 65 }, () => a.objects[0]); }, list],
		[(a) => { a.objects[1] = null; }, "a body has no name or shape"],
		[(a) => { delete a.objects[1].form; }, "a body has no name or shape"],
		[(a) => { a.objects[1].verdict = "fine"; }, "box has no verdict"],
		[(a) => { a.objects[1].explained = null; }, "box has no numbers behind its verdict"],
		[(a) => { a.objects[1].overreach = 1.1; }, "box has no numbers behind its verdict"],
		[(a) => { a.objects[1].open = null; }, "box does not say what the views left open"],
		[(a) => { a.objects[1].assumed = []; }, "box does not say what the views left open"],
		[(a) => { a.objects[1].name = "can"; }, "two bodies have one name"],
		[(a) => { a.left_out = null; }, left],
		[(a) => { a.left_out[0].why = null; }, left],
		[(a) => { delete a.left_out[0].reason; }, left],
		[(a) => { a.check.agree = "most"; }, "check does not say how much of the views the scene gives"],
		[(a) => { a.fidelity = { objects: 2 }; }, "fidelity is not a comparison per object"],
		[(a) => { delete a.options; }, "options or constants is missing"],
		[(a) => { a.constants = 1; }, "options or constants is missing"],
	]; // biome-ignore format: a table
	for (const [edit, error] of cases) assert.equal(accountError(account("table", edit)), error, error);
	for (const v of [null, [], "x"]) assert.equal(accountError(v), "not an object");
});

test("what the views name and the scene lacks makes it partial; what nobody asked about does not", () => {
	assert.deepEqual(shortfalls(account()), []);
	const poor = account("table", (a) => {
		a.objects[1].verdict = "poor";
		a.objects[1].explained = 0.4321;
		a.left_out.push({ name: "Mug", reason: "few", why: "12 pixels show it; 40 are needed", pixels: 12 });
	});
	assert.deepEqual(shortfalls(poor), [
		"box, a box, explains its pixels poorly: 43.2% of them within 1 cm",
		"Mug is left out: 12 pixels show it; 40 are needed",
	]);
});

test("a scene is a capture's when one of the files captured is its model", () => {
	assert.deepEqual(capturedFrom(account()), ["b".repeat(64)]);
	const of = (source: Record<string, unknown> | undefined) =>
		capturedFrom(account("table", (a) => { a.views.source = source; })); // biome-ignore format: one line
	assert.deepEqual(of(undefined), []);
	assert.deepEqual(of({ files: { "front.depth": { name: "d.npy", sha256: "c".repeat(64) } } }), []);
	assert.deepEqual(of({ env: { id: "PiScene-v0", kwargs: {}, assets: { scene: "d".repeat(64) }, seed: 0 } }), ["d".repeat(64)]); // biome-ignore format: one line
	assert.deepEqual(of({ env: { id: "Other-v0" } }), []);
});

test("the record of a scene made from views says what they were and what they left open; any other is as it was", () => {
	const a = account("table", (x) => { x.fidelity = FIDELITY; }); // biome-ignore format: one line
	const read = { account: sceneOf(), spec: spec("table") };
	const views = viewsOf(a, read.account);
	const r = sceneRecord("/runs/1/scene", read, { options: a.options }, [`scene-${"0".repeat(16)}`], views);
	assert.equal(artifactError(r), undefined);
	assert.deepEqual(r.produced_by, { pipeline: "infra/real2sim", params: { options: { name: "table" } }, run: "/runs/1/scene" }); // biome-ignore format: one line
	assert.deepEqual(r.parents, [`scene-${"0".repeat(16)}`]);
	assert.deepEqual(r.body.views, {
		...a.views,
		scene_from_source: a.scene_from_source,
		objects: [
			{ ...a.objects[0], moved: 0.0002 },
			{ ...a.objects[1], moved: 0 },
		],
		left_out: a.left_out,
		check: a.check,
		fidelity: FIDELITY,
	});
	const { views: _, ...rest } = r.body;
	const plain = sceneRecord("/runs/1/scene", read);
	assert.deepEqual(plain.body, rest);
	assert.ok(!("views" in plain.body));
	assert.equal(plain.produced_by.pipeline, "infra/gen_scene");
	// The same scene seen in other views is another record: what is known of it is not the same.
	const other = viewsOf(account("table", (x) => { x.views.sha256 = "c".repeat(64); x.fidelity = FIDELITY; }), read.account); // biome-ignore format: one line
	assert.notEqual(sceneRecord("/runs/2/scene", read, {}, [], other).id, sceneRecord("/runs/2/scene", read, {}, [], views).id); // biome-ignore format: one line
	// The numbers of an audit that stopped before anything settled are not made up.
	const fell = viewsOf(a, sceneOf("table", { passed: false, reasons: ["x"], bodies: undefined }));
	assert.deepEqual(fell.objects.map((o) => o.moved), [null, null]); // biome-ignore format: one line
});

test("a reconstruction in a terminal: a line per body, what was left out, and how far off the truth", () => {
	const a = account("table", (x) => { x.fidelity = FIDELITY; x.left_out[0].name = "Wall"; }); // biome-ignore format: one line
	assert.equal(
		viewsText(viewsOf(a, sceneOf())),
		[
			"  can: standing cylinder, good (99.1% of its pixels within 1 cm); assumed density 1000, friction 1",
			"  box: box, good (99.1% of its pixels within 1 cm); open at +x; assumed size_x as wide, density 1000, friction 1",
			"  left out Wall: it is 0.90 m long; at most 0.5 m is taken for an object",
			"  the scene gives 98.7% of the views' depth within 1 cm",
			"  against the truth: 1 of 3 the right shape, centres within 12.3 mm, overlap at least 0.70",
		].join("\n"),
	);
	const without = viewsText(viewsOf(account(), sceneOf()));
	assert.match(without, /^ {2}left out a group of 812 pixels: it is 0\.90 m long/m);
	assert.ok(!without.includes("truth"));
	const none = account("table", (x) => { x.fidelity = { ...FIDELITY, objects: [] }; }); // biome-ignore format: one line
	assert.ok(!viewsText(viewsOf(none, sceneOf())).includes("truth"));
});

test("the numbers named here are the services'", () => {
	const job = readFileSync(
		fileURLToPath(new URL("../../../services/pi_embodied_services/scenes/reconstruct.py", import.meta.url)),
		"utf8",
	);
	assert.match(job, new RegExp(`^FORMAT = ${FORMAT}$`, "m"));
	assert.match(job, new RegExp(`^EXIT_REFUSED = ${EXIT_REFUSED}$`, "m"));
});

/**
 * A stand-in python for the three jobs. The capture writes the scene's digest, or the environment's id, into views.npz
 * (a stand-in too: one JSON object), and the reconstruction takes it into its account. The reconstruction is steered by
 * `--name`: `refuse` exits 4 and `broken` 1, `poor` explains a body poorly, `scored` writes the account of a scene that
 * was only scored. So is the scene job, by the spec's name: `topples` fails the audit, `liar` accounts for another spec,
 * `no_spec` is refused, and every job leaves MUJOCO_LOG.TXT where it runs.
 */
function standIn(work: string) {
	const python = join(work, "python");
	const good = account();
	writeFileSync(
		python,
		`#!/usr/bin/env node
const fs = require("node:fs"), path = require("node:path"), crypto = require("node:crypto");
const a = process.argv.slice(2), job = a[1].split(".").at(-1), sha = (b) => crypto.createHash("sha256").update(b).digest("hex");
fs.appendFileSync(${JSON.stringify(join(work, "calls"))}, JSON.stringify({ job, args: a.slice(2), cwd: process.cwd(), path: process.env.PYTHONPATH }) + "\\n");
const arg = (n) => { const i = a.indexOf(n); return i >= 0 ? a[i + 1] : a.find((w) => w.startsWith(n + "="))?.slice(n.length + 1); };
const out = arg("--out"), say = (why, code) => { console.error("Traceback (most recent call last):\\nscenes." + job + ": " + why); process.exit(code); };
if (job === "capture") {
	if (arg("--fovy") === "0") say("--fovy must be in [5, 150], not 0.0", 1);
	const source = arg("--scene") ? { scene: { name: "true_table", sha256: sha(fs.readFileSync(arg("--scene"))) } } : { env: { id: arg("--env"), assets: { scene: "d".repeat(64) } } };
	fs.writeFileSync(out, JSON.stringify(source), { flag: "wx" });
} else if (job === "reconstruct") {
	fs.writeFileSync("MUJOCO_LOG.TXT", process.cwd());
	const name = arg("--name") ?? "table", views = fs.readFileSync(arg("--views"));
	if (name === "refuse") say("the views show nothing to reconstruct: no pixel stands above the support", 4);
	if (name === "broken") say("mug is not one of the objects: box, can", 1);
	const account = ${JSON.stringify(good)}, spec = JSON.stringify({ ...${JSON.stringify(spec("table"))}, name }, null, 2) + "\\n";
	account.spec.sha256 = sha(spec); account.options.name = name; account.views.sha256 = sha(views); account.views.source = JSON.parse(views);
	if (name === "poor") Object.assign(account.objects[0], { verdict: "poor", explained: 0.5 });
	if (name === "scored") account.fitted = false;
	fs.writeFileSync(path.join(out, "spec.json"), spec); fs.writeFileSync(path.join(out, "reconstruction.json"), JSON.stringify(account), { flag: "wx" });
} else {
	fs.writeFileSync("MUJOCO_LOG.TXT", process.cwd());
	const raw = fs.readFileSync(arg("--spec"), "utf8"), name = JSON.parse(raw).name;
	if (name === "no_spec") say("bodies[0].pos: it is not inside the world", 4);
	const fails = name === "topples", kept = name === "liar" ? raw + " " : raw, xml = '<mujoco model="' + name + '"/>\\n';
	const account = fails ? ${JSON.stringify(sceneOf("table", { passed: false, reasons: ["box and can overlap by 0.004 m at the start"], start: { deepest: 0.004, count: 1 } }))} : ${JSON.stringify(sceneOf())};
	Object.assign(account, { name, spec: { file: "spec.json", sha256: sha(kept) } }); account.xml.sha256 = sha(xml);
	fs.mkdirSync(out, { recursive: true });
	fs.writeFileSync(path.join(out, "spec.json"), kept); fs.writeFileSync(path.join(out, account.xml.file), xml); fs.writeFileSync(path.join(out, "scene.json"), JSON.stringify(account));
}
`,
	);
	chmodSync(python, 0o755);
	for (const d of ["home", "launch"]) mkdirSync(join(work, d));
	const scene = join(work, "true.xml");
	writeFileSync(scene, '<mujoco model="true_table"/>\n');
	return { python, scene, store: join(work, "store") };
}
type Call = { job: string; args: string[]; cwd: string; path: string };
const calls = (work: string): Call[] =>
	existsSync(join(work, "calls"))
		? readFileSync(join(work, "calls"), "utf8").trim().split("\n").map((l) => JSON.parse(l)) // biome-ignore format: one line
		: [];
/** The launcher with a HOME of its own, started from an empty directory. */
const run = (work: string, args: string[], env: Record<string, string> = {}) => {
	rmSync(join(work, "calls"), { force: true });
	const r = spawnSync(process.execPath, ["--experimental-strip-types", "--no-warnings", SCRIPT, ...args], {
		cwd: join(work, "launch"),
		encoding: "utf8",
		env: { ...process.env, HOME: join(work, "home"), PI_EMBODIED_DIRS_RECORDS: "", PI_EMBODIED_RL_PYTHON: "", PYTHONPATH: "", ...env }, // biome-ignore format: one object
	});
	assert.deepEqual(readdirSync(join(work, "home")), [], "nothing is written into HOME");
	return r;
};
/** A stored scene whose model is `xml`, as gen-scene.mjs stores one. */
const stored = (store: string, xml: string) =>
	writeArtifact(store, makeArtifact("scene", { name: "true_table", xml_sha256: sha(xml) }, { pipeline: "infra/gen_scene" })).record.id; // biome-ignore format: one line

test("reconstruct.mjs: a scene is captured, reconstructed and audited, and the scene that passed is a child of the one it was taken of", (t) => {
	const work = tmp(t);
	const { python, scene, store } = standIn(work);
	const parent = stored(store, readFileSync(scene, "utf8"));
	const from = (p: string) => relative(join(work, "launch"), p);
	const dir = join(work, "run");
	const line = [from(dir), "--scene", from(scene), "--view-count", "2", "--elevation=-10", "--objects", "can,box", "--noise", "0.002", "--name", "table",
		"--mass", "can=0.3", "--mass", "box=1", "--settle", "3", "--python", from(python), "--store", store, "--parent", parent]; // biome-ignore format: one list
	const r = run(work, line, { PYTHONPATH: "lib:/abs/lib" });
	assert.equal(r.status, 0, r.stderr);
	const [capture, reconstruct, gen] = calls(work);
	assert.deepEqual(capture.args, ["--out", join(dir, "views.npz"), "--scene", scene, "--views=2", "--elevation=-10", "--objects=can,box", "--noise=0.002"]); // biome-ignore format: one line
	assert.deepEqual(reconstruct.args, ["--views", join(dir, "views.npz"), "--out", dir, "--name=table", "--mass=can=0.3", "--mass=box=1"]); // biome-ignore format: one line
	assert.deepEqual(gen.args, ["--spec", join(dir, "spec.json"), "--out", join(dir, "scene"), "--settle", "3"]);
	assert.deepEqual([capture, reconstruct, gen].map((c) => [c.job, c.cwd]), [["capture", dir], ["reconstruct", dir], ["gen", dir]]); // biome-ignore format: one line
	assert.deepEqual(gen.path.split(":").slice(1), [join(work, "launch", "lib"), "/abs/lib"]);
	assert.deepEqual(readdirSync(join(work, "launch")), [], "nothing is written where the launcher was started");
	assert.deepEqual(readdirSync(dir).sort(), ["MUJOCO_LOG.TXT", "real2sim.json", "reconstruction.json", "scene", "spec.json", "views.npz"]); // biome-ignore format: one line

	const result = JSON.parse(r.stdout);
	assert.deepEqual(result, JSON.parse(readFileSync(join(dir, "real2sim.json"), "utf8")));
	assert.deepEqual([result.status, result.error, result.reasons], ["passed", null, []]);
	assert.equal(result.views_file, join(dir, "views.npz"));
	assert.equal(result.scene.xml_sha256, sha('<mujoco model="table"/>\n'));
	assert.match(result.train, /rl-train\.mjs .*run\/train --env PiScene-v0 .*run\/scene\/scene\.xml.* --python /);
	assert.ok(r.stderr.includes(`train on it: ${result.train}`));

	const record = readArtifact<SceneBody>(store, result.record);
	assert.deepEqual([record.kind, record.parents], ["scene", [parent]]);
	assert.equal(record.produced_by.pipeline, "infra/real2sim");
	assert.deepEqual(record.produced_by.params, { options: { name: "table" }, constants: { within: 0.01 } });
	assert.deepEqual(record.body.views, result.views);
	assert.deepEqual(record.body.views?.source, { scene: { name: "true_table", sha256: sha(readFileSync(scene)) } });
	assert.equal(record.body.views?.sha256, sha(readFileSync(join(dir, "views.npz"))));
	// Made again elsewhere it is the same record; in the same directory it is not made again.
	const again = run(work, [join(work, "again"), ...line.slice(1)]);
	assert.equal(JSON.parse(again.stdout).record, record.id);
	assert.match(again.stderr, new RegExp(`already stored ${record.id}`));
	const over = run(work, line);
	assert.equal(over.status, 1);
	assert.match(over.stderr, /real2sim\.json already exists: a run never overwrites another's/);
	assert.deepEqual(calls(work), []);
});

test("reconstruct.mjs: views of a file are reconstructed without a capture, and the default interpreter is the trainer's to find", (t) => {
	const work = tmp(t);
	const { python } = standIn(work);
	const file = join(work, "views.npz");
	writeFileSync(file, JSON.stringify({ files: { "front.depth": { name: "d.npy", sha256: "e".repeat(64) } } }));
	const r = run(work, [join(work, "run"), "--views", file, "--text"], { PI_EMBODIED_RL_PYTHON: python });
	assert.equal(r.status, 0, r.stderr);
	assert.deepEqual(calls(work).map((c) => c.job), ["reconstruct", "gen"]); // biome-ignore format: one line
	assert.deepEqual(calls(work)[0].args, ["--views", file, "--out", join(work, "run")]);
	assert.equal(r.stdout, `passed: table\n${viewsText(viewsOf(account(), sceneOf()))}\n`);
	assert.ok(!r.stderr.includes("--python") && /train on it: node /.test(r.stderr));
	const { record, views } = JSON.parse(readFileSync(join(work, "run", "real2sim.json"), "utf8"));
	assert.equal(record, null);
	assert.equal(views.sha256, sha(readFileSync(file)));
});

test("reconstruct.mjs: an environment is captured where the launcher was started, by the kwargs as they were written", (t) => {
	const work = tmp(t);
	const { python, store } = standIn(work);
	const dir = join(work, "run");
	const kwargs = '{ "scene": "./here/scene.xml" }';
	const line = ["--env", "PiScene-v0", "--import", "one", "--import", "two.b", "--kwargs", kwargs, "--seed", "7", "--camera", "front", "--camera", "side", "--size", "160x120", "--python", python]; // biome-ignore format: one list
	const r = run(work, [dir, ...line]);
	assert.equal(r.status, 0, r.stderr);
	const [capture, ...rest] = calls(work);
	assert.deepEqual(capture.args, ["--out", join(dir, "views.npz"), "--env=PiScene-v0", "--import=one", "--import=two.b", `--kwargs=${kwargs}`, "--seed=7", "--camera=front", "--camera=side", "--size=160x120"]); // biome-ignore format: one line
	assert.equal(capture.cwd, join(work, "launch"));
	assert.deepEqual(rest.map((c) => c.cwd), [dir, dir]); // biome-ignore format: one line
	// A scene the environment was made of is a parent too, by its file's digest.
	const parent = writeArtifact(store, makeArtifact("scene", { xml_sha256: "d".repeat(64) }, { pipeline: "infra/gen_scene" })).record.id; // biome-ignore format: one line
	const child = run(work, [join(work, "child"), ...line, "--store", store, "--parent", parent]);
	assert.equal(child.status, 0, child.stderr);
	assert.deepEqual(readArtifact(store, JSON.parse(child.stdout).record).parents, [parent]);
});

test("reconstruct.mjs: only a scene that passed is kept, and a partial one when it is asked for", (t) => {
	const work = tmp(t);
	const { python, scene, store } = standIn(work);
	const go = (dir: string, ...args: string[]) => {
		const r = run(work, [join(work, dir), "--scene", scene, "--python", python, "--store", store, ...args]);
		return { status: r.status, err: r.stderr, result: JSON.parse(r.stdout) };
	};
	const poor = go("poor", "--name", "poor");
	assert.equal(poor.status, 1);
	assert.deepEqual([poor.result.status, poor.result.record, poor.result.train], ["partial", null, null]);
	assert.deepEqual(poor.result.reasons, ["can, a standing cylinder, explains its pixels poorly: 50.0% of them within 1 cm"]); // biome-ignore format: one line
	assert.ok(!poor.err.includes("train on it") && !existsSync(store));

	const topples = go("topples", "--name", "topples", "--keep-partial");
	assert.equal(topples.status, 1);
	assert.deepEqual([topples.result.status, topples.result.record, topples.result.train], ["failed", null, null]);
	assert.deepEqual(topples.result.reasons, ["box and can overlap by 0.004 m at the start"]);
	assert.deepEqual([topples.result.scene.xml, existsSync(store)], ["rejected.xml", false]);

	for (const [name, why, jobs] of [
		["refuse", "the views show nothing to reconstruct: no pixel stands above the support", 2],
		["no_spec", "bodies[0].pos: it is not inside the world", 3],
	] as const) {
		const refused = go(name, "--name", name, "--keep-partial");
		assert.equal(refused.status, 1);
		assert.equal(calls(work).length, jobs);
		assert.deepEqual(refused.result, { status: "refused", error: why, reasons: [], views_file: join(work, name, "views.npz"), views: null, scene: null, record: null, train: null }); // biome-ignore format: one line
		assert.ok(existsSync(join(work, name, "real2sim.json")) && !existsSync(store));
	}

	const kept = go("kept", "--name", "poor", "--keep-partial");
	assert.equal(kept.status, 0);
	assert.equal(kept.result.status, "partial");
	assert.match(kept.err, /train on it: /);
	const body = readArtifact<SceneBody>(store, kept.result.record).body;
	assert.deepEqual(body.views?.objects.map((o) => o.verdict), ["poor", "good"]); // biome-ignore format: one line
	assert.equal(listArtifacts(store).length, 1);
	const said = run(work, [join(work, "said"), "--scene", scene, "--python", python, "--name", "refuse", "--text"]);
	assert.equal(said.stdout, "refused (the views show nothing to reconstruct: no pixel stands above the support)\n");
});

test("reconstruct.mjs: a parent is the scene the views were taken of, or the run is no child of it", (t) => {
	const work = tmp(t);
	const { python, scene, store } = standIn(work);
	const other = stored(store, "<mujoco/>");
	const asset = writeArtifact(store, makeArtifact("asset", { xml_sha256: sha(readFileSync(scene)) }, { pipeline: "infra/gen_asset" })).record.id; // biome-ignore format: one line
	const go = (dir: string, ...args: string[]) => run(work, [join(work, dir), "--scene", scene, "--python", python, ...args]); // biome-ignore format: one line
	const wrong = go("other", "--store", store, "--parent", other);
	assert.equal(wrong.status, 1);
	assert.match(wrong.stderr, /--parent scene-\w+ is not the scene the views were taken of/);
	assert.equal(listArtifacts(store).length, 2);
	assert.deepEqual(calls(work).map((c) => c.job), ["capture", "reconstruct"]); // biome-ignore format: one line
	for (const [args, why] of [
		[["--parent", other], /--parent is a record: it needs --store/],
		[["--store", store, "--parent", asset], /--parent asset-\w+ is no scene/],
		[["--store", store, "--parent", "scene-0123456789abcdef"], /no such record/],
	] as const) {
		const r = go("none", ...args);
		assert.equal(r.status, 1);
		assert.match(r.stderr, why);
		assert.deepEqual([calls(work), existsSync(join(work, "none"))], [[], false]);
	}
});

test("reconstruct.mjs: a line that names no views, or gives one job another's words, is refused before anything is made", (t) => {
	const work = tmp(t);
	const { python, scene } = standIn(work);
	const what = /name what the views are, or are of: --views <file>, --scene <scene\.xml> or --env <gymnasium id>/;
	const cases: [string[], RegExp][] = [
		[["--scene", scene, "more"], /usage: reconstruct\.mjs <dir>/],
		[[], what],
		[["--scene", scene, "--env", "PiScene-v0"], what],
		[["--scene", scene, "--views", "v.npz"], what],
		[["--scene", scene, "--kwargs", "{}"], /--kwargs is an environment's: it needs --env/],
		[["--views", "v.npz", "--import", "x"], /--import is an environment's: it needs --env/],
		[["--scene", scene, "--seed", "1"], /--seed is an environment's: it needs --env/],
		...["view-count", "distance", "elevation", "fovy", "camera", "size", "objects", "noise", "noise-seed"].map(
			(o): [string[], RegExp] => [["--views", "v.npz", `--${o}`, "3"], new RegExp(`--${o} is the capture's: it needs --scene or --env`)], // biome-ignore format: one line
		),
		[["--env", "PiScene-v0", "--kwargs", "[1]"], /--kwargs must be a JSON object/],
		[["--scene", scene, "--settle", "0.001"], /--settle must be a number in \[0\.002, 60\], not 0\.001/],
		[["--scene", scene, "--penetration", "x"], /--penetration must be a number in \[0, 1\], not x/],
		[["--scene", scene, "--depth", "1"], /--depth/],
	];
	for (const [args, why] of cases) {
		const r = run(work, [join(work, "run"), "--python", python, ...args]);
		assert.equal(r.status, 1, args.join(" "));
		assert.match(r.stderr, why);
		assert.deepEqual([calls(work), existsSync(join(work, "run")), r.stdout], [[], false, ""]);
	}
});

test("reconstruct.mjs: a job that fails, or answers for something else, ends the run with its reason and keeps nothing", (t) => {
	const work = tmp(t);
	const { python, scene, store } = standIn(work);
	const go = (dir: string, ...args: string[]) => run(work, [join(work, dir), "--store", store, "--python", python, ...args]); // biome-ignore format: one line
	for (const [name, args, why] of [
		["fovy", ["--scene", scene, "--fovy", "0"], "the scenes.capture job exited 1: --fovy must be in [5, 150], not 0.0"],
		["broken", ["--scene", scene, "--name", "broken"], "the scenes.reconstruct job exited 1: mug is not one of the objects: box, can"],
		["scored", ["--scene", scene, "--name", "scored"], "it scores a scene and reconstructs none"],
		["liar", ["--scene", scene, "--name", "liar"], "scene.json is the account of another spec than"],
		["no_python", ["--scene", scene, "--python", join(work, "nobody")], "nobody: "],
	] as const) {
		const r = go(name, ...args);
		assert.equal(r.status, 1, name);
		assert.ok(r.stderr.includes(why), r.stderr);
		assert.deepEqual([r.stdout, existsSync(join(work, name, "real2sim.json")), existsSync(store)], ["", false, false]);
	} // biome-ignore format: a table
	// The views of a run that stopped after its capture are still there to be taken up.
	const up = go("broken", "--views", join(work, "broken", "views.npz"));
	assert.equal(up.status, 0, up.stderr);
	assert.deepEqual(calls(work).map((c) => c.job), ["reconstruct", "gen"]); // biome-ignore format: one line
});
