import assert from "node:assert/strict";
import { spawnSync } from "node:child_process";
import { createHash } from "node:crypto";
import { chmodSync, existsSync, mkdirSync, mkdtempSync, readFileSync, realpathSync, rmSync, writeFileSync } from "node:fs"; // biome-ignore format: one line
import { tmpdir } from "node:os";
import { join } from "node:path";
import test, { type TestContext } from "node:test";
import { fileURLToPath } from "node:url";
import { EXIT_REFUSED, type SceneAccount, type SceneBody, sceneRecord } from "../src/infra/gen-scene.ts";
import {
	accountError,
	type Reconstruction,
	type Replay,
	readReconstruction,
	recordingOf,
	recordingText,
	replayError,
	shortfalls,
} from "../src/infra/real2sim.ts";
import { artifactError, listArtifacts, readArtifact, writeArtifact } from "../src/infra/records.ts";

const SCRIPT = fileURLToPath(new URL("../src/scripts/real2sim.mjs", import.meta.url));
const sha = (s: string | Buffer) => createHash("sha256").update(s).digest("hex");
const tmp = (t: TestContext) => {
	const d = realpathSync(mkdtempSync(join(tmpdir(), "real2sim-")));
	t.after(() => rmSync(d, { recursive: true, force: true }));
	return d;
};

const CAN = "c".repeat(64);
const ROOM = "e".repeat(64);
const spec = (name: string) => ({
	version: 2,
	name,
	world: { size: [2, 2, 1] },
	bodies: [],
	assets: [
		{ name: "room", record: ROOM, pos: [0, 0, 0] },
		{ name: "can", record: CAN, pos: [0.1, 0, 0] },
	],
});
const text = (name: string) => `${JSON.stringify(spec(name), null, 1)}\n`;

/** The job's account of `spec(name)`: a can on a table with one door. */
const account = (name = "bench", over: (a: Reconstruction) => void = () => {}): Reconstruction => {
	const made = {
		material: "metal", mass_kg: 0.127, mass_by: "254 cm3 of metal", friction: 0.6, triangles: 4000, pieces: 1, in_hand: null,
		collider: { how: "one hull", good: true, hollow_kept: 1, sticks_out_mm: 0.6, missed_share: 0.004 },
	}; // biome-ignore format: one object
	const a: Reconstruction = {
		format: 1,
		name,
		recording: {
			sha256: "a".repeat(64),
			pictures: 40,
			labelled: 24,
			cameras: 3,
			depth_from: "sensor",
			up: "measured",
		},
		spec: { file: "spec.json", sha256: sha(text(name)) },
		scene_from_recording: [[1, 0, 0, -0.4], [0, 1, 0, 0], [0, 0, 1, -0.7], [0, 0, 0, 1]], // biome-ignore format: a matrix
		things: {
			can: { ...made, prompt: "soda can", kind: "free", asset: CAN, size_mm: [60, 60, 90], carried_by: ["right"], fit: { overlap: 0.96, pictures: 20, shape_by: "sam-3d-objects", stands_on: "board" } },
			door: { ...made, prompt: "cabinet door", kind: "hinge", asset: null, size_mm: [400, 18, 600], carried_by: [], fit: { overlap: 0.91, pictures: 12, shape_by: "boards" } },
		}, // biome-ignore format: a table
		corrections: null,
		left_out: [],
		room: { asset: ROOM, pieces: 12 },
		holds: { right: [{ from_s: 1, to_s: 3, object: "can", role: "carries" }] },
		made_with: { outlines: "sam3", shapes: "facebook/sam-3d-objects", mujoco: "3.3.0", coacd: null, drawn_on: "cpu" },
		options: { rounds: 1, seeds: 2, keep: 2, patience: 1 },
	};
	over(a);
	return a;
};
const run = (carried_s: number, on_its_way_s = carried_s) => ({
	carried_s,
	on_its_way_s,
	held_s: 2,
	holds: [{ gripper: "right", thing: "can", from_s: 1, to_s: 3, of_s: 2, carried_s, on_its_way_s }],
	places: [{ thing: "can", moved: true, median_mm: 1.2, end_mm: 2.4, on_its_way: 1 }],
});
const replay = (name = "bench", tied = 2, friction = 1.4): Replay => ({ format: 1, spec_sha256: sha(text(name)), tied: run(tied), friction: run(friction) }); // biome-ignore format: one line

/** The scene job's account of `spec(name)`. */
const sceneOf = (name = "bench", over: Partial<SceneAccount["audit"]> = {}): SceneAccount => {
	const rests = (moved: number) => ({ pos: [0, 0, 0], quat: [1, 0, 0, 0], moved, joints: {} });
	const audit: SceneAccount["audit"] = {
		mujoco: "3.3.0", settle_s: 2, penetration_tolerance: 0.001, loads: true, error: null, passed: true, reasons: [], steps: 1000,
		start: { deepest: 0, count: 0 }, non_finite: false, left_world: [], bodies: {}, assets: { room: rests(0), can: rests(0.0002) },
		energy: { potential: 1, kinetic: 0 }, at_rest: true, ...over,
	}; // biome-ignore format: a report
	const xml = `<mujoco model="${name}"/>\n`;
	return {
		format: 2, name, bodies: 0, assets: 2, robot: null, cameras: ["front"], files: [CAN, ROOM], spec: { file: "spec.json", sha256: sha(text(name)) },
		xml: { file: audit.passed ? "scene.xml" : "rejected.xml", sha256: sha(xml) }, mujoco: "3.3.0", audit, passed: audit.passed,
	}; // biome-ignore format: one object
};

test("a reconstruction is read only when its spec is the one it names and its replay is of that", (t) => {
	const work = tmp(t);
	const put = (a: unknown, body = text("bench"), r: unknown = replay()) => {
		writeFileSync(join(work, "reconstruction.json"), typeof a === "string" ? a : JSON.stringify(a));
		writeFileSync(join(work, "spec.json"), body);
		writeFileSync(join(work, "replay.json"), JSON.stringify(r));
	};
	assert.throws(() => readReconstruction(work), /no such file \(the job writes it when the scene is done\)/);
	put(account());
	assert.deepEqual(readReconstruction(work), { made: account(), replay: replay() });
	put(account(), text("other"));
	assert.throws(() => readReconstruction(work), /spec\.json is not the spec .* names \(its SHA-256 differs\)/);
	put(account(), text("bench"), replay("other"));
	assert.throws(() => readReconstruction(work), /replay\.json is of another spec than .* names/);
	put(account(), text("bench"), { ...replay(), tied: { carried_s: "all" } });
	assert.throws(() => readReconstruction(work), /replay\.json: tied does not say how long things were carried/);
	put("{");
	assert.throws(() => readReconstruction(work), /reconstruction\.json: /);
	put({ ...account(), format: 2 });
	assert.throws(() => readReconstruction(work), /reconstruction\.json: format is not 1/);
	put(account());
	rmSync(join(work, "replay.json"));
	assert.deepEqual(readReconstruction(work).replay, null);
	rmSync(join(work, "spec.json"));
	assert.throws(() => readReconstruction(work), /spec\.json: no such file, though .* names it/);
});

test("an account that is no reconstruction's is refused, field by field", () => {
	assert.equal(accountError(account()), undefined);
	const cases: [(a: any) => void, string][] = [
		[(a) => { delete a.name; }, "it has no name"],
		[(a) => { a.recording.sha256 = "abc"; }, "recording is not named by its SHA-256"],
		[(a) => { a.recording.pictures = "many"; }, "recording does not count its pictures and cameras"],
		[(a) => { a.spec.file = "../spec.json"; }, "spec is not spec.json with its SHA-256"],
		[(a) => { a.scene_from_recording.pop(); }, "scene_from_recording is not a 4x4 matrix"],
		[(a) => { a.scene_from_recording[0][0] = null; }, "scene_from_recording is not a 4x4 matrix"],
		[(a) => { a.things = {}; }, "things names nothing that was made"],
		[(a) => { a.things.can.asset = "can.json"; }, "can is no record of the store"],
		[(a) => { a.things.can.fit.overlap = 1.2; }, "can does not say how it fits the pictures"],
		[(a) => { delete a.things.can.collider.good; }, "can has no gates on its collider"],
		[(a) => { a.things.can.mass_kg = null; }, "can has no mass, friction or pieces"],
		[(a) => { delete a.corrections; }, "corrections is neither null nor an object"],
		[(a) => { a.left_out = [{ name: "cup" }]; }, "left_out is not a list of things with the reason"],
		[(a) => { delete a.holds; }, "holds does not name the grippers"],
		[(a) => { delete a.options; }, "made_with or options is missing"],
	]; // biome-ignore format: a table
	for (const [change, reason] of cases) assert.equal(accountError(account("bench", change)), reason);
	assert.equal(replayError(replay()), undefined);
	assert.equal(
		replayError({ ...replay(), friction: undefined }),
		"friction does not say how long things were carried",
	);
	assert.equal(replayError({ ...replay(), tied: { ...run(2), holds: [{}] } }), "tied does not list its holds");
	assert.equal(replayError({ ...replay(), spec_sha256: 7 }), "spec_sha256 is no SHA-256");
});

test("what is left out, fits badly, collides as something else or is lost makes a scene partial; friction alone does not", () => {
	assert.deepEqual(shortfalls({ made: account(), replay: replay("bench", 2, 0) }), []);
	assert.deepEqual(shortfalls({ made: account(), replay: null }), ["the replay was not made"]);
	assert.deepEqual(shortfalls({ made: account("bench", (a) => { a.holds = {}; }), replay: null }), []); // biome-ignore format: one line
	// One that slides in the hand as it did in the recording is not lost.
	assert.deepEqual(shortfalls({ made: account(), replay: { ...replay(), tied: run(0.7, 2) } }), []);
	const made = account("bench", (a) => {
		a.left_out.push({ name: "straw", why: "no picture shows enough of it" });
		a.things.can.fit.overlap = 0.61;
		a.things.can.collider = { how: "cut", good: false, hollow_kept: 0.4, sticks_out_mm: 7.1, missed_share: 0.02 };
	});
	assert.deepEqual(shortfalls({ made, replay: replay("bench", 0.7) }), [
		"straw is left out: no picture shows enough of it",
		"can fills 61% of its outlines",
		"the collider of can is not its shape: 40% of its hollows are kept, it sticks out 7.1 mm, and 2% of it is missed",
		"tied to it, can goes with the right gripper for 0.7 s and is on its recorded way for 0.7 s of the 2 s from 1 s on",
	]);
});

test("the record of a scene made from a recording says what it was made from", (t) => {
	const store = tmp(t);
	const known = { format: 1, names: { can: "can|tin" } };
	const made = account("bench", (a) => { a.corrections = known; }); // biome-ignore format: one line
	const block = recordingOf({ made, replay: replay() }, sceneOf());
	assert.deepEqual(block.corrections, known);
	assert.equal(block.things.can.moved, 0.0002);
	assert.equal(block.things.door.moved, null);
	assert.deepEqual(block.replay, {
		held_s: 2,
		tied: { carried_s: 2, on_its_way_s: 2 },
		friction: { carried_s: 1.4, on_its_way_s: 1.4 },
	});
	const record = sceneRecord("/runs/1", { account: sceneOf(), spec: spec("bench") }, { seeds: 2 }, [], block);
	assert.equal(artifactError(record), undefined);
	assert.equal(record.produced_by.pipeline, "infra/real2sim");
	const { id } = writeArtifact(store, record).record;
	assert.deepEqual((readArtifact(store, id).body as SceneBody).recording, block);
	const plain = sceneRecord("/runs/1", { account: sceneOf(), spec: spec("bench") });
	assert.equal(plain.produced_by.pipeline, "infra/gen_scene");
	assert.ok(!("recording" in plain.body));
	assert.equal(
		recordingText(block),
		[
			"  can: 60 x 60 x 90 mm, 127 g, 1 convex piece, fills 96% of its outlines in 20 pictures",
			"  door: 400 x 18 x 600 mm, 127 g, 1 convex piece, fills 91% of its outlines in 12 pictures",
			"  of the 2 s the recorded grippers have something, it goes with them for 2 s tied to them and for 1.4 s by friction alone, and is on its recorded way for 2 s and 1.4 s",
		].join("\n"),
	);
});

/**
 * A stand-in for the interpreter: notes how it was called, and of each job writes the files that lie in `answers/<job>`,
 * its last words from `answers/<job>.err`, and ends with the status in `answers/<job>.status`.
 */
const python = (
	work: string,
	jobs: Record<string, { files?: Record<string, string>; says?: string; status?: number }>,
) => {
	const answers = join(work, "answers");
	rmSync(answers, { recursive: true, force: true });
	for (const [job, { files = {}, says = "", status = 0 }] of Object.entries(jobs)) {
		mkdirSync(join(answers, job), { recursive: true });
		for (const [name, body] of Object.entries(files)) writeFileSync(join(answers, job, name), body);
		writeFileSync(join(answers, `${job}.err`), says);
		writeFileSync(join(answers, `${job}.status`), String(status));
	}
	const exe = join(work, "python");
	const script = `#!/bin/sh
job=\${2#pi_embodied_services.}
printf '%s\\n' "$job" "$@" --- >> "${work}/calls"
for a in "$@"; do
	case $last in --out) out=$a ;; esac
	case $a in --out=*) out=\${a#--out=} ;; esac
	last=$a
done
mkdir -p "$out"
for f in "${answers}/$job"/*; do [ -e "$f" ] && cp "$f" "$out"; done
cat "${answers}/$job.err" >&2
exit "$(cat "${answers}/$job.status")"
`;
	writeFileSync(exe, script);
	chmodSync(exe, 0o755);
	return exe;
};
const scene = (a = sceneOf(), name = "bench") => ({ files: { "scene.json": JSON.stringify(a), "spec.json": text(name), [a.xml.file]: `<mujoco model="${name}"/>\n` } }); // biome-ignore format: one line
const reconstructed = (a = account(), r: Replay | null = replay(a.name)) => ({ files: { "reconstruction.json": JSON.stringify(a), "spec.json": text(a.name), ...(r ? { "replay.json": JSON.stringify(r) } : {}) }, says: "outlines: 40 s\n" }); // biome-ignore format: one line
const launch = (work: string, args: string[], env: Record<string, string> = {}) =>
	spawnSync(process.execPath, ["--experimental-strip-types", "--no-warnings", SCRIPT, join(work, "out"), ...args], {
		encoding: "utf8",
		env: { ...process.env, PI_EMBODIED_DIRS_RECORDS: "", PI_EMBODIED_REAL2SIM_PYTHON: join(work, "python"), ...env },
	});
const WORDS = ["--recording", "rec", "--things", "things.json", "--assets", "assets"];

test("the launcher takes a recording to an audited scene and stores it", (t) => {
	const work = tmp(t);
	python(work, { "scenes.real2sim": reconstructed(), "scenes.gen": scene() });
	const ran = launch(work, [...WORDS, "--store", join(work, "records"), "--corrections", "known.json", "--gripper", "right=hand.json", "--seeds", "3", "--settle", "1"]); // biome-ignore format: one line
	assert.equal(ran.status, 0, ran.stderr);
	assert.match(ran.stderr, /^outlines: 40 s$/m);
	const said = JSON.parse(ran.stdout);
	assert.equal(said.status, "passed");
	assert.deepEqual(said.reasons, []);
	// The environment of a scene's training line is a puck that sees no assets, so there is none.
	assert.ok(!("train" in said));
	assert.doesNotMatch(ran.stderr, /rl-train/);
	assert.deepEqual(JSON.parse(readFileSync(join(work, "out", "real2sim.json"), "utf8")), said);
	const [stored] = listArtifacts(join(work, "records"));
	assert.equal(stored.id, said.record);
	assert.deepEqual(stored.produced_by.params, { rounds: 1, seeds: 2, keep: 2, patience: 1 });
	const calls = readFileSync(join(work, "calls"), "utf8").split("---\n");
	assert.match(calls[0], /^scenes\.real2sim\n-m\npi_embodied_services\.scenes\.real2sim\n--recording=\/.*\/rec\n--things=\/.*\/things\.json\n--corrections=\/.*\/known\.json\n--store=\/.*\/assets\n--out=.*\/out\/reconstruction\n--seeds=3\n--gripper=right=\/.*\/hand\.json\n$/); // biome-ignore format: one line
	assert.match(calls[1], /^scenes\.gen\n.*\n.*\n--spec\n.*\/out\/reconstruction\/spec\.json\n--out\n.*\/out\/scene\n--store\n\/.*\/assets\n--settle\n1\n$/); // biome-ignore format: one line
	// Another run does not write over it.
	assert.match(launch(work, WORDS).stderr, /real2sim\.json already exists/);
});

test("a partial scene is kept only when asked for, and a failed or a refused one never", (t) => {
	const work = tmp(t);
	const poor = account("bench", (a) => { a.things.can.fit.overlap = 0.6; }); // biome-ignore format: one line
	const again = () => rmSync(join(work, "out"), { recursive: true });
	python(work, { "scenes.real2sim": reconstructed(poor), "scenes.gen": scene() });
	const partial = launch(work, [...WORDS, "--text"]);
	assert.equal(partial.status, 1);
	assert.match(partial.stdout, /^partial: bench \(can fills 60% of its outlines\)\n {2}can: 60 x 60 x 90 mm/);
	again();
	assert.equal(launch(work, [...WORDS, "--keep-partial"]).status, 0);
	again();
	python(work, { "scenes.real2sim": reconstructed(account(), null), "scenes.gen": scene() });
	const early = JSON.parse(launch(work, [...WORDS, "--until", "scene"]).stdout);
	assert.deepEqual([early.status, early.reasons], ["partial", ["the replay was not made"]]);
	again();
	const fell = sceneOf("bench", { passed: false, reasons: ["can left the world"] });
	python(work, { "scenes.real2sim": reconstructed(), "scenes.gen": scene(fell) });
	const failed = launch(work, [...WORDS, "--keep-partial"]);
	assert.equal(failed.status, 1);
	assert.deepEqual(
		[JSON.parse(failed.stdout).status, JSON.parse(failed.stdout).reasons],
		["failed", ["can left the world"]],
	);
	again();
	python(work, {
		"scenes.real2sim": { says: "scenes.real2sim: things[0]: no word for it\n", status: EXIT_REFUSED },
		"scenes.gen": scene(),
	});
	const refused = JSON.parse(launch(work, WORDS).stdout);
	assert.deepEqual([refused.status, refused.error, refused.scene], ["refused", "things[0]: no word for it", null]);
	again();
	python(work, {
		"scenes.real2sim": { says: "scenes.real2sim: no answer from http://127.0.0.1:18300\n", status: 1 },
		"scenes.gen": scene(),
	});
	const broke = launch(work, WORDS);
	assert.equal(broke.status, 1);
	assert.match(broke.stderr, /real2sim: the scenes\.real2sim job exited 1: no answer from http/);
	assert.ok(!existsSync(join(work, "out", "real2sim.json")));
});

test("a refused run leaves no real2sim.json, and --again and --keep-partial replace one that is there", (t) => {
	const work = tmp(t);
	const file = join(work, "out", "real2sim.json");
	const refusal = (says: string) => ({ says: `${says}\n`, status: EXIT_REFUSED });
	// Refused by either job, the line it advises goes on.
	python(work, { "scenes.real2sim": refusal("scenes.real2sim: another list: begin --again outlines") });
	assert.match(launch(work, WORDS).stdout, /another list: begin --again outlines/);
	assert.ok(!existsSync(file));
	python(work, { "scenes.real2sim": reconstructed(), "scenes.gen": refusal("scenes.gen: too large") });
	assert.match(launch(work, [...WORDS, "--again", "outlines"]).stdout, /too large/);
	assert.ok(!existsSync(file));
	// A partial scene is kept later on, by the audit that is there.
	const poor = account("bench", (a) => { a.things.can.fit.overlap = 0.6; }); // biome-ignore format: one line
	python(work, { "scenes.real2sim": reconstructed(poor), "scenes.gen": scene() });
	assert.equal(launch(work, WORDS).status, 1);
	assert.match(launch(work, WORDS).stderr, /real2sim\.json already exists/);
	const kept = launch(work, [...WORDS, "--keep-partial", "--store", join(work, "records")]);
	assert.equal(kept.status, 0, kept.stderr);
	assert.equal(JSON.parse(readFileSync(file, "utf8")).record, listArtifacts(join(work, "records"))[0].id);
	const audits = () => readFileSync(join(work, "calls"), "utf8").match(/^scenes\.gen$/gm)?.length;
	assert.equal(audits(), 2);
	// Made anew it is another scene with an audit of its own, also when the run was stopped on the way.
	python(work, { "scenes.real2sim": reconstructed(account("other")), "scenes.gen": scene(sceneOf("other"), "other") });
	assert.equal(launch(work, [...WORDS, "--again", "outlines", "--until", "place"]).status, 0);
	assert.ok(!existsSync(file));
	const anew = launch(work, WORDS);
	assert.equal(anew.status, 0, anew.stderr);
	assert.equal(JSON.parse(readFileSync(file, "utf8")).scene.name, "other");
	python(work, { "scenes.real2sim": reconstructed(), "scenes.gen": scene() });
	assert.equal(launch(work, [...WORDS, "--again", "place"]).status, 0);
	assert.equal(JSON.parse(readFileSync(file, "utf8")).scene.name, "bench");
	assert.equal(audits(), 4);
});

test("a run goes on where it was stopped, ends after a stage, and never takes the audit of another spec", (t) => {
	const work = tmp(t);
	python(work, { "scenes.real2sim": reconstructed(), "scenes.gen": scene() });
	const until = launch(work, [...WORDS, "--until", "place"]);
	assert.equal(until.status, 0, until.stderr);
	assert.match(until.stderr, /reconstruction is done up to place/);
	assert.ok(!existsSync(join(work, "out", "real2sim.json")));
	assert.equal(launch(work, WORDS).status, 0);
	rmSync(join(work, "out", "real2sim.json"));
	assert.equal(launch(work, WORDS).status, 0);
	const jobs = () => readFileSync(join(work, "calls"), "utf8").match(/^scenes\.\w+$/gm);
	assert.deepEqual(jobs(), ["scenes.real2sim", "scenes.real2sim", "scenes.gen", "scenes.real2sim"]);
	rmSync(join(work, "out", "real2sim.json"));
	for (const [name, body] of Object.entries(scene(sceneOf("other"), "other").files))
		writeFileSync(join(work, "out", "scene", name), body);
	const other = launch(work, WORDS);
	assert.equal(other.status, 1);
	assert.match(
		other.stderr,
		/scene\.json is the account of another spec than .*: remove .*\/scene to have this one audited/,
	);
});

test("the launcher says what is wrong with its line", (t) => {
	const work = tmp(t);
	const cases: [string[], RegExp][] = [
		[WORDS.slice(2), /--recording is missing/],
		[WORDS.slice(0, 4), /--assets is missing/],
		[[...WORDS, "--parent", "scene-0123456789abcdef"], /--parent is a record: it needs --store/],
		[[...WORDS, "--gripper", "hand.json"], /--gripper hand\.json: name the recording's gripper and its file/],
		[[...WORDS, "--settle", "never"], /--settle/],
		[[...WORDS, "--model", "x"], /--model/],
	];
	for (const [args, reason] of cases) {
		const ran = launch(work, args);
		assert.equal(ran.status, 1);
		assert.match(ran.stderr, reason);
	}
	assert.ok(!existsSync(join(work, "calls")));
});
