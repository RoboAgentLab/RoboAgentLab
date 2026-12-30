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
import test from "node:test";
import { fileURLToPath } from "node:url";
import { type ArticulatedAsset, articulatedAssetRecord } from "../src/infra/asset.ts";
import {
	accountError,
	auditLine,
	extractSpec,
	inlineAssets,
	jobReason,
	MAX_ASSETS,
	MAX_SETTLE_S,
	MAX_WIDE_ASSETS,
	MIN_SETTLE_S,
	readScene,
	readVariants,
	type SceneAccount,
	type SceneBody,
	SPEC_BYTES,
	SYSTEM_PROMPT,
	scenePrompt,
	sceneRecord,
	shellLine,
	specError,
	trainArgs,
} from "../src/infra/gen-scene.ts";
import {
	artifactError,
	digestOf,
	listArtifacts,
	makeArtifact,
	readArtifact,
	writeArtifact,
} from "../src/infra/records.ts";

const SCRIPT = fileURLToPath(new URL("../src/scripts/gen-scene.mjs", import.meta.url));
const TRAINER = fileURLToPath(new URL("../src/scripts/rl-train.mjs", import.meta.url));
const sha = (s: string | Buffer) => createHash("sha256").update(s).digest("hex");

/** A spec: one box on the ground. `description` steers the stand-in scene job (see `standIns`). */
const spec = (name: string, over: Record<string, unknown> = {}) => ({
	version: 1,
	name,
	world: { size: [2, 2, 1] },
	bodies: [{ name: "block", pos: [0.3, 0, 0.05], geoms: [{ type: "box", size: [0.1, 0.1, 0.1], mass: 0.2 }] }],
	...over,
});
const text = (name: string, over: Record<string, unknown> = {}) => `${JSON.stringify(spec(name, over), null, 1)}\n`;
const fenced = (name: string, over: Record<string, unknown> = {}) =>
	`A scene.\n\`\`\`json\n${text(name, over)}\`\`\`\nDone.\n`;

test("the prompt states what the scene is for and the scenes already kept; the system prompt states the format", () => {
	assert.equal(scenePrompt(" a table with two cups ", []), "Scene: a table with two cups\n\nWrite the scene spec.");
	assert.equal(
		scenePrompt("a table", ["table_a (3 bodies)", "table_b (1 body)"]),
		"Scene: a table\n\nScenes already kept (propose a different one):\n- table_a (3 bodies)\n- table_b (1 body)\n\nWrite the scene spec.",
	);
	for (const word of ['"version": 1', "box", "sphere", "cylinder", "capsule", "whole dimensions", "any other key is refused"])
		assert.ok(SYSTEM_PROMPT.includes(word), word); // biome-ignore format: one list
});

test("a reply's spec is its last fenced JSON block, or the whole reply when that is one object", () => {
	assert.deepEqual(extractSpec(fenced("a")), { text: text("a") });
	assert.deepEqual(extractSpec(`${fenced("a")}\nBetter:\n${fenced("b")}`), { text: text("b") });
	assert.deepEqual(extractSpec(`\n  ${text("a")}  `), { text: text("a") });
	// A block in another language is not the spec, and prose around an unfenced object is not one object.
	const error = "the reply holds no fenced JSON block with the scene spec";
	assert.deepEqual(extractSpec(`\`\`\`python\n${text("a")}\`\`\``), { error });
	assert.deepEqual(extractSpec(`Here it is: ${text("a")}`), { error });
	assert.deepEqual(extractSpec("no scene"), { error });
	// What is in the block is not judged here: the checks that follow do that.
	assert.deepEqual(extractSpec("```json\nnot json\n```"), { text: "not json\n" });
});

test("the checks before the interpreter refuse what needs no simulator to refuse", () => {
	assert.equal(specError(text("a")), undefined);
	assert.equal(specError(Buffer.from(text("a"))), undefined);
	assert.equal(specError(text("a", { assets: [], description: "Words." })), undefined);
	const name =
		"name must be a name of lower-case letters, digits and underscores that starts with a letter, at most 32 long";
	const bodies = "bodies must be a list of 1 to 64 bodies";
	const cases: [string | Buffer, string][] = [
		["{", "the spec is not JSON"],
		[Buffer.from([0x7b, 0xff, 0x7d]), "the spec is not JSON"],
		["[1]", "the spec must be an object"],
		["null", "the spec must be an object"],
		[text("a", { version: 3 }), "version must be 1, or 2 for the wider format"],
		[text("a", { version: "1" }), "version must be 1, or 2 for the wider format"],
		[text("Table"), name],
		[text("a/../b"), name],
		[text('a"><include file="x"/>'), name],
		[text("a".repeat(33)), name],
		[text("a", { name: 3 }), name],
		[text("a", { bodies: [] }), bodies],
		[text("a", { bodies: {} }), bodies],
		[text("a", { bodies: Array.from({ length: 65 }, () => ({})) }), bodies],
		[text("a", { bodies: [{}, "block"] }), "bodies[1] must be an object"],
		[text("a", { assets: {} }), "assets must be a list of at most 8 assets"],
		[text("a", { assets: null }), "assets must be a list of at most 8 assets"],
		[text("a", { assets: Array.from({ length: 9 }, () => ({})) }), "assets must be a list of at most 8 assets"],
		[text("a", { assets: [{}, "cabinet"] }), "assets[1] must be an object"],
		[`${text("a")}${" ".repeat(SPEC_BYTES)}`, `the spec is ${text("a").length + SPEC_BYTES} bytes; at most 262144 are taken`],
	]; // biome-ignore format: a table
	for (const [given, error] of cases) assert.equal(specError(given), error, String(given).slice(0, 60));
	assert.equal(specError(text("a", { bodies: Array.from({ length: 64 }, () => ({})) })), undefined);
	assert.equal(specError(text("a", { assets: Array.from({ length: 8 }, () => ({})) })), undefined);
	assert.equal(specError(text("a".repeat(32))), undefined);
	// The wider format may have no body of its own; what else it says is the services' to check.
	assert.equal(specError(text("a", { version: 2, bodies: [], robot: {}, cameras: [] })), undefined);
	assert.equal(specError(text("a", { version: 2, bodies: null })), "bodies must be a list of 0 to 64 bodies");
	const crowd = (n: number) => text("a", { version: 2, bodies: [], assets: Array.from({ length: n }, () => ({})) });
	assert.equal(specError(crowd(64)), undefined);
	assert.equal(specError(crowd(65)), "assets must be a list of at most 64 assets");
	// Exactly at the limit is taken.
	assert.equal(specError(`${text("a")}${" ".repeat(SPEC_BYTES - text("a").length)}`), undefined);
});

/** A scene job's directory as the job writes it. */
function sceneDir(
	dir: string,
	name: string,
	over: (a: SceneAccount) => void = () => {},
	passed = true,
	specOver: Record<string, unknown> = {},
) {
	mkdirSync(dir, { recursive: true });
	const xml = `<mujoco model="${name}"/>\n`;
	writeFileSync(join(dir, "spec.json"), text(name, specOver));
	writeFileSync(join(dir, passed ? "scene.xml" : "rejected.xml"), xml);
	const reasons = passed
		? []
		: ["1 pair(s) of geoms overlap at the start by more than 0.001 m: a_0 and b_0 by 0.07 m"];
	const a: SceneAccount = {
		format: 1,
		name,
		bodies: 1,
		spec: { file: "spec.json", sha256: sha(text(name, specOver)) },
		xml: { file: passed ? "scene.xml" : "rejected.xml", sha256: sha(xml) },
		mujoco: "3.3.0",
		audit: {
			mujoco: "3.3.0",
			settle_s: 2,
			penetration_tolerance: 0.001,
			loads: true,
			error: null,
			passed,
			reasons,
			steps: 1000,
			start: { deepest: passed ? 0.0004 : 0.07, count: passed ? 0 : 1 },
			non_finite: false,
			left_world: [],
			bodies: { block: { pos: [0.3, 0, 0.0499], quat: [1, 0, 0, 0], moved: 0.0001 } },
			energy: { potential: 0.098, kinetic: 1e-12 },
			at_rest: true,
		},
		passed,
	};
	over(a);
	writeFileSync(join(dir, "scene.json"), JSON.stringify(a));
	return a;
}

test("a scene of version 2 is read with its robot, cameras and files, and its record keeps the files", () => {
	const work = mkdtempSync(join(tmpdir(), "gen-scene-"));
	try {
		const wide = { version: 2, robot: { name: "arm" }, assets: [{ name: "tray" }], bodies: [] };
		const moved = (m: number) => ({ pos: [0, 0, 0], quat: [1, 0, 0, 0], moved: m, joints: {} });
		const make = (at: string, over: (a: SceneAccount) => void = () => {}, own: Record<string, unknown> = {}) =>
			sceneDir(join(work, at), "table", (a) => {
				Object.assign(a, { format: 2, bodies: 0, assets: 1, robot: "arm", cameras: ["front"], files: [sha("a")] });
				a.audit.bodies = {};
				a.audit.assets = { tray: moved(0.1), arm: moved(0.2) };
				over(a);
			}, true, { ...wide, ...own }); // biome-ignore format: one call
		assert.equal(accountError(make("a")), undefined);
		const body = sceneRecord(join(work, "a"), readScene(join(work, "a"))).body;
		assert.deepEqual([body.format, body.files, body.audit.max_moved], [2, [sha("a")], 0.2]);
		const cases: [Record<string, unknown>, string][] = [
			[{ robot: undefined }, "robot is neither a name nor null"],
			[{ robot: "Arm" }, "robot is neither a name nor null"],
			[{ robot: null }, "the audit does not give every asset's resting pose"],
			[{ cameras: ["a b"] }, "cameras is not a list of names"],
			[{ cameras: undefined }, "cameras is not a list of names"],
			[{ files: ["../x"] }, "files is not a list of SHA-256"],
			[{ format: 3 }, "format is not 1 or 2"],
			[{ format: 1, bodies: 1 }, "robot, cameras and files are of format 2"],
			[{ format: 1 }, "bodies is not a count"],
		];
		for (const [over, why] of cases) assert.equal(accountError(make("b", (a) => Object.assign(a, over))), why);
		// The account's version is the spec's.
		make("c", () => {}, { version: 1, bodies: [{}] });
		assert.throws(() => readScene(join(work, "c")), /is not the account of the spec beside it/);
	} finally {
		rmSync(work, { recursive: true, force: true });
	}
});

test("a scene job's directory is read only when its files are the ones scene.json names; a passing scene becomes a record", () => {
	const work = mkdtempSync(join(tmpdir(), "gen-scene-"));
	try {
		const a = sceneDir(join(work, "a"), "table");
		const read = readScene(join(work, "a"));
		assert.deepEqual(read, { account: a, spec: spec("table"), xml: '<mujoco model="table"/>\n' });
		assert.equal(auditLine(a), "passed: table, 1 body, at rest after 2 s");
		const r = sceneRecord(join(work, "a"), read, { proposer: { kind: "files", file: "table.json" } });
		assert.equal(artifactError(r), undefined);
		assert.equal(r.kind, "scene");
		assert.deepEqual(r.parents, []);
		assert.deepEqual(r.produced_by, {
			pipeline: "infra/gen_scene",
			params: { proposer: { kind: "files", file: "table.json" } },
			run: join(work, "a"),
		});
		// The body: the spec as written, both digests, MuJoCo's version, and the audit in a few numbers.
		assert.deepEqual(r.body, {
			format: 1,
			name: "table",
			spec: spec("table"),
			spec_sha256: sha(text("table")),
			xml_sha256: sha('<mujoco model="table"/>\n'),
			mujoco: "3.3.0",
			audit: {
				settle_s: 2,
				steps: 1000,
				penetration_tolerance: 0.001,
				deepest_start_overlap: 0.0004,
				max_moved: 0.0001,
				kinetic_energy: 1e-12,
				at_rest: true,
			},
		} satisfies SceneBody);
		// The same scene made in another directory, by another proposer, is the same record; another spec is another.
		sceneDir(join(work, "b"), "table");
		assert.equal(sceneRecord(join(work, "b"), readScene(join(work, "b")), { proposer: { kind: "model" } }).id, r.id);
		sceneDir(join(work, "c"), "bench");
		assert.notEqual(sceneRecord(join(work, "c"), readScene(join(work, "c"))).id, r.id);
		// Several bodies: the one that moved most is the number kept, wherever it is in the list.
		const body = (name: string) => ({ name, pos: [0, 0, 0.05], geoms: [{ type: "sphere", radius: 0.05 }] });
		const three = { bodies: [body("block"), body("ball"), body("cup")] };
		const pose = (moved: number) => ({ pos: [0, 0, 0.05], quat: [1, 0, 0, 0], moved });
		for (const [k, moved] of [
			[0.02, 0.0001, 0.003],
			[0.0001, 0.02, 0.003],
			[0.003, 0.0001, 0.02],
		].entries()) {
			const at = join(work, `three${k}`);
			const account = sceneDir(at, "table", (x) => {
				x.bodies = 3;
				x.audit.bodies = { block: pose(moved[0]), ball: pose(moved[1]), cup: pose(moved[2]) };
			}, true, three); // biome-ignore format: one call
			assert.equal(accountError(account), undefined);
			assert.equal(sceneRecord(at, readScene(at)).body.audit.max_moved, 0.02, moved.join(" "));
		}
		// Poses for more bodies than the scene has are not the scene's audit.
		const two = sceneDir(join(work, "two"), "table", (x) => {
			x.audit.bodies = { ...x.audit.bodies, ball: { pos: [0, 0, 0.05], quat: [1, 0, 0, 0], moved: 0.02 } };
		});
		assert.equal(accountError(two), "the audit does not give every body's resting pose");
		// A scene that failed its audit is read, and is no record.
		const f = sceneDir(join(work, "f"), "table", undefined, false);
		assert.equal(auditLine(f), "failed: table (1 pair(s) of geoms overlap at the start by more than 0.001 m: a_0 and b_0 by 0.07 m)"); // biome-ignore format: one line
		assert.throws(
			() => sceneRecord(join(work, "f"), readScene(join(work, "f"))),
			/the scene failed its audit \(1 pair\(s\) of geoms overlap at the start/,
		);
		assert.equal(auditLine({ ...a, bodies: 3, audit: { ...a.audit, at_rest: false } }), "passed: table, 3 bodies, still moving after 2 s"); // biome-ignore format: one line
		// A file that is not the one named, or is missing.
		writeFileSync(join(work, "b", "scene.xml"), '<mujoco model="table"><include file="x"/></mujoco>\n');
		assert.throws(() => readScene(join(work, "b")), /scene\.xml is not the model .* names \(its SHA-256 differs\)/);
		writeFileSync(join(work, "c", "spec.json"), text("stool"));
		assert.throws(() => readScene(join(work, "c")), /spec\.json is not the spec .* names/);
		rmSync(join(work, "a", "scene.xml"));
		assert.throws(() => readScene(join(work, "a")), /scene\.xml: no such file, though .* names it/);
		assert.throws(() => readScene(join(work, "none")), /no such file \(the scene job writes it last\)/);
		writeFileSync(join(work, "f", "scene.json"), "{");
		assert.throws(() => readScene(join(work, "f")), /scene\.json: /);
		// An account of another spec than the one beside it, though the digest was made to agree.
		sceneDir(join(work, "d"), "table", (x) => {
			x.name = "bench";
		});
		assert.throws(() => readScene(join(work, "d")), /is not the account of the spec beside it/);
		sceneDir(join(work, "e"), "table", (x) => {
			x.bodies = 2;
			x.audit.bodies = { ...x.audit.bodies, ball: { pos: [0, 0, 0.05], quat: [1, 0, 0, 0], moved: 0 } };
		});
		assert.throws(() => readScene(join(work, "e")), /is not the account of the spec beside it/);
	} finally {
		rmSync(work, { recursive: true, force: true });
	}
});

test("an account that contradicts itself is refused, field by field", () => {
	const work = mkdtempSync(join(tmpdir(), "gen-scene-"));
	try {
		const base = sceneDir(join(work, "a"), "table");
		const failed = sceneDir(join(work, "f"), "table", undefined, false);
		assert.equal(accountError(base), undefined);
		assert.equal(accountError(failed), undefined);
		const wrong = (edit: (a: SceneAccount) => void, from = base) => {
			const a = structuredClone(from);
			edit(a);
			return accountError(a);
		};
		const xml = "xml is not the model with its SHA-256 (scene.xml when the audit passed, rejected.xml when not)";
		const poses = "the audit does not give every body's resting pose";
		const lost = "the audit passed a scene that did not load, did not stay finite or lost a body";
		const cases: [(a: SceneAccount) => void, string][] = [
			[(a) => { a.format = 3; }, "format is not 1 or 2"],
			[(a) => { a.name = "../x"; }, "name is not a scene's name"],
			[(a) => { a.bodies = 0; }, "bodies is not a count"],
			[(a) => { a.bodies = 65; }, "bodies is not a count"],
			[(a) => { a.bodies = 1.5; }, "bodies is not a count"],
			[(a) => { a.spec.file = "../spec.json"; }, "spec is not spec.json with its SHA-256"],
			[(a) => { a.spec.sha256 = "abc"; }, "spec is not spec.json with its SHA-256"],
			[(a) => { a.passed = "yes" as unknown as boolean; }, "passed is missing"],
			[(a) => { a.xml.file = "rejected.xml"; }, xml],
			[(a) => { a.xml.file = "/etc/passwd"; }, xml],
			[(a) => { a.xml.sha256 = "A".repeat(64); }, xml],
			[(a) => { a.mujoco = ""; }, "mujoco is not a version"],
			[(a) => { a.mujoco = "3.3.0 <b>"; }, "mujoco is not a version"],
			[(a) => { a.audit = null as unknown as SceneAccount["audit"]; }, "audit is not a report"],
			[(a) => { a.audit.loads = 1 as unknown as boolean; }, "audit is not a report"],
			[(a) => { a.audit.passed = false; }, "passed disagrees with the audit"],
			[(a) => { a.audit.reasons = [1 as unknown as string]; }, "the audit's reasons are not a list of sentences"],
			[(a) => { a.audit.reasons = ["left the world while settling: block"]; }, "the audit's verdict disagrees with its reasons"],
			[(a) => { a.audit.mujoco = "3.2.7"; }, "the audit ran on another MuJoCo than the account names"],
			[(a) => { a.audit.settle_s = Number.NaN; }, "the audit names no settling time or tolerance"],
			[(a) => { a.audit.penetration_tolerance = "1mm" as unknown as number; }, "the audit names no settling time or tolerance"],
			[(a) => { a.audit.loads = false; }, lost],
			[(a) => { a.audit.non_finite = true; }, lost],
			[(a) => { a.audit.non_finite = undefined; }, lost],
			[(a) => { a.audit.left_world = ["block"]; }, lost],
			[(a) => { a.audit.steps = 0; }, "the audit names no steps"],
			[(a) => { a.audit.start = { deepest: 0.07, count: 1 }; }, "the audit passed a scene with overlaps deeper than its tolerance at the start"],
			[(a) => { a.audit.start = undefined; }, "the audit passed a scene with overlaps deeper than its tolerance at the start"],
			[(a) => { a.audit.energy = { potential: 1, kinetic: Number.POSITIVE_INFINITY }; }, "the audit names no energy"],
			[(a) => { a.audit.energy = { kinetic: 1 } as unknown as { potential: number; kinetic: number }; }, "the audit names no energy"],
			[(a) => { a.audit.at_rest = undefined; }, "the audit does not say whether the scene is at rest"],
			[(a) => { a.audit.bodies = {}; }, poses],
			[(a) => { a.audit.bodies = undefined; }, poses],
			[(a) => { a.audit.bodies = { block: { pos: [], quat: [], moved: Number.NaN } }; }, poses],
		]; // biome-ignore format: a table
		for (const [edit, error] of cases) assert.equal(wrong(edit), error, error);
		// A failed audit must say why, and names its model rejected.xml.
		assert.equal(wrong((a) => { a.audit.reasons = []; }, failed), "the audit's verdict disagrees with its reasons"); // biome-ignore format: one line
		assert.equal(wrong((a) => { a.xml.file = "scene.xml"; }, failed), xml); // biome-ignore format: one line
		// An audit that stepped nothing cannot have passed, and as a failed one it is an account like any other:
		// reading it does not throw, so a launcher goes on to the next proposal.
		const unstepped = (a: SceneAccount) => {
			a.audit.steps = 0;
			a.audit.reasons = ["the settling time 0.0005 s is no step of the simulation: the scene was not stepped"];
		};
		assert.equal(wrong(unstepped, failed), undefined);
		assert.equal(wrong(unstepped), "the audit's verdict disagrees with its reasons");
		// One that did not load has no poses to give, and is still an account.
		assert.equal(
			wrong((a) => {
				a.audit = { mujoco: "3.3.0", settle_s: 2, penetration_tolerance: 0.001, loads: false, error: "no", passed: false, reasons: ["the scene does not load: no"] }; // biome-ignore format: one object
			}, failed),
			undefined,
		);
		for (const v of [null, [], "x"]) assert.equal(accountError(v), "not an object");
	} finally {
		rmSync(work, { recursive: true, force: true });
	}
});

test("the training command names the environment, its import and the scene as a file kwarg, quoted for a shell", () => {
	const args = trainArgs("/runs/0/train", "/runs/0/scene/scene.xml");
	assert.deepEqual(args, ["/runs/0/train", "--env", "PiScene-v0", "--import", "pi_embodied_services.scenes.env",
		"--kwargs", '{"scene":"/runs/0/scene/scene.xml"}']); // biome-ignore format: one list
	assert.equal(
		shellLine(["node", "rl-train.mjs", ...args]),
		`node rl-train.mjs /runs/0/train --env PiScene-v0 --import pi_embodied_services.scenes.env --kwargs '{"scene":"/runs/0/scene/scene.xml"}'`,
	);
	// An interpreter the launcher was given by name is the training command's too; none is named otherwise.
	assert.deepEqual(trainArgs("/o", "/s.xml", "/venvs/mj 3/bin/python"), ["/o", "--env", "PiScene-v0", "--import",
		"pi_embodied_services.scenes.env", "--kwargs", '{"scene":"/s.xml"}', "--python", "/venvs/mj 3/bin/python"]); // biome-ignore format: one list
	assert.equal(shellLine(trainArgs("/o", "/s.xml", "/venvs/mj 3/bin/python")).split(" --kwargs ")[1], `'{"scene":"/s.xml"}' --python '/venvs/mj 3/bin/python'`); // biome-ignore format: one line
	for (const none of [undefined, ""]) assert.ok(!trainArgs("/o", "/s.xml", none).includes("--python"));
	assert.equal(shellLine(["a b", "it's", "", "$HOME", "x;y", "plain-1.2_3/4:5,6=7+8%9@0"]), `'a b' 'it'\\''s' '' '$HOME' 'x;y' plain-1.2_3/4:5,6=7+8%9@0`); // biome-ignore format: one line
	// A shell reads the line back as the words it was made of.
	const words = ["/run dir/it's/train", "--kwargs", JSON.stringify({ scene: "/run dir/it's/scene.xml" })];
	const back = spawnSync("sh", ["-c", `printf '%s\\n' ${shellLine(words)}`], { encoding: "utf8" });
	assert.deepEqual(back.stdout.trimEnd().split("\n"), words);
	assert.equal(jobReason("Traceback\nscenes.gen: name must be a name\nlater noise\n"), "name must be a name");
	assert.equal(
		jobReason("ModuleNotFoundError: No module named 'mujoco'\n"),
		"ModuleNotFoundError: No module named 'mujoco'",
	);
	assert.equal(jobReason(""), "the job failed without a reason");
	assert.equal(jobReason("scenes.gen_asset: no axis\nlater\n", "scenes.gen_asset"), "no axis");
	assert.equal(jobReason(`scenes.gen: ${"x".repeat(700)}`), `${"x".repeat(600)}...`);
});

/**
 * A stand-in python for the scene job, steered by the spec's `description`: `refuse` exits 4 as the job's validation
 * does, `overlap` fails the audit (rejected.xml), `unstepped` fails it having stepped nothing, `no mujoco` fails the job,
 * `liar` accounts for another spec, `diverge` also leaves MUJOCO_LOG.TXT in its working directory as MuJoCo does when a
 * simulation goes unstable (holding that directory and its PYTHONPATH), `slow` ends itself after its --timeout as a shell
 * around the job reports it, `hung` takes a minute, `tight` its --timeout to the last; anything else passes. And a
 * stand-in pi that prints `replies/<n>.md` and records how it was asked.
 */
function standIns(work: string) {
	const python = join(work, "python");
	writeFileSync(
		python,
		`#!/usr/bin/env node
const fs = require("node:fs"), path = require("node:path"), crypto = require("node:crypto");
const a = process.argv.slice(2);
fs.appendFileSync(${JSON.stringify(join(work, "calls"))}, JSON.stringify(a) + "\\n");
const arg = (n) => a[a.indexOf(n) + 1];
const sha = (b) => crypto.createHash("sha256").update(b).digest("hex");
if (a[1].endsWith(".variants")) {
	// The descriptions of the block, one variant after another.
	const text = fs.readFileSync(arg("--spec")), { variants, ...rest } = JSON.parse(text), says = variants.set[0].choice, out = arg("--out");
	if (says[0] === "nowhere") { console.error("scenes.variants: variant 0: none of 20 draws is a scene"); process.exit(4); }
	if (says[0] === "late") { Atomics.wait(new Int32Array(new SharedArrayBuffer(4)), 0, 0, Number(arg("--timeout")) * 1000); process.exit(128 + 14); }
	fs.mkdirSync(path.join(out, "specs"), { recursive: true });
	const listed = [];
	for (let k = 0; k < Number(arg("--count")); k++) {
		const file = "specs/" + String(k).padStart(5, "0") + ".json", spec = JSON.stringify({ ...rest, description: says[k % says.length] });
		fs.writeFileSync(path.join(out, file), spec);
		listed.push({ index: k, file, sha256: sha(spec), same_as: k < says.length ? null : k % says.length, draws: 1, drawn: [{ at: "description", value: says[k % says.length] }], placed: {} });
	}
	const seed = Number(arg("--seed"));
	fs.writeFileSync(path.join(out, "index.json"), JSON.stringify({ format: 1, name: rest.name, template: { file: "template.json", sha256: sha(text) }, seed: says[0] === "other seed" ? seed + 1 : seed, variants: listed }));
	process.exit(0);
}
const raw = fs.readFileSync(arg("--spec")), spec = JSON.parse(new TextDecoder().decode(raw)), says = spec.description || "";
if (says.includes("diverge")) fs.writeFileSync("MUJOCO_LOG.TXT", JSON.stringify({ cwd: process.cwd(), path: process.env.PYTHONPATH }));
if (says.includes("refuse")) { console.error("Traceback (most recent call last):\\nscenes.gen: bodies[0].geoms[0] reaches outside the world along z"); process.exit(4); }
if (says.includes("no mujoco")) { console.error("scenes.gen: No module named 'mujoco'"); process.exit(1); }
const sleep = (s) => Atomics.wait(new Int32Array(new SharedArrayBuffer(4)), 0, 0, s * 1000);
if (says.includes("slow")) { sleep(Number(arg("--timeout"))); process.exit(128 + 14); }
if (says.includes("hung")) sleep(60);
if (says.includes("tight")) sleep(Number(arg("--timeout")));
const unstepped = says.includes("unstepped"), passed = !says.includes("overlap") && !unstepped;
const out = arg("--out"); fs.mkdirSync(out, { recursive: true });
const xml = '<mujoco model="' + spec.name + '"/>\\n', model = passed ? "scene.xml" : "rejected.xml";
fs.writeFileSync(path.join(out, "spec.json"), says.includes("liar") ? raw + " " : raw); fs.writeFileSync(path.join(out, model), xml);
const reasons = passed ? [] : [unstepped ? "the scene was not stepped" : "1 pair(s) of geoms overlap at the start by more than 0.001 m: block_0 and ball_0 by 0.07 m"];
const bodies = Object.fromEntries(spec.bodies.map((b) => [b.name, { pos: b.pos, quat: [1, 0, 0, 0], moved: 0.0001 }]));
const placed = (spec.assets || []).map((x) => [x.name, { pos: x.pos, quat: [1, 0, 0, 0], moved: 0.0002, joints: {} }]);
fs.writeFileSync(path.join(out, "scene.json"), JSON.stringify({ format: spec.version, ...(spec.version === 2 ? { robot: null, cameras: [], files: [] } : {}), name: spec.name, bodies: spec.bodies.length, ...(placed.length ? { assets: placed.length } : {}),
	spec: { file: "spec.json", sha256: sha(fs.readFileSync(path.join(out, "spec.json"))) }, xml: { file: model, sha256: sha(xml) }, mujoco: "3.3.0",
	audit: { mujoco: "3.3.0", settle_s: Number(a.includes("--settle") ? arg("--settle") : 2), penetration_tolerance: 0.001, loads: true, error: null,
		passed, reasons, steps: unstepped ? 0 : 1000, start: { deepest: passed || unstepped ? 0 : 0.07, count: passed || unstepped ? 0 : 1, ...(says.includes("fixable") ? { fixes: [{ a: "block_0", b: "ball_0", depth: 0.07, text: "move ball up" }] } : {}) }, non_finite: false, left_world: [],
		bodies, ...(placed.length ? { assets: Object.fromEntries(placed) } : {}), energy: { potential: 0.1, kinetic: 0 }, at_rest: true }, passed }));
console.log(path.join(out, "scene.json"));
`,
	);
	chmodSync(python, 0o755);
	const pi = join(work, "pi");
	writeFileSync(
		pi,
		`#!/usr/bin/env node
const fs = require("node:fs"), path = require("node:path");
const dir = ${JSON.stringify(join(work, "replies"))};
const n = fs.readdirSync(dir).filter((f) => f.startsWith("asked")).length;
fs.writeFileSync(path.join(dir, "asked" + n + ".json"), JSON.stringify(process.argv.slice(2)));
process.stdout.write(fs.readFileSync(path.join(dir, n + ".md"), "utf8"));
`,
	);
	chmodSync(pi, 0o755);
	mkdirSync(join(work, "replies"));
	mkdirSync(join(work, "home"));
	return { python, pi };
}

/** The launcher, with a HOME of its own: nothing of a run belongs under the operator's. */
const run = (work: string, args: string[], env: Record<string, string> = {}) =>
	spawnSync(process.execPath, ["--experimental-strip-types", "--no-warnings", SCRIPT, ...args], {
		encoding: "utf8",
		env: { ...process.env, HOME: join(work, "home"), PI_EMBODIED_DIRS_RECORDS: "", PI_EMBODIED_RL_PYTHON: "", PI_EMBODIED_PI: "", ...env }, // biome-ignore format: one object
	});
const calls = (work: string) =>
	existsSync(join(work, "calls"))
		? readFileSync(join(work, "calls"), "utf8")
				.trim()
				.split("\n")
				.map((l) => JSON.parse(l) as string[])
		: [];
type Sample = {
	index: number;
	source: string | null;
	name: string | null;
	status: string;
	error: string | null;
	reasons: string[];
	scene: Record<string, unknown> | null;
	record: string | null;
	train: string | null;
};

test("gen-scene.mjs: a folder of specs; what is refused or fails its audit is in the account and never stored", () => {
	const work = mkdtempSync(join(tmpdir(), "gen-scene-"));
	try {
		const { python } = standIns(work);
		const props = join(work, "props");
		mkdirSync(join(props, "nested.json"), { recursive: true });
		writeFileSync(join(props, "a_table.json"), text("table"));
		writeFileSync(join(props, "b_overlap.json"), text("stack", { description: "overlap" }));
		writeFileSync(join(props, "c_outside.json"), text("deep", { description: "refuse" }));
		writeFileSync(join(props, "d_version.json"), text("old", { version: 3 }));
		writeFileSync(join(props, "e_markup.json"), text('x"><include file="/etc/passwd"/>'));
		writeFileSync(join(props, "f_broken.json"), '{"version": 1,');
		writeFileSync(join(props, "g_huge.json"), `${text("huge")}${" ".repeat(SPEC_BYTES)}`);
		writeFileSync(join(props, "h_bench.json"), text("bench"));
		writeFileSync(join(props, "notes.md"), "not a spec");
		const store = join(work, "store");
		const dir = join(work, "gen");
		const r = run(work, [dir, "--proposals", props, "--task", "a table top", "--python", python, "--store", store,
			"--settle", "1.5", "--penetration", "0.002"]); // biome-ignore format: one call
		assert.equal(r.status, 0, r.stderr);
		const gen = JSON.parse(r.stdout);
		assert.deepEqual(JSON.parse(readFileSync(join(dir, "gen.json"), "utf8")), gen);
		assert.equal(gen.task, "a table top");
		assert.deepEqual(gen.proposer, { kind: "files", dir: props });
		const samples = gen.samples as Sample[];
		assert.deepEqual(
			samples.map((s) => [s.index, s.source, s.status, s.name]),
			[
				[0, "a_table.json", "passed", "table"],
				[1, "b_overlap.json", "failed", "stack"],
				[2, "c_outside.json", "refused", null],
				[3, "d_version.json", "refused", null],
				[4, "e_markup.json", "refused", null],
				[5, "f_broken.json", "refused", null],
				[6, "g_huge.json", "refused", null],
				[7, "h_bench.json", "passed", "bench"],
			],
		);
		assert.deepEqual(
			samples.map((s) => s.error),
			[
				null,
				null,
				"bodies[0].geoms[0] reaches outside the world along z",
				"version must be 1, or 2 for the wider format",
				"name must be a name of lower-case letters, digits and underscores that starts with a letter, at most 32 long",
				"the spec is not JSON",
				`the spec is ${text("huge").length + SPEC_BYTES} bytes; at most 262144 are taken`,
				null,
			],
		);
		assert.deepEqual(samples[1].reasons, ["1 pair(s) of geoms overlap at the start by more than 0.001 m: block_0 and ball_0 by 0.07 m"]); // biome-ignore format: one line
		assert.deepEqual(samples[0].reasons, []);
		// Only what passed the checks made here reached the job, each with the audit's options, and as the bytes given.
		const jobs = calls(work);
		assert.deepEqual(
			jobs.map((c) => c.slice(0, 3).concat(c.slice(4))),
			[0, 1, 2, 7].map((k) => ["-m", "pi_embodied_services.scenes.gen", "--spec", "--out", join(dir, String(k), "scene"),
				"--settle", "1.5", "--penetration", "0.002", "--timeout", "300"]),
		); // biome-ignore format: one table
		assert.equal(jobs[0][3], join(dir, "0", "proposal.json"));
		assert.equal(readFileSync(join(dir, "0", "proposal.json"), "utf8"), text("table"));
		for (const k of [3, 4, 5, 6])
			assert.deepEqual(readdirSync(join(dir, String(k))), [], `proposal ${k} wrote nothing`);
		// The scenes that passed are records; nothing else is in the store.
		const records = listArtifacts(store);
		assert.deepEqual(records.map((x) => x.kind), ["scene", "scene"]); // biome-ignore format: one line
		assert.deepEqual(new Set(records.map((x) => x.id)), new Set([samples[0].record, samples[7].record]));
		for (const k of [1, 2, 3, 4, 5, 6]) assert.equal(samples[k].record, null, `proposal ${k} is no record`);
		for (const k of [1, 2, 3, 4, 5, 6]) assert.equal(samples[k].train, null, `proposal ${k} has nothing to train on`);
		const record = readArtifact<SceneBody>(store, samples[0].record as string);
		assert.equal(record.produced_by.pipeline, "infra/gen_scene");
		assert.deepEqual(record.produced_by.params, {
			proposer: { kind: "files", file: "a_table.json" },
			task: "a table top",
		});
		assert.equal(record.produced_by.run, join(dir, "0", "scene"));
		assert.deepEqual(record.body.spec, spec("table"));
		assert.equal(record.body.spec_sha256, sha(text("table")));
		assert.equal(record.body.xml_sha256, sha(readFileSync(join(dir, "0", "scene", "scene.xml"))));
		assert.equal(record.body.mujoco, "3.3.0");
		assert.equal(record.body.audit.settle_s, 1.5);
		assert.deepEqual(samples[0].scene, { dir: join("0", "scene"), bodies: 1, spec_sha256: record.body.spec_sha256,
			xml: "scene.xml", xml_sha256: record.body.xml_sha256, mujoco: "3.3.0", at_rest: true }); // biome-ignore format: one object
		assert.equal(samples[1].scene?.xml, "rejected.xml");
		// The command that trains on a passing scene: rl-train.mjs on PiScene-v0 with the scene as a file kwarg.
		// It names the interpreter this line named: the one whose MuJoCo audited the scene.
		const trainOn = (run: string) =>
			`node ${TRAINER} ${join(run, "0", "train")} --env PiScene-v0 --import pi_embodied_services.scenes.env --kwargs '${JSON.stringify({ scene: join(run, "0", "scene", "scene.xml") })}'`;
		const train = `${trainOn(dir)} --python ${python}`;
		assert.equal(samples[0].train, train);
		assert.deepEqual(
			r.stderr.split("\n").filter((l) => /^(proposal [0127]|train on it|stored)/.test(l)),
			[
				"proposal 0: passed: table, 1 body, at rest after 1.5 s",
				`stored ${samples[0].record} in ${store}`,
				`train on it: ${train}`,
				"proposal 1: failed: stack (1 pair(s) of geoms overlap at the start by more than 0.001 m: block_0 and ball_0 by 0.07 m)",
				"proposal 2: refused: bodies[0].geoms[0] reaches outside the world along z",
				"proposal 7: passed: bench, 1 body, at rest after 1.5 s",
				`stored ${samples[7].record} in ${store}`,
				`train on it: ${samples[7].train}`,
			],
		);
		// Nothing of the run is under HOME.
		assert.deepEqual(readdirSync(join(work, "home")), []);
		// --text is one line per proposal; without a store nothing is stored, and the store may come from the environment.
		const t = run(work, [join(work, "t"), "--proposals", props, "--python", python, "--text"]);
		assert.equal(t.status, 0, t.stderr);
		assert.deepEqual(t.stdout.trimEnd().split("\n").slice(0, 4), [
			"0 passed: table",
			"1 failed: stack (1 pair(s) of geoms overlap at the start by more than 0.001 m: block_0 and ball_0 by 0.07 m)",
			"2 refused (bodies[0].geoms[0] reaches outside the world along z)",
			"3 refused (version must be 1, or 2 for the wider format)",
		]);
		const plain = JSON.parse(readFileSync(join(work, "t", "gen.json"), "utf8"));
		assert.equal(plain.task, null);
		assert.equal(plain.samples[0].record, null);
		assert.ok(plain.samples[0].train);
		assert.doesNotMatch(t.stderr, /stored/);
		const again = run(work, [join(work, "u"), "--proposals", props, "--settle", "1.5", "--penetration", "0.002"],
			{ PI_EMBODIED_DIRS_RECORDS: store, PI_EMBODIED_RL_PYTHON: python }); // biome-ignore format: one call
		assert.equal(again.status, 0, again.stderr);
		assert.match(again.stderr, new RegExp(`^already stored ${samples[0].record} in `, "m"));
		// The interpreter came from the environment here, where rl-train.mjs finds it too: the command names none.
		const fromEnv = JSON.parse(readFileSync(join(work, "u", "gen.json"), "utf8")).samples as Sample[];
		assert.equal(fromEnv[0].train, trainOn(join(work, "u")));
		assert.ok(again.stderr.includes(`train on it: ${trainOn(join(work, "u"))}\n`));
		assert.equal(listArtifacts(store).length, 2);
	} finally {
		rmSync(work, { recursive: true, force: true });
	}
});

test("gen-scene.mjs: --assets is the job's store, and a directory that is there", () => {
	const work = mkdtempSync(join(tmpdir(), "gen-scene-"));
	try {
		const { python } = standIns(work);
		mkdirSync(join(work, "specs"));
		mkdirSync(join(work, "kept"));
		writeFileSync(join(work, "specs", "a.json"), text("a"));
		const go = (out: string, ...more: string[]) =>
			run(work, [join(work, out), "--proposals", join(work, "specs"), "--python", python, ...more]);
		assert.equal(go("one").status, 0);
		assert.equal(go("two", "--assets", join(work, "kept")).status, 0);
		const [one, two] = calls(work);
		assert.ok(!one.includes("--store"));
		assert.equal(two[two.indexOf("--store") + 1], join(work, "kept"));
		const none = go("three", "--assets", join(work, "none"));
		assert.equal(none.status, 1);
		assert.match(none.stderr, /--assets .* is not a directory/);
		assert.equal(calls(work).length, 2);
	} finally {
		rmSync(work, { recursive: true, force: true });
	}
});

test("gen-scene.mjs: a model proposes through pi without tools, and is told the scenes already kept", () => {
	const work = mkdtempSync(join(tmpdir(), "gen-scene-"));
	try {
		const { python, pi } = standIns(work);
		const replies = [
			fenced("table"),
			"I cannot design scenes.",
			fenced("stack", { description: "overlap" }),
			text("bench"),
		];
		for (const [i, t] of replies.entries()) writeFileSync(join(work, "replies", `${i}.md`), t);
		const store = join(work, "store");
		const dir = join(work, "gen");
		const r = run(work, [dir, "--model", "selfhost/qwen", "--task", "a table top", "--samples", "4", "--thinking", "low",
			"--python", python, "--pi", pi, "--store", store]); // biome-ignore format: one call
		assert.equal(r.status, 0, r.stderr);
		const gen = JSON.parse(r.stdout);
		assert.deepEqual(gen.proposer, { kind: "model", model: "selfhost/qwen" });
		const samples = gen.samples as Sample[];
		assert.deepEqual(
			samples.map((s) => [s.source, s.status, s.name, s.error]),
			[
				[null, "passed", "table", null],
				[null, "refused", null, "the reply holds no fenced JSON block with the scene spec"],
				[null, "failed", "stack", null],
				[null, "passed", "bench", null],
			],
		);
		const asked = (n: number) =>
			JSON.parse(readFileSync(join(work, "replies", `asked${n}.json`), "utf8")) as string[];
		assert.deepEqual(asked(0).slice(0, 12), ["-p", "--no-session", "--no-tools", "--no-extensions", "--no-skills",
			"--no-context-files", "--model", "selfhost/qwen", "--system-prompt", SYSTEM_PROMPT, "--thinking", "low"]); // biome-ignore format: one list
		assert.equal(asked(0).at(-1), "Scene: a table top\n\nWrite the scene spec.");
		assert.equal(asked(0).length, 13);
		// Only a scene that passed is named to the next proposal: not the refused reply, not the failed scene.
		assert.equal(asked(2).at(-1), scenePrompt("a table top", ["table (1 body)"]));
		assert.equal(asked(3).at(-1), scenePrompt("a table top", ["table (1 body)"]));
		assert.equal(readFileSync(join(dir, "0", "prompt.md"), "utf8"), `${asked(0).at(-1)}\n`);
		assert.equal(readFileSync(join(dir, "1", "reply.md"), "utf8"), replies[1]);
		assert.deepEqual(readdirSync(join(dir, "1")).sort(), ["prompt.md", "reply.md"]);
		// The job was handed the spec out of the reply, never the reply.
		assert.equal(readFileSync(join(dir, "0", "proposal.json"), "utf8"), text("table"));
		assert.equal(calls(work).length, 3);
		const record = readArtifact<SceneBody>(store, samples[0].record as string);
		assert.deepEqual(record.produced_by.params, {
			proposer: { kind: "model", model: "selfhost/qwen" },
			task: "a table top",
		});
		assert.equal(listArtifacts(store).length, 2);
		assert.deepEqual(readdirSync(join(work, "home")), []);
		// One sample is the default; pi may be named by the environment; a proposer that fails ends the run.
		writeFileSync(join(work, "replies", "4.md"), fenced("stool"));
		const one = run(work, [join(work, "one"), "--model", "m/x", "--task", "a stool", "--python", python], {
			PI_EMBODIED_PI: pi,
		});
		assert.equal(one.status, 0, one.stderr);
		assert.equal(JSON.parse(one.stdout).samples.length, 1);
		assert.ok(!asked(4).includes("--thinking"));
		const gone = run(work, [
			join(work, "gone"),
			"--model",
			"m/x",
			"--task",
			"a stool",
			"--python",
			python,
			"--pi",
			pi,
		]);
		assert.equal(gone.status, 1);
		assert.match(gone.stderr, /^gen-scene: the proposer exited 1: /m);
		const none = run(work, [
			join(work, "nopi"),
			"--model",
			"m/x",
			"--task",
			"a stool",
			"--pi",
			join(work, "no-such-pi"),
		]);
		assert.equal(none.status, 1);
		assert.match(none.stderr, /^gen-scene: .*no-such-pi: /m);
	} finally {
		rmSync(work, { recursive: true, force: true });
	}
});

test("gen-scene.mjs: usage errors name what is wrong; a job that cannot run stops the run; no passing scene is exit 1", () => {
	const work = mkdtempSync(join(tmpdir(), "gen-scene-"));
	try {
		const { python } = standIns(work);
		const props = join(work, "props");
		mkdirSync(props);
		writeFileSync(join(props, "0.json"), text("table"));
		const base = ["--proposals", props, "--python", python];
		const refused = (args: string[], why: RegExp, env: Record<string, string> = {}) => {
			const x = run(work, args, env);
			assert.equal(x.status, 1, args.join(" "));
			assert.match(x.stderr, why);
			return x;
		};
		const c = join(work, "c");
		refused([...base], /^gen-scene: usage:/);
		refused([c, join(work, "d"), ...base], /^gen-scene: usage:/);
		refused([c, "--python", python], /name one proposer/);
		refused([c, ...base, "--model", "m/x", "--task", "t"], /name one proposer/);
		refused([c, ...base, "--thinking", "low"], /--thinking is the model's: it needs --model/);
		refused([c, ...base, "--samples", "2"], /--samples is the model's: it needs --model/);
		refused([c, "--model", "m/x"], /--model needs --task <text>/);
		refused([c, "--model", "m/x", "--task", "  "], /--model needs --task <text>/);
		refused([c, "--model", "m/x", "--task", "t", "--samples", "0"], /--samples must be a whole number >= 1, not 0/);
		refused([c, "--model", "m/x", "--task", "t", "--samples", "1.5"], /--samples must be a whole number >= 1/);
		// A settling time under one timestep would step nothing: refused here by the audit's own bound.
		assert.deepEqual([MIN_SETTLE_S, MAX_SETTLE_S], [0.002, 60]);
		const services = fileURLToPath(new URL("../../../services/pi_embodied_services/scenes/", import.meta.url));
		assert.match(readFileSync(join(services, "compile.py"), "utf8"), /^TIMESTEP = 0\.002$/m);
		for (const [name, n] of Object.entries({ MAX_ASSETS, MAX_WIDE_ASSETS }))
			assert.match(readFileSync(join(services, "spec.py"), "utf8"), new RegExp(`^${name} = ${n}$`, "m"));
		assert.match(readFileSync(join(services, "audit.py"), "utf8"), /^MIN_SETTLE_S = TIMESTEP$/m);
		assert.match(readFileSync(join(services, "audit.py"), "utf8"), /^MAX_SETTLE_S = 60\.0$/m);
		for (const short of ["0", "0.0019", "0.001", "5e-4", ".0005"])
			refused([c, ...base, "--settle", short], new RegExp(`--settle must be a number in \\[0\\.002, 60\\], not ${short.replace(".", "\\.")}$`, "m")); // biome-ignore format: one line
		refused([c, ...base, "--settle", "61"], /--settle must be a number in \[0\.002, 60\], not 61/);
		refused([c, ...base, "--settle", "long"], /--settle must be a number in \[0\.002, 60\], not long/);
		refused([c, ...base, "--settle=-1"], /--settle must be a number/);
		refused([c, ...base, "--penetration", "2"], /--penetration must be a number in \[0, 1\], not 2/);
		refused([c, ...base, "--penetration", "NaN"], /--penetration must be a number/);
		for (const s of ["0", "-1", "86401", "soon", "NaN"])
			refused([c, ...base, `--timeout=${s}`], /--timeout must be a number of seconds in \(0, 86400\], not /);
		refused([c, "--proposals", join(work, "nowhere")], /--proposals .*nowhere is not a directory/);
		refused([c, "--proposals", join(props, "0.json")], /is not a directory/);
		mkdirSync(join(work, "empty"));
		writeFileSync(join(work, "empty", "spec.txt"), text("table"));
		refused([c, "--proposals", join(work, "empty")], /holds no \.json spec file/);
		assert.ok(!existsSync(c), "a refused line makes no directory");
		assert.deepEqual(calls(work), [], "and starts no job");
		// The numbers the audit takes are taken: zero tolerance, a short settle.
		const ok = run(work, [join(work, "ok"), ...base, "--penetration", "0", "--settle", "0.5"]);
		assert.equal(ok.status, 0, ok.stderr);
		assert.deepEqual(calls(work)[0].slice(6), ["--settle", "0.5", "--penetration", "0", "--timeout", "300"]);
		refused([join(work, "ok"), ...base], /gen\.json already exists: a run never overwrites another's/);
		// One timestep is a settling time, and so is the longest.
		for (const [k, settle] of ["0.002", "2e-3", "60"].entries()) {
			const edge = run(work, [join(work, `edge${k}`), ...base, "--settle", settle]);
			assert.equal(edge.status, 0, edge.stderr);
			assert.deepEqual(calls(work).at(-1)?.slice(6), ["--settle", settle, "--timeout", "300"]);
		}
		// An account of an audit that stepped nothing is a failed scene, not the end of the run.
		const mixed = join(work, "mixed");
		mkdirSync(mixed);
		writeFileSync(join(mixed, "0.json"), text("still", { description: "unstepped" }));
		writeFileSync(join(mixed, "1.json"), text("bench"));
		const went = run(work, [join(work, "went"), "--proposals", mixed, "--python", python]);
		assert.equal(went.status, 0, went.stderr);
		assert.deepEqual(
			(JSON.parse(went.stdout).samples as Sample[]).map((s) => [s.status, s.reasons, s.train === null]),
			[["failed", ["the scene was not stepped"], true], ["passed", [], false]],
		); // biome-ignore format: one table
		// A job that fails for a reason that is not the spec's stops the run: the next spec would fail the same way.
		const two = join(work, "two");
		mkdirSync(two);
		writeFileSync(join(two, "0.json"), text("table", { description: "no mujoco" }));
		writeFileSync(join(two, "1.json"), text("bench"));
		const before = calls(work).length;
		const stopped = refused([join(work, "stopped"), "--proposals", two, "--python", python],
			/^gen-scene: the scene job exited 1: No module named 'mujoco'$/m); // biome-ignore format: one call
		assert.equal(calls(work).length, before + 1);
		assert.equal(stopped.stdout, "");
		refused(
			[join(work, "nopy"), "--proposals", two, "--python", join(work, "no-such-python")],
			/^gen-scene: .*no-such-python: /m,
		);
		// An account of other bytes than the proposal's is no account of it.
		writeFileSync(join(two, "0.json"), text("table", { description: "liar" }));
		refused(
			[join(work, "liar"), "--proposals", two, "--python", python],
			/scene\.json is the account of another spec than .*proposal\.json/,
		);
		// Nothing passed: the account is written and printed, and the exit status says so.
		writeFileSync(join(two, "0.json"), text("stack", { description: "overlap" }));
		writeFileSync(join(two, "1.json"), text("old", { version: 3 }));
		const nothing = run(work, [
			join(work, "nothing"),
			"--proposals",
			two,
			"--python",
			python,
			"--store",
			join(work, "store"),
		]);
		assert.equal(nothing.status, 1);
		assert.deepEqual(JSON.parse(nothing.stdout).samples.map((s: Sample) => s.status), ["failed", "refused"]); // biome-ignore format: one line
		assert.ok(!existsSync(join(work, "store")), "nothing is stored");
		assert.deepEqual(readdirSync(join(work, "home")), []);
	} finally {
		rmSync(work, { recursive: true, force: true });
	}
});

test("gen-scene.mjs: a proposal whose audit does not finish is refused, and the next one is still made", () => {
	const work = mkdtempSync(join(tmpdir(), "gen-scene-"));
	try {
		const { python } = standIns(work);
		const props = join(work, "props");
		mkdirSync(props);
		// One job ends itself after its seconds; the other does not, and is killed a little later. The third is just done.
		for (const [i, says] of ["slow", "hung", "tight"].entries())
			writeFileSync(join(props, `${i}.json`), text(`s${i}`, { description: says }));
		const started = performance.now();
		const r = run(work, [join(work, "gen"), "--proposals", props, "--python", python, "--timeout", "0.75"]);
		assert.equal(r.status, 0, r.stderr);
		assert.ok(performance.now() - started < 50_000, "a job was waited for");
		const why = "the audit did not finish in 0.75 s: use fewer shapes, and leave a gap between them";
		assert.deepEqual(
			(JSON.parse(r.stdout).samples as Sample[]).map((s) => [s.status, s.error]),
			[["refused", why], ["refused", why], ["passed", null]],
		); // biome-ignore format: a table
		assert.ok(calls(work).every((a) => a.slice(-2).join(" ") === "--timeout 0.75"));
	} finally {
		rmSync(work, { recursive: true, force: true });
	}
});

test("gen-scene.mjs: the scene job runs in its proposal's directory, so MuJoCo's log is not left where the launcher was started", () => {
	const work = realpathSync(mkdtempSync(join(tmpdir(), "gen-scene-")));
	try {
		const { python } = standIns(work);
		const [props, from] = [join(work, "props"), join(work, "launch")];
		mkdirSync(props);
		mkdirSync(from);
		writeFileSync(join(props, "0.json"), text("table", { description: "diverge" }));
		writeFileSync(join(props, "1.json"), text("stack", { description: "diverge overlap" }));
		// Everything the line names is relative to the directory it was started from: the interpreter, the run's
		// directory, the proposals and an import path of the operator's.
		const r = spawnSync(
			process.execPath,
			["--experimental-strip-types", "--no-warnings", SCRIPT, "../gen", "--proposals", relative(from, props), "--python", relative(from, python)],
			{ cwd: from, encoding: "utf8", env: { ...process.env, HOME: join(work, "home"), PI_EMBODIED_DIRS_RECORDS: "", PI_EMBODIED_RL_PYTHON: "", PI_EMBODIED_PI: "", PYTHONPATH: "lib:/abs/lib" } },
		); // biome-ignore format: one call
		assert.equal(r.status, 0, r.stderr);
		assert.deepEqual(JSON.parse(r.stdout).samples.map((s: Sample) => s.status), ["passed", "failed"]); // biome-ignore format: one line
		assert.deepEqual(readdirSync(from), [], "nothing is written where the launcher was started");
		for (const k of ["0", "1"]) {
			const here = join(work, "gen", k);
			assert.deepEqual(readdirSync(here).sort(), ["MUJOCO_LOG.TXT", "proposal.json", "scene"]);
			const log = JSON.parse(readFileSync(join(here, "MUJOCO_LOG.TXT"), "utf8"));
			assert.equal(log.cwd, here);
			// The services first, then the operator's entries, the relative one read against where the line was typed.
			const path = log.path.split(":");
			assert.deepEqual(path.slice(1), [join(from, "lib"), "/abs/lib"]);
			assert.ok(existsSync(join(path[0], "pi_embodied_services", "scenes", "gen.py")), path[0]);
		}
		// The job was handed absolute paths, so they are the same files from its own directory.
		assert.deepEqual(
			calls(work).map((c) => [c[3], c[5]]),
			[
				[join(work, "gen/0/proposal.json"), join(work, "gen/0/scene")],
				[join(work, "gen/1/proposal.json"), join(work, "gen/1/scene")],
			],
		);
		assert.deepEqual(readdirSync(join(work, "home")), []);
	} finally {
		rmSync(work, { recursive: true, force: true });
	}
});

/** A verified articulated asset's spec, and its record as gen-asset.mjs stores one. */
const cabinet = (name = "cabinet") => ({ version: 1, name, mount: "standing", links: [{ name: "case" }, { name: "door" }], joints: [{ name: "hinge" }] }); // biome-ignore format: one line
const cabinetRecord = (over: Partial<ArticulatedAsset> = {}) =>
	articulatedAssetRecord(
		{
			asset: "articulated", format: 1, name: "cabinet", mount: "standing", links: 2, joints: 1,
			spec: cabinet(), spec_sha256: digestOf(cabinet()), xml_sha256: "a".repeat(64), compiler: 1, mujoco: "3.3.0",
			check: { version: 1, verdict: "verified", thresholds: {}, readings: {}, not_applicable: [] }, ...over,
		},
		{ pipeline: "infra/gen_asset" },
	); // biome-ignore format: one call

test("an asset a scene names by a file or a record is put into its spec whole; a spec that names none keeps its bytes", () => {
	const pos = [0, 0, 0];
	const held = text("a", { assets: [{ name: "c", pos, spec: cabinet() }] });
	for (const same of [
		text("a"),
		text("a", { assets: [] }),
		held,
		held.replace('"version"', '"version": 2, "version"'),
	])
		assert.deepEqual(inlineAssets(same, {}), { text: same, placed: [] });
	const files: Record<string, string> = {
		"assets/cabinet.json": JSON.stringify(cabinet()),
		"twice.json": '{"version": 1, "version": 1}',
		"broken.json": "{",
		"huge.json": `${JSON.stringify(cabinet())}${" ".repeat(64 << 10)}`,
		"said.json": JSON.stringify({ ...cabinet(), description: 'a "version": in words, \\' }),
	};
	const file = (p: string) => {
		if (!(p in files)) throw new Error("no such file");
		return files[p];
	};
	const kept = cabinetRecord();
	const record = (id: string) => {
		if (id === kept.id) return kept;
		if (id === "asset-other") return makeArtifact("asset", { n: 1 }, { pipeline: "infra/gen_asset" });
		if (id === "scene-other") return { kind: "scene", body: kept.body };
		throw new Error(`${id} is not in the store`);
	};
	const of = (assets: unknown[]) => text("a", { assets });
	const got = inlineAssets(
		of([
			{ name: "c", pos, record: kept.id },
			{ name: "d", pos, spec: cabinet("held") },
			{ name: "e", pos, file: "assets/cabinet.json" },
			{ name: "f", pos, file: "said.json" },
		]),
		{ file, record },
	);
	assert.ok("text" in got, JSON.stringify(got));
	assert.deepEqual(got.placed, [
		{ name: "c", record: kept.id },
		{ name: "e", file: "assets/cabinet.json" },
		{ name: "f", file: "said.json" },
	]);
	assert.deepEqual(JSON.parse(String(got.text)), spec("a", { assets: [
		{ name: "c", pos, spec: cabinet() },
		{ name: "d", pos, spec: cabinet("held") },
		{ name: "e", pos, spec: cabinet() },
		{ name: "f", pos, spec: JSON.parse(files["said.json"]) },
	] })); // biome-ignore format: one call
	const refused = (
		entry: Record<string, unknown>,
		why: string,
		from: Parameters<typeof inlineAssets>[1] = { file, record },
	) =>
		assert.deepEqual(
			inlineAssets(
				of([
					{ name: "z", pos, spec: {} },
					{ name: "c", pos, ...entry },
				]),
				from,
			),
			{ error: why },
		);
	refused({ file: "twice.json", record: kept.id }, "assets[1] gives file and record: one of them");
	refused({ spec: cabinet(), record: kept.id }, "assets[1] gives spec and record: one of them");
	refused({ record: 3 }, "assets[1].record must be a string");
	refused({ record: kept.id }, "assets[1].record needs the store it is in (--store)", { file });
	refused({ record: "asset-0" }, "assets[1].record asset-0 cannot be read: asset-0 is not in the store");
	for (const other of ["asset-other", "scene-other"])
		refused({ record: other }, `assets[1].record ${other} is no articulated asset`);
	refused({ file: "twice.json" }, "assets[1].file twice.json gives a key twice in one object");
	refused({ file: "none.json" }, "assets[1].file none.json cannot be read: no such file");
	refused(
		{ file: "huge.json" },
		`assets[1].file huge.json is ${files["huge.json"].length} bytes; at most 65536 are taken`,
	);
	refused(
		{ file: "assets/cabinet.json" },
		"assets[1].file: a model's scene names no file; it holds the asset's spec",
		{ record },
	);
	assert.match((inlineAssets(of([{ name: "c", file: "broken.json" }]), { file }) as { error: string }).error, /^assets\[0\]\.file broken\.json cannot be read: /); // biome-ignore format: one line
	// Only a path below the folder, whatever the reader would do with another.
	for (const out of ["../x.json", "/etc/x.json", "a/../../x.json", "./x.json", ".x.json", "a//x.json", "a\\x.json", "x.txt", "", "x.json\n"])
		refused({ file: out }, "assets[1].file must be the path of a .json file below the proposals' folder"); // biome-ignore format: one list
	// Bytes: what names no asset comes back as it came, whatever is wrong with it for the services; what does is
	// refused for what they would refuse, and nothing that cannot be read is thrown.
	const BOM = Buffer.from([0xef, 0xbb, 0xbf]);
	const named = of([{ name: "c", pos, file: "marked.json" }]);
	for (const plain of [text("a"), held]) {
		const bytes = Buffer.concat([BOM, Buffer.from(plain)]);
		const as = inlineAssets(bytes, { file });
		assert.ok("text" in as && as.text === bytes && as.placed.length === 0);
	}
	assert.deepEqual(inlineAssets(Buffer.concat([BOM, Buffer.from(named)]), { file }), {
		error: "the spec starts with a byte order mark: write it as UTF-8 without one",
	});
	const whole = Buffer.from(JSON.stringify(cabinet()));
	for (const bad of [Buffer.concat([BOM, whole]), Buffer.from(JSON.stringify({ ...cabinet(), description: "\u00e9" }), "latin1")])
		assert.match((inlineAssets(named, { file: () => bad }) as { error: string }).error, /^assets\[0\]\.file marked\.json cannot be read: /); // biome-ignore format: a loop
	assert.ok("text" in inlineAssets(named, { file: () => whole }));
	for (const unread of ["{", Buffer.from([0x7b, 0xff, 0x7d])])
		assert.match((inlineAssets(unread, {}) as { error: string }).error, /^the spec's assets cannot be put in: /);
	// Rewriting a text would hide a key it gives twice, which the services refuse.
	const twice = of([{ name: "c", pos, record: kept.id }]).replace('"version"', '"version": 1, "version"');
	assert.deepEqual(inlineAssets(twice, { record }), { error: "the spec gives a key twice in one object" });
});

test("an account counts a scene's assets, and the record's largest movement is over bodies and assets", () => {
	const work = mkdtempSync(join(tmpdir(), "gen-scene-"));
	try {
		const assets = [{ name: "c", pos: [0, 0, 0], spec: cabinet() }];
		const pose = { pos: [0, 0, 0], quat: [1, 0, 0, 0], moved: 0.004, joints: { hinge: { rest: 0, end: 0.001 } } };
		const a = sceneDir(join(work, "a"), "table", (x) => {
			x.assets = 1;
			x.audit.assets = { c: pose };
		}, true, { assets }); // biome-ignore format: one call
		assert.equal(accountError(a), undefined);
		assert.equal(auditLine(a), "passed: table, 1 body and 1 asset, at rest after 2 s");
		assert.equal(auditLine({ ...a, assets: 2 }), "passed: table, 1 body and 2 assets, at rest after 2 s");
		const parent = cabinetRecord().id;
		const r = sceneRecord(join(work, "a"), readScene(join(work, "a")), {}, [parent, parent]);
		assert.deepEqual([r.parents, r.body.audit.max_moved], [[parent], 0.004]);
		const poses = "the audit does not give every asset's resting pose";
		for (const [over, why] of [
			[{ assets: 0 }, "assets is not a count"],
			[{ assets: 9 }, "assets is not a count"],
			[{ assets: 1.5 }, "assets is not a count"],
			[{ assets: 2 }, poses],
			[{ assets: undefined }, poses],
			[{ audit: { ...a.audit, assets: undefined } }, poses],
			[{ audit: { ...a.audit, assets: { c: { ...pose, moved: null } } } }, poses],
		] as const)
			assert.equal(accountError({ ...a, ...over }), why);
		// A spec that holds an asset the account does not count is not the account's.
		sceneDir(join(work, "b"), "table", undefined, true, { assets });
		assert.throws(() => readScene(join(work, "b")), /is not the account of the spec beside it/);
	} finally {
		rmSync(work, { recursive: true, force: true });
	}
});

test("gen-scene.mjs: a spec file with a byte order mark is that proposal's refusal, and the next one is still made", () => {
	const work = realpathSync(mkdtempSync(join(tmpdir(), "gen-scene-")));
	try {
		const { python } = standIns(work);
		const props = join(work, "props");
		mkdirSync(join(props, "assets"), { recursive: true });
		writeFileSync(join(props, "assets", "cabinet.json"), JSON.stringify(cabinet()));
		const assets = [{ name: "c", pos: [0, 0.5, 0], file: "assets/cabinet.json" }];
		// The job is what refuses the first, as it does any spec it cannot read: it is handed the bytes of the file.
		const marked = `\uFEFF${text("marked", { description: "refuse" })}`;
		writeFileSync(join(props, "0.json"), marked);
		writeFileSync(join(props, "1.json"), `\uFEFF${text("placed", { assets })}`);
		writeFileSync(join(props, "2.json"), text("good", { assets }));
		const dir = join(work, "gen");
		const r = run(work, [dir, "--proposals", props, "--python", python]);
		assert.equal(r.status, 0, r.stderr);
		const samples = JSON.parse(r.stdout).samples as Sample[];
		assert.deepEqual(
			samples.map((s) => [s.status, s.error]),
			[
				["refused", "bodies[0].geoms[0] reaches outside the world along z"],
				["refused", "the spec starts with a byte order mark: write it as UTF-8 without one"],
				["passed", null],
			],
		);
		assert.deepEqual(readFileSync(join(dir, "0", "proposal.json")), Buffer.from(marked));
		assert.equal(calls(work).length, 2);
	} finally {
		rmSync(work, { recursive: true, force: true });
	}
});

test("gen-scene.mjs: a scene is given an asset from the store or a file, and its record names the asset's as its parent", () => {
	const work = realpathSync(mkdtempSync(join(tmpdir(), "gen-scene-")));
	try {
		const { python, pi } = standIns(work);
		const [props, store] = [join(work, "props"), join(work, "store")];
		mkdirSync(join(props, "assets"), { recursive: true });
		const asset = writeArtifact(store, cabinetRecord()).record;
		const at = (more: Record<string, unknown>) => ({ name: "cupboard", pos: [0, 0.5, 0], ...more });
		writeFileSync(join(props, "assets", "cabinet.json"), JSON.stringify(cabinet()));
		const held = text("held", { assets: [at({ spec: cabinet() })] });
		writeFileSync(
			join(props, "0.json"),
			text("stored", { assets: [at({ record: asset.id }), { ...at({ record: asset.id }), name: "second" }] }),
		);
		writeFileSync(join(props, "1.json"), text("from_file", { assets: [at({ file: "assets/cabinet.json" })] }));
		writeFileSync(join(props, "2.json"), held);
		writeFileSync(join(props, "3.json"), text("lost", { assets: [at({ record: "asset-0000000000000000" })] }));
		// Five assets of 60 kB each: every file is taken, the spec that holds them all is too long.
		writeFileSync(
			join(props, "assets", "long.json"),
			JSON.stringify({ ...cabinet(), description: "x".repeat(60_000) }),
		);
		writeFileSync(
			join(props, "4.json"),
			text("long", {
				assets: Array.from({ length: 5 }, (_, i) => ({ ...at({ file: "assets/long.json" }), name: `c${i}` })),
			}),
		);
		const dir = join(work, "gen");
		const r = run(work, [dir, "--proposals", props, "--python", python, "--store", store]);
		assert.equal(r.status, 0, r.stderr);
		const samples = JSON.parse(r.stdout).samples as (Sample & { assets?: unknown })[];
		assert.deepEqual(samples.slice(0, 4).map((s) => [s.status, s.assets]), [
			["passed", [{ name: "cupboard", record: asset.id }, { name: "second", record: asset.id }]],
			["passed", [{ name: "cupboard", file: "assets/cabinet.json" }]],
			["passed", undefined],
			["refused", undefined],
		]); // biome-ignore format: a table
		assert.match(samples[4].error ?? "", /^the spec is \d+ bytes; at most 262144 are taken$/);
		assert.match(samples[3].error ?? "", /^assets\[0\]\.record asset-0000000000000000 cannot be read: /);
		// The job was handed the whole spec; one that held its asset already is the bytes it was.
		const handed = (k: number) => readFileSync(join(dir, String(k), "proposal.json"), "utf8");
		assert.deepEqual(JSON.parse(handed(1)), spec("from_file", { assets: [at({ spec: cabinet() })] }));
		assert.equal(handed(2), held);
		assert.equal(calls(work).length, 3);
		const record = (k: number) => readArtifact<SceneBody>(store, samples[k].record as string);
		assert.deepEqual([record(0).parents, record(1).parents, record(2).parents], [[asset.id], [], []]);
		assert.deepEqual(record(0).body.spec, JSON.parse(handed(0)));
		assert.match(r.stderr, /^proposal 0: passed: stored, 1 body and 2 assets, at rest/m);
		// Without a store no record can be placed; a model's reply may not name a file of the operator's.
		const bare = run(work, [join(work, "bare"), "--proposals", props, "--python", python]);
		assert.equal(JSON.parse(bare.stdout).samples[0].error, "assets[0].record needs the store it is in (--store)");
		writeFileSync(join(work, "replies", "0.md"), fenced("a", { assets: [at({ file: "assets/cabinet.json" })] }));
		const model = run(work, [join(work, "m"), "--model", "m/x", "--task", "t", "--python", python, "--pi", pi]);
		assert.equal(model.status, 1);
		assert.match(JSON.parse(model.stdout).samples[0].error, /a model's scene names no file/);
	} finally {
		rmSync(work, { recursive: true, force: true });
	}
});

/** A template of version 2 whose variants have these descriptions, one after another. */
const template = (says: string[], over: Record<string, unknown> = {}) =>
	text("desk", { version: 2, variants: { set: [{ at: "description", choice: says }] }, ...over });

test("a template of variants is of version 2 with a block, and no other spec has one", () => {
	assert.equal(specError(template(["a"]), true), undefined);
	assert.equal(specError(template(["a"])), "the spec is a template of variants: draw its scenes with --variants");
	assert.equal(specError(text("a", { version: 1, variants: {} })), "the spec is a template of variants: draw its scenes with --variants"); // biome-ignore format: one line
	assert.equal(specError(text("a", { version: 2, variants: null })), "the spec is a template of variants: draw its scenes with --variants"); // biome-ignore format: one line
	assert.equal(specError(text("a", { version: 2 }), true), "the template has no variants block");
	assert.equal(specError(text("a", { version: 2, variants: [] }), true), "the template has no variants block");
	assert.equal(specError(template(["a"], { version: 1 }), true), "a template of variants is of version 2");
});

test("variants are read only as the index of this template, seed and count names them", () => {
	const dir = mkdtempSync(join(tmpdir(), "gen-scene-"));
	try {
		mkdirSync(join(dir, "specs"));
		const good = () => ({
			format: 1,
			template: { sha256: sha("t") },
			seed: 3,
			variants: [
				{ index: 0, file: "specs/00000.json", sha256: sha("{}"), same_as: null, draws: 1, drawn: [], placed: {} },
			],
		});
		const want = { template: sha("t"), seed: 3, count: 1 };
		const read = (edit: (i: any) => void = () => {}) => {
			const index = good();
			edit(index);
			writeFileSync(join(dir, "index.json"), JSON.stringify(index));
			return readVariants(dir, want);
		};
		writeFileSync(join(dir, "specs", "00000.json"), "{}");
		assert.equal(read()[0].spec.toString(), "{}");
		const cases: [(i: any) => void, RegExp][] = [
			[(i) => { i.format = 2; }, /is no index of variants/],
			[(i) => { i.variants = {}; }, /is no index of variants/],
			[(i) => { i.template.sha256 = sha("u"); }, /of another template, seed or count/],
			[(i) => { delete i.template; }, /of another template, seed or count/],
			[(i) => { i.seed = 4; }, /of another template, seed or count/],
			[(i) => { i.variants = []; }, /of another template, seed or count/],
			[(i) => { i.variants[0].index = 1; }, /variant 0 is not specs\/00000.json/],
			[(i) => { i.variants[0].file = "../00000.json"; }, /variant 0 is not specs\/00000.json/],
			[(i) => { i.variants[0].sha256 = sha("[]"); }, /is not the spec .* names/],
		]; // biome-ignore format: one case a line
		for (const [edit, why] of cases) assert.throws(() => read(edit), why);
	} finally {
		rmSync(dir, { recursive: true, force: true });
	}
});

test("gen-scene.mjs: scenes drawn from a template are proposals of their own, and a record names the template, the seed and the draw", () => {
	const work = mkdtempSync(join(tmpdir(), "gen-scene-"));
	try {
		const { python } = standIns(work);
		const [dir, store] = [join(work, "out"), join(work, "store")];
		writeFileSync(join(work, "t.json"), template(["one", "overlap fixable", "two"]));
		const r = run(work, [dir, "--variants", join(work, "t.json"), "--count", "4", "--seed", "7", "--task", "a desk", "--python", python, "--store", store]); // biome-ignore format: one line
		assert.equal(r.status, 0, r.stderr);
		const gen = JSON.parse(r.stdout);
		const digest = sha(readFileSync(join(work, "t.json")));
		assert.deepEqual(gen.proposer, {
			kind: "variants",
			file: join(work, "t.json"),
			template_sha256: digest,
			seed: 7,
		});
		// A template that names no asset is handed over as it was written.
		assert.equal(sha(readFileSync(join(dir, "template.json"))), digest);
		assert.deepEqual(gen.samples.map((s: Sample) => [s.source, s.status]), [
			["specs/00000.json", "passed"],
			["specs/00001.json", "failed"],
			["specs/00002.json", "passed"],
			["specs/00003.json", "passed"],
		]); // biome-ignore format: a table
		assert.deepEqual(gen.samples[1].fixes, ["move ball up"]);
		assert.match(r.stderr, /^ {2}move ball up$/m);
		assert.equal(gen.samples[0].fixes, undefined);
		assert.equal(gen.samples[3].variant.same_as, 0);
		const [first] = calls(work);
		assert.deepEqual(first.slice(0, 10), ["-m", "pi_embodied_services.scenes.variants", "--spec", join(dir, "template.json"), "--out", join(dir, "variants"), "--count", "4", "--seed", "7"]); // biome-ignore format: one line
		assert.equal(calls(work).length, 5);
		const record = readArtifact(store, gen.samples[2].record);
		assert.deepEqual(record.produced_by.params, {
			proposer: {
				kind: "variants",
				file: "t.json",
				template_sha256: digest,
				seed: 7,
				index: 2,
				sha256: gen.samples[2].scene.spec_sha256,
				same_as: null,
				draws: 1,
				drawn: [{ at: "description", value: "two" }],
				placed: {},
			},
			task: "a desk",
		});
		assert.equal((record.body as SceneBody).spec_sha256, gen.samples[2].scene.spec_sha256);
		assert.ok(!("variants" in ((record.body as SceneBody).spec as object)));
	} finally {
		rmSync(work, { recursive: true, force: true });
	}
});

test("gen-scene.mjs: a template's assets are put in before its scenes are drawn, and are the parents of each", () => {
	const work = mkdtempSync(join(tmpdir(), "gen-scene-"));
	try {
		const { python } = standIns(work);
		const [dir, store] = [join(work, "out"), join(work, "store")];
		const kept = writeArtifact(store, cabinetRecord()).record;
		writeFileSync(join(work, "near.json"), JSON.stringify({ version: 1, name: "near" }));
		writeFileSync(join(work, "t.json"), template(["one", "two"], { assets: [{ name: "a", record: kept.id, pos: [0, 0, 0] }, { name: "b", file: "near.json", pos: [1, 0, 0] }] })); // biome-ignore format: one line
		const r = run(work, [
			dir,
			"--variants",
			join(work, "t.json"),
			"--count",
			"2",
			"--python",
			python,
			"--store",
			store,
		]);
		assert.equal(r.status, 0, r.stderr);
		const handed = JSON.parse(readFileSync(join(dir, "template.json"), "utf8"));
		assert.deepEqual(handed.assets[1], { name: "b", pos: [1, 0, 0], spec: { version: 1, name: "near" } });
		for (const s of JSON.parse(r.stdout).samples) {
			assert.deepEqual(s.assets, [
				{ name: "a", record: kept.id },
				{ name: "b", file: "near.json" },
			]);
			assert.deepEqual(readArtifact(store, s.record).parents, [kept.id]);
		}
	} finally {
		rmSync(work, { recursive: true, force: true });
	}
});

test("gen-scene.mjs: a template that cannot be drawn from stops the run before a scene is made", () => {
	const work = mkdtempSync(join(tmpdir(), "gen-scene-"));
	try {
		const { python } = standIns(work);
		let n = 0;
		const refused = (body: string, ...more: string[]) => {
			writeFileSync(join(work, "t.json"), body);
			const dir = join(work, `out${n++}`);
			const r = run(work, [dir, "--variants", join(work, "t.json"), "--python", python, ...more]);
			assert.equal(r.status, 1);
			assert.ok(!existsSync(join(dir, "gen.json")));
			return r.stderr.trim();
		};
		assert.match(refused(text("a", { version: 2 })), /the template has no variants block$/);
		assert.match(refused(`${template(["a"])}${" ".repeat(SPEC_BYTES)}`), /at most 262144 are taken$/);
		assert.match(
			refused(template(["a"], { assets: [{ name: "x", file: "none.json" }] })),
			/none.json cannot be read/,
		);
		assert.equal(calls(work).length, 0);
		assert.match(refused(template(["nowhere"])), /t.json: variant 0: none of 20 draws is a scene$/);
		assert.match(refused(template(["late"]), "--timeout", "0.3"), /1 scenes were not drawn in 0.3 s$/);
		assert.match(refused(template(["other seed"])), /of another template, seed or count$/);
		const usage = (args: string[], why: RegExp) => {
			const r = run(work, [join(work, "u"), ...args]);
			assert.equal(r.status, 1);
			assert.match(r.stderr, why);
		};
		const t = join(work, "t.json");
		usage(["--variants", t, "--proposals", work], /name one proposer/);
		usage(["--variants", t, "--samples", "2"], /--samples is the model's/);
		usage(["--proposals", work, "--count", "2"], /--count is the template's: it needs --variants/);
		usage(["--proposals", work, "--seed", "2"], /--seed is the template's: it needs --variants/);
		usage(["--variants", t, "--count", "0"], /--count must be a whole number from 1 to 10000, not 0/);
		usage(["--variants", t, "--count", "10001"], /--count must be a whole number/);
		usage(["--variants", t, "--seed", "1.5"], /--seed must be a whole number from 0 to 9007199254740991, not 1.5/);
		usage(["--variants", work], /is not a file/);
	} finally {
		rmSync(work, { recursive: true, force: true });
	}
});

test("fixes are sentences, and only of a scene that failed", () => {
	const audit = { mujoco: "3.3.0", settle_s: 2, penetration_tolerance: 0.001, loads: true, error: null, passed: false, reasons: ["1 pair"] }; // biome-ignore format: one object
	const account = (start: unknown) => ({
		format: 1, name: "a", bodies: 1, spec: { file: "spec.json", sha256: sha("s") }, xml: { file: "rejected.xml", sha256: sha("x") },
		mujoco: "3.3.0", audit: { ...audit, start }, passed: false,
	}); // biome-ignore format: one object
	const why = "the audit's fixes are not a list of sentences of a scene that failed";
	assert.equal(accountError(account({ deepest: 0.1, count: 1 })), undefined);
	assert.equal(accountError(account({ deepest: 0.1, count: 1, fixes: [{ text: "up" }] })), undefined);
	for (const fixes of [{}, ["up"], [null], [{ text: 1 }]])
		assert.equal(accountError(account({ deepest: 0.1, count: 1, fixes })), why);
});
