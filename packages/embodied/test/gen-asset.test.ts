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
import {
	type ArticulatedAsset,
	articulatedAssetError,
	articulatedAssetRecord,
	isArticulatedAsset,
	isBodyAsset,
} from "../src/infra/asset.ts";
import {
	ASSET_BYTES,
	type AssetAccount,
	accountError,
	assetLine,
	assetPrompt,
	assetRecord,
	EXIT_REFUSED,
	extractSpec,
	FORMAT,
	MAX_LINKS,
	readAsset,
	SYSTEM_PROMPT,
	specError,
	TESTS,
	unfinished,
	verdictOf,
} from "../src/infra/gen-asset.ts";
import { LIMITS, SYSTEM_PROMPT as SCENE_PROMPT } from "../src/infra/gen-scene.ts";
import { artifactError, digestOf, listArtifacts, readArtifact } from "../src/infra/records.ts";

const SCRIPT = fileURLToPath(new URL("../src/scripts/gen-asset.mjs", import.meta.url));
const SERVICES = fileURLToPath(new URL("../../../services/pi_embodied_services/scenes/", import.meta.url));
const sha = (s: string | Buffer) => createHash("sha256").update(s).digest("hex");
const tmp = (t: TestContext) => {
	const d = realpathSync(mkdtempSync(join(tmpdir(), "gen-asset-")));
	t.after(() => rmSync(d, { recursive: true, force: true }));
	return d;
};

/** A spec of two links; `description` steers the stand-in asset job (see `standIns`). */
const spec = (name: string, over: Record<string, unknown> = {}) => ({
	version: 1,
	name,
	mount: "standing",
	links: [
		{ name: "case", geoms: [{ type: "box", size: [0.4, 0.3, 0.5] }] },
		{ name: "door", geoms: [{ type: "box", size: [0.4, 0.015, 0.5] }] },
	],
	joints: [{ name: "hinge", parent: "case", child: "door", type: "hinge", axis: [0, 0, 1], origin: [0, 0, 0], range: [0, 1] }], // biome-ignore format: one line
	...over,
});
const text = (name: string, over: Record<string, unknown> = {}) => `${JSON.stringify(spec(name, over), null, 1)}\n`;
const fenced = (name: string, over: Record<string, unknown> = {}) => `An object.\n\`\`\`json\n${text(name, over)}\`\`\`\nDone.\n`; // biome-ignore format: one line

test("the prompts state the format, and carry the last proposals with what was wrong with them", () => {
	assert.equal(assetPrompt(" a cabinet ", []), "Object: a cabinet\n\nWrite the asset spec.");
	assert.equal(
		assetPrompt("a cabinet", [
			{ spec: '{"version": 1}\n', reasons: ["falls_short: the joint hinge stops", "topples: it leans"] },
			{ spec: null, reasons: ["the reply holds no fenced JSON block with the asset spec"] },
		]),
		[
			"Object: a cabinet", "", "This proposal was not kept:", "```json", '{"version": 1}', "```",
			"- falls_short: the joint hinge stops", "- topples: it leans", "", "This proposal was not kept:",
			"- the reply holds no fenced JSON block with the asset spec", "", "Write a corrected asset spec, whole.",
		].join("\n"),
	); // biome-ignore format: a prompt
	// A spec past the quoted length is said to be, and only the last three proposals are shown.
	assert.equal(
		assetPrompt("x", [{ spec: "y".repeat(8001), reasons: ["r"] }]),
		"Object: x\n\nThis proposal was not kept:\n(Its spec of 8001 characters is too long to be shown here.)\n- r\n\nWrite a corrected asset spec, whole.",
	); // biome-ignore format: one line
	assert.ok(assetPrompt("x", [{ spec: "y".repeat(8000), reasons: ["r"] }]).includes(`\n${"y".repeat(8000)}\n`));
	const pile = JSON.stringify({ links: [{ geoms: [1, 2, 3] }, { geoms: [4, 5] }, {}] });
	const why =
		"the checks of its 5 shapes did not finish in 300 s: use fewer shapes, and leave a gap between the parts";
	assert.deepEqual(
		[pile, Buffer.from(pile), Buffer.from(`\uFEFF${pile}`)].map((s) => unfinished(s, 300)),
		[why, why, why],
	);
	const four = assetPrompt(
		"x",
		[1, 2, 3, 4].map((n) => ({ spec: null, reasons: [`why ${n}`] })),
	);
	assert.ok(!four.includes("why 1") && four.includes("why 2") && four.includes("why 4"));
	for (const said of [/there are no holes/, /Leave a gap: build the outer part from several pieces/, /set the parts side by side/, /keep damping low/, /"mount": "standing" or "mounted"/, /2 to 12 links/, /at most 8 geoms/, /friction_loss/, /any other key is refused/])
		assert.match(SYSTEM_PROMPT, said); // biome-ignore format: one list
	assert.deepEqual(extractSpec(fenced("a")), { text: text("a") });
	assert.deepEqual(extractSpec("no"), { error: "the reply holds no fenced JSON block with the asset spec" });
});

test("the numbers and the tests named here are the services'", () => {
	const [spec_, check, job] = ["asset_spec.py", "asset_check.py", "gen_asset.py"].map((f) => readFileSync(join(SERVICES, f), "utf8")); // biome-ignore format: one line
	const docs = readFileSync(fileURLToPath(new URL("../docs/modules-and-papers.md", import.meta.url)), "utf8").replace(
		/\s+/g,
		" ",
	);
	for (const said of ["It has `--timeout` (300) seconds and ends itself after them", "`--rounds` (3) rounds of `--samples` (1): each round's prompt carries the last round's proposals (three at most, and a spec only up to 8,000 characters)"])
		assert.ok(docs.includes(said), said); // biome-ignore format: one list
	assert.match(spec_, new RegExp(`^FORMAT = ${FORMAT}$`, "m"));
	assert.match(spec_, new RegExp(`^MAX_LINKS = ${MAX_LINKS}$`, "m"));
	assert.match(spec_, /^ASSET_BYTES = 64 << 10$/m);
	assert.equal(ASSET_BYTES, 64 << 10);
	// The limits a prompt states are the ones the validation holds a spec to: a number it does not state costs a round.
	const scene = readFileSync(join(SERVICES, "spec.py"), "utf8");
	for (const [name, text] of [["DIMENSION", "(0.002, 10.0)"], ["MASS", "(1e-4, 1e4)"], ["DENSITY", "(1.0, 3e4)"], ["FRICTION", "(0.0, 10.0)"], ["WORLD_SIZE", "(0.1, 20.0)"]])
		assert.ok(scene.includes(`\n${name} = ${text}\n`), name); // biome-ignore format: one list
	assert.ok(scene.includes('TEXT = re.compile(r"[A-Za-z0-9 .,;:()+=%_-]{0,400}\\Z")'));
	assert.ok(spec_.includes('JOINTS = {"hinge": (-math.pi, math.pi), "slide": (-2.0, 2.0)}'));
	for (const said of ["from 0.002 to 10 ", "mass is from 0.0001 to 10000, density from 1 to 30000 and friction from 0 to 10", "at most 400 letters"])
		assert.ok(LIMITS.includes(said), said); // biome-ignore format: one list
	for (const p of [SYSTEM_PROMPT, SCENE_PROMPT]) assert.ok(p.includes(LIMITS));
	assert.match(SCENE_PROMPT, /Each edge of the world is from 0\.1 to 20\./);
	assert.match(SYSTEM_PROMPT, /each lowest below its highest and never equal/);
	// A prior nobody asked for is the model's guess, and an object that works would be refused for missing it.
	assert.match(SYSTEM_PROMPT, /Only when the request itself says how heavy or how large .* Otherwise leave prior out/);
	assert.match(
		SYSTEM_PROMPT,
		/First work out, in a few lines, what each part spans .* Then give one fenced ```json block/,
	);
	assert.match(SYSTEM_PROMPT, /within 2 cm of the rest of the object/);
	assert.match(check, /^APART = 0\.02$/m);
	assert.match(SYSTEM_PROMPT, /A link has no mass of its own/);
	assert.match(SYSTEM_PROMPT, /set the hinge further from the panel than that half/);
	assert.ok(!SYSTEM_PROMPT.split("\n")[2].includes("prior"), "the template to fill in has none");
	assert.match(SYSTEM_PROMPT, /inside -3\.14 to 3\.14 and a slide's inside -2 to 2, the low end below the high end/);
	assert.match(SYSTEM_PROMPT, /a case or a box that something goes into is not one box/);
	assert.match(job, new RegExp(`^EXIT_REFUSED = ${EXIT_REFUSED}$|import .*EXIT_REFUSED`, "m"));
	const table = check.slice(check.indexOf("\nTESTS = {"), check.indexOf("\nTHRESHOLDS"));
	const named = [...table.matchAll(/"(\w+)": \("(\w+)", "\w+"\)/g)].map((m) => [m[1], m[2]]);
	assert.deepEqual(Object.entries(TESTS), named);
});

test("the checks before the interpreter refuse what needs no simulator to refuse", () => {
	assert.equal(specError(text("a")), undefined);
	const name =
		"name must be a name of lower-case letters, digits and underscores that starts with a letter, at most 32 long";
	const links = "links must be a list of 2 to 12 links";
	const many = (n: number) => Array.from({ length: n }, () => ({}));
	const cases: [string | Buffer, string][] = [
		["{", "the spec is not JSON"],
		[Buffer.from([0x7b, 0xff, 0x7d]), "the spec is not JSON"],
		["[1]", "the spec must be an object"],
		[text("a", { version: 2 }), "version must be 1: the one format this reader takes"],
		[text("a/../b"), name],
		[text('a"><include file="x"/>'), name],
		[text("a", { links: {} }), links],
		[text("a", { links: many(1), joints: [] }), links],
		[text("a", { links: many(13), joints: many(12) }), links],
		[text("a", { joints: [] }), "joints must be a list of 1 joints: every link but the root is the child of one"],
		[text("a", { joints: many(2) }), "joints must be a list of 1 joints: every link but the root is the child of one"],
		[text("a", { joints: null }), "joints must be a list of 1 joints: every link but the root is the child of one"],
		[`${text("a")}${" ".repeat(ASSET_BYTES)}`, `the spec is ${text("a").length + ASSET_BYTES} bytes; at most 65536 are taken`],
	]; // biome-ignore format: a table
	for (const [given, error] of cases) assert.equal(specError(given), error, String(given).slice(0, 60));
	assert.equal(specError(text("a", { links: many(12), joints: many(11) })), undefined);
	assert.equal(specError(`${text("a")}${" ".repeat(ASSET_BYTES - text("a").length)}`), undefined);
});

/** A report whose tests all passed but those `failing` names. */
function report(failing: Record<string, [reason: string, detail: string]> = {}): AssetAccount["check"] {
	const tests: AssetAccount["check"]["tests"] = {};
	for (const [n, part] of Object.entries(TESTS)) {
		const bad = failing[n];
		tests[n] = { part, status: bad ? "failed" : part === "prior" ? "not_applicable" : "passed", reason: bad?.[0] ?? null,
			detail: bad?.[1] ?? null, readings: part === "prior" ? {} : { value: 1 } }; // biome-ignore format: one object
	}
	const reasons = Object.values(tests).flatMap((t) => (t.status === "failed" ? [`${t.reason}: ${t.detail}`] : []));
	return { checks: 1, mujoco: "3.3.0", thresholds: { overlap_m: 0.001 }, tests, verdict: verdictOf(tests), reasons };
}
const SHORT = { joints_move: ["falls_short", "the joint hinge stops 1.5 rad short"] } as Record<
	string,
	[string, string]
>;
const TOPPLES = { stays_upright: ["topples", "it leans by 1.5 rad"] } as Record<string, [string, string]>;

/** An asset job's directory as the job writes it. */
function assetDir(dir: string, name: string, check = report(), over: (a: AssetAccount) => void = () => {}) {
	mkdirSync(dir, { recursive: true });
	const xml = `<mujoco model="${name}"/>\n`;
	const file = check.verdict === "verified" ? "asset.xml" : "rejected.xml";
	writeFileSync(join(dir, "spec.json"), text(name));
	writeFileSync(join(dir, file), xml);
	const a: AssetAccount = {
		format: 1, name, mount: "standing", links: 2, joints: 1,
		spec: { file: "spec.json", sha256: sha(text(name)) },
		xml: { file, sha256: sha(xml) },
		compiler: 1, mujoco: "3.3.0", check, verdict: check.verdict,
	}; // biome-ignore format: one object
	over(a);
	writeFileSync(join(dir, "asset.json"), JSON.stringify(a));
	return a;
}

test("the verdict is the worst of the parts, and a test that was not run is no pass", () => {
	assert.equal(report().verdict, "verified");
	assert.equal(report(SHORT).verdict, "partial");
	assert.equal(report(TOPPLES).verdict, "failed");
	assert.equal(report({ ...SHORT, ...TOPPLES }).verdict, "failed");
	assert.equal(verdictOf({ a: { part: "rest", status: "not_run" } }), "failed");
	assert.equal(verdictOf({ a: { part: "motion", status: "not_run" } }), "partial");
	assert.equal(verdictOf({ a: { part: "prior", status: "not_applicable" } }), "verified");
});

test("an asset job's directory is read only when its files are the ones asset.json names; a verified asset becomes a record", (t) => {
	const work = tmp(t);
	const a = assetDir(join(work, "a"), "cabinet");
	const read = readAsset(join(work, "a"));
	assert.deepEqual(read, { account: a, spec: spec("cabinet"), xml: '<mujoco model="cabinet"/>\n' });
	assert.equal(assetLine(a), "verified: cabinet, 2 links, standing");
	const r = assetRecord(join(work, "a"), read, { proposer: { kind: "files", file: "cabinet.json" } });
	assert.equal(artifactError(r), undefined);
	assert.deepEqual([r.kind, r.parents], ["asset", []]);
	assert.deepEqual(r.produced_by, { pipeline: "infra/gen_asset", params: { proposer: { kind: "files", file: "cabinet.json" } }, run: join(work, "a") }); // biome-ignore format: one line
	assert.deepEqual(r.body, {
		asset: "articulated",
		format: 1,
		name: "cabinet",
		mount: "standing",
		links: 2,
		joints: 1,
		spec: spec("cabinet"),
		spec_sha256: digestOf(spec("cabinet")),
		xml_sha256: sha('<mujoco model="cabinet"/>\n'),
		compiler: 1,
		mujoco: "3.3.0",
		check: {
			version: 1,
			verdict: "verified",
			thresholds: { overlap_m: 0.001 },
			readings: Object.fromEntries(Object.entries(TESTS).flatMap(([n, p]) => (p === "prior" ? [] : [[n, { value: 1 }]]))), // biome-ignore format: one line
			not_applicable: ["mass_as_expected", "size_as_expected"],
		},
	} satisfies ArticulatedAsset);
	// The same asset written with other spacing, made elsewhere, is the same record.
	const other = assetDir(join(work, "b"), "cabinet", report(), (x) => {
		writeFileSync(join(work, "b", "spec.json"), JSON.stringify(spec("cabinet")));
		x.spec.sha256 = sha(JSON.stringify(spec("cabinet")));
	});
	assert.notEqual(other.spec.sha256, a.spec.sha256);
	assert.equal(assetRecord(join(work, "b"), readAsset(join(work, "b"))).id, r.id);
	// One that was not verified is read, and is no record.
	for (const [k, check, line] of [
		["p", report(SHORT), "partial: cabinet (falls_short: the joint hinge stops 1.5 rad short)"],
		["f", report(TOPPLES), "failed: cabinet (topples: it leans by 1.5 rad)"],
	] as const) {
		const x = assetDir(join(work, k), "cabinet", check);
		assert.equal(assetLine(x), line);
		assert.throws(() => assetRecord(join(work, k), readAsset(join(work, k))), /the asset was not verified \((falls_short|topples): /); // biome-ignore format: one line
	}
	// A file that is not the one named, or is missing; an account of another spec, though the digest agrees.
	writeFileSync(join(work, "b", "asset.xml"), "<mujoco/>");
	assert.throws(() => readAsset(join(work, "b")), /asset\.xml is not the model .* names \(its SHA-256 differs\)/);
	writeFileSync(join(work, "p", "spec.json"), text("stool"));
	assert.throws(() => readAsset(join(work, "p")), /spec\.json is not the spec .* names/);
	rmSync(join(work, "a", "asset.xml"));
	assert.throws(() => readAsset(join(work, "a")), /asset\.xml: no such file, though .* names it/);
	assert.throws(() => readAsset(join(work, "none")), /no such file \(the asset job writes it last\)/);
	for (const [k, edit] of [
		[
			"n",
			(x: AssetAccount) => {
				x.name = "bench";
			},
		],
		[
			"m",
			(x: AssetAccount) => {
				x.mount = "mounted";
			},
		],
		[
			"l",
			(x: AssetAccount) => {
				x.links = 3;
				x.joints = 2;
			},
		],
	] as const) {
		// biome-ignore format: a table
		assetDir(join(work, k), "cabinet", report(), edit);
		assert.throws(() => readAsset(join(work, k)), /is not the account of the spec beside it/, k);
	}
});

test("an account that contradicts itself is refused, field by field", (t) => {
	const work = tmp(t);
	const good = assetDir(join(work, "a"), "cabinet");
	const short = assetDir(join(work, "p"), "cabinet", report(SHORT));
	for (const a of [good, short]) assert.equal(accountError(a), undefined);
	const wrong = (edit: (a: any) => void, from = good) => {
		const a = structuredClone(from);
		edit(a);
		return accountError(a);
	};
	const xml = "xml is not the model with its SHA-256 (asset.xml when verified, rejected.xml when not)";
	const cases: [(a: any) => void, string][] = [
		[(a) => { a.format = 2; }, "format is not 1"],
		[(a) => { a.name = "../x"; }, "name is not an asset's name"],
		[(a) => { a.mount = "hanging"; }, "mount is not standing or mounted"],
		[(a) => { a.links = 1; }, "links is not a count of links"],
		[(a) => { a.links = 13; }, "links is not a count of links"],
		[(a) => { a.joints = 2; }, "joints is not one less than the links"],
		[(a) => { a.spec.file = "../spec.json"; }, "spec is not spec.json with its SHA-256"],
		[(a) => { a.spec.sha256 = "abc"; }, "spec is not spec.json with its SHA-256"],
		[(a) => { a.xml.file = "rejected.xml"; }, xml],
		[(a) => { a.xml.sha256 = "A".repeat(64); }, xml],
		[(a) => { a.compiler = 0; }, "compiler is not a version"],
		[(a) => { a.mujoco = ""; }, "mujoco is not a version"],
		[(a) => { a.check = null; }, "check is not a report"],
		[(a) => { a.check.thresholds = 3; }, "check is not a report"],
		[(a) => { a.check.mujoco = "3.2.7"; }, "the checks ran on another MuJoCo than the account names"],
		[(a) => { delete a.check.tests.settles; }, "the report's tests are not the checks'"],
		[(a) => { a.check.tests.extra = a.check.tests.settles; }, "the report's tests are not the checks'"],
		[(a) => { a.check.tests.settles.part = "motion"; }, "the test settles has no result"],
		[(a) => { a.check.tests.settles.status = "fine"; }, "the test settles has no result"],
		[(a) => { a.check.tests.settles.readings = null; }, "the test settles has no result"],
		[(a) => { a.check.reasons = ["falls_short: no"]; }, "the report's reasons are not its failed tests'"],
		// A test that did not run is no pass, whatever the verdict says.
		[(a) => { a.check.tests.settles.status = "not_run"; }, "the verdict is not the one its tests give"],
		[(a) => { a.check.verdict = "partial"; }, "the verdict is not the one its tests give"],
	]; // biome-ignore format: a table
	for (const [edit, error] of cases) assert.equal(wrong(edit), error, error);
	assert.equal(wrong((a) => { a.check.tests.joints_move.reason = null; }, short), "the test joints_move failed without a reason"); // biome-ignore format: one line
	assert.equal(wrong((a) => { a.check.reasons = []; }, short), "the report's reasons are not its failed tests'"); // biome-ignore format: one line
	assert.equal(wrong((a) => { a.verdict = "verified"; a.xml.file = "asset.xml"; }, short), "the verdict disagrees with the checks"); // biome-ignore format: one line
	for (const v of [null, [], "x"]) assert.equal(accountError(v), "not an object");
});

test("an asset record's body is an articulated object only when every field holds, and it is never a robot body", (t) => {
	const work = tmp(t);
	assetDir(work, "cabinet");
	const { body } = assetRecord(work, readAsset(work));
	assert.ok(isArticulatedAsset(body));
	assert.ok(!isBodyAsset(body));
	const cases: [Record<string, unknown>, string][] = [
		[{ asset: "body" }, 'asset is not "articulated"'],
		[{ asset: undefined }, 'asset is not "articulated"'],
		[{ format: 0 }, "format is not a version"],
		[{ name: "A" }, "name is not a name"],
		[{ mount: "wall" }, "mount is not standing or mounted"],
		[{ links: 1 }, "links is not a count of links"],
		[{ joints: 2 }, "joints is not one less than the links"],
		[{ spec: [] }, "spec is not an object"],
		[{ spec_sha256: "short" }, "spec_sha256 is not a SHA-256"],
		[{ spec: spec("bench") }, "spec_sha256 is not the digest of spec"],
		[{ xml_sha256: "short" }, "xml_sha256 is not a SHA-256"],
		[{ compiler: 1.5 }, "compiler is not a version"],
		[{ mujoco: "3 3" }, "mujoco is not a version"],
		[{ check: null }, "check is not a report"],
		[{ check: { ...body.check, readings: undefined } }, "check is not a report"],
		[{ check: { ...body.check, not_applicable: [1] } }, "check does not name the tests that did not apply"],
		[{ check: { ...body.check, verdict: "partial" } }, "the asset was not verified"],
	];
	for (const [over, why] of cases) {
		assert.equal(articulatedAssetError({ ...body, ...over }), why);
		assert.ok(!isArticulatedAsset({ ...body, ...over }));
		assert.throws(() => articulatedAssetRecord({ ...body, ...over } as ArticulatedAsset, { pipeline: "p" }), /^Error: the articulated asset: /); // biome-ignore format: one line
	}
	for (const v of [null, [], "x"]) assert.equal(articulatedAssetError(v), "not an object");
});

/**
 * A stand-in python for the asset job, steered by the spec's `description`: `refuse` exits 4 as the job's validation
 * does, `short` is partial, `topples` fails, `no mujoco` fails the job, `liar` accounts for another spec, `diverge` also
 * leaves MUJOCO_LOG.TXT in its working directory, `slow` ends itself after its --timeout as a shell around the job reports
 * it, `hung` takes a minute, `tight` its --timeout to the last; anything else is verified. And a stand-in pi that prints
 * `replies/<n>.md` and records how it was asked.
 */
function standIns(work: string) {
	const python = join(work, "python");
	const reports = JSON.stringify({ ok: report(), short: report(SHORT), topples: report(TOPPLES) });
	writeFileSync(
		python,
		`#!/usr/bin/env node
const fs = require("node:fs"), path = require("node:path"), crypto = require("node:crypto");
const a = process.argv.slice(2), reports = ${reports};
fs.appendFileSync(${JSON.stringify(join(work, "calls"))}, JSON.stringify(a) + "\\n");
const arg = (n) => a[a.indexOf(n) + 1];
const raw = fs.readFileSync(arg("--spec")), spec = JSON.parse(new TextDecoder().decode(raw)), says = spec.description || "";
if (says.includes("diverge")) fs.writeFileSync("MUJOCO_LOG.TXT", process.cwd());
const sleep = (s) => Atomics.wait(new Int32Array(new SharedArrayBuffer(4)), 0, 0, s * 1000);
if (says.includes("slow")) { sleep(Number(arg("--timeout"))); process.exit(128 + 14); }
if (says.includes("hung")) sleep(60);
if (says.includes("tight")) sleep(Number(arg("--timeout")));
if (says.includes("refuse")) { console.error("Traceback (most recent call last):\\nscenes.gen_asset: joints[0].axis has no direction: its length is 0"); process.exit(4); }
if (says.includes("no mujoco")) { console.error("scenes.gen_asset: No module named 'mujoco'"); process.exit(1); }
const check = says.includes("short") ? reports.short : says.includes("topples") ? reports.topples : reports.ok;
const sha = (b) => crypto.createHash("sha256").update(b).digest("hex");
const out = arg("--out"); fs.mkdirSync(out, { recursive: true });
const xml = '<mujoco model="' + spec.name + '"/>\\n', model = check.verdict === "verified" ? "asset.xml" : "rejected.xml";
const kept = says.includes("liar") ? raw + " " : raw;
fs.writeFileSync(path.join(out, "spec.json"), kept); fs.writeFileSync(path.join(out, model), xml);
fs.writeFileSync(path.join(out, "asset.json"), JSON.stringify({ format: 1, name: spec.name, mount: spec.mount, links: spec.links.length, joints: spec.joints.length,
	spec: { file: "spec.json", sha256: sha(kept) }, xml: { file: model, sha256: sha(xml) }, compiler: 1, mujoco: "3.3.0", check, verdict: check.verdict }));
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
	for (const d of ["replies", "home", "launch", "props"]) mkdirSync(join(work, d));
	return { python, pi, props: join(work, "props") };
}
/** The launcher with a HOME of its own, started from an empty directory. */
const run = (work: string, args: string[], env: Record<string, string> = {}) =>
	spawnSync(process.execPath, ["--experimental-strip-types", "--no-warnings", SCRIPT, ...args], {
		cwd: join(work, "launch"),
		encoding: "utf8",
		env: { ...process.env, HOME: join(work, "home"), PI_EMBODIED_DIRS_RECORDS: "", PI_EMBODIED_RL_PYTHON: "", PI_EMBODIED_PI: "", ...env }, // biome-ignore format: one object
	});
const calls = (work: string) =>
	existsSync(join(work, "calls"))
		? readFileSync(join(work, "calls"), "utf8").trim().split("\n").map((l) => JSON.parse(l) as string[]) // biome-ignore format: one line
		: [];
type Sample = {
	index: number;
	round: number;
	source: string | null;
	name: string | null;
	status: string;
	error: string | null;
	reasons: string[];
	asset: Record<string, unknown> | null;
	record: string | null;
};

test("gen-asset.mjs: a folder of specs; only a verified asset is stored, and the rest is in the account with its reasons", (t) => {
	const work = tmp(t);
	const { python, props } = standIns(work);
	const put = (f: string, body: string) => writeFileSync(join(props, f), body);
	put("a.json", text("cabinet"));
	put("b.json", text("jammed", { description: "short diverge" }));
	put("c.json", text("tower", { description: "topples" }));
	put("d.json", text("bad_axis", { description: "refuse" }));
	put("e.json", text("old", { version: 2 }));
	put("f.json", `${text("huge")}${" ".repeat(ASSET_BYTES)}`);
	put("g.json", text("chest", { mount: "mounted" }));
	put("notes.md", "not a spec");
	const store = join(work, "store");
	const dir = join(work, "gen");
	// Everything the line names may be relative to where it is typed: the job runs in the proposal's directory.
	const from = (p: string) => relative(join(work, "launch"), p);
	const r = run(work, [from(dir), "--proposals", from(props), "--task", "kitchen", "--python", from(python), "--store", store]); // biome-ignore format: one line
	assert.equal(r.status, 0, r.stderr);
	const gen = JSON.parse(r.stdout);
	assert.deepEqual(JSON.parse(readFileSync(join(dir, "gen.json"), "utf8")), gen);
	assert.deepEqual([gen.task, gen.proposer], ["kitchen", { kind: "files", dir: props }]);
	const samples = gen.samples as Sample[];
	assert.deepEqual(
		samples.map((s) => [s.index, s.round, s.source, s.status, s.name, s.error, s.reasons, s.record !== null]),
		[
			[0, 0, "a.json", "verified", "cabinet", null, [], true],
			[1, 0, "b.json", "partial", "jammed", null, ["falls_short: the joint hinge stops 1.5 rad short"], false],
			[2, 0, "c.json", "failed", "tower", null, ["topples: it leans by 1.5 rad"], false],
			[3, 0, "d.json", "refused", null, "joints[0].axis has no direction: its length is 0", [], false],
			[4, 0, "e.json", "refused", null, "version must be 1: the one format this reader takes", [], false],
			[5, 0, "f.json", "refused", null, `the spec is ${text("huge").length + ASSET_BYTES} bytes; at most 65536 are taken`, [], false],
			[6, 0, "g.json", "verified", "chest", null, [], true],
		],
	); // biome-ignore format: a table
	// Only what passed the checks made here reached the job, by absolute paths and as the bytes given.
	assert.deepEqual(
		calls(work),
		[0, 1, 2, 3, 6].map((k) => ["-m", "pi_embodied_services.scenes.gen_asset", "--spec", join(dir, `${k}`, "proposal.json"),
			"--out", join(dir, `${k}`, "asset"), "--timeout", "300"]),
	); // biome-ignore format: a table
	assert.equal(readFileSync(join(dir, "0", "proposal.json"), "utf8"), text("cabinet"));
	// MuJoCo's log is beside its proposal; nothing is written where the launcher was started, or under HOME.
	assert.equal(readFileSync(join(dir, "1", "MUJOCO_LOG.TXT"), "utf8"), join(dir, "1"));
	for (const d of ["launch", "home"]) assert.deepEqual(readdirSync(join(work, d)), [], d);
	const records = listArtifacts(store);
	assert.deepEqual(new Set(records.map((x) => x.id)), new Set([samples[0].record, samples[6].record]));
	const record = readArtifact<ArticulatedAsset>(store, samples[0].record as string);
	assert.ok(isArticulatedAsset(record.body));
	assert.deepEqual(record.body.spec, spec("cabinet"));
	assert.equal(record.body.xml_sha256, sha(readFileSync(join(dir, "0", "asset", "asset.xml"))));
	assert.deepEqual(record.parents, []);
	assert.deepEqual(record.produced_by, { pipeline: "infra/gen_asset", params: { proposer: { kind: "files", file: "a.json" }, task: "kitchen" }, run: join(dir, "0", "asset") }); // biome-ignore format: one line
	assert.deepEqual(samples[1].asset, { dir: join("1", "asset"), mount: "standing", links: 2, spec_sha256: sha(readFileSync(join(props, "b.json"))),
		xml: "rejected.xml", xml_sha256: sha('<mujoco model="jammed"/>\n'), mujoco: "3.3.0" }); // biome-ignore format: one object
	assert.ok(
		r.stderr.includes(`proposal 0: verified: cabinet, 2 links, standing\nstored ${samples[0].record} in ${store}\n`),
	);
	// --text; the store and the interpreter from the environment; a run again finds the record there.
	const x = run(work, [join(work, "x"), "--proposals", props, "--text"], { PI_EMBODIED_DIRS_RECORDS: store, PI_EMBODIED_RL_PYTHON: python }); // biome-ignore format: one line
	assert.equal(x.status, 0, x.stderr);
	assert.deepEqual(x.stdout.split("\n").slice(0, 4), [
		"0 verified: cabinet",
		"1 partial: jammed (falls_short: the joint hinge stops 1.5 rad short)",
		"2 failed: tower (topples: it leans by 1.5 rad)",
		"3 refused (joints[0].axis has no direction: its length is 0)",
	]);
	assert.match(x.stderr, new RegExp(`^already stored ${samples[0].record} in `, "m"));
	assert.equal(listArtifacts(store).length, 2);
});

test("gen-asset.mjs: a spec file with a byte order mark is that proposal's refusal, and the next one is still made", (t) => {
	const work = tmp(t);
	const { python, props } = standIns(work);
	const marked = `\uFEFF${text("marked", { description: "refuse" })}`;
	writeFileSync(join(props, "0.json"), marked);
	writeFileSync(join(props, "1.json"), text("good"));
	const dir = join(work, "gen");
	const r = run(work, [dir, "--proposals", props, "--python", python]);
	assert.equal(r.status, 0, r.stderr);
	assert.deepEqual(
		(JSON.parse(r.stdout).samples as Sample[]).map((s) => [s.status, s.error]),
		[
			["refused", "joints[0].axis has no direction: its length is 0"],
			["verified", null],
		],
	);
	// The job is what refuses it, and it is handed the bytes of the file.
	assert.deepEqual(readFileSync(join(dir, "0", "proposal.json")), Buffer.from(marked));
});

test("gen-asset.mjs: a proposal whose checks do not finish is refused, and the next one is still made", (t) => {
	const work = tmp(t);
	const { python, pi, props } = standIns(work);
	// One job ends itself after its seconds; the other does not, and is killed a little later. The third is just done.
	for (const [i, says] of ["slow", "hung", "tight", "no mujoco"].entries())
		writeFileSync(join(props, `${i}.json`), text(`p${i}`, { description: says }));
	const dir = join(work, "gen");
	const started = performance.now();
	const r = run(work, [dir, "--proposals", props, "--python", python, "--timeout", "0.75"]);
	assert.ok(performance.now() - started < 50_000, "a job was waited for");
	// A job that fails before its seconds are over is no asset that takes too long.
	assert.equal(r.status, 1);
	assert.match(r.stderr, /^gen-asset: the asset job exited 1: No module named 'mujoco'$/m);
	const samples = JSON.parse(readFileSync(join(dir, "gen.json"), "utf8")).samples as Sample[];
	const why =
		"the checks of its 2 shapes did not finish in 0.75 s: use fewer shapes, and leave a gap between the parts";
	assert.deepEqual(samples.map((s) => [s.status, s.error]), [["refused", why], ["refused", why], ["verified", null]]); // biome-ignore format: one line
	assert.match(r.stderr, /^proposal 0: refused: the checks of its 2 shapes did not finish in 0\.75 s/m);
	assert.deepEqual(readdirSync(join(dir, "0")), ["proposal.json"]);
	assert.ok(calls(work).every((a) => a.slice(-2).join(" ") === "--timeout 0.75"));
	// A model is told of it in the next round.
	for (const [i, s] of [fenced("pile", { description: "slow" }), fenced("cabinet")].entries())
		writeFileSync(join(work, "replies", `${i}.md`), s);
	const m = run(work, [join(work, "m"), "--model", "a/b", "--task", "a cabinet", "--python", python, "--pi", pi, "--timeout", "0.5"]); // biome-ignore format: one call
	assert.equal(m.status, 0, m.stderr);
	const asked = JSON.parse(readFileSync(join(work, "replies", "asked1.json"), "utf8")) as string[];
	assert.equal(asked.at(-1), assetPrompt("a cabinet", [{ spec: text("pile", { description: "slow" }), reasons: [why.replace("0.75", "0.5")] }])); // biome-ignore format: one line
});

test("gen-asset.mjs: a model's failed proposals go into the next round's prompt with their reasons, until one is verified", (t) => {
	const work = tmp(t);
	const { python, pi } = standIns(work);
	const replies = [
		"I cannot.",
		fenced("tower", { description: "topples" }),
		fenced("jammed", { description: "short" }),
		fenced("odd", { description: "refuse" }),
		fenced("cabinet"),
		fenced("bench"),
		fenced("never"),
	];
	for (const [i, s] of replies.entries()) writeFileSync(join(work, "replies", `${i}.md`), s);
	const [dir, store] = [join(work, "gen"), join(work, "store")];
	const r = run(work, [dir, "--model", "selfhost/qwen", "--task", "a cabinet", "--rounds", "4", "--samples", "2", "--thinking", "low",
		"--python", python, "--pi", pi, "--store", store]); // biome-ignore format: one call
	assert.equal(r.status, 0, r.stderr);
	const samples = JSON.parse(r.stdout).samples as Sample[];
	assert.deepEqual(
		samples.map((s) => [s.index, s.round, s.status]),
		[[0, 0, "refused"], [1, 0, "failed"], [2, 1, "partial"], [3, 1, "refused"], [4, 2, "verified"], [5, 2, "verified"]],
	); // biome-ignore format: a table
	const asked = (n: number) => JSON.parse(readFileSync(join(work, "replies", `asked${n}.json`), "utf8")) as string[];
	assert.deepEqual(asked(0), ["-p", "--no-session", "--no-tools", "--no-extensions", "--no-skills", "--no-context-files",
		"--model", "selfhost/qwen", "--system-prompt", SYSTEM_PROMPT, "--thinking", "low", assetPrompt("a cabinet", [])]); // biome-ignore format: one list
	// Within a round every proposal is asked the same; the next carries the last round's, not the ones before.
	assert.equal(asked(1).at(-1), asked(0).at(-1));
	const first = assetPrompt("a cabinet", [
		{ spec: null, reasons: ["the reply holds no fenced JSON block with the asset spec"] },
		{ spec: text("tower", { description: "topples" }), reasons: ["topples: it leans by 1.5 rad"] },
	]);
	assert.deepEqual([asked(2).at(-1), asked(3).at(-1)], [first, first]);
	assert.equal(
		asked(4).at(-1),
		assetPrompt("a cabinet", [
			{
				spec: text("jammed", { description: "short" }),
				reasons: ["falls_short: the joint hinge stops 1.5 rad short"],
			},
			{
				spec: text("odd", { description: "refuse" }),
				reasons: ["joints[0].axis has no direction: its length is 0"],
			},
		]),
	);
	assert.ok(!existsSync(join(work, "replies", "asked6.json")), "no round after the one with a verified asset");
	assert.equal(readFileSync(join(dir, "2", "prompt.md"), "utf8"), `${first}\n`);
	assert.equal(readFileSync(join(dir, "0", "reply.md"), "utf8"), "I cannot.");
	assert.deepEqual(readArtifact(store, samples[4].record as string).produced_by.params, { proposer: { kind: "model", model: "selfhost/qwen" }, task: "a cabinet" }); // biome-ignore format: one line
	assert.equal(listArtifacts(store).length, 2);
	// One proposal a round and three rounds are the defaults; no verified asset is exit 1.
	for (const n of [6, 7, 8, 9]) writeFileSync(join(work, "replies", `${n}.md`), "No.");
	const none = run(work, [join(work, "none"), "--model", "m/x", "--task", "t", "--python", python], {
		PI_EMBODIED_PI: pi,
	});
	assert.equal(none.status, 1);
	assert.deepEqual(JSON.parse(none.stdout).samples.map((s: Sample) => [s.round, s.status]), [[0, "refused"], [1, "refused"], [2, "refused"]]); // biome-ignore format: one line
	assert.ok(!asked(6).includes("--thinking"));
});

test("gen-asset.mjs: usage errors name what is wrong, and a job or a proposer that cannot run stops the run", (t) => {
	const work = tmp(t);
	const { python, pi, props } = standIns(work);
	writeFileSync(join(props, "0.json"), text("cabinet", { description: "short" }));
	const base = ["--proposals", props, "--python", python];
	const refused = (args: string[], why: RegExp) => {
		const x = run(work, args);
		assert.equal(x.status, 1, args.join(" "));
		assert.match(x.stderr, why);
		return x;
	};
	const c = join(work, "c");
	refused(base, /^gen-asset: usage:/);
	refused([c, "--python", python], /name one proposer/);
	refused([c, ...base, "--model", "m/x", "--task", "t"], /name one proposer/);
	for (const o of [
		["--thinking", "low"],
		["--rounds", "2"],
		["--samples", "2"],
	])
		refused([c, ...base, ...o], new RegExp(`${o[0]} is the model's: it needs --model`));
	for (const s of ["0", "-1", "soon", "86401", ""])
		refused([c, ...base, `--timeout=${s}`], /--timeout must be a number of seconds in \(0, 86400\], not /);
	refused([c, "--model", "m/x", "--task", " "], /--model needs --task <text>/);
	refused([c, "--model", "m/x", "--task", "t", "--rounds", "0"], /--rounds must be a whole number >= 1, not 0/);
	refused([c, "--model", "m/x", "--task", "t", "--samples", "1.5"], /--samples must be a whole number >= 1, not 1\.5/);
	refused([c, "--proposals", join(work, "nowhere")], /is not a directory/);
	refused([c, "--proposals", join(work, "home")], /holds no \.json spec file/);
	assert.ok(!existsSync(c), "a refused line makes no directory");
	assert.deepEqual(calls(work), []);
	// Nothing verified: the account is printed, nothing is stored, and the exit status says so.
	const nothing = run(work, [c, ...base, "--store", join(work, "store")]);
	assert.equal(nothing.status, 1);
	assert.deepEqual(
		JSON.parse(nothing.stdout).samples.map((s: Sample) => s.status),
		["partial"],
	);
	assert.ok(!existsSync(join(work, "store")));
	refused([c, ...base], /gen\.json already exists: a run never overwrites another's/);
	writeFileSync(join(props, "0.json"), text("cabinet", { description: "no mujoco" }));
	writeFileSync(join(props, "1.json"), text("bench"));
	const before = calls(work).length;
	refused([join(work, "d"), ...base], /^gen-asset: the asset job exited 1: No module named 'mujoco'$/m);
	assert.equal(calls(work).length, before + 1);
	writeFileSync(join(props, "0.json"), text("cabinet", { description: "liar" }));
	refused([join(work, "e"), ...base], /asset\.json is the account of another spec than .*proposal\.json/);
	refused([join(work, "f"), "--proposals", props, "--python", join(work, "no-such")], /^gen-asset: .*no-such: /m);
	refused([join(work, "g"), "--model", "m/x", "--task", "t", "--pi", pi], /^gen-asset: the proposer exited 1: /m);
	refused([join(work, "h"), "--model", "m/x", "--task", "t", "--pi", join(work, "no-pi")], /^gen-asset: .*no-pi: /m);
});
