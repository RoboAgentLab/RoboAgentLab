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
import { type Archive, readArchiveChain } from "../src/infra/archive.ts";
import { type BodyAsset, bodyAssetError, bodyAssetRecord, isBodyAsset } from "../src/infra/asset.ts";
import type { EvalReport } from "../src/infra/eval-report.ts";
import {
	accountError,
	type BodyAccount,
	bodyAsset,
	bodyRecord,
	ENV_ID,
	ENV_MODULE,
	EXIT_REFUSED,
	extractParams,
	FAMILY,
	FORMAT,
	GEAR,
	jobReason,
	LENGTH,
	LINKS,
	MIN_DX,
	type Morph,
	morphText,
	PARAMS_BYTES,
	paramsError,
	RADIUS,
	RANGE,
	readBody,
	roundPrompt,
	SYSTEM_PROMPT,
	scoredOf,
	scoreOf,
	TOTAL_LENGTH,
	trainArgs,
} from "../src/infra/morphology.ts";
import { artifactError, digestOf, listArtifacts, readArtifact } from "../src/infra/records.ts";
import type { Training } from "../src/infra/rl-train.ts";

const SCRIPT = fileURLToPath(new URL("../src/scripts/morph.mjs", import.meta.url));
const ARCHIVE = fileURLToPath(new URL("../src/scripts/archive.mjs", import.meta.url));
const SERVICES = fileURLToPath(new URL("../../../services/pi_embodied_services/rl/", import.meta.url));
const sha = (s: string | Buffer) => createHash("sha256").update(s).digest("hex");

/**
 * A body's parameters. The stand-in jobs (see `standIns`) read the first link: its `length` is the metres the
 * trained policy moves the body, and its `radius` steers what goes wrong.
 */
const params = (length = 1, over: Record<string, unknown> = {}, radius = 0.1) => ({
	version: 1,
	family: "swimmer",
	links: [{ length, radius }, { length: 1, radius: 0.1 }, { length: 1, radius: 0.1 }],
	joints: [{ range: 1.75, gear: 150 }, { range: 1.75, gear: 150 }],
	...over,
}); // biome-ignore format: one object
const text = (length = 1, over: Record<string, unknown> = {}, radius = 0.1) =>
	`${JSON.stringify(params(length, over, radius))}\n`;
const fenced = (length = 1, over: Record<string, unknown> = {}, radius = 0.1) =>
	`A body.\n\`\`\`json\n${text(length, over, radius)}\`\`\`\nDone.\n`;

test("the bounds a prompt states and the names a tie reads are the services' own", () => {
	const bodies = readFileSync(join(SERVICES, "bodies.py"), "utf8");
	const swimmer = readFileSync(join(SERVICES, "swimmer.py"), "utf8");
	const line = (name: string, source = bodies) => new RegExp(`^${name} = (.*)$`, "m").exec(source)?.[1];
	const pair = (v: readonly [number, number]) => `(${v.map((n) => (Number.isInteger(n) ? n : String(n))).join(", ")})`;
	assert.equal(line("FORMAT"), String(FORMAT));
	assert.equal(line("FAMILY"), JSON.stringify(FAMILY));
	assert.equal(line("LINKS"), pair(LINKS));
	assert.equal(line("LENGTH"), "(0.2, 2.0)");
	assert.deepEqual([...LENGTH], [0.2, 2.0]);
	assert.equal(line("RADIUS"), pair(RADIUS));
	assert.equal(line("RANGE"), pair(RANGE));
	assert.equal(line("GEAR"), "(10.0, 300.0)");
	assert.deepEqual([...GEAR], [10, 300]);
	assert.equal(line("TOTAL_LENGTH"), "6.0");
	assert.equal(TOTAL_LENGTH, 6);
	assert.equal(line("PARAMS_BYTES"), "16 << 10");
	assert.equal(PARAMS_BYTES, 16 << 10);
	assert.equal(line("EXIT_REFUSED"), String(EXIT_REFUSED));
	assert.equal(line("ENV_ID", swimmer), JSON.stringify(ENV_ID));
	assert.equal(ENV_MODULE, "pi_embodied_services.rl.swimmer");
	// The environment's own bound on min_dx is the launcher's.
	assert.equal(line("MAX_MIN_DX", swimmer), "100.0");
	assert.equal(line("MIN_DX", swimmer), String(MIN_DX));
	for (const word of ['"version": 1', '"family": "swimmer"', "3 to 6 links", "0.2 to 2 m", "0.02 to 0.2 m", "at most 6 m", "0.2 to 2.5", "10 to 300", "any other key"]) // biome-ignore format: one list
		assert.ok(SYSTEM_PROMPT.includes(word), word);
});

test("a round's prompt carries the elites' parameters and scores, best first, and what was refused or failed", () => {
	assert.equal(roundPrompt(0, [], []), "Propose a body.");
	// The first round shows none, whatever is handed over; a later round with nothing trained asks afresh.
	assert.equal(roundPrompt(0, [{ params: params(), score: 1 }], []), "Propose a body.");
	assert.equal(roundPrompt(2, [], [{ error: "links[0].length must be in [0.2, 2], not 3" }]), "Propose a body.\n\nThese proposals were refused or failed:\n- links[0].length must be in [0.2, 2], not 3"); // biome-ignore format: one line
	const one = roundPrompt(1, [{ params: params(1.5), score: 1.23456 }], []);
	assert.equal(
		one,
		`The best body so far, best first, each with the metres its trained policy moved it forward in one episode (the mean over the evaluation):\n\nBody 1 (1.235 m):\n\`\`\`json\n${JSON.stringify(params(1.5))}\n\`\`\`\n\nPropose a body that is not one of these and that should get further.`,
	);
	const two = roundPrompt(1, [{ params: params(1.5), score: 2 }, { params: params(0.5), score: -0.5 }], [{ error: "a" }, { error: "b" }]); // biome-ignore format: one line
	assert.match(two, /^The 2 best bodies so far, best first/);
	assert.ok(two.indexOf("Body 1 (2.000 m):") < two.indexOf("Body 2 (-0.500 m):"));
	assert.ok(two.includes(JSON.stringify(params(0.5))));
	assert.ok(two.endsWith("These proposals were refused or failed:\n- a\n- b"));
	// Only the last few failures are repeated.
	const many = roundPrompt(
		1,
		[],
		Array.from({ length: 8 }, (_, i) => ({ error: `e${i}` })),
	);
	assert.ok(!many.includes("- e2") && many.includes("- e3") && many.includes("- e7"));
});

test("a reply's parameters are its last fenced JSON block, or the whole reply when that is one object", () => {
	assert.deepEqual(extractParams(fenced(1)), { text: text(1) });
	assert.deepEqual(extractParams(`${fenced(1)}\nBetter:\n${fenced(2)}`), { text: text(2) });
	assert.deepEqual(extractParams(`\n  ${text(1)}  `), { text: text(1) });
	const error = "the reply holds no fenced JSON block with the body's parameters";
	assert.deepEqual(extractParams(`\`\`\`xml\n<mujoco/>\n\`\`\``), { error });
	assert.deepEqual(extractParams(`Here it is: ${text(1)}`), { error });
	assert.deepEqual(extractParams("a longer tail"), { error });
});

test("the checks before the interpreter refuse what needs no interpreter to refuse", () => {
	assert.equal(paramsError(text()), undefined);
	assert.equal(paramsError(Buffer.from(text())), undefined);
	const links = "links must be a list of 3 to 6 links";
	const link = { length: 1, radius: 0.1 };
	const cases: [string | Buffer, string][] = [
		["{", "the parameters are not JSON"],
		[Buffer.from([0x7b, 0xff, 0x7d]), "the parameters are not JSON"],
		["<mujoco/>", "the parameters are not JSON"],
		["[1]", "the parameters must be an object"],
		["null", "the parameters must be an object"],
		[text(1, { version: 2 }), "version must be 1: the one format this reader takes"],
		[text(1, { version: "1" }), "version must be 1: the one format this reader takes"],
		[text(1, { family: "walker" }), 'family must be "swimmer": the one family of bodies there is'],
		[text(1, { family: undefined }), 'family must be "swimmer": the one family of bodies there is'],
		[text(1, { links: {} }), links],
		[text(1, { links: [link, link] }), links],
		[text(1, { links: Array.from({ length: 7 }, () => link) }), links],
		[text(1, { joints: [{}] }), "joints must be a list of 2 joints: one between each two of the 3 links"],
		[text(1, { joints: [{}, {}, {}] }), "joints must be a list of 2 joints: one between each two of the 3 links"],
		[text(1, { joints: "two" }), "joints must be a list of 2 joints: one between each two of the 3 links"],
		[`${text()}${" ".repeat(PARAMS_BYTES)}`, `the parameters are ${text().length + PARAMS_BYTES} bytes; at most 16384 are taken`],
	]; // biome-ignore format: a table
	for (const [given, error] of cases) assert.equal(paramsError(given), error, String(given).slice(0, 60));
	// What only the services judge passes here: a number out of its bounds, an unknown key.
	assert.equal(paramsError(text(9, { name: "fast" })), undefined);
	assert.equal(paramsError(text(1, { links: Array.from({ length: 6 }, () => link), joints: [1, 2, 3, 4, 5] })), undefined); // biome-ignore format: one line
	assert.equal(paramsError(`${text()}${" ".repeat(PARAMS_BYTES - text().length)}`), undefined);
});

/** A body job's directory as the job writes it; `edit` changes the account before it is written. */
function bodyDir(root: string, name: string, p = params(), edit: (a: any) => void = () => {}) {
	const dir = join(root, name);
	mkdirSync(dir, { recursive: true });
	const raw = `${JSON.stringify(p)}\n`;
	const xml = `<mujoco model="pi_swimmer">${JSON.stringify(p.links)}</mujoco>\n`;
	writeFileSync(join(dir, "params.json"), raw);
	writeFileSync(join(dir, "body.xml"), xml);
	const account = {
		format: 1,
		family: "swimmer",
		links: p.links.length,
		params: p,
		source: { file: "params.json", sha256: sha(raw) },
		xml: { file: "body.xml", sha256: sha(xml) },
		compiler: 1,
		mujoco: "3.3.0",
		loaded: { bodies: p.links.length, motors: p.links.length - 1, mass: 94.2 },
	};
	edit(account);
	writeFileSync(join(dir, "body.json"), JSON.stringify(account));
	return { dir, account: account as BodyAccount, xml };
}

test("a body job's directory is read only when its files are the ones body.json names; a body becomes an asset record", (t) => {
	const root = mkdtempSync(join(tmpdir(), "morph-"));
	t.after(() => rmSync(root, { recursive: true, force: true }));
	const made = bodyDir(root, "ok");
	const read = readBody(made.dir);
	assert.deepEqual(read.account, made.account);
	assert.equal(read.xml, made.xml);
	const record = bodyRecord(made.dir, read.account, { proposer: { kind: "files", file: "a.json" } });
	assert.equal(artifactError(record), undefined);
	assert.deepEqual(
		[record.kind, record.parents, record.produced_by],
		[
			"asset",
			[],
			{ pipeline: "evo/morphology", params: { provider: "swimmer_params", proposer: { kind: "files", file: "a.json" } }, run: made.dir },
		],
	); // biome-ignore format: one table
	assert.deepEqual(record.body, {
		asset: "body",
		family: "swimmer",
		format: 1,
		params: params(),
		params_sha256: digestOf(params()),
		xml_sha256: sha(made.xml),
		compiler: 1,
		mujoco: "3.3.0",
	});
	assert.deepEqual(bodyAsset(read.account), record.body);
	assert.ok(isBodyAsset(record.body));
	// The record is of the body, not of who proposed it or where: the same body from another run is the same record.
	assert.equal(bodyRecord("/elsewhere", read.account).id, record.id);
	assert.notEqual(bodyRecord(made.dir, bodyDir(root, "other", params(1.5)).account).id, record.id);

	const refused = (name: string, edit: (dir: string) => void, why: RegExp) => {
		const { dir } = bodyDir(root, name);
		edit(dir);
		assert.throws(() => readBody(dir), why, name);
	};
	refused("none", (d) => rmSync(join(d, "body.json")), /body\.json: no such file \(the body job writes it last\)$/);
	refused("cut", (d) => writeFileSync(join(d, "body.json"), "{"), /body\.json: /);
	refused("xml", (d) => writeFileSync(join(d, "body.xml"), "<mujoco><include file='x'/></mujoco>"), /body\.xml is not the model .* names \(its SHA-256 differs\)$/); // biome-ignore format: one line
	refused("params", (d) => writeFileSync(join(d, "params.json"), text(1.5)), /params\.json is not the parameter file .* names \(its SHA-256 differs\)$/); // biome-ignore format: one line
	refused("gone", (d) => rmSync(join(d, "body.xml")), /body\.xml: no such file, though .* names it$/);
});

test("an account that contradicts itself is refused, field by field", (t) => {
	const root = mkdtempSync(join(tmpdir(), "morph-"));
	t.after(() => rmSync(root, { recursive: true, force: true }));
	const { account } = bodyDir(root, "ok");
	assert.equal(accountError(account), undefined);
	const cases: [(a: any) => void, string][] = [
		[(a) => { a.format = 2; }, "format is not 1"],
		[(a) => { a.family = "walker"; }, "family is not swimmer"],
		[(a) => { a.links = 2; }, "links is not a count of links"],
		[(a) => { a.links = 7; }, "links is not a count of links"],
		[(a) => { a.params = null; }, "params are not the body's parameters"],
		[(a) => { a.params = { ...a.params, family: "walker" }; }, "params are not the body's parameters"],
		[(a) => { a.params = { ...a.params, version: 2 }; }, "params are not the body's parameters"],
		[(a) => { a.links = 4; }, "params do not hold the links the account counts, with a joint between each two"],
		[(a) => { a.params = { ...a.params, joints: [{}] }; }, "params do not hold the links the account counts, with a joint between each two"],
		[(a) => { a.source.file = "../params.json"; }, "source is not params.json with its SHA-256"],
		[(a) => { a.source.sha256 = "abc"; }, "source is not params.json with its SHA-256"],
		[(a) => { a.xml.file = "rejected.xml"; }, "xml is not body.xml with its SHA-256"],
		[(a) => { a.xml.sha256 = "A".repeat(64); }, "xml is not body.xml with its SHA-256"],
		[(a) => { a.compiler = 0; }, "compiler is not a version"],
		[(a) => { a.compiler = "1"; }, "compiler is not a version"],
		[(a) => { a.mujoco = "3.3.0; rm"; }, "mujoco is not a version"],
		[(a) => { a.loaded.bodies = 4; }, "loaded is not the chain the account counts (its bodies, its motors and a mass)"],
		[(a) => { a.loaded.motors = 3; }, "loaded is not the chain the account counts (its bodies, its motors and a mass)"],
		[(a) => { a.loaded.mass = 0; }, "loaded is not the chain the account counts (its bodies, its motors and a mass)"],
		[(a) => { delete a.loaded; }, "loaded is not the chain the account counts (its bodies, its motors and a mass)"],
	]; // biome-ignore format: a table
	for (const [edit, why] of cases) {
		const a = structuredClone(account);
		edit(a);
		assert.equal(accountError(a), why);
	}
	assert.equal(accountError([]), "not an object");
});

test("an asset record's body is a body only when every field holds", () => {
	const body = bodyAsset(bodyDir(mkdtempSync(join(tmpdir(), "morph-")), "ok").account);
	assert.equal(bodyAssetError(body), undefined);
	const cases: [Record<string, unknown>, string][] = [
		[{ asset: "mesh" }, 'asset is not "body"'],
		[{ asset: undefined }, 'asset is not "body"'],
		[{ family: "Swimmer!" }, "family is not a name"],
		[{ format: 0 }, "format is not a version"],
		[{ params: [1] }, "params is not an object"],
		[{ params_sha256: "abc" }, "params_sha256 is not a SHA-256"],
		[{ params_sha256: "0".repeat(64) }, "params_sha256 is not the digest of params"],
		[{ params: { ...(body.params as object), version: 2 } }, "params_sha256 is not the digest of params"],
		[{ xml_sha256: undefined }, "xml_sha256 is not a SHA-256"],
		[{ compiler: 1.5 }, "compiler is not a version"],
		[{ mujoco: "" }, "mujoco is not a version"],
	];
	for (const [over, why] of cases) {
		assert.equal(bodyAssetError({ ...body, ...over }), why);
		assert.equal(isBodyAsset({ ...body, ...over }), false);
		assert.throws(() => bodyAssetRecord({ ...body, ...over } as BodyAsset, { pipeline: "evo/morphology" }), new RegExp(`^Error: the body asset: ${why.replace(/[()"]/g, "\\$&")}$`)); // biome-ignore format: one line
	}
	assert.equal(bodyAssetError(null), "not an object");
	assert.equal(isBodyAsset({ n: 1 }), false);
});

test("the training's arguments are written here; a job's last word and a body's score are read from the job", () => {
	assert.deepEqual(trainArgs("/run/train", "/run/body/body.xml"), ["--env", "PiSwimmer-v0", "--out", "/run/train", "--import", "pi_embodied_services.rl.swimmer", "--kwargs", '{"body":"/run/body/body.xml","min_dx":0.5}']); // biome-ignore format: one line
	assert.equal(trainArgs("/t", "/b.xml", 0.25).at(-1), '{"body":"/b.xml","min_dx":0.25}');
	assert.equal(trainArgs("/t", "/b.xml", 0).at(-1), '{"body":"/b.xml","min_dx":0}');
	assert.equal(jobReason("Traceback\nrl.bodies: links[0].length must be a number\n", "rl.bodies"), "links[0].length must be a number"); // biome-ignore format: one line
	assert.equal(jobReason("rl.train: first\nwarning\nrl.train: last\ntail\n", "rl.train"), "last");
	// Another job's line is not this job's word: the last line is.
	assert.equal(jobReason("rl.bodies: x\nKilled\n", "rl.train"), "Killed");
	assert.equal(jobReason("", "rl.train"), "the job failed without a reason");
	assert.equal(jobReason(`rl.train: ${"x".repeat(700)}`, "rl.train"), `${"x".repeat(600)}...`);
	const t = (evaluation: Record<string, unknown>) => ({ evaluation }) as unknown as Training;
	const e = {
		episodes: 4,
		mean_task_return: 3,
		success_rate: 0.5,
		mean_x_displacement: 1.25,
		x_displacements: [1, 1, 1, 2],
	};
	assert.equal(scoreOf(t(e)), 1.25);
	assert.deepEqual(scoredOf(t(e)), { episodes: 4, mean_x_displacement: 1.25, success_rate: 0.5, mean_task_return: 3 });
	for (const none of [{ episodes: 4 }, { ...e, mean_x_displacement: null }, { ...e, mean_x_displacement: Number.NaN }])
		assert.throws(() => scoreOf(t(none)), /^Error: the evaluation names no mean_x_displacement: the job did not evaluate on PiSwimmer-v0$/); // biome-ignore format: one line
});

/**
 * Stand-ins for the interpreter and for pi. The interpreter logs its arguments and plays the two jobs. The body job
 * refuses a first link longer than 2 (exit 4) as the real validation does, fails outright at radius 0.19, and at
 * radius 0.09 gives the account of other bytes than it was handed; it writes a model that is a function of the
 * parameters. The training job reads the model its --kwargs name, fails at
 * radius 0.05, and reports the first link's length as every episode's displacement (success: at least min_dx, 0.5
 * when not given); at radius 0.07 its account names another environment, at 0.06 it exits 0 over a train.json that
 * holds a NaN (as the job once did for a body whose simulation blew up), and at 0.04 it exits 0 having written
 * nothing. At radius 0.11 both jobs add a line to MUJOCO_LOG.TXT in their working directory, as MuJoCo does when a
 * simulation goes unstable; the line holds that directory and the PYTHONPATH. pi prints `replies/<n>.md` and
 * records how it was asked; with no such reply it fails as a provider that refused does (exit 3).
 */
function standIns(work: string) {
	const python = join(work, "python");
	writeFileSync(
		python,
		`#!/usr/bin/env node
const fs = require("node:fs"), path = require("node:path"), crypto = require("node:crypto");
const a = process.argv.slice(2);
fs.appendFileSync(${JSON.stringify(join(work, "calls"))}, JSON.stringify(a) + "\\n");
const arg = (n) => a[a.indexOf(n) + 1], all = (n) => a.flatMap((v, i) => (v === n ? [a[i + 1]] : []));
const sha = (b) => crypto.createHash("sha256").update(b).digest("hex");
const out = arg("--out");
const log = (job) => fs.appendFileSync("MUJOCO_LOG.TXT", JSON.stringify({ job, cwd: process.cwd(), path: process.env.PYTHONPATH }) + "\\n");
if (a[1] === "pi_embodied_services.rl.bodies") {
	const raw = fs.readFileSync(arg("--params")), p = JSON.parse(raw), head = p.links[0];
	if (head.radius === 0.11) log("bodies");
	if (head.length > 2) { console.error("Traceback (most recent call last):\\nrl.bodies: links[0].length must be in [0.2, 2], not " + head.length); process.exit(4); }
	if (head.radius === 0.19) { console.error("rl.bodies: No module named 'mujoco'"); process.exit(1); }
	const norm = { version: 1, family: "swimmer", links: p.links, joints: p.joints };
	const xml = '<mujoco model="pi_swimmer">' + JSON.stringify([norm.links, norm.joints]) + "</mujoco>\\n";
	fs.mkdirSync(out, { recursive: true });
	const kept = head.radius === 0.09 ? raw + " " : raw;
	fs.writeFileSync(path.join(out, "params.json"), kept); fs.writeFileSync(path.join(out, "body.xml"), xml);
	fs.writeFileSync(path.join(out, "body.json"), JSON.stringify({ format: 1, family: "swimmer", links: p.links.length, params: norm,
		source: { file: "params.json", sha256: sha(kept) }, xml: { file: "body.xml", sha256: sha(xml) }, compiler: 1, mujoco: "3.3.0",
		loaded: { bodies: p.links.length, motors: p.links.length - 1, mass: 94.2 } }));
	console.log(path.join(out, "body.json"));
} else if (a[1] === "pi_embodied_services.rl.train") {
	const kwargs = JSON.parse(arg("--kwargs")), model = fs.readFileSync(kwargs.body, "utf8");
	const head = JSON.parse(model.slice(model.indexOf(">") + 1, model.lastIndexOf("<")))[0][0];
	if (head.radius === 0.05) { console.error('{"steps": 256}\\nrl.train: the simulation diverged'); process.exit(1); }
	if (head.radius === 0.11) log("train");
	if (head.radius === 0.04) { console.log(path.join(out, "train.json")); process.exit(0); }
	if (head.radius === 0.06) {
		fs.mkdirSync(out, { recursive: true });
		fs.writeFileSync(path.join(out, "train.json"), '{"env": "PiSwimmer-v0", "curve": [{"steps": 256, "mean_return": NaN}]}');
		console.log(path.join(out, "train.json")); process.exit(0);
	}
	const n = Number(a.includes("--eval-episodes") ? arg("--eval-episodes") : 20), far = kwargs.min_dx === undefined ? 0.5 : kwargs.min_dx;
	fs.mkdirSync(out, { recursive: true });
	fs.writeFileSync(path.join(out, "policy.npz"), "policy of " + sha(model));
	const { body, ...rest } = kwargs;
	fs.writeFileSync(path.join(out, "train.json"), JSON.stringify({ env: head.radius === 0.07 ? "Swimmer-v5" : arg("--env"), kwargs: rest,
		assets: { body: { file: body, sha256: sha(model) } }, imports: all("--import"), gymnasium: "1.2.0", spaces: { obs_dim: 8, kind: "box", act_dim: 2 },
		reward_sha256: null, trainer: "ppo-numpy", config: { steps: Number(a.includes("--steps") ? arg("--steps") : 50000) }, seed: Number(a.includes("--seed") ? arg("--seed") : 0),
		curve: [{ steps: 256, episodes: 1, mean_return: 0, mean_task_return: 0 }],
		evaluation: { episodes: n, mean_task_return: 25 * head.length, min_task_return: 0, mean_length: 200, success_rate: head.length >= far ? 1 : 0,
			task_returns: Array(n).fill(25 * head.length), lengths: Array(n).fill(200), successes: Array(n).fill(head.length >= far),
			x_displacements: Array(n).fill(head.length), mean_x_displacement: head.length, ...(head.radius === 0.13 ? { unstable_episodes: 2 } : head.radius === 0.12 ? {} : { unstable_episodes: 0 }) },
		policy: { file: "policy.npz", sha256: sha("policy of " + sha(model)) } }));
	console.log(path.join(out, "train.json"));
} else { console.error("no such job: " + a[1]); process.exit(1); }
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
if (!fs.existsSync(path.join(dir, n + ".md"))) { console.log("partial"); console.error("Error: 529 the provider is overloaded\\n  at request"); process.exit(3); }
process.stdout.write(fs.readFileSync(path.join(dir, n + ".md"), "utf8"));
`,
	);
	chmodSync(pi, 0o755);
	mkdirSync(join(work, "replies"));
	mkdirSync(join(work, "home"));
	mkdirSync(join(work, "proposals"));
	// Nothing of a run belongs under the user's home: a temporary one, which must stay empty.
	const env = { ...process.env, HOME: join(work, "home"), PI_EMBODIED_DIRS_RECORDS: "", PI_EMBODIED_RL_PYTHON: "", PI_EMBODIED_PI: "" }; // biome-ignore format: one object
	const run = (...args: string[]) => spawnSync(process.execPath, [SCRIPT, ...args], { encoding: "utf8", env });
	/** The launcher started from `cwd`, with more of an environment. */
	const runFrom = (cwd: string, more: Record<string, string>, ...args: string[]) =>
		spawnSync(process.execPath, [SCRIPT, ...args], { cwd, encoding: "utf8", env: { ...env, ...more } });
	const calls = () =>
		existsSync(join(work, "calls"))
			? readFileSync(join(work, "calls"), "utf8").trim().split("\n").map((l) => JSON.parse(l) as string[])
			: []; // biome-ignore format: one chain
	return { python, pi, run, runFrom, calls };
}

function work(t: { after: (f: () => void) => void }) {
	// The real path: a job reports its working directory as the system names it.
	const d = realpathSync(mkdtempSync(join(tmpdir(), "morph-")));
	t.after(() => rmSync(d, { recursive: true, force: true }));
	return d;
}

test("morph.mjs: a folder of parameter files, rounds of them; what is refused or fails is in the account and never stored", (t) => {
	const w = work(t);
	const { python, run, calls } = standIns(w);
	const [dir, store, from] = [join(w, "run"), join(w, "store"), join(w, "proposals")];
	// In name order, three to a round: round 0 is a body, parameters out of range and text that is no JSON; round 1 a
	// better body, the first body again and one whose training fails; the seventh file is past the two rounds.
	writeFileSync(join(from, "a.json"), text(1));
	writeFileSync(join(from, "b.json"), text(3));
	writeFileSync(join(from, "c.json"), '<mujoco><include file="/etc/passwd"/></mujoco>');
	writeFileSync(join(from, "d.json"), text(1.5));
	writeFileSync(join(from, "e.json"), `${JSON.stringify(params(1), null, 2)}\n`);
	writeFileSync(join(from, "f.json"), text(1.9, {}, 0.05));
	writeFileSync(join(from, "g.json"), text(2));
	writeFileSync(join(from, "notes.txt"), "not a proposal");
	const r = run(dir, "--proposals", from, "--rounds", "2", "--samples", "3", "--keep", "2", "--steps", "512", "--seed", "4", "--eval-episodes", "6", "--set", "hidden=8", "--python", python, "--store", store); // biome-ignore format: one line
	assert.equal(r.status, 0, r.stderr);
	const morph = JSON.parse(r.stdout) as Morph;
	assert.deepEqual(morph, JSON.parse(readFileSync(join(dir, "morph.json"), "utf8")));
	assert.deepEqual(
		[morph.search, morph.env, morph.proposer, morph.rounds, morph.samples, morph.keep, morph.min_dx],
		["evo/morphology", "PiSwimmer-v0", { kind: "files", dir: from }, 2, 3, 2, 0.5],
	);
	assert.deepEqual(
		morph.candidates.map((c) => [c.round, c.index, c.source, c.status, c.score, c.error]),
		[
			[0, 0, "a.json", "trained", 1, null],
			[0, 1, "b.json", "refused", null, "links[0].length must be in [0.2, 2], not 3"],
			[0, 2, "c.json", "refused", null, "the parameters are not JSON"],
			[1, 0, "d.json", "trained", 1.5, null],
			[1, 1, "e.json", "trained", 1, null],
			[1, 2, "f.json", "failed", null, "the simulation diverged"],
		],
	);
	const [a, b, c, d, e, f] = morph.candidates;
	assert.deepEqual(morph.best, { round: 1, index: 0, sha256: d.sha256, score: 1.5 });
	// A trained body: its model's digest, the account's facts, the evaluation in four numbers, three records.
	assert.deepEqual(a.evaluation, { episodes: 6, mean_x_displacement: 1, success_rate: 1, mean_task_return: 25 });
	assert.deepEqual(a.body, { dir: "round-0/0/body", links: 3, params: params(1), mujoco: "3.3.0" });
	assert.equal(a.sha256, sha(readFileSync(join(dir, "round-0/0/body/body.xml"))));
	assert.equal(a.train, "round-0/0/train");
	assert.deepEqual(Object.keys(a.records ?? {}), ["asset", "checkpoint", "report"]);
	// The same body written otherwise (other spacing in the file) is the same model and the same asset; its second
	// training is another checkpoint (the job names its own files), with the same report.
	assert.equal(e.sha256, a.sha256);
	assert.notEqual(readFileSync(join(dir, "round-1/1/proposal.json"), "utf8"), text(1));
	assert.deepEqual([e.records?.asset, e.records?.report], [a.records?.asset, a.records?.report]);
	assert.notEqual(e.records?.checkpoint, a.records?.checkpoint);
	// Refused: nothing compiled, no directory of a job, no record. Failed: compiled, never scored, no record.
	for (const x of [b, c]) assert.deepEqual([x.sha256, x.body, x.train, x.records, x.evaluation], [null, null, null, null, null]); // biome-ignore format: one line
	assert.ok(existsSync(join(dir, "round-0/1/proposal.json")) && !existsSync(join(dir, "round-0/1/body")));
	assert.ok(!existsSync(join(dir, "round-0/2/proposal.json")), "what failed the checks here never reached a job");
	assert.deepEqual([f.status, f.score, f.train, f.records, f.evaluation], ["failed", null, null, null, null]);
	assert.equal(f.body?.dir, "round-1/2/body");
	assert.match(r.stderr, /round 0 body 0: trained, 1\.000 m forward, success rate 1\n/);
	assert.match(r.stderr, /round 0 body 1: refused: links\[0\]\.length must be in \[0\.2, 2\], not 3\n/);
	assert.match(r.stderr, /round 1 body 2: failed: the simulation diverged\n/);

	// The jobs: the body job on the proposal's own bytes; the plain training job (never the isolated one) on
	// PiSwimmer-v0, the platform's module its one import, the model's path the one kwarg.
	const jobs = calls();
	assert.deepEqual(jobs.map((j) => j[1].split(".").at(-1)), ["bodies", "train", "bodies", "bodies", "train", "bodies", "train", "bodies", "train"]); // biome-ignore format: one line
	assert.deepEqual(jobs[0], ["-m", "pi_embodied_services.rl.bodies", "--params", join(dir, "round-0/0/proposal.json"), "--out", join(dir, "round-0/0/body")]); // biome-ignore format: one line
	assert.equal(readFileSync(join(dir, "round-0/0/proposal.json"), "utf8"), text(1));
	assert.deepEqual(jobs[1], [
		"-m", "pi_embodied_services.rl.train", "--env", "PiSwimmer-v0", "--out", join(dir, "round-0/0/train"),
		"--import", "pi_embodied_services.rl.swimmer", "--kwargs", JSON.stringify({ body: join(dir, "round-0/0/body/body.xml"), min_dx: 0.5 }),
		"--steps", "512", "--seed", "4", "--eval-episodes", "6", "--hidden", "8",
	]); // biome-ignore format: one list
	assert.ok(!jobs.flat().some((v) => v.includes("isolated") || v.includes("sandbox") || v === "--reward"));

	// The records: one asset per trained body (the body proposed twice is one), a checkpoint per training, a report
	// per body, an archive per round.
	const kinds = (k: Parameters<typeof listArtifacts>[1]) => listArtifacts(store, k);
	assert.deepEqual([kinds("asset").length, kinds("checkpoint").length, kinds("eval_report").length, kinds("archive").length], [2, 3, 2, 2]); // biome-ignore format: one line
	assert.deepEqual(readdirSync(store).sort(), ["archive", "asset", "checkpoint", "eval_report"]);
	const asset = readArtifact<BodyAsset>(store, a.records?.asset as string);
	assert.ok(isBodyAsset(asset.body));
	assert.deepEqual(
		[asset.body.xml_sha256, asset.body.params_sha256, asset.parents],
		[a.sha256, digestOf(params(1)), []],
	);
	assert.deepEqual(asset.produced_by, { pipeline: "evo/morphology", params: { provider: "swimmer_params", proposer: { kind: "files", file: "a.json" } }, run: join(dir, "round-0/0/body") }); // biome-ignore format: one line
	const ck = readArtifact<Training>(store, a.records?.checkpoint as string);
	assert.deepEqual([ck.parents, ck.produced_by.pipeline, ck.body.assets?.body.sha256], [[asset.id], "exec/rl_train", a.sha256]); // biome-ignore format: one line
	const report = readArtifact<EvalReport>(store, a.records?.report as string);
	assert.deepEqual(report.parents, [asset.id]);
	assert.deepEqual(report.body.composition.assets, { body: a.sha256 });
	assert.deepEqual([report.body.composition.robot, (report.body.composition.params as any).judge, report.body.totals.rate], ["gym:PiSwimmer-v0", "env", 1]); // biome-ignore format: one line
	// The distance the successes were counted at is in the report, though the line named none.
	assert.deepEqual((report.body.composition.params as any).kwargs, { min_dx: 0.5 });
	assert.equal(report.body.episodes.length, 6);

	// The elites: per round the two best bodies so far, a body proposed twice once, and a chain of archive records.
	assert.deepEqual(morph.archive.map((x) => [x.round, x.elites]), [[0, [a.sha256]], [1, [d.sha256, a.sha256]]]); // biome-ignore format: one line
	const chain = readArchiveChain(store, morph.archive[1].record as string);
	assert.deepEqual(chain.map((x) => x.id), morph.archive.map((x) => x.record)); // biome-ignore format: one line
	const last: Archive = chain[1].body;
	assert.deepEqual(
		[last.search, last.round, last.keep, last.ranking.score],
		["evo/morphology", 1, 2, "mean_x_displacement"],
	);
	assert.deepEqual(
		last.elites.map((x) => [x.round, x.index, x.sha256, x.score, x.record]),
		[[1, 0, d.sha256, 1.5, d.records?.asset], [0, 0, a.sha256, 1, a.records?.asset]],
	); // biome-ignore format: one table
	assert.deepEqual(chain[1].parents, [chain[0].id]);
	assert.deepEqual(chain[1].produced_by, { pipeline: "mem/archive", params: { provider: "top_k", search: "evo/morphology", keep: 2 }, run: dir }); // biome-ignore format: one line
	// archive.mjs holds the chain to the search's account, as it does a reward loop's.
	const checked = spawnSync(process.execPath, [ARCHIVE, "--store", store, "--loop", join(dir, "morph.json"), "--text"], { encoding: "utf8" }); // biome-ignore format: one line
	assert.equal(checked.status, 0, checked.stderr);
	assert.match(checked.stdout, /^evo\/morphology: 2 rounds, the best 2 kept, ranked by mean_x_displacement/);
	// An elite's record is the body's asset: one that names another body is refused by the chain's reader.
	const lied = structuredClone(morph);
	lied.candidates[0].score = 9;
	writeFileSync(join(w, "lied.json"), JSON.stringify(lied));
	assert.equal(spawnSync(process.execPath, [ARCHIVE, "--store", store, "--loop", join(w, "lied.json")], { encoding: "utf8" }).status, 1); // biome-ignore format: one line

	// The gate's commands for the best body, which decide as printed: the body is kept.
	const gate = morph.gate as string[];
	assert.equal(gate.length, 2);
	assert.match(gate[0], new RegExp(`gate\\.mjs propose --kind morphology --candidate ${d.records?.asset} --gate train_success --episodes 6 --threshold 0\\.8 --store ${store}$`)); // biome-ignore format: one line
	assert.match(
		gate[1],
		new RegExp(`gate\\.mjs decide '<revision>' --evidence ${d.records?.report} --store ${store}$`),
	);
	assert.ok(r.stderr.includes(`put the best body to the gate:\n  ${gate[0]}\n  ${gate[1]}\n`));
	const proposed = spawnSync("sh", ["-c", gate[0]], { encoding: "utf8" });
	assert.equal(proposed.status, 0, proposed.stderr);
	const decided = spawnSync("sh", ["-c", gate[1].replace("<revision>", JSON.parse(proposed.stdout).id)], { encoding: "utf8" }); // biome-ignore format: one line
	assert.equal(decided.status, 0, decided.stderr);
	const revision = JSON.parse(decided.stdout);
	assert.deepEqual([revision.kind, revision.candidate, revision.decision, revision.evidence], ["morphology", d.records?.asset, "accepted", [d.records?.report]]); // biome-ignore format: one line
	assert.equal(
		revision.reason,
		"without a suite (train_success): candidate 100.0%, at least the threshold 80.0%; judged by the environment's own success flag (env): it shows a trained policy moved the body forward by at least 0.5 m, not that it is a good body",
	);
	assert.deepEqual(readdirSync(join(w, "home")), []);
	// --text: a line per body and the best.
	const again = run(
		join(w, "text"),
		"--proposals",
		from,
		"--rounds",
		"1",
		"--samples",
		"2",
		"--python",
		python,
		"--text",
	);
	assert.equal(again.status, 0, again.stderr);
	assert.equal(again.stdout, "round 0 body 0: trained, 1.000 m\nround 0 body 1: refused (links[0].length must be in [0.2, 2], not 3)\nbest: round 0 body 0, 1.000 m forward (the mean over the evaluation)\n"); // biome-ignore format: one line
	assert.equal(again.stdout.trimEnd(), morphText(JSON.parse(readFileSync(join(w, "text/morph.json"), "utf8"))));
});

test("morph.mjs: without a store nothing is recorded; --min-dx is the environment's threshold and the account's", (t) => {
	const w = work(t);
	const { python, run, calls } = standIns(w);
	const from = join(w, "proposals");
	writeFileSync(join(from, "a.json"), text(1));
	writeFileSync(join(from, "b.json"), text(0.4));
	const r = run(join(w, "run"), "--proposals", from, "--min-dx", "0.75", "--python", python);
	assert.equal(r.status, 0, r.stderr);
	const morph = JSON.parse(r.stdout) as Morph;
	// The folder ran out in the first of the three default rounds: the search ends there.
	assert.deepEqual([morph.rounds, morph.samples, morph.keep, morph.min_dx, morph.gate], [3, 4, 3, 0.75, null]);
	assert.deepEqual(morph.candidates.map((c) => [c.status, c.score, c.evaluation?.success_rate, c.records]), [["trained", 1, 1, null], ["trained", 0.4, 0, null]]); // biome-ignore format: one line
	// The elites are kept in the account either way; without a store they name no record.
	assert.deepEqual(morph.archive, [
		{ round: 0, elites: [morph.candidates[0].sha256, morph.candidates[1].sha256], record: null },
	]);
	assert.equal(JSON.parse(calls()[1][calls()[1].indexOf("--kwargs") + 1]).min_dx, 0.75);
	assert.ok(!r.stderr.includes("gate"));
	assert.deepEqual(readdirSync(w).sort(), ["calls", "home", "pi", "proposals", "python", "replies", "run"]);
	assert.deepEqual(readdirSync(join(w, "home")), []);
});

test("morph.mjs: a model proposes through pi without tools, and the next round's prompt carries the elites", (t) => {
	const w = work(t);
	const { python, pi, run } = standIns(w);
	const replies = join(w, "replies");
	writeFileSync(join(replies, "0.md"), fenced(1));
	writeFileSync(join(replies, "1.md"), "I would make it longer, with a stronger tail.\n");
	writeFileSync(join(replies, "2.md"), fenced(1.5));
	writeFileSync(join(replies, "3.md"), `${fenced(1)}\nOn reflection:\n${fenced(2.5)}`);
	const [dir, store] = [join(w, "run"), join(w, "store")];
	const r = run(dir, "--model", "stub/model", "--thinking", "low", "--rounds", "2", "--samples", "2", "--python", python, "--pi", pi, "--store", store); // biome-ignore format: one line
	assert.equal(r.status, 0, r.stderr);
	const morph = JSON.parse(r.stdout) as Morph;
	assert.deepEqual(morph.proposer, { kind: "model", model: "stub/model" });
	assert.deepEqual(
		morph.candidates.map((c) => [c.round, c.index, c.source, c.status, c.score, c.error]),
		[
			[0, 0, null, "trained", 1, null],
			[0, 1, null, "refused", null, "the reply holds no fenced JSON block with the body's parameters"],
			[1, 0, null, "trained", 1.5, null],
			[1, 1, null, "refused", null, "links[0].length must be in [0.2, 2], not 2.5"],
		],
	);
	// pi is asked in print mode with nothing but the two prompts: no tools, extensions, skills or context files.
	const asked = [0, 1, 2, 3].map((n) => JSON.parse(readFileSync(join(replies, `asked${n}.json`), "utf8")) as string[]);
	for (const a of asked)
		assert.deepEqual(a.slice(0, -1), ["-p", "--no-session", "--no-tools", "--no-extensions", "--no-skills", "--no-context-files", "--model", "stub/model", "--system-prompt", SYSTEM_PROMPT, "--thinking", "low"]); // biome-ignore format: one line
	assert.deepEqual([asked[0].at(-1), asked[1].at(-1)], ["Propose a body.", "Propose a body."]);
	// Round 1: the elite of round 0 with its parameters and score, and why the other proposal was refused.
	const next = roundPrompt(1, [{ params: params(1), score: 1 }], [{ error: "the reply holds no fenced JSON block with the body's parameters" }]); // biome-ignore format: one line
	assert.ok(next.includes("Body 1 (1.000 m):") && next.includes(JSON.stringify(params(1))));
	assert.deepEqual([asked[2].at(-1), asked[3].at(-1)], [next, next]);
	assert.equal(readFileSync(join(dir, "round-1/0/prompt.md"), "utf8"), `${next}\n`);
	assert.equal(
		readFileSync(join(dir, "round-0/1/reply.md"), "utf8"),
		"I would make it longer, with a stronger tail.\n",
	);
	// What reached the body job is the reply's last block alone.
	assert.equal(readFileSync(join(dir, "round-1/1/proposal.json"), "utf8"), text(2.5));
	const asset = readArtifact<BodyAsset>(store, morph.candidates[0].records?.asset as string);
	assert.deepEqual(asset.produced_by.params, {
		provider: "swimmer_params",
		proposer: { kind: "model", model: "stub/model" },
	});
	assert.deepEqual(readdirSync(join(w, "home")), []);
	// A proposer that does not answer stops the search.
	const silent = run(join(w, "silent"), "--model", "stub/model", "--python", python, "--pi", join(w, "no-such-pi"));
	assert.equal(silent.status, 1);
	assert.match(silent.stderr, /^morph: .*no-such-pi/);
});

test("morph.mjs: usage errors name what is wrong; a job that cannot run or is not the body's stops the search; no trained body is exit 1", (t) => {
	const w = work(t);
	const { python, run, calls } = standIns(w);
	const from = join(w, "proposals");
	writeFileSync(join(from, "a.json"), text(1));
	const refused = (args: string[], why: RegExp) => {
		const r = run(...args);
		assert.deepEqual([r.status, r.stdout], [1, ""], args.join(" "));
		assert.match(r.stderr, why, args.join(" "));
	};
	const base = [join(w, "u"), "--proposals", from, "--python", python];
	refused([], /^morph: usage: morph\.mjs <dir>/);
	refused([join(w, "u")], /^morph: name one proposer: --model <provider\/id> or --proposals <dir>\n$/);
	refused([...base, "--model", "stub/model"], /^morph: name one proposer/);
	refused([...base, "--thinking", "low"], /^morph: --thinking is the model's: it needs --model\n$/);
	refused([...base, "--rounds", "0"], /^morph: --rounds must be a whole number >= 1, not 0\n$/);
	refused([...base, "--samples", "two"], /^morph: --samples must be a whole number >= 1, not two\n$/);
	refused([...base, "--keep", "9"], /^morph: --keep must be a whole number from 1 to 8, not 9\n$/);
	refused([...base, "--steps", "0"], /^morph: --steps must be a whole number >= 1, not 0\n$/);
	refused([...base, "--eval-episodes", "0"], /^morph: --eval-episodes must be a whole number >= 1, not 0\n$/);
	for (const far of ["far", "101", "-101", "NaN", "", "1e999"])
		refused([...base, `--min-dx=${far}`], /^morph: --min-dx must be a distance in \[-100, 100\] metres, not /);
	refused([...base, "--set", "hidden"], /^morph: --set hidden: expected <name>=<value>\n$/);
	refused([join(w, "u"), "--proposals", join(w, "none")], /^morph: --proposals .* is not a directory\n$/);
	refused([join(w, "u"), "--proposals", join(w, "home")], /^morph: --proposals .* holds no \.json parameter file\n$/);
	// Nothing ran and nothing was written for any of them.
	assert.deepEqual([calls(), existsSync(join(w, "u"))], [[], false]);

	// A search never overwrites another's account.
	assert.equal(run(...base).status, 0);
	refused(base, /^morph: .*morph\.json already exists: a search never overwrites another's\n$/);

	// The body job failing for a reason that is not the proposal's stops the search: no later one would run.
	writeFileSync(join(from, "a.json"), text(1, {}, 0.19));
	writeFileSync(join(from, "b.json"), text(1));
	refused(
		[join(w, "host"), "--proposals", from, "--python", python],
		/^morph: the body job exited 1: No module named 'mujoco'\n$/,
	);
	assert.ok(!existsSync(join(w, "host/round-0/1")));
	refused([join(w, "nopy"), "--proposals", from, "--python", join(w, "no-such-python")], /^morph: .*no-such-python/);
	// A body job whose account is of other bytes than the proposal's is no account of this proposal.
	writeFileSync(join(from, "a.json"), text(1, {}, 0.09));
	refused(
		[join(w, "liar"), "--proposals", from, "--python", python],
		/^morph: .*body\.json is the account of other parameters than .*proposal\.json\n$/,
	);
	// A training whose own account is not of the body beside it is no training of the body: nothing is scored or stored.
	writeFileSync(join(from, "a.json"), text(1, {}, 0.07));
	const store = join(w, "store");
	refused(
		[join(w, "tie"), "--proposals", from, "--python", python, "--store", store],
		/^morph: .*train\.json is not a training of the body beside it: the job ran on Swimmer-v5: a body is trained in PiSwimmer-v0\n$/,
	);
	assert.ok(!existsSync(store) && !existsSync(join(w, "tie/morph.json")));

	// Every proposal refused or failed: the account is written and printed, and the exit says no body was trained.
	writeFileSync(join(from, "a.json"), text(3));
	writeFileSync(join(from, "b.json"), text(1, {}, 0.05));
	const none = run(join(w, "none"), "--proposals", from, "--python", python, "--store", store, "--text");
	assert.equal(none.status, 1);
	assert.equal(none.stdout, "round 0 body 0: refused (links[0].length must be in [0.2, 2], not 3)\nround 0 body 1: failed (the simulation diverged)\nno body was trained\n"); // biome-ignore format: one line
	const account = JSON.parse(readFileSync(join(w, "none/morph.json"), "utf8")) as Morph;
	assert.deepEqual([account.best, account.gate, account.archive.map((a) => a.elites)], [null, null, [[]]]);
	// The round's archive is a record with no elite; no body, checkpoint or report was stored.
	assert.deepEqual(readdirSync(store), ["archive"]);
	assert.deepEqual(readdirSync(join(w, "home")), []);
});

test("morph.mjs: a training that exits 0 over an account that cannot be read is that body's failure, and the search goes on", (t) => {
	const w = work(t);
	const { python, run, calls } = standIns(w);
	const [dir, store, from] = [join(w, "run"), join(w, "store"), join(w, "proposals")];
	// A train.json that holds a NaN, a body that trains, a job that wrote no train.json, and a body in the next round.
	writeFileSync(join(from, "a.json"), text(1.9, {}, 0.06));
	writeFileSync(join(from, "b.json"), text(1));
	writeFileSync(join(from, "c.json"), text(1.8, {}, 0.04));
	writeFileSync(join(from, "d.json"), text(1.2));
	// A policy that drove its body unstable in two evaluation episodes (its 5 m is no measurement), and an account of
	// a job that does not count them.
	writeFileSync(join(from, "e.json"), text(1.9, {}, 0.13));
	writeFileSync(join(from, "f.json"), text(0.5, {}, 0.12));
	const r = run(dir, "--proposals", from, "--rounds", "2", "--samples", "3", "--keep", "2", "--python", python, "--store", store); // biome-ignore format: one line
	assert.equal(r.status, 0, r.stderr);
	const morph = JSON.parse(r.stdout) as Morph;
	assert.deepEqual(morph.candidates.map((c) => [c.round, c.index, c.status, c.score]), [[0, 0, "failed", null], [0, 1, "trained", 1], [0, 2, "failed", null], [1, 0, "trained", 1.2], [1, 1, "failed", null], [1, 2, "trained", 0.5]]); // biome-ignore format: one line
	const blown = morph.candidates[4];
	assert.equal(
		blown.error,
		"the trained policy drove the body unstable in 2 of 20 evaluation episodes: it has no score",
	);
	assert.deepEqual([blown.evaluation, blown.train, blown.records], [null, null, null]);
	const [nan, , none] = morph.candidates;
	// The reason names the file inside the run and what the reader said of it; the parser's own words are not pinned.
	assert.match(nan.error ?? "", /^the training's account cannot be read: round-0\/0\/train\/train\.json: \S/);
	assert.ok((nan.error as string).length < 700 && !nan.error?.includes(w));
	assert.equal(none.error, "the training's account cannot be read: round-0/2/train/train.json: no such file (the training job writes it last)"); // biome-ignore format: one line
	// Compiled, never scored, never stored, never an elite; the bodies around them are.
	for (const c of [nan, none]) assert.deepEqual([c.evaluation, c.train, c.records, c.sha256 === null, c.body === null], [null, null, null, false, false]); // biome-ignore format: one line
	assert.deepEqual(morph.best, { round: 1, index: 0, sha256: morph.candidates[3].sha256, score: 1.2 });
	assert.deepEqual(morph.archive.map((a) => a.elites), [[morph.candidates[1].sha256], [morph.candidates[3].sha256, morph.candidates[1].sha256]]); // biome-ignore format: one line
	assert.deepEqual([listArtifacts(store, "asset").length, listArtifacts(store, "checkpoint").length, listArtifacts(store, "eval_report").length], [3, 3, 3]); // biome-ignore format: one line
	assert.match(
		r.stderr,
		/round 0 body 0: failed: the training's account cannot be read: round-0\/0\/train\/train\.json: /,
	);
	// Every body after a failed one was still compiled and trained.
	assert.deepEqual(calls().map((j) => j[1].split(".").at(-1)), Array(6).fill(["bodies", "train"]).flat()); // biome-ignore format: one line
	assert.deepEqual(JSON.parse(readFileSync(join(dir, "morph.json"), "utf8")), morph);
	// The next round's prompt would tell a model of them: the failures are in what a prompt is made of.
	assert.equal(morph.candidates.filter((c) => c.status === "failed" && c.error).length, 3);
});

test("morph.mjs: the jobs run in their proposal's directory, so MuJoCo's log is not left where the search was started", (t) => {
	const w = work(t);
	const { python, runFrom, calls } = standIns(w);
	const [from, launch] = [join(w, "proposals"), join(w, "launch")];
	mkdirSync(launch);
	writeFileSync(join(from, "a.json"), text(1, {}, 0.11));
	writeFileSync(join(from, "b.json"), text(1.5, {}, 0.11));
	// Everything the line names is relative to the directory it was typed in: the interpreter, the run's directory,
	// the proposals, the store and an import path of the operator's.
	const r = runFrom(launch, { PYTHONPATH: "lib:/abs/lib" }, "../run", "--proposals", relative(launch, from), "--samples", "1", "--rounds", "2", "--python", relative(launch, python), "--store", "../store"); // biome-ignore format: one line
	assert.equal(r.status, 0, r.stderr);
	const morph = JSON.parse(r.stdout) as Morph;
	assert.deepEqual(morph.candidates.map((c) => [c.status, c.score]), [["trained", 1], ["trained", 1.5]]); // biome-ignore format: one line
	assert.deepEqual(readdirSync(launch), [], "nothing is written where the search was started");
	assert.deepEqual(readdirSync(w).sort(), ["calls", "home", "launch", "pi", "proposals", "python", "replies", "run", "store"]); // biome-ignore format: one line
	for (const r of [0, 1]) {
		const here = join(w, "run", `round-${r}`, "0");
		assert.deepEqual(readdirSync(here).sort(), ["MUJOCO_LOG.TXT", "body", "proposal.json", "train"]);
		const lines = readFileSync(join(here, "MUJOCO_LOG.TXT"), "utf8").trim().split("\n").map((l) => JSON.parse(l)); // biome-ignore format: one chain
		assert.deepEqual(lines.map((l) => [l.job, l.cwd]), [["bodies", here], ["train", here]]); // biome-ignore format: one line
		for (const l of lines) {
			// The services first, then the operator's entries, the relative one read against where the line was typed.
			const path = l.path.split(":");
			assert.deepEqual(path.slice(1), [join(launch, "lib"), "/abs/lib"]);
			assert.ok(existsSync(join(path[0], "pi_embodied_services", "rl", "bodies.py")), path[0]);
		}
	}
	// What the jobs were handed is absolute, so it is the same files from their own directory.
	const here = join(w, "run/round-0/0");
	const [body, train] = calls();
	assert.deepEqual([body[3], body[5]], [join(here, "proposal.json"), join(here, "body")]);
	assert.equal(train[train.indexOf("--out") + 1], join(here, "train"));
	assert.equal(JSON.parse(train[train.indexOf("--kwargs") + 1]).body, join(here, "body/body.xml"));
	assert.deepEqual(readdirSync(join(w, "home")), []);
});

for (const keep of [1, 2])
	test(`morph.mjs: the next round's prompt carries at most --keep ${keep} of the bodies trained so far`, (t) => {
		const w = work(t);
		const { python, pi, run } = standIns(w);
		const replies = join(w, "replies");
		// Three bodies trained in round 0, more than are kept; round 1 adds a fourth that is the best of all.
		const lengths = [1.2, 1.7, 0.9, 1.9, 1.1, 1.3];
		for (const [n, length] of lengths.entries()) writeFileSync(join(replies, `${n}.md`), fenced(length));
		const dir = join(w, "run");
		const r = run(dir, "--model", "stub/model", "--rounds", "3", "--samples", "2", "--keep", String(keep), "--python", python, "--pi", pi); // biome-ignore format: one line
		assert.equal(r.status, 0, r.stderr);
		const morph = JSON.parse(r.stdout) as Morph;
		assert.deepEqual(morph.candidates.map((c) => [c.status, c.score]), lengths.map((l) => ["trained", l])); // biome-ignore format: one line
		const asked = lengths.map((_, n) => (JSON.parse(readFileSync(join(replies, `asked${n}.json`), "utf8")) as string[]).at(-1) as string); // biome-ignore format: one line
		const shown = (prompt: string) =>
			[...prompt.matchAll(/^Body \d+ \((\d\.\d{3}) m\):$/gm)].map((m) => Number(m[1]));
		// Round 0 shows none; round 1 the best of round 0's two; round 2 the best of the four so far. Never more than keep.
		const best = (upTo: number) => lengths.slice(0, upTo).sort((a, b) => b - a).slice(0, keep); // biome-ignore format: one chain
		assert.deepEqual(asked.map(shown), [[], [], best(2), best(2), best(4), best(4)]);
		assert.deepEqual(best(4), keep === 1 ? [1.9] : [1.9, 1.7]);
		for (const [n, prompt] of asked.entries()) {
			assert.ok(shown(prompt).length <= keep, `prompt ${n} shows ${shown(prompt).length} bodies`);
			assert.equal((prompt.match(/```json/g) ?? []).length, shown(prompt).length);
		}
		// The whole prompt is the one made of those elites and nothing else.
		assert.equal(asked[4], roundPrompt(2, best(4).map((l) => ({ params: params(l), score: l })), [])); // biome-ignore format: one line
		assert.ok(asked[4].startsWith(keep === 1 ? "The best body so far" : "The 2 best bodies so far"));
		assert.deepEqual(morph.archive.map((a) => a.elites.length), [keep, keep, keep]); // biome-ignore format: one line
	});

test("morph.mjs: a proposer that runs and exits non-zero stops the search, with what it said last", (t) => {
	const w = work(t);
	const { python, pi, run, calls } = standIns(w);
	const replies = join(w, "replies");
	writeFileSync(join(replies, "0.md"), fenced(1));
	// The second request has no reply: pi exits 3, having printed something and said why on stderr.
	const dir = join(w, "run");
	const r = run(dir, "--model", "stub/model", "--rounds", "2", "--samples", "2", "--python", python, "--pi", pi);
	assert.deepEqual([r.status, r.stdout], [1, ""]);
	assert.ok(r.stderr.endsWith("morph: the proposer exited 3: Error: 529 the provider is overloaded\n  at request\n"), r.stderr); // biome-ignore format: one line
	// It was asked twice and no more; what it printed before failing was taken for no proposal and kept nowhere.
	assert.deepEqual(readdirSync(replies).sort(), ["0.md", "asked0.json", "asked1.json"]);
	assert.deepEqual(readdirSync(join(dir, "round-0/1")), ["prompt.md"]);
	assert.deepEqual(calls().map((j) => j[1].split(".").at(-1)), ["bodies", "train"]); // biome-ignore format: one line
	// The account is as the last finished body left it: that body, no archive of the round, no gate.
	const morph = JSON.parse(readFileSync(join(dir, "morph.json"), "utf8")) as Morph;
	assert.deepEqual(morph.candidates.map((c) => [c.round, c.index, c.status]), [[0, 0, "trained"]]); // biome-ignore format: one line
	assert.deepEqual([morph.archive, morph.gate], [[], null]);
});

test("morph.mjs: a folder that ends on a round's boundary leaves no archive of the rounds that proposed nothing", (t) => {
	const w = work(t);
	const { python, run, calls } = standIns(w);
	const [dir, store, from] = [join(w, "run"), join(w, "store"), join(w, "proposals")];
	// Four files, two to a round, five rounds asked for: rounds 0 and 1 are full and round 2 has nothing to propose.
	for (const [n, length] of [1, 1.4, 1.2, 1.6].entries()) writeFileSync(join(from, `${n}.json`), text(length));
	const r = run(dir, "--proposals", from, "--rounds", "5", "--samples", "2", "--keep", "2", "--python", python, "--store", store); // biome-ignore format: one line
	assert.equal(r.status, 0, r.stderr);
	const morph = JSON.parse(r.stdout) as Morph;
	assert.deepEqual(morph.candidates.map((c) => [c.round, c.index]), [[0, 0], [0, 1], [1, 0], [1, 1]]); // biome-ignore format: one line
	assert.deepEqual(
		morph.archive.map((a) => a.round),
		[0, 1],
	);
	// One archive record per round that proposed, the last one the chain's head; no directory of an empty round.
	const archives = listArtifacts(store, "archive");
	assert.equal(archives.length, 2);
	const chain = readArchiveChain(store, morph.archive[1].record as string);
	assert.deepEqual(chain.map((x) => [x.id, x.body.round]), [[morph.archive[0].record, 0], [morph.archive[1].record, 1]]); // biome-ignore format: one line
	assert.deepEqual(readdirSync(dir).sort(), ["morph.json", "round-0", "round-1"]);
	assert.equal(calls().length, 8);
	// The chain is the one archive.mjs holds to the search's account.
	const checked = spawnSync(process.execPath, [ARCHIVE, "--store", store, "--loop", join(dir, "morph.json"), "--text"], { encoding: "utf8" }); // biome-ignore format: one line
	assert.equal(checked.status, 0, checked.stderr);
	assert.match(checked.stdout, /^evo\/morphology: 2 rounds, /);
});
