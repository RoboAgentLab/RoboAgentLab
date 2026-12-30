/**
 * `infra/gen_scene`: a proposer (a planner model, or a folder of spec files standing in for one) writes a scene as one
 * JSON spec of primitive bodies; the scene job (`python -m pi_embodied_services.scenes.gen`) validates it, compiles it
 * to MJCF and audits it in MuJoCo (Text2MuJoCo's order: the spec first, the model from it, then the checks that decide
 * whether the scene is kept). This module holds the prompt, the reply's parsing, the checks made before an interpreter
 * starts, the reader of the job's directory and the `scene` record a passing scene becomes.
 *
 * The spec is the only thing of a proposer's that reaches the simulator. The services' `scenes/spec.py` states the
 * format and is the authority on it; `scenes/compile.py` writes every element of the model itself. What is checked
 * here (`specError`) is the little that needs no interpreter: the size, that it is a JSON object of this format with a
 * name and a list of bodies, and that `assets` is a list of objects. An articulated asset (`infra/gen_asset`) is in the
 * spec whole; `inlineAssets` puts one there that a proposal names by a file or a record instead, so the text the job
 * compiles, and the record that keeps it, need nothing else to be read. A spec of version 2 may also name assets with
 * mesh files, by the SHA-256 the services' asset store (`scenes/asset_store.py`) keeps each under: those stay names, and
 * the account and the record list every file the scene was made of.
 *
 * One spec of version 2 with a `variants` block is a template of many scenes: `scenes/variants.py` draws them by a seed
 * and writes each as a spec of its own, and `readVariants` reads what it wrote. Each then goes the way of any proposal.
 */

import { spawnSync } from "node:child_process";
import { createHash } from "node:crypto";
import { existsSync, readFileSync } from "node:fs";
import { join } from "node:path";
import { isArticulatedAsset } from "./asset.ts";
import type { SceneRecording } from "./real2sim.ts";
import { type Artifact, makeArtifact } from "./records.ts";

/** The spec format (`version`), the longest spec taken and the most bodies in one: the services' numbers. */
export const FORMAT = 1;
/** The version with mesh assets, places, a robot and cameras. A scene of it may have no body of its own. */
export const WIDE = 2;
export const SPEC_BYTES = 256 << 10;
export const MAX_BODIES = 64;
/** The most assets in one scene, and in one of version 2, and the longest file one is read from: the services' numbers. */
export const MAX_ASSETS = 8;
export const MAX_WIDE_ASSETS = 64;
export const ASSET_BYTES = 64 << 10;
/** The most scenes drawn from one template, and the largest seed: the services' numbers. */
export const MAX_VARIANTS = 10_000;
export const MAX_SEED = 2 ** 53 - 1;
/** The gymnasium environment that loads a compiled scene, and the module whose import registers it. */
export const ENV_ID = "PiScene-v0";
export const ENV_MODULE = "pi_embodied_services.scenes.env";
/**
 * The shortest settling time an audit takes, in seconds: one timestep of a compiled scene (`TIMESTEP` in the services'
 * `scenes/compile.py`), so every audit steps the scene at least once. The audit refuses a shorter one by the same number.
 */
export const MIN_SETTLE_S = 0.002;
export const MAX_SETTLE_S = 60;
/** The scene job's exit status for a spec its validation refused. */
export const EXIT_REFUSED = 4;

const NAME = /^[a-z][a-z0-9_]{0,31}$/;
const SHA = /^[0-9a-f]{64}$/;
const isObject = (v: unknown): v is Record<string, unknown> => !!v && typeof v === "object" && !Array.isArray(v);
const isNumber = (v: unknown): v is number => typeof v === "number" && Number.isFinite(v);
const sha256 = (b: Buffer | string) => createHash("sha256").update(b).digest("hex");

/** The bounds of a geom's numbers and of the free text, as a prompt states them (the services' `scenes/spec.py`). */
export const LIMITS =
	"Limits: every size, radius and length is from 0.002 to 10 (nothing is thinner than 2 mm); mass is from 0.0001 to 10000, density from 1 to 30000 and friction from 0 to 10; a geom gives a mass or a density, not both; the numbers of rgba are from 0 to 1; a quat has length 1. No name is world or starts with pi_. description is at most 400 letters, digits, spaces and . , ; : ( ) + = % _ - (no quotes, apostrophes or slashes).";

export const SYSTEM_PROMPT = [
	"You design scenes for a physics simulator (MuJoCo) out of primitive shapes.",
	"Reply with one fenced ```json block holding one scene spec, and nothing the spec does not need:",
	'{"version": 1, "name": "<lower_case_name>", "description": "<plain words>", "world": {"size": [x, y, z]}, "ground": {"friction": 1.0}, "bodies": [<body>, ...]}',
	'A body is {"name": "<lower_case_name>", "pos": [x, y, z], "quat": [w, x, y, z], "fixed": false, "geoms": [<geom>, ...]}; quat and fixed may be left out (no rotation, free to move).',
	'A geom is one of {"type": "box", "size": [x, y, z]}, {"type": "sphere", "radius": r}, {"type": "cylinder", "radius": r, "length": l}, {"type": "capsule", "radius": r, "length": l}, with optional "pos" and "quat" in the body\'s frame, "mass" (kg) or "density" (kg/m^3), "friction" and "rgba".',
	"Lengths are metres and whole dimensions (a box's size is its edge lengths, not half of them); a cylinder and a capsule lie along their own z axis.",
	"The world is a box of the given size centred on the origin in x and y, standing on the ground plane z = 0: every geom must lie inside it, so an object resting on the ground has its centre half its height above z = 0.",
	`Names are lower-case letters, digits and underscores, start with a letter and are unique; there are at most ${MAX_BODIES} bodies of at most 8 geoms each. No meshes, textures, joints or files: any other key is refused.`,
	LIMITS,
	"Each edge of the world is from 0.1 to 20.",
	"The scene is kept only when it loads, no two bodies overlap at the start by more than a millimetre, and nothing leaves the world while it settles.",
].join("\n");

/** The prompt of one proposal: what the scene is for, and the scenes already kept in this run. */
export function scenePrompt(task: string, kept: string[]): string {
	const parts = [`Scene: ${task.trim()}`];
	if (kept.length) parts.push("", "Scenes already kept (propose a different one):", ...kept.map((t) => `- ${t}`));
	parts.push("", "Write the scene spec.");
	return parts.join("\n");
}

/** The spec's text in a reply: its last fenced JSON block, or the whole reply when that is one JSON object. */
export function extractSpec(reply: string): { text: string } | { error: string } {
	const blocks = [...reply.matchAll(/```[ \t]*([A-Za-z]*)[ \t]*\r?\n([\s\S]*?)```/g)].map((m) => ({
		lang: m[1].toLowerCase(),
		body: m[2],
	}));
	const json = blocks.filter((b) => b.lang === "json").at(-1);
	if (json) return { text: `${json.body.trim()}\n` };
	const whole = reply.trim();
	if (whole.startsWith("{") && whole.endsWith("}")) return { text: `${whole}\n` };
	return { error: "the reply holds no fenced JSON block with the scene spec" };
}

/**
 * What is wrong with a spec's text that can be told without the services, or undefined. The scene job's validation is
 * the authority and runs on every spec that passes this: a spec is never kept on this check alone. A `template` is a
 * spec with a `variants` block, which any other must not have.
 */
export function specError(text: string | Buffer, template = false): string | undefined {
	const bytes = Buffer.byteLength(text);
	if (bytes > SPEC_BYTES) return `the spec is ${bytes} bytes; at most ${SPEC_BYTES} are taken`;
	let v: unknown;
	try {
		v = JSON.parse(typeof text === "string" ? text : new TextDecoder("utf-8", { fatal: true }).decode(text));
	} catch {
		return "the spec is not JSON";
	}
	if (!isObject(v)) return "the spec must be an object";
	const wide = v.version === WIDE;
	if (v.version !== FORMAT && !wide) return `version must be ${FORMAT}, or ${WIDE} for the wider format`;
	if (template && !wide) return `a template of variants is of version ${WIDE}`;
	if (template && !isObject(v.variants)) return "the template has no variants block";
	if (!template && "variants" in v) return "the spec is a template of variants: draw its scenes with --variants";
	if (typeof v.name !== "string" || !NAME.test(v.name))
		return "name must be a name of lower-case letters, digits and underscores that starts with a letter, at most 32 long";
	const least = wide ? 0 : 1;
	if (!Array.isArray(v.bodies) || v.bodies.length < least || v.bodies.length > MAX_BODIES)
		return `bodies must be a list of ${least} to ${MAX_BODIES} bodies`;
	const bad = v.bodies.findIndex((b) => !isObject(b));
	if (bad >= 0) return `bodies[${bad}] must be an object`;
	const assets = v.assets ?? [];
	const most = wide ? MAX_WIDE_ASSETS : MAX_ASSETS;
	if (v.assets === null || !Array.isArray(assets) || assets.length > most)
		return `assets must be a list of at most ${most} assets`;
	const odd = assets.findIndex((a) => !isObject(a));
	if (odd >= 0) return `assets[${odd}] must be an object`;
	return undefined;
}

/**
 * A file's bytes as text, in the one way the services read them: UTF-8 or an error, and a byte order mark is kept, so
 * that `JSON.parse` refuses it as they do. (`Buffer.toString` would put a replacement character for a bad byte.)
 */
const decode = (b: Buffer | string) =>
	typeof b === "string" ? b : new TextDecoder("utf-8", { fatal: true, ignoreBOM: true }).decode(b);

/** An asset a proposal named instead of holding, by the name it is placed under: a file, or a record of the store. */
export type PlacedAsset = { name: unknown; file: string } | { name: unknown; record: string };

/** Whether a JSON text gives an object the same key twice: a reader keeps the last, so it has fewer keys than the text. */
function repeatsAKey(text: string, value: unknown): boolean {
	const keys = (v: unknown): number =>
		Array.isArray(v)
			? v.reduce((n: number, x) => n + keys(x), 0)
			: isObject(v)
				? Object.values(v).reduce((n: number, x) => n + keys(x), Object.keys(v).length)
				: 0;
	// Every string of the text, and whether a colon follows it: then it is a key.
	const written = [...text.matchAll(/"(?:[^"\\]|\\.)*"(\s*:)?/g)].filter((m) => m[1] !== undefined).length;
	return written !== keys(value);
}

/**
 * A spec with every asset it names by `file` or `record` put in whole, as its `spec`. One that names none is returned
 * as it came, byte for byte, whatever else is wrong with it: refusing that is the scene job's. `file` reads a file of
 * the operator's folder (absent for a model, whose reply may not name one) and `record` a record of the store (absent
 * without a store); what either throws is the refusal, and so is anything else that cannot be read or written again
 * here: this never throws. The services' validation of the result is still to come: nothing here says an asset is a
 * good one.
 */
export function inlineAssets(
	given: string | Buffer,
	from: { file?: (path: string) => string | Buffer; record?: (id: string) => { kind: string; body: unknown } },
): { text: string | Buffer; placed: PlacedAsset[] } | { error: string } {
	try {
		return inlined(given, from);
	} catch (e) {
		return { error: `the spec's assets cannot be put in: ${e instanceof Error ? e.message : e}` };
	}
}

function inlined(...[given, from]: Parameters<typeof inlineAssets>): ReturnType<typeof inlineAssets> {
	const marked = decode(given);
	// `specError` takes a byte order mark and the services refuse it. With nothing to put in that is left to the job;
	// written again, the spec would lose the mark, so it is refused here.
	const text = marked.replace(/^\uFEFF/, "");
	const spec = JSON.parse(text) as { assets?: Record<string, unknown>[] };
	if (!(spec.assets ?? []).some((a) => "file" in a || "record" in a)) return { text: given, placed: [] };
	if (text !== marked) return { error: "the spec starts with a byte order mark: write it as UTF-8 without one" };
	const placed: PlacedAsset[] = [];
	for (const [i, a] of (spec.assets ?? []).entries()) {
		const at = `assets[${i}]`;
		const named = ["spec", "file", "record"].filter((k) => k in a);
		if (named.length > 1) return { error: `${at} gives ${named.join(" and ")}: one of them` };
		if (named[0] === undefined || named[0] === "spec") continue;
		const [key, ref] = [named[0], a[named[0]]];
		if (typeof ref !== "string") return { error: `${at}.${key} must be a string` };
		try {
			if (key === "file") {
				if (!from.file) return { error: `${at}.file: a model's scene names no file; it holds the asset's spec` };
				if (!/^[\w-][\w.-]*(\/[\w-][\w.-]*)*\.json$/.test(ref))
					return { error: `${at}.file must be the path of a .json file below the proposals' folder` };
				const body = decode(from.file(ref));
				if (Buffer.byteLength(body) > ASSET_BYTES)
					return {
						error: `${at}.file ${ref} is ${Buffer.byteLength(body)} bytes; at most ${ASSET_BYTES} are taken`,
					};
				a.spec = JSON.parse(body);
				if (repeatsAKey(body, a.spec)) return { error: `${at}.file ${ref} gives a key twice in one object` };
				placed.push({ name: a.name, file: ref });
			} else {
				if (!from.record) return { error: `${at}.record needs the store it is in (--store)` };
				const rec = from.record(ref);
				if (rec.kind !== "asset" || !isArticulatedAsset(rec.body))
					return { error: `${at}.record ${ref} is no articulated asset` };
				a.spec = rec.body.spec;
				placed.push({ name: a.name, record: ref });
			}
		} catch (e) {
			return { error: `${at}.${key} ${ref} cannot be read: ${e instanceof Error ? e.message : e}` };
		}
		delete a[key];
	}
	// Written again from what was read, the text would lose a key given twice, which the services refuse.
	if (repeatsAKey(text, JSON.parse(text))) return { error: "the spec gives a key twice in one object" };
	return { text: `${JSON.stringify(spec, null, 2)}\n`, placed };
}

/** One scene of a template, as `scenes.variants` lists it: which draw it was, what was drawn, where things were put. */
export type Variant = {
	index: number;
	file: string;
	sha256: string;
	/** The first variant with the same bytes, or null. */
	same_as: number | null;
	draws: number;
	drawn: unknown[];
	placed: Record<string, unknown>;
};

/**
 * What `scenes.variants` wrote into `dir` for the template with this digest, this seed and this many scenes. Throws
 * when it is something else, or when a spec is not the one its index names.
 */
export function readVariants(
	dir: string,
	want: { template: string; seed: number; count: number },
): (Variant & { spec: Buffer })[] {
	const file = join(dir, "index.json");
	const index = JSON.parse(readFileSync(file, "utf8")) as {
		format?: unknown;
		template?: { sha256?: unknown };
		seed?: unknown;
		variants?: Variant[];
	};
	if (!isObject(index) || index.format !== 1 || !Array.isArray(index.variants))
		throw new Error(`${file} is no index of variants`);
	if (index.template?.sha256 !== want.template || index.seed !== want.seed || index.variants.length !== want.count)
		throw new Error(`${file} is of another template, seed or count`);
	return index.variants.map((v, k) => {
		const name = `specs/${String(k).padStart(5, "0")}.json`;
		if (!isObject(v) || v.index !== k || v.file !== name) throw new Error(`${file}: variant ${k} is not ${name}`);
		const spec = readFileSync(join(dir, name));
		if (sha256(spec) !== v.sha256)
			throw new Error(`${join(dir, name)} is not the spec ${file} names (its SHA-256 differs)`);
		return { ...v, spec };
	});
}

/** How two shapes in each other could be parted (`scenes/layout.py`); without `move` and `links`, no way was found. */
export type Fix = {
	a: string;
	b: string;
	depth: number;
	/** The sentence for whoever corrects the spec. */
	text: string;
	/** What to move, by how much, and where to: its `pos`, or the `at` of its `place`. */
	move?: string;
	by?: number[];
	pos?: number[];
	at?: number[];
	/** What stands on it and goes with it. */
	with?: string[];
	/** Two links of one asset, which only a change of the asset parts. */
	links?: string[];
};

/** The audit's report in a scene job's account, as far as this side reads it. */
export type Audit = {
	mujoco: string;
	settle_s: number;
	penetration_tolerance: number;
	loads: boolean;
	error: string | null;
	passed: boolean;
	reasons: string[];
	steps?: number;
	/** `fixes`, of a scene that fails for its overlaps: how each could be parted. Only said, never done. */
	start?: { deepest: number; count: number; fixes?: Fix[] };
	non_finite?: boolean;
	left_world?: string[];
	bodies?: Record<string, { pos: number[]; quat: number[]; moved: number }>;
	/** Only of a scene that holds assets or a robot, which is one of them here: also where each joint was at the start and at the end. */
	assets?: Record<
		string,
		{ pos: number[]; quat: number[]; moved: number; joints: Record<string, { rest: number; end: number }> }
	>;
	energy?: { potential: number; kinetic: number };
	at_rest?: boolean;
};
/** A scene job's `scene.json`, as the job writes it. */
export type SceneAccount = {
	format: number;
	name: string;
	bodies: number;
	/** How many articulated assets the scene holds; absent for none. */
	assets?: number;
	/** Of a scene of version 2: the robot's name, the cameras', and the SHA-256 of every file of the asset store in it. */
	robot?: string | null;
	cameras?: string[];
	files?: string[];
	spec: { file: string; sha256: string };
	xml: { file: string; sha256: string };
	mujoco: string;
	audit: Audit;
	passed: boolean;
};

/** What is wrong with a `scene.json`'s content, or undefined. */
export function accountError(t: unknown): string | undefined {
	const a = t as SceneAccount;
	if (!isObject(t)) return "not an object";
	const wide = a.format === WIDE;
	if (a.format !== FORMAT && !wide) return `format is not ${FORMAT} or ${WIDE}`;
	if (typeof a.name !== "string" || !NAME.test(a.name)) return "name is not a scene's name";
	if (!Number.isInteger(a.bodies) || a.bodies < (wide ? 0 : 1) || a.bodies > MAX_BODIES)
		return "bodies is not a count";
	const most = wide ? MAX_WIDE_ASSETS : MAX_ASSETS;
	if (a.assets !== undefined && (!Number.isInteger(a.assets) || a.assets < 1 || a.assets > most))
		return "assets is not a count";
	const all = (v: unknown, like: RegExp) => Array.isArray(v) && v.every((s) => typeof s === "string" && like.test(s));
	if (wide) {
		if (a.robot !== null && !all([a.robot], NAME)) return "robot is neither a name nor null";
		if (!all(a.cameras, NAME)) return "cameras is not a list of names";
		if (!all(a.files, SHA)) return "files is not a list of SHA-256";
	} else if (a.robot !== undefined || a.cameras !== undefined || a.files !== undefined)
		return `robot, cameras and files are of format ${WIDE}`;
	if (!isObject(a.spec) || a.spec.file !== "spec.json" || !SHA.test(String(a.spec.sha256)))
		return "spec is not spec.json with its SHA-256";
	if (typeof a.passed !== "boolean") return "passed is missing";
	// The model's name says the verdict: nothing called scene.xml is a scene that failed.
	if (!isObject(a.xml) || a.xml.file !== (a.passed ? "scene.xml" : "rejected.xml") || !SHA.test(String(a.xml.sha256)))
		return "xml is not the model with its SHA-256 (scene.xml when the audit passed, rejected.xml when not)";
	if (typeof a.mujoco !== "string" || !/^[\w.+-]{1,40}$/.test(a.mujoco)) return "mujoco is not a version";
	const audit = a.audit;
	if (!isObject(audit) || typeof audit.passed !== "boolean" || typeof audit.loads !== "boolean")
		return "audit is not a report";
	if (audit.passed !== a.passed) return "passed disagrees with the audit";
	if (!Array.isArray(audit.reasons) || audit.reasons.some((r) => typeof r !== "string"))
		return "the audit's reasons are not a list of sentences";
	if (audit.passed !== (audit.reasons.length === 0)) return "the audit's verdict disagrees with its reasons";
	if (audit.mujoco !== a.mujoco) return "the audit ran on another MuJoCo than the account names";
	if (!isNumber(audit.settle_s) || !isNumber(audit.penetration_tolerance))
		return "the audit names no settling time or tolerance";
	if (audit.passed) {
		if (!audit.loads || audit.non_finite !== false || !Array.isArray(audit.left_world) || audit.left_world.length)
			return "the audit passed a scene that did not load, did not stay finite or lost a body";
		if (!Number.isInteger(audit.steps) || (audit.steps as number) < 1) return "the audit names no steps";
		if (!isObject(audit.start) || !isNumber(audit.start.deepest) || audit.start.count !== 0)
			return "the audit passed a scene with overlaps deeper than its tolerance at the start";
		if (!isObject(audit.energy) || !isNumber(audit.energy.kinetic) || !isNumber(audit.energy.potential))
			return "the audit names no energy";
		if (typeof audit.at_rest !== "boolean") return "the audit does not say whether the scene is at rest";
		const bodies = audit.bodies;
		if (!isObject(bodies) || Object.keys(bodies).length !== a.bodies)
			return "the audit does not give every body's resting pose";
		for (const b of Object.values(bodies))
			if (!isObject(b) || !isNumber(b.moved)) return "the audit does not give every body's resting pose";
		const placed = Object.values(audit.assets ?? {});
		if (
			placed.length !== (a.assets ?? 0) + (a.robot ? 1 : 0) ||
			placed.some((p) => !isObject(p) || !isNumber(p.moved))
		)
			return "the audit does not give every asset's resting pose";
	}
	const fixes = isObject(audit.start) ? audit.start.fixes : undefined;
	if (fixes !== undefined && (audit.passed || !Array.isArray(fixes) || fixes.some((f) => typeof f?.text !== "string")))
		return "the audit's fixes are not a list of sentences of a scene that failed";
	return undefined;
}

/**
 * A scene job's directory: `scene.json` with the spec and the model it names. Throws when `scene.json` is missing or
 * malformed, or when a file is not the one it names. `spec` is the spec's JSON as the job read it.
 */
export function readScene(dir: string): { account: SceneAccount; spec: unknown; xml: string } {
	const file = join(dir, "scene.json");
	if (!existsSync(file)) throw new Error(`${file}: no such file (the scene job writes it last)`);
	let account: SceneAccount;
	try {
		account = JSON.parse(readFileSync(file, "utf8"));
	} catch (e) {
		throw new Error(`${file}: ${e instanceof Error ? e.message : e}`);
	}
	const wrong = accountError(account);
	if (wrong) throw new Error(`${file}: ${wrong}`);
	const read = (name: string, want: string, what: string) => {
		const p = join(dir, name);
		if (!existsSync(p)) throw new Error(`${p}: no such file, though ${file} names it`);
		const bytes = readFileSync(p);
		if (sha256(bytes) !== want) throw new Error(`${p} is not the ${what} ${file} names (its SHA-256 differs)`);
		return bytes.toString("utf8");
	};
	const text = read(account.spec.file, account.spec.sha256, "spec");
	const cheap = specError(text);
	if (cheap) throw new Error(`${join(dir, account.spec.file)}: ${cheap}`);
	const spec = JSON.parse(text) as { version?: unknown; name?: unknown; bodies?: unknown[]; assets?: unknown[] };
	if (
		spec.version !== account.format ||
		spec.name !== account.name ||
		spec.bodies?.length !== account.bodies ||
		(spec.assets?.length ?? 0) !== (account.assets ?? 0)
	)
		throw new Error(
			`${file} is not the account of the spec beside it (the version, the name, the bodies or the assets differ)`,
		);
	return { account, spec, xml: read(account.xml.file, account.xml.sha256, "model") };
}

export type SceneBody = {
	format: number;
	name: string;
	/** The spec as it was written (its JSON, parsed): with the compiler, the whole scene. */
	spec: unknown;
	/** Of the spec file's bytes, and of the compiled model's (`scene.xml`): the digest a job trained on it records. */
	spec_sha256: string;
	xml_sha256: string;
	/** Of a scene of version 2: the files of the asset store it was made of, by their SHA-256. */
	files?: string[];
	mujoco: string;
	/** The audit in a few numbers; the whole report stays in the run's `scene.json`. */
	audit: {
		settle_s: number;
		steps: number;
		penetration_tolerance: number;
		deepest_start_overlap: number;
		max_moved: number;
		kinetic_energy: number;
		at_rest: boolean;
	};
	/** Only of a scene made from a recording (`infra/real2sim`): the recording, and what came of it. */
	recording?: SceneRecording;
};

/**
 * A scene that passed its audit as a `scene` record. Refuses one that did not. `parents` are the records of the assets
 * it was given from the store, or of the scene it was recorded in; `max_moved` is over the bodies and the assets. A
 * scene with a `recording` was made by `infra/real2sim`, any other by `infra/gen_scene`.
 */
export function sceneRecord(
	dir: string,
	read: { account: SceneAccount; spec: unknown },
	params: Record<string, unknown> = {},
	parents: string[] = [],
	recording?: SceneRecording,
): Artifact<SceneBody> {
	const a = read.account;
	if (!a.passed)
		throw new Error(`${join(dir, "scene.json")}: the scene failed its audit (${a.audit.reasons.join("; ")})`);
	const audit = a.audit as Required<Audit>;
	return makeArtifact(
		"scene",
		{
			format: a.format,
			name: a.name,
			spec: read.spec,
			spec_sha256: a.spec.sha256,
			xml_sha256: a.xml.sha256,
			...(a.files ? { files: a.files } : {}),
			mujoco: a.mujoco,
			audit: {
				settle_s: audit.settle_s,
				steps: audit.steps,
				penetration_tolerance: audit.penetration_tolerance,
				deepest_start_overlap: audit.start.deepest,
				max_moved: Math.max(...Object.values({ ...audit.bodies, ...a.audit.assets }).map((b) => b.moved)),
				kinetic_energy: audit.energy.kinetic,
				at_rest: audit.at_rest,
			},
			...(recording ? { recording } : {}),
		},
		{ pipeline: recording ? "infra/real2sim" : "infra/gen_scene", params, run: dir, parents },
	);
}

/** Seconds a scene or asset job has when --timeout does not say, and the most it can be given. */
const JOB_S = 300;
const MAX_JOB_S = 86_400;
/** Milliseconds after which a job that should have ended itself by then is killed. */
const GRACE_MS = 5000;

/** The seconds `--timeout` gives a job. */
export function jobSeconds(given: string | undefined): number {
	const seconds = Number(given ?? JOB_S);
	if (seconds > 0 && seconds <= MAX_JOB_S) return seconds;
	throw new Error(`--timeout must be a number of seconds in (0, ${MAX_JOB_S}], not ${given}`);
}

/**
 * Runs a scene or asset job with `seconds` to do it in, from `cwd`; `late` when it was not done by then. The job ends
 * itself, since a kill would leave it running behind a wrapper around the interpreter. What is seen of that here is a
 * signal, or a status of the wrapper's own, once its seconds are over.
 */
export function runJob(python: string, args: string[], cwd: string, env: NodeJS.ProcessEnv, seconds: number) {
	const started = performance.now();
	const ran = spawnSync(python, [...args, "--timeout", String(seconds)], {
		cwd,
		env,
		encoding: "utf8",
		maxBuffer: 16 << 20,
		timeout: Math.ceil(seconds * 1000) + GRACE_MS,
		killSignal: "SIGKILL",
	});
	const over = performance.now() - started >= seconds * 1000 && ran.status !== 0 && ran.status !== EXIT_REFUSED;
	const late = over || (ran.error as NodeJS.ErrnoException | undefined)?.code === "ETIMEDOUT";
	if (ran.error && !late) throw new Error(`${python}: ${ran.error.message}`);
	return { ...ran, late };
}

/**
 * The audit's options for the scene job, as a line gave them. Throws outside the audit's own bounds, which a launcher
 * wants to know before it does anything else: a settling time under one timestep would step nothing, and an audit that
 * stepped nothing says nothing about the scene.
 */
export function settleArgs(given: { settle?: string; penetration?: string }): string[] {
	const within = (name: string, v: string | undefined, min: number, max: number) => {
		if (v === undefined) return [];
		if (!/^(\d+(\.\d*)?|\.\d+)(e-?\d+)?$/i.test(v) || !(Number(v) >= min && Number(v) <= max))
			throw new Error(`--${name} must be a number in [${min}, ${max}], not ${v}`);
		return [`--${name}`, v];
	};
	return [
		...within("settle", given.settle, MIN_SETTLE_S, MAX_SETTLE_S),
		...within("penetration", given.penetration, 0, 1),
	];
}

/** What a job of the services' `scenes` that exited non-zero said last of itself (`scenes.gen: ...`), capped. */
export function jobReason(
	stderr: string,
	job:
		| "scenes.gen"
		| "scenes.gen_asset"
		| "scenes.variants"
		| "scenes.task_gen"
		| "scenes.library"
		| "scenes.generated"
		| "scenes.export"
		| "scenes.real2sim" = "scenes.gen",
): string {
	const lines = stderr.trim().split("\n").filter(Boolean);
	const own = lines.filter((l) => l.startsWith(`${job}: `)).at(-1);
	const text = own?.slice(job.length + 2) ?? lines.at(-1) ?? "the job failed without a reason";
	return text.length > 600 ? `${text.slice(0, 600)}...` : text;
}

/**
 * The arguments of the training job on a compiled scene: `rl-train.mjs <out> --env PiScene-v0 ...`. `python` is the
 * interpreter the scene job was given by name (`--python`): the command names it too, because the scene was audited by
 * that interpreter's MuJoCo and the default one may have none. Left out, the trainer resolves its own default as the
 * launcher did.
 */
export const trainArgs = (out: string, xml: string, python?: string): string[] => [
	out,
	"--env",
	ENV_ID,
	"--import",
	ENV_MODULE,
	"--kwargs",
	JSON.stringify({ scene: xml }),
	...(python ? ["--python", python] : []),
];

/** A command as one line a POSIX shell reads back as the same words. */
export const shellLine = (words: string[]): string =>
	words.map((w) => (/^[\w@%+=:,./-]+$/.test(w) ? w : `'${w.replaceAll("'", "'\\''")}'`)).join(" ");

/** An audit in a line, for a terminal. */
export const auditLine = (a: SceneAccount) =>
	a.passed
		? `passed: ${a.name}, ${a.bodies} ${a.bodies === 1 ? "body" : "bodies"}${a.assets ? ` and ${a.assets} ${a.assets === 1 ? "asset" : "assets"}` : ""}, ${a.audit.at_rest ? "at rest" : "still moving"} after ${a.audit.settle_s} s`
		: `failed: ${a.name} (${a.audit.reasons.join("; ")})`;
