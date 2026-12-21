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
 * name and a list of bodies, and that the reserved `assets` list is empty.
 */

import { createHash } from "node:crypto";
import { existsSync, readFileSync } from "node:fs";
import { join } from "node:path";
import { type Artifact, makeArtifact } from "./records.ts";

/** The spec format (`version`), the longest spec taken and the most bodies in one: the services' numbers. */
export const FORMAT = 1;
export const SPEC_BYTES = 256 << 10;
export const MAX_BODIES = 64;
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

export const SYSTEM_PROMPT = [
	"You design scenes for a physics simulator (MuJoCo) out of primitive shapes.",
	"Reply with one fenced ```json block holding one scene spec, and nothing the spec does not need:",
	'{"version": 1, "name": "<lower_case_name>", "description": "<plain words>", "world": {"size": [x, y, z]}, "ground": {"friction": 1.0}, "bodies": [<body>, ...]}',
	'A body is {"name": "<lower_case_name>", "pos": [x, y, z], "quat": [w, x, y, z], "fixed": false, "geoms": [<geom>, ...]}; quat and fixed may be left out (no rotation, free to move).',
	'A geom is one of {"type": "box", "size": [x, y, z]}, {"type": "sphere", "radius": r}, {"type": "cylinder", "radius": r, "length": l}, {"type": "capsule", "radius": r, "length": l}, with optional "pos" and "quat" in the body\'s frame, "mass" (kg) or "density" (kg/m^3), "friction" and "rgba".',
	"Lengths are metres and whole dimensions (a box's size is its edge lengths, not half of them); a cylinder and a capsule lie along their own z axis.",
	"The world is a box of the given size centred on the origin in x and y, standing on the ground plane z = 0: every geom must lie inside it, so an object resting on the ground has its centre half its height above z = 0.",
	`Names are lower-case letters, digits and underscores, start with a letter and are unique; there are at most ${MAX_BODIES} bodies of at most 8 geoms each. No meshes, textures, joints or files: any other key is refused.`,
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
 * the authority and runs on every spec that passes this: a spec is never kept on this check alone.
 */
export function specError(text: string | Buffer): string | undefined {
	const bytes = Buffer.byteLength(text);
	if (bytes > SPEC_BYTES) return `the spec is ${bytes} bytes; at most ${SPEC_BYTES} are taken`;
	let v: unknown;
	try {
		v = JSON.parse(typeof text === "string" ? text : new TextDecoder("utf-8", { fatal: true }).decode(text));
	} catch {
		return "the spec is not JSON";
	}
	if (!isObject(v)) return "the spec must be an object";
	if (v.version !== FORMAT) return `version must be ${FORMAT}: the one format this reader takes`;
	if (typeof v.name !== "string" || !NAME.test(v.name))
		return "name must be a name of lower-case letters, digits and underscores that starts with a letter, at most 32 long";
	if (!Array.isArray(v.bodies) || v.bodies.length < 1 || v.bodies.length > MAX_BODIES)
		return `bodies must be a list of 1 to ${MAX_BODIES} bodies`;
	const bad = v.bodies.findIndex((b) => !isObject(b));
	if (bad >= 0) return `bodies[${bad}] must be an object`;
	if (v.assets !== undefined && !(Array.isArray(v.assets) && v.assets.length === 0))
		return "assets must be empty: meshes, textures and articulated assets are not part of this format yet";
	return undefined;
}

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
	start?: { deepest: number; count: number };
	non_finite?: boolean;
	left_world?: string[];
	bodies?: Record<string, { pos: number[]; quat: number[]; moved: number }>;
	energy?: { potential: number; kinetic: number };
	at_rest?: boolean;
};
/** A scene job's `scene.json`, as the job writes it. */
export type SceneAccount = {
	format: number;
	name: string;
	bodies: number;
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
	if (a.format !== FORMAT) return `format is not ${FORMAT}`;
	if (typeof a.name !== "string" || !NAME.test(a.name)) return "name is not a scene's name";
	if (!Number.isInteger(a.bodies) || a.bodies < 1 || a.bodies > MAX_BODIES) return "bodies is not a count";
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
			return "the audit passed a scene with contacts deeper than its tolerance at the start";
		if (!isObject(audit.energy) || !isNumber(audit.energy.kinetic) || !isNumber(audit.energy.potential))
			return "the audit names no energy";
		if (typeof audit.at_rest !== "boolean") return "the audit does not say whether the scene is at rest";
		const bodies = audit.bodies;
		if (!isObject(bodies) || Object.keys(bodies).length !== a.bodies)
			return "the audit does not give every body's resting pose";
		for (const b of Object.values(bodies))
			if (!isObject(b) || !isNumber(b.moved)) return "the audit does not give every body's resting pose";
	}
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
	const spec = JSON.parse(text) as { name?: unknown; bodies?: unknown[] };
	if (spec.name !== account.name || spec.bodies?.length !== account.bodies)
		throw new Error(`${file} is not the account of the spec beside it (the name or the bodies differ)`);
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
	mujoco: string;
	/** The audit in a few numbers; the whole report stays in the run's `scene.json`. */
	audit: {
		settle_s: number;
		steps: number;
		penetration_tolerance: number;
		deepest_start_contact: number;
		max_moved: number;
		kinetic_energy: number;
		at_rest: boolean;
	};
};

/** A scene that passed its audit as a `scene` record. Refuses one that did not. */
export function sceneRecord(
	dir: string,
	read: { account: SceneAccount; spec: unknown },
	params: Record<string, unknown> = {},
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
			mujoco: a.mujoco,
			audit: {
				settle_s: audit.settle_s,
				steps: audit.steps,
				penetration_tolerance: audit.penetration_tolerance,
				deepest_start_contact: audit.start.deepest,
				max_moved: Math.max(...Object.values(audit.bodies).map((b) => b.moved)),
				kinetic_energy: audit.energy.kinetic,
				at_rest: audit.at_rest,
			},
		},
		{ pipeline: "infra/gen_scene", params, run: dir },
	);
}

/** What a scene job that exited non-zero said last of itself (`scenes.gen: ...`), capped. */
export function jobReason(stderr: string): string {
	const lines = stderr.trim().split("\n").filter(Boolean);
	const own = lines.filter((l) => l.startsWith("scenes.gen: ")).at(-1);
	const text = (own ?? lines.at(-1) ?? "the job failed without a reason").replace(/^scenes\.gen: /, "");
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
		? `passed: ${a.name}, ${a.bodies} ${a.bodies === 1 ? "body" : "bodies"}, ${a.audit.at_rest ? "at rest" : "still moving"} after ${a.audit.settle_s} s`
		: `failed: ${a.name} (${a.audit.reasons.join("; ")})`;
