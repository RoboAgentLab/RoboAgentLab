/**
 * A robot's primitive manifest (./manifests/<robot>.json, shared entries in ./manifests/common/):
 * the one declaration of its tools and code primitives, read here at extension load (tool schemas
 * and descriptions, the code-mode prompt) and by the env server (services' components/manifest.py:
 * `code.api`, the whitelist every program call goes through, its startup self-check). Execution
 * stays hand-written: a robot registers each tool with `robot.primitive(name, run)` (../robot.ts),
 * and the schema and description come from here.
 *
 * Entry: `name`; `side` (`env`: a facade RPC method runs it for the tool and the program alike;
 * `ts`: a pi-side tool; `code`: a code primitive without a tool); `method` (env, code); `tier`
 * (one of high, low, raw, privileged); `mutating`; `requires` (capabilities the run must have: the
 * tool is not activated and the server leaves the code primitive out without them); `params`;
 * `doc.tool` / `doc.code` (the code doc's `Example:` section is dropped in the S4 tier); `result`
 * (the tool's display: motion or read); `provides` (the registry modules the entry implements, e.g.
 * `obs/back_project` or `exec/planner:curobo`: a run that exposes the entry lists them among its `modules`,
 * ../infra/modules/run.ts). `{"use": "<file>/<name>", ...}` pulls a shared entry from
 * `common/<file>.json` and overrides the fields given. `{{var}}` in a description is filled from
 * the robot's variables (`vars` in its spec).
 */

import { createHash } from "node:crypto";
import { readFileSync } from "node:fs";
import { pathToFileURL } from "node:url";
import { type TSchema, Type } from "typebox";
import { StringEnum } from "../string-enum.ts";

export type Side = "env" | "ts" | "code";
export type Tier = "high" | "low" | "raw" | "privileged";
export const TIERS: readonly Tier[] = ["high", "low", "raw", "privileged"];

export type ManifestParam = {
	type: "number" | "integer" | "boolean" | "string" | "enum" | "vec3" | "quat" | "array" | "object";
	required?: boolean;
	description?: string;
	/** An enum's values (strings); `{{var}}` names a robot variable holding the list. */
	values?: string[] | string;
	/** An array's item type (a type name or a parameter spec). */
	items?: ManifestParam["type"] | ManifestParam;
	minItems?: number;
	maxItems?: number;
	minimum?: number;
	maximum?: number;
	/** Where the parameter exists (default both): e.g. ["code"] for a program-only option. */
	modes?: ("tool" | "code")[];
};

export type ManifestEntry = {
	name: string;
	side: Side;
	method?: string;
	tier: Tier;
	mutating?: boolean;
	requires?: string[];
	params?: Record<string, ManifestParam>;
	doc: { tool?: string; code?: string };
	result?: "motion" | "read";
	/** A pi-side module registers this tool with its own schema (units, explore, operator, code, ...). */
	module?: string;
	/** The registry modules this entry implements (`<class>/<name>`, `:<implementation>` when it names one). */
	provides?: string[];
};

/** `digest`: sha256 over the robot's file and the shared files it uses (the server computes the same). */
export const EMBODIMENT_KINDS = [
	"arm",
	"dual_arm",
	"mobile_manipulator",
	"mobile_base",
	"humanoid",
	"quadruped",
	"drone",
	"multi_robot",
] as const;
const EMBODIMENT_BASES = ["none", "planar", "legged", "aerial"] as const;
const EMBODIMENT_GRIPPERS = ["parallel", "dexterous", "suction", "none"] as const;
const EMBODIMENT_DEPTH = ["all", "some", "none"] as const;
const EMBODIMENT_MOTION = ["pose", "joint", "nav"] as const;
const EMBODIMENT_KEYS = [
	"kind",
	"arms",
	"grippers",
	"base",
	"cameras",
	"depth",
	"action",
	"control_hz",
	"cameras_from_config",
];

/**
 * What the robot is (kind, arms, grippers, base), what it sees (cameras, depth) and how it is driven (the native
 * step, the motion styles its primitives offer, the control rate). The env server answers `env.describe` with it.
 */
export type EmbodimentFields = {
	kind: (typeof EMBODIMENT_KINDS)[number];
	/** The arm names the tools take; empty when the robot has one unnamed arm or none. */
	arms: string[];
	grippers: (typeof EMBODIMENT_GRIPPERS)[number];
	base: (typeof EMBODIMENT_BASES)[number];
	cameras: string[];
	depth: (typeof EMBODIMENT_DEPTH)[number];
	action: { step: string | null; motion: (typeof EMBODIMENT_MOTION)[number][] };
	control_hz: number | null;
	/** A real robot: the cameras are the server config's, these are the example's. */
	cameras_from_config?: boolean;
};
/** The manifest's block: the fields, and partial blocks by the value of the env meta field `variant_from`. */
export type Embodiment = EmbodimentFields & {
	variant_from?: string;
	variants?: Record<string, Partial<EmbodimentFields>>;
};

export type Manifest = {
	robot: string;
	internal: string[];
	primitives: ManifestEntry[];
	digest: string;
	embodiment?: Embodiment;
};

const isNames = (v: unknown) => Array.isArray(v) && v.every((x) => typeof x === "string" && x.length > 0);

function checkEmbodimentFields(e: Record<string, unknown>, where: string, partial: boolean) {
	if (typeof e !== "object" || e === null || Array.isArray(e)) throw new Error(`${where}: must be an object`);
	const unknown = Object.keys(e).filter((k) => !EMBODIMENT_KEYS.includes(k));
	if (unknown.length) throw new Error(`${where}: unknown field(s) ${unknown.sort().join(", ")}`);
	const missing = EMBODIMENT_KEYS.filter((k) => k !== "cameras_from_config" && !(k in e));
	if (!partial && missing.length) throw new Error(`${where}: missing field(s) ${missing.sort().join(", ")}`);
	const oneOf: [string, readonly string[]][] = [
		["kind", EMBODIMENT_KINDS],
		["base", EMBODIMENT_BASES],
		["grippers", EMBODIMENT_GRIPPERS],
		["depth", EMBODIMENT_DEPTH],
	];
	for (const [key, allowed] of oneOf)
		if (key in e && !allowed.includes(e[key] as string))
			throw new Error(`${where}.${key}: must be one of ${allowed.join(", ")}`);
	for (const key of ["arms", "cameras"])
		if (key in e && !isNames(e[key])) throw new Error(`${where}.${key}: must be a list of names`);
	if ("action" in e) {
		const a = e.action as { step?: unknown; motion?: unknown } | null;
		const ok =
			typeof a === "object" &&
			a !== null &&
			Object.keys(a).sort().join() === "motion,step" &&
			(a.step === null || (typeof a.step === "string" && a.step.length > 0)) &&
			Array.isArray(a.motion) &&
			a.motion.every((m) => (EMBODIMENT_MOTION as readonly string[]).includes(m));
		if (!ok)
			throw new Error(
				`${where}.action: must be {step: text or null, motion: list of ${EMBODIMENT_MOTION.join(", ")}}`,
			);
	}
	if ("control_hz" in e && e.control_hz !== null && !(typeof e.control_hz === "number" && e.control_hz > 0))
		throw new Error(`${where}.control_hz: must be a positive number or null`);
	if ("cameras_from_config" in e && typeof e.cameras_from_config !== "boolean")
		throw new Error(`${where}.cameras_from_config: must be true or false`);
}

/** Check a manifest's `embodiment` block (the same rules as the services' `check_embodiment`). */
export function checkEmbodiment(e: unknown, where: string): asserts e is Embodiment {
	if (typeof e !== "object" || e === null || Array.isArray(e)) throw new Error(`${where}: must be an object`);
	const { variant_from, variants, ...base } = e as Record<string, unknown>;
	checkEmbodimentFields(base, where, false);
	if ((variant_from === undefined) !== (variants === undefined))
		throw new Error(`${where}: variant_from and variants go together`);
	if (variants === undefined) return;
	if (typeof variant_from !== "string" || !variant_from)
		throw new Error(`${where}.variant_from: must name an env meta field`);
	if (typeof variants !== "object" || variants === null || Array.isArray(variants) || !Object.keys(variants).length)
		throw new Error(`${where}.variants: must be a non-empty object`);
	for (const [name, v] of Object.entries(variants as Record<string, Record<string, unknown>>)) {
		checkEmbodimentFields(v, `${where}.variants.${name}`, true);
		if (!Object.keys(v).length) throw new Error(`${where}.variants.${name}: changes nothing`);
	}
}

/**
 * The embodiment a server with this manifest runs: the block, with the variant named by `meta[variant_from]` laid
 * over it (`variant` is its name, or null for the base block). The services' `embodiment` computes the same.
 */
export function embodimentOf(
	manifest: Manifest,
	meta: Record<string, unknown> = {},
): EmbodimentFields & { variant: string | null } {
	const e = manifest.embodiment;
	if (!e) throw new Error(`${manifest.robot}.json declares no embodiment`);
	const { variant_from, variants, ...base } = e;
	const name = variants && variant_from ? meta[variant_from] : undefined;
	const variant = typeof name === "string" && variants && Object.hasOwn(variants, name) ? name : null;
	return { ...base, ...(variant !== null && variants ? variants[variant] : {}), variant };
}

/** Robot variables a description or an enum refers to as `{{name}}`. */
export type Vars = Record<string, string | number | readonly string[]>;

/** The manifests' directory: ./manifests, or PI_EMBODIED_MANIFESTS (as the services read it). */
const dir = () => {
	const env = process.env.PI_EMBODIED_MANIFESTS;
	return env ? pathToFileURL(env.endsWith("/") ? env : `${env}/`) : new URL("./manifests/", import.meta.url);
};
const ENTRY_KEYS = new Set([
	"name",
	"side",
	"method",
	"tier",
	"mutating",
	"requires",
	"params",
	"doc",
	"result",
	"module",
	"provides",
]);

function readInto(url: URL, name: string, files: Map<string, Buffer>) {
	const data = readFileSync(url);
	files.set(name, data);
	return JSON.parse(data.toString("utf8"));
}

function digestOf(files: Map<string, Buffer>) {
	const h = createHash("sha256");
	for (const name of [...files.keys()].sort()) {
		h.update(Buffer.from(`${name}\0`));
		h.update(files.get(name) as Buffer);
		h.update(Buffer.from("\0"));
	}
	return h.digest("hex");
}

function common(
	ref: string,
	cache: Map<string, Map<string, ManifestEntry>>,
	files: Map<string, Buffer>,
): ManifestEntry {
	const [file, name] = ref.split("/", 2);
	if (!name) throw new Error(`manifest use "${ref}": expected "<file>/<name>"`);
	// The file is one file name of common/, as a robot's name is one of the manifests' directory.
	if (!oneFileName(file)) throw new Error(`manifest use "${ref}": "<file>" must be one file name of common/`);
	if (!cache.has(file))
		cache.set(
			file,
			new Map(
				(
					readInto(new URL(`common/${file}.json`, dir()), `common/${file}.json`, files)
						.primitives as ManifestEntry[]
				).map((e) => [e.name, e]),
			),
		);
	const e = cache.get(file)?.get(name);
	if (!e) throw new Error(`manifest use "${ref}": common/${file}.json has no ${name}`);
	return structuredClone(e);
}

/** A module reference: a registry id, and the implementation after a colon when it names one. */
export const MODULE_REF = /^[a-z]+\/[a-z0-9_-]+(?::[a-z0-9_.-]+)?$/;

/** Throw when an entry does not follow the schema (the same checks as the Python loader). */
export function checkEntry(e: ManifestEntry, where: string) {
	for (const k of Object.keys(e)) if (!ENTRY_KEYS.has(k)) throw new Error(`${where}: unknown field ${k}`);
	if (!/^[A-Za-z_]\w*$/.test(e.name ?? "")) throw new Error(`${where}: bad name ${e.name}`);
	if (!["env", "ts", "code"].includes(e.side)) throw new Error(`${where}: bad side ${e.side}`);
	if (!TIERS.includes(e.tier)) throw new Error(`${where}: tier must be one of ${TIERS.join(", ")}`);
	if (e.side !== "ts" && typeof e.method !== "string") throw new Error(`${where}: side ${e.side} needs a method`);
	if (e.side === "ts" && e.method !== undefined) throw new Error(`${where}: a ts tool has no method`);
	if (!e.doc || (!e.doc.tool && !e.doc.code)) throw new Error(`${where}: doc needs tool and/or code`);
	if (e.side === "code" && e.doc.tool) throw new Error(`${where}: a code primitive has no tool doc`);
	if (e.side === "ts" && e.doc.code) throw new Error(`${where}: a ts tool has no code doc`);
	if (e.provides !== undefined && !(Array.isArray(e.provides) && e.provides.every((r) => MODULE_REF.test(r))))
		throw new Error(`${where}: provides must be a list of module references (<class>/<name>[:<implementation>])`);
}

const loaded = new Map<string, Manifest>();

/** One file name: ASCII letters, digits, `_`, `.` and `-`, and not dots only (no separator, no URL syntax). */
const oneFileName = (name: string) => /^[A-Za-z0-9_.-]+$/.test(name) && !/^\.+$/.test(name);

/** The robot's manifest, shared entries resolved and every entry checked (read once per process). */
export function loadManifest(robot: string): Manifest {
	// The name is resolved as a file name in the manifests' directory: one file name there, so that no name reaches
	// a file elsewhere (no separator, no URL syntax, not `.` or `..`).
	if (!oneFileName(robot))
		throw new Error(
			`invalid robot name for a manifest: ${JSON.stringify(robot)} (one file name: ASCII letters, digits, _, . and -, not dots only)`,
		);
	const key = `${dir().href}${robot}`;
	const hit = loaded.get(key);
	if (hit) return hit;
	const files = new Map<string, Buffer>();
	const raw = readInto(new URL(`${robot}.json`, dir()), `${robot}.json`, files) as {
		robot: string;
		internal?: string[];
		embodiment?: unknown;
		primitives: (ManifestEntry | ({ use: string } & Partial<ManifestEntry>))[];
	};
	if (raw.robot !== robot) throw new Error(`${robot}.json names robot ${raw.robot}`);
	const cache = new Map<string, Map<string, ManifestEntry>>();
	const primitives = raw.primitives.map((e, i) => {
		let entry: ManifestEntry;
		if ("use" in e && e.use) {
			const { use, ...over } = e;
			entry = { ...common(use, cache, files), ...over } as ManifestEntry;
		} else entry = e as ManifestEntry;
		checkEntry(entry, `${robot}.json primitives[${i}] (${entry.name})`);
		return entry;
	});
	const m: Manifest = { robot, internal: raw.internal ?? [], primitives, digest: digestOf(files) };
	if (raw.embodiment !== undefined) {
		checkEmbodiment(raw.embodiment, `${robot}.json embodiment`);
		m.embodiment = raw.embodiment;
	}
	loaded.set(key, m);
	return m;
}

/** Fill `{{name}}` from `vars` (a list joins with ", "); an unknown name stays as written. */
export function fill(text: string, vars: Vars = {}) {
	return text.replace(/\{\{(\w+)\}\}/g, (m, k: string) => {
		const v = vars[k];
		if (v === undefined) return m;
		return Array.isArray(v) ? v.join(", ") : String(v);
	});
}

/** An enum's values: the list given, or the robot variable `{{name}}` names (an error without it). */
export function enumValues(values: string[] | string, vars: Vars): string[] {
	if (Array.isArray(values)) return values;
	const m = /^\{\{(\w+)\}\}$/.exec(values);
	const v = m ? vars[m[1]] : undefined;
	if (!Array.isArray(v)) throw new Error(`manifest enum ${values}: no list variable`);
	return [...v];
}

/** The list variable an enum parameter takes its values from (`{{arms}}`: arms), else undefined. */
export function listVariable(p: ManifestParam): string | undefined {
	if (p.type !== "enum" || Array.isArray(p.values)) return undefined;
	return /^\{\{(\w+)\}\}$/.exec(p.values ?? "")?.[1];
}

/**
 * The name of the list variable behind an enum parameter when that list is empty (the schema then leaves the
 * parameter out, e.g. `arm` on one arm), else undefined.
 */
export function emptyList(p: ManifestParam, vars: Vars): string | undefined {
	const name = listVariable(p);
	const v = name === undefined ? undefined : vars[name];
	return name !== undefined && Array.isArray(v) && v.length === 0 ? name : undefined;
}
const dropped = (p: ManifestParam, vars: Vars) => emptyList(p, vars) !== undefined;

function paramSchema(p: ManifestParam, vars: Vars): TSchema {
	const d = p.description ? { description: fill(p.description, vars) } : {};
	const range = {
		...(p.minimum !== undefined ? { minimum: p.minimum } : {}),
		...(p.maximum !== undefined ? { maximum: p.maximum } : {}),
	};
	switch (p.type) {
		case "number":
			return Type.Number({ ...d, ...range });
		case "integer":
			return Type.Integer({ ...d, ...range });
		case "boolean":
			return Type.Boolean(d);
		case "string":
			return Type.String(d);
		case "enum":
			return StringEnum(enumValues(p.values ?? [], vars) as [string, ...string[]], d);
		case "vec3":
			return Type.Array(Type.Number(), { minItems: 3, maxItems: 3, ...d });
		case "quat":
			return Type.Array(Type.Number(), { minItems: 4, maxItems: 4, ...d });
		case "array": {
			const items = typeof p.items === "string" ? { type: p.items } : (p.items ?? { type: "number" });
			return Type.Array(paramSchema(items as ManifestParam, vars), {
				...(p.minItems !== undefined ? { minItems: p.minItems } : {}),
				...(p.maxItems !== undefined ? { maxItems: p.maxItems } : {}),
				...d,
			});
		}
		case "object":
			return Type.Object({}, { additionalProperties: true, ...d });
	}
}

/** The tool's parameter schema: the entry's params that exist in tool mode. */
export function toolSchema(e: ManifestEntry, vars: Vars = {}) {
	const props: Record<string, TSchema> = {};
	for (const [k, p] of Object.entries(e.params ?? {})) {
		if ((p.modes && !p.modes.includes("tool")) || dropped(p, vars)) continue;
		const s = paramSchema(p, vars);
		props[k] = p.required ? s : Type.Optional(s);
	}
	return Type.Object(props);
}

export const toolDescription = (e: ManifestEntry, vars: Vars = {}) => fill(e.doc.tool ?? "", vars);

/** Whether the run has every capability the entry requires. */
export const available = (e: ManifestEntry, have: (capability: string) => boolean) => (e.requires ?? []).every(have);

/** The manifest's tools (entries with a tool doc), in declaration order. */
export const tools = (m: Manifest) => m.primitives.filter((e) => e.side !== "code" && e.doc.tool);

/** One tool entry by name; throws when the manifest does not declare it. */
export function toolEntry(m: Manifest, name: string): ManifestEntry {
	const e = m.primitives.find((p) => p.name === name && p.side !== "code" && p.doc.tool);
	if (!e) throw new Error(`${m.robot}'s manifest declares no tool ${name}`);
	return e;
}
