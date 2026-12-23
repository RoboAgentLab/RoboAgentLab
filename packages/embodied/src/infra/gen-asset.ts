/**
 * `infra/gen_asset`: a proposer (a planner model, or a folder of spec files standing in for one) writes an articulated
 * object, a cabinet with a door or a box with a lid, as one JSON spec of links made of primitive shapes and the joints
 * between them; the asset job (`python -m pi_embodied_services.scenes.gen_asset`) validates it, compiles it to MJCF and
 * checks in MuJoCo that it stands and that its joints work, in SimSure's manner: every failed test has a named reason,
 * and the reasons go into the next round's prompt. This module holds the prompts, the checks made before an interpreter
 * starts, the reader of the job's directory and the `asset` record a verified object becomes (./asset.ts).
 *
 * The spec is the only thing of a proposer's that reaches the simulator. The services' `scenes/asset_spec.py` states the
 * format and is the authority on it, `scenes/asset_check.py` states the tests and their thresholds.
 */

import { existsSync, readFileSync } from "node:fs";
import { join } from "node:path";
import { type ArticulatedAsset, articulatedAssetRecord } from "./asset.ts";
import { ASSET_BYTES, extractSpec as extractScene, LIMITS } from "./gen-scene.ts";
import { sha256 } from "./morphology.ts";
import { type Artifact, digestOf } from "./records.ts";

export { ASSET_BYTES };
export const PIPELINE = "infra/gen_asset";
/** The spec format (`version`) and the most links in one asset: the services' numbers. */
export const FORMAT = 1;
export const MAX_LINKS = 12;
/** The asset job's exit status for a spec its validation refused. */
export const EXIT_REFUSED = 4;

/** Every test of the checks and the part it belongs to (`TESTS` in the services' `scenes/asset_check.py`). */
export const TESTS: Record<string, "rest" | "prior" | "motion"> = {
	loads: "rest",
	link_mass: "rest",
	link_inertia: "rest",
	no_overlap_at_rest: "rest",
	state_finite: "rest",
	settles: "rest",
	stays_upright: "rest",
	stays_put: "rest",
	joints_stay_at_rest: "rest",
	mass_as_expected: "prior",
	size_as_expected: "prior",
	parts_are_together: "motion",
	joint_ranges: "motion",
	joints_move: "motion",
	joints_stop_at_limits: "motion",
	sweep_is_clear: "motion",
	sweep_is_resolved: "motion",
};

const NAME = /^[a-z][a-z0-9_]{0,31}$/;
const SHA = /^[0-9a-f]{64}$/;
const isObject = (v: unknown): v is Record<string, unknown> => !!v && typeof v === "object" && !Array.isArray(v);

export const SYSTEM_PROMPT = [
	"You design articulated objects for a physics simulator (MuJoCo) out of primitive shapes: a cabinet with a hinged door, a box with a drawer or a lid.",
	"First work out, in a few lines, what each part spans along x, y and z at rest in the root's frame, and that no two parts share space there or while a joint moves. Then give one fenced ```json block holding one asset spec, and nothing the spec does not need:",
	'{"version": 1, "name": "<lower_case_name>", "description": "<plain words>", "mount": "standing" or "mounted", "links": [<link>, ...], "joints": [<joint>, ...]}',
	'A link is a rigid part, {"name": "<lower_case_name>", "geoms": [<geom>, ...]}. A geom is one of {"type": "box", "size": [x, y, z]}, {"type": "sphere", "radius": r}, {"type": "cylinder", "radius": r, "length": l}, {"type": "capsule", "radius": r, "length": l}, with optional "pos" and "quat" (w, x, y, z) in the link\'s frame, "mass" (kg) or "density" (kg/m^3), "friction" and "rgba". A link has no mass of its own: its geoms have.',
	'A joint is {"name": "<lower_case_name>", "parent": "<link>", "child": "<link>", "type": "hinge" or "slide", "axis": [x, y, z], "origin": [x, y, z], "range": [low, high], "rest": 0, "damping": 0.1, "friction_loss": 0}. The child\'s frame has its origin at the joint\'s origin, given in the parent\'s frame; a hinge turns the child about the axis through it (radians, right-handed), a slide moves it along the axis (metres). rest is where the joint is when the object is made, inside the range.',
	"Lengths are metres and whole dimensions (a box's size is its edge lengths, not half of them); z is up; a cylinder and a capsule lie along their own z axis.",
	`The links and joints are one tree: every link but one, the root, is the child of exactly one joint. There are 2 to ${MAX_LINKS} links of at most 8 geoms each. A standing object is free on the ground under its lowest point; a mounted one is fixed to the world.`,
	'Only when the request itself says how heavy or how large the object is, add "prior": {"mass": [low, high], "size": [[x, y, z], [x, y, z]]} with either or both: the range it asks for in kg, and the lowest and the highest size along x, y and z at rest, each lowest below its highest and never equal to it. Otherwise leave prior out: the object is refused when it does not meet it.',
	"Every shape is solid and there are no holes: a shaft through a solid wheel or a pin inside a solid hub is an overlap and is refused. Leave a gap: build the outer part from several pieces around the inner one, or set the parts side by side.",
	"So a cabinet, a case or a box that something goes into is not one box: build it from panels (a bottom, a top, sides, a back) with the front or the top left open, and give a drawer its own room inside, clear of the panels and of the door.",
	"A door turns with its whole thickness: opened by a right angle it reaches half its thickness to either side of a hinge in its middle plane. So hang it in front of the case with the hinge at its own edge, or, between two side panels, set the hinge further from the panel than that half.",
	LIMITS,
	"A hinge's range lies inside -3.14 to 3.14 and a slide's inside -2 to 2, the low end below the high end; the numbers of an axis are from -1 to 1. Names are lower-case letters, digits and underscores, start with a letter, are at most 32 long and are unique among the links and among the joints.",
	"No meshes, textures, files or other keys: any other key is refused.",
	"The object is kept only when the simulator verifies it: the parts have plausible masses and do not overlap at rest (leave 1 to 3 mm between a door and its frame), it settles without toppling or sliding, no joint moves by itself (use friction_loss for a lid that must stay open), every part a joint moves is within 2 cm of the rest of the object at rest, a modest push moves every joint through its whole range to both ends within ten seconds (keep damping low), and nothing collides on the way.",
].join("\n");

/** A proposal that was not verified, as the next round's prompt shows it: the spec it was, when it was one, and why. */
export type Failed = { spec: string | null; reasons: string[] };
/** How many proposals a prompt shows, the last ones, and the longest spec it quotes. */
const SHOWN = 3;
const QUOTED = 8000;

/** The prompt of one round: what the object is, and what was wrong with the last round's proposals. */
export function assetPrompt(task: string, failed: Failed[]): string {
	const parts = [`Object: ${task.trim()}`];
	for (const f of failed.slice(-SHOWN)) {
		parts.push("", "This proposal was not kept:");
		if (f.spec !== null && f.spec.length <= QUOTED) parts.push("```json", f.spec.trim(), "```");
		else if (f.spec !== null) parts.push(`(Its spec of ${f.spec.length} characters is too long to be shown here.)`);
		parts.push(...f.reasons.map((r) => `- ${r}`));
	}
	parts.push("", failed.length ? "Write a corrected asset spec, whole." : "Write the asset spec.");
	return parts.join("\n");
}

/** Why an asset is refused whose checks took longer than they may. It says how many shapes were too many: a spec with so
 * many may be too long for the next prompt to show. */
export function unfinished(spec: string | Buffer, seconds: number): string {
	const { links } = parsed(spec) as { links: { geoms?: unknown }[] };
	const shapes = links.reduce((n, l) => n + (Array.isArray(l?.geoms) ? l.geoms.length : 0), 0);
	return `the checks of its ${shapes} shapes did not finish in ${seconds} s: use fewer shapes, and leave a gap between the parts`;
}

/** The spec's text in a reply: its last fenced JSON block, or the whole reply when that is one JSON object. */
export function extractSpec(reply: string): { text: string } | { error: string } {
	const got = extractScene(reply);
	return "error" in got ? { error: "the reply holds no fenced JSON block with the asset spec" } : got;
}

/** The JSON of a spec, from a reply's text or a file's bytes (which may start with a byte order mark). */
const parsed = (spec: string | Buffer): unknown =>
	JSON.parse(typeof spec === "string" ? spec : new TextDecoder("utf-8", { fatal: true }).decode(spec));

/**
 * What is wrong with a spec's text that can be told without the services, or undefined. The asset job's validation is
 * the authority and runs on every spec that passes this: an asset is never kept on this check alone.
 */
export function specError(text: string | Buffer): string | undefined {
	const bytes = Buffer.byteLength(text);
	if (bytes > ASSET_BYTES) return `the spec is ${bytes} bytes; at most ${ASSET_BYTES} are taken`;
	let v: unknown;
	try {
		v = parsed(text);
	} catch {
		return "the spec is not JSON";
	}
	if (!isObject(v)) return "the spec must be an object";
	if (v.version !== FORMAT) return `version must be ${FORMAT}: the one format this reader takes`;
	if (typeof v.name !== "string" || !NAME.test(v.name))
		return "name must be a name of lower-case letters, digits and underscores that starts with a letter, at most 32 long";
	if (!Array.isArray(v.links) || v.links.length < 2 || v.links.length > MAX_LINKS)
		return `links must be a list of 2 to ${MAX_LINKS} links`;
	if (!Array.isArray(v.joints) || v.joints.length !== v.links.length - 1)
		return `joints must be a list of ${v.links.length - 1} joints: every link but the root is the child of one`;
	return undefined;
}

export type TestResult = {
	part: string;
	status: "passed" | "failed" | "not_applicable" | "not_run";
	reason: string | null;
	detail: string | null;
	readings: Record<string, unknown>;
};
export type Verdict = "verified" | "partial" | "failed";
/** An asset job's `asset.json`, as the job writes it. */
export type AssetAccount = {
	format: number;
	name: string;
	mount: "standing" | "mounted";
	links: number;
	joints: number;
	spec: { file: string; sha256: string };
	xml: { file: string; sha256: string };
	compiler: number;
	mujoco: string;
	check: {
		checks: number;
		mujoco: string;
		thresholds: Record<string, unknown>;
		tests: Record<string, TestResult>;
		verdict: Verdict;
		reasons: string[];
	};
	verdict: Verdict;
};

/** The verdict of a report's tests (`verdict_of` in the services' `scenes/asset_check.py`). */
export function verdictOf(tests: Record<string, Pick<TestResult, "part" | "status">>): Verdict {
	const bad = Object.values(tests).filter((t) => t.status === "failed" || t.status === "not_run");
	return bad.some((t) => t.part === "rest") ? "failed" : bad.length ? "partial" : "verified";
}

/** What is wrong with an `asset.json`'s content, or undefined. */
export function accountError(t: unknown): string | undefined {
	const a = t as AssetAccount;
	if (!isObject(t)) return "not an object";
	if (a.format !== FORMAT) return `format is not ${FORMAT}`;
	if (typeof a.name !== "string" || !NAME.test(a.name)) return "name is not an asset's name";
	if (a.mount !== "standing" && a.mount !== "mounted") return "mount is not standing or mounted";
	if (!Number.isInteger(a.links) || a.links < 2 || a.links > MAX_LINKS) return "links is not a count of links";
	if (a.joints !== a.links - 1) return "joints is not one less than the links";
	if (!isObject(a.spec) || a.spec.file !== "spec.json" || !SHA.test(String(a.spec.sha256)))
		return "spec is not spec.json with its SHA-256";
	// The model's name says the verdict: nothing called asset.xml is an asset that was not verified.
	const model = a.verdict === "verified" ? "asset.xml" : "rejected.xml";
	if (!isObject(a.xml) || a.xml.file !== model || !SHA.test(String(a.xml.sha256)))
		return "xml is not the model with its SHA-256 (asset.xml when verified, rejected.xml when not)";
	if (!Number.isInteger(a.compiler) || a.compiler < 1) return "compiler is not a version";
	if (typeof a.mujoco !== "string" || !/^[\w.+-]{1,40}$/.test(a.mujoco)) return "mujoco is not a version";
	const c = a.check;
	if (!isObject(c) || !Number.isInteger(c.checks) || c.checks < 1 || !isObject(c.thresholds) || !isObject(c.tests))
		return "check is not a report";
	if (c.mujoco !== a.mujoco) return "the checks ran on another MuJoCo than the account names";
	if (Object.keys(c.tests).sort().join() !== Object.keys(TESTS).sort().join())
		return "the report's tests are not the checks'";
	const failed: string[] = [];
	for (const [name, r] of Object.entries(c.tests)) {
		if (!isObject(r) || r.part !== TESTS[name] || !isObject(r.readings)) return `the test ${name} has no result`;
		if (!["passed", "failed", "not_applicable", "not_run"].includes(r.status))
			return `the test ${name} has no result`;
		if (r.status !== "failed") continue;
		if (typeof r.reason !== "string" || !r.reason || typeof r.detail !== "string")
			return `the test ${name} failed without a reason`;
		failed.push(`${r.reason}: ${r.detail}`);
	}
	if (!Array.isArray(c.reasons) || c.reasons.join("\n") !== failed.join("\n"))
		return "the report's reasons are not its failed tests'";
	if (c.verdict !== verdictOf(c.tests)) return "the verdict is not the one its tests give";
	if (a.verdict !== c.verdict) return "the verdict disagrees with the checks";
	return undefined;
}

/**
 * An asset job's directory: `asset.json` with the spec and the model it names. Throws when `asset.json` is missing or
 * malformed, or when a file is not the one it names. `spec` is the spec's JSON as the job read it.
 */
export function readAsset(dir: string): { account: AssetAccount; spec: unknown; xml: string } {
	const file = join(dir, "asset.json");
	if (!existsSync(file)) throw new Error(`${file}: no such file (the asset job writes it last)`);
	let account: AssetAccount;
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
	const spec = JSON.parse(text) as { name: string; mount: unknown; links: unknown[] };
	if (spec.name !== account.name || spec.mount !== account.mount || spec.links.length !== account.links)
		throw new Error(`${file} is not the account of the spec beside it (the name, the mount or the links differ)`);
	return { account, spec, xml: read(account.xml.file, account.xml.sha256, "model") };
}

/** A verified asset as an `asset` record of this module; `params` say who proposed it. Refuses one that is not. */
export function assetRecord(
	dir: string,
	read: { account: AssetAccount; spec: unknown },
	params: Record<string, unknown> = {},
): Artifact<ArticulatedAsset> {
	const a = read.account;
	if (a.verdict !== "verified")
		throw new Error(`${join(dir, "asset.json")}: the asset was not verified (${a.check.reasons.join("; ")})`);
	const tests = Object.entries(a.check.tests);
	return articulatedAssetRecord(
		{
			asset: "articulated",
			format: a.format,
			name: a.name,
			mount: a.mount,
			links: a.links,
			joints: a.joints,
			spec: read.spec,
			spec_sha256: digestOf(read.spec),
			xml_sha256: a.xml.sha256,
			compiler: a.compiler,
			mujoco: a.mujoco,
			check: {
				version: a.check.checks,
				verdict: a.verdict,
				thresholds: a.check.thresholds,
				readings: Object.fromEntries(
					tests.flatMap(([n, t]) => (Object.keys(t.readings).length ? [[n, t.readings]] : [])),
				),
				not_applicable: tests.flatMap(([n, t]) => (t.status === "not_applicable" ? [n] : [])),
			},
		},
		{ pipeline: PIPELINE, params, run: dir },
	);
}

/** A verdict in a line, for a terminal. */
export const assetLine = (a: AssetAccount) =>
	`${a.verdict}: ${a.name}${a.verdict === "verified" ? `, ${a.links} links, ${a.mount}` : ` (${a.check.reasons.join("; ")})`}`;
