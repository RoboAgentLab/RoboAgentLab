/**
 * `infra/real2sim`: posed depth views of things on a table or a floor, taken of a simulated scene or recorded by a depth
 * camera, become a scene of primitive bodies. The reconstruction job (`python -m
 * pi_embodied_services.scenes.reconstruct`) gives each thing the simplest upright primitive whose depth, cast into every
 * view, is the depth that was read; no model takes part and no simulator. It writes a scene spec with an account of it,
 * and the scene job of ./gen-scene.ts then decides, as for any spec, whether the scene loads and stands. This module
 * holds the reader of the reconstruction's directory, what makes a scene that stands no more than `partial`, and the
 * `views` block by which a `scene` record says what it was made from.
 *
 * What the views do not say is never filled in silently: a side no view bounds is `open`, a size that was made up is
 * `assumed`, and so are the mass and the friction, always; a thing that has no body is in `left_out` with the reason.
 */

import { existsSync, readFileSync } from "node:fs";
import { join } from "node:path";
import { MAX_BODIES, type SceneAccount } from "./gen-scene.ts";
import { sha256 } from "./morphology.ts";

/** The account's format: the services' number (`scenes/reconstruct.py`). */
export const FORMAT = 1;

/** One body as the reconstruction accounts for it. Lengths are metres. */
type Fitted = {
	name: string;
	/** The views' own name for it; null when they name nothing. */
	object: string | null;
	/** The shape and how it stands, as `standing cylinder`. */
	form: string;
	/** What it stands on, `ground` or a body; null for one that was seen to hover and is held where it was. */
	on: string | null;
	verdict: "good" | "poor";
	/** The numbers behind the verdict: the share of its pixels whose depth the scene gives, the share of the pixels it
	 * fills at which it stands in front of what was read, and the median error of the depth. */
	explained: number;
	overreach: number;
	median_error: number | null;
	/** The sides that could be a centimetre further out with no view to show it. */
	open: string[];
	/** What no view showed: `size_x` or `size_y` with how it was made up, `mass` or `density`, and `friction`. */
	assumed: Record<string, string | number>;
	/** How far it was moved, along x and y, so that it overlaps no other body. */
	moved_apart: number[];
};
/** A thing the views show that has no body: the reason in a word and in a sentence. */
type LeftOut = { name: string | null; reason: string; why: string; pixels: number };
/** The finished scene against every reading: the shares it gives, stands in front of and stands behind. */
type Check = { pixels: number; agree: number; scene_in_front: number; scene_behind: number };
/** How far the scene is from the truth, where the views came with it (a capture of a simulated scene). */
type Fidelity = {
	matched_by: "name" | "place";
	objects: {
		object: string;
		body: string;
		type: string;
		true_type: string;
		type_right: boolean;
		centre_error: number;
		iou: number;
		yaw_error_deg?: number;
		size_errors?: Record<string, number>;
		approximate: boolean;
	}[];
	missed: string[];
	unmatched: string[];
};
/** The views: of the file's bytes, its cameras, where depth and masks came from, and what was captured. */
type Views = {
	sha256: string;
	cameras: string[];
	depth_from: string;
	ids_from: string;
	source?: Record<string, unknown>;
};

/** A reconstruction's `reconstruction.json`, as far as this side reads it. */
export type Reconstruction = {
	format: number;
	fitted: boolean;
	views: Views;
	spec: { file: string; sha256: string };
	/** From the frame the cameras are posed in to the scene's, by rows. */
	scene_from_source: number[][];
	objects: Fitted[];
	left_out: LeftOut[];
	check: Check;
	fidelity?: Fidelity;
	options: Record<string, unknown>;
	constants: Record<string, unknown>;
};

/** What a `scene` record made from views says of them. */
export type SceneViews = Views & {
	scene_from_source: number[][];
	/** Per body, with how far it moved while the scene settled. */
	objects: (Fitted & { moved: number | null })[];
	left_out: LeftOut[];
	check: Check;
	fidelity?: Fidelity;
};

const SHA = /^[0-9a-f]{64}$/;
const isObject = (v: unknown): v is Record<string, unknown> => !!v && typeof v === "object" && !Array.isArray(v);
const isShare = (v: unknown) => typeof v === "number" && v >= 0 && v <= 1;
const isWords = (v: unknown): v is string[] => Array.isArray(v) && v.every((w) => typeof w === "string");

/** What is wrong with a `reconstruction.json`'s content, or undefined. */
export function accountError(t: unknown): string | undefined {
	const a = t as Reconstruction;
	if (!isObject(t)) return "not an object";
	if (a.format !== FORMAT) return `format is not ${FORMAT}`;
	// A scene somebody else wrote was only scored against the views: there is no spec to hand on.
	if (a.fitted !== true) return "it scores a scene and reconstructs none";
	if (!isObject(a.views) || !SHA.test(String(a.views.sha256)) || !isWords(a.views.cameras) || !a.views.cameras.length)
		return "views does not name the file's SHA-256 and its cameras";
	if (typeof a.views.depth_from !== "string" || typeof a.views.ids_from !== "string")
		return "views does not say where the depth and the masks came from";
	if (a.views.source !== undefined && !isObject(a.views.source)) return "views.source is not an object";
	if (!isObject(a.spec) || a.spec.file !== "spec.json" || !SHA.test(String(a.spec.sha256)))
		return "spec is not spec.json with its SHA-256";
	const rows = a.scene_from_source;
	if (
		!Array.isArray(rows) ||
		rows.length !== 4 ||
		rows.some((r) => !Array.isArray(r) || r.length !== 4 || !r.every(Number.isFinite))
	)
		// biome-ignore format: one line
		return "scene_from_source is not a 4x4 matrix";
	if (!Array.isArray(a.objects) || !a.objects.length || a.objects.length > MAX_BODIES)
		return `objects is not a list of 1 to ${MAX_BODIES} bodies`;
	for (const o of a.objects) {
		if (!isObject(o) || typeof o.name !== "string" || typeof o.form !== "string")
			return "a body has no name or shape";
		if (o.verdict !== "good" && o.verdict !== "poor") return `${o.name} has no verdict`;
		if (!isShare(o.explained) || !isShare(o.overreach)) return `${o.name} has no numbers behind its verdict`;
		if (!isWords(o.open) || !isObject(o.assumed)) return `${o.name} does not say what the views left open`;
	}
	if (new Set(a.objects.map((o) => o.name)).size !== a.objects.length) return "two bodies have one name";
	if (
		!Array.isArray(a.left_out) ||
		a.left_out.some((g) => !isObject(g) || typeof g.reason !== "string" || typeof g.why !== "string")
	)
		// biome-ignore format: one line
		return "left_out is not a list of things with the reason";
	if (!isObject(a.check) || !isShare(a.check.agree)) return "check does not say how much of the views the scene gives";
	if (a.fidelity !== undefined && (!isObject(a.fidelity) || !Array.isArray(a.fidelity.objects)))
		return "fidelity is not a comparison per object";
	if (!isObject(a.options) || !isObject(a.constants)) return "options or constants is missing";
	return undefined;
}

/**
 * A reconstruction's directory: its account, and that the spec beside it is the one it names. Throws when the account is
 * missing or malformed, or the spec is another.
 */
export function readReconstruction(dir: string): Reconstruction {
	const file = join(dir, "reconstruction.json");
	if (!existsSync(file)) throw new Error(`${file}: no such file (the reconstruction job writes it last)`);
	let account: Reconstruction;
	try {
		account = JSON.parse(readFileSync(file, "utf8"));
	} catch (e) {
		throw new Error(`${file}: ${e instanceof Error ? e.message : e}`);
	}
	const wrong = accountError(account);
	if (wrong) throw new Error(`${file}: ${wrong}`);
	const spec = join(dir, account.spec.file);
	if (!existsSync(spec)) throw new Error(`${spec}: no such file, though ${file} names it`);
	if (sha256(readFileSync(spec)) !== account.spec.sha256)
		throw new Error(`${spec} is not the spec ${file} names (its SHA-256 differs)`);
	return account;
}

const percent = (share: number) => `${(100 * share).toFixed(1)}%`;

/**
 * Why a scene that stands is no more than `partial`: each body that explains its pixels poorly, and each thing the views
 * name that has no body. What has no name in the views (a wall, a robot's arm) was never asked about.
 */
export const shortfalls = (a: Reconstruction): string[] => [
	...a.objects
		.filter((o) => o.verdict === "poor")
		.map((o) => `${o.name}, a ${o.form}, explains its pixels poorly: ${percent(o.explained)} of them within 1 cm`),
	...a.left_out.filter((g) => g.name !== null).map((g) => `${g.name} is left out: ${g.why}`),
];

/** The digests of the files the views say they were taken of: a compiled scene's, or those of an environment's kwargs. */
export function capturedFrom(a: Reconstruction): string[] {
	const { scene, env } = (a.views.source ?? {}) as { scene?: { sha256?: string }; env?: { assets?: object } };
	return [scene?.sha256, ...Object.values(env?.assets ?? {})].filter((d) => typeof d === "string");
}

/** The `views` block of the record of a scene made from views: the account in short, with how far each body settled. */
export function viewsOf(a: Reconstruction, scene: SceneAccount): SceneViews {
	const { sha256, cameras, depth_from, ids_from, source } = a.views;
	return {
		sha256,
		cameras,
		depth_from,
		ids_from,
		...(source ? { source } : {}),
		scene_from_source: a.scene_from_source,
		objects: a.objects.map(
			({ name, object, form, on, verdict, explained, overreach, median_error, open, assumed, moved_apart }) => ({
				name,
				object,
				form,
				on,
				verdict,
				explained,
				overreach,
				median_error,
				open,
				assumed,
				moved_apart,
				moved: scene.audit.bodies?.[name]?.moved ?? null,
			}),
		),
		left_out: a.left_out.map(({ name, reason, why, pixels }) => ({ name, reason, why, pixels })),
		check: a.check,
		...(a.fidelity ? { fidelity: a.fidelity } : {}),
	};
}

/** A reconstruction for a terminal: a line per body, what was left out, and how much of the views the scene gives. */
export function viewsText(v: SceneViews): string {
	const lines = v.objects.map((o) => {
		const made = Object.entries(o.assumed).map(([k, x]) => `${k} ${x}`);
		const open = o.open.length ? `; open at ${o.open.join(", ")}` : "";
		return `  ${o.name}: ${o.form}, ${o.verdict} (${percent(o.explained)} of its pixels within 1 cm)${open}; assumed ${made.join(", ")}`;
	});
	// What has no name in the views is known by its size in them.
	for (const g of v.left_out) lines.push(`  left out ${g.name ?? `a group of ${g.pixels} pixels`}: ${g.why}`);
	lines.push(`  the scene gives ${percent(v.check.agree)} of the views' depth within 1 cm`);
	const f = v.fidelity;
	if (f?.objects.length) {
		const right = f.objects.filter((o) => o.type_right).length;
		const far = 1000 * Math.max(...f.objects.map((o) => o.centre_error));
		const least = Math.min(...f.objects.map((o) => o.iou));
		lines.push(`  against the truth: ${right} of ${f.objects.length + f.missed.length} the right shape, centres within ${far.toFixed(1)} mm, overlap at least ${least.toFixed(2)}`); // biome-ignore format: one line
	}
	return lines.join("\n");
}
