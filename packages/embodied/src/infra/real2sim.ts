/**
 * `infra/real2sim`: a recording of things that somebody worked on, on a table or a floor, becomes a scene of
 * reconstructed meshes. The job (`python -m pi_embodied_services.scenes.real2sim`) finds each thing's outline, shape,
 * size and place, cuts its collider, rebuilds the room, and sends the recorded grippers through the scene once more; its
 * scene spec then goes to the scene job of ./gen-scene.ts, which decides, as for any spec, whether the scene loads and
 * stands. This module holds the reader of what the job left, what makes a scene that stands no more than `partial`, and
 * the `recording` block by which a `scene` record says what it was made from.
 *
 * What came out badly is never passed over: a thing with no shape is in `left_out` with the reason, one that does not
 * fill its outlines or whose collider is not its shape is named, and so is every hold the recorded grippers lose.
 */

import { existsSync, readFileSync } from "node:fs";
import { join } from "node:path";
import { MAX_WIDE_ASSETS, type SceneAccount } from "./gen-scene.ts";
import { sha256 } from "./morphology.ts";

/** The accounts' format: the services' number (`scenes/real2sim/cli.py`). */
export const FORMAT = 1;
/** The share of its outlines a thing's shape has to fill, over all the pictures. */
export const OVERLAP = 0.75;
/** The share of a hold's seconds in which a thing tied to its gripper has to go with that or be on its recorded way. */
export const CARRIED = 0.9;

/** One thing as the job accounts for it. */
type Made = {
	prompt: string;
	kind: string;
	material: string;
	/** Its record in the asset store; null for a door or a drawer, which is part of the room's. */
	asset: string | null;
	mass_kg: number;
	mass_by: string;
	friction: number;
	size_mm: number[];
	triangles: number;
	/** Convex pieces it is bumped into by, and the gates they were measured with. */
	pieces: number;
	collider: { how: string; good: boolean; hollow_kept: number; sticks_out_mm: number; missed_share: number };
	/** How it fits the pictures: `overlap` is the share of outline and shape that is both. */
	fit: { overlap: number; pictures: number; shape_by: string; stands_on?: string | null };
	/** The gripper that had it when the recording began, else null. */
	in_hand: string | null;
	carried_by: string[];
};
type LeftOut = { name: string; why: string };
/** What a gripper had between its pads, and when; `object` is null for something the list does not name. */
type Hold = { from_s: number; to_s: number; object: string | null; role: string };

/** The job's `reconstruction.json`, as far as this side reads it. */
export type Reconstruction = {
	format: number;
	name: string;
	recording: {
		sha256: string;
		pictures: number;
		labelled: number;
		cameras: number;
		depth_from: string | null;
		up: string;
	};
	spec: { file: string; sha256: string };
	/** The scene from the recording's world, by rows. */
	scene_from_recording: number[][];
	things: Record<string, Made>;
	/** What was known better than the list of things and the stages, as it was given (`scenes/real2sim/corrections.py`); null
	 * when nothing was. */
	corrections: Record<string, unknown> | null;
	left_out: LeftOut[];
	/** The room: null where no depth shows anything near the work. */
	room: { asset: string; pieces: number } | null;
	/** By gripper; empty for a recording without one. */
	holds: Record<string, Hold[]>;
	made_with: Record<string, string | null>;
	options: Record<string, unknown>;
};

/** What was carried in one hold: seconds with the gripper by their poses, and seconds within 3 cm of the recorded way. */
type Carried = { gripper: string; thing: string; from_s: number; to_s: number; of_s: number; carried_s: number; on_its_way_s: number }; // biome-ignore format: one line
/** One run of the recorded grippers through the scene. */
type Run = {
	carried_s: number;
	on_its_way_s: number;
	held_s: number;
	holds: Carried[];
	/** How far each thing was from its recorded way, over the whole run. */
	places: { thing: string; moved: boolean; median_mm: number; end_mm: number; on_its_way: number }[];
};
/** The job's `replay.json`: what a gripper carried tied to it, and held by friction alone. */
export type Replay = { format: number; spec_sha256: string; tied: Run; friction: Run };

type Seconds = { carried_s: number; on_its_way_s: number };
/** What a `scene` record made from a recording says of it. */
export type SceneRecording = Reconstruction["recording"] & {
	scene_from_recording: number[][];
	/** Per thing, with how far it moved while the scene settled. */
	things: Record<string, Made & { moved: number | null }>;
	corrections: Record<string, unknown> | null;
	left_out: LeftOut[];
	made_with: Record<string, string | null>;
	/** Seconds in which the grippers had something, and in either run those in which it went with them and those in which
	 * it was on its recorded way; null without a gripper. */
	replay: { held_s: number; tied: Seconds; friction: Seconds } | null;
};

const SHA = /^[0-9a-f]{64}$/;
const isObject = (v: unknown): v is Record<string, unknown> => !!v && typeof v === "object" && !Array.isArray(v);
const isNumber = (v: unknown): v is number => typeof v === "number" && Number.isFinite(v);
const isShare = (v: unknown) => isNumber(v) && v >= 0 && v <= 1;
const isSeconds = (v: unknown) => isNumber(v) && v >= 0;

/** What is wrong with a `reconstruction.json`'s content, or undefined. */
export function accountError(t: unknown): string | undefined {
	const a = t as Reconstruction;
	if (!isObject(t)) return "not an object";
	if (a.format !== FORMAT) return `format is not ${FORMAT}`;
	if (typeof a.name !== "string") return "it has no name";
	const r = a.recording;
	if (!isObject(r) || !SHA.test(String(r.sha256))) return "recording is not named by its SHA-256";
	if (![r.pictures, r.labelled, r.cameras].every((n) => Number.isInteger(n) && n >= 0))
		return "recording does not count its pictures and cameras";
	if (!isObject(a.spec) || a.spec.file !== "spec.json" || !SHA.test(String(a.spec.sha256)))
		return "spec is not spec.json with its SHA-256";
	const rows = a.scene_from_recording;
	const row = (v: unknown) => Array.isArray(v) && v.length === 4 && v.every(isNumber);
	if (!Array.isArray(rows) || rows.length !== 4 || !rows.every(row)) return "scene_from_recording is not a 4x4 matrix";
	const things = isObject(a.things) ? Object.entries(a.things) : [];
	if (!things.length) return "things names nothing that was made";
	for (const [name, o] of things) {
		if (!isObject(o) || (o.asset !== null && !SHA.test(String(o.asset)))) return `${name} is no record of the store`;
		if (!isObject(o.fit) || !isShare(o.fit.overlap)) return `${name} does not say how it fits the pictures`;
		if (!isObject(o.collider) || typeof o.collider.good !== "boolean") return `${name} has no gates on its collider`;
		if (![o.mass_kg, o.friction, o.pieces].every(isNumber)) return `${name} has no mass, friction or pieces`;
	}
	if (things.filter(([, o]) => o.asset !== null).length > MAX_WIDE_ASSETS)
		return `things names more than ${MAX_WIDE_ASSETS} assets`;
	if (a.corrections !== null && !isObject(a.corrections)) return "corrections is neither null nor an object";
	const left = a.left_out;
	if (!Array.isArray(left) || left.some((g) => typeof g?.name !== "string" || typeof g.why !== "string"))
		return "left_out is not a list of things with the reason";
	if (!isObject(a.holds)) return "holds does not name the grippers";
	if (!isObject(a.made_with) || !isObject(a.options)) return "made_with or options is missing";
	return undefined;
}

/** What is wrong with a `replay.json`'s content, or undefined. */
export function replayError(t: unknown): string | undefined {
	const r = t as Replay;
	if (!isObject(t)) return "not an object";
	if (r.format !== FORMAT) return `format is not ${FORMAT}`;
	if (!SHA.test(String(r.spec_sha256))) return "spec_sha256 is no SHA-256";
	for (const way of ["tied", "friction"] as const) {
		const run = r[way];
		if (!isObject(run) || ![run.carried_s, run.on_its_way_s, run.held_s].every(isSeconds))
			return `${way} does not say how long things were carried`;
		const numbers = (h: Carried) => [h?.from_s, h?.to_s, h?.of_s, h?.carried_s, h?.on_its_way_s];
		if (!Array.isArray(run.holds) || !run.holds.every((h) => numbers(h).every(isNumber)))
			return `${way} does not list its holds`;
		if (!Array.isArray(run.places)) return `${way} does not say where the things were`;
	}
	return undefined;
}

/** A JSON file of the job's, checked. */
function read<T>(file: string, error: (t: unknown) => string | undefined): T {
	let t: unknown;
	try {
		t = JSON.parse(readFileSync(file, "utf8"));
	} catch (e) {
		throw new Error(`${file}: ${e instanceof Error ? e.message : e}`);
	}
	const wrong = error(t);
	if (wrong) throw new Error(`${file}: ${wrong}`);
	return t as T;
}

/**
 * A reconstruction's directory: its account, that the spec beside it is the one it names, and the replay when there was
 * a gripper. Throws when a file is missing or malformed, or is of another spec.
 */
export function readReconstruction(dir: string): { made: Reconstruction; replay: Replay | null } {
	const file = join(dir, "reconstruction.json");
	if (!existsSync(file)) throw new Error(`${file}: no such file (the job writes it when the scene is done)`);
	const made = read<Reconstruction>(file, accountError);
	const spec = join(dir, made.spec.file);
	if (!existsSync(spec)) throw new Error(`${spec}: no such file, though ${file} names it`);
	if (sha256(readFileSync(spec)) !== made.spec.sha256)
		throw new Error(`${spec} is not the spec ${file} names (its SHA-256 differs)`);
	const again = join(dir, "replay.json");
	if (!existsSync(again)) return { made, replay: null };
	const replay = read<Replay>(again, replayError);
	if (replay.spec_sha256 !== made.spec.sha256) throw new Error(`${again} is of another spec than ${file} names`);
	return { made, replay };
}

const percent = (share: number) => `${(100 * share).toFixed(0)}%`;

/**
 * Why a scene that stands is no more than `partial`: what has no shape, what came out badly, which holds are lost, and
 * that nobody drove the recorded grippers through it.
 */
export const shortfalls = ({ made, replay }: { made: Reconstruction; replay: Replay | null }): string[] => [
	...made.left_out.map((g) => `${g.name} is left out: ${g.why}`),
	...Object.entries(made.things).flatMap(([name, o]) => [
		...(o.fit.overlap < OVERLAP ? [`${name} fills ${percent(o.fit.overlap)} of its outlines`] : []),
		...(o.collider.good ? [] : [`the collider of ${name} is not its shape: ${percent(o.collider.hollow_kept)} of its hollows are kept, it sticks out ${o.collider.sticks_out_mm} mm, and ${percent(o.collider.missed_share)} of it is missed`]), // biome-ignore format: one line
	]),
	...(!replay && Object.keys(made.holds).length ? ["the replay was not made"] : []),
	...(replay?.tied.holds ?? [])
		.filter((h) => Math.max(h.carried_s, h.on_its_way_s) < CARRIED * h.of_s)
		.map((h) => `tied to it, ${h.thing} goes with the ${h.gripper} gripper for ${h.carried_s} s and is on its recorded way for ${h.on_its_way_s} s of the ${h.of_s} s from ${h.from_s} s on`), // biome-ignore format: one line
];

/** The `recording` block of the record of a scene made from one: the account in short. */
export function recordingOf(
	{ made, replay }: { made: Reconstruction; replay: Replay | null },
	scene: SceneAccount,
): SceneRecording {
	return {
		...made.recording,
		scene_from_recording: made.scene_from_recording,
		things: Object.fromEntries(
			Object.entries(made.things).map(([name, { prompt, kind, material, asset, mass_kg, mass_by, friction, size_mm, triangles, pieces, collider, fit, in_hand, carried_by }]) => [
				name,
				{
					prompt, kind, material, asset, mass_kg, mass_by, friction, size_mm, triangles, pieces,
					collider: { how: collider.how, good: collider.good, hollow_kept: collider.hollow_kept, sticks_out_mm: collider.sticks_out_mm, missed_share: collider.missed_share },
					fit: { overlap: fit.overlap, pictures: fit.pictures, shape_by: fit.shape_by, stands_on: fit.stands_on ?? null },
					in_hand, carried_by, moved: scene.audit.assets?.[name]?.moved ?? null,
				},
			]), // biome-ignore format: a table
		),
		corrections: made.corrections,
		left_out: made.left_out,
		made_with: made.made_with,
		replay: replay && {
			held_s: replay.tied.held_s,
			tied: { carried_s: replay.tied.carried_s, on_its_way_s: replay.tied.on_its_way_s },
			friction: { carried_s: replay.friction.carried_s, on_its_way_s: replay.friction.on_its_way_s },
		},
	}; // biome-ignore format: one object
}

/** A reconstruction for a terminal: a line per thing, what was left out, and how the recorded grippers fared. */
export function recordingText(r: SceneRecording): string {
	const lines = Object.entries(r.things).map(
		([name, o]) =>
			`  ${name}: ${o.size_mm.map((s) => s.toFixed(0)).join(" x ")} mm, ${Math.round(1000 * o.mass_kg)} g, ${o.pieces} convex ${o.pieces === 1 ? "piece" : "pieces"}, fills ${percent(o.fit.overlap)} of its outlines in ${o.fit.pictures} pictures`, // biome-ignore format: one line
	);
	for (const g of r.left_out) lines.push(`  left out ${g.name}: ${g.why}`);
	const { replay } = r;
	if (replay?.held_s)
		lines.push(`  of the ${replay.held_s} s the recorded grippers have something, it goes with them for ${replay.tied.carried_s} s tied to them and for ${replay.friction.carried_s} s by friction alone, and is on its recorded way for ${replay.tied.on_its_way_s} s and ${replay.friction.on_its_way_s} s`); // biome-ignore format: one line
	return lines.join("\n");
}
