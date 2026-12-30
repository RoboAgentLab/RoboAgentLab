/**
 * What a session keeps of its camera views (services `spatial/`): a voxel map, a graph of the objects seen, the pose
 * of known shapes, and points followed from view to view.
 *
 *   pi -e packages/embodied/src/robots/libero --detector grounding-dino+sam3 --spatial map,graph
 *
 * `--spatial` names the parts, comma-separated:
 * - `map`     `query_voxel_map`: free, occupied and never seen space, with the detections' names (`obs/map`, `mem/map`);
 * - `graph`   `view_objects`: objects of the detections over the views, with on / in / near (`obs/scene_graph`);
 * - `pose`    `estimate_pose`: a shape of --object-models registered to a mask's depth (`obs/pose6d`);
 * - `points`  `track_points`: image points followed by optical flow (`obs/tracker`).
 *
 * `update_spatial` takes in what the cameras show now; nothing is taken in by itself. It comes with every part but
 * `pose`, which looks at the current observation only.
 *
 * All of it is computed from camera pictures, depth and the detections' masks by the env server, over the frames its
 * detection ids are cut from (services utils/perception.py), and every answer says so (`source`). None of it reads the
 * simulator's state. It needs each camera's pose in the robot's world frame, so it runs on the robots of `POSED`.
 *
 * Records: `spatial` in the result (the parts, the voxel, digests of the loaded map and the shapes, calls, errors);
 * `context_version.spatial_digest`, the same without the counts, which the evaluation report compares in place of the
 * paths. Without the flag none of this exists.
 */

import { createHash } from "node:crypto";
import { existsSync } from "node:fs";
import { resolve } from "node:path";
import type { ExtensionAPI } from "@earendil-works/pi-coding-agent";
import { type TSchema, Type } from "typebox";
import { SPATIAL_OFF, SPATIAL_PATHS } from "../infra/params.ts";
import { type Json, message, round, toolResult } from "../robot.ts";
import { StringEnum } from "../string-enum.ts";
import type { DetectionRig } from "./detections.ts";
import { mountedRig } from "./detector.ts";

export const PARTS = ["map", "graph", "pose", "points"] as const;
export type Part = (typeof PARTS)[number];
/** The robots whose env server gives the perception view a camera pose beside the depth and its calibration. */
export const POSED: readonly string[] = ["libero", "robosuite", "metaworld", "genesis", "robodojo", "robolab"];
export const QUESTIONS = ["summary", "at", "where", "unseen", "nearest_free"] as const;

const flag = (pi: ExtensionAPI, name: string) => String(pi.getFlag(name) ?? "").trim();

/** The parts `--spatial` names, in PARTS' order; an unknown one throws. */
export function spatialParts(pi: ExtensionAPI): Part[] {
	const v = flag(pi, "spatial");
	if (!v) return [];
	const named = v.split(",").map((p) => p.trim());
	const bad = named.find((p) => !(PARTS as readonly string[]).includes(p));
	if (bad !== undefined) throw new Error(`--spatial ${v}: a comma-separated list of ${PARTS.join(", ")}`);
	return PARTS.filter((p) => named.includes(p));
}

export function registerSpatialFlags(pi: ExtensionAPI) {
	pi.registerFlag("spatial", {
		type: "string",
		default: SPATIAL_OFF.spatial,
		description:
			"What is kept of the camera views, comma-separated: map (voxels: free, occupied, unseen), graph (objects and their relations), pose (known shapes, --object-models), points (followed by optical flow); off when empty",
	});
	pi.registerFlag("map-voxel", {
		type: "string",
		default: SPATIAL_OFF["map-voxel"],
		description: "--spatial map: a voxel's edge in m",
	});
	pi.registerFlag("map-bounds", {
		type: "string",
		default: SPATIAL_OFF["map-bounds"],
		description:
			"--spatial map: x0,y0,z0,x1,y1,z1 (world, m), the box the map covers; it grows with the views when empty",
	});
	pi.registerFlag("map-load", {
		type: "string",
		default: SPATIAL_OFF["map-load"],
		description: "--spatial map: a saved map (.npz) every episode starts with",
	});
	pi.registerFlag("map-save", {
		type: "string",
		default: SPATIAL_OFF["map-save"],
		description: "--spatial map: where the map is written after each update",
	});
	pi.registerFlag("object-models", {
		type: "string",
		default: SPATIAL_OFF["object-models"],
		description:
			"--spatial pose: a folder of known shapes in metres (.stl, .obj, or .npy points [N, 3]), named by their files",
	});
}

/** Why the flags do not go together, else undefined. */
function clash(pi: ExtensionAPI, parts: Part[]): string | undefined {
	const given = (names: string[]) => names.find((n) => flag(pi, n) !== SPATIAL_OFF[n] && flag(pi, n) !== "");
	if (!parts.includes("map")) {
		const f = given(["map-voxel", "map-bounds", "map-load", "map-save"]);
		if (f) return `--${f} goes with --spatial map`;
	}
	if (parts.includes("pose") !== (flag(pi, "object-models") !== ""))
		return parts.includes("pose")
			? "--spatial pose needs --object-models, a folder of known shapes"
			: "--object-models goes with --spatial pose";
	const voxel = Number(flag(pi, "map-voxel") || SPATIAL_OFF["map-voxel"]);
	if (!(voxel > 0 && Number.isFinite(voxel))) return `--map-voxel ${flag(pi, "map-voxel")}: a length in m`;
	const bounds = flag(pi, "map-bounds");
	if (bounds) {
		const v = bounds.split(",").map((x) => (x.trim() ? Number(x) : Number.NaN));
		if (v.length !== 6 || !v.every(Number.isFinite) || [0, 1, 2].some((i) => v[i] >= v[i + 3]))
			return `--map-bounds ${bounds}: x0,y0,z0,x1,y1,z1 in m, the low corner first`;
	}
	for (const n of ["map-load", "object-models"])
		if (flag(pi, n) && !existsSync(resolve(flag(pi, n)))) return `--${n} ${flag(pi, n)}: no such file or folder`;
	return undefined;
}

/** The env server arguments for `--spatial`: none without it. */
export function spatialArgs(pi: ExtensionAPI): string[] {
	const parts = spatialParts(pi);
	if (!parts.length) return [];
	const why = clash(pi, parts);
	if (why) throw new Error(why);
	const out = ["--spatial", parts.join(",")];
	if (parts.includes("map")) out.push("--map-voxel", flag(pi, "map-voxel") || SPATIAL_OFF["map-voxel"]);
	// `=`: a bound may begin with a minus sign.
	if (flag(pi, "map-bounds")) out.push(`--map-bounds=${flag(pi, "map-bounds").replace(/\s+/g, "")}`);
	for (const n of SPATIAL_PATHS) if (flag(pi, n)) out.push(`--${n}`, resolve(flag(pi, n)));
	return out;
}

/** What the env server says it keeps (`capabilities.perception.spatial`). */
export type SpatialCaps = {
	parts: string[];
	cameras?: string[];
	voxel?: number;
	bounds?: number[][] | null;
	/** sha256 of the map it starts each episode with. */
	loaded?: string | null;
	pose?: string;
	/** The shapes by name, with the sha256 of each file. */
	models?: Record<string, string>;
};

const CAPS = new WeakMap<ExtensionAPI, SpatialCaps>();

/** The env server keeps what the flag names, else this throws and the robot does not start. */
export function checkSpatial(pi: ExtensionAPI, caps: SpatialCaps | undefined): void {
	CAPS.delete(pi);
	const wanted = spatialParts(pi).join(",");
	const has = (caps?.parts ?? []).join(",");
	if (wanted !== has)
		throw new Error(
			wanted
				? `--spatial ${wanted}: the env server was started ${has ? `with --spatial ${has}` : "without --spatial"}`
				: `the env server runs --spatial ${has}, which this run does not ask for`,
		);
	if (caps && wanted) CAPS.set(pi, caps);
}

/** Numbers to a tenth of a millimetre: what a planner reads, not what is kept. */
const plain = (v: unknown): unknown => {
	if (typeof v === "number") return Number.isInteger(v) ? v : round(v, 4);
	if (Array.isArray(v)) return v.map(plain);
	if (v && typeof v === "object" && Object.getPrototypeOf(v) === Object.prototype)
		return Object.fromEntries(Object.entries(v).map(([k, x]) => [k, plain(x)]));
	return v;
};

export type SpatialTool = { name: string; method: string; description: string; parameters: TSchema };

/** The tools of the parts, for a robot's cameras and the shapes its env server read. */
export function spatialTools(parts: readonly Part[], cameras: readonly string[], shapes: readonly string[] = []) {
	const has = (p: Part) => parts.includes(p);
	const names = cameras as unknown as [string, ...string[]];
	const point = (description: string) => Type.Array(Type.Number(), { minItems: 3, maxItems: 3, description });
	const text = (description: string) => Type.Optional(Type.String({ description }));
	const ids = (description: string) => Type.Optional(Type.Array(Type.String(), { description }));
	const out: SpatialTool[] = [];
	if (has("map") || has("graph") || has("points")) {
		const takes = [
			...(has("map") ? ["the voxel map (free, occupied and never seen space)"] : []),
			...(has("graph") ? ["the objects of the current detections"] : []),
			...(has("points") ? ["the points followed on those cameras"] : []),
		];
		out.push({
			name: "update_spatial",
			method: "env.update_spatial",
			description: `Look with one or more cameras now and take in what they show: ${takes.join("; ")}. Nothing is taken in by itself: call it when a view shows something new, and again after things moved.${
				has("map") || has("graph")
					? " Detect with masks first: the current detections (all but the rejected, or `ids`) name what is seen. Put the robot's own hand in `ignore_ids` when it is in the picture."
					: ""
			}`,
			parameters: Type.Object({
				cameras: Type.Optional(
					Type.Array(StringEnum(names), { minItems: 1, description: `Default: ${cameras[0]}` }),
				),
				...(has("map") || has("graph")
					? {
							ids: ids("Only these detections of the current observation"),
							ignore_ids: ids("Detections whose pixels are left out"),
						}
					: {}),
			}),
		});
	}
	if (has("map"))
		out.push({
			name: "query_voxel_map",
			method: "env.query_map",
			description:
				"Ask the voxel map built with update_spatial. summary: its extent and names. at: what is at `point`. where: the places of `label`. unseen: how much of `region` no view has shown, and where to look. nearest_free: the place nearest to `point` where a box of `size` meets only space seen free (`supported`: with something right below it). Positions are in the robot's world frame, in m. It is made from camera depth: a thing moved since its last view is still where it was seen.",
			parameters: Type.Object({
				ask: StringEnum(QUESTIONS as unknown as [string, ...string[]]),
				point: Type.Optional(point("[x, y, z], for at and nearest_free")),
				label: text("For where: a detection's name"),
				size: Type.Optional(point("For nearest_free: the box's full edges (default one voxel)")),
				region: Type.Optional(
					Type.Array(point("a corner"), {
						minItems: 2,
						maxItems: 2,
						description: "For unseen and nearest_free: [low corner, high corner]",
					}),
				),
				supported: Type.Optional(
					Type.Boolean({ description: "For nearest_free: on top of something (default false)" }),
				),
			}),
		});
	if (has("graph"))
		out.push({
			name: "view_objects",
			method: "env.view_objects",
			description:
				"The objects seen so far, from the detections update_spatial took in: name, type, position (the middle of the box around the seen points), size, confidence, last_seen (the number of the view), state, and the relations [child, on | in | near, parent], all by geometry. `state`: seen; unnamed (something is still there, no detection names it); hidden behind something; gone (the camera saw through its place). With `name`, where that object was at each view and whether it is lost.",
			parameters: Type.Object({
				types: Type.Optional(Type.Array(Type.String(), { description: "Only these types (default: all)" })),
				name: text("One object's track, e.g. red_mug_1"),
			}),
		});
	if (has("pose"))
		out.push({
			name: "estimate_pose",
			method: "env.estimate_pose",
			description:
				"The position and orientation of a known shape in one mask of the current observation, by fitting the shape to the mask's depth. `fit` is the share of the seen points on the shape, `clash` the share of the shape that would stand where the camera saw through, `shown` how much of it was seen. It refuses with a reason: few_points; poor_fit; symmetric (the turns in `candidates` look the same; any_of_symmetric=true takes one); ambiguous (the seen side fits several ways: look from elsewhere). It says how the shape lies, not that the object is this shape.",
			parameters: Type.Object({
				id: Type.String({ description: "A detection with a mask of the current observation (d3)" }),
				model: shapes.length
					? StringEnum(shapes as unknown as [string, ...string[]], { description: "The known shape" })
					: Type.String({ description: "The known shape's name" }),
				above_z: Type.Optional(
					Type.Number({ description: "World z of what the object stands on: no part lies below it" }),
				),
				any_of_symmetric: Type.Optional(Type.Boolean({ description: "Default false" })),
			}),
		});
	if (has("points"))
		out.push({
			name: "track_points",
			method: "env.track_points",
			description:
				"Follow points of a camera's current picture: give `points` [[row, col], ...] to start. update_spatial then moves them along; call this without `points` for where they are now (pixel, world position, state), or with `name` for one point's track. A point is lost when the picture no longer matches it, and found again when it does.",
			parameters: Type.Object({
				points: Type.Optional(
					Type.Array(Type.Array(Type.Number(), { minItems: 2, maxItems: 2 }), { minItems: 1, maxItems: 64 }),
				),
				camera: Type.Optional(StringEnum(names, { description: `Default ${cameras[0]}` })),
				name: text("One followed point (p1)"),
			}),
		});
	return out;
}

const MODULES: Record<Part, string[]> = {
	map: ["obs/map:voxels", "mem/map:voxels"],
	graph: ["obs/scene_graph:detections"],
	pose: ["obs/pose6d:registration"],
	points: ["obs/tracker:optical-flow"],
};

export function spatial(
	pi: ExtensionAPI,
	o: {
		robot: string;
		/** Run while holding the robot. */
		exclusive: <T>(signal: AbortSignal | undefined, run: () => Promise<T>) => Promise<T>;
		/** The record of the ids that expired (./detections.ts `detectionReport`). */
		report: (rig: DetectionRig) => { expired: (tool: string, res: Json) => void };
	},
) {
	let registered = "";
	let calls: Record<string, number> = {};
	let errors = 0;
	const caps = () => (flag(pi, "spatial") ? CAPS.get(pi) : undefined);

	function describe(): Json | undefined {
		const c = caps();
		if (!c) return undefined;
		const { cameras: _cameras, ...rest } = c;
		return rest;
	}

	pi.on("session_start", () => {
		calls = {};
		errors = 0;
	});

	return {
		/** Why the robot must not start with these flags, else undefined. */
		configError(): string | undefined {
			let parts: Part[];
			try {
				parts = spatialParts(pi);
			} catch (err) {
				return message(err);
			}
			// Without --spatial the other flags do nothing: one that is given is a mistake.
			const why = clash(pi, parts);
			if (why || !parts.length) return why;
			if (!mountedRig(pi)) return "--spatial: this robot has no detection tools beside which it runs";
			if (!POSED.includes(o.robot))
				return `--spatial: the camera poses of ${o.robot} do not reach its perception; it runs on ${POSED.join(", ")}`;
			const pure = (f: string) => [true, "true", "pure"].includes(pi.getFlag(f) as string);
			const mode = ["mm", "units", "code"].find(pure);
			return mode
				? `--spatial cannot run in pure --${mode} mode (its tools are not mounted there)${mode === "mm" ? "" : `; use --${mode}=both`} or drop it`
				: undefined;
		},
		/** The tools to activate (none by default); registered at the first start that asks for them. */
		tools(): string[] {
			const c = caps();
			const rig = mountedRig(pi);
			if (!c || !rig) return [];
			const cameras = rig.cameras.length ? rig.cameras : (c.cameras ?? []);
			const list = spatialTools(spatialParts(pi), cameras, Object.keys(c.models ?? {}));
			const key = JSON.stringify(list);
			if (registered !== key) {
				registered = key;
				const { expired } = o.report(rig);
				for (const d of list)
					pi.registerTool({
						name: d.name,
						label: d.name,
						description: d.description,
						parameters: d.parameters,
						executionMode: "sequential",
						async execute(_id, p, signal, _onUpdate, ctx) {
							calls[d.name] = (calls[d.name] ?? 0) + 1;
							try {
								const res = await o.exclusive(signal, () => rig.call(d.method, p as Json, 300_000));
								expired(d.name, res);
								const { matrix: _matrix, ...rest } = res;
								return toolResult(plain(rest) as Json);
							} catch (err) {
								if ((signal ?? ctx.signal)?.aborted) throw err;
								errors++;
								return toolResult({ error: message(err) });
							}
						},
					});
			}
			return list.map((d) => d.name);
		},
		/** The modules the parts stand for (../infra/modules/run.ts). */
		modules: (): string[] => (caps() ? spatialParts(pi).flatMap((p) => MODULES[p]) : []),
		/** `context_version.spatial_digest`; undefined without the flag. */
		digest(): string | undefined {
			const d = describe();
			return d && createHash("sha256").update(JSON.stringify(d)).digest("hex");
		},
		/** The result's `spatial`; none without the flag. */
		result(): Json {
			const d = describe();
			return d ? { spatial: { ...d, calls: { ...calls }, errors } } : {};
		},
	};
}
