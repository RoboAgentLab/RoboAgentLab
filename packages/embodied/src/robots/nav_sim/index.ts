/**
 * The navigation robot for pi: one ObjectNav or PointNav episode in a simulated home (env/nav-sim).
 *
 *   pi -e packages/embodied/src/robots/nav_sim --task objectnav --scene FloorPlan_Train1_1 --seed 0
 *   pi -e packages/embodied/src/robots/nav_sim --task objectnav --scene FloorPlan_Val2_3 --target Television
 *   pi -e packages/embodied/src/robots/nav_sim --task pointnav --scene FloorPlan_Train5_2 --seed 3
 *   pi -e packages/embodied/src/robots/nav_sim --scene FloorPlan_Train1_1 --code=true    (run_code over the same primitives)
 *
 * The simulator is AI2-THOR (services/.../robots/nav_sim/ai2thor_env.py; the run records `env/ai2-thor`): RoboTHOR's
 * LoCoBot in a RoboTHOR scene (`FloorPlan_Train*`, `FloorPlan_Val*`), iTHOR's agent in the others. The episode is
 * drawn from `--seed`: the start, the heading, and ObjectNav's target type unless `--target` names it. The planner
 * sees the camera's RGB image and the pose relative to the start, and acts through `move_ahead`, `turn`, `tilt_camera` and
 * `stop_here` (../../primitives/manifests/nav_sim.json; the env server reads it too). `stop_here` ends the episode and the
 * simulator judges success there: a target of the type in view within 1 m (ObjectNav), within 0.2 m of the goal
 * (PointNav). The result records SPL, the length of the path taken and of the shortest path, and the shortest
 * distance left to the goal, none of which the planner or a program sees.
 *
 * The env server (services/.../robots/nav_sim/env_server.py) runs in the deployment's `python.nav_sim`, else
 * $PI_EMBODIED_NAV_PYTHON (services/setup.sh nav-sim).
 */

import { tmpdir } from "node:os";
import { join } from "node:path";
import type { ExtensionAPI } from "@earendil-works/pi-coding-agent";
import { Type } from "typebox";
import { simDistil } from "../../capabilities/explore.ts";
import { python, servicesDir } from "../../infra/config.ts";
import { trackFlags } from "../../infra/params.ts";
import { encodePng } from "../../infra/png.ts";
import type { NdArray, RpcClient } from "../../infra/rpc.ts";
import { template } from "../../planner/context-version.ts";
import { attach, defineRobot, type Json } from "../../robot.ts";
import { StringEnum } from "../../string-enum.ts";

const SYSTEM = template(new URL("./SYSTEM.md", import.meta.url));
const EXPLORE = template(new URL("./explore.md", import.meta.url));

/** The navigation tasks (`--task`; ai2thor_env TASKS). */
export const TASKS = ["objectnav", "pointnav"] as const;
/** The tools a run starts with (code mode and exploration add theirs). */
export const TOOLS = ["view_env_state", "move_ahead", "turn", "tilt_camera", "stop_here", "finish"] as const;
/** The tools that act: each runs one or more of the episode's discrete actions on the env server. */
const NAV_TOOLS = ["move_ahead", "turn", "tilt_camera", "stop_here"] as const;
/** The tools of `--nav-map`: the floor map the episode's depth frames built, and the walk to a point of it. */
export const MAP_TOOLS = ["view_map", "go_to"] as const;
/** The tool of `--nav-scene-graph`: the objects the camera has shown, from the simulator's segmentation. */
export const GRAPH_TOOL = "view_scene_graph";
/** The tool of `--nav-scan`: a planar range scan read from the depth frame, over the camera's field of view only. */
export const SCAN_TOOL = "view_scan";
/** The module of `--nav-scan`, which view_scan's manifest entry provides and every observation's `state.scan` carries. */
export const SCAN_MODULE = "obs/lidar:depth_scan";
/** The tool of `--nav-back-project`: where a pixel of the current image is, from the depth frame. */
export const PROJECT_TOOL = "back_project";
/** The simulators' env modules, by the backend the env server reports. */
const ENV_MODULES: Record<string, string> = { ai2thor: "env/ai2-thor" };

type Meta = {
	task: string;
	scene: string;
	/** The episode's target type ("" for PointNav). */
	target: string;
	seed: number;
	instruction: string;
	cameras: string[];
	env_max_steps: number | null;
	success_doc: string;
	success_distance: number;
	step_m: number;
	turn_deg: number;
	look_deg: number;
	backend: string;
	simulator: string | null;
	/** The env server keeps the floor map (`--map`). */
	map?: boolean;
	/** The env server keeps the scene graph (`--scene-graph`). */
	scene_graph?: boolean;
	/** The env server reads a range scan from each depth frame (`--scan`). */
	scan?: boolean;
	/** The env server says where a pixel is (`--back-project`). */
	back_project?: boolean;
};
/** One observation (the gym bridge's packet): the numbers, the episode's flags, the camera image. */
type Packet = {
	state: Json;
	env_steps: number;
	success: boolean;
	success_known: boolean;
	terminated: boolean;
	truncated: boolean;
	ended: string | null;
	info: Json;
	images?: Record<string, NdArray>;
};
/** What a navigation call reports; `go_to` adds whether it arrived, where it is, the cell it aimed at and its plans. */
type Outcome = {
	executed: number;
	stopped?: string;
	info: Json;
	arrived?: boolean;
	at?: Json;
	goal?: Json | null;
	plans?: number;
};
type Moved = [Packet, (number | null)[], boolean, boolean, Outcome];
/** The floor map (env_server `nav_map`): its numbers and its picture from above. */
type FloorMap = { image: NdArray } & Record<string, unknown>;
/**
 * A planar range scan (env_server `scan`, services/.../robots/nav_sim/scan.py): ranges over the camera's horizontal field
 * of view, angles in degrees right of the heading, null where nothing is within `max_range_m`. `body` is the robot's
 * own base the ranges leave out (the LoCoBot's; null: nothing was). `ahead_m` is the robot's path: the nearest distance
 * along the heading of the depth points at most 0.2 m to its side (null: none), read from the points, not the beams,
 * so the same whatever `beams`; `blind_m` is how far ahead no height of the band is in view (null: none within
 * `max_range_m`); `low_m` the lowest height above the floor in view 0.35 m ahead (null: no band height there); `status`
 * is read from `ahead_m` (blocked within 0.35 m, slow within 0.5 m), unknown while `blind_m` is null or beyond 0.35 m.
 * Observations carry the summary (`sectors` to `status`) as `state.scan`.
 */
export type Scan = {
	angles_deg: number[];
	ranges_m: (number | null)[];
	fov_deg: number;
	max_range_m: number;
	band_m: [number, number];
	body: { radius_m: number; top_m: number } | null;
	source: "depth";
	step: number;
	sectors: { from_deg: number; to_deg: number; min_m: number | null }[];
	nearest: { range_m: number; angle_deg: number } | null;
	ahead_m: number | null;
	blind_m: number | null;
	low_m: number | null;
	status: "clear" | "slow" | "blocked" | "unknown";
};
/** The episode's record (env_server `nav_metrics`). */
export type Metrics = {
	success: boolean;
	spl: number;
	path_length: number;
	shortest_path_length: number;
	distance_to_goal: number | null;
};

/** The memory cell of an episode: task, scene and seed. */
export const cellTag = (task: string, scene: string, seed: string) =>
	`nav_${task}_${scene.replace(/[^\w.-]+/g, "_")}_s${seed}`;

/** Numbers rounded for the planner's text. */
function rounded(v: unknown): unknown {
	if (typeof v === "number") return Number.isInteger(v) ? v : Number(v.toPrecision(5));
	if (Array.isArray(v)) return v.map(rounded);
	if (v && typeof v === "object") return Object.fromEntries(Object.entries(v).map(([k, x]) => [k, rounded(x)]));
	return v;
}

export default function navSim(pi: ExtensionAPI) {
	// Every flag this robot registers is tracked: numbers fail closed, the result records them (../../infra/params.ts).
	trackFlags(pi);
	const flag = (name: string, fallback: string) => String(pi.getFlag(name) ?? fallback);
	pi.registerFlag("task", {
		type: "string",
		default: "objectnav",
		description: `The navigation task: ${TASKS.join(" or ")}`,
	});
	pi.registerFlag("scene", {
		type: "string",
		default: "FloorPlan_Train1_1",
		description: "The AI2-THOR scene (RoboTHOR: FloorPlan_Train1_1 .. FloorPlan_Val3_5; iTHOR: FloorPlan1 ..)",
	});
	pi.registerFlag("target", {
		type: "string",
		default: "",
		description: "ObjectNav's target type, e.g. Television (default: drawn from the seed)",
	});
	pi.registerFlag("seed", { type: "string", default: "0", description: "The episode's seed" });
	pi.registerFlag("nav-max-steps", {
		type: "string",
		default: "500",
		description: "End the episode after this many actions",
	});
	pi.registerFlag("nav-map", {
		type: "boolean",
		default: false,
		description:
			"Keep a floor map built from the depth frames: view_map shows it with its frontiers, go_to walks its shortest path to a point",
	});
	pi.registerFlag("nav-scene-graph", {
		type: "boolean",
		default: false,
		description:
			"Keep a graph of the objects the camera has shown, with positions and what rests on what, from the simulator's segmentation (ground truth about what was seen): view_scene_graph",
	});
	pi.registerFlag("nav-scan", {
		type: "boolean",
		default: false,
		description:
			"Read a planar range scan from each depth frame, over the camera's field of view only (not 360 degrees): view_scan gives the ranges, every observation the summary as state.scan",
	});
	pi.registerFlag("nav-back-project", {
		type: "boolean",
		default: false,
		description:
			"Add back_project: where a pixel of the current image is, in the pose's metres, from the depth frame",
	});
	pi.registerFlag("env-url", {
		type: "string",
		description: "Attach to a running env server instead of starting one",
	});

	let env: RpcClient;
	let packet: Packet;
	let meta: Meta;
	let metrics: Metrics | undefined;
	const mapOn = () => pi.getFlag("nav-map") === true;
	const graphOn = () => pi.getFlag("nav-scene-graph") === true;
	const scanOn = () => pi.getFlag("nav-scan") === true;
	const projectOn = () => pi.getFlag("nav-back-project") === true;

	const robot = defineRobot(pi, {
		name: "nav_sim",
		// Tools and code primitives: ../../primitives/manifests/nav_sim.json (the env server reads it too).
		manifest: "nav_sim",
		// `nav_map`: the map tools and primitives, under --nav-map.
		// `scene_graph`: the graph of seen objects, under --nav-scene-graph.
		// `lidar`: the range scan of the depth frames, under --nav-scan.
		// `back_project`: a pixel's place, under --nav-back-project.
		capabilities: (c) =>
			(c === "nav_map" && mapOn()) ||
			(c === "scene_graph" && graphOn()) ||
			(c === "lidar" && scanOn()) ||
			(c === "back_project" && projectOn()),
		// The simulator under the navigation contract, as the env server reports it.
		envModules: () => (meta && ENV_MODULES[meta.backend] ? [ENV_MODULES[meta.backend]] : []),
		// The scan's summary rides in every observation under --nav-scan, whether or not view_scan is a tool or a
		// primitive of the run's code tier (the start refused a server that disagrees with the flag).
		observes: () => (scanOn() ? [SCAN_MODULE] : []),
		task: ["task", "scene", "target", "seed"],
		keepImages: 4,
		video: true,
		// The env server's code.api (from the manifest), recorded per episode.
		codeApi: () => env,
		// No corpus is published: memory is what exploration writes locally, one cell per task, scene and seed.
		memory: {
			cell: () => ({
				tag: cellTag(robot.task.task, robot.task.scene, robot.task.seed),
				reference: cellTag(robot.task.task, robot.task.scene, "0"),
			}),
			primitives: [...NAV_TOOLS, "go_to"],
			published: false,
		},
		explore: {
			reset: async (result, _ctx, signal) => {
				const [p] = await env.call<[Packet, unknown]>("env.reset", {}, 300_000, [], signal);
				packet = p;
				await record(signal);
				return observe({ ...result, reset: true });
			},
			prompt: () =>
				EXPLORE.replaceAll("{{task}}", robot.task.task)
					.replaceAll("{{scene}}", robot.task.scene)
					.replaceAll("{{seed}}", robot.task.seed),
			distil: () =>
				simDistil({
					suite: "nav_sim",
					task: `${robot.task.task}_${robot.task.scene}`,
					seed: robot.task.seed,
					auditFields: "task, seed, success",
				}),
			rewrite: [
				[
					/This is a single episode: you cannot restart it\./,
					"This is an exploration run: `reset` starts a fresh attempt (see Exploration).",
				],
			],
		},
		// Code mode (../code): the env server runs the program against the manifest's registry; the result
		// carries the steps, the latched success, the new observation and the video frames.
		code: {
			rpc: () => env,
			instruction: () => meta.instruction,
			refuse: () => refusal(),
			observe: async (r) => {
				// The run's frames already end with its last observation's.
				for (const f of (r.frames as NdArray[] | undefined) ?? []) robot.video.frame(f);
				if (r.obs) packet = r.obs as Packet;
				await record();
				return observe({ name: "run_code", status: r.status, env_steps: Number(r.steps) || 0 }, false);
			},
		},
		start: startEpisode,
		// The paragraph on `state.scan` follows --nav-scan, not view_scan: every observation carries the summary
		// whatever tools are active. view_scan's own sentence inside it is a tool block.
		prompt: () =>
			SYSTEM.replace(/\[nav-scan\]([\s\S]*?)\[\/nav-scan\]/g, scanOn() ? "$1" : "")
				.replaceAll("{{task_language}}", meta.instruction)
				.replaceAll("{{scene}}", meta.scene)
				.replaceAll("{{success_doc}}", meta.success_doc)
				.replaceAll("{{limit}}", String(meta.env_max_steps ?? flag("nav-max-steps", "500")))
				.replaceAll("{{step_m}}", String(meta.step_m))
				.replaceAll("{{turn_deg}}", String(meta.turn_deg))
				.replaceAll("{{look_deg}}", String(meta.look_deg))
				.replaceAll(
					"{{pointgoal_doc}}",
					meta.task === "pointnav"
						? ", `pointgoal` the goal as [metres away, degrees to turn right to face it]"
						: "",
				),
		result: () => ({
			task: robot.task.task,
			scene: robot.task.scene,
			target: meta?.target ?? robot.task.target,
			seed: Number(robot.task.seed),
			success: packet?.success ?? false,
			success_known: packet?.success_known ?? false,
			env_steps: packet?.env_steps ?? 0,
			ended: packet?.ended ?? null,
			// The episode's record as of the last action (the env server's nav_metrics); null before any.
			spl: metrics?.spl ?? null,
			path_length: metrics?.path_length ?? null,
			shortest_path_length: metrics?.shortest_path_length ?? null,
			distance_to_goal: metrics?.distance_to_goal ?? null,
			simulator: meta?.simulator ?? null,
			nav_map: mapOn(),
			nav_scene_graph: graphOn(),
			nav_scan: scanOn(),
			nav_back_project: projectOn(),
		}),
		status: () => ({ language: meta.instruction, step: packet.env_steps, solved: packet.success }),
		finish: {
			description:
				"End the run after checking the latest view. Success is the simulator's verdict at `stop_here`, not this call: an episode that never stopped is a failure.",
			parameters: Type.Object({
				status: StringEnum(["success", "failure"] as const),
				summary: Type.String(),
			}),
			result: (params) => ({
				content: [{ type: "text", text: `Episode finished (success=${packet.success}).` }],
				details: params,
			}),
		},
	});

	/** Why no action may run now, else undefined. */
	function refusal(): string | undefined {
		if (packet?.ended) return `the episode is over (${packet.ended}); call finish`;
		return undefined;
	}

	/** Keep the episode's record current (never shown to the planner: it holds the distance to the goal). */
	async function record(signal?: AbortSignal) {
		metrics = await env.call<Metrics>("env.nav_metrics", {}, 60_000, [], signal);
	}

	/**
	 * The result with the new observation, then the camera image. An observation after an action adds the image to the
	 * episode video. The final info's SPL and distances are the record's, not the planner's.
	 */
	function observe(result: Record<string, unknown>, stepped = true) {
		const images = Object.entries(packet.images ?? {});
		const first = images[0]?.[1];
		if (stepped && first) robot.video.frame(first);
		const { images: _images, info, ...rest } = packet;
		const {
			spl: _s,
			path_length: _p,
			shortest_path_length: _l,
			distance_to_goal: _d,
			...shown
		} = (info ?? {}) as Record<string, unknown>;
		const details = {
			result,
			step: packet.env_steps,
			success: packet.success,
			// Exploration reads `terminated` as the success signal (../../capabilities/explore.ts); the environment's
			// own flags are under `episode`.
			terminated: packet.success,
			task_language: meta.instruction,
			episode: { terminated: packet.terminated, truncated: packet.truncated, ended: packet.ended },
			observation: rounded({ ...rest, info: shown }),
			images: images.map(([name, a]) => `${name} ${a.shape[1]}x${a.shape[0]}`),
		};
		return {
			content: [
				{ type: "text" as const, text: JSON.stringify(details) },
				...images.map(([, a]) => ({
					type: "image" as const,
					data: encodePng(a.data, a.shape[1], a.shape[0]).toString("base64"),
					mimeType: "image/png",
				})),
			],
			details,
		};
	}

	// Every tool below runs one env server method with the manifest's parameters
	// (../../primitives/manifests/nav_sim.json); here only what the planner sees is shaped.
	robot.tool("view_env_state", "", Type.Object({}), async () => observe({}, false));

	for (const name of [...NAV_TOOLS, "go_to"] as const)
		robot.tool(name, "", Type.Object({}), async (params: Json, signal) => {
			const why = refusal();
			if (why) return observe({ error: why }, false);
			const [p, , , , out] = await env.call<Moved>(`env.${name}`, params, 600_000, [], signal);
			packet = p;
			await record(signal);
			const { info: _info, ...told } = out;
			return observe(told);
		});

	// The graph moves nothing: it is there after the episode's end too.
	robot.tool(GRAPH_TOOL, "", Type.Object({}), async (params: Json, signal) => {
		const graph = await env.call<Record<string, unknown>>("env.scene_graph", params, 60_000, [], signal);
		const details = { scene_graph: rounded(graph) };
		return { content: [{ type: "text" as const, text: JSON.stringify(details) }], details };
	});

	// The scan moves nothing either: it reads the current frame, after the episode's end too.
	robot.tool(SCAN_TOOL, "", Type.Object({}), async (params: Json, signal) => {
		const scan = await env.call<Scan>("env.scan", params, 60_000, [], signal);
		const details = { scan: rounded(scan) };
		return { content: [{ type: "text" as const, text: JSON.stringify(details) }], details };
	});

	// Nor does reading where a pixel is.
	robot.tool(PROJECT_TOOL, "", Type.Object({}), async (params: Json, signal) => {
		const details = { back_project: rounded(await env.call<Json>("env.back_project", params, 60_000, [], signal)) };
		return { content: [{ type: "text" as const, text: JSON.stringify(details) }], details };
	});

	// The map moves nothing, so it is there after the episode's end too.
	robot.tool("view_map", "", Type.Object({}), async (_params: Json, signal) => {
		const { image, ...numbers } = await env.call<FloorMap>("env.nav_map", {}, 60_000, [], signal);
		const details = { map: rounded(numbers), images: [`map ${image.shape[1]}x${image.shape[0]}`] };
		return {
			content: [
				{ type: "text" as const, text: JSON.stringify(details) },
				{
					type: "image" as const,
					data: encodePng(image.data, image.shape[1], image.shape[0]).toString("base64"),
					mimeType: "image/png",
				},
			],
			details,
		};
	});

	async function startEpisode() {
		const { task, scene, target, seed } = robot.task;
		if (!(TASKS as readonly string[]).includes(task))
			throw new Error(`unknown --task ${task}; one of ${TASKS.join(", ")}`);
		if (!scene.trim()) throw new Error("--scene names the AI2-THOR scene, e.g. FloorPlan_Train1_1");
		if (!/^\d+$/.test(seed)) throw new Error(`--seed must be a whole number, not ${seed}`);
		if (task === "pointnav" && target.trim())
			throw new Error("--target names ObjectNav's target type; a PointNav goal is a point");
		const maxSteps = flag("nav-max-steps", "500").trim();
		if (!/^[1-9]\d*$/.test(maxSteps))
			throw new Error(`--nav-max-steps must be a whole number of 1 or more, not ${maxSteps}`);
		const endpoint = pi.getFlag("env-url") as string | undefined;
		if (endpoint) env = await attach(endpoint);
		else {
			const services = servicesDir(pi);
			env = await robot.serve({
				python: python(pi, "nav_sim", ["PI_EMBODIED_NAV_PYTHON"]),
				args: [
					...["-m", "pi_embodied_services.robots.nav_sim.env_server"],
					...["--task", task, "--scene", scene, "--seed", seed, "--max-steps", maxSteps],
					...(target.trim() ? ["--target", target.trim()] : []),
					...(mapOn() ? ["--map"] : []),
					...(graphOn() ? ["--scene-graph"] : []),
					...(scanOn() ? ["--scan"] : []),
					...(projectOn() ? ["--back-project"] : []),
				],
				cwd: services,
				env: { ...process.env, PYTHONPATH: services },
				log: (port) => join(tmpdir(), `pi-embodied-nav-${task}-${scene}-s${seed}-${port}.log`),
				// AI2-THOR downloads its build (about 1 GB) at the first start.
				readyMs: 1_800_000,
			});
		}
		meta = await env.call<Meta>("env.get_env_meta");
		// An attached server must run what the flags ask for.
		const differs = [
			meta.task !== task && `the task ${meta.task}`,
			meta.scene !== scene && `the scene ${meta.scene}`,
			meta.seed !== Number(seed) && `seed ${meta.seed}`,
			target.trim() && meta.target !== target.trim() && `the target ${meta.target || "(none)"}`,
			(meta.env_max_steps ?? 0) !== Number(maxSteps) && `--nav-max-steps ${meta.env_max_steps ?? 0}`,
			(meta.map ?? false) !== mapOn() && (meta.map ? "with its map" : "without a map (--nav-map asks for one)"),
			(meta.scene_graph ?? false) !== graphOn() &&
				(meta.scene_graph ? "with its scene graph" : "without a scene graph (--nav-scene-graph asks for one)"),
			(meta.scan ?? false) !== scanOn() &&
				(meta.scan ? "with its range scan" : "without a range scan (--nav-scan asks for one)"),
			(meta.back_project ?? false) !== projectOn() &&
				(meta.back_project ? "with back_project" : "without back_project (--nav-back-project asks for it)"),
		].filter(Boolean);
		if (differs.length) throw new Error(`the env server runs ${differs.join(", ")}, not what the flags ask for`);
		const [p] = await env.call<[Packet, unknown]>("env.reset", {}, 300_000);
		packet = p;
		await record();
		// The map, graph, scan and pixel tools sit before finish; a run without their flags has none (their manifest entries
		// require nav_map, scene_graph, lidar and back_project).
		return [
			...TOOLS.slice(0, -1),
			...(mapOn() ? MAP_TOOLS : []),
			...(graphOn() ? [GRAPH_TOOL] : []),
			...(scanOn() ? [SCAN_TOOL] : []),
			...(projectOn() ? [PROJECT_TOOL] : []),
			"finish",
		];
	}
}
