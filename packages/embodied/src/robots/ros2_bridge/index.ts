/**
 * The ROS 2 bridge for pi: a ROS 2 robot behind the env contract through rosbridge (env/ros2-bridge), one
 * reach-goal episode at a time.
 *
 *   services/pi_embodied_services/robots/ros2_bridge/setup_robostack.sh start     (turtlesim and rosbridge, once)
 *   pi -e packages/embodied/src/robots/ros2_bridge --seed 0
 *   pi -e packages/embodied/src/robots/ros2_bridge --ros-goal 8,3 --ros-tolerance 0.2 --code=true
 *   pi -e packages/embodied/src/robots/ros2_bridge --ros-profile my_robot.json --ros-url ws://127.0.0.1:9090
 *
 * The ROS graph runs outside pi: the robot, and rosbridge_server's websocket in front of it (`--ros-url`). A profile
 * (`--ros-profile`: a bundled one, turtlesim, or a JSON file; services/.../robots/ros2_bridge/profile.py) names the
 * robot's velocity and pose topics and its reset and teleport services, with the control rate, the workspace box and
 * the velocity limits. The episode is drawn from `--seed`: the start the robot is teleported to, and the goal unless
 * `--ros-goal` names it. The planner sees the pose and the goal and acts through `move_ahead`, `turn` and
 * `stop_here` (../../primitives/manifests/ros2_bridge.json; the env server reads it too); `stop_here` ends the episode
 * and success is judged from the pose there: at most `--ros-tolerance` metres from the goal. Every velocity the server
 * streams goes through the shared limit filter (services/.../components/limits.py) with the profile's limits, or
 * `--ros-limits FILE`'s: a speed above a cap is refused and nothing moves, or with `--ros-limits-mode clamp` it runs
 * at the cap and the tool's result says what ran (`clamped`). The run lists exec/safety, and the result's `limits`
 * counts what the filter did in the episode and names the file it held by its SHA-256. A profile that names a navigation
 * action (Nav2's NavigateToPose) also gives `navigate_to`: the stack drives there itself, so the server watches the pose
 * instead and cancels the goal when it leaves the workspace or shows a speed over the limits. A profile with `real: true` is
 * refused by the server: a stop only stops sending velocities, and the hardware lock and the motion gate of the real
 * arms are not there yet.
 *
 * The env server (services/.../robots/ros2_bridge/env_server.py) runs in the deployment's `python.ros2_bridge`, else
 * $PI_EMBODIED_ROS2_PYTHON (services/setup.sh ros2-bridge).
 */

import { createHash } from "node:crypto";
import { readFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join, resolve } from "node:path";
import type { ExtensionAPI } from "@earendil-works/pi-coding-agent";
import { Type } from "typebox";
import { python, servicesDir } from "../../infra/config.ts";
import { trackFlags } from "../../infra/params.ts";
import type { RpcClient } from "../../infra/rpc.ts";
import { template } from "../../planner/context-version.ts";
import { attach, defineRobot, type Json } from "../../robot.ts";
import { StringEnum } from "../../string-enum.ts";

const SYSTEM = template(new URL("./SYSTEM.md", import.meta.url));

/** The tools a run starts with (code mode adds run_code). */
export const TOOLS = ["view_env_state", "move_ahead", "turn", "stop_here", "finish"] as const;
/** The tool a run also has when the profile names a navigation action (its `navigate` role: Nav2). */
const NAVIGATE = "navigate_to";
/** The tools that move the robot (or stop it for good): each is one closed-loop call on the env server. */
const MOTION_TOOLS = ["move_ahead", "turn", NAVIGATE, "stop_here"] as const;
/** rosbridge_server's websocket where setup_robostack.sh starts it (env_server ROSBRIDGE_URL). */
export const ROSBRIDGE_URL = "ws://127.0.0.1:9090";
/** What the env server does with a velocity outside the limits (`--ros-limits-mode`; components/limits.py MODES). */
export const LIMITS_MODES = ["refuse", "clamp"] as const;
/** Code mode's default --code-max-move, m: two of move_ahead's longest moves (15 m each). */
export const CODE_MAX_MOVE_M = 30;
/** Code mode's default --code-timeout, s: a long move at a slow speed takes minutes. */
export const CODE_TIMEOUT_S = 300;

type Meta = {
	task: string;
	profile: string;
	profile_file: string;
	profile_sha256: string;
	rosbridge: string;
	seed: number;
	goal: { x: number; y: number };
	goal_given: boolean;
	tolerance: number;
	max_steps: number;
	instruction: string;
	success_doc: string;
	rate_hz: number;
	workspace: { min: [number, number]; max: [number, number] };
	speeds: { linear_mps: number; angular_radps: number };
	/** The navigation action behind navigate_to; null (an older server: absent) when the profile has none. */
	navigate?: string | null;
	/** The limits every velocity is held to: the profile's own (its file), or --ros-limits. */
	limits: { mode: string; file: string; sha256: string };
};
/** One clamped velocity that ran (env_server `limits_applied`): [m/s, rad/s] as sent, the filter's reason. */
type Applied = { index: number; action: number[]; reason: string };
/** One observation (env_server `_packet`), and what a motion call adds to it. */
type Packet = {
	state: {
		pose: { x: number; y: number; heading_deg: number } | null;
		pose_age_s: number | null;
		goal: { x: number; y: number };
	};
	env_steps: number;
	success: boolean;
	success_known: boolean;
	terminated: boolean;
	truncated: boolean;
	ended: string | null;
	/** What the limits did in the episode: each motion call counts once. */
	limits: { mode: string; clamped: number; refused: number };
	moved?: Json;
	stopped?: string;
	cancelled?: boolean;
	distance_m?: number;
	limits_applied?: Applied[];
};
/** The env server's verdict (`env.verdict`): the distance where the robot stopped, else the latest pose's. */
type Verdict = { success: boolean; known: boolean; distance_m: number | null; tolerance_m: number };

/** A profile flag that names a file (as the server reads it: a path has a `/` or ends in .json), else a name. */
export const isProfilePath = (spec: string) => spec.includes("/") || spec.endsWith(".json");

/** A file's absolute path and the SHA-256 of its bytes, which an attached server's meta must name too. */
function digest(flag: string, given: string): { file: string; sha256: string } {
	const file = resolve(given);
	try {
		return { file, sha256: createHash("sha256").update(readFileSync(file)).digest("hex") };
	} catch (e) {
		throw new Error(`--${flag} ${given}: ${(e as Error).message}`);
	}
}

/** Numbers rounded for the planner's text. */
function rounded(v: unknown): unknown {
	if (typeof v === "number") return Number.isInteger(v) ? v : Number(v.toPrecision(5));
	if (Array.isArray(v)) return v.map(rounded);
	if (v && typeof v === "object") return Object.fromEntries(Object.entries(v).map(([k, x]) => [k, rounded(x)]));
	return v;
}

export default function ros2Bridge(pi: ExtensionAPI) {
	// Every flag this robot registers is tracked: numbers fail closed, the result records them (../../infra/params.ts).
	trackFlags(pi);
	const flag = (name: string, fallback: string) => String(pi.getFlag(name) ?? fallback);
	pi.registerFlag("ros-url", {
		type: "string",
		default: ROSBRIDGE_URL,
		description:
			"rosbridge_server's websocket in front of the ROS 2 graph (setup_robostack.sh start runs turtlesim's there)",
	});
	pi.registerFlag("ros-profile", {
		type: "string",
		default: "turtlesim",
		description: "The robot's profile: a bundled one (turtlesim) or the path of a profile's JSON file",
	});
	pi.registerFlag("seed", { type: "string", default: "0", description: "The episode's seed (its start and goal)" });
	pi.registerFlag("ros-goal", {
		type: "string",
		default: "",
		description: "The goal as X,Y in metres of the pose's frame (default: drawn from the seed)",
	});
	pi.registerFlag("ros-tolerance", {
		type: "string",
		default: "0.3",
		description: "Success: stop_here at most this many metres from the goal",
	});
	pi.registerFlag("ros-max-steps", {
		type: "string",
		default: "40",
		description: "End the episode after this many moves and turns",
	});
	pi.registerFlag("ros-limits", {
		type: "string",
		default: "",
		description:
			"Hold every velocity to the limits in this file instead of the profile's (max_linear_mps, max_angular_radps, command_expiry_s, each cap at least the profile's default speed; YAML, or JSON when it ends in .json)",
	});
	pi.registerFlag("ros-limits-mode", {
		type: "string",
		default: "refuse",
		description: "A velocity outside the limits: refuse (nothing moves) or clamp (it runs at the limit)",
	});
	pi.registerFlag("env-url", {
		type: "string",
		description: "Attach to a running env server instead of starting one",
	});

	let env: RpcClient;
	let packet: Packet;
	let meta: Meta | undefined;
	let verdict: Verdict | undefined;

	const robot = defineRobot(pi, {
		name: "ros2_bridge",
		// Tools and code primitives: ../../primitives/manifests/ros2_bridge.json (the env server reads it too).
		manifest: "ros2_bridge",
		capabilities: (c) => c === "navigate" && Boolean(meta?.navigate),
		// The server holds every velocity to its limits (exec/safety), the profile's or --ros-limits, as its meta says.
		safety: () => meta?.limits != null,
		task: ["ros-profile", "seed"],
		// No camera: the observation is the pose.
		keepImages: 0,
		// That pose is the robot's own state, in every observation and program result: proprioception, the run's O1.
		envModules: () => ["obs/proprio"],
		// The env server's code.api (from the manifest), recorded per episode.
		codeApi: () => env,
		// Code mode (../code): the env server runs the program against the manifest's registry; the result carries
		// the motion calls it made, the latched success and the new observation.
		code: {
			rpc: () => env,
			instruction: () => meta?.instruction ?? "",
			refuse: () => refusal(),
			maxMoveM: CODE_MAX_MOVE_M,
			timeoutS: CODE_TIMEOUT_S,
			observe: async (r) => {
				if (r.obs) packet = r.obs as Packet;
				await record();
				return observe({ name: "run_code", status: r.status, env_steps: Number(r.steps) || 0 });
			},
		},
		start: startEpisode,
		prompt: () => {
			const m = meta as Meta;
			const box = `x ${m.workspace.min[0]} to ${m.workspace.max[0]} m, y ${m.workspace.min[1]} to ${m.workspace.max[1]} m`;
			return SYSTEM.replaceAll("{{task_language}}", m.instruction)
				.replaceAll("{{profile}}", m.profile)
				.replaceAll("{{workspace}}", box)
				.replaceAll("{{success_doc}}", m.success_doc)
				.replaceAll("{{linear_mps}}", String(m.speeds.linear_mps))
				.replaceAll("{{angular_dps}}", String(Number(((m.speeds.angular_radps * 180) / Math.PI).toPrecision(4))));
		},
		result: () => ({
			profile: meta?.profile ?? robot.task["ros-profile"],
			profile_sha256: meta?.profile_sha256 ?? null,
			seed: Number(robot.task.seed),
			goal: meta?.goal ?? null,
			tolerance: meta?.tolerance ?? null,
			success: packet?.success ?? false,
			success_known: packet?.success_known ?? false,
			// Where the robot stopped (stop_here), else the latest pose's distance, as the server measured it.
			distance_m: verdict?.distance_m ?? null,
			env_steps: packet?.env_steps ?? 0,
			ended: packet?.ended ?? null,
			// What the limits did in the episode, as the server counted it, and which file they came from: the digest
			// of the one the server read (the profile's own, or --ros-limits), which the eval tooling compares.
			limits: packet?.limits
				? {
						mode: packet.limits.mode,
						sha256: meta?.limits?.sha256 ?? null,
						clamped: packet.limits.clamped,
						refused: packet.limits.refused,
					}
				: null,
		}),
		status: () => ({ language: meta?.instruction ?? "", step: packet.env_steps, solved: packet.success }),
		finish: {
			description:
				"End the run after checking the latest state. Success is judged from the pose at `stop_here`, not by this call: an episode that never stopped is a failure.",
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

	/** Why no motion may run now, else undefined. */
	function refusal(): string | undefined {
		if (packet?.ended) return `the episode is over (${packet.ended}); call finish`;
		return undefined;
	}

	/** Keep the episode's verdict current (the distance to the goal the result records). */
	async function record(signal?: AbortSignal) {
		verdict = await env.call<Verdict>("env.verdict", {}, 30_000, [], signal);
	}

	/**
	 * A motion call. When it fails the server may have refused it under the limits (nothing moved, the refusal
	 * counted), so the episode's state and counts are read again for the result; the error goes on as it came.
	 */
	async function moving(call: () => Promise<Packet>, signal?: AbortSignal): Promise<Packet> {
		try {
			return await call();
		} catch (e) {
			if (!signal?.aborted) {
				const now = await env.call<Packet>("env.state", {}, 30_000).catch(() => undefined);
				if (now) packet = now;
				await record().catch(() => undefined);
			}
			throw e;
		}
	}

	/** The result with the observation: the pose, its age, the goal and the episode's flags. */
	function observe(result: Record<string, unknown>) {
		const details = {
			result,
			step: packet.env_steps,
			success: packet.success,
			task_language: meta?.instruction ?? "",
			episode: { terminated: packet.terminated, truncated: packet.truncated, ended: packet.ended },
			observation: rounded(packet),
		};
		return { content: [{ type: "text" as const, text: JSON.stringify(details) }], details };
	}

	// Every tool below runs one env server method with the manifest's parameters
	// (../../primitives/manifests/ros2_bridge.json); here only what the planner sees is shaped.
	robot.tool("view_env_state", "", Type.Object({}), async (_params: Json, signal) => {
		// Read again: the pose and its age change whether or not this run moved the robot.
		packet = await env.call<Packet>("env.state", {}, 30_000, [], signal);
		return observe({});
	});

	for (const name of MOTION_TOOLS)
		robot.tool(name, "", Type.Object({}), async (params: Json, signal) => {
			const why = refusal();
			if (why) return observe({ error: why });
			const p = await moving(() => env.call<Packet>(`env.${name}`, params, 600_000, [], signal), signal);
			const { moved, stopped, cancelled, distance_m, limits_applied: applied = [], ...rest } = p;
			packet = rest;
			await record(signal);
			return observe({
				...(moved ? { moved } : {}),
				...(stopped ? { stopped } : {}),
				...(cancelled ? { cancelled } : {}),
				...(distance_m !== undefined ? { distance_m } : {}),
				// What ran, when the limits clamped the velocity asked for: [m/s, rad/s] and the filter's reason.
				...(applied.length
					? { clamped: applied.map((a) => `ran at [${(rounded(a.action) as number[]).join(", ")}] (${a.reason})`) }
					: {}),
			});
		});

	async function startEpisode() {
		const profile = robot.task["ros-profile"].trim();
		const seed = robot.task.seed.trim();
		if (!profile) throw new Error("--ros-profile names the robot's profile: a bundled one (turtlesim) or a file");
		if (!/^\d+$/.test(seed)) throw new Error(`--seed must be a whole number, not ${seed}`);
		const goalText = flag("ros-goal", "").trim();
		let goal: [number, number] | null = null;
		if (goalText) {
			const parts = goalText.split(",").map((v) => Number(v.trim()));
			if (parts.length !== 2 || !parts.every(Number.isFinite))
				throw new Error(`--ros-goal must be X,Y in metres, not ${goalText}`);
			goal = [parts[0], parts[1]];
		}
		const tolerance = Number(flag("ros-tolerance", "0.3").trim());
		if (!Number.isFinite(tolerance) || tolerance <= 0)
			throw new Error(`--ros-tolerance must be a positive number of metres, not ${flag("ros-tolerance", "")}`);
		const maxSteps = flag("ros-max-steps", "40").trim();
		if (!/^[1-9]\d*$/.test(maxSteps))
			throw new Error(`--ros-max-steps must be a whole number of 1 or more, not ${maxSteps}`);
		const mode = flag("ros-limits-mode", "refuse").trim();
		if (!(LIMITS_MODES as readonly string[]).includes(mode))
			throw new Error(`unknown --ros-limits-mode ${mode}; one of ${LIMITS_MODES.join(", ")}`);
		const limitsGiven = flag("ros-limits", "").trim();
		const limits = limitsGiven ? digest("ros-limits", limitsGiven) : null;
		// The server runs in the services directory: a profile file goes by its absolute path.
		const profileFile = isProfilePath(profile) ? digest("ros-profile", profile) : null;
		const endpoint = pi.getFlag("env-url") as string | undefined;
		if (endpoint) env = await attach(endpoint);
		else {
			const services = servicesDir(pi);
			env = await robot.serve({
				python: python(pi, "ros2_bridge", ["PI_EMBODIED_ROS2_PYTHON"]),
				args: [
					...["-m", "pi_embodied_services.robots.ros2_bridge.env_server"],
					...["--rosbridge", flag("ros-url", ROSBRIDGE_URL).trim()],
					...["--profile", profileFile ? profileFile.file : profile, "--seed", seed],
					...(goal ? ["--goal", `${goal[0]},${goal[1]}`] : []),
					...["--tolerance", String(tolerance), "--max-steps", maxSteps],
					...(limits ? ["--limits", limits.file] : []),
					...["--limits-mode", mode],
				],
				cwd: services,
				env: { ...process.env, PYTHONPATH: services },
				log: (port) =>
					join(tmpdir(), `pi-embodied-ros2-${profile.replace(/[^\w.-]+/g, "_").slice(-40)}-s${seed}-${port}.log`),
				// The server connects to rosbridge and waits for a first pose (at most 5 s).
				readyMs: 60_000,
			});
		}
		const m = await env.call<Meta>("env.get_env_meta");
		meta = m;
		// An attached server must run what the flags ask for; its rosbridge is its own (a deployment matter).
		const served = m.limits;
		const differs = [
			profileFile
				? m.profile_sha256 !== profileFile.sha256 && `the profile ${m.profile_file} (another file)`
				: m.profile !== profile && `the profile ${m.profile}`,
			m.seed !== Number(seed) && `seed ${m.seed}`,
			goal
				? (!m.goal_given || m.goal.x !== goal[0] || m.goal.y !== goal[1]) && `the goal ${m.goal.x},${m.goal.y}`
				: m.goal_given && `the goal ${m.goal.x},${m.goal.y} (--goal)`,
			m.tolerance !== tolerance && `--tolerance ${m.tolerance}`,
			m.max_steps !== Number(maxSteps) && `--max-steps ${m.max_steps}`,
			// The limits go by their file's digest: the profile's own, or --ros-limits (by another path, perhaps).
			(!served || served.sha256 !== (limits ? limits.sha256 : m.profile_sha256)) &&
				`the limits of ${served?.file ?? "(none)"}`,
			served && served.mode !== mode && `--limits-mode ${served.mode}`,
		].filter(Boolean);
		if (differs.length) throw new Error(`the env server runs ${differs.join(", ")}, not what the flags ask for`);
		const [p] = await env.call<[Packet, unknown]>("env.reset", {}, 120_000);
		packet = p;
		await record();
		return m.navigate ? [...TOOLS, NAVIGATE] : [...TOOLS];
	}
}
