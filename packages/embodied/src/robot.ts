/**
 * The robot base. `defineRobot(pi, spec)` gives every robot the same episode lifecycle and mounts
 * the shared modules it asks for; the robot itself only registers its flags, tools and
 * observations. Also the helpers robots use for the Python services (../../../services): RPC
 * servers, the services' Python definitions, numpy payloads, camera frames, rigid transforms and
 * tool results.
 */

import { AsyncLocalStorage } from "node:async_hooks";
import type { ChildProcess } from "node:child_process";
import { fileURLToPath } from "node:url";
import type { AgentToolResult } from "@earendil-works/pi-agent-core";
import { type ImageContent, validateToolArguments } from "@earendil-works/pi-ai";
import type { ExtensionAPI, ExtensionContext } from "@earendil-works/pi-coding-agent";
import { type Static, type TSchema, Type } from "typebox";
import { askOperator } from "./capabilities/ask-operator.ts";
import { demos } from "./capabilities/demos.ts";
import { explore } from "./capabilities/explore.ts";
import { type FlashHook, flash } from "./capabilities/flash/index.ts";
import { type FlywheelSpec, flywheel } from "./capabilities/flywheel.ts";
import { harness } from "./capabilities/harness.ts";
import { type MemoryOptions, memory } from "./capabilities/memory/index.ts";
import { objectMemory } from "./capabilities/objects.ts";
import { approval, operator, operatorChannel } from "./capabilities/operator.ts";
import {
	needsOffServer,
	probePerception,
	registerSkillFlags,
	type SkillState,
	withSkillsOff,
} from "./capabilities/optional-servers.ts";
import { preferences } from "./capabilities/preferences.ts";
import { progress } from "./capabilities/progress.ts";
import { recall } from "./capabilities/recall.ts";
import { libraryItems, skillLibrary } from "./capabilities/skill-library.ts";
import { webTools } from "./capabilities/web.ts";
import { robotCheck } from "./infra/check.ts";
import { auxModels, configProblem, deploymentRecord, registerConfig, servicesDir } from "./infra/config.ts";
import { ASR, EMBED, type ModelServicesSpec, modelServices } from "./infra/model-services.ts";
import { runModules } from "./infra/modules/run.ts";
import { params, paramsError, trackFlags } from "./infra/params.ts";
import { forgetUnresponsive, NdArray, type RpcClient, RpcUnavailable } from "./infra/rpc.ts";
import { type ServiceOptions, shutdown, startService } from "./infra/service-process.ts";
import { tiers, VLA_SKILLS } from "./infra/tiers.ts";
import { ownToolSet } from "./infra/tool-set.ts";
import { type CodeSpec, code, type ToolDoc, USE_SKILL_TOOL } from "./modes/code/index.ts";
import { type MotorMindSpec, motormind } from "./modes/motormind/index.ts";
import { motormindProvider } from "./modes/motormind/provider.ts";
import { type UnitsSpec, units } from "./modes/units/index.ts";
import { HELD_EVENT } from "./modes/units/types.ts";
import { VLM_COST_EVENT } from "./modes/units/vlm.ts";
import { askImage } from "./observation/ask-image.ts";
import { listen } from "./observation/listen.ts";
import { type VdmSpec, vdm } from "./observation/vdm.ts";
import { episodeVideo } from "./observation/video.ts";
import { type ViserSpec, viserView } from "./observation/viser.ts";
import { dropUnboundThinking, stubbedFrames } from "./planner/bound-thinking.ts";
import {
	FLAG as CACHE_BREAKPOINTS,
	cacheBreakpoints,
	cacheBreakpointsError,
	markBreakpoints,
} from "./planner/cache-breakpoints.ts";
import { callsPerTurn, ONE_CALL_RULE } from "./planner/calls-per-turn.ts";
import { CLOSED_LOOP, closedLoop, NON_MOTION, OBSERVE, RESETS } from "./planner/closed-loop.ts";
import { CONTEXT_VERSION_ENTRY, gitCommit, gitDirty, sha256, usedTemplates } from "./planner/context-version.ts";
import { critic } from "./planner/critic.ts";
import { ensemble } from "./planner/ensemble.ts";
import { fallback } from "./planner/fallback.ts";
import { human } from "./planner/human.ts";
import { type Planner, plannerOf } from "./planner/kind.ts";
import { type RunInput, replan, type Signals } from "./planner/replan.ts";
import {
	dropReplayedThinking,
	keepThinkingFrom,
	FLAG as REPLAY_THINKING,
	replayThinking,
	replayThinkingError,
} from "./planner/replay-thinking.ts";
import { type RolesRun, roles } from "./planner/roles.ts";
import { score } from "./planner/score.ts";
import { textActions } from "./planner/text-actions.ts";
import { type VerifyOptions, verify } from "./planner/verify.ts";
import { strayArguments, strayRefusal, toolArguments } from "./primitives/arguments.ts";
import { detectionReport } from "./primitives/detections.ts";
import { DETECTOR, detector } from "./primitives/detector.ts";
import { ikBackend } from "./primitives/ik.ts";
import { type LeRobotSpec, lerobot, RL_POLICY } from "./primitives/lerobot.ts";
import {
	available,
	loadManifest,
	type Manifest,
	toolDescription,
	toolEntry,
	toolSchema,
	type Vars,
} from "./primitives/manifest.ts";
import { onlyTools } from "./primitives/only-tools.ts";
import { EXTRAS, extraOn, extrasInPureMode } from "./primitives/optional.ts";
import { CODE_API_ENTRY, CODE_API_EVENT, type CodeApi, fetchCodeApi } from "./primitives/registry.ts";
import { spatial } from "./primitives/spatial.ts";
import { type XPolicySpec, xpolicy } from "./primitives/xpolicy.ts";

export type Json = Record<string, any>;
export type Mat = number[][];
export type Rgb = { width: number; height: number; rgb: Buffer };
export type Grid = { height: number; width: number; data: Float32Array };
/** The repository's services/ directory (the `pi_embodied_services` package). */
export const SERVICES = fileURLToPath(new URL("../../../services", import.meta.url));
/** The services directory and the Python that has their dependencies. */
export type { Services } from "./infra/service-process.ts";
export { attach, servicesEnv, servicesJson, shutdown } from "./infra/service-process.ts";

export const round = (v: number, d = 5) => Number(Number(v).toFixed(d));
export const roundAll = (v: number[], d = 5) => v.map((x) => round(x, d));
export const median = (v: number[]) => {
	const s = [...v].sort((a, b) => a - b);
	return s.length % 2 ? s[(s.length - 1) / 2] : (s[s.length / 2 - 1] + s[s.length / 2]) / 2;
};
export const message = (e: unknown) => (e instanceof Error ? e.message : String(e));
/** A failed start's message, naming the env server's log unless it already does. */
export const withServerLog = (msg: string, log: string | undefined) =>
	log && !msg.includes(log) ? `${msg} (env server log: ${log})` : msg;

const TRACEBACK = "Traceback (most recent call last):";

/**
 * A tool error whose message carries a Python traceback (a service that sent the formatted stack
 * as its error), as one line: what came before the traceback (the RPC method) and the exception's
 * last line (`ValueError: delta moves 0.300 m; ...`). Undefined when there is no traceback (the
 * error is already the server's message).
 */
export function serverError(err: unknown): Error | undefined {
	if (err instanceof RpcUnavailable) return undefined;
	const text = message(err);
	const at = text.indexOf(TRACEBACK);
	if (at < 0) return undefined;
	const lines = text
		.slice(at + TRACEBACK.length)
		.split("\n")
		.filter((l) => l.trim() && !/^\s/.test(l));
	const last = lines.at(-1)?.trim() ?? "the server raised an error";
	const before = text.slice(0, at).trim();
	return new Error(`${before ? `${before.replace(/:$/, "")}: ` : ""}the server refused the call: ${last}`);
}

/**
 * Keep every `[tool:name]...[/tool:name]` block of a robot's system prompt when that tool is
 * active, drop it otherwise, so an excluded tool is not described. `[tool:a|b]` is kept when any of
 * them is active, `[tool:!name]` when that tool is not (the fallback wording); nested blocks need
 * all of theirs. Markers on their own lines wrap whole lines, markers within a line wrap that text.
 * An unpaired marker, or a block nested in one of the same name, throws: the template is broken.
 */
export function toolSections(prompt: string, active: readonly string[]): string {
	const re = /\[tool:([\w|!]+)\](\n?)([\s\S]*?)\[\/tool:\1\](\n?)/g;
	const on = (n: string) => (n.startsWith("!") ? !active.includes(n.slice(1)) : active.includes(n));
	let out = prompt;
	for (let prev = ""; prev !== out; ) {
		prev = out;
		out = out.replace(re, (_, names: string, open: string, body: string, close: string) => {
			if (body.includes(`[tool:${names}]`)) throw new Error(`[tool:${names}] nested in itself in the system prompt`);
			return (names.split("|").some(on) ? body : "") + (open ? "" : close);
		});
	}
	const left = out.match(/\[\/?tool:[^\]]*\]/);
	if (left) throw new Error(`unpaired ${left[0]} in the system prompt`);
	return out;
}

// ---------------------------------------------------------------------------
// the robot base

/** Session entry naming the episode: `{ robot, <task flag>: value, ... }`. */
export const TASK_ENTRY = "robot_task";
/** Session entry with the episode's outcome: `{ robot, ..., claimed, summary, env_error }`. */
export const RESULT_ENTRY = "robot_result";
/** Session entry with the system prompt the robot forced on the planner: `{ text }`, written when it changes. */
export const SYSTEM_PROMPT_ENTRY = "robot_system_prompt";
/** `pi.events` channel on which the robot publishes its `RobotStatus` (read by the dashboard). */
export const STATUS_EVENT = "pi-embodied:robot";
/**
 * `pi.events` channel on which a replay (./capabilities/replay) hands over the check of the calls it withholds: a
 * function of a call's id that gives the reason to withhold that call, or undefined. The robot base asks the latest one
 * first, before the memory guard and every other tool_call hook of the robot's: its reason blocks the call, and none of
 * those sees it (pi still reports the call's start and end to every extension, as for any call a hook blocks).
 */
export const WITHHOLD_EVENT = "pi-embodied:withhold";
export type RobotStatus = {
	robot: string;
	/** The task flags in /robot-task order, and their values for this episode. */
	fields: readonly string[];
	task: Record<string, string>;
	ready: boolean;
	ended: boolean;
	claimed: string | null;
	summary: string | null;
	language?: string;
	step?: number;
	solved?: boolean;
	/** The --viser 3D view's page port (../viser.ts), while it runs. */
	viser_port?: number;
};
type Result = AgentToolResult<unknown>;
/** `pi.events` channel on which the robot publishes its tools each session, for an operator's manual calls (../dashboard). */
export const PRIMITIVES_EVENT = "pi-embodied:primitives";
export type PrimitivesHandle = {
	robot: string;
	/** The robot's own tools active this session, with their schemas. */
	tools: () => { name: string; description: string; parameters: TSchema }[];
	/**
	 * Check one call as the agent's would be checked (an active tool, the robot's and the operator's gates,
	 * the arguments against its schema; throws the reason) and return the call, which runs the tool's execute.
	 */
	prepare: (name: string, args: unknown) => (signal?: AbortSignal) => Promise<Result>;
	/** The robot's primitive manifest, when it has one (a student speaking the code surface renders its tier from it). */
	manifest?: Manifest;
	/** The manifest's `{{name}}` variables, as the robot's tools and code docs are filled. */
	vars: () => Vars;
	/** Whether this run has a capability a manifest entry `requires` (the robot's view). */
	has: (capability: string) => boolean;
};
/** What the agent claims in `finish`. */
type Claim = { status: string; summary: string };

/**
 * The result's `motormind` block: the mode's (./modes/motormind/index.ts) with the mission's state
 * (./modes/motormind/provider.ts) merged over it; the env's success keeps `status` (DESIGN §7.3).
 */
function motormindBlock(mode: Json | undefined, mission: Json | undefined): Json {
	const block = mode?.motormind as Json | undefined;
	if (!block) return {};
	if (!mission) return { motormind: block };
	const status = block.status === "env_success" ? "env_success" : (mission.status ?? block.status);
	return { motormind: { ...block, ...mission, status } };
}

/**
 * The planner modules' result blocks as fields of the row, less those the robot's own result already has: a planner
 * never replaces a robot's field (RoboDojo's `score` is its evaluator's partial credit, which its eval averages). Each
 * such field is left out, and `clash` keeps the planner's value of it under its name.
 */
export function plannerFields(own: Json, blocks: readonly (Json | undefined)[]): { fields: Json; clash?: Json } {
	const fields: Json = {};
	const clash: Json = {};
	for (const block of blocks)
		for (const [key, value] of Object.entries(block ?? {})) (key in own ? clash : fields)[key] = value;
	return Object.keys(clash).length ? { fields, clash } : { fields };
}
type Call = (params: unknown, signal: AbortSignal | undefined, ctx: ExtensionContext) => Promise<Result>;
type Ended = "agent_end" | "shutdown";

export type RobotSpec = {
	/** `robot` in the task and result entries, the stderr prefix `[name]`, the memory corpus name. */
	name: string;
	/** Flags (registered by the robot) that name the episode; /robot-task takes their values in this order. */
	task: readonly string[];
	/** Default of --keep-images, and the text that replaces older camera frames. */
	keepImages: number;
	imageStub?: string;
	/** Defaults of --max-turns and --time-limit (seconds from the first prompt); 0 = no limit. */
	budget?: { turns: number; seconds: number };
	/** Bring the robot up for this session and return the tools to activate. Throwing fails closed. */
	start: (ctx: ExtensionContext) => Promise<string[]>;
	/** Release what `start` acquired beyond the `serve`d env server (before a start and at shutdown). */
	stop?: () => Promise<void> | void;
	/** The system prompt, filled for this episode; its `[tool:name]` blocks follow the active tools (`toolSections`). */
	prompt?: () => string | undefined;
	/** The episode's outcome for the result entry; the base adds robot, claimed, summary, turns, budget, operator fields, env_error. */
	result: (ended: Ended) => Json;
	/** Live status for the dashboard, called only once the robot is up. */
	status?: () => Pick<RobotStatus, "language" | "step" | "solved">;
	/**
	 * Whether a tool result's details say the call itself failed, in this robot's own terms (for the critic,
	 * ./planner/critic.ts, which reads an error and `ok: false` by itself, and no `success` field: most robots report
	 * the task's success there).
	 */
	failedCall?: (details: Record<string, unknown>) => boolean;
	/**
	 * The robot's policy skills whose run can be stopped at an env step for the planner to decide again (--replan-every,
	 * --replan-on: ./planner/replan.ts), each with the signals its loop reads; the loop asks `robot.replan`.
	 */
	replan?: Record<string, Signals>;
	/**
	 * Whether, under --ik, the env server plans the robot's moves through the ik service (the services'
	 * utils/motion.py): the run then lists that service's planner, `exec/planner:<backend>` (./infra/modules/run.ts).
	 */
	ikPlansMoves?: boolean;
	/**
	 * What the env server stands for beyond the robot's own env module, as registry ids, asked at the episode's end:
	 * a simulator it runs (the gym bridge's Isaac Lab backend: `env/isaac-lab`), or what every observation it serves
	 * carries (the ROS 2 bridge's pose: `obs/proprio`; ./infra/modules/run.ts).
	 */
	envModules?: () => string[];
	/**
	 * The modules the robot's observations carry while the run is on, as registry ids, asked at the episode's end.
	 * Every observation feeds them to the planner, so the run lists them whatever tools or code tier it exposed
	 * (nav_sim's range scan under --nav-scan, `obs/lidar:depth_scan`; ./infra/modules/run.ts).
	 */
	observes?: () => readonly string[];
	/**
	 * Whether the env server held the episode's commands to declared limits (the services' shared filter,
	 * components/limits.py: the gym bridge's --gym-limits), asked at the episode's end: the run then lists
	 * `exec/safety` (./infra/modules/run.ts).
	 */
	safety?: () => boolean;
	/** The `finish` tool: status/summary parameters and the result text. It always ends the episode. */
	finish: { description: string; parameters: TSchema; result: (params: Claim) => Result };
	/** Mount memory (../memory): the cell and the primitives that make up its recipe. */
	memory?: Omit<MemoryOptions, "robot" | "explore">;
	/** Mount exploration (../explore.ts, needs memory): restart the episode, and the robot's exploration prompt. */
	explore?: {
		reset: (result: Json, ctx: ExtensionContext, signal?: AbortSignal) => Promise<Result>;
		prompt: () => string;
		distil?: string | (() => string);
		rewrite?: [RegExp, string][];
		budget?: { sessions: number; attempts: number };
		/**
		 * A real robot: `reset` is the operator's scene reset (so request_scene_reset is hidden), and an
		 * attempt is solved by the operator's success verdict, which is marked `terminated` for exploration.
		 */
		operatorJudged?: boolean;
	};
	/** Mount the human-in-the-loop operator (../operator.ts). */
	operator?: { step: () => number; reset?: () => Promise<Json> };
	/** Mount code mode (../code, `--code`): the server's `code.run` over its primitive registry (`codeApi`), and how a run becomes an observation. */
	code?: CodeSpec;
	/** Mount the episode video (../video.ts). */
	video?: boolean;
	/**
	 * Mount the Flywheel recorder (../flywheel.ts, --collect-flywheel-data): what the robot's VLA
	 * observations and actions hold, and the default /flywheel-export selection (the current task).
	 */
	flywheel?: { spec: FlywheelSpec; select: () => string };
	/** Mount Show-Harness action units (../units): --units=true leaves only `act`, `finish` and its plugins' tools; --units=both adds them. */
	units?: UnitsSpec;
	/**
	 * Mount MotorMind mode (./modes/motormind, `--mm=true`): the env server's `mm_observe` and
	 * `mm_run_step`. Both run only while a robot tool holds the robot lock; outside it they throw.
	 */
	motormind?: MotorMindSpec;
	/** Mount Flash (../flash, `--model flash/replay`): the robot's plans and how it re-localizes them. */
	flash?: FlashHook;
	/**
	 * Mount visual differencing (../vdm.ts, `--vdm`): how many camera images an observation result
	 * carries, and the wrist one(s); a function when that depends on the robot's cameras (undefined: none yet).
	 */
	vdm?: VdmSpec | (() => VdmSpec | undefined);
	/** Mount the live 3D view (../viser.ts, `--viser`): its source and the episode's env server. */
	viser?: ViserSpec;
	/**
	 * Mount the XPolicyLab client (../xpolicy.ts, `--xpolicy <ws url>`): how the robot builds XPolicyLab's
	 * observation and executes one action of a chunk; it adds `xpolicy_act`, which a robot with a
	 * manifest declares there (`modules/xpolicy_act`, its `requires` gating the tool).
	 */
	xpolicy?: XPolicySpec | (() => XPolicySpec | undefined);
	/**
	 * Mount the LeRobot policy loader (../lerobot.ts, `--lerobot-policy <checkpoint>`): the robot's
	 * observation in the environment's own keys and one action applied; it adds `lerobot_act`, which a
	 * robot with a manifest declares there (`modules/lerobot_act`).
	 */
	lerobot?: LeRobotSpec | (() => LeRobotSpec | undefined);
	/**
	 * Simulation only (CaP-X's S1 tier): the env call behind `ground_truth_poses` (the server's
	 * `env.ground_truth_poses`). It registers `--privileged`; real robots leave it unset, so they have no such flag.
	 */
	groundTruth?: (names: string[] | undefined) => Promise<unknown>;
	/**
	 * The env server whose primitive registry (`code.api`, ./primitives/registry.ts) this robot runs
	 * on, once `start` connected it. The base fetches the declaration for the episode's tier
	 * (`privileged` under --privileged), records it and puts its digest in the result.
	 */
	codeApi?: () => RpcClient | undefined;
	/** The model servers `--serve-models` may start before `start` attaches to them (../model-services.ts). */
	services?: ModelServicesSpec;
	/**
	 * The robot's primitive manifest (./primitives/manifests/<manifest>.json): every tool registered
	 * with `primitive` takes its schema and description from it, and code mode renders its prompt
	 * from it. Without one the robot's tools carry their own schemas (`tool`).
	 */
	manifest?: string;
	/**
	 * The manifest's `{{name}}` variables (descriptions, enums). The base reads them at load, at every session start,
	 * and when it refuses a manifest tool's call for an argument it does not take (the refusal lists the schema's
	 * names); a mode that renders the manifest may read them at any turn.
	 */
	vars?: () => Vars;
	/**
	 * Whether this run has a capability a manifest entry `requires` (read after `start`); a tool whose
	 * requirements are unmet is not activated. `privileged` is --privileged; anything else is the robot's.
	 */
	capabilities?: (capability: string) => boolean;
};

/**
 * Define a robot on `pi`; call it before the robot registers its own handlers. The base owns:
 * - The task: the latest `robot_task` entry (from /robot-task or the dashboard) overrides the task
 *   flags; without one the flags are recorded as that entry. It is resolved before any mounted
 *   module's session_start runs.
 * - Startup, failing closed: every session starts with no active tools, and prompts and tool calls
 *   are refused until `start` succeeds. A failed start is shown in the UI, or without one printed
 *   to stderr as `[name] unavailable: ...` with exit code 1.
 * - The tool set (./infra/tool-set.ts): the planner calls only the tools the base and its modules
 *   activate; a call of any other tool is refused, calls from tools included. A tool pi activates by
 *   itself (an MCP server's, `codemode`, one registered after the start, a `--tools` entry when a tool
 *   registers) is declared in no request (`finish` hides it), deactivated at the start of every run
 *   and after every turn, and named once to the operator.
 * - Tool arguments: a call of a manifest tool that carries an argument its entry does not declare for
 *   tool mode is refused (at the gate, in `prepare`, and in the tool itself); a module's tool keeps its
 *   own schema and rules, and `finish` keeps the arguments its schema declares.
 * - Finish rules: pi stops early only when every result in a batch terminates, so tools registered
 *   with `tool` terminate when their batch also calls `finish`. `finish`, or a spent --max-turns /
 *   --time-limit / --max-cost budget, ends the episode, after which only `finish` runs.
 * - One `robot_result` entry per episode (and, without a UI, one `[name] {...}` stderr line): at the
 *   first agent_end after the episode ended, otherwise at session_shutdown once an agent ran, or
 *   `env_error: true` when the start failed. The robot breaking mid-episode (its env server exits,
 *   or a service stops answering: `RpcUnavailable` from a tool) ends the episode with
 *   `env_error: true` too. `planner_error` is set when the model's last reply was an error; evaluations treat both
 *   as invalid episodes, whatever the outcome. A language model's reply whose text holds a tool call left unparsed is
 *   sent back, at most twice an episode (with --text-actions, twice in a row); an episode still ending on one is scored as any other, and its result says
 *   so (`planner_unparsed_call`).
 * - The env server started with `serve`, pruning of older camera frames, the system prompt, the
 *   /robot-task and /robot-check (../check.ts) commands, the status published on `pi.events`, and
 *   the mounted modules.
 */
/** A tool call the serving stack failed to parse, left as reply text (e.g. `<x:invoke>...</x:function_calls>`). */
const LEAKED_CALL = /<\/?[\w-]*:?(?:function_calls|invoke|tool_call)\b|<[\w-]*:?parameter name=/;
/** How often an episode is sent back after a reply whose text holds an unparsed tool call (leakedToolCall). */
export const UNPARSED_RETRIES = 2;
/** The note that sends it back. */
export const UNPARSED_CALL_ENTRY = "robot_unparsed_call";
/** Planners that are no language model: each takes the loop's next request as its next step and reads no note. */
const NO_LANGUAGE_MODEL = new Set([
	"flash",
	"replay",
	"finetuned",
	"motormind",
	"humanclaw-psv",
	"human",
	"spar",
	"eta0",
	"prime",
	"ruar1",
]);

/**
 * Why a reply with no tool calls did not do what it meant: its text holds tool-call markup, so the model
 * called a tool the server never parsed and pi ends the run on a text reply (an unparsed call, not a
 * decision). Undefined for a reply with tool calls or plain text.
 */
export function leakedToolCall(content: readonly { type: string; text?: string }[]): string | undefined {
	if (content.some((c) => c.type === "toolCall")) return undefined;
	const text = content.map((c) => (c.type === "text" ? (c.text ?? "") : "")).join("");
	return LEAKED_CALL.test(text) ? "unparsed tool call in the reply text" : undefined;
}

export function defineRobot(pi: ExtensionAPI, spec: RobotSpec) {
	const { name } = spec;
	// Flags the base and its modules register from here on are tracked too (a robot starts it earlier).
	const tracked = trackFlags(pi);
	// What the base and its modules activate is what the planner may call (the tool_call gate below).
	const toolSet = ownToolSet(pi);
	registerConfig(pi);
	// A replay, loaded after the robot, withholds the calls still to come in a turn once one of its calls diverged from
	// the recording (./capabilities/replay). Its check is the robot's first tool_call handler: a withheld call is
	// blocked before the memory guard, the operator, the units verifier, the budget gate and the approval gate see it.
	let withholding: ((toolCallId: string) => string | undefined) | undefined;
	pi.events.on(WITHHOLD_EVENT, (check) => {
		withholding = check as typeof withholding;
	});
	pi.on("tool_call", (event) => {
		const reason = withholding?.(event.toolCallId);
		return reason === undefined ? undefined : { block: true, reason };
	});
	// --text-actions, --calls-per-turn (./planner): registered before the modules, so that every later handler reads a
	// reply's calls as tool calls, and none hears of a call that does not run.
	const ta = textActions(pi);
	const cpt = callsPerTurn(pi);
	pi.on("tool_call", (event) => {
		const reason = cpt.refuse(event.toolCallId);
		if (reason === undefined) return undefined;
		// After a `finish` that ran or a spent budget the episode is over for this call too, as at the gate below.
		const over = refusal(event.toolName);
		return over === undefined ? { block: true, reason } : { block: true, reason: over, terminate: true };
	});
	// A role's own tools and an agent's own arm (./planner/roles.ts, ./planner/team.ts), as early for the same reason.
	pi.on("tool_call", (event) => {
		const reason = ro?.refuse(event.toolCallId);
		if (reason === undefined) return undefined;
		const over = refusal(event.toolName);
		return over === undefined
			? { block: true, reason, ...(finishing ? { terminate: true } : {}) }
			: { block: true, reason: over, terminate: true };
	});
	const manifest: Manifest | undefined = spec.manifest ? loadManifest(spec.manifest) : undefined;
	// --tier / --preset (./infra/tiers.ts) read as the flags they expand to from here on.
	const tr = tiers(pi, {
		robot: name,
		code: spec.code !== undefined,
		units: spec.units !== undefined,
		motormind: spec.motormind !== undefined,
		vdm: spec.vdm !== undefined,
		groundTruth: spec.groundTruth !== undefined,
		memory: spec.memory !== undefined,
		xpolicy: spec.xpolicy !== undefined,
		vla: manifest?.primitives.some((e) => VLA_SKILLS.has(e.name)) ?? false,
		detections: manifest?.primitives.some((e) => e.name === "detect") ?? false,
		codeTiers: () =>
			["high", "low", "raw"].filter((t) =>
				manifest?.primitives.some((e) => e.side !== "ts" && e.doc.code && e.tier === t),
			),
	});
	let task: Record<string, string> = {};
	let ready = false;
	let failed: string | undefined;
	/** The perception servers that were off at this session's start (capabilities/optional-servers.ts). */
	let perceptionOff: Record<string, SkillState> = {};
	/** The ik service's backend (--ik, ./primitives/ik.ts), asked once the env server is up. */
	let ikService: string | undefined;
	/** The episode's primitive registry, when the robot declares `codeApi` and its server serves one. */
	let api: CodeApi | undefined;
	/** The robot broke during the episode: its env server exited, or a service stopped answering. */
	let broken: string | undefined;
	let ran = false;
	let ended = false;
	let reported = false;
	/** Who acted when no planner was asked (`ranWithoutPlanner`: a VLA-alone baseline). */
	let actedBy: Planner | undefined;
	let finishing = false;
	let claimed: Claim | undefined;
	let signal: AbortSignal | undefined;
	/** The `serve`d env server; `log` once it is up (its output goes there). */
	let server: { proc: ChildProcess; rpc: RpcClient; log?: string } | undefined;
	let turns = 0;
	let started: number | undefined;
	let outOfBudget: "turns" | "time" | "cost" | "tool_calls" | "tokens" | undefined;
	/** Planner tool calls that passed the budget gate, and the planner's tokens (input with cache reads and writes, output). */
	let toolCalls = 0;
	let tokens = { input: 0, output: 0 };
	/** SHA-256 of each distinct system prompt the episode's agent starts ran with (./context-version.ts). */
	let prompts: string[] = [];
	/** "provider/id" of each model that answered the planner this episode. */
	const plannerModels = new Set<string>();
	/** USD of this episode's model replies, as pi prices them from models.json. */
	let cost = 0;
	let plannerError: string | undefined;
	/** The last reply's unparsed tool call (leakedToolCall) and the provider that wrote it. */
	let unparsed: string | undefined;
	let unparsedBy: string | undefined;
	/** The planner's replies this episode, how often the episode was sent back for an unparsed call, and after which reply. */
	let replies = 0;
	let resent = 0;
	let resentAfter = 0;
	/** The --time-limit deadline aborted the run: the reply it cut off is not a planner failure. */
	let timedOut = false;
	/** The provider of each assistant message this episode (./planner.ts). */
	let providers: string[] = [];
	/** Ends the episode when the --time-limit wall-clock budget runs out, even mid-call. */
	let deadline: ReturnType<typeof setTimeout> | undefined;
	pi.registerFlag("keep-images", {
		type: "string",
		default: String(spec.keepImages),
		description: "Camera frames kept in context",
	});
	pi.registerFlag("image-trim-every", {
		type: "string",
		default: "0",
		description:
			"Stub older camera frames N at a time (0 = every turn; 8 on the selfhost provider): between cuts each request starts with the previous one's prompt, which an endpoint's prefix cache reuses; --keep-images to --keep-images+N-1 frames stay",
	});
	// One auxiliary VLM for VDM, the units verifier and check_attached (PARAMS.md 2.4); a role that needs
	// another model names it in the deployment's aux.<role> (./infra/config.ts).
	pi.registerFlag("aux-model", {
		type: "string",
		default: "",
		description:
			"Model (provider/id) of the auxiliary VLM calls: VDM, the units verifier and video_ref, check_attached (default: the session's model)",
	});
	// One owner for the flag units and code mode both read (PARAMS.md 2.5).
	pi.registerFlag("stateless", {
		type: "boolean",
		default: false,
		description: "Units / code mode: keep only the task and the latest observation turn in context",
	});
	pi.registerFlag("anchor-image", {
		type: "boolean",
		default: false,
		description: "Also keep the episode's first camera frame (OpenETA's visual-history anchor) beyond --keep-images",
	});
	const anchored = () => pi.getFlag("anchor-image") === true;
	// A string flag (true / false) like --units: pi keeps a boolean flag's given value verbatim, so `=false` would read true.
	pi.registerFlag(REPLAY_THINKING, {
		type: "string",
		default: "false",
		description:
			"Send earlier turns' thinking back with every request (true / false / none / frames; false keeps only the latest turn's, none not even that, frames until the camera frames before it are stubbed; pi's own behaviour is true; none on the selfhost provider)",
	});
	pi.registerFlag(CACHE_BREAKPOINTS, {
		type: "string",
		default: "false",
		description:
			"Mark the task message and the newest message as explicit prompt-cache breakpoints, for an OpenAI-compatible server that caches prompt prefixes at marked points (true / false, true on the selfhost provider; servers without such caching ignore the marker; ./planner/cache-breakpoints.ts)",
	});
	pi.registerFlag("max-turns", {
		type: "string",
		default: String(spec.budget?.turns ?? 0),
		description: "Planner turn budget (0 = none)",
	});
	pi.registerFlag("time-limit", {
		type: "string",
		default: String(spec.budget?.seconds ?? 0),
		description: "Planner wall-time budget from the first prompt, s (0 = none)",
	});
	pi.registerFlag("max-tool-calls", {
		type: "string",
		default: "0",
		description: "Planner tool-call budget, finish excluded (0 = none)",
	});
	pi.registerFlag("max-tokens", {
		type: "string",
		default: "0",
		description:
			"Planner token budget: input (cache reads and writes included) plus output, as pi reports usage (0 = none)",
	});
	pi.registerFlag("max-cost", {
		type: "string",
		default: "0",
		description:
			"Planner cost budget in USD (the planner's replies and the side VLM calls), as pi prices them from models.json (0 = none)",
	});
	if (spec.groundTruth)
		pi.registerFlag("privileged", {
			type: "boolean",
			default: false,
			description: "Simulation only: add ground_truth_poses (object poses from the simulator) and mark the result",
		});
	const privileged = () => spec.groundTruth !== undefined && pi.getFlag("privileged") === true;

	// Registered before the modules, so the task is resolved before memory's session_start reads it.
	// --require-skills: the optional skill and perception servers a run insists on (capabilities/optional-servers.ts).
	registerSkillFlags(pi);
	pi.on("session_start", (_event, ctx) => {
		// The session's planner provider: its PROVIDER_DEFAULTS (./infra/params.ts) stand in for the
		// registered defaults of the flags they name, unless given (a fallback/, ensemble/, roles/ or score/ model is its own provider).
		tracked.provider = ctx.model?.provider;
		perceptionOff = {};
		ikService = undefined;
		ready = ran = ended = reported = finishing = false;
		failed = broken = claimed = started = plannerError = outOfBudget = actedBy = unparsed = unparsedBy = undefined;
		timedOut = false;
		replies = resent = resentAfter = 0;
		clearTimeout(deadline);
		deadline = undefined;
		// A service that stopped answering ended the last episode; this one may find it restarted.
		forgetUnresponsive();
		turns = cost = toolCalls = 0;
		providers = [];
		tokens = { input: 0, output: 0 };
		prompts = [];
		plannerModels.clear();
		pi.setActiveTools([]);
		const picked = ctx.sessionManager
			.getBranch()
			.filter((e) => e.type === "custom" && e.customType === TASK_ENTRY && (e.data as Json)?.robot === name)
			.pop();
		const data = picked?.type === "custom" ? (picked.data as Json) : undefined;
		task = Object.fromEntries(spec.task.map((k) => [k, String(data ? data[k] : (pi.getFlag(k) ?? ""))]));
		if (!picked) pi.appendEntry(TASK_ENTRY, { robot: name, ...task });
	});

	const mem = spec.memory
		? memory(pi, {
				robot: name,
				...spec.memory,
				explore: spec.explore ? () => pi.getFlag("explore") === true : undefined,
			})
		: undefined;
	const video = spec.video ? episodeVideo(pi) : { frame: (_image: NdArray) => {} };
	const fly = spec.flywheel
		? flywheel(pi, spec.flywheel.spec, spec.flywheel.select, (): Record<string, unknown> => co?.episodeMark() ?? {})
		: undefined;
	// A replay with no program is a configuration error: the episode is invalid, like a failed start.
	const fl = spec.flash ? flash(pi, spec.flash, { invalid: (why) => fail(why) }) : undefined;
	// The `fallback/<primary>` planner (../fallback.ts), only when `--fallback-model` is on the command line.
	const fb = fallback(pi);
	// The `ensemble/<base>` planner (../ensemble.ts), only with `--model ensemble/...` on the command line.
	const en = ensemble(pi);
	// The `roles/<base>` planner (../roles.ts), only with `--model roles/...` on the command line.
	const ro = roles(pi);
	// The `score/<base>` sample-and-score planner (./planner/score.ts), only with `--model score/...` on the command line.
	const sc = score(pi);
	// The `motormind/<base>` mission player (./modes/motormind/provider.ts), only with --model motormind/... on the
	// command line; its agent_end wrap-up is registered here, before the result's (DESIGN §1.2).
	const mp = motormindProvider(pi);
	// The `human/operator` model (../human.ts), only when a human/... model is on the command line.
	human(pi);
	// --web-tools keeps the pi packages' web_search / web_fetch active (./web.ts); --object-memory (./objects.ts).
	const web = webTools(pi);
	// --only-tools: a fixed skill list (./primitives/only-tools.ts).
	const only = onlyTools(pi);
	// --progress: the planner's subtask list (./capabilities/progress.ts).
	const prog = progress(pi, () =>
		vf.subgoals() ? (text, ctx, signal) => vf.checkSubgoal(text, "progress", ctx, signal) : undefined,
	);
	const objs = objectMemory(pi, {
		robot: name,
		scene: () => task,
		step: () => (ready ? spec.status?.().step : undefined),
	});
	// --listen: the operator's speech from a recorder's spool folder, as text (./observation/listen.ts). Mounted
	// before the robot's own session handlers: its input handler waits for the spoken request before the robot's
	// prompt handling, and its watch stops at shutdown before the result is written.
	const lis = listen(pi, {
		robot: name,
		step: () => (ready ? spec.status?.().step : undefined),
		live: () => ready && !ended,
		over: () => ended || failed !== undefined,
		// An episode that broke during the wait for the spoken request records what broke it (the env server's exit
		// and its log), not the wait that ended with it.
		unavailable: (why, ctx) => {
			unavailable(broken ?? why, ctx);
			publish();
		},
	});
	// --retrieval, --recall: how examples are ranked, and the planner's own search of the libraries (./capabilities/recall.ts).
	const rc = recall(pi, {
		robot: name,
		task: () => task,
		step: () => (ready ? spec.status?.().step : undefined),
		memory: () => (mem?.section() === undefined ? undefined : mem.render("{{memory_dir}}")),
		skills: () => ha.tools(),
		library: () => libraryItems(ls.skills()),
		finds: () => ls.searched(),
		demos: () => {
			const use = dm.use();
			return use?.kind === "retrieved" ? use.source : undefined;
		},
	});
	// A robot that starts its model servers can start the speech recognizer, the embedding server and the detector too;
	// `all` includes them only with --listen, with --retrieval dense | hybrid, and with a --detector they serve.
	const models = spec.services
		? modelServices(pi, {
				...spec.services,
				models: [...spec.services.models, { ...ASR, inAll: lis.on }, { ...EMBED, inAll: rc.local }, DETECTOR(pi)],
			})
		: undefined;
	/** A successful scene reset also restarts the units state (accumulated yaw, gripper, plan). */
	const resetsUnits =
		<A extends unknown[], R>(reset: (...args: A) => Promise<R>) =>
		async (...args: A) => {
			const r = await reset(...args);
			un?.reset();
			mm?.reset();
			return r;
		};
	const operatorReset = spec.operator?.reset;
	const channel = operatorChannel(pi);
	const op = spec.operator
		? operator(pi, { ...spec.operator, ...(operatorReset ? { reset: resetsUnits(operatorReset) } : {}) }, channel)
		: {
				tools: () => [],
				check: () => {},
				result: () => ({}),
				sceneReset: async (..._args: unknown[]) => ({ error: "no operator is mounted" }),
				refuse: (_name: string): string | undefined => undefined,
			};
	// --ask-operator, --operator-answers: the planner's questions to the operator, or to a script in their place
	// (./capabilities/ask-operator.ts), on every robot.
	const qu = askOperator(pi, {
		channel,
		check: () => op.check(),
		fields: spec.task,
		task: () => task,
		step: () => (ready ? (spec.operator?.step() ?? spec.status?.().step) : undefined),
	});

	const vz = spec.viser ? viserView(pi, spec.viser) : undefined;
	const status = (): RobotStatus => ({
		robot: name,
		fields: spec.task,
		task,
		ready,
		ended,
		claimed: claimed?.status ?? null,
		summary: claimed?.summary ?? null,
		...(ready ? spec.status?.() : {}),
		...(vz?.port ? { viser_port: vz.port } : {}),
	});

	/** Every tool registered with `tool` (the robot's own and the units'): ../gumi holds them all during a takeover. */
	const robotTools: string[] = [];
	/** The tools the session's start activated (the result's `modules` reads the manifest entries behind them). */
	let activated: string[] = [];
	const defs = new Map<string, { description: string; parameters: TSchema; call: Call }>();
	let sessionCtx: ExtensionContext | undefined;
	/**
	 * One robot call at a time, the agent's or an operator's manual one (../dashboard): each waits for
	 * the one before it (an abort gives up the wait), so neither overwrites the other's `signal`.
	 */
	let robotQueue: Promise<void> = Promise.resolve();
	/** Robot calls running or waiting their turn. */
	let robotCalls = 0;
	/**
	 * The lock a call inside `exclusive` holds, `held` until it releases it: what `spec.motormind`'s
	 * callbacks assert. The async context alone would also admit a timer or promise the call created
	 * that runs after the release.
	 */
	const holding = new AsyncLocalStorage<{ held: boolean }>();
	async function exclusive<T>(sig: AbortSignal | undefined, run: () => Promise<T>): Promise<T> {
		const before = robotQueue;
		const waits = robotCalls > 0;
		robotCalls++;
		let release = () => {};
		const mine = new Promise<void>((resolve) => {
			release = resolve;
		});
		robotQueue = before.then(() => mine);
		try {
			// Only a call that has to wait may give up (an abort); with the robot free it runs, and handles its signal itself.
			if (waits)
				await new Promise<void>((resolve, reject) => {
					const abort = () => reject(new Error("aborted while another robot call ran"));
					if (sig?.aborted) return abort();
					sig?.addEventListener("abort", abort, { once: true });
					before.then(() => {
						sig?.removeEventListener("abort", abort);
						resolve();
					});
				});
			const lock = { held: true };
			try {
				return await holding.run(lock, run);
			} finally {
				lock.held = false;
			}
		} finally {
			robotCalls--;
			release();
		}
	}
	/** Register a sequential robot tool; its result terminates the batch when the batch also calls `finish`. */
	/** The manifest's tool entry for `toolName`; under --privileged its privileged variant when it has one. */
	function manifestTool(toolName: string) {
		const all = manifest?.primitives.filter((e) => e.name === toolName && e.side !== "code" && e.doc.tool) ?? [];
		const priv = all.find((e) => e.tier === "privileged");
		return (privileged() && priv) || all.find((e) => e.tier !== "privileged") || priv;
	}
	type PrimitiveRun = (params: any, signal: AbortSignal | undefined, ctx: ExtensionContext) => Promise<Result>;
	/** Tools whose schema and description come from the manifest, with what they were registered with. */
	const declared = new Map<string, { run: PrimitiveRun; registered: string }>();
	/**
	 * Why a call of a manifest tool does not run with these arguments, else undefined: it carries one the tool does
	 * not take. pi's validation keeps the keys a schema does not declare, and most of these tools hand their arguments
	 * to the env server's method, which can take more keywords than the tool offers (a program's options, keywords no
	 * mode declares). A module's tool (act, run_code) keeps its own schema and rules.
	 */
	function stray(toolName: string, args: unknown): string | undefined {
		// The entry in force now (its privileged variant under --privileged). The refusal lists what its schema offers:
		// those names are built for a refusal only, so a call that carries nothing stray reads no variables.
		const entry = declared.has(toolName) ? manifestTool(toolName) : undefined;
		if (!entry) return undefined;
		const offered = () => Object.keys(toolSchema(entry, spec.vars?.() ?? {}).properties);
		const why = strayArguments(args, toolArguments(entry), offered);
		return why === undefined ? undefined : strayRefusal(toolName, why);
	}
	function tool<P extends TSchema>(
		toolName: string,
		description: string,
		parameters: P,
		run: (params: Static<P>, signal: AbortSignal | undefined, ctx: ExtensionContext) => Promise<Result>,
	) {
		// A robot with a manifest: the manifest's schema and description win (a module-owned entry keeps the module's).
		const declaredEntry = manifestTool(toolName);
		// use_skill is the platform's, on whichever robot runs programs, and rl_policy_act is the policy loop's: no
		// manifest declares them (an entry would change the manifest digest of runs that never mount them).
		if (manifest && !declaredEntry && toolName !== USE_SKILL_TOOL && toolName !== RL_POLICY.tool)
			throw new Error(`${name}: tool ${toolName} is not declared in manifests/${spec.manifest}.json`);
		if (declaredEntry && !declaredEntry.module) {
			const vars = spec.vars?.() ?? {};
			description = toolDescription(declaredEntry, vars);
			parameters = toolSchema(declaredEntry, vars) as unknown as P;
			declared.set(toolName, {
				run: run as unknown as PrimitiveRun,
				registered: JSON.stringify([description, parameters]),
			});
		}
		if (!robotTools.includes(toolName)) robotTools.push(toolName);
		const call: Call = async (params, sig, ctx) => {
			// The gate and `prepare` refuse a call with a stray argument before it gets here; one that came another way
			// (an extension that runs the tool object itself) does not run either.
			const extra = stray(toolName, params);
			if (extra) throw new Error(extra);
			signal = sig;
			try {
				return { ...(await run(params as Static<P>, sig, ctx)), terminate: finishing };
			} catch (err) {
				if (err instanceof RpcUnavailable) fail(err.message);
				// A server error reaches the model as one line with the server's message, never a traceback.
				const clean = serverError(err);
				if (clean !== undefined) throw clean;
				throw err;
			} finally {
				signal = undefined;
			}
		};
		const locked: Call = (params, sig, ctx) => exclusive(sig, () => call(params, sig, ctx));
		defs.set(toolName, { description, parameters, call });
		pi.registerTool({
			name: toolName,
			label: toolName,
			description,
			parameters,
			executionMode: "sequential",
			execute: (_id, params, sig, _onUpdate, ctx) => locked(params, sig, ctx),
		});
	}
	/** Register the manifest's tool `toolName` (its schema and description from the manifest) with `run`. */
	function primitive(toolName: string, run: PrimitiveRun) {
		if (!manifest) throw new Error(`${name}: primitive(${toolName}) needs a manifest in the robot spec`);
		const e = manifestTool(toolName) ?? toolEntry(manifest, toolName);
		const vars = spec.vars?.() ?? {};
		tool(toolName, toolDescription(e, vars), toolSchema(e, vars), run);
	}
	/** At session start: re-register the manifest tools whose variables changed with the flags. */
	function refreshPrimitives() {
		if (!manifest) return;
		const vars = spec.vars?.() ?? {};
		for (const [toolName, d] of [...declared]) {
			const e = manifestTool(toolName) ?? toolEntry(manifest, toolName);
			if (JSON.stringify([toolDescription(e, vars), toolSchema(e, vars)]) !== d.registered)
				tool(toolName, "", Type.Object({}), d.run);
		}
	}
	/** Whether the run has a capability (`requires` of a manifest entry). */
	const has = (capability: string): boolean =>
		capability === "privileged"
			? privileged()
			: capability === "motormind"
				? mm?.on() === true
				: (spec.capabilities?.(capability) ?? false);
	/**
	 * Drop the tools whose manifest entry this run cannot serve (unmet `requires`). The entry is the one the tool is
	 * registered from (`manifestTool`): under --privileged a privileged twin that needs no SAM 3 serves without it,
	 * though the twin listed first needs it.
	 */
	const servable = (names: string[]) =>
		manifest
			? names.filter((n) => {
					const e = manifestTool(n) ?? manifest.primitives.find((p) => p.name === n && p.side !== "code");
					return !e || available(e, has);
				})
			: names;
	// The episode's claim is the first finish that runs: a later finish is refused, before any other hook (the units
	// verifier's lift included) hears of it. pi ends a batch after finish only when every call of it terminates, so a
	// call beside finish that fails (a tool pi does not know, arguments that do not validate, a tool that throws)
	// gives the planner another turn after it has seen finish's result. A finish a hook refused made no claim, and
	// a spent budget does not keep the first finish from running.
	pi.on("tool_call", (event) =>
		event.toolName === "finish" && claimed !== undefined
			? { block: true, reason: "The episode is finished.", terminate: true }
			: undefined,
	);
	/** Why someone else holds the robot now (HELD_EVENT), when anyone can. */
	let held: (() => string | undefined) | undefined;
	pi.events.on(HELD_EVENT, (f) => {
		held = f as () => string | undefined;
	});
	// An operator's unit (../gumi) passes the gates an `act` call passes, without counting as a planner turn.
	const un = spec.units
		? units(pi, spec.units, tool, () => task, {
				// Exploration's `reset` and the operator's `request_scene_reset` move the robot too.
				tools: () => [...robotTools, "reset", "request_scene_reset"],
				refuse: () => refusal("act") ?? op.refuse("act"),
				moves: (t) => moves(t),
				// The finish check's lift is a motion like an `act` call: the same gates, asked of the lift (no
				// budget: the planner asked for none).
				lift: async (lift, ctx) => {
					const now = () =>
						(!ready ? `${name} is not available.` : undefined) ??
						(broken !== undefined ? `The robot failed: ${broken}.` : undefined) ??
						op.refuse("act") ??
						held?.() ??
						loop.pending();
					// Asked again once the approval is in: a prompt takes an operator's time, and things change meanwhile.
					return now() ?? (await ap.review("act", lift, ctx, "the finish check's lift (act MV_UP)")) ?? now();
				},
				// The observation's images and its wrist views (../finetuned checks --ft-cameras against them).
				views: () => (typeof spec.vdm === "function" ? spec.vdm() : spec.vdm),
			})
		: undefined;
	const co = spec.code
		? code(pi, spec.code, tool, () => task, {
				unitsOn: () => un?.mode() !== undefined,
				privileged,
				// --approval already asked the operator about run_code: one prompt, not two.
				confirmed: (program) => ap.consumeApproved(program),
				robot: name,
				ready: () => ready && broken === undefined,
				// --code-oracle ran a reference program instead of the model: the episode ran and is over.
				oracleRan: () => {
					ran = ended = true;
				},
				recorder: fly,
				manifest,
				has,
				vars: () => spec.vars?.() ?? {},
				// The harness's tools (--harness, mounted below): what the start read.
				harnessTools: () => ha.tools(),
				// And the skill library's functions (--skill-library, mounted below).
				librarySkills: () => ls.code(),
				replan: { steps: () => rp.programSteps(), stopped: (t, steps) => rp.programStopped(t, steps) },
			})
		: undefined;
	/** `spec.motormind`'s callbacks as the mode gets them: they refuse to run outside the robot lock. */
	const underLock =
		<A extends unknown[], R>(what: string, fn: (...args: A) => Promise<R>) =>
		async (...args: A): Promise<R> => {
			if (holding.getStore()?.held !== true)
				throw new Error(
					`${name}: spec.motormind.${what} runs only under the robot lock (inside a robot tool call)`,
				);
			return fn(...args);
		};
	const mm = spec.motormind
		? motormind(
				pi,
				{
					observe: underLock("observe", spec.motormind.observe),
					runStep: underLock("runStep", spec.motormind.runStep),
					endpoint: spec.motormind.endpoint,
					truth: spec.motormind.truth,
					expect: spec.motormind.expect,
					task: spec.motormind.task,
				},
				tool,
				{
					robot: name,
					otherMode: (): string | undefined => (un?.mode() ? "--units" : co?.mode() ? "--code" : undefined),
				},
			)
		: undefined;
	const vd = spec.vdm
		? vdm(
				pi,
				spec.vdm,
				() => [...robotTools, "reset", "request_scene_reset"],
				() =>
					spec.status?.().language ||
					Object.entries(task)
						.map(([k, v]) => `${k} ${v}`)
						.join(", "),
			)
		: undefined;
	const watchRun = (tool: string, input: RunInput) => rp.watch(tool, input);
	const xp = spec.xpolicy ? xpolicy(pi, spec.xpolicy, tool, name, () => task, watchRun) : undefined;
	const lr = spec.lerobot ? lerobot(pi, spec.lerobot, tool, watchRun) : undefined;
	// --rl-policy: the same loop over a trained RL policy file, for the robots that feed a LeRobot one.
	const rlp = spec.lerobot ? lerobot(pi, spec.lerobot, tool, watchRun, RL_POLICY) : undefined;
	// --verify: a success finish is judged from the latest camera views first (./planner/verify.ts). Units mode has
	// its own check.
	const vf = verify(pi, {
		robot: name,
		views: () => (typeof spec.vdm === "function" ? spec.vdm() : spec.vdm),
		tools: () => [...robotTools, "reset", "request_scene_reset"],
		task: () =>
			spec.status?.().language ||
			Object.entries(task)
				.map(([k, v]) => `${k} ${v}`)
				.join(", "),
		arms: () => sessionArms(),
		ownCheck: () => (un?.mode() ? "--units" : mm?.on() ? "--mm" : undefined),
		unitsVerify: () => un?.verifying() === true,
		subgoals: () => (prog.on() ? "--progress" : ro?.upper() ? "--roles" : undefined),
		moves: (t) => moves(t),
		fields: spec.task,
		episode: () => task,
		privileged,
		poses:
			spec.groundTruth &&
			((names) =>
				exclusive(
					sessionCtx?.signal,
					async () =>
						(await spec.groundTruth?.(names)) as Awaited<ReturnType<NonNullable<VerifyOptions["poses"]>>>,
				)),
		solved: () => (ready ? spec.status?.().solved : undefined),
	});
	ro?.check(() =>
		vf.subgoals() && sessionCtx
			? (text, signal) => vf.checkSubgoal(text, "hierarchy", sessionCtx as ExtensionContext, signal)
			: undefined,
	);
	// --critic: a model's diagnosis is appended to a failed robot call's result, and with after_action to a motion that
	// it judges did not work (./planner/critic.ts).
	const cr = critic(pi, {
		views: () => (typeof spec.vdm === "function" ? spec.vdm() : spec.vdm),
		tools: () => [...robotTools, "reset", "request_scene_reset"],
		failedCall: spec.failedCall,
		moves: (t) => moves(t),
		task: () =>
			spec.status?.().language ||
			Object.entries(task)
				.map(([k, v]) => `${k} ${v}`)
				.join(", "),
	});
	// --replan-every, --replan-on: when a policy skill or a program that runs is stopped for the planner to decide again
	// (./planner/replan.ts).
	const rp = replan(pi, {
		tools: () => ({
			...spec.replan,
			...(spec.xpolicy ? { xpolicy_act: { chunks: true, stall: true, monitor: true } } : {}),
			// One observation and one action per step: it has no chunk to count, and its observation is the environment's
			// own, in which the platform finds neither a pose nor a camera.
			...(spec.lerobot ? { lerobot_act: {}, rl_policy_act: {} } : {}),
		}),
		program: () => (co ? { tool: co.programTool(), counted: co.countsSteps() } : undefined),
		motormind: () => mm?.on() === true,
		task: () =>
			spec.status?.().language ||
			Object.entries(task)
				.map(([k, v]) => `${k} ${v}`)
				.join(", "),
		ctx: () => sessionCtx,
	});
	// --ask-image: the planner's question about the latest camera views (./observation/ask-image.ts).
	const ask = askImage(pi, {
		robot: name,
		views: () => (typeof spec.vdm === "function" ? spec.vdm() : spec.vdm),
		tools: () => [...robotTools, "reset", "request_scene_reset"],
		task: () =>
			spec.status?.().language ||
			Object.entries(task)
				.map(([k, v]) => `${k} ${v}`)
				.join(", "),
	});
	// --detector: what finds the objects the planner names (./primitives/detector.ts), over the robot's detection rig.
	const dt = detector(pi, { exclusive, report: (rig) => detectionReport(pi, rig) });
	// --spatial: what is kept of the camera views (./primitives/spatial.ts), over the same frames.
	const sp = spatial(pi, { robot: name, exclusive, report: (rig) => detectionReport(pi, rig) });
	let groundTruthRegistered = false;
	/** `--privileged`: register `ground_truth_poses` at the first start that asks for it (off registers nothing), and name it. */
	function groundTruth(): string[] {
		const poses = spec.groundTruth;
		if (!poses || !privileged()) return [];
		if (!groundTruthRegistered) {
			groundTruthRegistered = true;
			tool(
				"ground_truth_poses",
				"Privileged simulator ground truth: world-frame poses of the scene's objects, as pos [x, y, z] in m and quat_xyzw. Omit names for every object; names must come from that list.",
				Type.Object({
					names: Type.Optional(Type.Array(Type.String(), { description: "Object names (default: all)" })),
				}),
				async ({ names }) => toolResult((await poses(names)) as Record<string, unknown>),
			);
		}
		return ["ground_truth_poses"];
	}
	const publish = () => pi.events.emit(STATUS_EVENT, status());

	async function stop() {
		lis.stop();
		const s = server;
		server = undefined;
		if (s) await shutdown(s.proc, s.rpc);
		await xp?.stop();
		await spec.stop?.();
		await models?.stop();
	}

	pi.on("session_start", async (_event, ctx) => {
		sessionCtx = ctx;
		await stop();
		try {
			// A flag the robot cannot honour fails closed, before the robot boots.
			const misconfigured =
				configProblem(pi) ??
				paramsError(pi) ??
				replayThinkingError(pi) ??
				cacheBreakpointsError(pi) ??
				mem?.configError() ??
				tr.configError() ??
				ha.configError(ctx.model?.provider) ??
				ls.configError(ctx.model?.provider) ??
				un?.configError() ??
				co?.configError() ??
				mm?.configError(ctx) ??
				ap.configError(ctx.hasUI) ??
				vf.configError(ctx.model) ??
				ask.configError() ??
				qu.configError() ??
				cr.configError() ??
				rp.configError() ??
				ta.configError(ctx.model?.provider) ??
				cpt.configError(ctx.model?.provider) ??
				only.configError() ??
				dm.configError() ??
				rc.configError() ??
				dt.configError() ??
				sp.configError() ??
				lis.configError() ??
				pf.configError(ctx.model?.provider) ??
				extrasInPureMode(pi, ctx.model?.provider);
			if (misconfigured) throw new Error(misconfigured);
			api = undefined;
			await models?.start();
			// --listen's speech recognizer must answer before the robot boots (it may have just been started above).
			await lis.start();
			// So must the embedding server of --retrieval dense | hybrid.
			await rc.start();
			// A perception tool whose server does not answer stays inactive (capabilities/optional-servers.ts).
			const probed = await probePerception(pi, servable(await spec.start(ctx)));
			const tools = only.filter(name, probed.keep);
			perceptionOff = probed.off;
			// The robot can say its task now: rank the examples by it where embeddings do (./capabilities/demos.ts).
			await dm.prepare();
			ikService = await ikBackend(pi);
			refreshPrimitives();
			// The robot's configuration (its cameras) is known now: the units read its wrist view again.
			un?.started(ctx);
			await vz?.start(ctx, servicesDir(pi));
			const client = spec.codeApi?.();
			if (client) {
				api = await fetchCodeApi(client, privileged() ? "privileged" : undefined);
				if (api) pi.appendEntry(CODE_API_ENTRY, api);
			}
			pi.events.emit(CODE_API_EVENT, api);
			// Code mode fetches its tier of the registry once the robot is up and registers run_code.
			// A primitive whose perception server does not answer is left out of its prompt, as its tool is of the tools.
			const coded =
				(await co?.start(async (entries) => {
					const up = () => entries.filter((e) => !needsOffServer(e, perceptionOff));
					// A server the tools' probe found off is not waited for again.
					const asked = await probePerception(
						pi,
						up().map((e) => e.name),
					);
					perceptionOff = { ...perceptionOff, ...asked.off };
					return up();
				})) ?? [];
			// A tier without the simulator's ground truth refuses a primitive of its own tier that gives the programs the
			// simulator's object coordinates (./infra/tiers.ts `groundTruthConflict`). The tier's primitives follow the
			// robot's capabilities, read after its start, so this is the first point that knows them.
			const isolation = tr.primitivesError([...(co?.entries() ?? []), ...(co?.skillEntries() ?? [])]);
			if (isolation) throw new Error(isolation);
			// --xpolicy connects the policy server for this episode (fails closed) and adds xpolicy_act,
			// as far as the manifest's `requires` for it are met.
			const xpTools = servable((await xp?.start()) ?? []);
			// --lerobot-policy starts (or attaches) the policy server, checks the robot feeds it and adds lerobot_act.
			const lrTools = servable([...((await lr?.start()) ?? []), ...((await rlp?.start()) ?? [])]);
			// MotorMind mode: one observation under the robot lock proves the env server's mm RPCs and base frame.
			const mmOn = mm?.on() === true;
			if (mm && mmOn) await exclusive(undefined, () => mm.started());
			// Pure units, code or MotorMind mode hides the robot's own tools and memory's (Show-Harness's pure mode).
			const mode = mmOn ? "pure" : (un?.mode() ?? co?.mode());
			// The units' tools only when units mode is on (a robot mounts units and code mode both).
			const unitTools = un?.mode() ? un.tools() : [];
			// A mode with its own prompt keeps memory: its section is appended (before_agent_start) and the
			// file tools stay, so --units=true / --code=true still read the corpus. MotorMind's does not.
			const memTools = mode === "pure" && !mmOn && mem?.section() !== undefined ? mem.tools : [];
			const own = mmOn
				? [...servable(mm?.tools() ?? []), "finish"]
				: mode === "pure"
					? [...unitTools, ...coded, ...memTools, "finish"]
					: [...tools, ...(mem?.tools ?? []), ...(mode === "both" ? [...unitTools, ...coded] : [])];
			// MotorMind mode activates its two tools and finish, nothing else.
			activated = mmOn
				? own
				: [
						...new Set([
							...own,
							...xpTools,
							...lrTools,
							...op.tools(),
							...groundTruth(),
							...web.tools(),
							...objs.tools(),
							...prog.tools(),
							...ask.tools(),
							...qu.tools(),
							...rc.tools(),
							...dt.tools(),
							...sp.tools(),
							...pf.tools(),
							// A library's code outside code mode: use_skill, which code mode's start registered.
							...(co?.mode() ? [] : coded),
							...ls.tools(),
							// Pure units and code mode keep --listen's messages and leave its tool out (./primitives/optional.ts).
							...(mode === "pure" ? [] : lis.tools()),
						]),
					];
			const unstoppable = rp.startError(activated) ?? vf.startError(activated) ?? ro?.startError(activated, crewRun);
			if (unstoppable) throw new Error(unstoppable);
			pi.setActiveTools(activated);
			// One more look at the spool before the robot is up: what was said while it started is never heard.
			await lis.poll();
			ready = true;
		} catch (err) {
			// The env server's own error (a traceback behind an RPC error) is in its log: the message names it.
			unavailable(withServerLog(message(err), server?.log), ctx);
		}
		pi.events.emit(PRIMITIVES_EVENT, primitives);
		publish();
	});

	/**
	 * The episode cannot run (the start failed, or --listen-as instruction heard no request in time): without a robot
	 * there is nothing to act on, so no tools, the result is an env_error, and a non-interactive run exits.
	 */
	function unavailable(why: string, ctx: ExtensionContext) {
		ready = false;
		failed = why;
		pi.setActiveTools([]);
		if (ctx.hasUI) ctx.ui.notify(`${name} unavailable: ${why}`, "error");
		else {
			console.error(`[${name}] unavailable: ${why}`);
			process.exitCode = 1;
			ctx.shutdown();
		}
	}

	const primitives: PrimitivesHandle = {
		robot: name,
		manifest,
		vars: () => spec.vars?.() ?? {},
		has,
		tools: () =>
			pi
				.getActiveTools()
				.filter((t) => defs.has(t))
				.map((t) => {
					const { description, parameters } = defs.get(t) as { description: string; parameters: TSchema };
					return { name: t, description, parameters };
				}),
		prepare(toolName, args) {
			const def = defs.get(toolName);
			if (!def || !sessionCtx || !pi.getActiveTools().includes(toolName))
				throw new Error(`${toolName} is not an active ${name} tool`);
			const why = refusal(toolName) ?? op.refuse(toolName);
			if (why) throw new Error(why);
			const tool = { name: toolName, description: def.description, parameters: def.parameters };
			const params = validateToolArguments(tool, {
				type: "toolCall",
				id: "operator",
				name: toolName,
				arguments: args as Json,
			});
			// The page's form offers the schema's fields; another client's stray argument is refused like one that does
			// not fit the schema.
			const extra = stray(toolName, params);
			if (extra) throw new Error(extra);
			const ctx = sessionCtx;
			// After waiting its turn the gates are checked again: the episode may have ended meanwhile.
			return (sig) =>
				exclusive(sig, () => {
					const late = refusal(toolName) ?? op.refuse(toolName);
					if (late) throw new Error(late);
					return def.call(params, sig, ctx);
				});
		},
	};

	/** The robot broke mid-episode: end the episode; its result is an env_error. */
	function fail(why: string) {
		broken ??= why;
		ended = true;
		// A prompt waiting for the spoken request (--listen-as instruction) has nothing left to wait for.
		lis.ended();
		publish();
	}

	let recordedPrompt: string | undefined;
	let recordedTools = "";
	let forcing = false;
	/** The tools pi activated by itself that the operator was told of this session. */
	const told = new Set<string>();
	/** Tools withdrawn since the operator was last told: a later handler may still grant one (a module's tool). */
	let withdrawn: string[] = [];
	pi.on("session_start", () => {
		recordedPrompt = undefined;
		recordedTools = "";
		forcing = false;
		told.clear();
		withdrawn = [];
	});
	/** Names the tools withdrawn and still not granted, each once a session. */
	function tell(ctx: ExtensionContext) {
		const names = [...new Set(withdrawn)].filter((t) => !told.has(t) && !toolSet.granted(t));
		withdrawn = [];
		if (!names.length) return;
		for (const t of names) told.add(t);
		const text = `not offered to the planner (${name} did not activate them): ${names.join(", ")}`;
		if (ctx.hasUI) ctx.ui.notify(`${name}: ${text}`, "warning");
		else console.error(`[${name}] ${text}`);
	}
	pi.on("before_agent_start", (_event, ctx) => {
		// What pi activated since the last run; the operator is told at agent_start, after the modules grant theirs.
		withdrawn.push(...toolSet.withdraw());
		if (started === undefined) {
			started = Date.now();
			// The budget is wall-clock: a hung model or tool call must not outlive it. Aborting stops the
			// running tool (its RPC gets `stop`), and the result records a planner timeout.
			const limit = Number(pi.getFlag("time-limit"));
			if (limit > 0) {
				deadline = setTimeout(() => {
					deadline = undefined;
					if (ended) return;
					outOfBudget = "time";
					ended = true;
					timedOut = true;
					publish();
					ctx.abort();
				}, limit * 1000);
				deadline.unref();
			}
		}
		// Units, code and MotorMind mode are mutually exclusive (configError): at most one of them shapes the prompt.
		const mod = mm?.on() ? mm : un?.mode() ? un : co?.mode() ? co : undefined;
		const mode = mod?.mode();
		// The prompt (the robot's and the mode's) describes only the tools left active by --tools/--exclude-tools and --units/--code.
		// An evaluation prompt carries memory's section once, unless memory is off (./capabilities/memory: the
		// required reading, or its notice that the library holds nothing the section names): at the robot
		// prompt's `{{memory}}`, else at its end (not when the robot's prompt has its own, memory.inPrompt),
		// and after the mode's prompt when the mode replaces the robot's. Exploration's prompt has its own.
		const section = exploring() ? undefined : mem?.section();
		const memoryBlock = section ? `[tool:read]\n${section}\n[/tool:read]` : "";
		const robotPrompt = spec.prompt?.();
		const own = robotPrompt?.includes("{{memory}}")
			? robotPrompt.replaceAll("{{memory}}", memoryBlock)
			: robotPrompt !== undefined && memoryBlock && !spec.memory?.inPrompt
				? `${robotPrompt}\n\n${memoryBlock}`
				: robotPrompt;
		const systemPrompt =
			mode === "pure"
				? [mod?.prompt(), memoryBlock].filter(Boolean).join("\n\n")
				: mode === "both"
					? `${own ?? ""}\n\n${mod?.prompt()}`.trim()
					: own;
		forcing = systemPrompt !== undefined;
		if (!forcing) return undefined;
		// OpenETA's closed-loop rules (./closed-loop.md) close every robot's prompt, in every mode.
		const rules = cpt.on() ? `${CLOSED_LOOP}\n\n${ONE_CALL_RULE}` : CLOSED_LOOP;
		return { systemPrompt: toolSections(`${systemPrompt}\n\n${rules}`, pi.getActiveTools()) };
	});
	// pi sends a forced prompt without recording it; the entry keeps what the planner saw (planner_export.py): the
	// prompt, the tools its requests declare (pi's transcript also declares those `finish` hides), and the manifest
	// variables the robot fills its tools and primitives with (sessions_to_sft.ts). Read at turn start, after every before_agent_start handler (explore's rewrite included) has run.
	pi.on("turn_start", (_event, ctx) => {
		const text = forcing ? ctx.getSystemPrompt?.() : undefined;
		const tools = pi.getActiveTools();
		if (text === undefined || (text === recordedPrompt && tools.join() === recordedTools)) return;
		const vars = spec.vars?.();
		pi.appendEntry(SYSTEM_PROMPT_ENTRY, { text, tools, ...(vars ? { vars } : {}) });
		recordedPrompt = text;
		recordedTools = tools.join();
	});
	pi.on("message_end", (event) => {
		const m = event.message;
		if (m.role !== "assistant") return;
		cost += m.usage?.cost?.total ?? 0;
		// The model that actually answered (a fallback or a switch mid-episode shows here).
		// responseModel: the concrete model the provider reports when it differs from the requested one.
		if (m.provider && m.model) plannerModels.add(`${m.provider}/${m.responseModel ?? m.model}`);
		providers.push(m.provider);
		tokens.input += (m.usage?.input ?? 0) + (m.usage?.cacheRead ?? 0) + (m.usage?.cacheWrite ?? 0);
		tokens.output += m.usage?.output ?? 0;
		// The replies of a team that are no message of the session (./planner/team.ts).
		const beside = ro?.takeAside();
		tokens.input += beside?.input ?? 0;
		tokens.output += beside?.output ?? 0;
		finishing = m.content.some((c) => c.type === "toolCall" && c.name === "finish");
		cpt.reply(m.content.flatMap((c) => (c.type === "toolCall" ? [c.id] : [])));
		// The model failing (after pi's own retries) makes the episode's outcome meaningless, whatever it is;
		// a reply the time-limit abort cut off (some providers report it as an error, "This operation was
		// aborted") is the budget ending the episode, not the model failing.
		plannerError = m.stopReason === "error" ? (timedOut ? undefined : (m.errorMessage ?? "model error")) : undefined;
		// A reply whose text holds an unparsed tool call is the model's own: it is sent back (agent_before_settle).
		replies++;
		unparsed = m.stopReason === "error" ? undefined : (ta.problem() ?? leakedToolCall(m.content));
		// With --text-actions the retries are counted in a row: every call is text there, and a slip is no broken server.
		if (ta.on() && m.content.some((c) => c.type === "toolCall")) resent = 0;
		unparsedBy = m.provider;
	});
	// A reply whose text holds a tool call the serving stack left unparsed ends the run on text, although the model
	// meant a call: the episode is sent back with a note, at most UNPARSED_RETRIES times, to a language model (a
	// planner of this package takes the next request as its next step). After that it is scored as it stands; the
	// reply is the model's, so the episode is not invalid (an invalid one would be run again).
	pi.on("agent_before_settle", (event) => {
		if (!unparsed || resentAfter === replies || NO_LANGUAGE_MODEL.has(unparsedBy ?? "")) return undefined;
		if (ended || failed !== undefined || event.outcome !== "completed" || resent >= UNPARSED_RETRIES)
			return undefined;
		// A spent budget ends the episode here as it would at the call the model meant.
		if (refusal("") !== undefined) return undefined;
		resent++;
		resentAfter = replies;
		const text = ta.on()
			? ta.note(unparsed)
			: "Your last reply held a tool call as text, so no tool ran. Make the call as a tool call, or call `finish`.";
		return {
			entries: [
				...event.entries,
				{ type: "custom_message" as const, customType: UNPARSED_CALL_ENTRY, content: text, display: true },
			],
			continue: true,
		};
	});
	pi.on("turn_end", (_event, ctx) => {
		turns++;
		// What pi activated during the turn is deactivated too, so that later turns record no declaration of it.
		withdrawn.push(...toolSet.withdraw());
		tell(ctx);
	});
	// Side VLM calls (the units verifier and video_ref, ../vdm.ts) spend from the same budget.
	pi.events.on(VLM_COST_EVENT, (usd) => {
		cost += Number(usd) || 0;
	});
	/** Why `toolName` may not run now (robot not up or broken, episode over, budget spent), else undefined. */
	function refusal(toolName: string): string | undefined {
		if (!ready) return `${name} is not available.`;
		if (broken !== undefined) return `The robot failed: ${broken}. The episode is over.`;
		if (toolName === "finish") return undefined;
		if (ended) return "The episode is finished.";
		const maxTurns = Number(pi.getFlag("max-turns"));
		const limit = Number(pi.getFlag("time-limit"));
		const late = limit > 0 && started !== undefined && Date.now() - started > limit * 1000;
		const maxCost = Number(pi.getFlag("max-cost"));
		const spent = maxCost > 0 && cost >= maxCost;
		const maxCalls = Number(pi.getFlag("max-tool-calls"));
		const called = maxCalls > 0 && toolCalls >= maxCalls;
		const maxTokens = Number(pi.getFlag("max-tokens"));
		const talked = maxTokens > 0 && tokens.input + tokens.output >= maxTokens;
		if (!(maxTurns > 0 && turns >= maxTurns) && !late && !spent && !called && !talked) return undefined;
		outOfBudget = late ? "time" : spent ? "cost" : called ? "tool_calls" : talked ? "tokens" : "turns";
		ended = true;
		return `Planner ${outOfBudget} budget exhausted; the episode is over.`;
	}
	pi.on("tool_call", (event) => {
		// Readiness and budgets first: a spent budget ends the episode on any call, one of a tool not granted too.
		const reason = refusal(event.toolName);
		if (reason !== undefined) return { block: true, reason, terminate: true };
		// Then the grant, whatever pi made active (calls from tools included). Like the robot's own tools, the
		// refusal terminates with a batch that finishes (the finish rules above).
		if (!toolSet.granted(event.toolName))
			return {
				block: true,
				reason: `${event.toolName} is not one of the tools ${name} gives the planner.`,
				...(finishing ? { terminate: true } : {}),
			};
		// Then the arguments of a manifest tool: one it does not take refuses the call before it counts or runs.
		// After the grant, so that the refusal lists the parameters of a tool the planner has.
		const extra = stray(event.toolName, event.input);
		if (extra !== undefined) return { block: true, reason: extra, ...(finishing ? { terminate: true } : {}) };
		if (event.toolName !== "finish") toolCalls++;
		return undefined;
	});
	/** Whether a tool moves the robot: the robot's own (units and code mode included) and the scene resets, less NON_MOTION. */
	const moves = (t: string) =>
		(robotTools.includes(t) || (RESETS as readonly string[]).includes(t)) && !NON_MOTION.has(t);
	/** The arms this session's robot has; none for a robot that does not name its arm. */
	function sessionArms(): readonly string[] {
		const a = spec.units?.arms;
		return (typeof a === "function" ? a() : a) ?? manifest?.embodiment?.arms ?? [];
	}
	/** A tool's `arm` parameter; undefined for a tool without one. */
	const armOf = (t: string): { enum?: string[] } | undefined => {
		const p = pi.getAllTools().find((x) => x.name === t)?.parameters as { properties?: object } | undefined;
		return p?.properties && Object.hasOwn(p.properties, "arm") ? (p.properties as { arm: object }).arm : undefined;
	};
	/** What a --roles file is held to (./planner/roles.ts). A role that only looks is given no tool that waits, writes or halts. */
	const crewRun: RolesRun = {
		moves,
		looks: (t) =>
			["recall", "load_skill", "find_skills"].includes(t) ||
			(robotTools.includes(t) && NON_MOTION.has(t) && !["halt_arm", "rehearse_code"].includes(t)),
		takesArm: (t) => armOf(t) !== undefined,
		// A robot that does not list its arms (piper's two, say) names them in its motion tools' own `arm`.
		arms: () => {
			const named = sessionArms();
			return named.length
				? named
				: [...new Set(robotTools.filter(moves).flatMap((t) => armOf(t)?.enum ?? []))].filter((a) => a !== "both");
		},
	};
	// After the budget gate: re-observe after a motion of unknown outcome (./closed-loop.ts).
	const loop = closedLoop(pi, moves);
	// --approval (./operator.ts): its gate joins the tool_call chain last, at the first session start that needs it.
	const ap = approval(pi, {
		moves,
		observes: (t) => (OBSERVE as readonly string[]).includes(t),
		real: () => spec.code?.real === true || spec.explore?.operatorJudged === true,
		// No tool result carries a frame yet (units mode starts text-only): the reviewer gets a fresh
		// observation from the robot's own look-only tool, called directly (the planner does not see it).
		observe: async (sig, ctx) => {
			const look = (OBSERVE as readonly string[]).map((t) => defs.get(t)).find((d) => d !== undefined);
			if (!look || !ready || broken !== undefined) return [];
			const r = await exclusive(sig, () => look.call({}, sig, ctx));
			return r.content.filter((c): c is ImageContent => c.type === "image");
		},
		task: () =>
			spec.status?.().language ||
			Object.entries(task)
				.map(([k, v]) => `${k} ${v}`)
				.join(", "),
	});
	/**
	 * Older camera frames are replaced by a stub, keeping the latest --keep-images. With --anchor-image
	 * the episode's first frame stays too (OpenETA's bounded visual history): the first image of the
	 * earliest tool result that carries one, which is the robot's first observation, main view first.
	 * With --image-trim-every N the number of stubbed frames is a multiple of N, so the cut moves once
	 * every N new frames instead of every turn (a moving cut rewrites the history at the oldest kept frame,
	 * and a prefix cache cannot reuse anything past a rewrite).
	 */
	const stubText = spec.imageStub ?? "[older camera frame omitted]";
	pi.on("context", (event) => {
		let keep = Number(pi.getFlag("keep-images"));
		const anchor = anchored()
			? event.messages.find((m) => m.role === "toolResult" && m.content.some((p) => p.type === "image"))
			: undefined;
		const every = Number(pi.getFlag("image-trim-every"));
		const kept = keep;
		if (every > 0) {
			let frames = 0;
			for (const m of event.messages)
				if (m.role === "toolResult") frames += m.content.filter((p) => p.type === "image").length;
			if (anchor) frames--;
			keep = frames - stubbedFrames(frames, keep, every);
		}
		// A reply's signed thinking goes back only while the frames stubbed before it are those of its own request
		// (./planner/bound-thinking.ts): the stubs below rewrite the tool results it was signed with.
		const bound = dropUnboundThinking(event.messages, (frames) => stubbedFrames(frames, kept, every), anchor);
		let pruned = bound !== undefined;
		const messages = [...(bound?.messages ?? event.messages)].reverse().map((m) => {
			if (m.role !== "toolResult") return m;
			let first = m === anchor;
			const content = m.content.map((part) => {
				if (part.type !== "image") return part;
				if (first) {
					first = false;
					return part;
				}
				if (keep-- > 0) return part;
				pruned = true;
				return { type: "text" as const, text: stubText };
			});
			return { ...m, content };
		});
		return pruned ? { messages: messages.reverse() } : undefined;
	});
	// Earlier turns' thinking leaves the request unless --replay-thinking=true; none and frames: ./planner/replay-thinking.ts.
	pi.on("context", (event) =>
		replayThinking(pi)
			? undefined
			: dropReplayedThinking(event.messages, keepThinkingFrom(pi, event.messages, stubText)),
	);
	// Prefixes the endpoint should keep for the next turn (./planner/cache-breakpoints.ts).
	pi.on("before_provider_request", (event, ctx) =>
		cacheBreakpoints(pi) && ctx.model?.api === "openai-completions" ? markBreakpoints(event.payload) : undefined,
	);
	pi.on("input", (_event, ctx) => {
		if (ready) return undefined;
		if (ctx.hasUI) ctx.ui.notify(`${name} is not available; nothing was sent to the model.`, "error");
		return { action: "handled" as const };
	});

	function report(hasUI: boolean, when: Ended) {
		if (reported || (failed === undefined && !(ready && ran))) return;
		reported = true;
		// Ground truth was on offer (--privileged): not comparable with a run without it.
		// The OpenETA extras that were on (flags of ./primitives, ./objects.ts, ./web.ts): not comparable with a run without them.
		const extras = EXTRAS.filter((f) => extraOn(pi, f));
		const mark = {
			...(privileged() ? { privileged: true } : {}),
			...(anchored() ? { anchor_image: true } : {}),
			...(extras.length ? { extras } : {}),
			// The ik service's backend (--ik): a curobo run is not comparable with a pyroki one.
			...(ikService ? { ik_backend: ikService } : {}),
		};
		// What the planner's context was built from (./context-version.ts): data, not configuration.
		const context_version = {
			system_prompt_sha256: prompts[0] ?? null,
			...(prompts.length > 1 ? { system_prompts_sha256: prompts } : {}),
			templates: usedTemplates({
				explore: exploring(),
				memoryProfile: mem && spec.memory?.cell?.() && mem.profile !== "off" ? mem.profile : undefined,
				code: co?.mode() !== undefined,
				units: un?.mode() !== undefined,
			}),
			memory_files: mem?.loaded() ?? {},
			memory_digest: mem?.digest() ?? null,
			flash_plans_digest: fl?.plansDigest() ?? null,
			demos_digest: dm.digest(),
			// Only with --preferences, --harness, --operator-answers, --recall, --retrieval, --detector or --spatial: a run without the flag keeps the record it had before its field existed.
			...(pf.on() ? { preferences_digest: pf.digest() } : {}),
			...(ha.on() ? { harness_digest: ha.digest() } : {}),
			...(ls.on() ? { skills_digest: ls.digest() } : {}),
			...(qu.digest() ? { operator_answers_digest: qu.digest() } : {}),
			...(vf.digest() ? { verify_checks_digest: vf.digest() } : {}),
			...(rc.digest() ? { retrieval_digest: rc.digest() } : {}),
			...(dt.digest() ? { detector_digest: dt.digest() } : {}),
			...(sp.digest() ? { spatial_digest: sp.digest() } : {}),
			...(ro?.digest() ? { roles_digest: ro.digest() } : {}),
			code_api_digest: api?.digest ?? null,
			git_commit: gitCommit(),
			git_dirty: gitDirty(),
			planner_models: [...plannerModels],
		};
		// The robot's own result first: the planners' blocks go in only beside its fields.
		const own = failed === undefined ? withSkillsOff(spec.result(when), perceptionOff) : {};
		const planners =
			failed === undefined
				? plannerFields(own, [fb?.result(), en?.result(), ro?.result(), sc?.result()])
				: { fields: {} };
		const kind = plannerOf(providers);
		// The planner module that played one of the run's turns (only the one --model names is mounted).
		const played = ro?.planned() ?? (sc?.planned() ? "score" : en?.planned() ? "ensemble" : undefined);
		const r =
			failed !== undefined
				? { robot: name, ...task, ...mark, env_error: true, error: failed }
				: {
						robot: name,
						...own,
						...mark,
						// --tier / --preset and the axes they expanded to (./infra/tiers.ts).
						...tr.result(),
						// The units verifier: whether the success finish was checked, and the call's error.
						...un?.result(),
						// MotorMind mode: the `motormind` block, computed now from the mode's state and the mission's
						// (the provider's); the env's success wins over the mission's own status (DESIGN §7.3).
						...motormindBlock(
							mm?.result({
								budget: outOfBudget,
								finished: claimed !== undefined,
								solved: spec.status?.().solved,
								error: broken ?? plannerError,
							}),
							mp?.result(),
						),
						// Code mode (../code): `code` and `code_api`, so evaluations never mix it with tool runs.
						...co?.result(),
						...vd?.result(),
						...xp?.result(),
						...lr?.result(),
						...rlp?.result(),
						// The planner modules' blocks (--fallback-model: the turns each planner model planned, ../fallback.ts),
						// less any field the robot's result has, which planner_result_clash keeps instead.
						...planners.fields,
						...(planners.clash ? { planner_result_clash: planners.clash } : {}),
						...dm.result(),
						// Which primitive API (code.api) the episode ran with.
						...(api ? { code_api_digest: api.digest, code_api_tier: api.tier } : {}),
						...ap.result(),
						...loop.result(),
						...prog.result(),
						...vf.result(),
						...ask.result(),
						...qu.result(),
						...rc.result(),
						...dt.result(),
						...sp.result(),
						...ta.result(),
						...cpt.result(),
						...cr.result(),
						...rp.result(),
						...lis.result(),
						...pf.result(),
						...ha.result(),
						...ls.result(),
						tool_calls: toolCalls,
						planner_tokens: { ...tokens },
						max_tool_calls: Number(pi.getFlag("max-tool-calls")) || 0,
						max_tokens: Number(pi.getFlag("max-tokens")) || 0,
						context_version,
						claimed: claimed?.status ?? null,
						summary: claimed?.summary ?? null,
						turns,
						// Which budget ended the episode: "turns", "time" (a planner timeout), "cost", "tool_calls", "tokens", or null.
						planner_budget_exhausted: outOfBudget ?? null,
						// Who planned: model, human (a person answered as the model), ensemble, fallback, roles, score, finetuned, flash, replay.
						// A roles, score or ensemble turn's message is that of the model that answered it (the acting role,
						// the chosen candidate, the synthesis model): the run is marked roles, score or ensemble when one of
						// its turns ran.
						planner: co?.expert() ? "expert" : (actedBy ?? (kind === "model" && played ? played : kind)),
						// Every experiment flag's effective value and default (./infra/params.ts): the eval scripts compare them.
						...params(pi),
						...deploymentRecord(pi),
						aux_models: auxModels(pi),
						cost_usd: Number(cost.toFixed(6)),
						// An operator verdict (/success /failure /abort) aborts the model mid-request; that ends the run, it is not a planner failure.
						planner_error: (op.result() as Json).operator_finished === true ? null : (plannerError ?? null),
						// The planner's last reply held a tool call left unparsed in its text: scored as any reply, and left
						// out of training exports (./modes/finetuned/sessions_to_sft.ts).
						planner_unparsed_call: unparsed !== undefined,
						...op.result(),
						// A robot that broke mid-episode makes its outcome meaningless, like a failed start.
						env_error: broken !== undefined,
						...(broken !== undefined ? { error: broken } : {}),
					};
		// The modules the run used (./infra/modules/run.ts): from the fields above and the manifest entries it exposed.
		if (failed === undefined) {
			const done = r as Json;
			// An entry counts when it is the one behind what ran, not when it shares a name with it: each activated tool's
			// is the entry it was registered from (its privileged twin under --privileged), and code mode's are the
			// primitives of the run's tier its prompt names, whatever their side: not one that needs a perception server
			// the start's probe found off (skills_off), as tool mode activates no such tool. The units' own tools stand
			// for act/units, and the point plugin's point also for what the robot's point spec says its locate provides
			// and, from the plugins the units mode reports as run, for obs/keypoints; the shared entry named point is
			// Molmo's, which LIBERO mounts as molmo_point beside the units' point. --code=both exposes a primitive both
			// ways; it counts once.
			const unitTools = un?.mode() ? un.tools() : [];
			const exposed = [
				...new Set([
					...activated.flatMap((t) => (unitTools.includes(t) ? [] : (manifestTool(t) ?? []))),
					...(co?.entries() ?? []),
					// What the functions of a skill library call where use_skill runs them.
					...(co?.skillEntries() ?? []),
				]),
			];
			const pointed = unitTools.includes("point") ? (spec.units?.point?.provides ?? []) : [];
			done.modules = runModules({
				robot: name,
				code: done.code,
				units: done.units_plugins !== undefined,
				unitsPlugins: Array.isArray(done.units_plugins) ? (done.units_plugins as string[]) : undefined,
				vdm: done.vdm === true || ask.on(),
				privileged: privileged(),
				anchored: anchored(),
				xpolicy: typeof done.xpolicy === "string",
				motormind: mm?.on() === true,
				verified: vf.on() || vf.subgoals() || un?.verifying() === true,
				successQuery: vf.readsVerdict(),
				keepImages: Number(pi.getFlag("keep-images")) || 0,
				memory: mem?.section() !== undefined,
				progress: prog.on(),
				demos: dm.use(),
				critic: cr.on(),
				hierarchy: ro?.hierarchy() === true,
				monitor: mp?.monitoring() === true || rp.monitoring(),
				rehearsed: co?.rehearsed() === true,
				skills: only.on(),
				skillLibrary: ls.on(),
				listen: lis.mode(),
				asksOperator: qu.on(),
				recall: rc.on() ? { episodes: rc.episodes() } : undefined,
				preferences: pf.on(),
				planner: String(done.planner),
				requires: exposed.flatMap((e) => (available(e, has) ? (e.requires ?? []) : [])),
				provides: [
					...exposed.flatMap((e) => (available(e, has) ? (e.provides ?? []) : [])),
					...pointed,
					...(activated.includes(RL_POLICY.tool) ? ["exec/policy:rl"] : []),
				],
				ikPlanner: spec.ikPlansMoves ? ikService : undefined,
				env: spec.envModules?.() ?? [],
				observes: [...(spec.observes?.() ?? []), ...dt.modules(), ...sp.modules()],
				safety: spec.safety?.() === true,
				tools: activated,
			});
		}
		try {
			if (failed === undefined) pi.appendEntry(CONTEXT_VERSION_ENTRY, context_version);
			pi.appendEntry(RESULT_ENTRY, r);
		} catch {}
		if (!hasUI) console.error(`[${name}] ${JSON.stringify(r)}`);
	}
	pi.on("agent_start", (_event, ctx) => {
		ran = true;
		tell(ctx);
		// The system prompt pi sends, after every extension's before_agent_start (exploration's included).
		const prompt = ctx.getSystemPrompt?.();
		if (typeof prompt === "string") {
			const digest = sha256(prompt);
			if (!prompts.includes(digest)) prompts.push(digest);
		}
	});
	pi.on("tool_execution_end", publish);
	pi.on("agent_end", (_event, ctx) => {
		if (ended) report(ctx.hasUI, "agent_end");
		publish();
	});
	// The result first: stopping the env server can take a while.
	pi.on("session_shutdown", (_event, ctx) => report(ctx.hasUI, "shutdown"));
	pi.on("session_shutdown", () => {
		clearTimeout(deadline);
		deadline = undefined;
	});
	pi.on("session_shutdown", stop);

	// --harness: a harness's prompt after the robot's, and the check that the run has the flags it declares
	// (./capabilities/harness.ts). Mounted before the sections below, so theirs follow it.
	const ha = harness(pi, { real: () => spec.code?.real === true });
	// --skill-library, --skill-inbox: what earlier runs left, by name in the prompt, and where an exploration proposes
	// more (./capabilities/skill-library.ts).
	const ls = skillLibrary(pi, {
		robot: name,
		real: () => spec.code?.real === true,
		codeMode: () => co?.mode(),
		runsPrograms: co !== undefined,
		unitsOn: () => un?.mode() !== undefined,
		exploring: () => exploring(),
		harnessTools: () => ha.tools(),
		docs: () => co?.toolDocs() ?? [],
		calls: () => co?.toolCalls() ?? { calls: {}, uncounted: 0 },
		run: () => co?.skillRun(),
		check: async (tools) => {
			const rpc = spec.code?.rpc();
			if (!rpc) throw new Error(`${name} runs no programs`);
			return exclusive(undefined, () => rpc.call<ToolDoc[]>("code.tools", { tools }, 30_000));
		},
		search: (items, query, k, sig) => rc.search("skills library", items, query, k, sig),
		provenance: () => ({
			task,
			model: sessionCtx?.model ? `${sessionCtx.model.provider}/${sessionCtx.model.id}` : null,
			solved: spec.status?.().solved ?? null,
			git_commit: gitCommit(),
		}),
		step: () => (ready ? spec.status?.().step : undefined),
	});
	// --demos, --demos-file: in-context examples appended to the robot's prompt (./capabilities/demos.ts).
	const dm = demos(pi, {
		robot: name,
		task: () => task,
		noFrames: () =>
			mm?.on() === true
				? "MotorMind mode builds its planner's messages itself"
				: Number(pi.getFlag("keep-images")) === 0 && !anchored()
					? "--keep-images 0 shows the planner none"
					: undefined,
		language: () => spec.status?.().language,
		ranking: () => rc.demos(),
	});
	// --preferences, --preferences-write: a user's stored preferences as a section after the robot's prompt, and the
	// tool that adds one (./capabilities/preferences.ts).
	const pf = preferences(pi);
	// After the robot's before_agent_start and tool_call gate: exploration rewrites that prompt and guards `finish`.
	if (spec.explore && mem)
		explore(pi, {
			...spec.explore,
			reset: resetsUnits(spec.explore.reset),
			render: mem.render,
			tools: mem.tools,
			aborted: () => (op.result() as Json).operator_aborted === true,
		});
	const exploring = () => spec.explore !== undefined && pi.getFlag("explore") === true;
	if (spec.explore?.operatorJudged) {
		// Exploration's success signal is `terminated` (../explore.ts, the memory recipe); here it is the operator's success verdict.
		pi.on("tool_result", (event) => {
			if (!exploring() || event.toolName !== "request_operator_verdict" || event.isError) return undefined;
			const details = event.details as Json | undefined;
			if (details?.status !== "success") return undefined;
			const marked = { ...details, terminated: true };
			return { details: marked, content: [{ type: "text" as const, text: JSON.stringify(marked) }] };
		});
		// In exploration `reset` is the scene reset: it counts attempts and bounds the recipe.
		pi.on("before_agent_start", () => {
			if (exploring()) pi.setActiveTools(pi.getActiveTools().filter((t) => t !== "request_scene_reset"));
		});
	}

	pi.registerTool({
		name: "finish",
		label: "finish",
		description: spec.finish.description,
		parameters: spec.finish.parameters,
		executionMode: "sequential",
		// No request carries a tool the robot did not grant, however late pi activated it: pi asks the hooks of the
		// active tools on every change of them, registrations included, and leaves the names given here out of every
		// declaration and removal a request replays from the transcript, those of tools withdrawn since too. A tool pi
		// activated runs its own hook while active (codemode's rewrites the other tools' descriptions, or in its "only"
		// mode hides them); the gate refuses its calls. Every robot activates `finish` (pure modes add it, and every robot's start returns it); without it
		// the gate still refuses such tools, but requests declare them.
		prepareLoadout: (loadout) => ({
			hiddenDeclarations: loadout.registered.flatMap((t) => (toolSet.granted(t.name) ? [] : [t.name])),
		}),
		async execute(_id, params) {
			// finish refuses nothing itself (a refusal would keep an episode from ending): the claim is the arguments
			// its schema declares, and what else the call carries is left out. Most robots return the claim as the
			// result's details, which must carry nothing the planner added: a `terminated` there would read as the env's.
			const keys = Object.keys((spec.finish.parameters as { properties?: object }).properties ?? {});
			claimed = Object.fromEntries(Object.entries(params as Json).filter(([k]) => keys.includes(k))) as Claim;
			ended = true;
			return { ...spec.finish.result(claimed), terminate: true };
		},
	});

	const usage = `/robot-task ${spec.task.map((k) => `<${k}>`).join(" ")}`;
	pi.registerCommand("robot-task", {
		description: `Start a new ${name} episode in a new session: ${usage}`,
		handler: async (args, ctx) => {
			const values = args.trim().split(/\s+/).filter(Boolean);
			if (values.length !== spec.task.length) {
				ctx.ui.notify(`Usage: ${usage}`, "error");
				return;
			}
			await ctx.newSession({
				setup: async (sm) => {
					sm.appendCustomEntry(TASK_ENTRY, {
						robot: name,
						...Object.fromEntries(spec.task.map((k, i) => [k, values[i]])),
					});
				},
				withSession: async (next) => {
					next.sendUserMessage("Solve the task.").catch((err) => next.ui.notify(String(err), "error"));
				},
			});
		},
	});

	robotCheck(pi, name);

	return {
		/** This episode's task flag values (the /robot-task entry, else the flags). */
		get task() {
			return task;
		},
		/** The running tool's abort signal; pass it to every robot RPC so an abort stops motion between calls. */
		get signal() {
			return signal;
		},
		/**
		 * Watch one call of a policy skill (`replan` in the spec) for --replan-every and --replan-on; undefined without
		 * them. The loop asks it after each chunk or env step, ends when it says so, and adds its `fields` to the result.
		 */
		replan: { watch: rp.watch },
		/** Register a sequential robot tool; its result terminates the batch when the batch also calls `finish`. */
		tool,
		/** Register a manifest tool (`manifest` in the spec): schema and description from the manifest, `run` hand-written. */
		primitive,
		/** The robot's manifest (`manifest` in the spec), if any. */
		manifest,
		/** The episode's primitive registry (`codeApi`), once the robot is up; undefined without one. */
		get codeApi() {
			return api;
		},
		/** Whether the robot is up and unbroken: a run without the planner starts only then. */
		get ready() {
			return ready && broken === undefined;
		},
		/**
		 * The episode ran without asking the planner (a VLA-alone baseline, ./planner/vla-alone.ts):
		 * it is over, the result's `planner` is `by`, and an `error` (the run broke) makes it an env_error.
		 */
		ranWithoutPlanner(by: Planner, error?: string) {
			if (error !== undefined) fail(error);
			ran = ended = true;
			actedBy = by;
		},
		/**
		 * The XPolicyLab policy this episode is connected to (`xpolicy` in the spec, --xpolicy), for a run
		 * without the planner: `run` is `xpolicy_act`'s loop for `chunks` chunks and at most `limit` actions.
		 */
		/**
		 * The LeRobot policy this episode loaded (`lerobot` in the spec, --lerobot-policy), for a run without
		 * the planner: `run` is `lerobot_act`'s loop for at most `steps` env steps (default: the rest of the episode).
		 */
		lerobot: {
			connected: () => lr?.connected() === true,
			run: (steps?: number) => {
				if (!lr) throw new Error("this robot mounts no LeRobot policy");
				return lr.run(steps, signal);
			},
		},
		/** The RL policy this episode loaded (--rl-policy), for a run without the planner, as `lerobot` above. */
		rlPolicy: {
			connected: () => rlp?.connected() === true,
			run: (steps?: number) => {
				if (!rlp) throw new Error("this robot mounts no RL policy");
				return rlp.run(steps, signal);
			},
		},
		xpolicy: {
			connected: () => xp?.connected() === true,
			run: (chunks: number, limit?: number) => {
				if (!xp) throw new Error("this robot mounts no XPolicyLab client");
				return xp.run(chunks, signal, limit);
			},
		},
		/**
		 * A real robot, the moment its env server answers and before it asks the operator to confirm
		 * anything or resets the arm: code mode's `code.preflight` (../modes/code), so a server that
		 * would refuse every program fails the start first. No-op when code mode is off; `start` of
		 * a robot that did not call it runs the same check after the robot is up.
		 */
		async codePreflight(rpc: RpcClient): Promise<void> {
			await co?.preflight(rpc);
		},
		/**
		 * Start `python ...args --transport http --host 127.0.0.1 --port 0 --parent-watch` (a service RPC
		 * server; it picks its port and exits with pi) and wait for healthz. It is stopped at the next start and at shutdown.
		 */
		async serve(o: ServiceOptions): Promise<RpcClient> {
			const owned = startService(o);
			server = owned;
			const log = await owned.ready;
			if (server?.proc === owned.proc) server.log = log;
			// Stopping clears ownership first; any other exit breaks this episode.
			owned.proc.once("exit", (code, sig) => {
				if (server?.proc === owned.proc) fail(`env server exited (${code ?? sig}); see ${log}`);
			});
			return owned.rpc;
		},
		video,
		fly,
		op,
		mem,
	};
}

// ---------------------------------------------------------------------------
// service processes

/**
 * Refuse a real-robot `move_delta` larger than one call may move, in meters. The services clip each
 * servo step on the server (0.02 m) but bound no call's total; their tasks document the per-call
 * limit only in the prompt ("Keep translation commands at or below 0.02 m per call"). The
 * tighter of that and `cap` applies, with room for rounding: 0.8 - 0.6 is a little more than 0.2.
 */
export function checkMove(delta: number[], cap: number, constraints: string[] = []) {
	const limit = moveLimit(cap, constraints);
	const norm = Math.hypot(...delta);
	if (!(norm <= limit + 1e-9))
		throw new Error(
			`delta_xyz moves ${round(norm, 4)} m; the limit is ${limit} m per call. Split the motion into smaller calls.`,
		);
}

/**
 * The --workspace-xy box (off when empty) and the required --z-floor, validated: a malformed box or a
 * missing or non-finite floor throws (the robot does not start, and no move runs without a floor).
 */
export function workspaceLimits(xy: string, zFloor: string): { box?: number[]; floor: number } {
	const box = xy.trim() ? xy.split(",").map((v) => (v.trim() ? Number(v) : Number.NaN)) : undefined;
	if (box && (box.length !== 4 || !box.every(Number.isFinite) || !(box[0] < box[1] && box[2] < box[3])))
		throw new Error(`--workspace-xy must be "xmin,xmax,ymin,ymax" (finite, min < max), got "${xy}"`);
	const floor = zFloor.trim() ? Number(zFloor) : Number.NaN;
	if (!Number.isFinite(floor))
		throw new Error(
			`--z-floor must be the lowest safe TCP z in m (e.g. Show-Harness's empty-table 0.14), got "${zFloor}"`,
		);
	return { ...(box ? { box } : {}), floor };
}

/** The per-call translation limit `checkMove` applies: the tighter of `cap` and the task's documented limit. */
export function moveLimit(cap: number, constraints: string[] = []) {
	const documented = constraints.map((c) => /translation commands at or below ([\d.]+) m per call/i.exec(c)?.[1]);
	return Math.min(cap, ...documented.filter((v) => v !== undefined).map(Number));
}

// ---------------------------------------------------------------------------
// numpy payloads

/** Elements of an array of any numeric or bool dtype, in C order. */
export function numbers(a: NdArray): number[] {
	const b = new Uint8Array(a.data).buffer;
	switch (a.dtype) {
		case "float32":
			return Array.from(new Float32Array(b));
		case "float64":
			return Array.from(new Float64Array(b));
		case "int8":
			return Array.from(new Int8Array(b));
		case "int16":
			return Array.from(new Int16Array(b));
		case "int32":
			return Array.from(new Int32Array(b));
		case "int64":
			return Array.from(new BigInt64Array(b), Number);
		case "uint16":
			return Array.from(new Uint16Array(b));
		case "uint32":
			return Array.from(new Uint32Array(b));
		case "uint64":
			return Array.from(new BigUint64Array(b), Number);
		case "uint8":
		case "bool":
			return Array.from(new Uint8Array(b));
		default:
			throw new Error(`unsupported dtype ${a.dtype}`);
	}
}

/** A list, NdArray or scalar as plain numbers (for poses and state vectors). */
export function vec(v: unknown): number[] {
	if (v instanceof NdArray) return numbers(v);
	if (Array.isArray(v)) return v.map(Number);
	return v === null || v === undefined ? [] : [Number(v)];
}

export const size = (a: NdArray) => a.shape.reduce((x, y) => x * y, 1);
export const f32 = (a: NdArray) => (a.dtype === "float32" ? a : NdArray.f32(numbers(a), a.shape));
export const u8 = (a: NdArray) =>
	a.dtype === "uint8" ? a : new NdArray("uint8", a.shape, Buffer.from(Uint8Array.from(numbers(a))));

/** Element `i` along the first axis. */
export function sub(a: NdArray, i: number): NdArray {
	const n = a.data.length / a.shape[0];
	return new NdArray(a.dtype, a.shape.slice(1), a.data.subarray(i * n, (i + 1) * n));
}

function nest(flat: unknown[], shape: number[]): unknown {
	if (shape.length === 0) return flat[0];
	if (shape.length === 1) return flat;
	const n = flat.length / shape[0];
	return Array.from({ length: shape[0] }, (_, i) => nest(flat.slice(i * n, (i + 1) * n), shape.slice(1)));
}

/** JSON-safe copy: small arrays become nested lists (numpy `tolist`), large ones a shape stub. */
export function plain(v: unknown): unknown {
	if (v instanceof NdArray) {
		if (size(v) > 256) return { ndarray: v.dtype, shape: v.shape };
		const flat = v.dtype === "bool" ? numbers(v).map(Boolean) : numbers(v);
		return nest(flat, v.shape);
	}
	if (Buffer.isBuffer(v)) return `<${v.length} bytes>`;
	if (Array.isArray(v)) return v.map(plain);
	if (v && typeof v === "object") return Object.fromEntries(Object.entries(v).map(([k, x]) => [k, plain(x)]));
	return v;
}

// ---------------------------------------------------------------------------
// camera frames

/** An `[H, W, C>=3]` image as 8-bit RGB. */
export function rgbOf(a: NdArray): Rgb {
	if (a.shape.length !== 3 || a.shape[2] < 3) throw new Error(`expected an [H,W,3] image, got [${a.shape}]`);
	const [height, width, c] = a.shape;
	const src = u8(a).data;
	if (c === 3) return { width, height, rgb: Buffer.from(src) };
	const rgb = Buffer.alloc(width * height * 3);
	for (let i = 0; i < width * height; i++) src.copy(rgb, i * 3, i * c, i * c + 3);
	return { width, height, rgb };
}

/** An `[H, W, C>=3]` image as the `[H, W, 3]` uint8 frame the episode video (../video.ts) takes. */
export function frameOf(a: NdArray): NdArray {
	const { width, height, rgb } = rgbOf(a);
	return new NdArray("uint8", [height, width, 3], rgb);
}

/** A depth map with singleton axes squeezed, as float32 meters. */
export function gridOf(a: NdArray): Grid {
	const shape = a.shape.filter((d) => d !== 1);
	if (shape.length !== 2) throw new Error(`expected 2D depth, got [${a.shape}]`);
	return { height: shape[0], width: shape[1], data: Float32Array.from(numbers(a)) };
}

/** Copy of `img` with a crosshair and ring at pixel (row, col). */
export function mark(img: Rgb, row: number, col: number, color: [number, number, number]): Buffer {
	const out = Buffer.from(img.rgb);
	const { width: w, height: h } = img;
	const x = Math.max(0, Math.min(w - 1, col));
	const y = Math.max(0, Math.min(h - 1, row));
	const put = (px: number, py: number) => {
		if (px < 0 || py < 0 || px >= w || py >= h) return;
		out[(py * w + px) * 3] = color[0];
		out[(py * w + px) * 3 + 1] = color[1];
		out[(py * w + px) * 3 + 2] = color[2];
	};
	for (let d = -15; d <= 15; d++)
		for (let t = 0; t < 2; t++) {
			put(x + d, y + t);
			put(x + t, y + d);
		}
	for (let dy = -13; dy <= 13; dy++)
		for (let dx = -13; dx <= 13; dx++) {
			const r = Math.hypot(dx, dy);
			if (r >= 11 && r <= 13) put(x + dx, y + dy);
		}
	return out;
}

// ---------------------------------------------------------------------------
// rigid transforms

/** Rotation matrix of an xyzw quaternion (normalized first). */
export function quatMat(q: number[]): Mat {
	const n = Math.hypot(q[0], q[1], q[2], q[3]);
	if (!(n > 0)) throw new Error("zero-norm quaternion");
	const [x, y, z, w] = q.map((v) => v / n);
	return [
		[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
		[2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
		[2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
	];
}

/** Homogeneous transform of an `[x, y, z, qx, qy, qz, qw]` pose. */
export function pose7(p: number[]): Mat {
	if (p.length !== 7) throw new Error(`expected tcp_pose shape (7,), got (${p.length},)`);
	const r = quatMat(p.slice(3));
	return [
		[...r[0], p[0]],
		[...r[1], p[1]],
		[...r[2], p[2]],
		[0, 0, 0, 1],
	];
}

/** First three rows of `t @ [p, 1]` (or `t @ p` for a 3x3 `t`). */
export const apply = (t: Mat, p: number[]): number[] =>
	[0, 1, 2].map((i) => t[i][0] * p[0] + t[i][1] * p[1] + t[i][2] * p[2] + (t[i][3] ?? 0));

export function inv3(m: Mat): Mat {
	const [[a, b, c], [d, e, f], [g, h, i]] = m;
	const det = a * (e * i - f * h) - b * (d * i - f * g) + c * (d * h - e * g);
	if (!det) throw new Error("singular intrinsic_K");
	return [
		[(e * i - f * h) / det, (c * h - b * i) / det, (b * f - c * e) / det],
		[(f * g - d * i) / det, (a * i - c * g) / det, (c * d - a * f) / det],
		[(d * h - e * g) / det, (b * g - a * h) / det, (a * e - b * d) / det],
	];
}

// ---------------------------------------------------------------------------
// pi plumbing

/** Tool result: JSON text (capped at 60 kB) followed by PNG images. */
export function toolResult(out: Record<string, unknown>, pngs: Buffer[] = []) {
	const details = plain(out) as Json;
	let text = JSON.stringify(details, null, 2) ?? "null";
	if (Buffer.byteLength(text) > 60_000) text = `${Buffer.from(text).subarray(0, 60_000).toString()}\n[truncated]`;
	return {
		content: [
			{ type: "text" as const, text },
			...pngs.map((png) => ({ type: "image" as const, data: png.toString("base64"), mimeType: "image/png" })),
		],
		details,
	};
}
