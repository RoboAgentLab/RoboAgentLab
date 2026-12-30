/**
 * Code mode (CaP-X's "write code, execute it") for any robot whose env server serves `code.run`
 * over its primitive registry (`code.api`, ../primitives/registry.ts; services/PROTOCOL.md; the
 * shared runner is services/.../utils/code_exec.py).
 *
 *   pi -e packages/embodied/src/robots/libero --code=true --code-api=high --suite libero_spatial --task 0 --seed 0
 *   pi -e packages/embodied/src/robots/libero --code=both ...          (run_code next to the robot's tools)
 *   pi -e packages/embodied/src/robots/libero --code=true --stateless   (the paper's no-history setting)
 *
 * A robot opts in with `code` in its defineRobot spec (the env RPC, and how a run's result becomes
 * the robot's observation); ../robot.ts mounts this module. `--code=true` hides the robot's own
 * tools: only `run_code` and `finish` remain and the system prompt is ./SYSTEM.md, rendered with the
 * registry's declaration of the episode's tier (`--code-api`: high = CaP-X's S2, perception plus
 * pose-level motion; low = S3, relative moves, with the primitives' usage examples;
 * low-noexamples = S4, the same primitives without them; without `--code-api` the robot's highest
 * tier in its manifest (high, else low, else raw; recorded as `code_api` with `code_api_auto`), and an
 * explicit tier the robot lacks refuses to start, naming its tiers; `--privileged` runs the registry's
 * privileged tier, high plus the simulator's ground truth = S1). `--code=both` adds `run_code` to the robot's tools
 * and appends the code section to its prompt. `--units` and `--code` are mutually exclusive.
 *
 * `run_code({code, timeout_s?})` is registered through the robot base's `tool`, so the operator gate,
 * the budgets, GUMI's takeover and pi's abort apply. The program runs in a spawned subprocess on the
 * env server that holds no env object, only stubs whose calls the server resolves through the
 * registry (`CodeApi.resolve`: declared name, parameters and tier) to the facade methods the robot's
 * tools reach, with their limits and stop handling; it is killed at `--code-timeout` (and a stop
 * issued), refused past `--code-max-calls` primitive calls or `--code-max-move` metres of commanded
 * translation, and an abort (`stop` on the server) kills it. `--code-helpers` injects CaP-X's nine
 * numpy helpers (pure computation, listed by the server's `code.helpers`), and `--code-value-map` the value map
 * of `obs/voxel_map`: `value_map(lo, hi, cell)`, which a program fills from what it perceived and plans a path
 * through (the server's helper group `value_map`; it computes and moves nothing). The result carries stdout,
 * stderr, the traceback, `RESULT`, the primitive log and, like every motion tool, the latest camera
 * images; `details.status` is ran, error or timeout. `--stateless` keeps only the task and the
 * latest observation turn.
 *
 * Real robots refuse code mode unless `--code-real` and `--operator` are both on, and every program
 * is confirmed by the operator (`ui.confirm`) before it runs: by the --approval gate when it asks
 * about run_code (human, or standard), else here; never twice.
 *
 * `--code-oracle <file>` (simulators, with `--code=true`) runs a human-written reference program
 * instead of asking the model: CaP-X's oracles (`env_configs/human_oracle_code`), ported onto the
 * registry's primitives in `../<robot>/oracle/` (a bare name resolves there). The first prompt runs
 * it once through `code.run`, exactly as a `run_code` call would, and nothing is sent to the model;
 * the result records `code_oracle` (the file) and its sha256. The file's header comments
 * (`# key: value`) name the tier it needs (`tier:`, checked against --code-api / --privileged), the
 * task fields it was written for (checked against the episode's) and an optional `prelude:` file in
 * the same directory that is prepended (the CaP-X API names over the registry's primitives).
 */

import { createHash } from "node:crypto";
import { existsSync, mkdirSync, readFileSync, writeFileSync } from "node:fs";
import { basename, dirname, join } from "node:path";
import { fileURLToPath } from "node:url";
import type { AgentToolResult } from "@earendil-works/pi-agent-core";
import type { ExtensionAPI, ExtensionContext } from "@earendil-works/pi-coding-agent";
import { Type } from "typebox";
import type { HarnessTool } from "../../infra/harness.ts";
import type { RpcClient } from "../../infra/rpc.ts";
import { simCoordinates } from "../../infra/tiers.ts";
import { withoutBoundThinking } from "../../planner/bound-thinking.ts";
import { template } from "../../planner/context-version.ts";
import type { Manifest, ManifestEntry, Vars } from "../../primitives/manifest.ts";
import {
	type CodeApi,
	type CodeApiPrimitive,
	type CodeApiTier,
	codeEntries,
	codePrimitives,
	fetchCodeApi,
} from "../../primitives/registry.ts";
import { latestTurn, type ToolRegistrar } from "../units/index.ts";

/** `--code-api` values (CaP-X's S2, S3, S4); `--privileged` runs the registry's privileged tier (S1) instead. */
export const TIERS = ["high", "low", "low-noexamples", "raw"] as const;
/** The flags that run an oracle written for tier `want`: `privileged` is `--code-api=high --privileged`,
 * `<tier>+privileged` is `--code-api=<tier> --privileged` (a value --code-api itself refuses). */
export function oracleTierHint(want: string, privileged: boolean): string {
	const api =
		want === "privileged" ? "high" : want.endsWith("+privileged") ? want.slice(0, -"+privileged".length) : undefined;
	if (api) return privileged ? `pass --code-api=${api}` : `add --privileged with --code-api=${api}`;
	return `pass --code-api=${want}${privileged ? " without --privileged" : ""}`;
}
/** The session entry of an oracle run (`--code-oracle`). */
export const ORACLE_ENTRY = "code_oracle";
/** The base tiers `manifest` declares code primitives in, highest first (none without a manifest). */
export function manifestCodeTiers(manifest: Manifest | undefined): string[] {
	if (!manifest) return [];
	return ["high", "low", "raw"].filter((t) =>
		manifest.primitives.some((e) => e.side !== "ts" && e.doc.code && e.tier === t),
	);
}
/**
 * The registry tier an episode's programs run with: `--code-api` as given, else the robot's highest
 * manifest tier (high by default); `--privileged` turns high into the privileged tier and any other
 * into `<tier>+privileged`. One rule for code mode and for a student speaking the code surface
 * (../finetuned), so both render the same primitives.
 */
export function codeTier(explicitApi: string, manifest: Manifest | undefined, privileged: boolean): string {
	const api = explicitApi || manifestCodeTiers(manifest)[0] || "high";
	return privileged ? (api === "high" ? "privileged" : `${api}+privileged`) : api;
}
export type Tier = (typeof TIERS)[number];
/** A helper as the server's `code.helpers` lists it (services/.../utils/code_exec.py). */
export type Helper = { name: string; signature: string; doc: string };
/** A harness's tool, or a library skill's function, as the server's `code.tools` describes it (services/.../utils/tool_check.py): the signature holds its name. `uses`: a skill (`evo/skill`), and the primitives it calls; `skills`: the others of the list it calls. */
export type ToolDoc = {
	name: string;
	signature: string;
	doc: string;
	sha256: string;
	uses?: string[];
	skills?: string[];
};
/** `code.run`'s result (services/.../utils/code_exec.py `CodeRunner.run`), plus the robot's `finish` fields. */
export type RunResult = {
	status: "ran" | "error" | "timeout";
	stdout: string;
	stderr: string;
	traceback: string | null;
	error: string | null;
	result: unknown;
	calls: Record<string, unknown>[];
	n_calls: number;
	move_m: number;
	/** Only when tools were sent: how often the program called each, or null when it was killed before it said. */
	tools?: Record<string, number> | null;
	limit?: string;
	cancelled?: boolean;
	stop_issued?: boolean;
	ms: number;
	[key: string]: unknown;
};
type Result = AgentToolResult<unknown>;
type Json = Record<string, unknown>;

export const DEFAULT_TIMEOUT_S = 60;
export const DEFAULT_MAX_CALLS = 50;
export const DEFAULT_MAX_MOVE_M = 3;
/**
 * An oracle run's (`--code-oracle`) caps where the flag is not given: a reference program must not
 * be cut short by the model's defaults (CaP-X's two_arm_lift makes 52 calls, wipe about 83 and 5 m).
 */
export const ORACLE_MAX_CALLS = 1000;
export const ORACLE_MAX_MOVE_M = 50;
export const ORACLE_TIMEOUT_S = 600;
/** How many recorded env steps (two or three camera images each) one `code.recorded` call brings. */
const RECORDED_SLICE = 16;
/** The most rehearsals `--code-rehearse` may allow an episode. */
export const MAX_REHEARSALS = 64;

/** `--code-rehearse` as a count: 0 when not given, undefined when it is no whole number from 1 to MAX_REHEARSALS. */
export function rehearsals(flag: string): number | undefined {
	const v = flag.trim();
	if (!v) return 0;
	if (!/^\d+$/.test(v)) return undefined;
	const n = Number(v);
	return n >= 1 && n <= MAX_REHEARSALS ? n : undefined;
}

/**
 * `--code-oracle` as its files: one, or several separated by commas (candidates, with `--code-rehearse`). A file
 * whose own path holds a comma is that one file.
 */
export const oracleRefs = (flag: string): string[] =>
	existsSync(flag)
		? [flag]
		: flag
				.split(",")
				.map((r) => r.trim())
				.filter(Boolean);

/** A `--code-oracle` program: its file, header fields (`# key: value`) and the code that runs (prelude first). */
export type Oracle = { name: string; path: string; header: Record<string, string>; code: string; sha256: string };

/** Read an oracle file (a path, or a name in `dir`) with its header and prelude; throws when missing. */
export function loadOracle(ref: string, dir: string): Oracle {
	const path = existsSync(ref) ? ref : join(dir, ref.endsWith(".py") ? ref : `${ref}.py`);
	if (!existsSync(path)) throw new Error(`--code-oracle: no oracle ${ref} (looked in ${dir})`);
	const text = readFileSync(path, "utf8");
	const header: Record<string, string> = {};
	for (const line of text.split("\n")) {
		if (!line.startsWith("#")) break;
		const m = /^#\s*([\w-]+):\s*(.*?)\s*$/.exec(line);
		if (m) header[m[1]] = m[2];
	}
	const prelude = header.prelude ? readFileSync(join(dirname(path), header.prelude), "utf8") : "";
	const code = prelude ? `${prelude}\n${text}` : text;
	return { name: basename(path), path, header, code, sha256: createHash("sha256").update(code).digest("hex") };
}

export type CodeSpec = {
	/** The env server that serves `code.api` / `code.run` (up after the robot's `start`). */
	rpc: () => Pick<RpcClient, "call" | "interrupt">;
	/**
	 * Turn a `code.run` result into the robot's observation: absorb the new state (steps, success,
	 * the latest obs, frames) and return the latest camera images and state, as the robot's motion
	 * tools do. The run's own report is prepended by this module.
	 */
	observe: (result: RunResult, signal: AbortSignal | undefined) => Promise<Result>;
	/**
	 * Give the Flywheel recorder the env steps a program took (`code.recorded`, in order), as the robot's motion tools
	 * give theirs. A robot without it records none of a program's steps.
	 */
	recorded?: (steps: Json[]) => void;
	/** Why no program may run now (the episode ended), else undefined. */
	refuse?: () => string | undefined;
	/** The task text for the prompt (default: the episode's task flags). */
	instruction?: () => string;
	/**
	 * What the pure prompt must say about the state every result returns, beyond what the primitives' docs say: lines
	 * of the robot's own prompt that follow a flag rather than a tool (LIBERO's and robosuite's `state.touch` under
	 * --touch), which pure mode would otherwise drop with the rest of that prompt. Empty: no section. `--code=both`
	 * keeps the robot's prompt, so the notes are left out there.
	 */
	notes?: () => string;
	/** A real robot: code mode needs --code-real and --operator, and every program is confirmed. */
	real?: boolean;
	/** Default of --code-max-move, m (the accumulated translation one program may command). */
	maxMoveM?: number;
	/** Default of --code-timeout and of a program's timeout_s, s (primitives that take minutes, e.g. BEHAVIOR's). */
	timeoutS?: number;
};

/** The tool that calls a library skill's function outside code mode (`--skill-library`). */
export const USE_SKILL_TOOL = "use_skill";
export const USE_SKILL_SCHEMA = {
	name: USE_SKILL_TOOL,
	description:
		"Run one of the run's callable skills: a short program that an earlier run left, which moves the robot through its primitives. `args` are the function's arguments by name, as its signature lists them (load_skill shows what they mean). Returns what the function returned, the log of its primitive calls and the new camera images and state.",
	parameters: Type.Object({
		name: Type.String({ description: "The skill's name" }),
		args: Type.Optional(
			Type.Object({}, { additionalProperties: true, description: "The function's arguments by name" }),
		),
	}),
};

/** The program `use_skill` runs: the arguments cross as a JSON text in a string literal, so nothing of them is code. */
export const skillProgram = (fn: string, args: unknown) =>
	`import json\nRESULT = ${fn}(**json.loads(${JSON.stringify(JSON.stringify(args ?? {}))}))\n`;

/** The tool that rehearses a program (`--code-rehearse`). */
export const REHEARSE_TOOL = "rehearse_code";

const TEMPLATE = template(new URL("./SYSTEM.md", import.meta.url)).replace(/^<!--[\s\S]*?-->\n/, "");
const text = (s: string) => ({ type: "text" as const, text: s });

/** Keep every `[name]...[/name]` block when `on`, drop them otherwise. */
function section(prompt: string, name: string, on: boolean) {
	const re = new RegExp(`\\[${name}\\]\\n([\\s\\S]*?)\\[/${name}\\]\\n`, "g");
	return prompt.replace(re, on ? "$1" : "");
}

const indent = (s: string) => s.trim().replace(/^(?=.)/gm, "    ");

/**
 * The registry's primitives as the prompt shows them: a `def` line with the declared parameters
 * (`name: type` required, `name: type = None` optional), the doc, an `Args:` block and whether it
 * moves the robot.
 */
export function renderPrimitives(primitives: CodeApiPrimitive[]): string {
	return primitives
		.map((p) => {
			const params = Object.entries(p.params)
				.map(([k, v]) => `${k}: ${v.type}${v.required ? "" : " = None"}`)
				.join(", ");
			const args = Object.entries(p.params).map(([k, v]) =>
				`    ${k} (${v.type}${v.required ? "" : ", optional"}): ${v.description}`.trimEnd(),
			);
			const body = [
				p.doc.trim(),
				...(args.length ? ["", "Args:", ...args] : []),
				...(p.mutating ? ["", "Moves the robot."] : []),
			];
			return `def ${p.name}(${params}):\n${indent(body.join("\n"))}`;
		})
		.join("\n\n");
}

/** The server's helpers as the prompt shows them: a `def` line and the doc. */
export function renderHelpers(helpers: Helper[]): string {
	return helpers.map((h) => `def ${h.name}${h.signature}:${h.doc.trim() ? `\n${indent(h.doc)}` : ""}`).join("\n\n");
}

/** A harness's tools as the prompt shows them: a `def` line, the docstring and, for a skill, the primitives it calls. */
export function renderTools(tools: ToolDoc[]): string {
	return tools
		.map((t) => {
			const calls = [...(t.uses ?? []), ...(t.skills ?? [])].join(", ");
			return `def ${t.signature}:\n${indent(t.doc)}${calls ? `\n${indent(`Calls ${calls}.`)}` : ""}`;
		})
		.join("\n\n");
}

/** Register the code-mode flags and `run_code`; `mode()`, `start()`, `tools()`, `entries()`, `prompt()` and `result()` are read by ../robot.ts. */
export function code(
	pi: ExtensionAPI,
	spec: CodeSpec,
	tool: ToolRegistrar,
	task: () => Record<string, string> = () => ({}),
	base: {
		unitsOn: () => boolean;
		privileged: () => boolean;
		/** The robot's name: `--code-oracle <name>` resolves in `../<robot>/oracle/`. */
		robot?: string;
		/** Whether the robot is up (an oracle runs only then). */
		ready?: () => boolean;
		/** An oracle ran instead of the model: the episode ran and is over. */
		oracleRan?: () => void;
		/** The Flywheel recorder (../../capabilities/flywheel.ts), when the robot has one. */
		recorder?: { readonly recording: boolean; drop: (why: string) => void };
		/** The robot's primitive manifest: the prompt is rendered from it, and the server must run the same one. */
		manifest?: Manifest;
		/** Whether the run has a capability a manifest entry requires (the robot's view; the server must agree). */
		has?: (capability: string) => boolean;
		/** The robot's manifest variables (`{{name}}` in the code docs). */
		vars?: () => Vars;
		/** --approval already asked the operator about each run_code (../../capabilities/operator.ts): skip the real-robot prompt. */
		confirmed?: (code: string) => boolean;
		/** The tools of the run's harness (../../capabilities/harness.ts), as the session's start read them. */
		harnessTools?: () => HarnessTool[];
		/**
		 * The functions of the run's skill library (../../capabilities/skill-library.ts), as the session's start read them. In code
		 * mode the programs call them like the harness's tools; outside it `use_skill` calls one at a time.
		 */
		librarySkills?: () => HarnessTool[];
		/**
		 * --replan-every steps:<N> (../../planner/replan.ts): the env steps a program may take before it is stopped at its
		 * next primitive call, and what the result of one that was says.
		 */
		replan?: { steps: () => number | undefined; stopped: (tool: string, steps: number) => Json };
	} = { unitsOn: () => false, privileged: () => false },
) {
	pi.registerFlag("code", {
		type: "string",
		default: "false",
		description: "Code mode (run_code): true = only run_code/finish, both = next to the robot's tools",
	});
	pi.registerFlag("code-api", {
		type: "string",
		default: "",
		description: `Code mode primitive tier: ${TIERS.join(", ")} (CaP-X's S2, S3, S4; --privileged runs the privileged tier, S1). Default: the robot's highest tier (high, else low, else raw)`,
	});
	pi.registerFlag("code-oracle", {
		type: "string",
		default: "",
		description:
			"Code mode (simulators): run this reference program (a path, or a name in the robot's oracle/ dir) instead of the model",
	});
	pi.registerFlag("code-timeout", {
		type: "string",
		default: "",
		description: `Code mode: the most wall-clock seconds one program may run (default ${spec.timeoutS ?? DEFAULT_TIMEOUT_S}; ${ORACLE_TIMEOUT_S} for --code-oracle)`,
	});
	pi.registerFlag("code-max-calls", {
		type: "string",
		default: "",
		description: `Code mode: primitive calls one program may make (default ${DEFAULT_MAX_CALLS}; ${ORACLE_MAX_CALLS} for --code-oracle)`,
	});
	pi.registerFlag("code-max-move", {
		type: "string",
		default: "",
		description: `Code mode: metres of translation one program may command in total (default ${spec.maxMoveM ?? DEFAULT_MAX_MOVE_M}; ${ORACLE_MAX_MOVE_M} for --code-oracle)`,
	});
	pi.registerFlag("code-helpers", {
		type: "boolean",
		default: false,
		description: "Code mode: inject CaP-X's numpy helpers (pure computation) into the program",
	});
	pi.registerFlag("code-value-map", {
		type: "boolean",
		default: false,
		description:
			"Code mode: inject value_map, a voxel value map the program fills and plans a path through (pure computation)",
	});
	pi.registerFlag("code-rehearse", {
		type: "string",
		default: "",
		description: `Code mode (simulators whose server can put its state back): how many programs an episode may rehearse (rehearse_code: the program runs in the simulator, which is then put back where it was; at most ${MAX_REHEARSALS}). With several --code-oracle files, they are rehearsed in turn and the first that solves the task is run`,
	});
	pi.registerFlag("code-real", {
		type: "boolean",
		default: false,
		description: "Allow code mode on a real robot (with --operator; every program is confirmed first)",
	});
	// --stateless is the robot base's flag (../../robot.ts): units and code mode both honour it.

	/** "pure" (--code / --code=true), "both", or undefined (off). */
	const mode = (): "pure" | "both" | undefined => {
		const v = pi.getFlag("code");
		if (v === true || v === "true" || v === "pure") return "pure";
		return v === "both" ? "both" : undefined;
	};
	const libraryCode = () => base.librarySkills?.() ?? [];
	/** No code mode, and a library whose skills have code: `use_skill` runs them where a program of code mode runs. */
	const calling = () => mode() === undefined && libraryCode().length > 0;
	/** --code-api as given (empty: not given). */
	const explicitApi = () => String(pi.getFlag("code-api") ?? "").trim();
	/** The base tiers the robot's manifest declares code primitives in, highest first. */
	const manifestTiers = (): string[] => manifestCodeTiers(base.manifest);
	/** The registry tier this episode runs: --code-api, else the robot's highest tier; --privileged wins. */
	const tier = (): CodeApiTier | string => codeTier(explicitApi(), base.manifest, base.privileged());
	const defaultTimeout = spec.timeoutS ?? DEFAULT_TIMEOUT_S;
	/** A budget flag as given (empty when not): eval.sh keys its configuration on these. */
	const rawFlag = (name: string) => String(pi.getFlag(name) ?? "").trim();
	// An oracle run (--code-oracle) relaxes every cap its flag does not set.
	const oracleOn = () => !!String(pi.getFlag("code-oracle") ?? "").trim();
	const timeoutCap = () =>
		Number(rawFlag("code-timeout")) || (oracleOn() ? Math.max(ORACLE_TIMEOUT_S, defaultTimeout) : defaultTimeout);
	const maxCalls = () =>
		Math.max(1, Math.floor(Number(rawFlag("code-max-calls")) || (oracleOn() ? ORACLE_MAX_CALLS : DEFAULT_MAX_CALLS)));
	const maxMove = () => {
		const v = Number(rawFlag("code-max-move"));
		if (Number.isFinite(v) && v > 0) return v;
		return oracleOn() ? ORACLE_MAX_MOVE_M : (spec.maxMoveM ?? DEFAULT_MAX_MOVE_M);
	};
	const helpersOn = () => pi.getFlag("code-helpers") === true;
	const valueMapOn = () => pi.getFlag("code-value-map") === true;
	const oracleRef = () => String(pi.getFlag("code-oracle") ?? "").trim();
	/** How many programs the episode may rehearse (0: none; an unreadable flag is refused by configError). */
	const rehearseLimit = () => rehearsals(rawFlag("code-rehearse")) ?? 0;
	const oracleDir = () => fileURLToPath(new URL(`../../robots/${base.robot ?? "_"}/oracle/`, import.meta.url));
	const instruction = () =>
		spec.instruction?.() ||
		Object.entries(task())
			.map(([k, v]) => `${k} ${v}`)
			.join(", ");

	/** The registry's declaration for this session's tier and the helpers (fetched at `start`). */
	let api: CodeApi | undefined;
	/** The tier's primitives as the prompt shows them (from the manifest, checked against the server). */
	let primitives: CodeApiPrimitive[] = [];
	/** The manifest entries behind them, whatever their side: the ones the run's `modules` count (../../robot.ts). */
	let entries: ManifestEntry[] = [];
	let helpers: Helper[] = [];
	let valueMap: Helper[] = [];
	/** The harness's tools every program of this session is given (the bytes of the start's read), and the server's description of them. */
	let harnessTools: HarnessTool[] = [];
	let toolDocs: ToolDoc[] = [];
	const skills = () => toolDocs.filter((t) => t.uses);
	const computing = () => toolDocs.filter((t) => !t.uses);
	/** How often the session's programs called each tool, by their own word, and how many were killed before they gave it. */
	let toolCalls: Record<string, number> = {};
	let uncounted = 0;
	const resetToolCalls = () => {
		toolCalls = Object.fromEntries(harnessTools.map((t) => [t.name, 0]));
		uncounted = 0;
	};
	let registered = "";
	/** Whether the server can rehearse a program, as its preflight said. */
	let canRehearse = false;
	/** Whether the server counts a program's env steps, as its preflight said. */
	let countsSteps = false;
	/** Whether the server can hand back a program's env steps, as its preflight said. */
	let canRecord = false;
	/** The episode's rehearsals: how many ran, the simulator steps they took, how many ended with the task solved. */
	let rehearsed = { used: 0, steps: 0, solved: 0 };
	/** With several --code-oracle files: what each one's rehearsal gave, and the one that was run. */
	let candidates: Json[] = [];

	function registerTool() {
		const names = primitives.map((p) => p.name);
		const description = `Execute a Python program on the robot (code mode, ${tier()} tier). It may call the primitives ${names.join(", ")}${helpersOn() ? " and the numpy helpers" : ""}${valueMapOn() ? " and value_map" : ""}${harnessTools.length ? ` and the ${libraryCode().length ? "" : "harness's "}tools ${harnessTools.map((t) => t.name).join(", ")}` : ""}; assign RESULT to report a value. Returns stdout, stderr, the traceback, RESULT, the primitive call log and the new camera images and state. Limits: ${timeoutCap()} s, ${maxCalls()} primitive calls, ${maxMove()} m of translation per call.`;
		const key = `${description}|${rehearseLimit()}`;
		if (key === registered) return;
		registered = key;
		const parameters = Type.Object({
			code: Type.String({ description: "The Python program" }),
			timeout_s: Type.Optional(
				Type.Number({
					minimum: 1,
					description: `Wall-clock timeout, s (default ${Math.min(defaultTimeout, timeoutCap())}, at most ${timeoutCap()})`,
				}),
			),
		});
		tool("run_code", description, parameters, (params, signal, ctx) => runCode(params, signal, ctx));
		if (rehearseLimit() > 0)
			tool(
				REHEARSE_TOOL,
				`Rehearse a Python program: it runs in the simulator exactly as run_code would run it, with the same primitives and limits, and the simulator is then put back where it was, so nothing has moved. Returns the program's stdout, RESULT and call log, the steps it took and whether the task was solved at its end, and no images. At most ${rehearseLimit()} per episode.`,
				parameters,
				(params, signal, ctx) => runCode(params, signal, ctx, true),
			);
	}

	/** Outside code mode: `use_skill`, whose program calls the one function under every limit a program has. */
	function registerUseSkill() {
		tool(
			USE_SKILL_TOOL,
			`${USE_SKILL_SCHEMA.description} Limits: ${timeoutCap()} s, ${maxCalls()} primitive calls, ${maxMove()} m of translation per call.`,
			USE_SKILL_SCHEMA.parameters,
			(params, signal, ctx) => {
				const fn = libraryCode().find((t) => t.name === params.name.replaceAll("-", "_"));
				if (!fn) {
					const why = `${USE_SKILL_TOOL}: no callable skill is named ${params.name.slice(0, 80)}; they are ${libraryCode()
						.map((t) => t.name.replaceAll("_", "-"))
						.join(", ")}`;
					return Promise.resolve({ content: [text(why)], details: { status: "error", error: why } });
				}
				return runCode({ code: skillProgram(fn.name, params.args) }, signal, ctx, false, USE_SKILL_TOOL);
			},
		);
	}

	async function runCode(
		params: { code: string; timeout_s?: number },
		signal: AbortSignal | undefined,
		ctx: ExtensionContext,
		rehearse = false,
		as = "run_code",
	): Promise<Result> {
		const name = rehearse ? REHEARSE_TOOL : as;
		const refused =
			spec.refuse?.() ??
			(rehearse && rehearsed.used >= rehearseLimit()
				? `${REHEARSE_TOOL}: the episode's ${rehearseLimit()} rehearsal${rehearseLimit() === 1 ? " is" : "s are"} used; run_code runs a program`
				: undefined);
		if (refused) return { content: [text(refused)], details: { status: "error", error: refused } };
		const cap = timeoutCap();
		const timeout_s = Math.min(params.timeout_s ?? Math.min(defaultTimeout, cap), cap);
		if (spec.real && !(base.confirmed?.(params.code) ?? false)) {
			// A real robot: the operator reads the program before it moves anything.
			const go = ctx.hasUI ? await ctx.ui.confirm("Run this program on the robot?", params.code) : false;
			if (!go) {
				const why = ctx.hasUI
					? "the operator declined this program; it did not run"
					: "no operator UI to confirm the program; it did not run";
				return { content: [text(why)], details: { status: "error", error: why } };
			}
		}
		// An abort stops the server (its stop kills the program), but a sent call itself is waited
		// out: the run's result carries the steps it took and any success before the stop, which
		// an abandoned call would lose. A call still queued behind another one is never sent.
		const rpc = spec.rpc();
		if (signal?.aborted) return { content: [text(`${name}: aborted before it ran`)], details: { status: "error" } };
		let sent = false;
		const unsent = new AbortController();
		const onAbort = () => {
			void rpc.interrupt();
			if (!sent) unsent.abort();
		};
		signal?.addEventListener("abort", onAbort, { once: true });
		const maxSteps = base.replan?.steps();
		// Only a reference program's steps (--code-oracle) go to the Flywheel: it is the whole episode.
		const recording =
			!rehearse && oracleRun !== undefined && spec.recorded !== undefined && base.recorder?.recording === true;
		if (recording && !canRecord)
			base.recorder?.drop("this env server cannot hand back a program's steps: start it from this checkout");
		let r: RunResult;
		try {
			r = await rpc.call<RunResult>(
				"code.run",
				{
					code: params.code,
					timeout_s,
					tier: tier(),
					max_calls: maxCalls(),
					max_move_m: maxMove(),
					helpers: helpersOn(),
					// Only when on: a run without it makes the call it always made, which an older server takes.
					...(valueMapOn() ? { value_map: true } : {}),
					// Only with a harness that has some: every other run sends what it always did.
					...(harnessTools.length ? { tools: harnessTools } : {}),
					// Only for a rehearsal: a server that cannot put its simulator back refuses the keyword.
					...(rehearse ? { rehearse: true } : {}),
					// Only with --replan-every steps:<N>, which the start refused for a server that does not count them.
					...(maxSteps === undefined ? {} : { max_steps: maxSteps }),
					// Only for a program the Flywheel records.
					...(recording && canRecord ? { record: true } : {}),
				},
				(timeout_s + 60) * 1000,
				[],
				unsent.signal,
				() => {
					sent = true;
				},
			);
		} catch (err) {
			if (!sent && unsent.signal.aborted)
				return { content: [text(`${name}: aborted before it ran`)], details: { status: "error" } };
			throw err;
		} finally {
			signal?.removeEventListener("abort", onAbort);
		}
		if (harnessTools.length) {
			// The child's own word, which the server passed on only for the tools it sent.
			if (r.tools && typeof r.tools === "object")
				for (const t of harnessTools) toolCalls[t.name] = (toolCalls[t.name] ?? 0) + (Number(r.tools[t.name]) || 0);
			else uncounted += 1;
		}
		const report: Json = {
			status: r.status,
			...(r.error ? { error: r.error } : {}),
			...(r.limit ? { limit: r.limit } : {}),
			...(r.cancelled ? { cancelled: true } : {}),
			stdout: r.stdout,
			...(r.stderr ? { stderr: r.stderr } : {}),
			...(r.traceback ? { traceback: r.traceback } : {}),
			result: r.result ?? null,
			calls: r.calls,
			n_calls: r.n_calls,
			move_m: r.move_m,
			...(r.tools && typeof r.tools === "object" ? { tools: r.tools } : {}),
			ms: r.ms,
		};
		// A rehearsal the server says it put back: nothing of it is absorbed (no step, no success, no frame), and
		// the robot is not observed, since it is where the last result left it. Anything else the server answered
		// is a run that happened, and is absorbed below as one.
		if (rehearse && r.rehearsed === true && r.restored !== false) {
			const steps = Number(r.steps) || 0;
			rehearsed = {
				used: rehearsed.used + 1,
				steps: rehearsed.steps + steps,
				solved: rehearsed.solved + (r.success === true ? 1 : 0),
			};
			const outcome: Json = {
				...report,
				steps,
				...(typeof r.success === "boolean" ? { success: r.success } : {}),
				...(r.info && typeof r.info === "object" ? { info: r.info } : {}),
			};
			const left = rehearseLimit() - rehearsed.used;
			return {
				content: [
					text(
						`${REHEARSE_TOOL}: ${JSON.stringify(outcome, null, 1)}\nNothing moved: the simulator is back where it was before this program. ${left} rehearsal${left === 1 ? "" : "s"} left.`,
					),
				],
				details: { status: r.status, rehearsal: outcome },
			};
		}
		if (recording && canRecord) await collect(rpc, r);
		// After an abort the run's effects are absorbed, but the robot's observation (camera
		// images) is not fetched: its calls would fail on the aborted signal.
		let observed: Result;
		try {
			observed = await spec.observe(r, signal);
		} catch (err) {
			if (!signal?.aborted) throw err;
			observed = { content: [text("aborted: the latest images were not fetched")], details: {} };
		}
		// The server did not put a rehearsal back: the program ran on the episode itself, and the result says so.
		const stuck = rehearse
			? r.restored === false
				? `${REHEARSE_TOOL}: the server could not put the simulator back (a primitive is still running): this was a run, and the episode goes on from where it ended`
				: `${REHEARSE_TOOL}: the server ran the program without rehearsing it: this was a run, and the episode goes on from where it ended`
			: undefined;
		// Stopped for the planner to decide again; a rehearsal that ran on the episode is that, too.
		if (r.limit === "max_steps" && base.replan)
			Object.assign(report, base.replan.stopped(name, Number(r.steps) || 0));
		if (stuck) report.error = report.error ? `${stuck}; ${String(report.error)}` : stuck;
		const details = (observed.details ?? {}) as Json;
		return {
			...observed,
			content: [text(`${name}: ${JSON.stringify(report, null, 1)}`), ...observed.content],
			details: { ...details, status: stuck ? "error" : r.status, run: report },
		};
	}

	/** Hand the env steps of the program that just ran to the recorder; all of them, or the episode is not written. */
	async function collect(rpc: Pick<RpcClient, "call">, r: RunResult): Promise<void> {
		const kept = r.recorded as { steps?: unknown; complete?: unknown } | undefined;
		const n = Number(kept?.steps);
		if (kept?.complete !== true || n !== Number(r.steps)) {
			base.recorder?.drop(
				kept?.complete === true
					? `the env server kept ${n} of the program's ${r.steps} steps`
					: `the env server did not keep all of the program's ${r.steps} steps`,
			);
			return;
		}
		try {
			for (let start = 0; start < n; ) {
				const steps = await rpc.call<Json[]>("code.recorded", { start, count: RECORDED_SLICE }, 120_000);
				if (!Array.isArray(steps) || !steps.length) throw new Error(`step ${start} of ${n} is missing`);
				spec.recorded?.(steps);
				start += steps.length;
			}
		} catch (err) {
			base.recorder?.drop(`the program's steps: ${err instanceof Error ? err.message : err}`);
		}
	}

	pi.on("context", (event) => {
		if (!mode() || pi.getFlag("stateless") !== true) return undefined;
		const kept = latestTurn(event.messages);
		// The turns left out were before the reply kept: its signed thinking no longer follows them.
		return kept ? { messages: withoutBoundThinking(kept) } : undefined;
	});

	/** The oracle this session ran (`--code-oracle`), once it ran. */
	let oracleRun: Oracle | undefined;
	/** The server passed `code.preflight` this session (a real robot asks before it confirms or resets; `start` otherwise). */
	let preflighted = false;
	/** Whether the server runs programs under its sandbox uid, as its preflight said (null: it did not say so). */
	let isolated: boolean | null = null;
	pi.on("session_start", () => {
		oracleRun = undefined;
		preflighted = false;
		isolated = null;
		canRehearse = false;
		countsSteps = false;
		canRecord = false;
		rehearsed = { used: 0, steps: 0, solved: 0 };
		candidates = [];
		resetToolCalls();
	});

	/**
	 * Preflight the env server once per session: a server that cannot isolate a program (give it a
	 * uid of its own) refuses code mode here unless its operator opted out, before the robot resets
	 * or an operator confirms anything (a real robot calls it as soon as its server answers,
	 * ../../robot.ts `codePreflight`). Whether this pi is on another host (where its refusal may be
	 * waived) the server decides from the call's peer address; pi says nothing about itself. What the
	 * server says of isolation is recorded in the result (`code_isolated`).
	 */
	async function preflight(client: Pick<RpcClient, "call">): Promise<void> {
		if (!(mode() || calling()) || preflighted) return;
		type Preflight = {
			error?: string | null;
			isolated?: unknown;
			uid?: unknown;
			rehearse?: unknown;
			max_steps?: unknown;
			record?: unknown;
		};
		let pre: Preflight;
		try {
			pre = await client.call<Preflight>("code.preflight", {}, 30_000);
		} catch (err) {
			// Only a server without the method (older, or a stand-in) is let through: its code.run still
			// refuses on its own. A token refusal, a busy server or a timeout is the server's answer.
			if (!/unknown (RPC )?method/i.test(err instanceof Error ? err.message : String(err))) throw err;
			pre = {};
		}
		if (pre.error) throw new Error(pre.error);
		// True only with the sandbox uid named: a server before this answered isolated true whenever it refused nothing.
		isolated = pre.isolated === false ? false : pre.isolated === true && typeof pre.uid === "number" ? true : null;
		canRehearse = pre.rehearse === true;
		countsSteps = pre.max_steps === true;
		canRecord = pre.record === true;
		preflighted = true;
	}
	// --code-oracle: the first prompt runs the reference program once, as run_code would; the model is never asked.
	pi.on("input", async (_event, ctx) => {
		if (!oracleRef() || !mode() || !(base.ready?.() ?? false)) return undefined;
		if (oracleRun) return { action: "handled" as const };
		const all = oracleRefs(oracleRef()).map((ref) => loadOracle(ref, oracleDir()));
		let o = all[0];
		oracleRun = o;
		if (all.length > 1) {
			// Several candidates: they are rehearsed in the order given up to the first whose rehearsal ends with the
			// task solved, which is the one that runs; when none does, the first runs, as it would have alone.
			candidates = [];
			for (const c of all) {
				const d = ((await runCode({ code: c.code, timeout_s: timeoutCap() }, undefined, ctx, true)).details ??
					{}) as Json;
				const re = d.rehearsal as Json | undefined;
				candidates.push({
					file: c.name,
					sha256: c.sha256,
					// No rehearsal in the answer: the program ran on the episode, or was refused; either ends the choosing.
					rehearsed: re !== undefined,
					status: (re?.status ?? d.status ?? "error") as string,
					...(re ? { success: re.success === true, steps: re.steps } : {}),
					...(re?.error || d.error ? { error: String(re?.error ?? d.error).slice(0, 500) } : {}),
				});
				if (!re || (re.status === "ran" && re.success === true)) break;
			}
			const broken = candidates.find((c) => c.rehearsed !== true);
			if (broken) {
				const why = `--code-oracle: the rehearsal of ${String(broken.file)} did not happen (${String(broken.error ?? broken.status)}); no program was chosen`;
				pi.appendEntry(ORACLE_ENTRY, { candidates, chosen: null, error: why });
				base.oracleRan?.();
				if (ctx.hasUI) ctx.ui.notify(why, "warning");
				else console.error(`[code-oracle] ${why}`);
				return { action: "handled" as const };
			}
			const first = candidates.findIndex((c) => c.status === "ran" && c.success === true);
			o = all[Math.max(first, 0)];
			oracleRun = o;
		}
		const r = await runCode({ code: o.code, timeout_s: timeoutCap() }, undefined, ctx);
		const details = (r.details ?? {}) as Json;
		const entry = {
			file: o.name,
			sha256: o.sha256,
			header: o.header,
			run: details.run ?? null,
			...(all.length > 1 ? { candidates, chosen: o.name } : {}),
		};
		pi.appendEntry(ORACLE_ENTRY, entry);
		// pi writes no session file for a session without an assistant message: the run's full report
		// (stdout, traceback, the primitive log) is kept next to where the session would be.
		try {
			const dir = ctx.sessionManager.getSessionDir();
			if (dir) {
				mkdirSync(dir, { recursive: true });
				writeFileSync(join(dir, "code_oracle.json"), `${JSON.stringify(entry, null, 1)}\n`);
			}
		} catch {}
		base.oracleRan?.();
		const summary = `code oracle ${o.name}: ${details.status ?? "error"}`;
		if (ctx.hasUI) ctx.ui.notify(summary, details.status === "ran" ? "info" : "warning");
		else
			console.error(
				`[code-oracle] ${summary}${details.run ? ` ${JSON.stringify(details.run).slice(0, 2000)}` : ""}`,
			);
		return { action: "handled" as const };
	});

	/** Why --code-oracle cannot run in this episode (mode, robot, file, tier, task), else undefined. */
	function oracleError(): string | undefined {
		if (!oracleRef()) return undefined;
		if (mode() !== "pure") return "--code-oracle runs a program instead of the model: it needs --code=true";
		if (spec.real) return "--code-oracle is for simulators; a real robot runs no unattended program";
		const refs = oracleRefs(oracleRef());
		if (refs.length > 1 && rehearseLimit() < refs.length)
			return `--code-oracle names ${refs.length} programs: one of them is chosen by rehearsing each, which needs --code-rehearse ${refs.length} or more`;
		const seen = new Set<string>();
		for (const ref of refs) {
			let o: Oracle;
			try {
				o = loadOracle(ref, oracleDir());
			} catch (err) {
				return err instanceof Error ? err.message : String(err);
			}
			if (seen.has(o.sha256)) return `--code-oracle names the program ${o.name} twice`;
			seen.add(o.sha256);
			const want = o.header.tier;
			if (want && want !== tier())
				return `--code-oracle ${o.name} is written for the ${want} tier, this episode runs ${tier()} (${oracleTierHint(want, base.privileged())})`;
			const fields = task();
			for (const [k, v] of Object.entries(fields))
				if (o.header[k] !== undefined && o.header[k] !== v)
					return `--code-oracle ${o.name} is written for ${k} ${o.header[k]}, this episode runs ${k} ${v}`;
		}
		return undefined;
	}
	/** Why --code-rehearse cannot be honoured (its value, the mode, a real robot), else undefined. */
	function rehearseError(): string | undefined {
		const raw = rawFlag("code-rehearse");
		if (!raw) return undefined;
		if (rehearsals(raw) === undefined)
			return `--code-rehearse must be a whole number from 1 to ${MAX_REHEARSALS}, got "${raw}"`;
		if (!mode()) return "--code-rehearse rehearses a program of code mode: it needs --code";
		if (spec.real) return "--code-rehearse is for simulators: a real robot has no copy of itself to rehearse in";
		return undefined;
	}

	return {
		mode,
		/** Why the robot must not start with these flags, else undefined. */
		configError: (): string | undefined => {
			if (!mode() && oracleRef()) return "--code-oracle runs a program instead of the model: it needs --code=true";
			if (!mode() && (rehearseError() || !calling())) return rehearseError();
			if (base.unitsOn()) return "--code and --units are mutually exclusive: pick one mode";
			const t = explicitApi();
			if (t && !(TIERS as readonly string[]).includes(t))
				return `--code-api must be one of ${TIERS.join(", ")}, got "${t}"`;
			const have = manifestTiers();
			const baseTier = t === "low-noexamples" ? "low" : t;
			if (t && base.manifest && !have.includes(baseTier))
				return `--code-api=${t}: this robot has no ${baseTier}-tier code primitives; its tiers are ${have.join(", ") || "none"} (omit --code-api for ${have[0] ?? "none"})`;
			if (spec.real && !(pi.getFlag("code-real") === true && pi.getFlag("operator") === true))
				return "code mode on a real robot needs both --code-real and --operator (every program is then confirmed by the operator)";
			return rehearseError() ?? oracleError();
		},
		/** Whether the env server counts a program's env steps (`max_steps`), once the preflight ran. */
		countsSteps: () => countsSteps,
		/** The env server's `code.preflight`, once per session; a real robot calls it before it confirms or resets. */
		preflight,
		/**
		 * After the robot is up: fetch this tier's registry (and the helpers) and register `run_code`; the tools to
		 * activate. `answered` gives the entries whose servers answer: the prompt and `run_code` name no other.
		 */
		start: async (
			answered: (entries: ManifestEntry[]) => Promise<ManifestEntry[]> = async (e) => e,
		): Promise<string[]> => {
			if (!mode() && !calling()) return [];
			const client = spec.rpc();
			api = await fetchCodeApi(client as RpcClient, tier() as CodeApiTier);
			if (!api) throw new Error("code mode needs an env server with a primitive registry (code.api)");
			const m = base.manifest;
			if (!m) throw new Error("code mode needs the robot's primitive manifest");
			if (api.manifest_digest !== m.digest)
				throw new Error(
					`the env server runs primitive manifest ${api.manifest_digest.slice(0, 12)}, this pi ${m.digest.slice(0, 12)}: start the server from this checkout`,
				);
			primitives = codePrimitives(m, tier() as CodeApiTier, base.has ?? (() => false), base.vars?.() ?? {});
			entries = codeEntries(m, tier() as CodeApiTier, base.has ?? (() => false));
			const mine = primitives.map((p) => p.name).sort();
			const theirs = [...api.available].sort();
			if (JSON.stringify(mine) !== JSON.stringify(theirs))
				throw new Error(
					`pi and the env server disagree on the ${tier()} primitives: pi has ${mine.join(", ") || "none"}, the server ${theirs.join(", ") || "none"}`,
				);
			if (!primitives.length)
				throw new Error(
					`this robot has no ${tier()}-tier code primitives this run; its tiers are ${manifestTiers().join(", ") || "none"}`,
				);
			entries = await answered(entries);
			const up = new Set(entries.map((e) => e.name));
			primitives = primitives.filter((p) => up.has(p.name));
			if (!primitives.length)
				throw new Error(
					`every ${tier()}-tier code primitive needs a perception server that does not answer: ${mine.join(", ")}`,
				);
			// Unless the robot asked before its reset and operator confirmation (a real robot does).
			await preflight(client as RpcClient);
			if (rehearseLimit() > 0 && !canRehearse)
				throw new Error(
					"--code-rehearse needs an env server that can put its simulator back where it was (its code.preflight says rehearse): this robot's server cannot, or it is older than this checkout",
				);
			helpers = helpersOn() ? await client.call<Helper[]>("code.helpers", {}, 30_000) : [];
			valueMap = [];
			if (valueMapOn()) {
				try {
					valueMap = await client.call<Helper[]>("code.helpers", { group: "value_map" }, 30_000);
				} catch (err) {
					if (
						!/unexpected keyword|positional argument|helper group/i.test(
							err instanceof Error ? err.message : String(err),
						)
					)
						throw err;
					throw new Error(
						"--code-value-map needs an env server that has the value map (code.helpers group value_map): start the server from this checkout",
					);
				}
			}
			// Only with tools: a run without them makes the calls it always made, and an older server lacks the method.
			harnessTools = [...(base.harnessTools?.() ?? []), ...libraryCode()];
			const whose = libraryCode().length ? "run" : "harness";
			toolDocs = [];
			resetToolCalls();
			if (harnessTools.length) {
				try {
					toolDocs = await client.call<ToolDoc[]>("code.tools", { tools: harnessTools }, 30_000);
				} catch (err) {
					if (!/unknown (RPC )?method/i.test(err instanceof Error ? err.message : String(err))) throw err;
					throw new Error(
						`the ${whose} has tools (${harnessTools.map((t) => t.name).join(", ")}) and the env server does not serve code.tools: start the server from this checkout`,
					);
				}
				for (const t of toolDocs) {
					// A server from before the skills describes one as a tool whose first argument the program would owe.
					if (!t.uses && /^\w+\(robot\b/.test(t.signature))
						throw new Error(
							`the ${whose}'s skill ${t.name} takes the robot's primitives, which this env server does not give a tool: start the server from this checkout`,
						);
					const absent = (t.uses ?? []).filter((name) => !mine.includes(name));
					if (absent.length)
						throw new Error(
							`the ${whose}'s skill ${t.name} calls ${absent.join(", ")}, which the ${tier()} primitives of this run do not have (they are ${mine.join(", ")}): choose the tier or the flag that gives it`,
						);
				}
			}
			if (!mode()) {
				registerUseSkill();
				return [USE_SKILL_TOOL];
			}
			registerTool();
			return rehearseLimit() > 0 ? ["run_code", REHEARSE_TOOL] : ["run_code"];
		},
		/** Whether the episode rehearsed a program. */
		rehearsed: () => rehearsed.used > 0,
		/** The code-mode tools (pure mode adds finish). */
		tools: () => (mode() ? (rehearseLimit() > 0 ? ["run_code", REHEARSE_TOOL] : ["run_code"]) : []),
		/** The start's description of the tools and skills the session's programs were given. */
		toolDocs: (): ToolDoc[] => toolDocs,
		/** The tool a program runs through: `run_code`, or `use_skill` where a library's skills are called without code mode. */
		programTool: (): string => (calling() ? USE_SKILL_TOOL : "run_code"),
		/** How often the session's programs called each tool, and how many were killed before they said. */
		toolCalls: () => ({ calls: { ...toolCalls }, uncounted }),
		/** Outside code mode, the primitives a library's skills call, and what a call of one runs under. */
		skillEntries: (): ManifestEntry[] => {
			if (!calling()) return [];
			const used = new Set(toolDocs.flatMap((t) => t.uses ?? []));
			return entries.filter((e) => used.has(e.name));
		},
		skillRun: (): Json | undefined =>
			calling()
				? {
						code_api: tier(),
						timeout_s: timeoutCap(),
						max_calls: maxCalls(),
						max_move_m: maxMove(),
						isolated,
						...(api ? { code_tier_digest: api.digest } : {}),
					}
				: undefined,
		/** The manifest entries of the primitives this session's programs may call (its tier's, fetched at `start`). */
		entries: (): ManifestEntry[] => (mode() ? entries : []),
		/** Pure mode: the whole prompt. Both mode: the section appended to the robot's prompt. */
		prompt: () => {
			const m = mode();
			let p = section(TEMPLATE, "pure", m === "pure");
			p = section(p, "both", m === "both");
			p = section(p, "helpers", helpersOn());
			p = section(p, "value_map", valueMapOn());
			p = section(p, "tools", computing().length > 0);
			p = section(p, "skills", skills().length > 0);
			p = section(p, "rehearse", rehearseLimit() > 0);
			// The template is the harness's words; with a library the functions are not all its own.
			if (libraryCode().length) p = p.replaceAll("(this harness's own ", "(this run's own ");
			// Both mode keeps the robot's prompt, which says this itself: there the notes would be a second copy.
			const notes = m === "pure" ? (spec.notes?.().trim() ?? "") : "";
			p = section(p, "notes", notes !== "");
			p = section(p, "privileged", base.privileged());
			// The perception-isolation rule ("object coordinates are never given") holds only while no primitive hands
			// the program the simulator's object coordinates: --privileged's ground truth, or a primitive of the tier
			// that provides one of ../../infra/tiers.ts SIM_COORDINATES (nav_sim's view_scene_graph under
			// --nav-scene-graph). Only the tier's own primitives count: the program can call no other.
			p = section(p, "isolated", !base.privileged() && simCoordinates(entries) === undefined);
			p = section(p, "stateless", pi.getFlag("stateless") === true);
			p = section(p, "real", spec.real === true);
			const vars: Record<string, string> = {
				task: instruction(),
				tier: tier(),
				timeout: String(timeoutCap()),
				max_calls: String(maxCalls()),
				max_move: String(maxMove()),
				api: renderPrimitives(primitives) || "(none)",
				helpers: renderHelpers(helpers),
				value_map: renderHelpers(valueMap),
				tools: renderTools(computing()),
				skills: renderTools(skills()),
				rehearse: String(rehearseLimit()),
				notes,
			};
			return p.replace(/\{\{(\w+)\}\}/g, (match, k: string) => vars[k] ?? match).trim();
		},
		/** The `expert` record whose program ran (its file names it, ../../infra/expert.ts), else undefined. */
		expert: (): string | undefined => oracleRun?.header.expert,
		/** What a raw Flywheel episode says of a reference program's run: no model planned it. */
		episodeMark: (): Json =>
			oracleRun
				? {
						planner: "expert",
						expert: oracleRun.header.expert ?? null,
						program_sha256: oracleRun.sha256,
						privileged: base.privileged(),
					}
				: {},
		/** The robot result's code-mode fields: the mode and the tier the programs ran with. */
		result: () =>
			mode()
				? {
						code: mode() === "pure" ? "true" : "both",
						code_api: tier(),
						// Chosen by default (the robot's highest tier), not by --code-api.
						code_api_auto: !explicitApi(),
						// The budget the programs ran under (effective) and as flagged (eval.sh's configuration key).
						code_budget: {
							timeout_s: timeoutCap(),
							max_calls: maxCalls(),
							max_move_m: maxMove(),
							helpers: helpersOn(),
							...(valueMapOn() ? { value_map: true } : {}),
							...(rehearseLimit() > 0 ? { rehearse: rehearseLimit() } : {}),
						},
						code_budget_flags: `timeout=${rawFlag("code-timeout")}+max_calls=${rawFlag("code-max-calls")}+max_move=${rawFlag("code-max-move")}+helpers=${helpersOn()}${valueMapOn() ? "+value_map" : ""}${rehearseLimit() > 0 ? `+rehearse=${rawFlag("code-rehearse")}` : ""}${oracleOn() ? "+oracle" : ""}`,
						// Whether the programs ran under a uid of their own, as the server's preflight said (null: it did not say).
						code_isolated: isolated,
						// The digest of the tier the programs ran with (robot.ts's code_api_digest is the episode's whole registry).
						...(api ? { code_tier_digest: api.digest } : {}),
						// A reference program ran, not the model: never comparable with a planner's run.
						...(oracleRun ? { code_oracle: oracleRun.name, code_oracle_sha256: oracleRun.sha256 } : {}),
						...(oracleRun?.header.expert ? { expert: oracleRun.header.expert } : {}),
						// Several reference programs: what each one's rehearsal gave; code_oracle is the one that ran.
						...(candidates.length ? { code_oracle_candidates: candidates } : {}),
						// Only with --code-rehearse: the rehearsals that ran, the simulator steps they took (none of them
						// the episode's) and how many ended with the task solved.
						...(rehearseLimit() > 0 ? { code_rehearse: { limit: rehearseLimit(), ...rehearsed } } : {}),
						// Only with a harness that has tools: how often the programs called each (their own word, a lower
						// bound), and how many programs were killed before they gave it; `skills`, those that call primitives.
						...(harnessTools.length
							? {
									code_tools: {
										names: harnessTools.map((t) => t.name),
										...(skills().length ? { skills: skills().map((t) => t.name) } : {}),
										calls: toolCalls,
										uncounted,
									},
								}
							: {}),
					}
				: {},
	};
}
