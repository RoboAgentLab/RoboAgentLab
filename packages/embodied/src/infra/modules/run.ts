/**
 * The modules a run used, for its result entry (`modules`): the env, the action surface, what the planner was fed
 * back, what its tools and code primitives stood on or implement, the planner kind and the memory. Read from the
 * result's own fields, from the manifest entries the run exposed (their `requires` and `provides`) and from what the
 * robot's observations carried, so it records what ran, not what a flag asked for.
 *
 * A reference is a registry id (./registry.json), with the implementation after a colon when the run names one
 * (`obs/segmenter:sam3`). `cellOf` is the O and A tier the list amounts to.
 */

import { VLA_SKILLS } from "../tiers.ts";
import type { Module } from "./index.ts";

/** A capability a manifest entry requires (`requires`), as the module that serves it. */
export const CAPABILITY_MODULES: Record<string, string> = {
	sam3: "obs/segmenter:sam3",
	robot_sam3: "obs/segmenter:sam3",
	molmo: "obs/pointing:molmo",
	unidepth: "obs/depth:unidepth",
	geometry: "obs/back_project",
	grasp: "obs/grasp",
	grasp_advisor: "obs/grasp",
	ik: "exec/ik",
	joints: "exec/ik",
	vla: "exec/vla",
	pi0: "exec/vla:pi05",
	rldx: "exec/vla:rldx",
	lingbot: "exec/vla:lingbot",
	xpolicy: "exec/policy:xpolicylab",
	privileged: "obs/gt_poses",
};

/** The planner kinds (../../planner/kind.ts) that are a loop feature of their own. */
const PLANNER_MODULES: Record<string, string> = {
	finetuned: "loop/finetuned",
	spar: "loop/finetuned",
	eta0: "loop/finetuned",
	prime: "loop/finetuned",
	ruar1: "loop/finetuned",
	flash: "loop/replay",
	replay: "loop/replay",
	human: "loop/human",
	ensemble: "loop/search:ensemble",
	score: "loop/search:sample_and_score",
	roles: "loop/roles",
	team: "loop/roles:team",
};

export type RunFacts = {
	/** The result's `robot`. */
	robot: string;
	/** The result's `code` (`true`, `both`), when code mode ran. */
	code?: unknown;
	/** Units mode ran (the result has `units_plugins`). */
	units: boolean;
	/**
	 * The result's `units_plugins`: the plugins that ran (../../modes/units/index.ts `effective`), not the ones
	 * --units-plugins named. A plugin the robot could not run is not among them (point without a point spec, a
	 * wrist-view plugin without a wrist view).
	 */
	unitsPlugins?: readonly string[];
	/** The result's `vdm`, `privileged`, `anchor_image`, `xpolicy`, `motormind`. */
	vdm: boolean;
	privileged: boolean;
	anchored: boolean;
	xpolicy: boolean;
	motormind: boolean;
	/** A finish check was on (--verify, or units mode's --units-verify), whether or not the episode reached `finish`. */
	verified: boolean;
	/** The finish or subgoal check read the environment's own verdict (`--verify-checks` under `--privileged`). */
	successQuery?: boolean;
	/** `--keep-images`, effective. */
	keepImages: number;
	/** Memory's section was in the prompt. */
	memory: boolean;
	/** A roles planner with an upper role set the subgoals its last role acted on (../../planner/roles.ts). */
	hierarchy?: boolean;
	/** `--progress` was on: the planner kept a subtask list. */
	progress?: boolean;
	/**
	 * In-context examples were on (`--demos` above 0, `--demos-file`): from the episode store or a demos file, fixed or
	 * retrieved by task (../../capabilities/demos.ts), whatever was found.
	 */
	demos?: { source: "store" | "file"; kind: "fixed" | "retrieved" };
	/** The ik service's backend when the env server planned the robot's moves through it (--ik, `RobotSpec.ikPlansMoves`). */
	ikPlanner?: string;
	/**
	 * What the env server stands for beyond the robot's own env module (`RobotSpec.envModules`): a simulator it runs
	 * (`env/isaac-lab`), what its observations carry (`obs/proprio`).
	 */
	env?: string[];
	/**
	 * What every observation of the run carried (`RobotSpec.observes`, e.g. nav_sim's range scan), whichever manifest
	 * entries it exposed.
	 */
	observes?: readonly string[];
	/** The env server held the commands to declared limits (`RobotSpec.safety`: the gym bridge's --gym-limits). */
	safety?: boolean;
	/** `--only-tools` narrowed the robot's tools to a fixed skill list. */
	skills?: boolean;
	/**
	 * `--skill-library` was on (../../capabilities/skill-library.ts): the planner could read and call the library's skills,
	 * whether or not it did and whatever the library held, so two versions of a library list the same modules.
	 */
	skillLibrary?: boolean;
	/** `--critic` was on. */
	critic?: boolean;
	/**
	 * `--mm-monitor` (../../modes/motormind/monitor.ts) or `--replan-on` (../../planner/replan.ts) was on: a model or a
	 * rule watched the actions while they ran, whether or not it saw one or stopped anything, so every episode of one
	 * configuration lists the same modules.
	 */
	monitor?: boolean;
	/** Code mode rehearsed a program (`--code-rehearse`, ../../modes/code): one that was allowed and never used does not count. */
	rehearsed?: boolean;
	/**
	 * `--listen` was on, in this mode (../../observation/listen.ts): the operator's speech as text, whether or not
	 * anything was said, so every episode of one configuration lists the same modules.
	 */
	listen?: "correction" | "instruction";
	/**
	 * `--ask-operator` was on (../../capabilities/ask-operator.ts): the planner could ask the operator, or the script in
	 * their place, whether or not it did, so every episode of one configuration lists the same modules.
	 */
	asksOperator?: boolean;
	/**
	 * `--recall` was on (../../capabilities/recall.ts): the planner could search the run's libraries, an episode store among
	 * them or not, whether or not it did.
	 */
	recall?: { episodes: boolean };
	/**
	 * `--preferences` was on (../../capabilities/preferences.ts): the user's stored preferences were a section of the
	 * prompt, whether or not the file held any, so every episode of one configuration lists the same modules.
	 */
	preferences?: boolean;
	/** The result's `planner`. */
	planner: string;
	/**
	 * The `requires` of every manifest entry the run exposed: the one each activated tool was registered from (its
	 * privileged twin under --privileged; the units' own tools have none), and each code primitive of its tier,
	 * whatever its side, but one that needs a perception server the start's probe found off.
	 */
	requires: string[];
	/**
	 * The `provides` of those entries: the modules they implement (a back-projection tool, a motion planner); and
	 * those of the robot's units point spec while the point plugin's tool is active.
	 */
	provides?: string[];
	/** The tools the session activated. */
	tools: string[];
};

/** The run's modules, sorted, each once. */
export function runModules(f: RunFacts): string[] {
	const out = new Set<string>([`env/${f.robot.replaceAll("_", "-")}`, ...(f.env ?? []), "mem/history"]);
	const code = f.code === "true" || f.code === "both";
	if (code) out.add("act/code");
	if (f.units) out.add("act/units");
	// The point plugin's marks are contact points the planner, a VLM, proposes on the image: proposed keypoints,
	// where obs/pointing is a pointing model's answer to a phrase. The side check of each mark is optional
	// (--units-point-verify rounds, in the result's params; 0 makes no side call), so it is no part of what the
	// module name says: a run with the plugin records the module at any number of rounds.
	if (f.unitsPlugins?.includes("point")) out.add("obs/keypoints:vlm");
	// Tools are the surface unless a mode with its own tools replaced them (--code=true, --units=true, MotorMind).
	if (!f.motormind && (f.code === "both" || !(code || f.units))) out.add(f.skills ? "act/skills" : "act/tools");
	if (f.keepImages > 0 || f.anchored) out.add("obs/rgb");
	if (f.vdm) out.add("obs/vqa");
	if (f.privileged) out.add("obs/gt_poses");
	if (f.successQuery) out.add("obs/success_query");
	if (f.xpolicy) out.add("exec/policy:xpolicylab");
	if (f.memory) out.add("mem/lessons");
	if (f.progress) out.add("mem/progress");
	if (f.preferences) out.add("mem/preferences");
	if (f.demos) {
		out.add("loop/demos");
		// A demos file is no episode store; a code tier's docstring examples are its API, not this module.
		if (f.demos.source === "store") out.add("mem/episodes");
		if (f.demos.kind === "retrieved") out.add("mem/retrieval");
	}
	if (f.recall) out.add("mem/retrieval");
	if (f.skillLibrary) out.add("mem/skills");
	if (f.recall?.episodes) out.add("mem/episodes");
	if (f.verified) out.add("loop/verifier");
	if (f.hierarchy) out.add("loop/hierarchy");
	if (f.critic) out.add("loop/critic");
	if (f.monitor) out.add("loop/monitor");
	if (f.rehearsed) out.add("loop/search:rehearse");
	// The operator's words as text; as corrections into the running session they are a person in the loop too.
	if (f.listen) out.add("obs/audio:asr");
	if (f.listen === "correction" || f.asksOperator) out.add("loop/human");
	if (f.safety) out.add("exec/safety");
	for (const cap of f.requires) if (CAPABILITY_MODULES[cap]) out.add(CAPABILITY_MODULES[cap]);
	for (const ref of f.provides ?? []) out.add(ref);
	for (const ref of f.observes ?? []) out.add(ref);
	if (f.ikPlanner) out.add(`exec/planner:${f.ikPlanner}`);
	if (f.tools.some((t) => VLA_SKILLS.has(t))) {
		out.add("act/subgoal");
		if (![...out].some((m) => m.startsWith("exec/vla"))) out.add("exec/vla");
	}
	if (PLANNER_MODULES[f.planner]) out.add(PLANNER_MODULES[f.planner]);
	// An implementation named makes the bare module redundant.
	for (const m of [...out]) if (m.includes(":")) out.delete(m.split(":")[0]);
	return [...out].sort();
}

/**
 * The cell the modules amount to: the highest observation tier and the highest action level among them, by the
 * registry's `tier` and `level`. A module the registry does not know counts for nothing.
 */
export function cellOf(modules: string[], registry: Module[]): { o: string | null; a: string | null } {
	const by = new Map(registry.map((m) => [m.id, m]));
	const top = (values: (string | undefined)[]) =>
		values
			.filter((v): v is string => !!v)
			.sort()
			.at(-1) ?? null;
	const known = modules.map((m) => by.get(m.split(":")[0]));
	return { o: top(known.map((m) => m?.tier)), a: top(known.map((m) => m?.level)) };
}
