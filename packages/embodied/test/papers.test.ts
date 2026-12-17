import assert from "node:assert/strict";
import { readdirSync } from "node:fs";
import { test } from "node:test";
import {
	checkPapers,
	checkProvides,
	implied,
	loadPapers,
	loadRegistry,
	type Module,
	missing,
	PAPERS_DIR,
	type PaperDeclaration,
	reverseIndex,
} from "../src/infra/modules/index.ts";
import { CAPABILITY_MODULES, cellOf, type RunFacts, runModules } from "../src/infra/modules/run.ts";
import { PAPERS } from "../src/infra/setup/axes.ts";
import { choose, PRESET_NAMES } from "../src/infra/tiers.ts";
import { checkEntry, loadManifest, type ManifestEntry } from "../src/primitives/manifest.ts";

const registry = loadRegistry();
const papers = loadPapers();

test("the declarations in the package hold against the registry", () => {
	assert.deepEqual(checkPapers(papers, registry, readdirSync(PAPERS_DIR)), []);
});

test("every preset and every paper the wizard offers has a declaration that names it", () => {
	const settings = new Set(papers.flatMap((p) => p.settings.map((s) => s.preset)));
	assert.deepEqual(
		PRESET_NAMES.filter((n) => !settings.has(n)),
		[],
	);
	// The wizard's ported papers run as a preset; CaP-X's as `--tier <t>`, which is the preset capx-<t>.
	assert.deepEqual(
		PAPERS.map((p) => p.id).filter((id) => !settings.has(id)),
		[],
	);
});

test("a preset stands for the modules its expansion settles", () => {
	const of = (preset: string) => implied(choose(undefined, preset) as NonNullable<ReturnType<typeof choose>>);
	assert.deepEqual(of("showharness"), ["act/units", "obs/rgb"]);
	assert.deepEqual(of("rpent"), ["act/subgoal", "exec/vla", "mem/lessons", "obs/rgb"]);
	assert.deepEqual(of("openeta"), ["obs/rgb", "obs/vqa"]);
	assert.deepEqual(of("xpolicylab"), ["exec/policy", "obs/rgb"]);
	// Text feedback adds no camera; the ROS 2 bridge is the robot it runs on.
	assert.deepEqual(of("ros-mcp-server"), ["env/ros2-bridge"]);
	assert.deepEqual(of("capx-S1"), ["act/code", "obs/gt_poses"]);
	assert.deepEqual(of("capx-S3"), ["act/code"]);
	assert.deepEqual(of("capx-M2"), ["act/code", "obs/rgb"]);
	assert.deepEqual(of("capx-M4"), ["act/code", "obs/vqa"]);
	assert.deepEqual(implied({ error: "no such preset" }), []);
});

const base = (): PaperDeclaration => ({
	id: "toy",
	paper: { name: "Toy", arxiv: null, repo: "a/b", sha: "0000000", license: "MIT" },
	taxonomy: { role: "actor", cell: "O1/A1" },
	mode: "native",
	compose: {
		env: ["env/libero"],
		obs: ["obs/rgb"],
		act: ["act/units"],
		exec: [],
		loop: [],
		mem: [],
		infra: [],
		evo: [],
	},
	settings: [{ preset: "showharness" }],
	reproduce: [],
});
const problems = (edit: (p: PaperDeclaration) => void, reg: Module[] = registry, files = ["toy.json"]) => {
	const p = base();
	edit(p);
	return checkPapers([p], reg, files);
};

test("a declaration that holds has no problem", () => {
	assert.deepEqual(
		problems(() => {}),
		[],
	);
	// An implementation after the colon names the same module.
	assert.deepEqual(
		problems((p) => p.compose.obs.push("obs/segmenter:sam3")),
		[],
	);
	// Frames with depth are frames.
	assert.deepEqual(
		problems((p) => {
			p.compose.obs = ["obs/rgbd"];
		}),
		[],
	);
});

test("a module that is not in the registry, or is listed under another class, is named", () => {
	assert.deepEqual(
		problems((p) => p.compose.obs.push("obs/telepathy")),
		["papers/toy.json: obs/telepathy is not in the module registry"],
	);
	assert.deepEqual(
		problems((p) => p.compose.exec.push("obs/segmenter")),
		["papers/toy.json: obs/segmenter is listed under exec"],
	);
	assert.deepEqual(
		problems((p) => p.compose.evo.push({ module: "evo/memory", gate: "vibes" as "none" })),
		[
			"papers/toy.json: evo/memory has the gate vibes; the gates are none, train_success, held_out, parent_vs_candidate, human",
		],
	);
});

test("a setting must be a preset, and what it runs must be declared and present", () => {
	assert.match(
		problems((p) => {
			p.settings = [{ preset: "nonesuch" }];
		})[0],
		/^papers\/toy.json: nonesuch is not a preset; the presets are showharness, /,
	);
	assert.deepEqual(
		problems((p) => {
			p.compose.act = [];
		}),
		["papers/toy.json: --preset showharness runs act/units, which compose does not list"],
	);
	assert.deepEqual(
		problems((p) => {
			p.compose.obs = [];
		}),
		["papers/toy.json: --preset showharness runs obs/rgb, which compose does not list"],
	);
	const planned = registry.map((m) => (m.id === "act/units" ? { ...m, state: "planned" as const } : m));
	assert.deepEqual(
		problems(() => {}, planned),
		["papers/toy.json: --preset showharness runs act/units, which the registry marks planned"],
	);
	assert.deepEqual(
		problems((p) => {
			p.settings = [];
		}),
		["papers/toy.json: a native declaration names no setting"],
	);
	assert.deepEqual(
		problems((p) => {
			p.settings = [];
			p.mode = "catalog";
		}),
		[],
	);
	assert.deepEqual(
		problems((p) => {
			p.mode = "copied" as "native";
		}),
		["papers/toy.json: mode copied is not one of native, bridge, catalog"],
	);
});

test("a reported number carries its source, and a level claims only what was measured", () => {
	const r = {
		suite: "libero",
		metric: "success_rate",
		episodes: 50,
		reported: { value: 0.5, source: "paper Table 2" },
		level: "not_run" as const,
		measured: null,
	};
	const withR = (edit: (x: PaperDeclaration["reproduce"][number]) => void) =>
		problems((p) => {
			const x = structuredClone(r) as PaperDeclaration["reproduce"][number];
			edit(x);
			p.reproduce = [x];
		});
	assert.deepEqual(
		withR(() => {}),
		[],
	);
	assert.deepEqual(
		withR((x) => {
			(x.reported as { source: string }).source = " ";
		}),
		["papers/toy.json: reproduce[0]: the reported value has no source"],
	);
	assert.deepEqual(
		withR((x) => {
			x.level = "matched";
		}),
		["papers/toy.json: reproduce[0]: level matched needs measured value"],
	);
	assert.deepEqual(
		withR((x) => {
			x.measured = { value: 0.4, episodes: 50, run: "r1" };
		}),
		["papers/toy.json: reproduce[0]: level not_run takes no measured value"],
	);
	assert.deepEqual(
		withR((x) => {
			x.level = "protocol";
			x.measured = { value: 0.4, episodes: 50, run: "r1" };
		}),
		[],
	);
	assert.deepEqual(
		withR((x) => {
			x.level = "matched";
			x.measured = { value: 0.5, episodes: 50, run: "r1" };
			x.reported = null;
		}),
		["papers/toy.json: reproduce[0]: matched needs a reported value to match"],
	);
	assert.deepEqual(
		withR((x) => {
			x.level = "blocked";
		}),
		["papers/toy.json: reproduce[0]: a reason goes with the level blocked, and with no other"],
	);
	assert.deepEqual(
		withR((x) => {
			x.level = "blocked";
			x.blocked = "the checkpoint is not released";
		}),
		[],
	);
	assert.deepEqual(
		withR((x) => {
			x.blocked = "no reason to give one";
		}),
		["papers/toy.json: reproduce[0]: a reason goes with the level blocked, and with no other"],
	);
	assert.deepEqual(
		withR((x) => {
			x.level = "published" as "matched";
		}).slice(0, 1),
		["papers/toy.json: reproduce[0]: level published is not one of not_run, runnable, protocol, matched, blocked"],
	);
});

test("the papers directory holds declarations only, one per id", () => {
	assert.deepEqual(
		problems(() => {}, registry, ["toy.json", "run.py"]),
		["papers/run.py: only <id>.json declarations belong here"],
	);
	assert.deepEqual(
		problems(() => {}, registry, ["other.json"]),
		["papers/toy.json: the file is not named after its id"],
	);
	assert.deepEqual(checkPapers([base(), base()], registry, ["toy.json"]), ["papers/toy.json: the id is used twice"]);
});

test("a registry entry is <class>/<name>, once", () => {
	const reg: Module[] = [
		...registry,
		{ id: "sensors/rgb", state: "exists", title: "x" },
		{ id: "obs/rgb", state: "exists", title: "x" },
	];
	assert.deepEqual(checkPapers([], reg), [
		"registry: sensors/rgb is not <class>/<name> with a class in env, obs, act, exec, loop, mem, infra, evo",
		"registry: obs/rgb is listed twice",
	]);
});

test("the reverse index and the waiting list follow the declarations", () => {
	const p = base();
	p.compose.obs.push("obs/pose6d:foundationpose");
	const idx = reverseIndex([p], registry);
	assert.deepEqual(idx.get("obs/pose6d"), ["toy"]);
	assert.deepEqual(idx.get("obs/segmenter"), []);
	assert.deepEqual(missing(p, registry), ["obs/pose6d"]);
	assert.deepEqual(missing(base(), registry), []);
});

const facts = (over: Partial<RunFacts> = {}): RunFacts => ({
	robot: "libero",
	units: false,
	vdm: false,
	privileged: false,
	anchored: false,
	xpolicy: false,
	motormind: false,
	verified: false,
	keepImages: 2,
	memory: false,
	planner: "model",
	requires: [],
	tools: [],
	...over,
});

test("a run's modules follow what ran: the surface, the feedback, the capabilities behind its tools", () => {
	assert.deepEqual(runModules(facts()), ["act/tools", "env/libero", "mem/history", "obs/rgb"]);
	// The simulator under a robot's own env module (the gym bridge's Isaac Lab backend) is listed too.
	assert.deepEqual(
		runModules(facts({ robot: "gym_bridge", env: ["env/isaac-lab"] })).filter((m) => m.startsWith("env/")),
		["env/gym-bridge", "env/isaac-lab"],
	);
	// Commands held to declared limits (the gym bridge's --gym-limits) are exec/safety.
	assert.ok(runModules(facts({ robot: "gym_bridge", safety: true })).includes("exec/safety"));
	assert.ok(!runModules(facts({ robot: "gym_bridge" })).includes("exec/safety"));
	// A mode with its own tools replaces the tool surface; --code=both keeps both.
	assert.deepEqual(runModules(facts({ code: "true", keepImages: 0 })), ["act/code", "env/libero", "mem/history"]);
	assert.deepEqual(
		runModules(facts({ code: "both" })).filter((m) => m.startsWith("act/")),
		["act/code", "act/tools"],
	);
	assert.deepEqual(
		runModules(facts({ units: true })).filter((m) => m.startsWith("act/")),
		["act/units"],
	);
	assert.deepEqual(
		runModules(facts({ units: true, code: "both" })).filter((m) => m.startsWith("act/")),
		["act/code", "act/tools", "act/units"],
	);
	assert.deepEqual(
		runModules(facts({ motormind: true })).filter((m) => m.startsWith("act/")),
		[],
	);
	// No frame reaches the planner with --keep-images 0 and no anchor image.
	assert.ok(!runModules(facts({ keepImages: 0 })).includes("obs/rgb"));
	assert.ok(runModules(facts({ keepImages: 0, anchored: true })).includes("obs/rgb"));
	assert.deepEqual(
		runModules(
			facts({ vdm: true, privileged: true, memory: true, verified: true, xpolicy: true, robot: "dual_franka" }),
		),
		[
			"act/tools",
			"env/dual-franka",
			"exec/policy:xpolicylab",
			"loop/verifier",
			"mem/history",
			"mem/lessons",
			"obs/gt_poses",
			"obs/rgb",
			"obs/vqa",
		],
	);
	// The capabilities the exposed manifest entries require, each as its module; an unknown one adds nothing.
	assert.deepEqual(
		runModules(
			facts({ requires: ["sam3", "sam3", "ik", "molmo", "unidepth", "geometry", "grasp", "web", "fingers"] }),
		).filter((m) => m.startsWith("obs/") || m.startsWith("exec/")),
		[
			"exec/ik",
			"obs/back_project",
			"obs/depth:unidepth",
			"obs/grasp",
			"obs/pointing:molmo",
			"obs/rgb",
			"obs/segmenter:sam3",
		],
	);
	// The ik service's planner, by its backend, when the env server planned the robot's moves through it.
	assert.deepEqual(
		runModules(facts({ ikPlanner: "curobo", provides: ["exec/planner"] })).filter((m) => m.startsWith("exec/")),
		["exec/planner:curobo"],
	);
	// A VLA skill among the tools is a language subgoal to a policy; the named model replaces the bare module.
	assert.deepEqual(
		runModules(facts({ tools: ["move_to", "vla_grasp"] })).filter((m) => /subgoal|vla/.test(m)),
		["act/subgoal", "exec/vla"],
	);
	assert.deepEqual(
		runModules(facts({ tools: ["pi0_pick"], requires: ["pi0", "vla"] })).filter((m) => /subgoal|vla/.test(m)),
		["act/subgoal", "exec/vla:pi05"],
	);
	assert.ok(!runModules(facts({ tools: ["move_to"] })).includes("act/subgoal"));
	// The modules the exposed entries provide, as they name them; a named implementation drops the bare module.
	assert.deepEqual(
		runModules(
			facts({ provides: ["obs/back_project", "obs/back_project", "exec/planner:curobo", "obs/success_query"] }),
		).filter((m) => m.startsWith("obs/") || m.startsWith("exec/")),
		["exec/planner:curobo", "obs/back_project", "obs/rgb", "obs/success_query"],
	);
	assert.deepEqual(
		runModules(facts({ provides: ["exec/planner", "exec/planner:curobo"] })).filter((m) => m.startsWith("exec/")),
		["exec/planner:curobo"],
	);
	// What every observation carried is listed with no entry exposed that provides it (nav_sim's scan under
	// --nav-scan at the raw tier), as its implementation; an entry that also provides it lists it once.
	for (const provides of [[], ["obs/lidar:depth_scan"]])
		assert.deepEqual(
			runModules(facts({ robot: "nav_sim", observes: ["obs/lidar:depth_scan"], provides })).filter((m) =>
				m.startsWith("obs/"),
			),
			["obs/lidar:depth_scan", "obs/rgb"],
		);
	assert.ok(!runModules(facts({ robot: "nav_sim" })).some((m) => m.startsWith("obs/lidar")));
	for (const [planner, module] of [
		["finetuned", "loop/finetuned"],
		["flash", "loop/replay"],
		["replay", "loop/replay"],
		["human", "loop/human"],
		["ensemble", "loop/search:ensemble"],
		["score", "loop/search:sample_and_score"],
		["roles", "loop/roles"],
	])
		assert.ok(runModules(facts({ planner })).includes(module), planner);
	assert.deepEqual(
		runModules(facts({ planner: "model" })).filter((m) => m.startsWith("loop/")),
		[],
	);
	assert.deepEqual(
		runModules(facts({ planner: "fallback" })).filter((m) => m.startsWith("loop/")),
		[],
	);
});

test("the modules the robots' manifest entries provide are in the registry, and an entry names them well", () => {
	const robots = readdirSync(new URL("../src/primitives/manifests/", import.meta.url))
		.filter((f) => f.endsWith(".json"))
		.map((f) => loadManifest(f.slice(0, -5)));
	assert.deepEqual(checkProvides(robots, registry), []);
	// Every robot that back-projects a pixel says so; RoboTwin's cuRobo motions are its motion planner.
	const providing = (ref: string) =>
		robots.filter((m) => m.primitives.some((e) => e.provides?.includes(ref))).map((m) => m.robot);
	assert.deepEqual(providing("obs/back_project"), [
		"behavior",
		"dual_franka",
		"franka",
		"genesis",
		"libero",
		"metaworld",
		"robocasa",
		"robodojo",
		"robosuite",
		"robotwin",
		"ur5e",
	]);
	assert.deepEqual(providing("exec/planner:curobo"), ["robotwin"]);
	// The shared SAM 3 detect is the detector of every robot that uses it; the shared Molmo point tools have no
	// capability to require (their module mounts them when services.molmo answers), so they say what they are.
	assert.deepEqual(providing("obs/detector:sam3"), [
		"behavior",
		"genesis",
		"libero",
		"maniskill",
		"metaworld",
		"piper",
		"robocasa",
		"robodojo",
		"robolab",
		"robosuite",
		"robotwin",
		"ur5e",
	]);
	assert.deepEqual(providing("obs/pointing:molmo"), [
		"dual_franka",
		"franka",
		"genesis",
		"libero",
		"maniskill",
		"metaworld",
		"piper",
		"robocasa",
		"robodojo",
		"robolab",
		"robosuite",
		"robotwin",
		"ur5e",
	]);
	// Every tool the pointing module mounts says so (LIBERO has both point and molmo_point).
	for (const m of robots)
		for (const e of m.primitives.filter((e) => e.module === "pointing"))
			assert.deepEqual(e.provides, ["obs/pointing:molmo"], `${m.robot} ${e.name}`);
	assert.deepEqual(
		checkProvides(
			[
				{
					robot: "toy",
					primitives: [{ name: "fly", provides: ["exec/wings", "obs/back_project", "obs/pose6d:foundationpose"] }],
				},
			],
			registry,
		),
		[
			"toy.json fly: provides exec/wings, which is not in the module registry",
			"toy.json fly: provides obs/pose6d:foundationpose, which the registry marks planned",
		],
	);
	const entry = (provides: unknown) =>
		({
			name: "x",
			side: "env",
			method: "env.x",
			tier: "low",
			doc: { code: "x" },
			provides,
		}) as unknown as ManifestEntry;
	checkEntry(entry(["obs/back_project", "exec/planner:curobo"]), "e");
	for (const bad of ["obs/back_project", ["back_project"], ["obs/back_project:"], ["Obs/x"], ["obs/x\n"], [1]])
		assert.throws(() => checkEntry(entry(bad), "e"), /provides must be a list of module references/, String(bad));
});

test("every module a run can record is in the registry, and the cell is the highest tier and level", () => {
	const ids = new Set(registry.map((m) => m.id));
	const all = runModules(
		facts({
			code: "both",
			units: true,
			vdm: true,
			privileged: true,
			xpolicy: true,
			memory: true,
			verified: true,
			requires: Object.keys(CAPABILITY_MODULES),
			tools: ["pi0_pick"],
			planner: "ensemble",
		}),
	);
	assert.deepEqual(
		all.filter((m) => !ids.has(m.split(":")[0])),
		[],
	);
	for (const planner of ["finetuned", "flash", "human"])
		assert.deepEqual(
			runModules(facts({ planner })).filter((m) => !ids.has(m.split(":")[0])),
			[],
		);
	assert.deepEqual(cellOf(runModules(facts()), registry), { o: "O1", a: "A2" });
	assert.deepEqual(cellOf(runModules(facts({ units: true, requires: ["sam3"] })), registry), { o: "O2", a: "A1" });
	assert.deepEqual(cellOf(runModules(facts({ code: "true", privileged: true })), registry), { o: "O3", a: "A3" });
	assert.deepEqual(cellOf(runModules(facts({ code: "both" })), registry), { o: "O1", a: "A3" });
	// A success query the program may call is privileged: RoboCasa's code runs that expose check_success are O3.
	assert.deepEqual(cellOf(runModules(facts({ code: "true", provides: ["obs/success_query"] })), registry), {
		o: "O3",
		a: "A3",
	});
	assert.deepEqual(cellOf(runModules(facts({ provides: ["obs/back_project"] })), registry), { o: "O2", a: "A2" });
	assert.deepEqual(cellOf(runModules(facts({ motormind: true, keepImages: 0 })), registry), { o: null, a: null });
	assert.deepEqual(cellOf(["obs/telepathy", "act/units"], registry), { o: null, a: "A1" });
});
