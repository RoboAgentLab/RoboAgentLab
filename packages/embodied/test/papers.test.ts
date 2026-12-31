import assert from "node:assert/strict";
import { existsSync, readdirSync, readFileSync } from "node:fs";
import { test } from "node:test";
import { fileURLToPath } from "node:url";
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
	SETTING_FLAGS,
} from "../src/infra/modules/index.ts";
import { CAPABILITY_MODULES, cellOf, type RunFacts, runModules } from "../src/infra/modules/run.ts";
import { PAPERS } from "../src/infra/setup/axes.ts";
import { choose, PRESET_NAMES, PRESETS } from "../src/infra/tiers.ts";
import { DEFAULT_PLUGINS, POINT_PROVIDES } from "../src/modes/units/vocabulary.ts";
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

test("a setting's flags go on top of its preset, and the modules they add are declared and present", () => {
	// On LIBERO, the toy's env, point adds the marks and the back-projection that turns each into a world xyz.
	const point = {
		preset: "showharness",
		flags: { "units-plugins": "plan,point" },
		modules: ["obs/back_project", "obs/keypoints:vlm"],
	};
	const given = "--preset showharness --units-plugins=plan,point";
	const withPoint = (edit: (p: PaperDeclaration) => void = () => {}, reg = registry) =>
		problems((p) => {
			p.compose.obs.push("obs/keypoints", "obs/back_project");
			p.settings.push(structuredClone(point));
			edit(p);
		}, reg);
	assert.deepEqual(withPoint(), []);
	assert.deepEqual(
		withPoint((p) => {
			p.compose.obs = ["obs/rgb", "obs/back_project"];
		}),
		[`papers/toy.json: ${given} runs obs/keypoints:vlm, which compose does not list`],
	);
	// The registry's state goes with the setting: a module a declared run adds is not planned.
	const planned = registry.map((m) => (m.id === "obs/keypoints" ? { ...m, state: "planned" as const } : m));
	assert.deepEqual(withPoint(undefined, planned), [
		`papers/toy.json: ${given} runs obs/keypoints:vlm, which the registry marks planned`,
	]);
	assert.deepEqual(
		withPoint((p) => {
			p.settings[1].modules = ["obs/telepathy:vlm"];
		}),
		[
			`papers/toy.json: ${given} runs obs/telepathy:vlm, which is not in the module registry`,
			`papers/toy.json: ${given} adds obs/back_project, obs/keypoints:vlm to what the preset records, but the setting lists obs/telepathy:vlm`,
		],
	);
	// A flag the preset settles is not one to give on top of it: the message is the robot's own at start.
	assert.deepEqual(
		withPoint((p) => {
			p.settings[1].flags = { units: "both" };
			p.settings[1].modules = [];
		}),
		["papers/toy.json: --preset showharness sets --units=true, but --units=both was given"],
	);
	assert.deepEqual(
		withPoint((p) => {
			p.settings[1].flags = { code: "true" };
			p.settings[1].modules = [];
		}),
		["papers/toy.json: --preset showharness leaves --code at its default, but --code=true was given"],
	);
	// Modules come from flags: a bare preset's are the ones its expansion settles.
	assert.deepEqual(
		withPoint((p) => {
			delete p.settings[1].flags;
		}),
		["papers/toy.json: --preset showharness names modules without the flags that add them"],
	);
	assert.deepEqual(
		withPoint((p) => {
			p.settings[1].flags = {};
			p.settings[1].modules = [];
		}),
		["papers/toy.json: --preset showharness is listed with an empty flags"],
	);
});

test("a setting's modules are the ones its flags add, derived by the check, and a flag without a rule is refused", () => {
	const at = "papers/toy.json: ";
	const both = ["obs/back_project", "obs/keypoints:vlm"];
	const setting = (
		flags: Record<string, string>,
		modules?: string[],
		edit: (p: PaperDeclaration) => void = () => {},
	) =>
		problems((p) => {
			p.compose.obs.push("obs/keypoints", "obs/back_project");
			p.settings.push({ preset: "showharness", flags, ...(modules ? { modules } : {}) });
			edit(p);
		});
	const noRule = (name: string) =>
		`${at}--preset showharness is listed with --${name}, a flag the check cannot derive modules for; the flags a setting may give are --units-plugins`;
	const differs = (given: string, adds: string, listed: string) =>
		`${at}--preset showharness ${given} adds ${adds} to what the preset records, but the setting lists ${listed}`;
	assert.deepEqual(SETTING_FLAGS, ["units-plugins"]);
	// A misspelt flag is no flag of the platform, and the check has no way to tell it from one: both are refused.
	assert.deepEqual(setting({ "unit-plugin": "plan,point" }, both), [noRule("unit-plugin")]);
	// A real flag the check has no rule for: nothing says it adds the module listed with it.
	assert.deepEqual(setting({ "max-turns": "5" }, ["obs/keypoints:vlm"]), [noRule("max-turns")]);
	assert.deepEqual(setting({ "max-turns": "5" }), [noRule("max-turns")]);
	// Plugins without point add nothing, so a module listed with them is one the run does not record.
	assert.deepEqual(setting({ "units-plugins": "plan" }, ["obs/keypoints:vlm"]), [
		differs("--units-plugins=plan", "no module", "obs/keypoints:vlm"),
	]);
	assert.deepEqual(setting({ "units-plugins": "plan" }), []);
	assert.deepEqual(setting({ "units-plugins": "plan" }, []), []);
	// Point without the modules it adds, or with only one of them: the list is short.
	assert.deepEqual(setting({ "units-plugins": "plan,point" }), [
		differs("--units-plugins=plan,point", both.join(", "), "none"),
	]);
	assert.deepEqual(setting({ "units-plugins": "plan,point" }, ["obs/keypoints:vlm"]), [
		differs("--units-plugins=plan,point", both.join(", "), "obs/keypoints:vlm"),
	]);
	// The implementation is part of what is compared: the run records obs/keypoints:vlm, not a bare obs/keypoints.
	assert.deepEqual(setting({ "units-plugins": "point" }, ["obs/back_project", "obs/keypoints"]), [
		differs("--units-plugins=point", both.join(", "), "obs/back_project, obs/keypoints"),
	]);
	// A module more than the flags add is refused like one less.
	assert.deepEqual(setting({ "units-plugins": "point" }, [...both, "obs/rgb"]), [
		differs("--units-plugins=point", both.join(", "), `${both.join(", ")}, obs/rgb`),
	]);
	assert.deepEqual(setting({ "units-plugins": " plan , point " }, both), []);
	// A name that is no units plugin would be a run the units mode does not have.
	assert.match(
		setting({ "units-plugins": "plan,pointt" }, both)[0],
		/^papers\/toy\.json: --preset showharness is listed with --units-plugins=plan,pointt: pointt is not among the units plugins \(/,
	);
	assert.match(setting({ "units-plugins": "" })[0], /an empty list is not among the units plugins/);
	// Point runs only on a robot with a point spec: a paper that runs on none of them records no keypoints.
	const elsewhere = (p: PaperDeclaration) => {
		p.compose.env = ["env/franka"];
	};
	assert.deepEqual(setting({ "units-plugins": "plan,point" }, both, elsewhere), [
		differs("--units-plugins=plan,point", "no module", both.join(", ")),
	]);
	assert.deepEqual(setting({ "units-plugins": "plan,point" }, undefined, elsewhere), []);
	// Only units mode reads the flag: a preset that does not run it has no plugins to name.
	assert.deepEqual(
		problems((p) => {
			p.compose.act = ["act/code"];
			p.settings = [{ preset: "capx-M2", flags: { "units-plugins": "plan,point" }, modules: [] }];
		}),
		[`${at}--preset capx-M2 does not run units mode, which alone reads --units-plugins`],
	);
	// A preset that keeps the robot's own tools already records what they provide: nothing derives point's share there.
	assert.deepEqual(
		problems((p) => {
			p.settings = [{ preset: "humanclaw", flags: { "units-plugins": "point" }, modules: both }];
		}).filter((m) => m.includes("beside the units")),
		[
			`${at}--preset humanclaw runs the robot's own tools beside the units, so the check cannot derive what --units-plugins adds; a setting may give it to a preset that runs the units alone`,
		],
	);
	// A plugin that starts only with a flag a setting cannot give names a run the robot refuses.
	assert.deepEqual(setting({ "units-plugins": "point,action_ablation" }, both), [
		`${at}--preset showharness is listed with --units-plugins=point,action_ablation: action_ablation needs --units-ablation, which a setting cannot give`,
	]);
	// One refused flag is reported once, beside a flag that holds.
	assert.deepEqual(setting({ "units-plugins": "plan,point", "keep-images": "0" }, both), [
		`${at}--preset showharness feeds the camera frames back, but --keep-images=0 was given`,
	]);
});

test("the robots with a units point spec are the ones the declarations' check derives point from", () => {
	// flagAdds reads POINT_PROVIDES in place of the robots' specs, so the two must name the same robots: a robot
	// that gains a point spec without a row here would record modules the check does not know of.
	const root = fileURLToPath(new URL("../src/robots/", import.meta.url));
	const withSpec = readdirSync(root).filter((robot) => {
		const file = `${root}${robot}/index.ts`;
		// A units point spec opens with its cameras (UnitsSpec.point); the grasp advisor's point block has one camera.
		return existsSync(file) && /^\t+point: \{\n\t+cameras: /m.test(readFileSync(file, "utf8"));
	});
	assert.deepEqual(withSpec, Object.keys(POINT_PROVIDES));
	for (const robot of withSpec)
		assert.match(
			readFileSync(`${root}${robot}/index.ts`, "utf8"),
			new RegExp(`^\\t+provides: POINT_PROVIDES\\.${robot},$`, "m"),
		);
	assert.deepEqual(
		checkProvides(
			[
				{
					robot: "units point",
					primitives: Object.entries(POINT_PROVIDES).map(([name, provides]) => ({
						name,
						provides: [...provides],
					})),
				},
			],
			registry,
		),
		[],
	);
});

test("Show-Harness's point-on run is a setting beside its preset, and names what such a run records", () => {
	const show = papers.find((p) => p.id === "showharness") as PaperDeclaration;
	// The preset is the released config, whose point plugin is off; point is on only in the second setting.
	assert.deepEqual(show.settings, [
		{ preset: "showharness" },
		{
			preset: "showharness",
			flags: { "units-plugins": [...DEFAULT_PLUGINS, "point"].join(",") },
			modules: ["obs/back_project", "obs/keypoints:vlm"],
		},
	]);
	assert.ok(!DEFAULT_PLUGINS.includes("point"));
	assert.equal(registry.find((m) => m.id === "obs/keypoints")?.state, "partial");
	for (const id of ["obs/keypoints", "obs/back_project", "env/libero"])
		assert.ok(Object.values(show.compose).flat().includes(id), id);
	assert.deepEqual(missing(show, registry), []);
	// What the setting says it adds is what a LIBERO run with those plugins records beyond the preset's own run:
	// the facts are the ones ../src/robot.ts builds, the point spec's provides counted while point is a units tool.
	const run = (plugins: readonly string[]) =>
		runModules(
			facts({
				robot: "libero",
				units: true,
				unitsPlugins: plugins,
				provides: plugins.includes("point") ? [...POINT_PROVIDES.libero] : [],
			}),
		);
	const on = run((show.settings[1].flags as Record<string, string>)["units-plugins"].split(","));
	assert.deepEqual(
		on.filter((m) => !run(DEFAULT_PLUGINS).includes(m)),
		show.settings[1].modules,
	);
	assert.deepEqual(POINT_PROVIDES.libero, ["obs/back_project"]);
});

test("the keypoints module is the planner's marks, with or without the side check", () => {
	// --units-point-verify 0 makes no side call, and the run still records obs/keypoints:vlm: neither the title nor
	// the documentation may define the module by a check that is optional.
	const title = registry.find((m) => m.id === "obs/keypoints")?.title ?? "";
	assert.match(title, /planner's marks/);
	assert.match(title, /check optional/);
	assert.doesNotMatch(title, /marks, checked by/);
	const docs = readFileSync(new URL("../docs/modules-and-papers.md", import.meta.url), "utf8").replace(/\s+/g, " ");
	assert.doesNotMatch(docs, /and a side vision call checks each mark/);
	assert.match(docs, /The side check is optional \(`--units-point-verify` rounds, 0 for none\)/);
	// The rounds are no fact the module list reads.
	const obs = (unitsPlugins: string[]) =>
		runModules(facts({ units: true, unitsPlugins })).filter((m) => m.startsWith("obs/keypoints"));
	assert.deepEqual(obs(["point"]), ["obs/keypoints:vlm"]);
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

test("what a declaration says of act/controller is what the registry says of it", () => {
	// A sentence that says a module (named in brackets) is not on the platform holds only while the registry marks
	// that module planned: a provider that lands must take the sentence with it.
	const state = new Map(registry.map((m) => [m.id, m.state]));
	for (const p of papers)
		for (const said of p.taxonomy.also ?? []) {
			const absent = /\(([a-z]+\/[\w-]+)\),? is not on the platform/.exec(said);
			if (absent) assert.equal(state.get(absent[1]), "planned", `${p.id}: ${said}`);
		}
	// Coding Agents for TAMP composes the module, and says which half of its method the platform has.
	const tamp = papers.find((p) => p.id === "coding-agents-for-tamp");
	assert.ok(tamp?.compose.act.includes("act/controller"));
	const said = (tamp?.taxonomy.also ?? []).filter((s) => s.includes("act/controller"));
	assert.equal(state.get("act/controller"), "partial");
	assert.deepEqual(said, [
		"the method itself is a program a model writes that acts at every step (act/controller): the platform rides such a program when an operator gives it one (the controller job, in the sandbox); a controller a model writes inside an agent loop, and the sandboxed authoring of one, are not on the platform",
	]);
	// The registry's own title names the same split: what rides, and the session's own tool that does not yet.
	const title = registry.find((m) => m.id === "act/controller")?.title ?? "";
	assert.match(title, /ridden on a gymnasium environment by the controller job, in the sandbox/);
	assert.match(title, /a tool for the planner's own session, .* not yet/);
});

test("exec/drone is partial with its provider, and Jev Drone's declaration claims no run", () => {
	const drone = registry.find((m) => m.id === "exec/drone");
	assert.equal(drone?.state, "partial");
	// The title names what flies and what has not yet.
	assert.match(drone?.title ?? "", /behind a gym bridge adapter: one guidance command held for a commit window/);
	assert.match(drone?.title ?? "", /its course flown over the clone's own classes; PX4 and real drones not yet/);
	const jev = papers.find((p) => p.id === "jev-drone");
	assert.ok(jev?.compose.exec.includes("exec/drone"));
	assert.deepEqual([jev?.mode, jev?.settings, jev?.reproduce], ["catalog", [], []]);
	assert.equal(jev?.paper.sha, "974b4737");
	assert.ok((jev?.taxonomy.also ?? []).some((s) => /^not here: the repository's own planner/.test(s)));
});

test("DexSkydive's declaration runs the hand's own policy and claims no run", () => {
	const dex = papers.find((p) => p.id === "dexskydive");
	assert.ok(dex?.compose.exec.includes("exec/policy"));
	assert.deepEqual([dex?.mode, dex?.settings, dex?.reproduce], ["catalog", [], []]);
	assert.equal(dex?.paper.sha, "23471082");
	assert.ok((dex?.taxonomy.also ?? []).some((s) => /^not here: the web page and the agent's clicks/.test(s)));
});

test("mem/preferences is partial with its provider, and TidyBot's declaration claims no run", () => {
	const prefs = registry.find((m) => m.id === "mem/preferences");
	assert.equal(prefs?.state, "partial");
	// The title names what is here and what is not yet.
	assert.match(prefs?.title ?? "", /one file per user in a preference store, read into the prompt with --preferences/);
	assert.match(prefs?.title ?? "", /appended by remember_preference under --preferences-write/);
	assert.match(
		prefs?.title ?? "",
		/preferences-learn\.mjs has a model summarise example placements into one entry; access control not yet/,
	);
	const tidy = papers.find((p) => p.id === "tidybot");
	assert.ok(tidy?.compose.mem.includes("mem/preferences"));
	assert.deepEqual([tidy?.paper.repo, tidy?.paper.sha, tidy?.paper.license], ["jimmyyhwu/tidybot", "c060278d", "MIT"]);
	// A catalog entry: no preset is claimed to run it, and no number is declared, since its benchmark is no suite here
	// and its reported numbers used a model that is retired.
	assert.deepEqual([tidy?.mode, tidy?.settings, tidy?.reproduce], ["catalog", [], []]);
	const also = tidy?.taxonomy.also ?? [];
	assert.ok(
		also.some(
			(s) => /text-davinci-003, which is retired/.test(s) && /no number is declared for reproduction/.test(s),
		),
	);
	assert.ok(
		also.some((s) =>
			/^covered here: .*\(mem\/preferences\).*preferences-bench\.mjs.*tested on recorded replies/.test(s),
		),
	);
	assert.ok(
		also.some((s) => /^not covered here: a run of the benchmark with a model or on TidyBot's 96 scenarios/.test(s)),
	);
	// No declaration still says the module is not on the platform.
	for (const p of papers)
		for (const said of p.taxonomy.also ?? [])
			assert.doesNotMatch(said, /\(mem\/preferences\),? is not on the platform/, p.id);
});

test("infra/real2sim says of every catalogued work of its kind what it takes from it, and the document's table says the same", () => {
	const m = registry.find((x) => x.id === "infra/real2sim");
	const taken = Object.values(m?.merges ?? {}).flat();
	const apart = Object.values(m?.apart ?? {}).flat();
	assert.equal(new Set([...taken, ...apart]).size, 44);
	assert.equal(apart.length, new Set(apart).size);
	assert.deepEqual(
		apart.filter((w) => taken.includes(w)),
		[],
	);
	const doc = readFileSync(fileURLToPath(new URL("../docs/modules-and-papers.md", import.meta.url)), "utf8");
	const section = doc.slice(
		doc.indexOf("`infra/real2sim` (the services' `scenes/real2sim/`)"),
		doc.indexOf("`infra/curriculum` (`src/infra/curriculum.ts`)"),
	);
	const rows = [...section.matchAll(/^\| `(\w+)` \| .* \| ?(.*?) ?\|$/gm)].map(([, stage, works]) => [
		stage,
		works ? works.split(", ") : [],
	]);
	assert.deepEqual(Object.fromEntries(rows.filter(([, works]) => works.length)), m?.merges);
	for (const w of apart) assert.ok(section.includes(w), w);
	// The stages are the job's.
	const job = readFileSync(
		fileURLToPath(new URL("../../../services/pi_embodied_services/scenes/real2sim/cli.py", import.meta.url)),
		"utf8",
	);
	const names = [...job.matchAll(/^(?:ROUND|AFTER) = \((.*)\)$/gm)].flatMap(([, l]) =>
		[...l.matchAll(/"(\w+)"/g)].map((x) => x[1]),
	);
	assert.deepEqual(
		rows.map(([stage]) => stage),
		names,
	);
});

test("infra/gen_scene is partial with its provider; Text2MuJoCo claims no run, and no sentence still calls a present module planned", () => {
	const state = new Map(registry.map((m) => [m.id, m.state]));
	// The title names what makes a scene, and what does not yet.
	const title = registry.find((m) => m.id === "infra/gen_scene")?.title ?? "";
	assert.equal(state.get("infra/gen_scene"), "partial");
	assert.match(title, /a JSON spec of primitive bodies, validated, compiled to MJCF and audited in MuJoCo/);
	assert.match(
		title,
		/holding the articulated assets of infra\/gen_asset where a spec places them; .* materials with textures and a floor plan of rooms .* a model's proposals not yet run, reading USD or SDF not yet/,
	);
	const p = papers.find((x) => x.id === "text2mujoco") as PaperDeclaration;
	assert.ok(p, "text2mujoco is declared");
	assert.deepEqual([p.paper.repo, p.paper.license, p.paper.arxiv], ["ShawnJoeng/Text2Mujoco", "MIT", null]);
	// A catalog entry: no preset runs it, and its showcases are no suite here, so no number and no level is claimed.
	assert.deepEqual([p.mode, p.settings, p.reproduce], ["catalog", [], []]);
	assert.ok(p.compose.infra.includes("infra/gen_scene"));
	assert.deepEqual(missing(p, registry), []);
	const said = (start: string) => (p.taxonomy.also ?? []).find((s) => s.startsWith(start)) ?? "";
	assert.match(said("covered here:"), /\(infra\/gen_scene\), written natively with none of the repository's code/);
	assert.match(said("differs here:"), /a compiler writes every element of the model/);
	for (const gap of [/joints, actuators and weld constraints/, /meshes/, /interaction points/, /five of its eight audit checks/])
		assert.match(said("not covered here:"), gap); // biome-ignore format: one list
	assert.match(said("not covered here:"), /a scene proposed by a model has not been run here/);
	// A sentence (a note, or the reason a number is blocked) that calls modules planned holds only while the registry
	// does: a provider that lands takes the sentence with it. StageCraft's said so of infra/gen_scene and infra/real2sim.
	const sentences = papers.flatMap((x) => [
		...(x.taxonomy.also ?? []).map((s) => [x.id, s] as const),
		...x.reproduce.flatMap((r) => (r.blocked ? [[x.id, r.blocked] as const] : [])),
	]);
	const named = (sentence: string) =>
		[...sentence.matchAll(/((?:[a-z]+\/[\w-]+)(?:(?:, | and )[a-z]+\/[\w-]+)*) (?:is|are) planned/g)].flatMap((m) =>
			m[1].split(/, | and /),
		);
	assert.deepEqual(named("obs/a, obs/b and exec/c are planned"), ["obs/a", "obs/b", "exec/c"]);
	for (const [id, sentence] of sentences)
		for (const ref of named(sentence)) assert.equal(state.get(ref), "planned", `${id}: ${sentence}`);
});

test("infra/real2sim is partial with its provider; SIMPACT claims no run, and StageCraft waits for a sandbox and no module", () => {
	const state = new Map(registry.map((m) => [m.id, m.state]));
	// The title names what makes the scene, and what does not yet.
	const title = registry.find((m) => m.id === "infra/real2sim")?.title ?? "";
	assert.equal(state.get("infra/real2sim"), "partial");
	assert.match(title, /posed pictures .* become a MuJoCo scene of meshes/);
	assert.match(title, /outline by SAM 3, its shape by SAM 3D Objects, .* fitted at once to every picture/);
	assert.match(title, /colliders are convex pieces of the mesh with a measured gate/);
	assert.match(title, /driving the recorded grippers through it, with a rule .* and by friction alone/);
	for (const gap of [/cloth, liquids/, /depth estimated from RGB/, /mass and friction measured/, /a simulator other than MuJoCo not yet/])
		assert.match(title, gap); // biome-ignore format: one list
	const p = papers.find((x) => x.id === "simpact") as PaperDeclaration;
	assert.ok(p, "simpact is declared");
	assert.deepEqual([p.paper.repo, p.paper.sha, p.paper.license, p.paper.arxiv], ["ShaoxiongYao/simpact", "692aab2b", "Apache-2.0", "2512.05955"]); // biome-ignore format: one line
	assert.deepEqual([p.taxonomy.role, p.taxonomy.cell], ["actor", "O3/A2"]);
	// A catalog entry: its tasks run on a robot nobody drives here, so no number and no level is claimed.
	assert.deepEqual([p.mode, p.settings, p.reproduce], ["catalog", [], []]);
	assert.ok(p.compose.infra.includes("infra/real2sim"));
	assert.deepEqual(missing(p, registry), []);
	const said = (start: string) => (p.taxonomy.also ?? []).find((s) => s.startsWith(start)) ?? "";
	assert.match(said("covered here:"), /\(infra\/real2sim\), written natively with none of the repository's code/);
	assert.match(said("differs here:"), /one fit over all pictures, .* in place of a pose estimator/);
	for (const gap of [/a rope/, /dough/, /plans a vision-language model proposes/])
		assert.match(said("not covered here:"), gap); // biome-ignore format: one list
	assert.match(
		said("near it:"),
		/--code-rehearse \(loop\/search\) .* in the episode's own simulator, .* not in a scene rebuilt/,
	);
	const stagecraft = papers.find((x) => x.id === "stagecraft") as PaperDeclaration;
	assert.match(stagecraft.reproduce[0].blocked ?? "", /infra\/real2sim makes MuJoCo scenes .* no Isaac scene/);
	assert.deepEqual(missing(stagecraft, registry), []);
	for (const x of papers)
		for (const s of [...(x.taxonomy.also ?? []), ...x.reproduce.flatMap((r) => (r.blocked ? [r.blocked] : []))]) {
			assert.doesNotMatch(s, /\(infra\/real2sim\),? (is|are) not on the platform/, x.id);
			assert.doesNotMatch(s, /infra\/real2sim[^.;]* (is|are) planned/, x.id);
		}
});

test("loop/monitor is partial with its provider: a run lists it with the flag, and MotorMind's preset leaves it off and says so", () => {
	const monitor = registry.find((m) => m.id === "loop/monitor");
	assert.equal(monitor?.state, "partial");
	// The title names where it runs and what it judges, and what it does not yet.
	assert.match(monitor?.title ?? "", /a MotorMind attempt between two segments under --mm-monitor, a policy skill/);
	assert.match(monitor?.title ?? "", /a program, the scripted motions and a runtime's own signals, not yet/);
	assert.ok(runModules(facts({ motormind: true, monitor: true })).includes("loop/monitor"));
	assert.ok(!runModules(facts({ motormind: true })).includes("loop/monitor"));
	// The original runs its monitor and the declared setting does not: the declaration has to say it.
	const p = papers.find((x) => x.id === "motormind");
	assert.ok(p?.compose.loop.includes("loop/monitor"));
	assert.deepEqual(p?.settings, [{ preset: "motormind" }]);
	assert.ok(!("mm-monitor" in PRESETS.motormind.flags));
	assert.ok(
		(p?.taxonomy.also ?? []).some((s) => /the preset leaves it off \(--mm-monitor turns loop\/monitor on\)/.test(s)),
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

/** The registry as it would be with one module still planned. */
const unbuilt = (id: string) => registry.map((m) => (m.id === id ? { ...m, state: "planned" as const } : m));

test("the reverse index and the waiting list follow the declarations", () => {
	const p = base();
	p.compose.obs.push("obs/pose6d:foundationpose");
	const idx = reverseIndex([p], registry);
	assert.deepEqual(idx.get("obs/pose6d"), ["toy"]);
	assert.deepEqual(idx.get("obs/segmenter"), []);
	assert.deepEqual(missing(p, unbuilt("obs/pose6d")), ["obs/pose6d"]);
	assert.deepEqual(missing(p, registry), []);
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
	// The units' point plugin is a keypoint proposer when it ran: in the result's units_plugins, which leaves out a
	// point --units-plugins named on a robot that has no point spec. No pointing model stands behind it.
	const units = (unitsPlugins?: string[]) =>
		runModules(facts({ units: true, unitsPlugins })).filter((m) => m.startsWith("obs/"));
	assert.deepEqual(units(["proprioception", "plan", "point"]), ["obs/keypoints:vlm", "obs/rgb"]);
	assert.deepEqual(units(["proprioception", "plan"]), ["obs/rgb"]);
	assert.deepEqual(units([]), ["obs/rgb"]);
	assert.deepEqual(units(), ["obs/rgb"]);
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
		runModules(facts({ planner: "roles", hierarchy: true })).filter((m) => m.startsWith("loop/")),
		["loop/hierarchy", "loop/roles"],
	);
	assert.deepEqual(
		runModules(facts({ planner: "model" })).filter((m) => m.startsWith("loop/")),
		[],
	);
	assert.deepEqual(
		runModules(facts({ planner: "fallback" })).filter((m) => m.startsWith("loop/")),
		[],
	);
});

test("the touch declarations claim what --touch gives and no run; touch_state's entries record the module", () => {
	const tactile = registry.find((m) => m.id === "obs/tactile");
	assert.deepEqual([tactile?.state, tactile?.tier], ["partial", "O1"]);
	assert.deepEqual(reverseIndex(papers, registry).get("obs/tactile"), ["contact-harness", "roboskill"]);
	const paper = (id: string) => papers.find((p) => p.id === id) as PaperDeclaration;
	const also = (p: PaperDeclaration, start: string) =>
		(p.taxonomy.also ?? []).filter((line) => line.startsWith(start)).join(" | ");
	for (const [id, repo, covered, uncovered] of [
		[
			"contact-harness",
			"NTUMARS/Contact-Harness",
			/on robosuite under --touch, the finger pads' contact forces and the wrist's force-torque sensor/,
			[
				/synthesized fingertip tactile feedback/,
				/a tared wrench/,
				/force-guarded motion server/,
				/Wipe under --touch/,
			],
		],
		[
			"roboskill",
			"SII-dannyXSC/RoboSkill",
			/force_ee and torque_ee sensors, which touch_state's wrist reading gives under --touch/,
			[/instance segmentation/, /multi-session gateway/, /reviewed skill packages/],
		],
	] as const) {
		const p = paper(id);
		assert.ok(p, `${id} is declared`);
		assert.equal(p.paper.repo, repo);
		assert.equal(p.paper.license, "MIT", "a licence-less repository is not declared");
		// A catalog entry: no preset or flags of this package is claimed to run the paper's setting.
		assert.deepEqual([p.mode, p.settings], ["catalog", []], id);
		assert.ok(p.compose.obs.includes("obs/tactile"), `${id} composes obs/tactile`);
		assert.deepEqual(missing(p, registry), [], `${id}: no declared module is still planned`);
		// What is covered names the implementation, and what is not is said, item by item.
		assert.match(also(p, "covered here:"), covered);
		assert.match(also(p, "covered here:"), /obs\/tactile:mujoco_contact/);
		for (const gap of uncovered) assert.match(also(p, "not covered here:"), gap, id);
	}
	// No number is claimed: Contact Harness lists none, RoboSkill's reported one was not run here.
	assert.deepEqual(paper("contact-harness").reproduce, []);
	assert.deepEqual(
		paper("roboskill").reproduce.map((r) => [r.suite, r.level, r.measured, r.reported?.value]),
		[["libero", "not_run", null, 0.975]],
	);

	// The module the declarations compose is the one touch_state's entries provide on both robots: a run that exposes
	// the entry records it, the privileged twin the simulator's knowledge too, and neither runs without `tactile`.
	for (const robot of ["libero", "robosuite"]) {
		const entries = loadManifest(robot).primitives.filter((e) => e.name === "touch_state");
		assert.deepEqual(
			entries.map((e) => [e.method, e.tier, e.requires, e.result]),
			[
				["env.touch_state", "low", ["tactile"], "read"],
				["env.touch_state_privileged", "privileged", ["tactile"], "read"],
			],
			robot,
		);
		const recorded = (e: ManifestEntry) =>
			runModules(facts({ robot, tools: ["touch_state"], requires: e.requires, provides: e.provides })).filter(
				(m) => m.startsWith("obs/tactile") || m === "obs/sim_state",
			);
		assert.deepEqual(recorded(entries[0]), ["obs/tactile:mujoco_contact"], robot);
		assert.deepEqual(recorded(entries[1]), ["obs/sim_state", "obs/tactile:mujoco_contact"], robot);
	}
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
		"maniskill",
		"metaworld",
		"nav_sim",
		"robocasa",
		"robodojo",
		"robolab",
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
			unbuilt("obs/pose6d"),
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
			unitsPlugins: ["point"],
			vdm: true,
			privileged: true,
			xpolicy: true,
			memory: true,
			verified: true,
			requires: Object.keys(CAPABILITY_MODULES),
			tools: ["pi0_pick"],
			planner: "ensemble",
			listen: "correction",
		}),
	);
	assert.ok(all.includes("obs/audio:asr") && all.includes("loop/human"), String(all));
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
	// Proposed keypoints are derived by a model: a units run with the point plugin is O2.
	assert.deepEqual(cellOf(runModules(facts({ units: true, unitsPlugins: ["point"] })), registry), {
		o: "O2",
		a: "A1",
	});
	assert.deepEqual(cellOf(runModules(facts({ units: true, unitsPlugins: ["plan"] })), registry), { o: "O1", a: "A1" });
	assert.deepEqual(cellOf(runModules(facts({ motormind: true, keepImages: 0 })), registry), { o: null, a: null });
	assert.deepEqual(cellOf(["obs/telepathy", "act/units"], registry), { o: null, a: "A1" });
});

test("loop/search is partial: its title names the rehearsal, where it runs and what is missing; a run that rehearsed lists it", () => {
	const search = registry.find((m) => m.id === "loop/search");
	assert.equal(search?.state, "partial");
	assert.match(
		search?.title ?? "",
		/\(--code-rehearse, on Metaworld, robosuite and LIBERO; episode-level search not yet\)$/,
	);
	const listed = (rehearsed?: boolean) => runModules(facts({ rehearsed })).filter((m) => m.startsWith("loop/search"));
	assert.deepEqual([listed(true), listed(false), listed()], [["loop/search:rehearse"], [], []]);
});

test("obs/voxel_map is partial with its provider; VoxPoser is in the catalog with what of it is here", () => {
	const module = registry.find((m) => m.id === "obs/voxel_map");
	assert.equal(module?.state, "partial");
	assert.match(module?.title ?? "", /^a value map over a voxel grid: value_map in a code-mode program \(--code-value-map\)/);
	for (const gap of [/rotation, velocity and gripper maps/, /a model that writes the maps/, /a map outside code mode/])
		assert.match(module?.title ?? "", gap);
	assert.match(module?.title ?? "", /, not yet\)$/);
	const p = papers.find((x) => x.id === "voxposer") as PaperDeclaration;
	// No setting and no number: its benchmarks are not in its repository, and RLBench is no environment here.
	assert.equal(p.mode, "catalog");
	assert.deepEqual([p.settings, p.reproduce, p.compose.env], [[], [], []]);
	assert.ok(p.compose.obs.includes("obs/voxel_map"));
	const said = (part: RegExp) => (p.taxonomy.also ?? []).find((s) => part.test(s)) ?? "";
	assert.match(said(/^covered here: /), /\(obs\/voxel_map, --code-value-map\)/);
	assert.match(said(/^covered here: /), /written natively with none of the repository's code/);
	for (const gap of [/the language-model programs that write the maps/, /the rotation, velocity and gripper maps/, /random-shooting MPC/, /RLBench, which is no environment here/])
		assert.match(said(/^not covered here: /), gap);
	assert.match(said(/no number is declared for reproduction/), /neither benchmark is in the repository/);
}); // biome-ignore format: long lines

test("evo/skill is partial with its provider: a harness's tool that takes the robot", () => {
	const module = registry.find((m) => m.id === "evo/skill");
	assert.equal(module?.state, "partial");
	assert.match(module?.title ?? "", /a harness folder's tool whose first parameter is `robot`/);
	assert.match(module?.title ?? "", /propose-skill\.mjs has a model write one from the programs of the episodes that succeeded/);
	for (const gap of [/the gate asking for a use of the changed library skill/, /revising whole task programs/, /real robots/])
		assert.match(module?.title ?? "", gap);
	assert.match(module?.title ?? "", / not yet\)$/);
}); // biome-ignore format: long lines

test("mem/skills is partial with its provider: a library of SKILL.md folders", () => {
	const module = registry.find((m) => m.id === "mem/skills");
	assert.equal(module?.state, "partial");
	assert.match(module?.title ?? "", /a library folder read with --skill-library: a SKILL\.md per skill/);
	for (const gap of [/trained policies/, /parameter sets/, /skills mined from sessions/, /real robots/])
		assert.match(module?.title ?? "", gap);
	assert.match(module?.title ?? "", / not yet\)$/);
});

test("evo/tool is partial with its provider; Mibot-RUA says what of its kept tools is here", () => {
	const module = registry.find((m) => m.id === "evo/tool");
	assert.equal(module?.state, "partial");
	assert.match(module?.title ?? "", /a harness folder's tools\/<name>\.py: one Python function each, which a program of code mode calls/);
	assert.match(module?.title ?? "", /kept by the gate on reports whose runs read the folder and called a tool the candidate adds or changes/);
	assert.match(module?.title ?? "", /propose-skill\.mjs --kind tool has a model write one from the programs of the episodes that succeeded/);
	for (const gap of [/a call inside an episode that keeps one \(one that calls primitives or other tools is a skill, evo\/skill's\)/, /real robots/, /runs without code mode/])
		assert.match(module?.title ?? "", gap);
	assert.match(module?.title ?? "", / not yet\)$/);
	const p = papers.find((x) => x.id === "mibot-rua") as PaperDeclaration;
	// Its level is what it was: the declaration gains two sentences and nothing else.
	assert.equal(p.mode, "native");
	assert.deepEqual(p.compose.evo, [{ module: "evo/memory", gate: "train_success" }, { module: "evo/tool", gate: "train_success" }]);
	const said = (part: RegExp) => (p.taxonomy.also ?? []).find((s) => part.test(s)) ?? "";
	assert.match(said(/^covered here: /), /\(evo\/tool\), written natively with none of the repository's code/);
	for (const gap of [/the agent that writes a tool during its development episodes/, /its gate of cited evidence/, /SciPy and OpenCV/])
		assert.match(said(/^not covered here: /), gap);
	// A run with a harness, tools or none, lists no module for it: what retains a tool is the pipeline, not the run.
	assert.deepEqual(missing(p, registry), []);
}); // biome-ignore format: long lines

test("evo/harness is partial with its provider; SERA claims no run, and its declaration says what is not here", () => {
	const module = registry.find((m) => m.id === "evo/harness");
	assert.equal(module?.state, "partial");
	// The title names what retains a harness, and what does not yet.
	assert.match(module?.title ?? "", /a section of the planner's prompt and the platform flags it needs, one folder recorded by digest/); // biome-ignore format: one line
	assert.match(module?.title ?? "", /read by a run with --harness and kept by the gate on reports whose runs read it/);
	assert.match(
		module?.title ?? "",
		/propose-harness\.mjs has a model rewrite the section from failed episodes; proposals of flags, and changes of workflow graphs or of code other than a folder's tools, which are evo\/tool's, not yet/,
	);
	const p = papers.find((x) => x.id === "sera") as PaperDeclaration;
	assert.ok(p, "sera is declared");
	assert.deepEqual(
		[p.paper.repo, p.paper.sha, p.paper.license, p.paper.arxiv],
		["StevenKKXS/SERA", "80fcd8f7", "Apache-2.0", "2610.29560"],
	);
	assert.deepEqual([p.taxonomy.role, p.taxonomy.cell], ["evolver", "Execution Workflows"]);
	// A catalog entry: its benchmark is no env here and the harnesses it kept are not released, so no setting runs it
	// and no number is declared.
	assert.deepEqual([p.mode, p.settings, p.reproduce], ["catalog", [], []]);
	assert.deepEqual(p.compose.env, []);
	assert.deepEqual(p.compose.evo, [{ module: "evo/harness", gate: "parent_vs_candidate" }]);
	assert.deepEqual(missing(p, registry), []);
	const said = (part: RegExp) => (p.taxonomy.also ?? []).find((s) => part.test(s)) ?? "";
	assert.match(said(/RoboMME is no env here/), /51\.38% .* against 44\.38%.*no number is declared for reproduction$/);
	assert.match(said(/^covered here: /), /\(evo\/harness\), written natively with none of the repository's code/);
	assert.match(
		said(/^differs here: /),
		/compares paired episodes and lets none regress.*the gate compares two success rates/,
	);
	for (const gap of [/RoboMME/, /a model reads the failed episodes and rewrites the prompt section, propose-harness\.mjs/, /interventions that are code in the loop/]) // biome-ignore format: one line
		assert.match(said(/^not covered here: /), gap);
	// No declaration says the module is not on the platform, or planned.
	for (const x of papers)
		for (const s of [...(x.taxonomy.also ?? []), ...x.reproduce.flatMap((r) => (r.blocked ? [r.blocked] : []))]) {
			assert.doesNotMatch(s, /\(evo\/harness\),? is not on the platform/, x.id);
			assert.doesNotMatch(s, /evo\/harness[^.;]* (is|are) planned/, x.id);
		}
});

test("evo/morphology is partial with its provider; RoboMorph claims no run, and no sentence still calls the module absent", () => {
	const state = new Map(registry.map((m) => [m.id, m.state]));
	// The title names what retains a body, and what does not yet.
	const title = registry.find((m) => m.id === "evo/morphology")?.title ?? "";
	assert.equal(state.get("evo/morphology"), "partial");
	assert.match(title, /a parametric swimmer body proposed as numbers inside declared bounds, compiled to MJCF/);
	assert.match(
		title,
		/kept by the gate when the trained policy moves it forward far enough, alone or against a parent body/,
	);
	assert.match(title, /a model's proposals not yet run, other body families, real robots, .* not yet/);
	// The archive's title names its second search.
	assert.match(
		registry.find((m) => m.id === "mem/archive")?.title ?? "",
		/of the reward loop and of the morphology search/,
	);
	const p = papers.find((x) => x.id === "robomorph") as PaperDeclaration;
	assert.ok(p, "robomorph is declared");
	assert.deepEqual(
		[p.paper.repo, p.paper.sha, p.paper.license, p.paper.arxiv],
		["kevinxqiu/robomorph", "a0056b19", "MIT", "2407.08626"],
	);
	assert.deepEqual([p.taxonomy.role, p.taxonomy.cell], ["evolver", "Robot Morphology"]);
	// A catalog entry: no preset runs the search (a launcher does), and its terrains are no suite here, so no number
	// and no level is claimed.
	assert.deepEqual([p.mode, p.settings, p.reproduce], ["catalog", [], []]);
	assert.deepEqual(p.compose.evo, [{ module: "evo/morphology", gate: "parent_vs_candidate" }]);
	assert.ok(p.compose.mem.includes("mem/archive") && p.compose.exec.includes("exec/rl_train"));
	assert.deepEqual(missing(p, registry), []);
	const said = (start: string) => (p.taxonomy.also ?? []).find((s) => s.startsWith(start)) ?? "";
	assert.match(said("covered here:"), /\(evo\/morphology\), written natively with none of the repository's code/);
	assert.match(said("differs here:"), /the numbers of one family, a planar swimmer of 3 to 6 links/);
	assert.match(said("differs here:"), /never its structure/);
	for (const gap of [/the grammar and its compiler/, /the four terrains/, /co-design of the controller's structure/])
		assert.match(said("not covered here:"), gap);
	assert.match(said("not covered here:"), /a body proposed by a model has not been run here/);
	// No declaration says the module is not on the platform, or planned.
	for (const x of papers)
		for (const s of [...(x.taxonomy.also ?? []), ...x.reproduce.flatMap((r) => (r.blocked ? [r.blocked] : []))]) {
			assert.doesNotMatch(s, /\(evo\/morphology\),? is not on the platform/, x.id);
			assert.doesNotMatch(s, /evo\/morphology[^.;]* (is|are) planned/, x.id);
		}
});

test("infra/gen_asset is partial with its provider; SimSure and Artisan claim no run, and no sentence still calls the module absent", () => {
	const state = new Map(registry.map((m) => [m.id, m.state]));
	// The title names what makes an asset, and what does not yet.
	const title = registry.find((m) => m.id === "infra/gen_asset")?.title ?? "";
	assert.equal(state.get("infra/gen_asset"), "partial");
	assert.match(
		title,
		/links made of primitive shapes and the hinges and slides between them, validated, compiled to MJCF/,
	);
	assert.match(title, /a named reason per failed test/);
	for (const gap of [/a model's proposals not yet run/, /imported from a URDF, an MJCF or a GLB, OBJ or STL file/, /an index of a folder of assets the operator has, with its licence/, /a real text-to-3D or image-to-3D model not yet run/, /automatic refinement not yet/])
		assert.match(title, gap); // biome-ignore format: one list
	for (const [id, repo, sha, license, arxiv, gaps] of [
		[
			"simsure",
			"sjauhri/simsure",
			"1f256994",
			"MIT",
			"2612.04156",
			[/its refinement ladder/, /the grasp test/, /a vision-language model writes/],
		],
		[
			"artisan",
			"physicalvision/artisan",
			"92b00324",
			"Apache-2.0",
			"2610.13947",
			[/visual realism/, /two or more joints at once/, /stability with the joints open/],
		],
	] as const) {
		// biome-ignore format: a table
		const p = papers.find((x) => x.id === id) as PaperDeclaration;
		assert.ok(p, `${id} is declared`);
		assert.deepEqual([p.paper.repo, p.paper.sha, p.paper.license, p.paper.arxiv], [repo, sha, license, arxiv]);
		assert.deepEqual([p.taxonomy.role, p.taxonomy.cell], ["infrastructure", "Environment Generation"]);
		// A catalog entry: a launcher makes the assets and no preset runs, so no number and no level is claimed.
		assert.deepEqual([p.mode, p.settings, p.reproduce], ["catalog", [], []]);
		assert.ok(p.compose.infra.includes("infra/gen_asset"));
		assert.deepEqual(missing(p, registry), []);
		const said = (start: string) => (p.taxonomy.also ?? []).find((s) => s.startsWith(start)) ?? "";
		assert.match(said("covered here:"), /\(infra\/gen_asset\), written natively with none of the repository's code/);
		assert.match(
			said("differs here:"),
			/a proposer writes a spec of primitive shapes|the proposer writes a JSON spec/,
		);
		for (const gap of [/meshes/, ...gaps]) assert.match(said("not covered here:"), gap);
		assert.match(said("not covered here:"), /an asset proposed by a model has not been run here/);
	}
	for (const x of papers)
		for (const s of [...(x.taxonomy.also ?? []), ...x.reproduce.flatMap((r) => (r.blocked ? [r.blocked] : []))]) {
			assert.doesNotMatch(s, /\(infra\/gen_asset\),? (is|are) not on the platform/, x.id);
			assert.doesNotMatch(s, /infra\/gen_asset[^.;]* (is|are) planned/, x.id);
		}
});

test("the map, the graph, the tracks and the pose of --spatial are partial, and their titles say what is missing", () => {
	const of = (id: string) => registry.find((m) => m.id === id);
	for (const [id, has, gap] of [
		["obs/map", /--spatial map a voxel map/, /open-vocabulary features per place and topological maps not yet/],
		["mem/map", /a file carries to later sessions/, /no localisation/],
		["obs/tracker", /by optical flow/, /masks over video by a model not yet/],
		["obs/scene_graph", /on \/ in \/ near by geometry/, /relations a model names not yet/],
		["obs/pose6d", /refused when the fit is poor or ambiguous/, /learned estimators not yet/],
	] as const) {
		assert.equal(of(id)?.state, "partial", id);
		assert.match(of(id)?.title ?? "", has);
		assert.match(of(id)?.title ?? "", gap);
	}
});
