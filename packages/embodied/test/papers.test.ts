import assert from "node:assert/strict";
import { readdirSync } from "node:fs";
import { test } from "node:test";
import {
	checkPapers,
	implied,
	loadPapers,
	loadRegistry,
	type Module,
	missing,
	PAPERS_DIR,
	type PaperDeclaration,
	reverseIndex,
} from "../src/infra/modules/index.ts";
import { PAPERS } from "../src/infra/setup/axes.ts";
import { choose, PRESET_NAMES } from "../src/infra/tiers.ts";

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
	p.compose.obs.push("obs/detector:owlv2");
	const idx = reverseIndex([p], registry);
	assert.deepEqual(idx.get("obs/detector"), ["toy"]);
	assert.deepEqual(idx.get("obs/segmenter"), []);
	assert.deepEqual(missing(p, registry), ["obs/detector"]);
	assert.deepEqual(missing(base(), registry), []);
});
