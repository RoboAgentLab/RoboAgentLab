import assert from "node:assert/strict";
import { readdirSync, readFileSync } from "node:fs";
import test from "node:test";
import { loadPapers, loadRegistry } from "../src/infra/modules/index.ts";
import { checkReproduce, checkSuites, loadSuites, SUITES_DIR, type Suite, score } from "../src/infra/modules/suites.ts";

const registry = loadRegistry();
const suites = loadSuites();
const by = (id: string) => suites.find((s) => s.id === id) as Suite;
const SERVICES = new URL("../../../services/pi_embodied_services/robots/", import.meta.url);

test("the shipped suites are sound and every declaration reproduces on one of them", () => {
	assert.deepEqual(checkSuites(suites, registry, readdirSync(SUITES_DIR)), []);
	assert.deepEqual(checkReproduce(loadPapers(), suites), []);
	assert.deepEqual(
		suites.map((s) => [s.id, s.episodes]),
		[
			["libero", null],
			["libero-pro", 800],
			["robocasa", 340],
			["robodojo", 1700],
			["robotwin", 250],
			["turtlesim-reach", 20],
		],
	);
});

test("the RoboTwin and RoboCasa suites say what the eval scripts' own files say", () => {
	const rt = JSON.parse(readFileSync(new URL("robotwin/eval/demo_randomized.json", SERVICES), "utf8"));
	const split = by("robotwin").splits[0];
	assert.deepEqual(
		[split.id, split.tasks, split.seeds, split.episodes],
		[rt.task_config, rt.num_tasks, rt.seeds_per_task, rt.num_episodes],
	);
	assert.equal(Object.keys(rt.tasks).length, split.tasks);
	const rc = JSON.parse(readFileSync(new URL("robocasa/eval/target50.json", SERVICES), "utf8"));
	assert.equal(by("robocasa").episodes, rc.total_cells);
	assert.equal(by("robocasa").success, rc.success_source.split(".").at(-1));
	assert.deepEqual(
		by("robocasa").splits.map((p) => [p.id, p.tasks, p.seeds, p.episodes]),
		Object.entries(rc.splits).map(([id, s]) => {
			const v = s as { task_count: number; seeds: number[]; cell_count: number };
			return [id, v.task_count, v.seeds.length, v.cell_count];
		}),
	);
	assert.equal(
		by("robocasa").splits.reduce((n, p) => n + (p.tasks ?? 0), 0),
		rc.total_tasks,
	);
});

test("a suite is checked: ids, env, script, counts, groups, and what a null count owes", () => {
	const good = by("libero-pro");
	const bad = (edit: (s: Suite) => void) => {
		const s = structuredClone(good);
		edit(s);
		return checkSuites([s], registry);
	};
	assert.deepEqual(
		bad(() => {}),
		[],
	);
	assert.match(
		bad((s) => {
			s.id = "LIBERO_Pro";
		})[0],
		/id must be lower-case words joined by hyphens/,
	);
	assert.match(checkSuites([good, good], registry).join("\n"), /suite libero-pro: declared twice/);
	assert.match(
		bad((s) => {
			s.title = "";
		})[0],
		/title is missing/,
	);
	assert.match(
		bad((s) => {
			s.env = "env/atlantis";
		})[0],
		/env env\/atlantis is not in the registry/,
	);
	assert.match(
		bad((s) => {
			s.score = "votes" as never;
		})[0],
		/score must be one of episodes, groups/,
	);
	assert.match(
		bad((s) => {
			s.eval.script = "robots/libero/nope.sh";
		})[0],
		/eval script robots\/libero\/nope.sh does not exist/,
	);
	assert.match(
		bad((s) => {
			s.eval.flags = undefined as never;
		})[0],
		/eval needs args and flags/,
	);
	assert.match(
		bad((s) => {
			s.splits = [];
		})[0],
		/needs at least one split/,
	);
	assert.match(
		bad((s) => {
			s.splits[1].id = s.splits[0].id;
		})[0],
		/split ids must be present and distinct/,
	);
	assert.match(
		bad((s) => {
			s.splits[0].tasks = 0;
		})[0],
		/split spatial_task: tasks must be a positive integer or null/,
	);
	assert.match(
		bad((s) => {
			s.splits[0].seeds = 1.5;
		})[0],
		/seeds must be a positive integer or null/,
	);
	assert.match(
		bad((s) => {
			s.splits[0].episodes = 90;
		}).join("\n"),
		/10 tasks x 10 seeds is not 90 episodes/,
	);
	assert.match(
		bad((s) => {
			s.episodes = 801;
		})[0],
		/episodes must be the sum of its splits \(800\)/,
	);
	assert.match(
		bad((s) => {
			s.splits[0].group = "spatial";
		})[0],
		/a split has a group exactly when the suite's score is groups/,
	);
	assert.match(
		bad((s) => {
			s.score = "groups";
		}).join("\n"),
		/a split has a group exactly when/,
	);
	// A count the source does not give: the total is null too, and `open` says why.
	const unknown = bad((s) => {
		s.splits[0].episodes = null;
		s.splits[0].seeds = null;
		s.open = [];
	});
	assert.match(unknown.join("\n"), /episodes must be the sum of its splits \(null while a split's is unknown\)/);
	assert.match(unknown.join("\n"), /a count that is null must be explained under open/);
	assert.match(
		checkSuites([good], registry, ["libero-pro.json", "LiberoPro.json", "notes.md"])[0],
		/suites\/LiberoPro.json: the file name must be <id>.json/,
	);
});

test("a declaration's suite and episode count are held to the suite", () => {
	const paper = structuredClone(loadPapers().find((p) => p.id === "rpent"));
	assert.ok(paper);
	assert.deepEqual(checkReproduce([paper], suites), []);
	paper.reproduce[0].episodes = 500;
	assert.match(checkReproduce([paper], suites)[0], /rpent: libero-pro has 800 episodes, the declaration says 500/);
	paper.reproduce[0].episodes = null;
	assert.deepEqual(checkReproduce([paper], suites), []);
	paper.reproduce[0].suite = "libero-ultra";
	assert.match(
		checkReproduce([paper], suites)[0],
		/rpent: reproduces on libero-ultra, which is no suite \(libero, libero-pro/,
	);
});

test("a suite's score is successes over episodes, or the equal-weight mean of its groups", () => {
	const pro = by("libero-pro");
	assert.equal(score(pro, {}), null);
	assert.equal(score(pro, { spatial_task: { successes: 0, episodes: 0 } }), null);
	// The source's eight per-suite counts give its overall 741/800.
	const counts = [100, 98, 100, 99, 88, 99, 85, 72];
	const results = Object.fromEntries(pro.splits.map((p, i) => [p.id, { successes: counts[i], episodes: 100 }]));
	assert.equal(score(pro, results), 741 / 800);
	// A partial run is scored over what ran.
	assert.equal(
		score(pro, { long_swap: { successes: 72, episodes: 100 }, goal_task: { successes: 44, episodes: 50 } }),
		116 / 150,
	);
	// RoboDojo: Generalization pools its two splits, then the four dimensions weigh equally (the source's 74.44%).
	const dojo = by("robodojo");
	const got = score(dojo, {
		gen_standard: { successes: 239, episodes: 300 },
		gen_random: { successes: 175, episodes: 300 },
		precision: { successes: 303, episodes: 400 },
		memory: { successes: 279, episodes: 300 },
		long_horizon: { successes: 240, episodes: 400 },
	});
	assert.equal(got?.toFixed(4), "0.7444");
	assert.notEqual(got, 1236 / 1700);
	assert.equal(score(dojo, { memory: { successes: 3, episodes: 4 } }), 0.75);
});
