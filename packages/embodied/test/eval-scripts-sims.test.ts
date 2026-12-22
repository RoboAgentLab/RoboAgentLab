import assert from "node:assert/strict";
import { spawnSync } from "node:child_process";
import { createHash } from "node:crypto";
import { chmodSync, cpSync, mkdirSync, mkdtempSync, readFileSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { test } from "node:test";
import { SESSION_FILE, SESSION_HEADER } from "./helpers/session.ts";

/**
 * The eval.sh scripts of the four newer simulators (Robosuite, Metaworld, Genesis, BEHAVIOR) record
 * the fallback planner like the five older ones (test/eval-scripts.test.ts FALLBACK_ROBOTS), plus
 * Robosuite's --max-move and BEHAVIOR's --grasping-mode, and never mix them in one out dir.
 */
const CELLS: [string, string[], string][] = [
	["robosuite", ["Lift", "0"], "Lift_s0"],
	["metaworld", ["reach-v3", "0"], "reach-v3_s0"],
	["genesis", ["cube_pick", "0"], "cube_pick_s0"],
	["behavior", ["turning_on_radio", "0"], "turning_on_radio_s0"],
	["gym_bridge", ["CartPole-v1", "0"], "CartPole-v1_s0"],
	["nav_sim", ["FloorPlan_Train1_1", "0"], "FloorPlan_Train1_1_s0"],
	["ros2_bridge", ["0"], "turtlesim_s0"],
];

/** The bundled turtlesim profile's SHA-256: the profile_sha256 of a ROS 2 bridge result that ran it. */
const TURTLESIM_SHA256 = createHash("sha256")
	.update(
		readFileSync(
			new URL("../../../services/pi_embodied_services/robots/ros2_bridge/profiles/turtlesim.json", import.meta.url),
		),
	)
	.digest("hex");

/**
 * No deployment and no services tree of the developer's: ros2_bridge/eval.sh reads a bundled profile from the services
 * tree pi would run, which is then this checkout's.
 */
const hermetic = (dir: string) => ({ PI_EMBODIED_CONFIG: join(dir, "no-embodied.json"), PI_EMBODIED_SERVICES: "" });

/** Run `<robot>/eval.sh <out> ...positional` with a stand-in pi that records its argv and fails. */
function run(robot: string, positional: string[], cell: string, args: string[]) {
	const dir = mkdtempSync(join(tmpdir(), "eval-"));
	const pi = join(dir, "pi");
	writeFileSync(pi, `#!/usr/bin/env bash\nprintf '%s\\n' "$@" > "$(dirname "$0")/argv"\nexit 1\n`);
	chmodSync(pi, 0o755);
	const script = new URL(`../src/robots/${robot}/eval.sh`, import.meta.url).pathname;
	const r = spawnSync("bash", [script, join(dir, "out"), ...positional, ...args], {
		env: { ...process.env, ...hermetic(dir), PI: pi, TIME_LIMIT: "0" },
		encoding: "utf8",
	});
	const read = (p: string) => {
		try {
			return readFileSync(join(dir, p), "utf8");
		} catch {
			return undefined;
		}
	};
	const result = read(`out/${cell}/result.json`);
	return {
		status: r.status,
		stderr: r.stderr,
		argv: read("argv")?.trimEnd().split("\n"),
		result: result && JSON.parse(result),
	};
}

/**
 * A stand-in pi that records one successful episode with `data`, and a function that runs `<robot>/eval.sh` with it,
 * `env` on top of the environment, into one out dir (its `out`): each call runs the same cells again.
 */
function standIn(
	robot: string,
	positional: string[],
	data: Record<string, unknown> = {},
	env: Record<string, string> = {},
) {
	const dir = mkdtempSync(join(tmpdir(), "eval-"));
	const pi = join(dir, "pi");
	const entry = JSON.stringify({
		type: "custom",
		customType: "robot_result",
		// The code budget as pi's code mode records it: for the same flags its string equals eval.sh's CODE_BUDGET_FLAGS.
		data: {
			robot,
			terminated: true,
			success: true,
			env_error: false,
			planner_error: null,
			code_budget_flags: "@BUDGET@",
			// The ROS 2 bridge's server names the profile file it ran: here the robot's default, the bundled turtlesim.
			...(robot === "ros2_bridge" ? { profile_sha256: TURTLESIM_SHA256 } : {}),
			...data,
		},
	});
	writeFileSync(
		pi,
		`#!/usr/bin/env bash\nwhile [ $# -gt 0 ]; do [ "$1" = --session-dir ] && dir=$2; shift; done\necho '${SESSION_HEADER}' > "$dir/${SESSION_FILE}"\necho '${entry}' | sed "s/@BUDGET@/$CODE_BUDGET_FLAGS/" >> "$dir/${SESSION_FILE}"\n`,
	);
	chmodSync(pi, 0o755);
	const script = new URL(`../src/robots/${robot}/eval.sh`, import.meta.url).pathname;
	const out = join(dir, "out");
	const once = (args: string[]) =>
		spawnSync("bash", [script, out, ...positional, ...args], {
			env: { ...process.env, ...hermetic(dir), PI: pi, TIME_LIMIT: "0", ...env },
			encoding: "utf8",
		});
	return Object.assign(once, { out });
}

/**
 * Mark the result.json in `cell` and return its text: a rerun of the cell writes the file anew, without the mark, so
 * the same text afterwards says the cell was kept.
 */
function mark(cell: string): string {
	const path = join(cell, "result.json");
	const text = `${JSON.stringify({ ...JSON.parse(readFileSync(path, "utf8")), marked: true }, null, 2)}\n`;
	writeFileSync(path, text);
	return text;
}

/** eval.sh twice into one out dir, with a stand-in pi that records one successful episode: `first` args, then `second`. */
function rerun(
	robot: string,
	positional: string[],
	first: string[],
	second: string[],
	data: Record<string, unknown> = {},
) {
	const once = standIn(robot, positional, data);
	return [once(first), once(second)];
}

for (const [robot, positional, cell] of CELLS) {
	test(`${robot}/eval.sh records the fallback planner, never mixes it with runs without it, and totals planner_models`, () => {
		const run1 = (args: string[]) => run(robot, positional, cell, args);
		const plain = run1([]).result;
		assert.deepEqual(
			[plain?.fallback_model, plain?.fallback_after, plain?.fallback_retry_primary],
			[null, null, null],
		);
		const on = run1(["--fallback-model", "selfhost/muse", "--fallback-after", "3", "--fallback-retry-primary=5"]);
		assert.deepEqual(
			[on.result?.fallback_model, on.result?.fallback_after, on.result?.fallback_retry_primary],
			["selfhost/muse", 3, 5],
		);
		assert.ok(on.argv?.includes("--fallback-model") && on.argv?.includes("selfhost/muse"), String(on.argv));
		// The defaults of src/planner/fallback.ts are recorded when only the model is given; without a model the rest is moot.
		const defaults = run1(["--fallback-model=selfhost/muse"]).result;
		assert.deepEqual([defaults?.fallback_after, defaults?.fallback_retry_primary], [2, 0]);
		assert.equal(run1(["--fallback-after", "3"]).result?.fallback_after, null);
		for (const [first, second] of [
			[["--fallback-model", "selfhost/muse"], []],
			[[], ["--fallback-model=selfhost/muse"]],
			[
				["--fallback-model", "selfhost/muse"],
				["--fallback-model", "selfhost/muse", "--fallback-after", "3"],
			],
		]) {
			const [a, b] = rerun(robot, positional, first, second);
			assert.equal(a.status, 0, a.stdout + a.stderr);
			assert.equal(b.status, 1, `${first} then ${second}`);
			assert.match(b.stderr, /fallback/);
		}
		const planned = { planner_models: { primary: 1, fallback: 2 } };
		const [, same] = rerun(
			robot,
			positional,
			["--fallback-model", "selfhost/muse"],
			["--fallback-model=selfhost/muse"],
			planned,
		);
		assert.equal(same.status, 0, same.stdout + same.stderr);
		assert.match(same.stdout, /\/fallback=selfhost\/muse:2:0/);
		assert.match(same.stdout, /planner_models primary=1 fallback=2/);
	});
}

test("gym_bridge/eval.sh names a callable's cell safely, passes it as --task, and never mixes the bridge's flags", () => {
	// "-" is CartPole-v1.
	assert.ok(run("gym_bridge", ["-", "0"], "CartPole-v1_s0", []).result);
	// Navigation: "-" is the default scene; the scene and the seed go to pi as its flags.
	const nav = run("nav_sim", ["-", "3"], "FloorPlan_Train1_1_s3", ["--task", "pointnav"]);
	assert.ok(nav.result);
	const navArgv = nav.argv ?? [];
	assert.equal(navArgv[navArgv.indexOf("--scene") + 1], "FloorPlan_Train1_1");
	assert.equal(navArgv[navArgv.indexOf("--seed") + 1], "3");
	assert.equal(navArgv[navArgv.indexOf("--task") + 1], "pointnav");
	const on = run("gym_bridge", ["my_pkg.envs:make_env", "2"], "my_pkg.envs_make_env_s2", []);
	assert.ok(on.result, on.stderr);
	const argv = on.argv ?? [];
	assert.equal(argv[argv.indexOf("--task") + 1], "my_pkg.envs:make_env");
	assert.equal(argv[argv.indexOf("--seed") + 1], "2");
	const params = { params: { "gym-success": "none" }, params_default: { "gym-success": "auto" } };
	const [a, b] = rerun("gym_bridge", ["Pusher-v5", "0"], ["--gym-success", "none"], [], params);
	assert.equal(a.status, 0, a.stdout + a.stderr);
	assert.equal(b.status, 1);
	assert.match(b.stderr, /--gym-success ran "none", now "auto"/);
	assert.match(b.stderr, /or bridge flags; use another out dir/);
});

test("ros2_bridge/eval.sh names the cell after the profile, passes the seed, and never mixes the bridge's flags", () => {
	const plain = run("ros2_bridge", ["3"], "turtlesim_s3", []);
	assert.ok(plain.result, plain.stderr);
	const argv = plain.argv ?? [];
	assert.equal(argv[argv.indexOf("--seed") + 1], "3");
	assert.ok(!argv.includes("--ros-profile"), "the robot's default profile");
	// A profile file: the cell is its name without .json, and pi gets the path as given.
	const file = run("ros2_bridge", ["0"], "my_robot_s0", ["--ros-profile", "profiles/my robot.json"]);
	assert.ok(file.result, file.stderr);
	assert.equal(file.argv?.[(file.argv ?? []).indexOf("--ros-profile") + 1], "profiles/my robot.json");
	const params = { params: { "ros-tolerance": "0.2" }, params_default: { "ros-tolerance": "0.3" } };
	const [a, b] = rerun("ros2_bridge", ["0"], ["--ros-tolerance", "0.2"], [], params);
	assert.equal(a.status, 0, a.stdout + a.stderr);
	assert.equal(b.status, 1);
	assert.match(b.stderr, /--ros-tolerance ran "0\.2", now "0\.3"/);
	assert.match(b.stderr, /or bridge flags; use another out dir/);
	// The summary: the success rate and the mean distance where the episodes ended.
	const [, kept] = rerun("ros2_bridge", ["0"], [], [], { distance_m: 0.125 });
	assert.equal(kept.status, 0, kept.stdout + kept.stderr);
	assert.match(kept.stdout, /: success 1\/1 \(100\.0%\), mean final distance 0\.125 m,/);
});

const sha256 = (text: string) => createHash("sha256").update(text).digest("hex");

test("ros2_bridge/eval.sh keeps a result only of the profile file the command names now", () => {
	const dir = mkdtempSync(join(tmpdir(), "eval-profile-"));
	const file = join(dir, "my_robot.json");
	const before = '{"name": "my_robot", "rate_hz": 20}\n';
	writeFileSync(file, before);
	// The stand-in's results ran the file as it is at first.
	const once = standIn("ros2_bridge", ["0"], { profile_sha256: sha256(before) });
	const ran = once(["--ros-profile", file]);
	assert.equal(ran.status, 0, ran.stdout + ran.stderr);
	assert.match(ran.stdout, /^== my_robot seed 0$/m);
	// The same file by the same flag: the result is kept, and no episode runs again.
	const cell = join(once.out, "my_robot_s0");
	const result = mark(cell);
	const kept = once(["--ros-profile", file]);
	assert.equal(kept.status, 0, kept.stdout + kept.stderr);
	assert.doesNotMatch(kept.stdout, /^== /m);
	assert.equal(readFileSync(join(cell, "result.json"), "utf8"), result);
	assert.match(kept.stdout, /: success 1\/1/);
	// The file edited at the same path: the result ran another file, so the out dir is another configuration's.
	const after = '{"name": "my_robot", "rate_hz": 10}\n';
	writeFileSync(file, after);
	const edited = once(["--ros-profile", file]);
	assert.equal(edited.status, 1, edited.stdout + edited.stderr);
	assert.ok(
		edited.stderr.includes(
			`another configuration: --ros-profile ${file} ran a file of sha256 ${sha256(before)}, now ${sha256(after)} (${file})`,
		),
		edited.stderr,
	);
	assert.match(edited.stderr, /or bridge flags; use another out dir/);
	assert.doesNotMatch(edited.stdout, /^== /m);
	assert.equal(readFileSync(join(cell, "result.json"), "utf8"), result);
	// A result that names no profile file ran one nobody can tell: not kept either.
	const unnamed = standIn("ros2_bridge", ["0"], { profile_sha256: null });
	assert.equal(unnamed(["--ros-profile", file]).status, 0);
	const again = unnamed(["--ros-profile", file]);
	assert.equal(again.status, 1, again.stdout + again.stderr);
	assert.match(again.stderr, /ran a file of sha256 unrecorded, now /);
});

test("ros2_bridge/eval.sh takes --ros-profile without the spaces around it, as the robot does", () => {
	// The robot trims the flag (index.ts), so a padded path names the same file: the cell is the trimmed path's, and the
	// profile check reads that file, so a rerun with the same flag keeps the result.
	const dir = mkdtempSync(join(tmpdir(), "eval-profile-"));
	const file = join(dir, "my_robot.json");
	const text = '{"name": "my_robot", "rate_hz": 20}\n';
	writeFileSync(file, text);
	const once = standIn("ros2_bridge", ["0"], { profile_sha256: sha256(text) });
	const padded = ["--ros-profile", ` ${file} `];
	const ran = once(padded);
	assert.equal(ran.status, 0, ran.stdout + ran.stderr);
	assert.match(ran.stdout, /^== my_robot seed 0$/m);
	const cell = join(once.out, "my_robot_s0");
	const result = mark(cell);
	const kept = once(padded);
	assert.equal(kept.status, 0, kept.stdout + kept.stderr);
	assert.doesNotMatch(kept.stdout, /^== /m);
	assert.equal(readFileSync(join(cell, "result.json"), "utf8"), result);
});

test("ros2_bridge/eval.sh reads a bundled profile in the services tree pi runs the env server from", () => {
	// The default, turtlesim, is this checkout's services/.../profiles/turtlesim.json, which the stand-in's result ran:
	// named by the flag it is the same file, and the result is kept.
	const here = standIn("ros2_bridge", ["0"]);
	assert.equal(here([]).status, 0);
	const result = mark(join(here.out, "turtlesim_s0"));
	const byName = here(["--ros-profile", "turtlesim"]);
	assert.equal(byName.status, 0, byName.stdout + byName.stderr);
	assert.doesNotMatch(byName.stdout, /^== /m);
	assert.equal(readFileSync(join(here.out, "turtlesim_s0", "result.json"), "utf8"), result);
	// Another services tree holds another turtlesim.json: PI_EMBODIED_SERVICES's, or a deployment's services_dir.
	const tree = mkdtempSync(join(tmpdir(), "services-"));
	const profiles = join(tree, "pi_embodied_services", "robots", "ros2_bridge", "profiles");
	mkdirSync(profiles, { recursive: true });
	const other = '{"name": "turtlesim", "rate_hz": 10}\n';
	writeFileSync(join(profiles, "turtlesim.json"), other);
	const env = standIn("ros2_bridge", ["0"], {}, { PI_EMBODIED_SERVICES: tree });
	assert.equal(env([]).status, 0);
	const there = env([]);
	assert.equal(there.status, 1, there.stdout + there.stderr);
	assert.ok(
		there.stderr.includes(
			`--ros-profile turtlesim ran a file of sha256 ${TURTLESIM_SHA256}, now ${sha256(other)} (${join(profiles, "turtlesim.json")})`,
		),
		there.stderr,
	);
	const config = join(tree, "embodied.json");
	writeFileSync(config, JSON.stringify({ deployments: { lab: { services_dir: tree }, plain: {} } }));
	const named = standIn("ros2_bridge", ["0"], { profile_sha256: sha256(other) }, { PI_EMBODIED_CONFIG: config });
	assert.equal(named(["--deployment", "lab"]).status, 0);
	for (const args of [["--deployment", "lab"], ["--deployment=lab"]]) {
		const lab = named(args);
		assert.equal(lab.status, 0, lab.stdout + lab.stderr);
		assert.doesNotMatch(lab.stdout, /== turtlesim seed 0/, args.join(" "));
	}
	// A deployment without services_dir runs this checkout's tree, whose turtlesim the result did not run.
	const plain = named(["--deployment=plain"]);
	assert.equal(plain.status, 1, plain.stdout + plain.stderr);
	assert.match(plain.stderr, new RegExp(`ran a file of sha256 ${sha256(other)}, now ${TURTLESIM_SHA256} `));
});

test("ros2_bridge/eval.sh refuses to summarize results of two profile files", () => {
	// An env server attached with --env-url reads its own profile file, which the kept-result check cannot see: a cell
	// kept against this tree's turtlesim.json, and one that an attached server ran with another file.
	const here = standIn("ros2_bridge", ["0"]);
	assert.equal(here([]).status, 0);
	const other = sha256('{"name": "turtlesim", "rate_hz": 10}\n');
	const attached = standIn("ros2_bridge", ["0-1"], { profile_sha256: other });
	cpSync(here.out, attached.out, { recursive: true });
	const mixed = attached(["--env-url", "http://127.0.0.1:1"]);
	assert.equal(mixed.status, 1, mixed.stdout + mixed.stderr);
	assert.doesNotMatch(mixed.stdout, /^== turtlesim seed 0$/m);
	assert.match(mixed.stdout, /^== turtlesim seed 1$/m);
	assert.match(mixed.stdout, /^refusing to summarize: .* mixes configurations /m);
	for (const sha of [TURTLESIM_SHA256, other])
		assert.ok(mixed.stdout.includes(`/profile_sha256=${sha}`), mixed.stdout);
});

test("ros2_bridge/eval.sh keeps a result whose profile file it cannot tell, and stops with why", () => {
	const config = join(mkdtempSync(join(tmpdir(), "config-")), "embodied.json");
	const once = standIn("ros2_bridge", ["0"], {}, { PI_EMBODIED_CONFIG: config });
	assert.equal(once([]).status, 0);
	const cell = join(once.out, "turtlesim_s0");
	const result = mark(cell);
	// A deployment whose services_dir is no path: which services tree holds turtlesim.json cannot be told.
	writeFileSync(config, JSON.stringify({ deployments: { default: { services_dir: 123 } } }));
	const broken = once([]);
	assert.equal(broken.status, 1, broken.stdout + broken.stderr);
	assert.match(
		broken.stderr,
		/cannot tell which file --ros-profile turtlesim names now, so the result stays and nothing runs: .*services_dir/,
	);
	assert.doesNotMatch(broken.stdout, /^== /m);
	assert.equal(readFileSync(join(cell, "result.json"), "utf8"), result);
});

test("ros2_bridge/eval.sh keeps a result under a config it cannot parse, and stops with the config's problem", () => {
	// A deployment's services_dir holds another turtlesim.json than this checkout's tree.
	const tree = mkdtempSync(join(tmpdir(), "services-"));
	const profiles = join(tree, "pi_embodied_services", "robots", "ros2_bridge", "profiles");
	mkdirSync(profiles, { recursive: true });
	const other = '{"name": "turtlesim", "rate_hz": 10}\n';
	writeFileSync(join(profiles, "turtlesim.json"), other);
	const trees: [string, Record<string, unknown> | undefined, string][] = [
		["this checkout's tree", undefined, TURTLESIM_SHA256],
		["the deployment's services_dir", { default: { services_dir: tree } }, sha256(other)],
	];
	for (const [where, deployments, ran] of trees) {
		const config = join(mkdtempSync(join(tmpdir(), "config-")), "embodied.json");
		if (deployments) writeFileSync(config, JSON.stringify({ deployments }));
		const once = standIn("ros2_bridge", ["0"], { profile_sha256: ran }, { PI_EMBODIED_CONFIG: config });
		assert.equal(once([]).status, 0, where);
		const cell = join(once.out, "turtlesim_s0");
		const result = mark(cell);
		// While the config reads, the result ran the file the command names: it is kept.
		const kept = once([]);
		assert.equal(kept.status, 0, `${where}: ${kept.stdout}${kept.stderr}`);
		assert.doesNotMatch(kept.stdout, /^== /m, where);
		// A config pi cannot parse names no deployment, and the robot refuses to start under it: which tree a run would
		// read cannot be told, so the result stays, no episode runs, and the script stops on the config's problem.
		writeFileSync(config, "{");
		const unparsed = once([]);
		assert.equal(unparsed.status, 1, `${where}: ${unparsed.stdout}${unparsed.stderr}`);
		assert.doesNotMatch(unparsed.stdout, /^== /m, where);
		assert.equal(readFileSync(join(cell, "result.json"), "utf8"), result, where);
		assert.ok(
			unparsed.stderr.includes(
				`cannot tell which file --ros-profile turtlesim names now, so the result stays and nothing runs: ${config}: `,
			),
			`${where}: ${unparsed.stderr}`,
		);
		assert.doesNotMatch(unparsed.stderr, /another configuration:/, where);
	}
});

test("nav_sim/eval.sh never keeps a result written before a navigation flag existed as a result of a run with it", () => {
	const positional = ["-", "0"];
	// Written before the flags: its params name none of them (params-match.mjs skips them), its result no boolean.
	const older = { params: { "nav-max-steps": "500" }, params_default: { "nav-max-steps": "500" } };
	for (const [flag, field] of [
		["--nav-map", "nav_map"],
		["--nav-scene-graph", "nav_scene_graph"],
		["--nav-scan", "nav_scan"],
		["--nav-back-project", "nav_back_project"],
	]) {
		const [a, b] = rerun("nav_sim", positional, [], [flag], older);
		assert.equal(a.status, 0, a.stdout + a.stderr);
		assert.equal(b.status, 1, `${flag} after a result that predates it`);
		assert.match(b.stderr, /or navigation flags; use another out dir/);
		// A result that records the flag on is one of a run with it, however the flag is spelled; off, it is not.
		const [, same] = rerun("nav_sim", positional, [flag], [`${flag}=true`], { ...older, [field]: true });
		assert.equal(same.status, 0, same.stdout + same.stderr);
		const [, off] = rerun("nav_sim", positional, [], [flag], { ...older, [field]: false });
		assert.equal(off.status, 1, `${flag} after a result recorded without it`);
		const [, dropped] = rerun("nav_sim", positional, [flag], [], { ...older, [field]: true });
		assert.equal(dropped.status, 1, `no ${flag} after a result recorded with it`);
	}
	const [, kept] = rerun("nav_sim", positional, [], [], older);
	assert.equal(kept.status, 0, kept.stdout + kept.stderr);
});

test("nav_sim/eval.sh never keeps a result of the other task, and refuses boolean spellings pi would misread", () => {
	const positional = ["-", "0"];
	// A cell is named by scene and seed, so the task is the result's own.
	const [a, b] = rerun("nav_sim", positional, [], ["--task", "pointnav"], { task: "objectnav" });
	assert.equal(a.status, 0, a.stdout + a.stderr);
	assert.equal(b.status, 1, "pointnav after an objectnav result");
	assert.match(b.stderr, /task or navigation flags; use another out dir/);
	const [, same] = rerun("nav_sim", positional, ["--task=pointnav"], ["--task", "pointnav"], { task: "pointnav" });
	assert.equal(same.status, 0, same.stdout + same.stderr);
	// A result without a task ran the flag's default, ObjectNav.
	const [, older] = rerun("nav_sim", positional, [], ["--task", "objectnav"]);
	assert.equal(older.status, 0, older.stdout + older.stderr);
	const [, other] = rerun("nav_sim", positional, [], ["--task=pointnav"]);
	assert.equal(other.status, 1, "pointnav after a result without a task");
	for (const flag of ["--nav-map", "--nav-scene-graph", "--nav-scan", "--nav-back-project"]) {
		// pi would turn these on (or swallow the word): they stop before any cell runs.
		for (const args of [[`${flag}=false`], [`${flag}=0`], [flag, "false"], [flag, "objectnav"]]) {
			const r = run("nav_sim", positional, "FloorPlan_Train1_1_s0", args);
			assert.equal(r.status, 2, args.join(" "));
			assert.equal(r.argv, undefined, `pi never ran for ${args.join(" ")}`);
			assert.ok(r.stderr.includes(flag), r.stderr);
		}
		for (const args of [[flag], [`${flag}=true`], [flag, "true"], [flag, "--max-turns", "5"]]) {
			const r = run("nav_sim", positional, "FloorPlan_Train1_1_s0", args);
			assert.ok(r.argv, `${args.join(" ")} runs: ${r.stderr}`);
			assert.equal(r.result?.status, "env_error", args.join(" "));
		}
	}
});

test("robosuite/eval.sh records --max-move (the robot's default without it) and never mixes caps in one out dir", () => {
	const positional = ["Lift", "0"];
	const run1 = (args: string[]) => run("robosuite", positional, "Lift_s0", args);
	assert.equal(run1([]).result?.max_move, 0.3);
	const on = run1(["--max-move", "0.15"]);
	assert.equal(on.result?.max_move, 0.15);
	assert.ok(on.argv?.includes("--max-move") && on.argv?.includes("0.15"), "pi runs with the cap");
	assert.equal(run1(["--max-move=0.2"]).result?.max_move, 0.2);
	for (const [first, second] of [
		[["--max-move", "0.15"], []],
		[[], ["--max-move=0.15"]],
	]) {
		const [a, b] = rerun("robosuite", positional, first, second);
		assert.equal(a.status, 0, a.stdout + a.stderr);
		assert.equal(b.status, 1, `${first} then ${second}`);
		assert.match(b.stderr, /--max-move/);
	}
	// A result written before --max-move was recorded ran with the default cap.
	const [, same] = rerun("robosuite", positional, [], ["--max-move", "0.30"]);
	assert.equal(same.status, 0, same.stdout + same.stderr);
	assert.match(same.stdout, /\/max_move=0.3: success 1\/1/);
});

for (const [robot, positional, cell] of [
	["libero", ["libero_10_task", "0", "0"], "libero_10_task_t0_s0"],
	["robosuite", ["Lift", "0"], "Lift_s0"],
] as const) {
	test(`${robot}/eval.sh never keeps a result written before --touch existed as one of a run with it, and refuses boolean spellings pi would misread`, () => {
		// Written before the flag: its params do not name it (params-match.mjs skips it), its result has no boolean.
		const older = { params: { seed: "0" }, params_default: { seed: "0" } };
		const [a, b] = rerun(robot, [...positional], [], ["--touch"], older);
		assert.equal(a.status, 0, a.stdout + a.stderr);
		assert.equal(b.status, 1, "--touch after a result that predates it");
		assert.match(b.stderr, /--touch, .*use another out dir/);
		// A result that records the flag on is one of a run with it, however the flag is spelled; off, it is not.
		const [, same] = rerun(robot, [...positional], ["--touch"], ["--touch=true"], { ...older, touch: true });
		assert.equal(same.status, 0, same.stdout + same.stderr);
		const [, off] = rerun(robot, [...positional], [], ["--touch"], { ...older, touch: false });
		assert.equal(off.status, 1, "--touch after a result recorded without it");
		const [, dropped] = rerun(robot, [...positional], ["--touch"], [], { ...older, touch: true });
		assert.equal(dropped.status, 1, "no --touch after a result recorded with it");
		const [, kept] = rerun(robot, [...positional], [], [], older);
		assert.equal(kept.status, 0, kept.stdout + kept.stderr);
		// pi would turn these on (or swallow the word): they stop before any cell runs.
		for (const args of [["--touch=false"], ["--touch=0"], ["--touch", "false"], ["--touch", "Lift"]]) {
			const r = run(robot, [...positional], cell, args);
			assert.equal(r.status, 2, args.join(" "));
			assert.equal(r.argv, undefined, `pi never ran for ${args.join(" ")}`);
			assert.ok(r.stderr.includes("--touch"), r.stderr);
		}
		for (const args of [["--touch"], ["--touch=true"], ["--touch", "true"], ["--touch", "--max-turns", "5"]]) {
			const r = run(robot, [...positional], cell, args);
			assert.ok(r.argv?.includes(args[0]), `${args.join(" ")} runs: ${r.stderr}`);
			assert.equal(r.result?.status, "env_error", args.join(" "));
		}
	});
}

test("behavior/eval.sh records --grasping-mode (sticky without it) and never mixes modes in one out dir", () => {
	const positional = ["turning_on_radio", "0"];
	const run1 = (args: string[]) => run("behavior", positional, "turning_on_radio_s0", args);
	assert.equal(run1([]).result?.grasping_mode, "sticky");
	const on = run1(["--grasping-mode", "assisted"]);
	assert.equal(on.result?.grasping_mode, "assisted");
	assert.ok(on.argv?.includes("--grasping-mode") && on.argv?.includes("assisted"), "pi runs with the mode");
	assert.equal(run1(["--grasping-mode=assisted"]).result?.grasping_mode, "assisted");
	for (const [first, second] of [
		[["--grasping-mode", "assisted"], []],
		[[], ["--grasping-mode=assisted"]],
	]) {
		const [a, b] = rerun("behavior", positional, first, second);
		assert.equal(a.status, 0, a.stdout + a.stderr);
		assert.equal(b.status, 1, `${first} then ${second}`);
		assert.match(b.stderr, /--grasping-mode/);
	}
	const [, same] = rerun("behavior", positional, ["--grasping-mode", "sticky"], []);
	assert.equal(same.status, 0, same.stdout + same.stderr);
	assert.match(same.stdout, /\/grasp=sticky: success 1\/1/);
});

for (const [robot, positional, cell] of [
	["robosuite", ["Lift", "0"], "Lift_s0"],
	["libero", ["libero_spatial", "0", "0"], "libero_spatial_t0_s0"],
] as const) {
	test(`${robot}/eval.sh records a --code-oracle run from the robot's stderr line and never mixes it with model runs`, () => {
		const dir = mkdtempSync(join(tmpdir(), "eval-"));
		const pi = join(dir, "pi");
		// An oracle run: no session file (no assistant message), only the robot's result line on stderr.
		const line = JSON.stringify({ robot, success: true, terminated: true, env_error: false, planner_error: null });
		writeFileSync(pi, `#!/usr/bin/env bash\necho '[code-oracle] ran' >&2\necho '[${robot}] ${line}' >&2\n`);
		chmodSync(pi, 0o755);
		const script = new URL(`../src/robots/${robot}/eval.sh`, import.meta.url).pathname;
		const once = (args: string[]) =>
			spawnSync("bash", [script, join(dir, "out"), ...positional, ...args], {
				env: { ...process.env, PI: pi, TIME_LIMIT: "0" },
				encoding: "utf8",
			});
		const first = once(["--code=true", "--privileged", "--code-oracle", "lift_privileged"]);
		assert.equal(first.status, 0, first.stderr + first.stdout);
		const r = JSON.parse(readFileSync(join(dir, "out", cell, "result.json"), "utf8"));
		assert.equal(r.status, "success");
		assert.equal(r.code, "true");
		assert.equal(r.code_oracle, "lift_privileged");
		assert.match(first.stdout, /oracle=lift_privileged/);
		const model = once(["--code=true", "--privileged"]);
		assert.equal(model.status, 1);
		assert.match(model.stderr, /code mode/);
	});
}

for (const [robot, positional, cell] of [
	...CELLS.filter(([r]) => ["genesis", "behavior", "gym_bridge", "nav_sim", "ros2_bridge"].includes(r)),
	["robodojo", ["stack_bowls", "0"], "stack_bowls_s0"] as [string, string[], string],
]) {
	test(`${robot}/eval.sh records --code, --code-api and --code-oracle and never mixes code mode with tool runs`, () => {
		const run1 = (args: string[]) => run(robot, positional, cell, args);
		const plain = run1([]).result;
		assert.deepEqual([plain?.code, plain?.code_api, plain?.code_oracle], ["false", null, null]);
		for (const [args, code, api] of [
			[["--code"], "true", null], // the robot's highest tier: named by pi's result (none here)
			[["--code=pure", "--code-api", "low"], "true", "low"],
			[["--code", "both", "--code-api=low-noexamples"], "both", "low-noexamples"],
			[["--code=false", "--code-api", "low"], "false", null],
		] as const) {
			const r = run1([...args]);
			assert.deepEqual([r.result?.code, r.result?.code_api], [code, api], args.join(" "));
		}
		const [a, b] = rerun(robot, positional, ["--code", "--code-api", "low"], ["--code"]);
		assert.equal(a.status, 0, a.stdout + a.stderr);
		assert.equal(b.status, 1);
		assert.match(b.stderr, /code mode/);
		// Without --code-api pi runs the robot's highest tier and records it (a robot without a high
		// tier runs low): the result and the summary carry the effective tier.
		const [, same] = rerun(robot, positional, ["--code=true"], ["--code", "true"], { code_api: "low" });
		assert.equal(same.status, 0, same.stdout + same.stderr);
		assert.match(same.stdout, /\/code=true:low/);
		// An oracle run asks no model and writes no session file: the robot's stderr line is the result.
		const dir = mkdtempSync(join(tmpdir(), "eval-"));
		const pi = join(dir, "pi");
		const line = JSON.stringify({ robot, terminated: true, success: true, env_error: false, planner_error: null });
		writeFileSync(pi, `#!/usr/bin/env bash\necho '[${robot}] ${line}' >&2\n`);
		chmodSync(pi, 0o755);
		const script = new URL(`../src/robots/${robot}/eval.sh`, import.meta.url).pathname;
		spawnSync("bash", [script, join(dir, "out"), ...positional, "--code=true", "--code-oracle", "x"], {
			env: { ...process.env, PI: pi, TIME_LIMIT: "0" },
			encoding: "utf8",
		});
		const result = JSON.parse(readFileSync(join(dir, "out", cell, "result.json"), "utf8"));
		assert.equal(result.status, "success");
		assert.equal(result.code_oracle, "x");
	});
}

for (const [robot, positional, cell] of CELLS) {
	test(`${robot}/eval.sh records --vdm-video as its frame count and refuses a value pi would ignore`, () => {
		const run1 = (args: string[]) => run(robot, positional, cell, args);
		assert.equal(run1(["--vdm-video=false"]).status, 2);
		assert.equal(run1([]).result?.vdm_video, null);
		assert.equal(run1(["--vdm-video"]).result?.vdm_video, 8);
		assert.equal(run1(["--vdm-video=true", "--vdm-video-frames=4"]).result?.vdm_video, 4);
	});
}

for (const [robot, positional] of [
	["robosuite", ["Lift", "0"]],
	["metaworld", ["reach-v3", "0"]],
] as [string, string[]][])
	test(`${robot}/eval.sh compares the recorded params generically: a flag's value, its default, and the extras`, () => {
		// A result recorded with --waypoints (an OpenETA extra) and --keep-images 6 (default 4).
		const recorded = {
			extras: ["waypoints"],
			params: { waypoints: true, "keep-images": "6", "max-turns": "0", task: "Lift" },
			params_default: { waypoints: false, "keep-images": "4", "max-turns": "0", task: "Lift" },
		};
		const [same] = rerun(robot, positional, ["--waypoints", "--keep-images", "6"], [], recorded);
		assert.equal(same.status, 0, same.stdout + same.stderr);
		for (const second of [["--keep-images", "6"], ["--waypoints", "--keep-images", "4"], ["--waypoints"]]) {
			const [a, b] = rerun(robot, positional, ["--waypoints", "--keep-images", "6"], second, recorded);
			assert.equal(a.status, 0, a.stdout + a.stderr);
			assert.equal(b.status, 1, `${second.join(" ")}: another configuration`);
			// A dropped extra is refused by the script's own extras check (before params-match.mjs); a changed value by params-match.
			assert.match(
				b.stderr,
				second.includes("--waypoints")
					? /another configuration: --keep-images/
					: /holds a result of another|another configuration: --waypoints/,
			);
		}
		const [, again] = rerun(
			robot,
			positional,
			["--waypoints", "--keep-images", "6"],
			["--waypoints", "--keep-images=6"],
			recorded,
		);
		assert.equal(again.status, 0, "the same values, spelled differently");
	});

// Audit 92245e3 G3: a run's --grasp-max-tilt (and --grasp / --place) is part of its configuration.
for (const [robot, positional] of [
	["robosuite", ["Lift", "0"]],
	["metaworld", ["reach-v3", "0"]],
] as [string, string[]][])
	test(`${robot}/eval.sh never mixes runs of another --grasp-max-tilt, --grasp or --place in one out dir`, () => {
		const flags = ["--grasp", "contact_graspnet", "--place", "anyplace", "--grasp-max-tilt", "60"];
		const recorded = {
			params: {
				grasp: "contact_graspnet",
				place: "anyplace",
				"grasp-max-tilt": "60",
				"max-turns": "0",
				task: "Lift",
			},
			params_default: { grasp: "", place: "", "grasp-max-tilt": "", "max-turns": "0", task: "Lift" },
		};
		const [same] = rerun(robot, positional, flags, [], recorded);
		assert.equal(same.status, 0, same.stdout + same.stderr);
		for (const [second, differing] of [
			[["--grasp", "contact_graspnet", "--place", "anyplace", "--grasp-max-tilt", "30"], "--grasp-max-tilt"],
			[["--grasp", "contact_graspnet", "--place", "anyplace"], "--grasp-max-tilt"],
			[["--grasp", "contact_graspnet", "--grasp-max-tilt=60"], "--place"],
			[["--grasp=graspgenx", "--place", "anyplace", "--grasp-max-tilt", "60"], "--grasp"],
		] as [string[], string][]) {
			const [a, b] = rerun(robot, positional, flags, second, recorded);
			assert.equal(a.status, 0, a.stdout + a.stderr);
			assert.equal(b.status, 1, `${second.join(" ")}: another configuration`);
			assert.match(b.stderr, new RegExp(`another configuration: .*${differing} ran`));
		}
	});
