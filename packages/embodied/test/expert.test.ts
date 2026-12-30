/**
 * `infra/gen_expert` on a robot's simulator (../src/infra/expert.ts, ../src/scripts/expert.mjs). The launcher runs the
 * robot's real eval.sh with a stand-in for pi that writes what an oracle run leaves: the result line, code_oracle.json and,
 * when it is asked to record, a raw Flywheel episode.
 */
import assert from "node:assert/strict";
import { spawnSync } from "node:child_process";
import { chmodSync, existsSync, mkdirSync, mkdtempSync, readdirSync, readFileSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { test } from "node:test";
import { fileURLToPath } from "node:url";
import {
	argsError,
	compileGoals,
	EXPERT_BYTES,
	type ExpertBody,
	evalArgs,
	expertBody,
	expertCorrection,
	expertError,
	expertFromFile,
	expertFromGoals,
	expertPrompt,
	expertRecord,
	expertRecordError,
	extractProgram,
	goalsError,
	parseSeeds,
	programFile,
	rawEpisodes,
	readSeeds,
	runEvidence,
	type SeedRun,
	targetError,
	verify,
} from "../src/infra/expert.ts";
import { makeArtifact, readArtifact, writeArtifact } from "../src/infra/records.ts";
import { loadOracle } from "../src/modes/code/index.ts";

const temp = () => mkdtempSync(join(tmpdir(), "expert-"));
const oracles = (robot: string) => fileURLToPath(new URL(`../src/robots/${robot}/oracle/`, import.meta.url));
const LIFT = { robot: "robosuite", task: { task: "Lift" }, tier: "high", source: "open_gripper()\n" };
const lift = (o: Partial<ExpertBody> = {}) => expertBody({ ...LIFT, ...o });

test("every hand-written oracle becomes an expert that --code-oracle reads back as the same program", () => {
	for (const robot of ["robosuite", "libero"])
		for (const f of readdirSync(oracles(robot)).filter((x) => x.endsWith(".py") && !x.startsWith("capx_"))) {
			const { body, name } = expertFromFile(f.replace(/\.py$/, ""), oracles(robot), { robot, task: {} });
			const was = loadOracle(f, oracles(robot));
			assert.equal(name, f);
			assert.equal(body.source, was.code, "the prelude is inlined");
			assert.equal(body.privileged, f.endsWith("_privileged.py"), f);
			const record = expertRecord(body);
			const file = programFile(record);
			const dir = temp();
			writeFileSync(join(dir, file.name), file.text);
			const again = loadOracle(join(dir, file.name), dir);
			// Its header is the record's alone: a prelude named in the program's own comments is not read twice.
			assert.deepEqual(again.header, { expert: record.id, tier: was.header.tier, ...body.task });
			assert.equal(again.sha256, file.sha256);
			assert.ok(again.code.endsWith(`\n\n${body.source}`));
		}
});

test("an import takes its header's word and refuses another task or tier", () => {
	const dir = temp();
	writeFileSync(join(dir, "bare.py"), "open_gripper()\n");
	const from = (ref: string, o: object) =>
		expertFromFile(ref, ref === "bare" ? dir : oracles("robosuite"), { robot: "robosuite", task: {}, ...o });
	assert.throws(() => from("lift", { task: { task: "Stack" } }), /written for task Lift, not Stack/);
	assert.throws(() => from("lift", { tier: "low" }), /written for the high tier, not low/);
	assert.throws(() => from("bare", { task: { task: "Lift" } }), /names no tier: pass --tier/);
	assert.throws(() => from("bare", { tier: "low" }), /named by task, not nothing/);
	assert.equal(from("bare", { task: { task: "Lift" }, tier: "low+privileged" }).body.privileged, true);
});

test("a target is one task of a robot with that tier", () => {
	assert.equal(targetError("robosuite", { task: "Lift" }, "high"), undefined);
	assert.equal(targetError("libero", { suite: "libero_10", task: "7" }, "low-noexamples"), undefined);
	assert.equal(targetError("metaworld", { task: "reach-v3" }, "low+privileged"), undefined);
	for (const [robot, task, tier, why] of [
		["toString", { task: "x" }, "high", /no experts on toString/],
		["robosuite", { suite: "a", task: "Lift" }, "high", /named by task, not suite, task/],
		["libero", { task: "7" }, "high", /named by suite and task/],
		["robosuite", { task: "Lift,Stack" }, "high", /does not name one robosuite task/],
		["robosuite", { task: "-" }, "high", /does not name one/],
		["libero", { suite: "libero_10", task: "0-9" }, "high", /does not name one libero task/],
		["metaworld", { task: "reach-v3" }, "high", /metaworld has no high tier/],
		["robosuite", { task: "Lift" }, "high+privileged", /has no high\+privileged tier/],
	] as const)
		assert.match(String(targetError(robot, task as never, tier)), why);
});

test("the flags a record holds cannot put another planner, tier or task in the program's place", () => {
	assert.equal(argsError(["--libero-type=standard", "--touch"]), undefined);
	for (const a of [
		"--model=x",
		"--privileged",
		"--code-oracle=y",
		"--task=Lift",
		"--vla-alone",
		"--collect-flywheel-data",
	])
		assert.match(String(argsError([a])), /is set by the expert's record/, a);
	for (const a of ["Lift", "-p", "--Touch", "--x=a\nb"]) assert.match(String(argsError([a])), /give a pi flag as/, a);
});

test("a body is held to its own words", () => {
	const good = lift({ args: ["--touch"] });
	assert.equal(expertError(good), undefined);
	const old = {
		language: "python",
		function: "act",
		signature: ["obs", "step"],
		env: "CartPole-v1",
		sha256: "0",
		source: "",
	};
	assert.match(String(expertRecordError(makeArtifact("expert", old, { pipeline: "infra/gen_expert" }))), /no form/);
	assert.match(String(expertRecordError(makeArtifact("checker", good, { pipeline: "x" }))), /a checker record/);
	for (const [change, why] of [
		[{ privileged: true }, /privileged disagrees/],
		[{ source: "x = 1\n" }, /sha256 is not the program's/],
		[{ source: " " }, /no program/],
		[{ args: [] }, /args is not a list/],
		[{ args: ["--model=x"] }, /set by the expert's record/],
		[{ form: "goals" }, /goals and the form disagree/],
		[{ task: { task: 3 } }, /not text/],
	] as const)
		assert.match(String(expertError({ ...good, ...change })), why);
	assert.throws(() => lift({ source: `#${"x".repeat(EXPERT_BYTES)}` }), /at most 131072 are taken/);
});

const GOALS = [{ pick: 'the "red" cube' }, { place: "green cube", above_m: 0.045 }];

test("goals compile to the primitives the tier has, as data and not as code", () => {
	const high = expertFromGoals({ robot: "robosuite", task: { task: "Stack" }, tier: "high", goals: GOALS });
	assert.equal(high.form, "goals");
	assert.equal(high.goals?.backend, "poses");
	const literal = /^GOALS = json\.loads\((".*")\)$/m.exec(high.source)?.[1] as string;
	assert.deepEqual(JSON.parse(JSON.parse(literal)), GOALS);
	const gt = expertFromGoals({
		robot: "libero",
		task: { suite: "libero_10", task: "1" },
		tier: "privileged",
		goals: GOALS,
	});
	assert.ok(gt.privileged && gt.goals?.backend === "poses");
	const low = expertFromGoals({
		robot: "genesis",
		task: { task: "cube_pick" },
		tier: "low",
		goals: [{ pick: "cube" }],
	});
	assert.equal(low.goals?.backend, "grasp");
	assert.match(low.source, /plan_grasp\(goal\["pick"\]\), execute_grasp/);
	// robosuite's low tier plans grasps but has no executor for them.
	assert.throws(
		() => expertFromGoals({ robot: "robosuite", task: { task: "Lift" }, tier: "low", goals: [{ pick: "cube" }] }),
		/neither goal backend's primitives/,
	);
	assert.throws(() => compileGoals(GOALS, "grasp"), /above_m is the poses backend's/);
	assert.match(
		String(expertError({ ...high, goals: { backend: "poses", list: [{ pick: "blue cube" }] } })),
		/not its goals'/,
	);
	for (const [goals, why] of [
		[[], /a list of/],
		[[{ place: "x" }], /goal 0 is not a pick/],
		[[{ pick: "a" }, { pick: "b" }], /goal 1 is not a place/],
		[[{ pick: "a", place: "b" }], /goal 0 has place/],
		[[{ pick: "a", above_m: 0.1 }], /goal 0 has above_m/],
		[[{ pick: "a" }, { place: "b", above_m: 2 }], /a height from 0 to 0.5/],
	] as const)
		assert.match(String(goalsError(goals)), why);
});

const python = spawnSync("python3", ["-c", "import numpy"]).status === 0;

test(
	"the goal programs run: pick, place and lift in order, a stalled grasp planned again once",
	{ skip: !python },
	() => {
		const go = (source: string, defs: string) => {
			const r = spawnSync(
				"python3",
				[
					"-c",
					`log = []\n${defs}\nexec(${JSON.stringify(source)}, globals())\nimport json; print(json.dumps(log))`,
				],
				{ encoding: "utf8" },
			);
			return r.status === 0 ? JSON.parse(r.stdout) : r.stderr;
		};
		const poses = `
def sample_grasp_pose(name): log.append(["grasp", name]); return [0.1, 0.2, 0.8], [0, 1, 0, 0]
def get_object_pose(name): return (None, None) if name == "ghost" else ([0.3, 0.0, 0.8], [1, 0, 0, 0])
def goto_pose(p, q, z_approach=0.0): log.append(["goto", [round(float(v), 3) for v in p], z_approach])
def open_gripper(): log.append("open")
def close_gripper(): log.append("close")`;
		assert.deepEqual(go(compileGoals(GOALS, "poses"), poses), [
			["grasp", 'the "red" cube'],
			"open",
			["goto", [0.1, 0.2, 0.8], 0.1],
			"close",
			["goto", [0.1, 0.2, 1.0], 0.0],
			["goto", [0.3, 0.0, 0.845], 0.1],
			"open",
			["goto", [0.3, 0.0, 0.945], 0.0],
		]);
		assert.match(go(compileGoals([{ pick: "a" }, { place: "ghost" }], "poses"), poses), /no pose for ghost/);
		const grasp = (stalls: number) => `
n = [0]
def plan_grasp(name): n[0] += 1; log.append(["plan", name]); return {"active": "g%d" % n[0]}
def execute_grasp(i): log.append(i); return {"stalled": True} if n[0] <= ${stalls} else {"legs": 3}
def plan_place(region, held): log.append([region, held]); return {"active": "p1"}
def execute_place(i): log.append(i); return {}`;
		const program = compileGoals([{ pick: "a" }, { place: "b" }], "grasp");
		assert.deepEqual(go(program, grasp(0)), [["plan", "a"], "g1", ["b", "g1"], "p1"]);
		assert.deepEqual(go(program, grasp(1)), [["plan", "a"], "g1", ["plan", "a"], "g2", ["b", "g2"], "p1"]);
		assert.match(go(program, grasp(2)), /pick a: stopped short/);
	},
);

test("seeds are numbers and ranges, each once", () => {
	assert.deepEqual(parseSeeds("0-2,7,1"), [0, 1, 2, 7]);
	for (const s of ["", "a", "3-1", "1,,2", "-1", "0-99999"]) assert.throws(() => parseSeeds(s), /--seeds takes/, s);
});

test("the eval line carries the tier as the flags that give it", () => {
	const at = (tier: string) => evalArgs(lift({ tier }), "/p.py", "/out", [0, 3], false);
	assert.deepEqual(at("high"), ["/out", "Lift", "0,3", "--code=true", "--code-api=high", "--code-oracle=/p.py"]);
	assert.deepEqual(at("privileged").slice(3, 6), ["--code=true", "--code-api=high", "--privileged"]);
	assert.deepEqual(at("low+privileged").slice(4, 6), ["--code-api=low", "--privileged"]);
	const body = expertBody({
		robot: "libero",
		task: { task: "7", suite: "libero_10" },
		tier: "low",
		source: "x\n",
		args: ["--touch"],
	});
	assert.deepEqual(evalArgs(body, "/p", "/o", [1], true), [
		"/o",
		"libero_10",
		"7",
		"1",
		"--code=true",
		"--code-api=low",
		"--code-oracle=/p",
		"--touch",
		"--collect-flywheel-data",
	]);
});

const ran = (seed: number, success: boolean | null, o: Partial<SeedRun> = {}): SeedRun => ({
	seed,
	success,
	reason: success ? null : "why",
	isolated: true,
	report: null,
	...o,
});

test("the verdict needs every seed, keeps the solved ones and gives the others' reasons", () => {
	const v = verify([ran(0, true), ran(4, false), ran(5, true), ran(6, true)], 0.75);
	assert.deepEqual(
		[v.successes, v.rate, v.usable, v.kept, v.failures],
		[3, 0.75, true, [0, 5, 6], [{ seed: 4, reason: "why" }]],
	);
	assert.equal(verify([ran(0, true), ran(1, false)], 0.75).usable, false);
	assert.throws(() => verify([ran(0, true), ran(1, null)]), /1 of 2 seeds have no verdict \(seed 1: why\)/);
	assert.throws(() => verify([]), /no seed/);
	assert.throws(() => verify([ran(0, true)], 0), /above 0/);
	assert.equal(verify([ran(0, true), ran(1, true, { isolated: false })]).isolated, false);
	assert.equal(verify([ran(0, true, { isolated: false }), ran(1, true, { isolated: null })]).isolated, null);
	const body = { ...lift(), verification: v };
	assert.equal(expertError(body), undefined);
	for (const [change, why] of [
		[{ usable: false }, /verdict is not its rate's/],
		[{ rate: 1 }, /rate is not its seeds'/],
		[{ kept: [0, 5, 7] }, /are not its seeds/],
		[{ judge: "model" }, /no judge/],
		[{ failures: [{ seed: 4 }] }, /no reasons/],
	] as const)
		assert.match(String(expertError({ ...body, verification: { ...v, ...change } })), why);
});

test("a cell counts for the program it ran, and an unfinished one for nothing", () => {
	const out = temp();
	const cell = (name: string, result: unknown, run?: unknown) => {
		mkdirSync(join(out, name), { recursive: true });
		if (result !== undefined) writeFileSync(join(out, name, "result.json"), JSON.stringify(result));
		if (run) writeFileSync(join(out, name, "code_oracle.json"), JSON.stringify({ run }));
	};
	cell("Lift_s0", { status: "success", code_oracle_sha256: "a", code_isolated: true }, { status: "ran" });
	cell(
		"Lift_s1",
		{ status: "failure", code_oracle_sha256: "a" },
		{ status: "error", error: "ValueError: no grasp", limit: "max_calls" },
	);
	cell("Lift_s2", { status: "failure", code_oracle_sha256: "a" }, { status: "ran" });
	cell("Lift_s3", { status: "success", code_oracle_sha256: "b" });
	cell("Lift_s4", { status: "env_error", error: "no server" });
	cell("Lift_s5", undefined);
	cell("Lift_s10", { status: "success", code_oracle_sha256: "a" });
	cell("Stack_s10", { status: "success", code_oracle_sha256: "a" });
	const got = readSeeds(out, [0, 1, 2, 3, 4, 5, 6, 10], "a");
	assert.deepEqual(
		got.map((r) => r.success),
		[true, false, false, null, null, null, null, null],
	);
	assert.deepEqual(
		got.slice(1).map((r) => r.reason),
		[
			"the program ended with error (max_calls): ValueError: no grasp",
			"the program ran to its end and the task was not solved",
			"the result is another program's",
			"env_error: no server",
			"no result",
			"it did not run",
			"several cells of seed 10",
		],
	);
	assert.deepEqual([got[0].isolated, got[1].isolated], [true, null]);
});

test("the raw episodes taken are the record's own, the last of each seed", () => {
	const root = temp();
	const add = (seed: number, name: string, meta: object) => {
		const dir = join(root, "raw", "robosuite", "Lift", `seed_00${seed}`, name);
		mkdirSync(dir, { recursive: true });
		writeFileSync(
			join(dir, "episode.json"),
			JSON.stringify({ planner: "expert", expert: "expert-1", seed, space: "one_arm", ...meta }),
		);
		return dir;
	};
	add(0, "episode_20260101T000000_aa", {});
	const last = add(0, "episode_20260102T000000_00", {});
	add(0, "episode_20260103T000000_00.partial", {});
	add(0, "episode_20260104T000000_00", { expert: "expert-2" });
	add(1, "episode_20260101T000000_00", { planner: undefined });
	add(3, "episode_20260101T000000_00", {});
	assert.deepEqual(rawEpisodes(root, "robosuite", "expert-1", [0, 1, 2]), [{ seed: 0, path: last, space: "one_arm" }]);
	assert.deepEqual(rawEpisodes(join(root, "none"), "robosuite", "expert-1", [0]), []);
});

test("the proposer is told the task, the functions it will have and what its runs showed", () => {
	const prompt = expertPrompt({
		...LIFT,
		instruction: "lift the red cube",
		have: ["sam3", "fingers"],
		references: [{ name: "stack.py", source: "close_gripper()\n" }],
	});
	assert.match(prompt, /^Task: lift the red cube\nRobot: robosuite \(task Lift\)/);
	assert.match(prompt, /def sample_grasp_pose\(/);
	assert.doesNotMatch(prompt, /def move_to\(|def ground_truth_poses/, "only the tier's");
	assert.match(prompt, /another task \(stack\.py\)\n```python\nclose_gripper\(\)\n```/);
	assert.doesNotMatch(expertPrompt({ ...LIFT, instruction: "x", have: [], references: [] }), /def sample_grasp_pose/);
	const report = {
		status: "error",
		calls: [{ name: "goto_pose" }],
		stdout: "",
		traceback: `${"x".repeat(5000)}THE END`,
	};
	const seen = runEvidence([ran(0, true), ran(1, false, { report }), ran(2, false), ran(3, false)]);
	assert.match(seen, /^It solved 1 of 4 seeds\./);
	assert.match(seen, /Seed 1: why\ncalls .*goto_pose.*\nprinted: nothing\ntraceback: \.\.\.x+THE END/);
	assert.ok(seen.includes("Seed 2") && !seen.includes("Seed 3"), "two failed seeds at most");
	const next = expertCorrection("P", "a()\n", "W");
	assert.match(next, /^P\n[\s\S]*```python\na\(\)\n```\n\nIt did not stand\. W/);
	assert.match(expertCorrection("P", null, "W"), /There was none/);
	assert.deepEqual(extractProgram("```python\nold()\n```\nthen\n```python\nnew()\n```\n```json\n{}\n```"), {
		source: "new()\n",
	});
	assert.deepEqual(extractProgram("no code"), { error: "the reply holds no fenced Python block" });
});

// -- the launcher ---------------------------------------------------------------------------------

const SCRIPT = fileURLToPath(new URL("../src/scripts/expert.mjs", import.meta.url));

/**
 * A stand-in for pi: the program's word `solve <seeds>` says which seeds it solves; `flaky` seeds have no verdict the first
 * time. It writes what an oracle run writes, and the raw episode through the real recorder.
 */
function bench() {
	const dir = temp();
	const src = fileURLToPath(new URL("../src/", import.meta.url));
	const pi = join(dir, "pi.mjs");
	writeFileSync(
		pi,
		`#!/usr/bin/env node
import { appendFileSync, existsSync, readFileSync, writeFileSync } from "node:fs";
import { flywheel } from ${JSON.stringify(join(src, "capabilities/flywheel.ts"))};
import { loadOracle } from ${JSON.stringify(join(src, "modes/code/index.ts"))};
import { NdArray } from ${JSON.stringify(join(src, "infra/rpc.ts"))};
const argv = process.argv.slice(2);
const value = (n) => argv.find((a) => a.startsWith(n + "="))?.slice(n.length + 1) ?? argv[argv.indexOf(n) + 1];
appendFileSync(${JSON.stringify(join(dir, "argv.log"))}, JSON.stringify(argv) + "\\n");
const [seed, task, cell] = [Number(value("--seed")), value("--task"), value("--session-dir")];
const o = loadOracle(value("--code-oracle"), "/");
const words = (w) => (new RegExp("^# " + w + " (.*)$", "m").exec(o.code)?.[1] ?? "").split(" ").filter(Boolean).map(Number);
const once = ${JSON.stringify(dir)} + "/tried-" + seed;
if (words("flaky").includes(seed) && !existsSync(once)) { writeFileSync(once, ""); process.exit(1); }
const success = words("solve").includes(seed);
const privileged = argv.includes("--privileged");
writeFileSync(cell + "/code_oracle.json", JSON.stringify({ run: success ? { status: "ran" } : { status: "error", error: "RuntimeError: no grasp", stdout: "seen", calls: [] } }));
if (argv.includes("--collect-flywheel-data")) {
	const on = {};
	const fly = flywheel({ registerFlag() {}, getFlag: () => true, registerCommand() {}, appendEntry() {}, on: (n, f) => { on[n] = f; } },
		{ robot: "robosuite", images: { agentview_images: [256, 256, 3], wrist_images: [256, 256, 3] }, state: 9, action: 7 }, () => task,
		() => ({ planner: "expert", expert: o.header.expert, program_sha256: o.sha256, privileged }));
	const img = new NdArray("uint8", [256, 256, 3], Buffer.alloc(256 * 256 * 3, seed));
	const obs = { images: { agentview_images: img, wrist_images: img }, state: Array(9).fill(seed) };
	fly.reset(obs, { path: [task, "seed_" + String(seed).padStart(3, "0")], metadata: { task, seed, space: "one_arm", task_language: "lift" } });
	for (const last of [false, true]) fly.transition(Array(7).fill(0.1), obs, 0, last && success, false);
	if (!words("lost").includes(seed)) on.session_shutdown({}, {});
}
console.error("[robosuite] " + JSON.stringify({ robot: "robosuite", task, seed, success, code_api: value("--code-api"), code_isolated: true,
	code_oracle_sha256: o.sha256, planner: "expert", expert: o.header.expert, code_budget_flags: process.env.CODE_BUDGET_FLAGS, params: {}, params_default: {} }));
`,
	);
	chmodSync(pi, 0o755);
	const store = join(dir, "store");
	const go = (args: string[], env: Record<string, string> = {}) => {
		const r = spawnSync(process.execPath, ["--experimental-strip-types", SCRIPT, "--store", store, ...args], {
			encoding: "utf8",
			env: {
				...process.env,
				PI: `${process.execPath} --experimental-strip-types ${pi}`,
				PI_EMBODIED_DIRS_RECORDS: "",
				...env,
			},
		});
		return { ...r, json: () => JSON.parse(r.stdout) };
	};
	const program = (text: string, name = "p.py") => {
		writeFileSync(join(dir, name), `# task: Lift\n# tier: privileged\n${text}\nopen_gripper()\n`);
		return join(dir, name);
	};
	const cells = () => (existsSync(join(dir, "argv.log")) ? readFileSync(join(dir, "argv.log"), "utf8").trim().split("\n").map((l) => JSON.parse(l)) : []); // biome-ignore format: one line
	return { dir, store, go, program, cells };
}

const PY = process.env.PYTHON ?? "python3";
const numpy = spawnSync(PY, ["-c", "import numpy"]).status === 0;

test(
	"import, verify and run: a program becomes a verified record, and its replay a dataset of admitted episodes",
	{ skip: !numpy },
	() => {
		const b = bench();
		const made = b.go(["import", b.program("# solve 0 1 3 4\n# flaky 1"), "--robot", "robosuite"]);
		assert.equal(made.status, 0, made.stderr);
		const id = made.json().id as string;
		assert.match(b.go(["run", id, "--seeds", "0", "--out", join(b.dir, "r")]).stderr, /was not verified/);
		const out = join(b.dir, "v");
		const line = ["verify", id, "--seeds", "0-4", "--out", out];
		const stopped = b.go(line);
		assert.equal(stopped.status, 1);
		assert.match(stopped.stderr, /1 of 5 seeds have no verdict \(seed 1/);
		assert.equal(b.cells().length, 5);
		const done = b.go(line);
		assert.equal(done.status, 0, done.stderr);
		assert.equal(b.cells().length, 6, "only the seed without a verdict ran again");
		const good = done.json();
		assert.deepEqual(good.parents, [id]);
		assert.deepEqual(good.body.verification.kept, [0, 1, 3, 4]);
		assert.deepEqual(good.body.verification.failures, [
			{ seed: 2, reason: "the program ended with error: RuntimeError: no grasp" },
		]);
		assert.equal(good.body.verification.isolated, true);
		assert.match(b.go(["verify", good.id, "--seeds", "0", "--out", out]).stderr, new RegExp(`was verified; .*${id}`));
		assert.ok(
			b
				.cells()
				.every(
					(a) => a.includes("--privileged") && !a.includes("--model") && !a.includes("--collect-flywheel-data"),
				),
		);
		const env = { PI_EMBODIED_RL_PYTHON: PY };
		const replay = b.go(
			["run", good.id, "--seeds", "0-3", "--out", join(b.dir, "run"), "--admit=--include-failures"],
			env,
		);
		assert.equal(replay.status, 0, replay.stderr);
		const r = replay.json();
		assert.deepEqual([r.successes, r.rate, r.not_recorded, r.totals.kept, r.privileged], [3, 0.75, [], 4, true]);
		const kept = b.go(["run", good.id, "--seeds", "kept", "--out", join(b.dir, "kept")], env).json();
		assert.deepEqual([kept.seeds, kept.totals.kept], [[0, 1, 3, 4], 4]);
		const set = readArtifact<any>(b.store, kept.dataset);
		assert.deepEqual(set.parents, [good.id]);
		assert.ok(
			set.body.stages.some((s: any) => s.provider === "expert_privileged" && s.params.include[0] === "privileged"),
		);
		// A failed demonstration is left out unless asked for.
		const without = b.go(["run", good.id, "--seeds", "0-3", "--out", join(b.dir, "run")], env).json();
		assert.deepEqual([without.totals.kept, without.totals.excluded], [3, { "outcome/failure": 1 }]);
		assert.equal(b.cells().length, 6 + 4 + 4, "the same command again runs nothing");
	},
);

test("an expert below the rate is stored and not run; a lost episode is named", { skip: !numpy }, () => {
	const b = bench();
	const id = b.go(["import", b.program("# solve 0"), "--robot", "robosuite"]).json().id;
	const weak = b.go(["verify", id, "--seeds", "0,1", "--out", join(b.dir, "v")]);
	assert.equal(weak.status, 1);
	assert.equal(weak.json().body.verification.usable, false);
	assert.match(
		b.go(["run", weak.json().id, "--seeds", "0", "--out", join(b.dir, "r")]).stderr,
		/not usable: 1 of 2 seeds/,
	);
	const lost = b.go(["import", b.program("# solve 0 1\n# lost 1", "q.py"), "--robot", "robosuite"]).json().id;
	const fine = b.go(["verify", lost, "--seeds", "0,1", "--out", join(b.dir, "w")]).json().id;
	const r = b.go(["run", fine, "--seeds", "0,1", "--out", join(b.dir, "x")], { PI_EMBODIED_RL_PYTHON: PY });
	assert.equal(r.status, 0, r.stderr);
	assert.deepEqual(r.json().not_recorded, [1]);
	assert.match(r.stderr, /no raw episode for seed 1/);
	assert.match(b.go(["run", fine, "--seeds", "1", "--out", join(b.dir, "y")]).stderr, /no seed left a raw episode/);
});

test("generate: each attempt is run on seeds no earlier one saw, and the first usable one ends it", () => {
	const b = bench();
	const replies = join(b.dir, "replies");
	mkdirSync(replies);
	writeFileSync(join(replies, "0.md"), "I would lift it.");
	writeFileSync(join(replies, "1.md"), "```python\n# solve 3\nopen_gripper()\n```");
	writeFileSync(join(replies, "2.md"), "```python\n# solve 4 5\nopen_gripper()\n```");
	writeFileSync(join(replies, "3.md"), "```python\n# solve 6 7\nopen_gripper()\n```");
	const out = join(b.dir, "g");
	const line = [
		"generate",
		"--robot",
		"robosuite",
		"--task",
		"Lift",
		"--tier",
		"high",
		"--instruction",
		"lift it",
		"--episodes",
		"2",
		"--out",
		out,
		"--proposals",
		replies,
	];
	const r = b.go([...line, "--corrections", "3"]);
	assert.equal(r.status, 0, r.stderr);
	const gen = r.json();
	assert.deepEqual(
		gen.attempts.map((a: any) => [a.error, a.rate]),
		[
			["the reply holds no fenced Python block", null],
			[null, 0.5],
			[null, 1],
		],
	);
	assert.deepEqual(
		b.cells().map((a) => a[a.indexOf("--seed") + 1]),
		["2", "3", "4", "5"],
	);
	const got = readArtifact<any>(b.store, gen.expert);
	assert.deepEqual(got.body.verification.seeds, [4, 5]);
	assert.deepEqual([got.produced_by.params.source, got.produced_by.params.attempt], ["files", 2]);
	assert.match(b.go(line).stderr, /already exists/);
	const none = b.go([...line.map((a) => (a === out ? join(b.dir, "h") : a)), "--corrections", "1"]);
	assert.equal(none.status, 1);
	assert.equal(none.json().expert, null);
});

test("generate asks a model with what its last program's runs showed", () => {
	const b = bench();
	const asked = join(b.dir, "ask.sh");
	writeFileSync(
		asked,
		`#!/bin/sh\nfor a; do p=$a; done\nn=$(ls ${b.dir}/asked-* 2>/dev/null | wc -l | tr -d ' ')\nprintf '%s' "$p" > ${b.dir}/asked-$n\nprintf '\`\`\`python\\n# solve %s\\nopen_gripper()\\n\`\`\`\\n' "$n"\n`,
	);
	chmodSync(asked, 0o755);
	const r = b.go([
		"generate",
		"--robot",
		"robosuite",
		"--task",
		"Lift",
		"--tier",
		"high",
		"--instruction",
		"lift it",
		"--episodes",
		"1",
		"--seed",
		"1",
		"--out",
		join(b.dir, "g"),
		"--model",
		"m/x",
		"--pi",
		asked,
		"--reference",
		"stack",
	]);
	// Attempt 0 solves seed 0 and is run on 1; attempt 1 solves 1 and is run on 2; attempt 2 solves 2, run on 3.
	assert.equal(r.status, 1, r.stderr);
	assert.equal(r.json().attempts.length, 3);
	const second = readFileSync(join(b.dir, "asked-1"), "utf8");
	assert.match(second, /another task \(stack\.py\)/);
	assert.match(
		second,
		/# solve 0\nopen_gripper\(\)[\s\S]*It solved 0 of 1 seeds\.\n\nSeed 1: .*no grasp\n[\s\S]*printed: seen/,
	);
	const same = b.go([
		"generate",
		"--robot",
		"robosuite",
		"--task",
		"Stack",
		"--tier",
		"high",
		"--instruction",
		"x",
		"--out",
		join(b.dir, "s"),
		"--model",
		"m/x",
		"--reference",
		"stack",
	]);
	assert.match(same.stderr, /solves this very task/);
});

test("the launcher refuses what a command does not read", () => {
	const b = bench();
	const stored = writeArtifact(
		b.store,
		expertRecord(expertBody({ robot: "metaworld", task: { task: "reach-v3" }, tier: "low", source: "x\n" })),
	).record;
	const ok = { ...stored.body, verification: verify([ran(0, true)]) };
	const usable = writeArtifact(b.store, expertRecord(ok)).record;
	const goals = join(b.dir, "goals.json");
	writeFileSync(goals, JSON.stringify([{ pick: "red cube" }]));
	const made = b.go(["goals", goals, "--robot", "robosuite", "--task", "Lift", "--tier", "high", "--", "--touch"]);
	assert.deepEqual(made.json().body.args, ["--touch"]);
	for (const [args, why] of [
		[[], /usage:/],
		[["constructor"], /usage:/],
		[["verify"], /usage:/],
		[["verify", stored.id, "--seeds", "0", "--out", b.dir, "--robot", "libero"], /verify takes no --robot/],
		[["verify", stored.id, "--seeds", "0", "--out", b.dir, "--", "--touch"], /takes no pi flags/],
		[["verify", stored.id, "--seeds", "0", "--out", b.dir, "--min-rate", "0"], /--min-rate must be/],
		[["import", "lift", "--robot", "robosuite", "--", "--model=x"], /is set by the expert's record/],
		[["run", usable.id, "--seeds", "0", "--out", b.dir], /metaworld's env server does not hand/],
		[
			["generate", "--robot", "robosuite", "--task", "Lift", "--tier", "high", "--instruction", "x", "--out", b.dir],
			/name one proposer/,
		],
	] as const)
		assert.match(b.go([...args]).stderr, why, args.join(" "));
	assert.equal(b.cells().length, 0);
});
