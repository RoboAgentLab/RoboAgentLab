import assert from "node:assert/strict";
import { spawnSync } from "node:child_process";
import { chmodSync, cpSync, existsSync, mkdirSync, mkdtempSync, readFileSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import test from "node:test";
import { fileURLToPath } from "node:url";
import { loadRegistry, moduleOf } from "../src/infra/modules/index.ts";
import { revisionPrompt } from "../src/infra/symbolic.ts";
import {
	addTampResult,
	newTampAccount,
	type RefinedResult,
	type Skeleton,
	type TampAccount,
	tampJobArgs,
	tampModules,
	tampReason,
	tampText,
} from "../src/infra/tamp.ts";

const SCRIPT = fileURLToPath(new URL("../src/scripts/symbolic.mjs", import.meta.url));
const SHIPPED = fileURLToPath(
	new URL("../../../services/pi_embodied_services/symbolic/worlds/obstruction", import.meta.url),
);
const pddl = (s: string) => `Here it is.\n\`\`\`pddl\n${s}\n\`\`\`\n`;

/** The launcher with a HOME of the test's own: nothing it starts may touch the user's. */
function run(home: string, args: string[]) {
	const r = spawnSync(process.execPath, [SCRIPT, ...args], {
		encoding: "utf8",
		env: { ...process.env, HOME: home, PI_CODING_AGENT_DIR: join(home, ".pi", "agent") },
	});
	return { status: r.status, out: r.stdout, err: r.stderr };
}

function tmp(t: { after: (f: () => void) => void }) {
	const d = mkdtempSync(join(tmpdir(), "tamp-"));
	t.after(() => rmSync(d, { recursive: true, force: true }));
	return d;
}

function proposals(d: string, replies: string[]) {
	const p = join(d, "proposals");
	mkdirSync(p, { recursive: true });
	for (const [k, r] of replies.entries()) writeFileSync(join(p, `${k}.md`), r);
	return p;
}

const FAILED: Skeleton = {
	index: 0,
	plan: ["(pick a side)", "(place a target)"],
	expanded: 2,
	status: "failed",
	samples: 17,
	backtracks: 1,
	steps: [
		{ index: 0, step: "(pick a side)", samples: 1, failures: {} },
		{ index: 1, step: "(place a target)", samples: 16, failures: { "a would overlap o1": 16 } },
	],
	stuck_at: 1,
	step: "(place a target)",
	reason: "none of 16 samples worked (a would overlap o1: 16)",
	stopped: null,
	forbidden: { step: "(place a target)", facts: ["(holding a)", "(on o1 target)"] },
};
const RESULT: RefinedResult = {
	world: "w",
	goal: "given",
	seed: 3,
	budgets: { samples: 16, max_samples: 2000, skeletons: 16, timeout: 60, search: "bfs", max_nodes: 200000 },
	status: "solved",
	error: null,
	skeletons: [
		FAILED,
		{ ...FAILED, index: 1, status: "refined", stuck_at: null, step: null, reason: null, forbidden: null },
	],
	plan: [
		{ step: "(pick a side)", params: {} },
		{ step: "(place a target)", params: { x: 4.1, y: 2.2 } },
	],
	samples: 24,
	expanded: 9,
	goal_met: false,
	violations: [],
	final_facts: ["(handempty)"],
	final_state: { holding: null },
	seconds: 0.004,
	sha256: { "domain.pddl": "d", "world.pddl": "w", "state.json": "s", "refiners.py": "r", given: "g", problem: "p" },
};
const failed = (over: Partial<RefinedResult>): RefinedResult => ({
	...RESULT,
	status: "infeasible",
	plan: [],
	goal_met: null,
	violations: null,
	skeletons: [FAILED],
	error: "none of the 1 skeletons the planner has could be refined",
	...over,
});

test("the job's arguments: the bilevel search's flags as given, bfs unless named, and what is refused", () => {
	assert.deepEqual(tampJobArgs({}), { args: ["--search", "bfs"] });
	assert.deepEqual(
		tampJobArgs({ seed: "0", samples: "4", "max-samples": "90", skeletons: "2", "max-nodes": "7", timeout: "1.5", search: "gbfs", "trust-refiners": "/w", write: "goal" }), // biome-ignore format: one call
		{ args: ["--seed", "0", "--samples", "4", "--max-samples", "90", "--skeletons", "2", "--max-nodes", "7", "--timeout", "1.5", "--search", "gbfs", "--trust-refiners", "/w"] }, // biome-ignore format: one list
	);
	const error = (v: Record<string, string>) => (tampJobArgs(v) as { error: string }).error;
	assert.equal(error({ seed: "-1" }), "--seed must be a whole number >= 0, not -1");
	assert.equal(error({ seed: "1.5" }), "--seed must be a whole number >= 0, not 1.5");
	assert.equal(
		error({ seed: "99999999999999999999" }),
		"--seed must be a whole number >= 0, not 99999999999999999999",
	);
	for (const name of ["samples", "max-samples", "skeletons", "max-nodes"])
		assert.equal(error({ [name]: "0" }), `--${name} must be a whole number >= 1, not 0`);
	assert.equal(error({ timeout: "0" }), "--timeout must be > 0, not 0");
	assert.equal(error({ timeout: "soon" }), "--timeout must be > 0, not soon");
	assert.equal(error({ search: "astar" }), "--search must be gbfs or bfs, not astar");
	assert.equal(
		error({ write: "problem" }),
		"--tamp plans a goal from the world's own state: --write problem is not for it",
	);
	assert.equal(error({ "trust-refiners": " " }), "--trust-refiners names the world's folder");
});

test("a run lists the world, the planner and the bilevel search once a job ran, and act/symbolic only when a writer wrote the goal", () => {
	assert.deepEqual(tampModules({ kind: "world" }, true), ["env/mock", "exec/pddl", "exec/tamp:bilevel"]);
	for (const w of [{ kind: "model", model: "p/m" } as const, { kind: "files", dir: "/p" } as const]) {
		assert.deepEqual(tampModules(w, true), ["act/symbolic", "env/mock", "exec/pddl", "exec/tamp:bilevel"]);
		// Until a job ran only the world was used, whoever the writer is.
		assert.deepEqual(tampModules(w, false), ["env/mock"]);
	}
	assert.deepEqual(tampModules({ kind: "world" }, false), ["env/mock"]);
	// What a record lists is in the registry and not planned.
	const state = new Map(loadRegistry().map((m) => [m.id, m.state]));
	for (const ref of tampModules({ kind: "files", dir: "/p" }, true))
		assert.notEqual(state.get(moduleOf(ref)) ?? "planned", "planned", ref);
	assert.equal(state.get("exec/tamp"), "partial");
});

function addedTo(r: RefinedResult): TampAccount {
	const a = newTampAccount("w", null, { kind: "world" });
	addTampResult(a, 0, r);
	return a;
}

test("a failed refinement is told to the writer as the planner's and the world's reason; the goal's verdict never is", () => {
	assert.equal(tampReason(RESULT), null);
	assert.equal(tampReason({ ...RESULT, goal_met: false, violations: ["a and o1 overlap"] }), null);
	const one = tampReason(failed({}));
	assert.equal(
		one,
		"it found the plan (pick a side) (place a target), but step 2, (place a target), failed in the world: none of 16 samples worked (a would overlap o1: 16).",
	);
	const longer = { ...FAILED, index: 1, plan: ["(pick o1 target)", "(place o1 side)"], stuck_at: 0, step: "(pick o1 target)", reason: "none of 1 samples worked (o1 is out of reach: 1)" }; // biome-ignore format: one object
	assert.equal(
		tampReason(failed({ skeletons: [FAILED, longer] })),
		"it found 2 plans and none could be carried out in the world; the last was (pick o1 target) (place o1 side), but step 1, (pick o1 target), failed in the world: none of 1 samples worked (o1 is out of reach: 1).",
	);
	// A budget ended the job: the writer gets the job's own words, whatever the last skeleton stuck at.
	for (const error of [
		"none of the first 2 skeletons could be refined; the last, (pick o1 target) (place o1 side), stuck at step 1, (pick o1 target): none of 1 samples worked (o1 is out of reach: 1)",
		"no refined plan within 2 s",
		"the planner found no skeleton within 7 expanded states or the 60 s",
	])
		assert.equal(tampReason(failed({ status: "limit", skeletons: [FAILED, longer], error })), `${error}.`);
	const capped = { ...FAILED, stuck_at: null, step: null, reason: null, forbidden: null, stopped: "the skeleton's 6 samples (--max-samples) were used up" }; // biome-ignore format: one object
	const cap = "the skeleton's 6 samples (--max-samples) were used up before (pick a side) (place a target) was refined or given up"; // biome-ignore format: one string
	assert.equal(tampReason(failed({ status: "limit", skeletons: [capped], error: cap })), `${cap}.`);
	assert.doesNotMatch(tampText(addedTo(failed({ status: "limit", skeletons: [capped], error: cap }))), /in the world/);
	assert.equal(
		tampReason(
			failed({ status: "unsolvable", skeletons: [], error: "no plan reaches this goal from this initial state" }),
		),
		"no plan reaches this goal from this initial state.",
	);
	assert.equal(
		tampReason(failed({ status: "invalid", skeletons: [], error: "goal: nowhere is not an object" })),
		"it could not read the PDDL: goal: nowhere is not an object",
	);
	// The sentence goes where symbolic.ts's own reasons go.
	assert.match(
		revisionPrompt("FIRST", "(:goal (on a target))", one ?? ""),
		/\nThe planner answered: it found the plan .* failed in the world: none of 16 samples worked/,
	);
});

test("the account: attempts with their skeletons, the refined plan, the verdict, budgets, digests and modules", () => {
	const a = newTampAccount("w", "Put a on the target.", { kind: "files", dir: "/p" });
	// No job ran yet: the record says so by seed, budgets and digests, and lists none of the job's modules.
	assert.deepEqual(a.composition, { modules: ["env/mock"] });
	assert.deepEqual([a.seed, a.budgets, a.sha256], [null, null, null]);
	assert.equal(a.success, false);
	// A reply the job could not read ends it before the planner and the search: still none of their modules.
	const unread = newTampAccount("w", null, { kind: "files", dir: "/p" });
	addTampResult(unread, 0, failed({ status: "invalid", skeletons: [], error: "goal: nowhere is not an object" }));
	assert.deepEqual(unread.composition, { modules: ["env/mock"] });
	const why = addTampResult(a, 0, failed({}));
	assert.deepEqual(a.composition, { modules: ["act/symbolic", "env/mock", "exec/pddl", "exec/tamp:bilevel"] });
	assert.deepEqual(addedTo(failed({})).composition, { modules: ["env/mock", "exec/pddl", "exec/tamp:bilevel"] });
	assert.match(why ?? "", /^it found the plan /);
	assert.equal(a.ran, null);
	assert.equal(a.plan, null);
	assert.equal(a.success, false);
	assert.equal(addTampResult(a, 1, RESULT), null);
	assert.deepEqual(
		a.attempts.map((t) => [t.index, t.status, t.plan_length, t.samples, t.skeletons.length, t.goal_met]),
		[
			[0, "infeasible", null, 24, 1, null],
			[1, "solved", 2, 24, 2, false],
		],
	);
	assert.deepEqual(a.attempts[0].skeletons[0].steps[1], FAILED.steps[1]);
	assert.equal(a.attempts[1].error, null);
	assert.deepEqual([a.attempts[1].given_sha256, a.attempts[1].problem_sha256], ["g", "p"]);
	assert.equal(a.ran, 1);
	assert.deepEqual(a.plan, RESULT.plan);
	assert.deepEqual(a.final_state, { holding: null });
	assert.deepEqual([a.seed, a.budgets, a.seconds], [3, RESULT.budgets, 0.008]);
	assert.deepEqual(a.sha256, { "domain.pddl": "d", "world.pddl": "w", "state.json": "s", "refiners.py": "r" });
	// The plan ran, but the world's goal does not hold on what it left: recorded, and no success.
	assert.deepEqual([a.goal_met, a.violations, a.success], [false, [], false]);
	const met = (over: Partial<RefinedResult>) => {
		const b = newTampAccount("w", null, { kind: "world" });
		addTampResult(b, 0, { ...RESULT, goal_met: true, ...over });
		return b;
	};
	assert.equal(met({}).success, true);
	assert.equal(met({ violations: ["a and o1 overlap"] }).success, false);
	assert.match(
		tampText(met({ violations: ["a and o1 overlap"] })),
		/met the world's goal; the state it left is not one of the world: a and o1 overlap$/,
	);
	assert.equal(
		tampText(a),
		[
			"attempt 0: infeasible, 1 skeleton(s), 24 samples (it found the plan (pick a side) (place a target), but step 2, (place a target), failed in the world: none of 16 samples worked (a would overlap o1: 16).)",
			"attempt 1: solved, 2 skeleton(s), 24 samples, 2 steps, world goal not met",
			"  (pick a side)",
			'  (place a target) {"x":4.1,"y":2.2}',
			"w: the refined plan of attempt 1 (2 steps) did not meet the world's goal",
		].join("\n"),
	);
});

test("the launcher plans the obstruction world's own goal with no writer and records the run", (t) => {
	const d = tmp(t);
	const r = run(d, [join(d, "run"), "--world", "obstruction", "--tamp", "--seed", "5"]);
	assert.equal(r.status, 0, r.err);
	const a: TampAccount = JSON.parse(readFileSync(join(d, "run", "tamp.json"), "utf8"));
	assert.deepEqual(JSON.parse(r.out), a);
	assert.deepEqual(a.writer, { kind: "world" });
	assert.equal(a.task, "Put block a on the target.");
	assert.deepEqual(a.composition, { modules: ["env/mock", "exec/pddl", "exec/tamp:bilevel"] });
	assert.deepEqual([a.ran, a.goal_met, a.violations, a.success, a.seed], [0, true, [], true, 5]);
	assert.deepEqual(a.budgets, {
		samples: 16,
		max_samples: 2000,
		skeletons: 16,
		timeout: 60,
		search: "bfs",
		max_nodes: 200000,
	});
	const [t0] = a.attempts;
	assert.deepEqual(
		t0.skeletons.map((s) => s.status),
		["failed", "failed", "failed", "refined"],
	);
	assert.equal(t0.skeletons[0].steps[1].failures["a would overlap o1"], 16);
	assert.deepEqual(t0.skeletons[0].forbidden?.step, "(place a target)");
	assert.equal(t0.given_sha256, null);
	assert.deepEqual(a.plan?.map((s) => s.step), ["(pick o1 target)", "(place o1 side)", "(pick o2 target)", "(place o2 side)", "(pick a side)", "(place a target)"]); // biome-ignore format: one list
	const at = a.plan?.at(-1)?.params as { x: number; y: number };
	assert.ok(at.x >= 4 && at.x <= 4.4 && at.y >= 2 && at.y <= 2.4, JSON.stringify(at));
	assert.deepEqual(Object.keys(a.sha256 ?? {}).sort(), ["domain.pddl", "refiners.py", "state.json", "world.pddl"]);
	assert.ok(Object.values(a.sha256 ?? {}).every((h) => /^[0-9a-f]{64}$/.test(h)));
	// The job's own files, and no writer's: nothing was asked.
	assert.ok(existsSync(join(d, "run", "0", "tamp", "refined.json")));
	assert.ok(!existsSync(join(d, "run", "0", "prompt.md")) && !existsSync(join(d, "run", "0", "given.pddl")));
	assert.ok(!existsSync(join(d, "run", "symbolic.json")) && !existsSync(join(d, ".pi")));
	// A second run with the seed is the same run, the seconds apart.
	const again = run(d, [join(d, "again"), "--world", "obstruction", "--tamp", "--seed", "5"]);
	const b: TampAccount = JSON.parse(again.out);
	const timeless = (x: TampAccount) => ({ ...x, seconds: 0, attempts: x.attempts.map((y) => ({ ...y, seconds: 0 })) });
	assert.deepEqual(timeless(b), timeless(a));
	assert.match(run(d, [join(d, "run"), "--world", "obstruction", "--tamp"]).err, /tamp\.json already exists/);
});

test("a goal that cannot be refined is recorded with the world's reason, a reply without PDDL is refused, and the next goal runs", (t) => {
	const d = tmp(t);
	const world = shortReach(d);
	const p = proposals(d, [
		pddl("(:goal (on o1 side))"),
		"no block here",
		pddl("(:goal (and (on o2 side) (handempty)))"),
	]);
	const r = run(d, [
		join(d, "run"),
		"--world",
		world,
		"--tamp",
		"--trust-refiners",
		world,
		"--proposals",
		p,
		"--text",
	]);
	assert.equal(r.status, 0, r.err);
	const a: TampAccount = JSON.parse(readFileSync(join(d, "run", "tamp.json"), "utf8"));
	assert.deepEqual(
		a.attempts.map((x) => x.status),
		["infeasible", "refused", "solved"],
	);
	assert.match(
		a.attempts[0].error ?? "",
		/^it found \d+ plans and none could be carried out in the world; the last was .*, but step \d, \(pick (o1 target|a side)\), failed in the world: none of \d+ samples worked \((o1|a) is out of reach: \d+\)\.$/,
	);
	// The job said nothing of the operator's goal. (What a writer is sent is checked with a model, below.)
	const second = readFileSync(join(d, "run", "0", "tamp", "refined.json"), "utf8");
	assert.equal(JSON.parse(second).goal_met, null);
	assert.deepEqual([a.attempts[1].skeletons, a.attempts[1].samples, a.attempts[1].given_sha256], [[], null, null]);
	assert.deepEqual(a.composition.modules, ["act/symbolic", "env/mock", "exec/pddl", "exec/tamp:bilevel"]);
	// The writer's goal was reached, the operator's was not: recorded, and no reason to write again.
	assert.deepEqual([a.ran, a.goal_met, a.success], [2, false, false]);
	assert.match(r.out, /attempt 2: solved, 1 skeleton\(s\), \d+ samples, 2 steps, world goal not met\n/);
	assert.match(r.out, /world: the refined plan of attempt 2 \(2 steps\) did not meet the world's goal$/m);
});

/** A copy of the shipped world whose hand reaches o2 only: o1 and a cannot be picked up, whatever is moved first. */
function shortReach(d: string) {
	const world = join(d, "world");
	cpSync(SHIPPED, world, { recursive: true });
	const state = JSON.parse(readFileSync(join(world, "state.json"), "utf8"));
	state.reach = { base: [9, 1], radius: 4 };
	writeFileSync(join(world, "state.json"), JSON.stringify(state));
	return world;
}

test("the model that wrote a goal no plan could be refined for is sent the world's reason in its next prompt", (t) => {
	const d = tmp(t);
	const world = shortReach(d);
	const asked = join(d, "asked");
	mkdirSync(asked);
	// The stand-in model keeps every prompt it was given; it corrects its goal only when it is told what the planner answered.
	const pi = join(d, "pi.cjs");
	writeFileSync(
		pi,
		`#!/usr/bin/env node
const fs = require("node:fs");
const prompt = process.argv.at(-1);
const n = fs.readdirSync(${JSON.stringify(asked)}).length;
fs.writeFileSync(${JSON.stringify(asked)} + "/" + n + ".txt", prompt);
process.stdout.write("\`\`\`pddl\\n" + (prompt.includes("The planner answered") ? "(:goal (and (on o2 side) (handempty)))" : "(:goal (on o1 side))") + "\\n\`\`\`\\n");
`,
	);
	chmodSync(pi, 0o755);
	const out = join(d, "run");
	const r = run(d, [out, "--world", world, "--tamp", "--trust-refiners", world, "--model", "m/x", "--pi", pi]);
	assert.equal(r.status, 0, r.err);
	const a: TampAccount = JSON.parse(r.out);
	assert.deepEqual(
		a.attempts.map((x) => x.status),
		["infeasible", "solved"],
	);
	const why = a.attempts[0].error ?? "";
	assert.match(why, /^it found \d+ plans and none could be carried out in the world; .* failed in the world: none of/);
	const first = readFileSync(join(asked, "0.txt"), "utf8");
	const second = readFileSync(join(asked, "1.txt"), "utf8");
	assert.ok(!first.includes("The planner answered"));
	// What the model was sent the second time: its own goal, then the sentence the record holds for attempt 0.
	assert.ok(
		second.endsWith(
			`## Your previous answer\n\`\`\`pddl\n(:goal (on o1 side))\n\`\`\`\n\nThe planner answered: ${why}\nWrite the whole block again, corrected.`,
		),
		second,
	);
	assert.ok(second.startsWith(first));
	assert.equal(readFileSync(join(out, "1", "prompt.md"), "utf8"), `${second}\n`);
	// The operator's goal is in neither prompt.
	assert.match(readFileSync(join(world, "world.pddl"), "utf8"), /\(:goal \(and \(on a target\) /);
	for (const p of [first, second]) assert.ok(!p.includes("(on a target)"), p);
	assert.ok(!existsSync(join(d, ".pi")));
});

test("a job the sample cap ended is a limit: the writer gets the job's words, and no step is said to have failed", (t) => {
	const d = tmp(t);
	const p = proposals(d, [pddl("(:goal (on a target))")]);
	const r = run(d, [join(d, "run"), "--world", "obstruction", "--tamp", "--max-samples", "6", "--proposals", p]);
	assert.equal(r.status, 1, r.err);
	const a: TampAccount = JSON.parse(r.out);
	const [t0] = a.attempts;
	assert.equal(t0.status, "limit");
	assert.equal(
		t0.error,
		"the skeleton's 6 samples (--max-samples) were used up before (pick a side) (place a target) was refined or given up.",
	);
	assert.equal(t0.skeletons.length, 1);
	const { stuck_at, step, reason, stopped, forbidden, samples } = t0.skeletons[0];
	assert.deepEqual(
		[stuck_at, step, reason, stopped, forbidden, samples],
		[null, null, null, "the skeleton's 6 samples (--max-samples) were used up", null, 6],
	);
	assert.equal(a.budgets?.max_samples, 6);
	// The skeleton budget, with a last skeleton that did stick at a step: still the job's words, as the job put them.
	const few = run(d, [join(d, "few"), "--world", "obstruction", "--tamp", "--skeletons", "2", "--proposals", p]);
	assert.equal(few.status, 1, few.err);
	const [f0] = (JSON.parse(few.out) as TampAccount).attempts;
	const job = JSON.parse(readFileSync(join(d, "few", "0", "tamp", "refined.json"), "utf8"));
	assert.equal(f0.status, "limit");
	assert.equal(f0.skeletons.at(-1)?.stuck_at, 3);
	assert.match(job.error, /^none of the first 2 skeletons could be refined; the last, .*, stuck at step 4, /);
	assert.equal(f0.error, `${job.error}.`);
});

test("a run whose job never started lists the world alone, as its seed, budgets and digests are null", (t) => {
	const d = tmp(t);
	mkdirSync(join(d, "none"));
	for (const [name, p, statuses] of [
		["empty", join(d, "none"), []],
		["refused", proposals(d, ["no block here"]), ["refused"]],
	] as const) {
		const r = run(d, [join(d, name), "--world", "obstruction", "--tamp", "--proposals", p]);
		assert.equal(r.status, 1, r.err);
		const a: TampAccount = JSON.parse(readFileSync(join(d, name, "tamp.json"), "utf8"));
		assert.deepEqual(
			a.attempts.map((x) => x.status),
			statuses,
		);
		assert.deepEqual(a.composition, { modules: ["env/mock"] });
		assert.deepEqual([a.seed, a.budgets, a.sha256, a.ran], [null, null, null, null]);
	}
});

test("a folder that holds a run of either kind, or an attempt's folder, is refused and left as it was", (t) => {
	const d = tmp(t);
	const p = proposals(d, [pddl("(:goal (and (on o1 side) (handempty)))")]);
	const symbolic = ["--world", "obstruction", "--proposals", p];
	const bilevel = [...symbolic, "--tamp"];
	const files = (dir: string) => ["prompt.md", "reply.md", "given.pddl"].map((f) => [f, existsSync(join(dir, "0", f)) ? readFileSync(join(dir, "0", f), "utf8") : null]); // biome-ignore format: one line
	// A symbolic run first, then the bilevel search into its folder.
	const s = join(d, "s");
	assert.equal(run(d, [s, ...symbolic]).status, 0);
	const kept = [files(s), readFileSync(join(s, "symbolic.json"), "utf8")];
	writeFileSync(join(p, "0.md"), pddl("(:goal (and (on o2 side) (handempty)))"));
	const over = run(d, [s, ...bilevel]);
	assert.equal(over.status, 1);
	assert.match(over.err, /symbolic\.json already exists: a run never overwrites another's/);
	assert.deepEqual([files(s), readFileSync(join(s, "symbolic.json"), "utf8")], kept);
	assert.ok(!existsSync(join(s, "tamp.json")) && !existsSync(join(s, "0", "tamp")));
	// The other order.
	const b = join(d, "b");
	assert.equal(run(d, [b, ...bilevel]).status, 0);
	const given = readFileSync(join(b, "0", "given.pddl"), "utf8");
	writeFileSync(join(p, "0.md"), pddl("(:goal (and (on o1 side) (handempty)))"));
	const under = run(d, [b, ...symbolic]);
	assert.equal(under.status, 1);
	assert.match(under.err, /tamp\.json already exists: a run never overwrites another's/);
	assert.equal(readFileSync(join(b, "0", "given.pddl"), "utf8"), given);
	assert.ok(!existsSync(join(b, "symbolic.json")) && !existsSync(join(b, "0", "plan")));
	// A run that was cut short left an attempt's folder and no record: still not this run's to write into.
	const c = join(d, "c");
	mkdirSync(join(c, "0"), { recursive: true });
	writeFileSync(join(c, "0", "given.pddl"), "kept\n");
	for (const args of [symbolic, bilevel]) {
		const cut = run(d, [c, ...args]);
		assert.equal(cut.status, 1);
		assert.match(cut.err, /c\/0 already exists: a run never overwrites another's/);
	}
	assert.equal(readFileSync(join(c, "0", "given.pddl"), "utf8"), "kept\n");
	// The other kind's record takes the folder by itself, whether or not an attempt got as far as a folder.
	for (const [name, held, args] of [
		["os", "symbolic.json", bilevel],
		["ot", "tamp.json", symbolic],
	] as const) {
		mkdirSync(join(d, name));
		writeFileSync(join(d, name, held), "{}\n");
		const other = run(d, [join(d, name), ...args]);
		assert.equal(other.status, 1);
		assert.ok(other.err.includes(`${name}/${held} already exists: a run never overwrites another's`), other.err);
		assert.ok(!existsSync(join(d, name, "0")));
	}
	// Other files in the folder do not take it.
	const e = join(d, "e");
	mkdirSync(e);
	writeFileSync(join(e, "notes.md"), "");
	assert.equal(run(d, [e, ...bilevel]).status, 0);
});

test("the launcher refuses what the bilevel search cannot take, before it writes anything", (t) => {
	const d = tmp(t);
	const out = join(d, "run");
	const world = join(d, "world");
	cpSync(SHIPPED, world, { recursive: true });
	const err = (...args: string[]) => {
		const r = run(d, [out, ...args]);
		assert.equal(r.status, 1, args.join(" "));
		assert.ok(!existsSync(out), args.join(" "));
		return r.err;
	};
	assert.match(
		err("--world", "obstruction", "--seed", "1", "--proposals", d),
		/--seed is the bilevel search's: it needs --tamp/,
	);
	assert.match(
		err("--world", "obstruction", "--trust-refiners", world, "--proposals", d),
		/--trust-refiners is the bilevel search's/,
	);
	assert.match(err("--world", "obstruction"), /name one writer/);
	assert.match(err("--world", "obstruction", "--tamp", "--model", "p/m", "--proposals", d), /name one writer/);
	assert.match(err("--world", "obstruction", "--tamp", "--attempts", "2"), /--attempts is the writer's/);
	assert.match(
		err("--world", "obstruction", "--tamp", "--samples", "0"),
		/--samples must be a whole number >= 1, not 0/,
	);
	assert.match(
		err("--world", "obstruction", "--tamp", "--write", "problem", "--proposals", d),
		/--write problem is not for it/,
	);
	assert.match(err("--world", "blocks", "--tamp"), /blocks has no state\.json: it is a symbolic world only/);
	// A folder's refiners run only when the operator names the folder again, and never from a run's folder.
	assert.match(err("--world", world, "--tamp"), /name the folder again with --trust-refiners/);
	assert.match(err("--world", world, "--tamp", "--trust-refiners", d), /--trust-refiners names .*, but the world is /);
	writeFileSync(join(d, "reply.md"), "");
	assert.match(
		err("--world", world, "--tamp", "--trust-refiners", world),
		/is in a run's folder \(.* holds reply\.md\)/,
	);
});
