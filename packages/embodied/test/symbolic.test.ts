import assert from "node:assert/strict";
import { spawnSync } from "node:child_process";
import {
	chmodSync,
	copyFileSync,
	mkdirSync,
	mkdtempSync,
	readFileSync,
	rmSync,
	symlinkSync,
	writeFileSync,
} from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import test from "node:test";
import { fileURLToPath } from "node:url";
import {
	attemptOf,
	attemptReason,
	extractPddl,
	type PlanResult,
	revisionPrompt,
	type SymbolicAccount,
	symbolicPrompt,
	type WorldDescription,
} from "../src/infra/symbolic.ts";

const SCRIPT = fileURLToPath(new URL("../src/scripts/symbolic.mjs", import.meta.url));
const pddl = (s: string) => `Here it is.\n\`\`\`pddl\n${s}\n\`\`\`\n`;
const KITCHEN_GOAL =
	"(:goal (and (at apple drawer) (at knife drawer) (at spoon drawer) (at cup shelf) (not (open drawer))))";
const WORLD: WorldDescription = {
	world: "w",
	dir: "/w",
	domain_name: "kitchen",
	domain: "(define (domain kitchen) ...)",
	objects: { apple: "item", drawer: "drawer" },
	facts: ["(at apple counter)", "(handempty)"],
	task: "Put the apple away.",
};

function run(args: string[], env: Record<string, string> = {}) {
	const r = spawnSync(process.execPath, [SCRIPT, ...args], { encoding: "utf8", env: { ...process.env, ...env } });
	return { status: r.status, out: r.stdout, err: r.stderr };
}

function tmp(t: { after: (f: () => void) => void }) {
	const d = mkdtempSync(join(tmpdir(), "symbolic-"));
	t.after(() => rmSync(d, { recursive: true, force: true }));
	return d;
}

function proposals(d: string, replies: string[]) {
	const p = join(d, "proposals");
	mkdirSync(p, { recursive: true });
	for (const [k, r] of replies.entries()) writeFileSync(join(p, `${k}.md`), r);
	return p;
}

test("the prompt shows the domain, objects, facts and instruction, and asks for a goal or a whole problem", () => {
	const g = symbolicPrompt(WORLD, "Put the apple away.", "goal");
	assert.match(g, /## Domain\n```pddl\n\(define \(domain kitchen\) \.\.\.\)\n```/);
	assert.match(g, /## Objects\napple - item\ndrawer - drawer\n/);
	assert.match(g, /## Facts that hold now\n\(at apple counter\)\n\(handempty\)\n/);
	assert.match(g, /## Instruction\nPut the apple away\.\n\nWrite the goal .* one \(:goal \.\.\.\) form/);
	assert.match(
		symbolicPrompt(WORLD, "x", "problem"),
		/Write the whole problem: \(define \(problem <name>\) \(:domain kitchen\)/,
	);
	const r = revisionPrompt(g, "(:goal (at apple sink))", "it could not read the PDDL: nope");
	assert.ok(r.startsWith(g));
	assert.match(
		r,
		/## Your previous answer\n```pddl\n\(:goal \(at apple sink\)\)\n```\n\nThe planner answered: it could not read the PDDL: nope\n/,
	);
});

test("the reply's last pddl block is the answer; an unmarked block is used only when none is marked", () => {
	assert.deepEqual(extractPddl("```pddl\n(a)\n```\n```pddl\n(b)\n```"), { pddl: "(b)" });
	assert.deepEqual(extractPddl("```pddl\n(a)\n```\n```lisp\n(b)\n```"), { pddl: "(a)" });
	assert.deepEqual(extractPddl("```lisp\n(b)\n```"), { pddl: "(b)" });
	assert.deepEqual(extractPddl("(:goal (a))"), { error: "the reply has no ```pddl block" });
	assert.deepEqual(extractPddl("```pddl\n\n```"), { error: "the reply's ```pddl block is empty" });
	assert.match(
		(extractPddl(`\`\`\`pddl\n${"(p)".repeat(30000)}\n\`\`\``) as { error: string }).error,
		/longer than 65536 bytes/,
	);
});

test("an attempt's reason names what the planner said, and never whether the world's goal was met", () => {
	const base: PlanResult = {
		world: "kitchen",
		mode: "goal",
		search: "gbfs",
		planner: { name: "built-in" },
		status: "solved",
		error: null,
		plan: ["(pick a s)", "(put-in a d)"],
		expanded: 3,
		seconds: 0,
		domain_sha256: "",
		given_sha256: "",
		problem_sha256: "",
		world_run: { executed: 2, failed_at: null, step: null, reason: null, goal_met: false, final_facts: [] },
	};
	assert.equal(attemptReason(base), null);
	assert.deepEqual(attemptOf(0, base), {
		index: 0,
		status: "ran",
		error: null,
		plan_length: 2,
		expanded: 3,
		goal_met: false,
	});
	const failed = {
		...base,
		world_run: {
			...base.world_run!,
			executed: 1,
			failed_at: 1,
			step: "(put-in a d)",
			reason: "these preconditions did not hold: (open d)",
		},
	};
	assert.equal(
		attemptReason(failed),
		"it found the plan (pick a s) (put-in a d), but step 2, (put-in a d), failed in the world: these preconditions did not hold: (open d).",
	);
	assert.equal(attemptOf(1, failed).status, "failed_in_world");
	assert.equal(attemptOf(1, failed).goal_met, null);
	assert.equal(
		attemptReason({ ...base, status: "invalid", error: "x is bad", world_run: null }),
		"it could not read the PDDL: x is bad",
	);
	assert.equal(
		attemptReason({
			...base,
			status: "unsolvable",
			plan: [],
			error: "no plan reaches this goal from this initial state",
			world_run: null,
		}),
		"no plan reaches this goal from this initial state.",
	);
});

test("a goal that cannot be read is revised from the planner's sentence, and the plan that runs is judged by the world", (t) => {
	const d = tmp(t);
	const p = proposals(d, [pddl("(:goal (and (at apple fridge)))"), "I think the goal is clear.", pddl(KITCHEN_GOAL)]);
	const r = run([join(d, "run"), "--world", "kitchen", "--proposals", p, "--text"]);
	assert.equal(r.status, 0, r.err);
	assert.equal(
		r.out,
		"attempt 0: invalid (it could not read the PDDL: problem :goal: fridge in (at apple fridge) is not an object or constant)\n" +
			"attempt 1: refused (the reply has no ```pddl block)\n" +
			"attempt 2: ran, 8 steps, world goal met\n" +
			"kitchen: the plan of attempt 2 (8 steps) met the world's goal\n",
	);
	const a: SymbolicAccount = JSON.parse(readFileSync(join(d, "run", "symbolic.json"), "utf8"));
	assert.equal(a.ran, 2);
	assert.equal(a.goal_met, true);
	assert.equal(a.plan?.at(-1), "(close-drawer drawer)");
	assert.deepEqual(a.planner, { name: "built-in" });
	assert.equal(
		a.task,
		readFileSync(
			fileURLToPath(
				new URL("../../../services/pi_embodied_services/symbolic/worlds/kitchen/task.md", import.meta.url),
			),
			"utf8",
		).trim(),
	);
	assert.equal(readFileSync(join(d, "run", "2", "given.pddl"), "utf8"), `${KITCHEN_GOAL}\n`);
	const job = JSON.parse(readFileSync(join(d, "run", "2", "plan", "plan.json"), "utf8"));
	assert.equal(job.world_run.goal_met, true);
	// a run never overwrites another's
	const again = run([join(d, "run"), "--world", "kitchen", "--proposals", p]);
	assert.equal(again.status, 1);
	assert.match(again.err, /symbolic\.json already exists/);
});

test("an outside planner is named to the job and recorded with the plan it found", (t) => {
	const d = tmp(t);
	const services = fileURLToPath(new URL("../../../services", import.meta.url));
	symlinkSync(services, join(d, "services"));
	const program = join(d, "fast-downward.py");
	copyFileSync(join(services, "tests", "fake_fast_downward.py"), program);
	const p = proposals(d, [pddl(KITCHEN_GOAL)]);
	const args = ["--world", "kitchen", "--proposals", p, "--fast-downward", program, "--search", "seq-opt-lmcut"];
	const r = run([join(d, "run"), ...args], { HOME: d });
	assert.equal(r.status, 0, r.err);
	const a: SymbolicAccount = JSON.parse(r.out);
	assert.deepEqual([a.goal_met, a.search], [true, "seq-opt-lmcut"]);
	assert.deepEqual(a.planner, { name: "fast-downward", version: "24.06.1" });
});

test("a plan that runs but misses the world's goal ends the run with goal_met false and exit 0", (t) => {
	const d = tmp(t);
	const p = proposals(d, [pddl("(:goal (and (at apple drawer) (not (open drawer))))"), pddl(KITCHEN_GOAL)]);
	const r = run([join(d, "run"), "--world", "kitchen", "--proposals", p, "--text"]);
	assert.equal(r.status, 0, r.err);
	assert.equal(
		r.out,
		"attempt 0: ran, 4 steps, world goal not met\nkitchen: the plan of attempt 0 (4 steps) did not meet the world's goal\n",
	);
});

test("a whole problem with a wrong initial state fails in the world, and the writer is told the step and the fact", (t) => {
	const d = tmp(t);
	const wrong = `(define (problem mine) (:domain blocks) (:objects red green blue yellow white - block)
  (:init (ontable red) (clear red) (handempty)) (:goal (holding red)))`;
	const right = `(define (problem mine) (:domain blocks) (:objects red green blue yellow white - block)
  (:init (on red green) (ontable green) (clear red) (handempty)) (:goal (holding red)))`;
	// the stand-in model answers the first prompt wrongly and the revision rightly, and keeps every prompt it was given
	const pi = join(d, "pi.cjs");
	writeFileSync(
		pi,
		`#!/usr/bin/env node
const fs = require("node:fs");
const prompt = process.argv.at(-1);
const n = fs.readdirSync(${JSON.stringify(d)}).filter((f) => f.startsWith("asked-")).length;
fs.writeFileSync(${JSON.stringify(d)} + "/asked-" + n + ".txt", process.argv.slice(2).join("\\n"));
process.stdout.write("\`\`\`pddl\\n" + (prompt.includes("The planner answered") ? ${JSON.stringify(right)} : ${JSON.stringify(wrong)}) + "\\n\`\`\`\\n");
`,
	);
	chmodSync(pi, 0o755);
	const r = run([
		join(d, "run"),
		"--world",
		"blocks",
		"--write",
		"problem",
		"--model",
		"m/x",
		"--pi",
		pi,
		"--text",
		"--task",
		"Pick up the red block.",
	]);
	assert.equal(r.status, 0, r.err);
	assert.equal(
		r.out,
		"attempt 0: failed_in_world, 1 steps (it found the plan (pick-up red), but step 1, (pick-up red), failed in the world: these preconditions did not hold: (ontable red).)\n" +
			"attempt 1: ran, 1 steps, world goal not met\n" +
			"blocks: the plan of attempt 1 (1 steps) did not meet the world's goal\n",
	);
	const first = readFileSync(join(d, "asked-0.txt"), "utf8");
	assert.match(first, /--model\nm\/x\n--system-prompt\nYou translate a robot's instruction into PDDL/);
	assert.match(first, /## Instruction\nPick up the red block\.\n/);
	assert.doesNotMatch(first, /\(:goal \(and \(on red green\)/); // the world's goal is never shown
	const second = readFileSync(join(d, "asked-1.txt"), "utf8");
	assert.match(
		second,
		/The planner answered: it found the plan \(pick-up red\), but step 1, \(pick-up red\), failed in the world: these preconditions did not hold: \(ontable red\)\./,
	);
	assert.ok(second.endsWith(readFileSync(join(d, "run", "1", "prompt.md"), "utf8").trimEnd()));
});

test("no plan that runs exits 1; usage errors name the option", (t) => {
	const d = tmp(t);
	const p = proposals(d, [pddl("(:goal (at cup drawer))")]);
	const r = run([join(d, "run"), "--world", "kitchen", "--proposals", p, "--attempts", "1", "--text"]);
	assert.equal(r.status, 1);
	assert.equal(
		r.out,
		"attempt 0: unsolvable (no plan reaches this goal from this initial state.)\nno plan ran on kitchen\n",
	);
	const usage = (args: string[], re: RegExp) => {
		const u = run(args);
		assert.equal(u.status, 1);
		assert.match(u.err, re);
	};
	usage([join(d, "x"), "--world", "kitchen"], /name one writer/);
	usage(
		[join(d, "x"), "--world", "kitchen", "--proposals", p, "--write", "plan"],
		/--write must be one of goal, problem, not plan/,
	);
	usage(
		[join(d, "x"), "--world", "kitchen", "--proposals", p, "--search", "astar"],
		/--search must be gbfs or bfs, not astar/,
	);
	const outside = ["--world", "kitchen", "--proposals", p, "--fast-downward"];
	usage(
		[join(d, "x"), ...outside, "fd.py", "--search", "bfs"],
		/--search must be lama-first, .* or astar-blind with --fast-downward, not bfs/,
	);
	usage([join(d, "x"), ...outside, "fd.py", "--max-nodes", "9"], /--max-nodes is the built-in planner's/);
	usage([join(d, "x"), ...outside, " "], /--fast-downward names the program/);
	usage(
		[join(d, "x"), "--world", "obstruction", "--tamp", "--fast-downward", "fd.py"],
		/--fast-downward plans no skeletons/,
	);
	usage([join(d, "x"), ...outside, join(d, "none.py")], /no Fast Downward at .*none\.py: name its fast-downward\.py/);
	usage([join(d, "x"), "--world", "nowhere", "--proposals", p], /nowhere is not a world/);
	const own = join(d, "own");
	mkdirSync(own);
	for (const f of ["domain.pddl", "world.pddl"])
		writeFileSync(
			join(own, f),
			readFileSync(
				fileURLToPath(
					new URL(`../../../services/pi_embodied_services/symbolic/worlds/blocks/${f}`, import.meta.url),
				),
			),
		);
	usage([join(d, "x"), "--world", own, "--proposals", p], /own has no task\.md: give the instruction with --task/);
});
