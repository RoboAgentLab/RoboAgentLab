/** p(task) from a ledger (src/infra/task-sampler.ts) and its command. */
import assert from "node:assert/strict";
import { spawnSync } from "node:child_process";
import { mkdirSync, mkdtempSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import test from "node:test";
import { fileURLToPath } from "node:url";
import { drawTasks, type Group, groupError, parseRule, weighTasks } from "../src/infra/task-sampler.ts";

const SCRIPT = fileURLToPath(new URL("../src/scripts/task-sampler.mjs", import.meta.url));
const g = (task: string, successes: number, trials: number): Group => ({ task, successes, trials });
const weights = (rule: string, ledger: Group[], tasks: string[], sets: string[] = []) =>
	weighTasks(parseRule(rule, sets), tasks, ledger).map((w) => Number(w.weight.toFixed(6)));

test("find: one less the success rate of the last 20 episodes, never below the floor, none for an infeasible task", () => {
	const ledger = [g("a", 0, 10), g("a", 10, 10), g("a", 5, 10), g("b", 20, 20), g("c", 0, 3)];
	assert.deepEqual(weights("find", ledger, ["a", "b", "c", "new"]), [0.25, 0.05, 1, 1]);
	// The window cuts a group: 10 of the last 15 at 5/10 and 10/10 x 5.
	assert.deepEqual(weights("find", ledger, ["a"], ["window=15"]), [0.333333]);
	const w = weighTasks(parseRule("find"), ["a", "b", "c"], ledger, ["c"]);
	assert.deepEqual(w.map((x) => Number(x.p.toFixed(4))), [0.8333, 0.1667, 0]); // biome-ignore format: one line
	assert.ok(!drawTasks(w, 200, 0, false).includes("c"));
	assert.throws(() => weighTasks(parseRule("find"), ["c"], ledger, ["c"]), /no task has a weight/);
});

test("tether: exp(-successes / 10), and a list without a task twice before all were drawn", () => {
	assert.deepEqual(weights("tether", [g("a", 10, 10), g("a", 10, 30), g("b", 0, 9)], ["a", "b"]), [0.135335, 1]);
	const w = weighTasks(parseRule("tether"), ["a", "b", "c"], []);
	const drawn = drawTasks(w, 7, 3, true);
	assert.equal(new Set(drawn.slice(0, 3)).size, 3);
	assert.equal(new Set(drawn.slice(3, 6)).size, 3);
	assert.deepEqual(drawTasks(w, 7, 3, true), drawn);
});

test("rua-r1: the band of the moving average, and a task without any success for three groups", () => {
	const of = (...rates: number[]) => weights("rua-r1", rates.map((r) => g("a", Math.round(10 * r), 10)), ["a"])[0]; // biome-ignore format: one line
	assert.equal(of(), 1);
	// The first group sets the average; both ends of the band are in it.
	assert.deepEqual([of(0.1), of(0.5), of(0.8), of(0.9)], [1, 1, 1, 0.15]);
	assert.equal(of(0.8, 1), 0.15, "0.3 x 1 + 0.7 x 0.8 = 0.86");
	assert.equal(of(1, 0.4), 1, "0.82");
	assert.deepEqual([of(0), of(0, 0), of(0, 0, 0), of(0, 0, 0, 0)], [0.45, 0.45, 0.1, 0.1]);
	assert.equal(of(0, 0, 0, 0.1), 0.45, "a success ends the streak: 0.03");
	assert.equal(of(0.1, 0, 0, 0), 0.45, "the average is not zero");
});

test("uniform, the draw and the refusals", () => {
	assert.deepEqual(weights("uniform", [g("a", 9, 9)], ["a", "b"]), [1, 1]);
	const w = weighTasks(parseRule("rua-r1"), ["a", "b"], [g("a", 10, 10)]);
	const n = drawTasks(w, 5000, 1, false).filter((t) => t === "a").length / 5000;
	assert.ok(Math.abs(n - 0.15 / 1.15) < 0.02, String(n));
	for (const [rule, sets, why] of [
		["ucb", [], /--rule is uniform, find, tether, rua-r1/],
		["toString", [], /--rule is/],
		["find", ["alpha=1"], /find has window, floor/],
		["find", ["floor=2"], /a rate in \[0, 1\]/],
		["find", ["window=2.5"], /a whole number/],
		["tether", ["temperature=0"], /a number above 0/],
		["rua-r1", ["low=0.9"], /ends .* before it begins/],
		["uniform", ["x=1"], /no numbers/],
	] as const)
		assert.throws(() => parseRule(rule, [...sets]), why);
	assert.equal(groupError(g("a", 1, 1)), undefined);
	for (const bad of [null, {}, g("", 0, 1), g("a", 2, 1), g("a", 0, 0), g("a", 0.5, 1)]) assert.ok(groupError(bad));
});

test("task-sampler.mjs: ledgers and eval dirs in order; a list an eval script takes", () => {
	const work = mkdtempSync(join(tmpdir(), "sampler-"));
	const run = (...args: string[]) =>
		spawnSync(process.execPath, ["--experimental-strip-types", "--no-warnings", SCRIPT, ...args], {
			encoding: "utf8",
		});
	try {
		const cell = (dir: string, name: string, row: object) => {
			mkdirSync(join(work, dir, name), { recursive: true });
			writeFileSync(join(work, dir, name, "result.json"), JSON.stringify(row));
		};
		cell("out", "reach-v3_s0", { status: "success" });
		cell("out", "reach-v3_s1", { status: "failure" });
		cell("out", "reach-v3_s2", { status: "env_error" });
		cell("out", "x_s0", { status: "failure", task: "push-v3" });
		const ledger = join(work, "ledger.jsonl");
		writeFileSync(ledger, `${JSON.stringify(g("reach-v3", 2, 2))}\n\n`);
		const r = run(ledger, join(work, "out"), "--rule", "find");
		assert.equal(r.status, 0, r.stderr);
		const out = JSON.parse(r.stdout);
		assert.deepEqual(
			out.tasks.map((t: { task: string; successes: number; trials: number }) => [t.task, t.successes, t.trials]),
			[["reach-v3", 3, 4], ["push-v3", 0, 1]],
		); // biome-ignore format: a table
		assert.deepEqual([out.rule, out.distinct, out.drawn.length], ["find", false, 1]);
		const list = run(join(work, "out"), "--rule", "tether", "--n", "2", "--list").stdout.trim().split(",").sort();
		assert.deepEqual(list, ["push-v3", "reach-v3"]);
		assert.match(run("--tasks", "a,b", "--rule", "uniform", "--text").stdout, /0\.5000 {2}a {2}\(never tried\)/);
		writeFileSync(ledger, '{"task": "a", "successes": 3, "trials": 2}\n');
		for (const [args, why] of [
			[[ledger, "--rule", "find"], /ledger\.jsonl line 1: successes and trials/],
			[[join(work, "none"), "--rule", "find"], /no such ledger or eval dir/],
			[["--tasks", "a", "--rule", "find", "--infeasible", "b"], /--infeasible b: not one of the tasks/],
			[["--tasks", "a", "--rule", "find", "--distinct", "--repeat"], /exclude each other/],
			[["--rule", "find"], /usage/],
		] as [string[], RegExp][]) {
			const no = run(...args);
			assert.equal(no.status, 1);
			assert.match(no.stderr, why);
		}
	} finally {
		rmSync(work, { recursive: true, force: true });
	}
});
