/** The ladder of environments (src/infra/ladder.ts) and its command, with a stand-in for the training job. */
import assert from "node:assert/strict";
import { spawnSync } from "node:child_process";
import { chmodSync, mkdtempSync, readFileSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import test from "node:test";
import { fileURLToPath } from "node:url";
import { type Ladder, nextRung, parseLevels, successOf } from "../src/infra/ladder.ts";
import { readArtifact } from "../src/infra/records.ts";
import type { Evaluation } from "../src/infra/rl-train.ts";

const SCRIPT = fileURLToPath(new URL("../src/scripts/ladder.mjs", import.meta.url));

test("above 80% is harder, below 20% easier, and both ends hold", () => {
	const at = (s: number, level = 1) => nextRung(s, level, 3);
	assert.deepEqual(at(0.81), { level: 2, next: "harder" });
	assert.deepEqual(at(0.8), { level: 1, next: "as hard" });
	assert.deepEqual(at(0.2), { level: 1, next: "as hard" });
	assert.deepEqual(at(0.19), { level: 0, next: "easier" });
	assert.deepEqual([at(1, 2).level, at(0, 0).level], [2, 0]);
	const e = (success_rate: number | null, task_returns?: number[]) => ({ success_rate, task_returns }) as Evaluation;
	assert.equal(successOf(e(0.4), null), 0.4);
	assert.equal(successOf(e(0.4, [1, 2, 3, 4]), 3), 0.5);
	assert.throws(() => successOf(e(null), null), /reports no success/);
	assert.throws(() => successOf(e(1), 3), /no return per episode/);
	assert.deepEqual(parseLevels('[{"a": 1}, [{"a": 2}, {"a": 3}]]'), [[{ a: 1 }], [{ a: 2 }, { a: 3 }]]);
	for (const bad of ["{", "{}", "[{}]", "[{}, 1]", "[{}, []]", "[{}, [[]]]"]) assert.throws(() => parseLevels(bad));
});

/** A stand-in python: rl.train writes a training whose success is the next of `rates`; past them it fails. */
function standIn(work: string, rates: number[]) {
	const python = join(work, "python");
	writeFileSync(
		python,
		`#!/usr/bin/env node
const fs = require("node:fs"), path = require("node:path"), crypto = require("node:crypto");
const a = process.argv.slice(2), arg = (n) => (a.includes(n) ? a[a.indexOf(n) + 1] : null);
const calls = ${JSON.stringify(join(work, "calls"))};
fs.appendFileSync(calls, JSON.stringify(a) + "\\n");
const n = fs.readFileSync(calls, "utf8").trim().split("\\n").length - 1;
const rate = ${JSON.stringify(rates)}[n];
if (rate === undefined) { console.error("rl.train: --init x: the policy's W is not float"); process.exit(1); }
const out = arg("--out"); fs.mkdirSync(out, { recursive: true });
fs.writeFileSync(path.join(out, "policy.npz"), "policy " + n);
fs.writeFileSync(path.join(out, "train.json"), JSON.stringify({ env: arg("--env"), imports: [], gymnasium: "1", kwargs: JSON.parse(arg("--kwargs")), assets: {},
	spaces: { obs_dim: 4, kind: "discrete", act_dim: 2 }, reward_sha256: null, trainer: "ppo-numpy", config: { steps: 1 }, seed: Number(arg("--seed")), curve: [],
	evaluation: { episodes: 2, mean_task_return: 1, min_task_return: 1, mean_length: 1, success_rate: rate },
	policy: { file: "policy.npz", sha256: crypto.createHash("sha256").update("policy " + n).digest("hex") } }));
`,
	);
	chmodSync(python, 0o755);
	return python;
}

test("ladder.mjs: each round trains the last policy on the level its success asked for", () => {
	const work = mkdtempSync(join(tmpdir(), "ladder-"));
	const run = (rates: number[], name: string, ...args: string[]) => {
		rmSync(join(work, "calls"), { force: true });
		const levels = '[{"d": 1}, [{"d": 2}, {"d": 3}], {"d": 4}]';
		const base = [join(work, name), "--env", "E-v0", "--levels", levels, "--python", standIn(work, rates)];
		return spawnSync(process.execPath, ["--experimental-strip-types", "--no-warnings", SCRIPT, ...base, ...args], {
			encoding: "utf8",
			env: { ...process.env, PI_EMBODIED_DIRS_RECORDS: "" },
		});
	};
	const calls = () =>
		readFileSync(join(work, "calls"), "utf8").trim().split("\n").map((l) => JSON.parse(l) as string[]); // biome-ignore format: one chain
	const opt = (c: string[], n: string) => (c.includes(n) ? c[c.indexOf(n) + 1] : null);
	try {
		const store = join(work, "store");
		const r = run([0.9, 0.5, 0.1, 0.9, 0.9], "a", "--kwargs", '{"k": 7}', "--store", store, "--seed", "4");
		assert.equal(r.status, 0, r.stderr);
		const l: Ladder = JSON.parse(r.stdout);
		assert.deepEqual(l.rounds.map((x) => [x.level, x.variant, x.next]), [
			[0, 0, "harder"],
			[1, 0, "as hard"],
			[1, 1, "easier"],
			[0, 0, "harder"],
			[1, 0, "harder"],
		]); // biome-ignore format: a table
		assert.deepEqual([l.outcome, l.mastered], ["ended", 1]);
		assert.deepEqual(calls().map((c) => JSON.parse(opt(c, "--kwargs") as string)), [1, 2, 3, 1, 2].map((d) => ({ k: 7, d }))); // biome-ignore format: one line
		assert.deepEqual(calls().map((c) => opt(c, "--seed")), ["4", "5", "6", "7", "8"]); // biome-ignore format: one line
		assert.deepEqual(calls().map((c) => opt(c, "--init")), [null, ...[0, 1, 2, 3].map((i) => join(work, "a", `round-${i}`, "policy.npz"))]); // biome-ignore format: one line
		assert.deepEqual(readArtifact(store, l.rounds[1].record as string).parents, [l.rounds[0].record]);
		// The hardest level passed ends it.
		const top: Ladder = JSON.parse(run([0.9, 0.9], "b", "--start", "1").stdout);
		assert.deepEqual([top.outcome, top.rounds.length, top.mastered], ["topped", 2, 2]);
		const failed = run([0.9], "c");
		assert.equal(failed.status, 1);
		assert.match(JSON.parse(failed.stdout).rounds[1].error, /--init x: the policy's W is not float/);
		for (const [args, why] of [
			[["--start", "3"], /there are 3 levels/],
			[["--up", "0.1"], /--down 0\.2 is above --up 0\.1/],
			[["--up", "80"], /--up must be a rate/],
			[["--set", "steps=3"], /the steps of a round are --steps/],
			[["--init", "nowhere.npz"], /no such file/],
		] as [string[], RegExp][]) {
			const no = run([1], "d", ...args);
			assert.equal(no.status, 1);
			assert.match(no.stderr, why);
		}
		assert.match(run([1], "a").stderr, /ladder\.json already exists/);
	} finally {
		rmSync(work, { recursive: true, force: true });
	}
});
