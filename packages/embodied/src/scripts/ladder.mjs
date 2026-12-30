#!/usr/bin/env node
/**
 * ladder.mjs <dir> --env <id> --levels <file.json | json> [--kwargs <json object>] [--reward <file>] [--rounds 5]
 *            [--steps 20000] [--up 0.8] [--down 0.2] [--pass-return <x>] [--start 0] [--init <policy.npz>] [--seed <n>]
 *            [--eval-episodes 20] [--import <module>]... [--set <name>=<value>]... [--python <exe>] [--store <dir>] [--text]
 *
 * `infra/curriculum` (src/infra/ladder.ts, Eurekaverse's rule): trains one policy over --rounds rounds on an environment
 * whose difficulty follows its success. --levels lists the levels, easiest first, each the keyword arguments that make
 * it (`[{"length": 0.3}, {"length": 0.5}, ...]`), or a list of equally hard sets of them; they are merged over --kwargs.
 * After a round, success above --up goes one level up, below --down one down, and between them the next set of the same
 * level (the only one, again). The ladder ends early once the hardest level is passed.
 *
 * Each round is the training job (`python -m pi_embodied_services.rl.train`, ppo-numpy) for --steps steps in
 * `<dir>/round-<r>/`, from the policy of the round before (the first: --init, else from scratch), under --reward, a
 * program of the operator's, or the environment's own reward. The levels must therefore have the same spaces. Success is
 * the environment's own flag over the evaluation's episodes, or with --pass-return the share that returned at least that.
 *
 * <dir> must not hold a ladder.json yet. ladder.json is printed (--text: a line per round); with a record store (--store,
 * else $PI_EMBODIED_DIRS_RECORDS) every round is a `checkpoint` record with the one before as its parent. The
 * interpreter is --python, else $PI_EMBODIED_RL_PYTHON, else python3. Exit 1 on a usage error or a training that failed.
 */
import { spawnSync } from "node:child_process";
import { existsSync, mkdirSync, readFileSync, writeFileSync } from "node:fs";
import { join, resolve } from "node:path";
import { parseArgs } from "node:util";
import { parseKwargs } from "../infra/env-kwargs.ts";
import { DOWN, ladderText, nextRung, parseLevels, ROUNDS, successOf, UP } from "../infra/ladder.ts";
import { writeArtifact } from "../infra/records.ts";
import { jobReason } from "../infra/reward-loop.ts";
import { checkpointRecord, jobEnv, jobPython, readTraining, rewardRecord } from "../infra/rl-train.ts";

const USAGE = "usage: ladder.mjs <dir> --env <id> --levels <file.json | json> [--rounds 5] [--steps 20000] ...";
const count = (name, v, min, otherwise) => {
	if (v === undefined) return otherwise;
	if (!/^\d+$/.test(v) || Number(v) < min) throw new Error(`--${name} must be a whole number >= ${min}, not ${v}`);
	return Number(v);
};
const rate = (name, v, otherwise) => {
	if (v === undefined) return otherwise;
	if (!/^\d*\.?\d+$/.test(v) || Number(v) > 1) throw new Error(`--${name} must be a rate in [0, 1], not ${v}`);
	return Number(v);
};

try {
	const { values, positionals } = parseArgs({
		allowPositionals: true,
		options: {
			env: { type: "string" },
			levels: { type: "string" },
			kwargs: { type: "string" },
			reward: { type: "string" },
			rounds: { type: "string" },
			steps: { type: "string" },
			up: { type: "string" },
			down: { type: "string" },
			"pass-return": { type: "string" },
			start: { type: "string" },
			init: { type: "string" },
			seed: { type: "string" },
			"eval-episodes": { type: "string" },
			import: { type: "string", multiple: true },
			set: { type: "string", multiple: true },
			python: { type: "string" },
			store: { type: "string" },
			text: { type: "boolean" },
		},
	});
	if (positionals.length !== 1 || !values.env?.trim() || !values.levels?.trim()) throw new Error(USAGE);
	const dir = resolve(positionals[0]);
	if (existsSync(join(dir, "ladder.json"))) throw new Error(`${join(dir, "ladder.json")} already exists: a ladder never overwrites another's`);
	const levels = parseLevels(/^\s*\[/.test(values.levels) ? values.levels : readFileSync(resolve(values.levels), "utf8"));
	const given = parseKwargs(values.kwargs);
	for (const [i, l] of levels.entries())
		for (const v of l)
			try {
				parseKwargs(JSON.stringify({ ...given, ...v }));
			} catch (e) {
				throw new Error(`level ${i}: ${e.message}`);
			}
	const rounds = count("rounds", values.rounds, 1, ROUNDS);
	const steps = count("steps", values.steps, 1, 20_000);
	const seed = count("seed", values.seed, 0, 0);
	const episodes = count("eval-episodes", values["eval-episodes"], 1, 20);
	const [up, down] = [rate("up", values.up, UP), rate("down", values.down, DOWN)];
	if (down > up) throw new Error(`--down ${down} is above --up ${up}`);
	let level = count("start", values.start, 0, 0);
	if (level >= levels.length) throw new Error(`--start ${level}: there are ${levels.length} levels, from 0`);
	const passReturn = values["pass-return"] === undefined ? null : Number(values["pass-return"]);
	if (passReturn !== null && !(values["pass-return"].trim() && Number.isFinite(passReturn))) throw new Error(`--pass-return must be a number, not ${values["pass-return"]}`);
	const sets = (values.set ?? []).flatMap((s) => {
		const m = /^([a-z_]+)=(.*)$/s.exec(s);
		if (!m) throw new Error(`--set ${s}: expected <name>=<value>`);
		if (m[1] === "steps") throw new Error("--set steps: the steps of a round are --steps");
		return [`--${m[1]}`, m[2]];
	});
	const reward = values.reward === undefined ? null : resolve(values.reward);
	if (reward && !existsSync(reward)) throw new Error(`--reward ${values.reward}: no such file`);
	let init = values.init === undefined ? null : resolve(values.init);
	if (init && !existsSync(init)) throw new Error(`--init ${values.init}: no such file`);
	const python = jobPython(values.python);
	const store = values.store?.trim() || process.env.PI_EMBODIED_DIRS_RECORDS?.trim();

	mkdirSync(dir, { recursive: true });
	/** @type {import("../infra/ladder.ts").Ladder} */
	const l = { env: values.env, kwargs: given, levels, up, down, pass_return: passReturn, steps, rounds: [], outcome: "running", mastered: null };
	const save = () => writeFileSync(join(dir, "ladder.json"), `${JSON.stringify(l, null, 2)}\n`);
	const rel = (p) => (p.startsWith(`${dir}/`) ? p.slice(dir.length + 1) : p);
	const tried = levels.map(() => 0); // how often each level was trained: its variants take turns
	let parent = null;
	for (let r = 0; r < rounds; r++) {
		const variant = tried[level]++ % levels[level].length;
		const out = join(dir, `round-${r}`);
		const args = ["-m", "pi_embodied_services.rl.train", "--env", values.env, "--out", out, "--steps", String(steps),
			"--seed", String(seed + r), "--eval-episodes", String(episodes), "--kwargs", JSON.stringify({ ...given, ...levels[level][variant] })]; // biome-ignore format: one list
		for (const m of values.import ?? []) args.push("--import", m);
		if (reward) args.push("--reward", reward);
		if (init) args.push("--init", init);
		args.push(...sets);
		const ran = spawnSync(python, args, { env: jobEnv(), encoding: "utf8", maxBuffer: 64 << 20 });
		if (ran.error) throw new Error(`${python}: ${ran.error.message}`);
		/** @type {import("../infra/ladder.ts").Rung} */
		const rung = { round: r, level, variant, init: init && rel(init), status: "failed", error: null, success: null, evaluation: null, train: null, next: null, record: null };
		l.rounds.push(rung);
		if (ran.status !== 0) {
			rung.error = jobReason(ran.stderr);
			l.outcome = "failed";
			save();
			break;
		}
		const { training, reward: program } = readTraining(out);
		const success = successOf(training.evaluation, passReturn);
		const to = nextRung(success, level, levels.length, { up, down });
		Object.assign(rung, { status: "trained", success, evaluation: training.evaluation, train: rel(out), next: to.next });
		if (store) {
			const parents = [
				...(program === null ? [] : [writeArtifact(store, rewardRecord(program, values.env)).record.id]),
				...(parent ? [parent] : []),
			];
			parent = writeArtifact(store, checkpointRecord(out, training, parents)).record.id;
			rung.record = parent;
		}
		init = join(out, training.policy.file);
		if (to.next === "harder") l.mastered = Math.max(l.mastered ?? 0, level);
		save();
		console.error(`round ${r}: level ${level}, success ${(100 * success).toFixed(0)}%, next ${to.next}`);
		if (to.next === "harder" && level === levels.length - 1) {
			l.outcome = "topped";
			break;
		}
		level = to.level;
	}
	if (l.outcome === "running") l.outcome = "ended";
	save();
	console.log(values.text ? ladderText(l) : JSON.stringify(l, null, 2));
	if (l.outcome === "failed") process.exit(1);
} catch (e) {
	console.error(`ladder: ${e instanceof Error ? e.message : e}`);
	process.exit(1);
}
