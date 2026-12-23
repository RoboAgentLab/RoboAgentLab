#!/usr/bin/env node
/**
 * reward-loop.mjs <dir> --env <id> --task <text> (--model <provider/id> | --proposals <dir>)
 *                 [--rounds 3] [--samples 4] [--fitness success_rate|mean_task_return] [--steps <n>] [--seed <n>]
 *                 [--keep 1] [--eval-episodes <n>] [--timeout <s>] [--import <module>]... [--kwargs <json object>]
 *                 [--checker <check.py> [--horizon <n>]] [--set <name>=<value>]... [--python <exe>] [--pi <exe>]
 *                 [--thinking <level>] [--store <dir>] [--no-baseline] [--confirm <n>] [--text]
 *
 * `infra/reward_loop` (src/infra/reward-loop.ts): every round, the proposer writes --samples reward programs for the
 * gymnasium environment --env and the task in words --task; each is trained by the isolated job
 * (`python -m pi_embodied_services.rl.isolated`: in code mode's sandbox, scored outside it by the environment's own
 * reward), and the next round's prompt carries the best program so far with its training curve. The proposer is a
 * planner model (--model, asked through pi in print mode without tools, extensions, skills or context files: --pi,
 * else $PI_EMBODIED_PI, else pi), or a folder of programs (--proposals: `r<round>-<k>.py`, a missing one ends the
 * loop's proposals; for a replay, or a run without a model). --kwargs is a JSON object of the keyword arguments the
 * environment is made with (src/infra/env-kwargs.ts), checked here first and given to the description and to every
 * training; each train.json records them, a file among them by its SHA-256 (`assets`), and loop.json as given.
 *
 * Before the first round the environment's own reward is trained as a candidate is (`<dir>/baseline/`). Every prompt says
 * what it reached, loop.json has it as `baseline`, and the summary says whether the best program scored higher. It is no
 * candidate and no record. --no-baseline leaves it out. The best program is the highest of many scores, each of one
 * training, so part of its lead is luck: --confirm <n> (1 to 20) trains it and the environment's own reward again on n
 * seeds after the loop's (`<dir>/confirm/`), and loop.json has both rows of scores as `confirm`.
 *
 * --keep <k> (1 to 8, default 1) keeps the k best programs so far instead of one (`mem/archive`, src/infra/archive.ts):
 * the next round's prompt carries them best first, each with its curve (ranked as the best is: the higher score, the
 * earlier on a tie; a program proposed twice counts once; a refused or failed candidate is never one), loop.json
 * gains `keep` and per round the programs kept, and with a record store every round ends in an `archive` record
 * whose parent is the round before's (archive.mjs prints the chain, and with --loop <dir> checks it against
 * loop.json). With --keep 1 nothing of this is written. The
 * archive is the loop's own selection and no gate decision: the lineage of the `reward` records is the same with any k.
 *
 * --checker <check.py> has every trained policy's evaluation episodes judged by that `check(observations, actions,
 * infos)` as well, in the job's own sandboxed child, over episodes of --horizon steps (left out: the environment's
 * time limit, else 500). A generated task's checker and horizon (gen-task.mjs: checker.py in the sample's `admission.dir`, the task
 * record's `horizon`) make each training a job on that task, which rl-report.mjs --parent <task record> reports to
 * the gate (`evo/environment`). loop.json then names the checker by path and SHA-256 with the horizon given, and each
 * trained candidate its `checker_rate`; the candidates are ranked by --fitness as without it. Without --checker
 * nothing of this is written. The checker is the operator's: the job checks it once before the environment is
 * described (`rl.isolated --check`: its size, its imports, its signature), and a job that still fails on it in a
 * round (it crashed or ran out of time while judging) stops the loop with the checker's error. That candidate is not
 * recorded, since its program was not at fault, and the error is in no later prompt.
 *
 * The isolated job refuses a host where the program cannot get a uid of its own (a root Linux server) unless
 * PI_EMBODIED_CODE_ALLOW_UNISOLATED=1 says the host is isolated another way: the same switch as code mode's. The loop
 * then stops at its first candidate.
 *
 * <dir> must not hold a loop.json yet. The interpreter is --python, else $PI_EMBODIED_RL_PYTHON, else python3 (numpy
 * and gymnasium). loop.json is printed at the end (--text: the summary); with a record store (--store, else
 * $PI_EMBODIED_DIRS_RECORDS) every trained candidate is a `reward` record whose parent is the best reward of the
 * rounds before it, and its `checkpoint` record. Exit 1 on a usage error, a proposer or environment that does not
 * answer, a --checker at fault, or no trained candidate at all.
 */
import { spawnSync } from "node:child_process";
import { existsSync, mkdirSync, readFileSync, writeFileSync } from "node:fs";
import { join, resolve } from "node:path";
import { fileURLToPath } from "node:url";
import { parseArgs } from "node:util";
import { askPi } from "../infra/ask-pi.ts";
import { archiveOf, archiveRecord, keepCount, topK } from "../infra/archive.ts";
import { parseKwargs } from "../infra/env-kwargs.ts";
import {
	baselineText,
	bestOf,
	CHECKER_FAULT,
	describeTask,
	extractProgram,
	feedback,
	fitting,
	jobReason,
	loopText,
	OWN_REWARD,
	refusedProgram,
	roundPrompt,
	SYSTEM_PROMPT,
	score,
	scoreRule,
	sha256,
} from "../infra/reward-loop.ts";
import { writeArtifact } from "../infra/records.ts";
import { checkpointRecord, readTraining, rewardRecord } from "../infra/rl-train.ts";

const USAGE =
	"usage: reward-loop.mjs <dir> --env <id> --task <text> (--model <provider/id> | --proposals <dir>) [--rounds 3] [--samples 4] ...";
const FITNESS = ["success_rate", "mean_task_return"];
/** How long one proposal may take (a thinking model writes a few hundred lines at most). */

const count = (name, v, min) => {
	if (v === undefined) return undefined;
	if (!/^\d+$/.test(v) || Number(v) < min) throw new Error(`--${name} must be a whole number >= ${min}, not ${v}`);
	return Number(v);
};

try {
	const { values, positionals } = parseArgs({
		allowPositionals: true,
		options: {
			env: { type: "string" },
			task: { type: "string" },
			model: { type: "string" },
			proposals: { type: "string" },
			rounds: { type: "string" },
			samples: { type: "string" },
			keep: { type: "string" },
			fitness: { type: "string" },
			steps: { type: "string" },
			seed: { type: "string" },
			"eval-episodes": { type: "string" },
			timeout: { type: "string" },
			import: { type: "string", multiple: true },
			kwargs: { type: "string" },
			checker: { type: "string" },
			horizon: { type: "string" },
			set: { type: "string", multiple: true },
			python: { type: "string" },
			pi: { type: "string" },
			thinking: { type: "string" },
			store: { type: "string" },
			"no-baseline": { type: "boolean" },
			confirm: { type: "string" },
			text: { type: "boolean" },
		},
	});
	if (positionals.length !== 1 || !values.env?.trim() || !values.task?.trim()) throw new Error(USAGE);
	if ((values.model === undefined) === (values.proposals === undefined))
		throw new Error("name one proposer: --model <provider/id> or --proposals <dir>");
	if (values.thinking !== undefined && values.model === undefined) throw new Error("--thinking is the model's: it needs --model");
	const dir = resolve(positionals[0]);
	if (existsSync(join(dir, "loop.json"))) throw new Error(`${join(dir, "loop.json")} already exists: a loop never overwrites another's`);
	const rounds = count("rounds", values.rounds, 1) ?? 3;
	const samples = count("samples", values.samples, 1) ?? 4;
	const keep = keepCount(values.keep);
	const confirm = count("confirm", values.confirm, 1) ?? 0;
	if (confirm > 20) throw new Error(`--confirm must be at most 20, not ${confirm}`);
	count("steps", values.steps, 1);
	count("seed", values.seed, 0);
	count("eval-episodes", values["eval-episodes"], 1);
	if (values.timeout !== undefined && !(Number(values.timeout) > 0)) throw new Error(`--timeout must be > 0, not ${values.timeout}`);
	const fitness = values.fitness ?? "success_rate";
	if (!FITNESS.includes(fitness)) throw new Error(`--fitness is ${FITNESS.join(" or ")}, not ${fitness}`);
	const given = parseKwargs(values.kwargs);
	const horizon = count("horizon", values.horizon, 1);
	if (horizon !== undefined && values.checker === undefined) throw new Error("--horizon is the checker's: it needs --checker");
	let checker = null;
	if (values.checker !== undefined) {
		const file = resolve(values.checker);
		if (!existsSync(file)) throw new Error(`--checker ${values.checker}: no such file`);
		const source = readFileSync(file, "utf8");
		if (!/^def\s+check\s*\(/m.test(source)) throw new Error(`--checker ${file} defines no check(...)`);
		checker = { file, sha256: sha256(source), horizon: horizon ?? null };
	}
	const sets = (values.set ?? []).map((s) => {
		const m = /^([a-z_]+)=(.*)$/s.exec(s);
		if (!m) throw new Error(`--set ${s}: expected <name>=<value>`);
		return [`--${m[1]}`, m[2]];
	});
	const python = values.python?.trim() || process.env.PI_EMBODIED_RL_PYTHON?.trim() || "python3";
	const pi = values.pi?.trim() || process.env.PI_EMBODIED_PI?.trim() || "pi";
	const services = fileURLToPath(new URL("../../../../services/", import.meta.url));
	const pyEnv = { ...process.env, PYTHONPATH: [services, process.env.PYTHONPATH].filter(Boolean).join(":") };
	const imports = (values.import ?? []).flatMap((m) => ["--import", m]);
	// --kwargs goes to every job as it was written: each reads the same text, and decides which kwargs are files.
	const kwargs = values.kwargs === undefined ? [] : ["--kwargs", values.kwargs];
	const store = values.store?.trim() || process.env.PI_EMBODIED_DIRS_RECORDS?.trim();

	if (checker) {
		// The job's own checks of the checker, once and before anything is written: a checker every job would refuse
		// is the operator's to fix, not a reason to refuse every candidate.
		const checked = spawnSync(python, ["-m", "pi_embodied_services.rl.isolated", "--check", "--checker", checker.file], {
			env: pyEnv,
			encoding: "utf8",
		});
		if (checked.error) throw new Error(`${python}: ${checked.error.message}`);
		// Only the job's own verdict on the checker (CHECKER_FAULT) is the checker's fault: an interpreter that
		// cannot run the job at all is the host's, and is said as that.
		if (checked.status === CHECKER_FAULT) throw new Error(`--checker ${checker.file}: ${jobReason(checked.stderr)}`);
		if (checked.status !== 0)
			throw new Error(`the check of --checker could not run (rl.isolated --check exited ${checked.status}): ${jobReason(checked.stderr)}`);
	}

	const described = spawnSync(python, ["-m", "pi_embodied_services.rl.describe", "--env", values.env, ...imports, ...kwargs], {
		env: pyEnv,
		encoding: "utf8",
	});
	if (described.error) throw new Error(`${python}: ${described.error.message}`);
	if (described.status !== 0) throw new Error(described.stderr.trim() || `rl.describe exited ${described.status}`);
	let head = describeTask(values.task, JSON.parse(described.stdout));

	mkdirSync(dir, { recursive: true });
	/** @type {import("../infra/reward-loop.ts").Loop} */
	const loop = {
		env: values.env,
		kwargs: given,
		task: values.task.trim(),
		proposer: values.model ? { kind: "model", model: values.model } : { kind: "files", dir: resolve(values.proposals) },
		rounds,
		samples,
		fitness,
		// An account of a loop given no checker is as it was before --checker.
		...(checker ? { checker } : {}),
		// An account of a loop that kept one program is as it was before --keep: it names no archive.
		...(keep > 1 ? { keep } : {}),
		candidates: [],
		best: null,
		...(keep > 1 ? { archive: [] } : {}),
	};
	const save = () => writeFileSync(join(dir, "loop.json"), `${JSON.stringify(loop, null, 2)}\n`);
	const sources = new Map(); // sha256 -> {source, feedback, reward record id}
	const shown = new Map(); // "<round>/<index>" of a trained candidate -> {source, feedback}, for the elites
	const at = (c) => `${c.round}/${c.index}`;
	const rel = (p) => p.slice(dir.length + 1);
	/** Train the program in `file` into `out`. Its account, or why there is none; throws when no program can be trained. */
	const trained = (file, out, seed, who) => {
		const job = ["-m", "pi_embodied_services.rl.isolated", "--env", values.env, "--reward", file, "--out", out, ...imports, ...kwargs]; // biome-ignore format: one list
		for (const [k, v] of Object.entries({ steps: values.steps, seed, "eval-episodes": values["eval-episodes"], timeout: values.timeout }))
			if (v !== undefined) job.push(`--${k}`, v); // biome-ignore format: one list
		if (checker) job.push("--checker", checker.file, ...(horizon === undefined ? [] : ["--horizon", String(horizon)]));
		for (const s of sets) job.push(...s);
		const ran = spawnSync(python, job, { env: pyEnv, encoding: "utf8", maxBuffer: 16 << 20 });
		if (ran.error) throw new Error(`${python}: ${ran.error.message}`);
		// The checker's fault, not the program's: no candidate is recorded as refused or failed for it, and the
		// loop cannot go on, since every later job would be judged by the same checker.
		if (checker && ran.status === CHECKER_FAULT)
			throw new Error(`--checker ${checker.file}: ${jobReason(ran.stderr)} (${who}; its program is not at fault and is not recorded)`);
		if (ran.status !== 0) {
			// 3: this host cannot isolate a program and isolation was not waived; no program will run here.
			if (ran.status === 3) throw new Error(jobReason(ran.stderr));
			return { error: jobReason(ran.stderr) };
		}
		const { training } = readTraining(out);
		// The account says a checker judged the policy only when the job's own account says this one did.
		if (checker && training.checker?.sha256 !== checker.sha256)
			throw new Error(`${join(out, "train.json")} holds no judgement by the checker ${checker.file}`);
		return { training };
	};
	/** A program's training as the account has it. */
	const scored = (training, out) => ({
		...(checker ? { checker_rate: training.checker.checker_rate } : {}),
		evaluation: training.evaluation,
		score: score(training.evaluation, fitness),
		train: rel(out),
	});
	const own = join(dir, "baseline", "reward.py");
	if (!values["no-baseline"] || confirm) {
		mkdirSync(join(dir, "baseline"), { recursive: true });
		writeFileSync(own, OWN_REWARD);
	}
	if (!values["no-baseline"]) {
		const out = join(dir, "baseline", "train");
		const got = trained(own, out, values.seed, "the environment's own reward");
		loop.baseline = { sha256: sha256(OWN_REWARD), error: got.error ?? null, score: null, evaluation: null, train: null, ...(got.training ? scored(got.training, out) : {}) }; // biome-ignore format: one object
		if (got.training) head += baselineText(feedback(got.training));
		save(); // from here on the directory is this loop's: its trainings are never overwritten
		console.error(`the environment's own reward: ${got.error ?? `score ${loop.baseline.score}`}`);
	}
	let archived = null; // the archive record of the round before
	let ended = false;
	for (let r = 0; r < rounds && !ended; r++) {
		const best = loop.best ? sources.get(loop.best.sha256) : null;
		const parent = best?.record ?? null;
		const failed = loop.candidates.filter((c) => c.status !== "trained" && c.error).map((c) => ({ error: c.error }));
		let carried = best ?? null;
		if (keep > 1) {
			const elites = topK(loop.candidates, keep).map((c) => shown.get(at(c)));
			carried = fitting(elites);
			// Said only when a prompt is sent: programs from a folder are read whatever a prompt would have carried.
			if (values.model && carried.length < elites.length)
				console.error(`round ${r}: the prompt carries the best ${carried.length} of ${elites.length} elites (the others' programs do not fit it)`);
		}
		const prompt = roundPrompt(head, r, carried, failed);
		for (let k = 0; k < samples; k++) {
			const here = join(dir, `round-${r}`, String(k));
			/** @type {import("../infra/reward-loop.ts").Candidate} */
			const c = { round: r, index: k, status: "refused", sha256: null, error: null, score: null, evaluation: null, train: null, records: null };
			let source;
			if (values.proposals) {
				const file = join(resolve(values.proposals), `r${r}-${k}.py`);
				if (!existsSync(file)) {
					ended = true;
					break;
				}
				source = readFileSync(file, "utf8");
				mkdirSync(here, { recursive: true });
			} else {
				mkdirSync(here, { recursive: true });
				writeFileSync(join(here, "prompt.md"), `${prompt}\n`);
				const answer = askPi({ pi, model: values.model, system: SYSTEM_PROMPT, prompt, thinking: values.thinking, who: "the proposer" });
				writeFileSync(join(here, "reply.md"), answer);
				const got = extractProgram(answer);
				if ("error" in got) {
					c.error = got.error;
					loop.candidates.push(c);
					save();
					console.error(`round ${r} candidate ${k}: refused: ${c.error}`);
					continue;
				}
				source = got.source;
			}
			c.sha256 = sha256(source);
			writeFileSync(join(here, "reward.py"), source);
			const train = join(here, "train");
			const got = trained(join(here, "reward.py"), train, values.seed, `round ${r} candidate ${k}`);
			if (got.error !== undefined) {
				c.error = got.error;
				c.status = refusedProgram(c.error) ? "refused" : "failed";
			} else {
				const { training } = got;
				Object.assign(c, { status: "trained", ...scored(training, train) });
				let record = null;
				if (store) {
					const rw = writeArtifact(store, rewardRecord(source, values.env, parent ? [parent] : []));
					const ck = writeArtifact(store, checkpointRecord(train, training, [rw.record.id]));
					c.records = { reward: rw.record.id, checkpoint: ck.record.id };
					record = rw.record.id;
				}
				sources.set(c.sha256, { source, feedback: feedback(training), record });
				shown.set(at(c), { source, feedback: feedback(training) });
			}
			loop.candidates.push(c);
			loop.best = bestOf(loop.candidates);
			save();
			const measure = fitness === "success_rate" && c.evaluation?.success_rate !== null ? "success rate" : "mean task return";
			const judged = c.checker_rate === undefined ? "" : `, the checker passes ${(100 * c.checker_rate).toFixed(0)}%`;
			console.error(`round ${r} candidate ${k}: ${c.status}${c.score === null ? `: ${c.error}` : `, ${measure} ${c.score}${judged}`}`);
		}
		// The round's archive: the elites the next round's prompt starts from. A round that proposed nothing has none.
		if (keep > 1 && loop.candidates.some((c) => c.round === r)) {
			const body = archiveOf({ search: "infra/reward_loop", round: r, keep, score: scoreRule(fitness) }, loop.candidates, (c) => c.records?.reward ?? null); // biome-ignore format: one call
			if (store) archived = writeArtifact(store, archiveRecord(body, archived, dir)).record.id;
			loop.archive.push({ round: r, elites: body.elites.map((e) => e.sha256), record: store ? archived : null });
			save();
		}
	}
	if (confirm && loop.best) {
		const best = join(dir, `round-${loop.best.round}`, String(loop.best.index), "reward.py");
		const seeds = Array.from({ length: confirm }, (_, i) => Number(values.seed ?? 0) + 1 + i);
		const again = (name, file) =>
			seeds.map((seed) => {
				const out = join(dir, "confirm", `${name}-${seed}`);
				mkdirSync(join(dir, "confirm"), { recursive: true });
				const got = trained(file, out, String(seed), `${name}, seed ${seed}`);
				if (got.error) console.error(`${name}, seed ${seed}: ${got.error}`);
				return got.training ? score(got.training.evaluation, fitness) : null;
			});
		loop.confirm = { seeds, best: again("best", best), own: again("own", own) };
	}
	save();
	console.log(values.text ? loopText(loop) : JSON.stringify(loop, null, 2));
	if (!loop.best) process.exit(1);
} catch (e) {
	console.error(`reward-loop: ${e instanceof Error ? e.message : e}`);
	process.exit(1);
}
