#!/usr/bin/env node
/**
 * morph.mjs <dir> (--model <provider/id> | --proposals <dir>) [--rounds 3] [--samples 4] [--keep 3]
 *           [--steps <n>] [--seed <n>] [--eval-episodes <n>] [--min-dx <m>] [--set <name>=<value>]...
 *           [--python <exe>] [--pi <exe>] [--thinking <level>] [--store <dir>] [--text]
 *
 * `evo/morphology` (src/infra/morphology.ts): a search over parametric swimmer bodies. Every round the proposer
 * gives --samples bodies, each one JSON object of numbers (the format and its bounds:
 * services/pi_embodied_services/rl/bodies.py). The body job (`python -m pi_embodied_services.rl.bodies`) validates
 * each and compiles it to MJCF, the training job (`python -m pi_embodied_services.rl.train`, the numpy PPO; --steps,
 * --seed, --eval-episodes and --set as rl-train.mjs takes them) trains a policy on it in PiSwimmer-v0, and the body's
 * score is the metres the trained policy moves it forward in an episode, the mean over the evaluation. The --keep
 * (1 to 8) best bodies so far are the elites (`mem/archive`, src/infra/archive.ts: the higher score first, the
 * earlier on a tie, a body proposed twice once), and the next round's prompt carries their parameters and scores.
 *
 * The proposer is a planner model (--model, asked through pi in print mode without tools, extensions, skills or
 * context files: --pi, else $PI_EMBODIED_PI, else pi), or a folder of parameter files (--proposals: its `*.json` in
 * name order, --samples to a round; the search ends when they run out). Only numbers reach Python: a proposal is read
 * there as JSON and held to the bounds, the compiler writes the whole model, and the training's kwargs are written
 * here from the model's path and --min-dx. No text of a proposer's is run or loaded as a model, so the training is
 * the plain job and needs no sandbox. A proposal that is refused (here, by the checks that need no interpreter, or by
 * the job's validation or its audit, which refuses a body that goes unstable in simulation) or whose training fails
 * or leaves no account that can be read is in the account with the reason, is never an elite and is never stored;
 * the search goes on with the next proposal.
 *
 * --min-dx is the forward displacement, in metres, that PiSwimmer-v0 counts as an episode's success (its `min_dx`,
 * 0.5 when left out; every training is given it by name, so its account and report state it). It does not change the
 * ranking, which is by displacement; it is what the gate's rate counts.
 *
 * <dir> must not hold a morph.json yet; per body it gets `round-<r>/<k>/` with `prompt.md` and `reply.md` (a
 * model's), `proposal.json`, the body job's directory `body/` (`body.json`, `params.json`, `body.xml`) and the
 * training's `train/`. Both jobs run with that directory as their working directory, so MuJoCo's MUJOCO_LOG.TXT of
 * an unstable simulation is beside the proposal it is of and nothing is written where the search was started. morph.json is printed at the end (--text: a line per body). The interpreter is --python, else
 * $PI_EMBODIED_RL_PYTHON, else python3; it needs numpy, gymnasium and mujoco.
 *
 * With a record store (--store, else $PI_EMBODIED_DIRS_RECORDS) every trained body is an `asset` record, with its
 * policy's `checkpoint` and its evaluation's `eval_report` as children (the report is written only once the job's own
 * account is that body's: src/infra/rl-report.ts environmentTie), and every round ends in an `archive` record whose
 * parent is the round before's (archive.mjs --loop <dir>/morph.json checks the chain). The commands that put the best
 * body to the revision gate go to stderr and into morph.json. Exit 1 on a usage error, a proposer or a job that does
 * not answer, or no trained body at all.
 */
import { spawnSync } from "node:child_process";
import { existsSync, mkdirSync, readdirSync, readFileSync, statSync, writeFileSync } from "node:fs";
import { join, resolve } from "node:path";
import { fileURLToPath } from "node:url";
import { parseArgs } from "node:util";
import { archiveOf, archiveRecord, keepCount, topK } from "../infra/archive.ts";
import { reportRecord } from "../infra/eval-report.ts";
import { shellLine } from "../infra/gen-scene.ts";
import {
	bodyRecord,
	ENV_ID,
	EXIT_REFUSED,
	extractParams,
	jobReason,
	MIN_DX,
	morphText,
	PARAMS_BYTES,
	paramsError,
	readBody,
	roundPrompt,
	SCORE,
	SEARCH,
	SYSTEM_PROMPT,
	scoredOf,
	unstableError,
	sha256,
	trainArgs,
} from "../infra/morphology.ts";
import { writeArtifact } from "../infra/records.ts";
import { environmentTie, rlReport } from "../infra/rl-report.ts";
import { checkpointRecord, jobAt, jobPython, readTraining } from "../infra/rl-train.ts";

const USAGE = "usage: morph.mjs <dir> (--model <provider/id> | --proposals <dir>) [--rounds 3] [--samples 4] [--keep 3] ...";
/** How long one proposal may take. */
const PROPOSE_MS = 10 * 60_000;
/** The rate the printed gate command asks for: the share of evaluation episodes that reached --min-dx. */
const GATE_THRESHOLD = 0.8;

const count = (name, v, min) => {
	if (v === undefined) return undefined;
	if (!/^\d+$/.test(v) || Number(v) < min) throw new Error(`--${name} must be a whole number >= ${min}, not ${v}`);
	return Number(v);
};

try {
	const { values, positionals } = parseArgs({
		allowPositionals: true,
		options: {
			model: { type: "string" },
			proposals: { type: "string" },
			rounds: { type: "string" },
			samples: { type: "string" },
			keep: { type: "string" },
			steps: { type: "string" },
			seed: { type: "string" },
			"eval-episodes": { type: "string" },
			"min-dx": { type: "string" },
			set: { type: "string", multiple: true },
			python: { type: "string" },
			pi: { type: "string" },
			thinking: { type: "string" },
			store: { type: "string" },
			text: { type: "boolean" },
		},
	});
	if (positionals.length !== 1) throw new Error(USAGE);
	if ((values.model === undefined) === (values.proposals === undefined))
		throw new Error("name one proposer: --model <provider/id> or --proposals <dir>");
	if (values.thinking !== undefined && values.model === undefined) throw new Error("--thinking is the model's: it needs --model");
	const dir = resolve(positionals[0]);
	if (existsSync(join(dir, "morph.json"))) throw new Error(`${join(dir, "morph.json")} already exists: a search never overwrites another's`);
	const rounds = count("rounds", values.rounds, 1) ?? 3;
	const samples = count("samples", values.samples, 1) ?? 4;
	// RoboMorph's own k: the three best designs are its prompt's examples.
	const keep = keepCount(values.keep ?? "3");
	count("steps", values.steps, 1);
	count("seed", values.seed, 0);
	const episodes = count("eval-episodes", values["eval-episodes"], 1) ?? 20;
	let minDx = MIN_DX;
	if (values["min-dx"] !== undefined) {
		// The environment's own bound: refused here before a body is trained for a threshold it would not take.
		if (!/^-?(\d+(\.\d*)?|\.\d+)(e-?\d+)?$/i.test(values["min-dx"]) || !(Math.abs(Number(values["min-dx"])) <= 100))
			throw new Error(`--min-dx must be a distance in [-100, 100] metres, not ${values["min-dx"]}`);
		minDx = Number(values["min-dx"]);
	}
	const sets = (values.set ?? []).map((s) => {
		const m = /^([a-z_]+)=(.*)$/s.exec(s);
		if (!m) throw new Error(`--set ${s}: expected <name>=<value>`);
		return [`--${m[1]}`, m[2]];
	});
	let files = null;
	if (values.proposals !== undefined) {
		const from = resolve(values.proposals);
		if (!existsSync(from) || !statSync(from).isDirectory()) throw new Error(`--proposals ${values.proposals} is not a directory`);
		files = readdirSync(from).filter((f) => f.endsWith(".json") && statSync(join(from, f)).isFile()).sort(); // biome-ignore format: one chain
		if (!files.length) throw new Error(`--proposals ${values.proposals} holds no .json parameter file`);
	}
	// Every job runs in its proposal's directory, so the interpreter and its import path may not be relative to this one.
	const { python, env } = jobAt(jobPython(values.python));
	const pi = values.pi?.trim() || process.env.PI_EMBODIED_PI?.trim() || "pi";
	const store = values.store?.trim() || process.env.PI_EMBODIED_DIRS_RECORDS?.trim();
	const proposer = values.model ? { kind: "model", model: values.model } : { kind: "files", dir: resolve(values.proposals) };

	mkdirSync(dir, { recursive: true });
	/** @type {import("../infra/morphology.ts").Morph} */
	const morph = { search: SEARCH, env: ENV_ID, proposer, rounds, samples, keep, min_dx: minDx, candidates: [], best: null, archive: [], gate: null }; // biome-ignore format: one object
	const save = () => writeFileSync(join(dir, "morph.json"), `${JSON.stringify(morph, null, 2)}\n`);
	const rel = (p) => p.slice(dir.length + 1);
	let archived = null; // the archive record of the round before
	let ended = false;
	for (let r = 0; r < rounds && !ended; r++) {
		const elites = topK(morph.candidates, keep).map((c) => ({ params: c.body.params, score: c.score }));
		const failed = morph.candidates.filter((c) => c.status !== "trained" && c.error).map((c) => ({ error: c.error }));
		const prompt = roundPrompt(r, elites, failed);
		for (let k = 0; k < samples; k++) {
			const here = join(dir, `round-${r}`, String(k));
			/** @type {import("../infra/morphology.ts").Candidate} */
			const c = { round: r, index: k, source: null, status: "refused", sha256: null, error: null, score: null, evaluation: null, body: null, train: null, records: null }; // biome-ignore format: one object
			let proposal;
			if (files) {
				const name = files[r * samples + k];
				if (name === undefined) {
					ended = true;
					break;
				}
				c.source = name;
				mkdirSync(here, { recursive: true });
				const file = join(proposer.dir, name);
				// A file past the limit is not read: its size is the refusal.
				const size = statSync(file).size;
				if (size > PARAMS_BYTES) c.error = `the parameters are ${size} bytes; at most ${PARAMS_BYTES} are taken`;
				else proposal = readFileSync(file);
			} else {
				mkdirSync(here, { recursive: true });
				writeFileSync(join(here, "prompt.md"), `${prompt}\n`);
				const args = ["-p", "--no-session", "--no-tools", "--no-extensions", "--no-skills", "--no-context-files",
					"--model", values.model, "--system-prompt", SYSTEM_PROMPT]; // biome-ignore format: one list
				if (values.thinking) args.push("--thinking", values.thinking);
				const asked = spawnSync(pi, [...args, prompt], { encoding: "utf8", timeout: PROPOSE_MS, maxBuffer: 16 << 20 });
				if (asked.error) throw new Error(`${pi}: ${asked.error.message}`);
				if (asked.status !== 0)
					throw new Error(`the proposer exited ${asked.status ?? asked.signal}: ${(asked.stderr || "").trim().slice(-400)}`);
				writeFileSync(join(here, "reply.md"), asked.stdout);
				const got = extractParams(asked.stdout);
				if ("error" in got) c.error = got.error;
				else proposal = Buffer.from(got.text);
			}
			if (proposal !== undefined) c.error = paramsError(proposal) ?? null;
			if (proposal !== undefined && c.error === null) {
				writeFileSync(join(here, "proposal.json"), proposal);
				const out = join(here, "body");
				// In the proposal's directory: MuJoCo logs an unstable simulation into the working directory (MUJOCO_LOG.TXT),
				// and that belongs with the body it is of, not where the search was started from. The paths are absolute.
				const made = spawnSync(python, ["-m", "pi_embodied_services.rl.bodies", "--params", join(here, "proposal.json"), "--out", out], {
					cwd: here,
					env,
					encoding: "utf8",
					maxBuffer: 16 << 20,
				});
				if (made.error) throw new Error(`${python}: ${made.error.message}`);
				if (made.status === EXIT_REFUSED) c.error = jobReason(made.stderr, "rl.bodies");
				// Any other failure is the job's, not the proposal's (no MuJoCo, a directory it cannot write): no later one would run.
				else if (made.status !== 0)
					throw new Error(`the body job exited ${made.status ?? made.signal}: ${jobReason(made.stderr, "rl.bodies")}`);
				else {
					const { account } = readBody(out);
					// The account is of the bytes this run handed over, or it is no account of this proposal.
					if (account.source.sha256 !== sha256(proposal))
						throw new Error(`${join(out, "body.json")} is the account of other parameters than ${join(here, "proposal.json")}`);
					c.sha256 = account.xml.sha256;
					c.body = { dir: rel(out), links: account.links, params: account.params, mujoco: account.mujoco }; // biome-ignore format: one object
					const train = join(here, "train");
					const job = ["-m", "pi_embodied_services.rl.train", ...trainArgs(train, join(out, account.xml.file), minDx)];
					for (const o of ["steps", "seed", "eval-episodes"]) if (values[o] !== undefined) job.push(`--${o}`, values[o]);
					for (const s of sets) job.push(...s);
					const ran = spawnSync(python, job, { cwd: here, env, encoding: "utf8", maxBuffer: 64 << 20 });
					if (ran.error) throw new Error(`${python}: ${ran.error.message}`);
					// A training that failed is this body's failure, and so is one whose account cannot be read (no
					// train.json, text that is no JSON, a policy file that is not the one it names): the body is in the
					// account with the reason and the search goes on to the next.
					let training = null;
					c.status = "failed";
					if (ran.status !== 0) c.error = jobReason(ran.stderr, "rl.train");
					else {
						try {
							training = readTraining(train).training;
						} catch (e) {
							const why = (e instanceof Error ? e.message : String(e)).replaceAll(`${dir}/`, "");
							c.error = `the training's account cannot be read: ${why.length > 600 ? `${why.slice(0, 600)}...` : why}`;
						}
					}
					if (training) {
						// The job's own account must be of this body before anything of it is scored or stored.
						const asset = bodyRecord(out, account, { proposer: values.model ? proposer : { kind: "files", file: c.source } });
						const wrong = environmentTie(training, asset);
						if (wrong) throw new Error(`${join(train, "train.json")} is not a training of the body beside it: ${wrong}`);
						// A policy that drove the body unstable while it was evaluated has no score: the body fails.
						const blown = unstableError(training);
						if (blown) c.error = blown;
						else {
							c.evaluation = scoredOf(training);
							c.score = c.evaluation.mean_x_displacement;
							c.status = "trained";
							c.train = rel(train);
							if (store) {
								const kept = writeArtifact(store, asset).record;
								const ck = writeArtifact(store, checkpointRecord(train, training, [kept.id])).record;
								const report = writeArtifact(store, reportRecord(train, rlReport(training), [kept.id])).record;
								c.records = { asset: kept.id, checkpoint: ck.id, report: report.id };
							}
						}
					}
				}
			}
			morph.candidates.push(c);
			const [best] = topK(morph.candidates, 1);
			morph.best = best ? { round: best.round, index: best.index, sha256: best.sha256, score: best.score } : null;
			save();
			console.error(
				`round ${r} body ${k}: ${c.status}${c.score === null ? `: ${c.error}` : `, ${c.score.toFixed(3)} m forward, success rate ${c.evaluation.success_rate}`}`,
			);
		}
		// The round's archive: the elites the next round's prompt starts from. A round that proposed nothing has none.
		if (morph.candidates.some((c) => c.round === r)) {
			const body = archiveOf({ search: SEARCH, round: r, keep, score: SCORE }, morph.candidates, (c) => c.records?.asset ?? null);
			if (store) archived = writeArtifact(store, archiveRecord(body, archived, dir)).record.id;
			morph.archive.push({ round: r, elites: body.elites.map((e) => e.sha256), record: store ? archived : null });
			save();
		}
	}
	const best = morph.best && morph.candidates.find((c) => c.round === morph.best.round && c.index === morph.best.index);
	if (best?.records) {
		const gate = fileURLToPath(new URL("./gate.mjs", import.meta.url));
		// The second command takes the id the first prints.
		morph.gate = [
			shellLine(["node", gate, "propose", "--kind", "morphology", "--candidate", best.records.asset, "--gate", "train_success",
				"--episodes", String(episodes), "--threshold", String(GATE_THRESHOLD), "--store", store]), // biome-ignore format: one line
			`${shellLine(["node", gate, "decide"])} '<revision>' ${shellLine(["--evidence", best.records.report, "--store", store])}`,
		];
		console.error(`put the best body to the gate:\n  ${morph.gate.join("\n  ")}`);
	}
	save();
	console.log(values.text ? morphText(morph) : JSON.stringify(morph, null, 2));
	if (!morph.best) process.exit(1);
} catch (e) {
	console.error(`morph: ${e instanceof Error ? e.message : e}`);
	process.exit(1);
}
