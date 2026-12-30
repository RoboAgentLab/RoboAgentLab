#!/usr/bin/env node
/**
 * admit.mjs sessions|trajectories|units <path>... [admission options] [--parent <record id>]... [--store <dir>]
 *           [--python <exe>]
 * admit.mjs --check <dataset record.json | record id> [--store <dir>]
 *
 * The admit step (`infra/admit`, src/infra/admit.ts): decides which recorded episodes may become training data and
 * prints the decisions as one `dataset` record: every episode with `kept` or `excluded`, the stage and provider that
 * excluded it and the reason, and the providers that ran with their parameters. The rules run in the services
 * (`python -m pi_embodied_services.admit`, whose options pass through as given):
 *
 *   sessions <session.jsonl | dir>...         planner sessions, by the planner export's rule: a success (any verdict
 *     with --include-failures) a model planned (--include-planner <type>[,...] adds types), without simulator ground
 *     truth on offer (--include-privileged) and not judged by a person (--include-operator)
 *   trajectories --robot R [--space S] <episode dir | dir of episode_*>...   raw Flywheel episodes that hold the
 *     robot's spec and that the environment judged a success (--include-failures); --joints KEY [--joint-columns
 *     0-5,7-12] [--joint-unit rad|deg] checks joint motion (--max-joint-jump-deg, default 30; --max-reversal-frac,
 *     default off); --limits FILE holds every action and joint step to a limits file (components/limits.py)
 *   units <root>                              unit-token rollouts, by Show-Harness's dataset contract
 *
 *   --against <instances.json | eval dir>     leaves out every episode of a task instance an evaluation holds
 *   --with-tasks                              lists each kept episode's task instance (sessions, trajectories): what
 *     the gate compares an evaluation of a checkpoint trained on them with
 *   --score <key> --min-score X --top-share S keeps a score at X or above, and the best share S (a session's score
 *     is a number of its result, a trajectory's is `return`)
 *   --keep-duplicates                         keeps episodes with the same content (default: the first one)
 *
 * The interpreter is --python, else $PI_EMBODIED_RL_PYTHON, else python3 (it needs numpy; trajectories and units
 * need what their readers need). With a record store (--store, else $PI_EMBODIED_DIRS_RECORDS) the record is stored
 * and its id goes to stderr; `--parent` names the records the episodes came from. `--check` reads a record back and
 * says whether it is an admit step's record that keeps an episode (what a trainer asks before it reads the data).
 * Exit 1 on a refusal; a record that keeps nothing is still written, and --check refuses it.
 */
import { spawnSync } from "node:child_process";
import { existsSync, readFileSync } from "node:fs";
import { resolve } from "node:path";
import { admittedError, datasetRecord } from "../infra/admit.ts";
import { readArtifact, writeArtifact } from "../infra/records.ts";
import { jobEnv, jobPython } from "../infra/rl-train.ts";

const USAGE =
	"usage: admit.mjs sessions|trajectories|units <path>... [options] [--parent <record id>]... [--store <dir>] [--python <exe>]\n       admit.mjs --check <dataset record.json | record id> [--store <dir>]";

/** Takes this script's own options out of the line; the rest is the admit job's. */
function split(argv) {
	const own = { parent: [], store: undefined, python: undefined, check: undefined };
	const rest = [];
	for (let i = 0; i < argv.length; i++) {
		const [flag, inline] = argv[i].startsWith("--") ? argv[i].split(/=(.*)/s, 2) : [argv[i]];
		const name = flag.slice(2);
		if (flag.startsWith("--") && name in own) {
			const value = inline ?? argv[++i];
			if (value === undefined) throw new Error(`${flag} needs a value`);
			if (name === "parent") own.parent.push(value);
			else own[name] = value;
		} else if (flag === "--out") throw new Error("--out is the job's own: the record goes to stdout or the store");
		else rest.push(argv[i]);
	}
	return { own, rest };
}

try {
	const { own, rest } = split(process.argv.slice(2));
	const store = own.store?.trim() || process.env.PI_EMBODIED_DIRS_RECORDS?.trim();
	if (own.check !== undefined) {
		if (rest.length) throw new Error(USAGE);
		let record;
		if (existsSync(own.check)) record = JSON.parse(readFileSync(own.check, "utf8"));
		else if (store) record = readArtifact(store, own.check);
		else throw new Error(`${own.check}: no such file, and no record store to look the id up in`);
		const error = admittedError(record);
		if (error) throw new Error(`${own.check}: ${error}`);
		const t = record.body.totals;
		console.error(`${record.id}: an admit step's record, ${t.kept} of ${t.episodes} episodes kept`);
		process.exit(0);
	}
	if (!rest.length) throw new Error(USAGE);
	const ran = spawnSync(jobPython(own.python), ["-m", "pi_embodied_services.admit", ...rest], {
		env: jobEnv(),
		encoding: "utf8",
		maxBuffer: 1 << 30,
		stdio: ["ignore", "pipe", "inherit"],
	});
	if (ran.error) throw new Error(`the admit job did not start: ${ran.error.message}`);
	if (ran.status !== 0) process.exit(ran.status ?? 1);
	const record = datasetRecord(JSON.parse(ran.stdout), {
		parents: own.parent,
		run: rest
			.filter((a) => !a.startsWith("--") && existsSync(a))
			.map((a) => resolve(a))
			.join(":"),
	});
	if (store) {
		const { record: kept, existed } = writeArtifact(store, record);
		console.error(`${existed ? "already stored" : "stored"} ${kept.id} in ${store}`);
		console.log(JSON.stringify(kept, null, 2));
	} else console.log(JSON.stringify(record, null, 2));
} catch (e) {
	console.error(`admit: ${e instanceof Error ? e.message : e}`);
	process.exit(1);
}
