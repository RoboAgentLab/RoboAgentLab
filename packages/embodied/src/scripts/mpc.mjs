#!/usr/bin/env node
/**
 * mpc.mjs <dir> [--env <id> [--planner mppi|cem] [--horizon <n>] [--samples <n>] [--iterations <n>] [--noise <x>]
 *                [--temperature <x> | --elites <n>] [--episodes <n>] [--max-steps <n>] [--seed <n>]
 *                [--reward <file>] [--import <module>]... [--kwargs <json object>] [--python <exe>]]
 *               [--store <dir>] [--text]
 *
 * With --env, runs the planning job (`python -m pi_embodied_services.mpc.plan`) into <dir>: MPPI or CEM over action
 * sequences for a gymnasium environment with a Box action space, rolled out on in-process copies of the environment
 * itself, with no language model and on a CPU. The planner maximises the environment's own reward, or an operator's
 * reward program (--reward, Python text defining `reward(obs, action, next_obs, info)`); a program a model wrote is
 * refused, since it would be loaded in the planning process. --kwargs is a JSON object of the keyword arguments both
 * copies of the environment are made with (src/infra/env-kwargs.ts); a string among them with a `/` in it that names an
 * existing file is recorded by the file's SHA-256 (`assets`). The arguments are checked here before the interpreter
 * starts. The interpreter is the training job's: --python, else $PI_EMBODIED_RL_PYTHON, else python3; it needs numpy
 * and gymnasium. Without --env, <dir> is a job that already ran, here or on another host.
 *
 * Either way the directory is then read (src/infra/mpc.ts) and its `trajectories` record is printed as JSON; --text
 * prints the few-line summary instead. The record's body is the job's account, which names the composition that ran
 * (`composition`: the environment, the planner, the registry modules), judged or not. With a record store (--store, else $PI_EMBODIED_DIRS_RECORDS) the reward
 * program is stored as a `reward` record, the episodes as its child, and, when the environment judged every episode,
 * their verdicts as an `eval_report` of both; the ids go to stderr. Exit 1 when the job is refused or fails, or the
 * directory's files are not the ones its mpc.json names.
 */
import { spawnSync } from "node:child_process";
import { parseArgs } from "node:util";
import { reportRecord } from "../infra/eval-report.ts";
import { jobArgs, mpcReport, planningRecord, planningText, readPlanning } from "../infra/mpc.ts";
import { writeArtifact } from "../infra/records.ts";
import { jobEnv, jobPython, rewardRecord } from "../infra/rl-train.ts";

const USAGE = "usage: mpc.mjs <dir> [--env <id> [--planner mppi|cem] [--reward <file>] ...] [--store <dir>] [--text]";
const JOB_ONLY = ["planner", "horizon", "samples", "iterations", "noise", "temperature", "elites", "episodes", "max-steps", "seed", "reward", "import", "kwargs", "python"]; // biome-ignore format: one list
try {
	const { values, positionals } = parseArgs({
		allowPositionals: true,
		options: {
			env: { type: "string" },
			...Object.fromEntries(JOB_ONLY.map((k) => [k, { type: "string", multiple: k === "import" }])),
			store: { type: "string" },
			text: { type: "boolean" },
		},
	});
	if (positionals.length !== 1) throw new Error(USAGE);
	const dir = positionals[0];
	const store = values.store?.trim() || process.env.PI_EMBODIED_DIRS_RECORDS?.trim();
	if (values.env === undefined) {
		const stray = JOB_ONLY.filter((k) => values[k] !== undefined);
		if (stray.length) throw new Error(`--${stray[0]} is the planning job's: it needs --env`);
	} else {
		const args = jobArgs(dir, values, store);
		const python = jobPython(values.python);
		const ran = spawnSync(python, args, { stdio: ["ignore", "ignore", "inherit"], env: jobEnv() });
		if (ran.error) throw new Error(`${python}: ${ran.error.message}`);
		if (ran.status !== 0) throw new Error(`the planning job exited ${ran.status ?? ran.signal}`);
	}
	const { planning, reward } = readPlanning(dir);
	let record;
	if (store) {
		const keep = (r) => {
			const kept = writeArtifact(store, r);
			console.error(`${kept.existed ? "already stored" : "stored"} ${kept.record.id} in ${store}`);
			return kept.record;
		};
		const parents = reward === null ? [] : [keep(rewardRecord(reward, planning.env)).id];
		record = keep(planningRecord(dir, planning, parents));
		// Only verdicts make a report: an environment that names no success (Pendulum) leaves its returns and its
		// composition in the record.
		if (planning.evaluation.success_rate !== null)
			keep(reportRecord(dir, mpcReport(planning), [...parents, record.id]));
	} else record = planningRecord(dir, planning);
	console.log(values.text ? planningText(planning) : JSON.stringify(record, null, 2));
} catch (e) {
	console.error(`mpc: ${e instanceof Error ? e.message : e}`);
	process.exit(1);
}
