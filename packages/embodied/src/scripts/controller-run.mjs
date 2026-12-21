#!/usr/bin/env node
/**
 * controller-run.mjs <dir> [--env <id> --controller <file> --hz <rate> [--late apply|drop] [--episodes <n>]
 *                           [--max-steps <n>] [--seed <n>] [--kwargs <json>] [--limits <file> [--limits-mode refuse|clamp]]
 *                           [--timeout <s>] [--import <module>]... [--python <exe>]] [--store <dir>] [--text]
 *
 * With --env, runs the controller job (`python -m pi_embodied_services.utils.controller_exec`) into <dir>: a
 * controller program, Python text whose `step(obs)` is called once per control tick and returns the action, ridden
 * at --hz on a gymnasium environment made as the gym bridge makes one (--env is a registered id or
 * `module:callable`, with --kwargs), with no language model. An answer later than the period is held for and then
 * applied (--late apply) or dropped; --limits holds every action to the shared limit filter. The program is someone
 * else's code and rides in the services' sandbox: on a host that cannot give it a uid of its own (not root on
 * Linux) the job is refused, exit 3, unless the operator waived isolation for a host isolated another way
 * (PI_EMBODIED_CODE_ALLOW_UNISOLATED=1 in the environment), and the account says which it was. The sandbox does not
 * cut the network. The arguments are checked here before the interpreter starts. The interpreter is the training
 * job's: --python, else $PI_EMBODIED_RL_PYTHON, else python3; it needs numpy, the environment's own packages and
 * what the gym bridge imports. Without --env, <dir> is a job that already ran, here or on another host.
 *
 * Either way the directory is then read (src/infra/controller.ts) and its `trajectories` record is printed as JSON;
 * --text prints the few-line summary instead. The record's body is the job's account, which names the composition
 * that ran (`composition`: the environment, `act/controller`, and `exec/safety` when limits were given), judged or
 * not. With a record store (--store, else $PI_EMBODIED_DIRS_RECORDS) the record is stored, and, when the
 * environment judged every ride, their verdicts as an `eval_report` under it; the ids go to stderr. Exit 1 when the
 * job is refused or fails, or the directory's files are not the ones its controller.json names.
 */
import { spawnSync } from "node:child_process";
import { parseArgs } from "node:util";
import { controllerReport, jobArgs, readRun, runRecord, runText } from "../infra/controller.ts";
import { reportRecord } from "../infra/eval-report.ts";
import { writeArtifact } from "../infra/records.ts";
import { jobEnv, jobPython } from "../infra/rl-train.ts";

const USAGE =
	"usage: controller-run.mjs <dir> [--env <id> --controller <file> --hz <rate> [--limits <file>] ...] [--store <dir>] [--text]";
const JOB_ONLY = ["controller", "hz", "late", "episodes", "max-steps", "seed", "kwargs", "limits", "limits-mode", "timeout", "import", "python"]; // biome-ignore format: one list
/** The job's exit status when the host cannot isolate the program (the services' `rl/sandbox.py`). */
const NOT_ISOLATED = 3;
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
		if (stray.length) throw new Error(`--${stray[0]} is the controller job's: it needs --env`);
	} else {
		const args = jobArgs(dir, values);
		const python = jobPython(values.python);
		const ran = spawnSync(python, args, { stdio: ["ignore", "ignore", "inherit"], env: jobEnv() });
		if (ran.error) throw new Error(`${python}: ${ran.error.message}`);
		if (ran.status === NOT_ISOLATED)
			throw new Error(
				"the controller job exited 3: this host cannot run the program isolated, and nothing of it ran (the job's own message says what to do)",
			);
		if (ran.status !== 0) throw new Error(`the controller job exited ${ran.status ?? ran.signal}`);
	}
	const { run } = readRun(dir);
	let record;
	if (store) {
		const keep = (r) => {
			const kept = writeArtifact(store, r);
			console.error(`${kept.existed ? "already stored" : "stored"} ${kept.record.id} in ${store}`);
			return kept.record;
		};
		record = keep(runRecord(dir, run));
		// Only verdicts make a report: an environment that names no success (CartPole, Pendulum) leaves its returns
		// and its composition in the record.
		if (run.evaluation.success_rate !== null) keep(reportRecord(dir, controllerReport(run), [record.id]));
	} else record = runRecord(dir, run);
	console.log(values.text ? runText(run) : JSON.stringify(record, null, 2));
} catch (e) {
	console.error(`controller-run: ${e instanceof Error ? e.message : e}`);
	process.exit(1);
}
