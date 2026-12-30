#!/usr/bin/env node
/**
 * rl-train.mjs <dir> [--env <id> [--trainer <name>] [--reward <file>] [--init <policy.npz>] [--steps <n>] [--seed <n>] [--eval-episodes <n>]
 *                     [--import <module>]... [--kwargs <json object>] [--set <name>=<value>]... [--python <exe>]]
 *                    [--store <dir>] [--text]
 *
 * With --env, runs the training job (`python -m pi_embodied_services.rl.train`) into <dir>:
 * a policy for a gymnasium environment under a reward program (--reward, Python text defining
 * `reward(obs, action, next_obs, info)`), or under the environment's own reward. --set passes a hyperparameter
 * (rollout, epochs, minibatch, lr, gamma, lam, clip, entropy, hidden). --trainer is ppo-numpy (the services' own PPO, the
 * default), sb3-ppo, sb3-sac or sb3-td3 (Stable-Baselines3), or rsl-rl-ppo (rsl_rl, also for `vec:<module>:<callable>`,
 * a vectorised simulator), each with hyperparameters of its own; the last four need their library in the interpreter
 * (services/README.md). --init starts ppo-numpy from a policy it made. --kwargs is a JSON object of the keyword
 * arguments the environment is made with (src/infra/env-kwargs.ts), checked here before the interpreter starts; a
 * string among them with a `/` in it that names an existing file is recorded by the file's SHA-256 (`assets` in
 * train.json), and the path is read against the directory this script runs in. The interpreter is --python, else
 * $PI_EMBODIED_RL_PYTHON, else python3; it needs numpy and gymnasium. Without --env, <dir> is a job that already ran,
 * here or on another host.
 *
 * Either way the directory is then read (src/infra/rl-train.ts) and its `checkpoint` record is printed as JSON;
 * --text prints the few-line summary instead. With a record store (--store, else $PI_EMBODIED_DIRS_RECORDS) the
 * reward program is stored as a `reward` record and the checkpoint as its child; the ids go to stderr. Exit 1 when the
 * job fails or the directory's files are not the ones its train.json names.
 */
import { spawnSync } from "node:child_process";
import { parseArgs } from "node:util";
import { parseKwargs } from "../infra/env-kwargs.ts";
import { writeArtifact } from "../infra/records.ts";
import { checkpointRecord, jobEnv, jobPython, readTraining, rewardRecord, trainingText } from "../infra/rl-train.ts";

const USAGE = "usage: rl-train.mjs <dir> [--env <id> [--reward <file>] [--steps <n>] ...] [--store <dir>] [--text]";
const JOB_ONLY = ["trainer", "init", "reward", "steps", "seed", "eval-episodes", "import", "kwargs", "set", "python"];
try {
	const { values, positionals } = parseArgs({
		allowPositionals: true,
		options: {
			env: { type: "string" },
			trainer: { type: "string" },
			init: { type: "string" },
			reward: { type: "string" },
			steps: { type: "string" },
			seed: { type: "string" },
			"eval-episodes": { type: "string" },
			import: { type: "string", multiple: true },
			kwargs: { type: "string" },
			set: { type: "string", multiple: true },
			python: { type: "string" },
			store: { type: "string" },
			text: { type: "boolean" },
		},
	});
	if (positionals.length !== 1) throw new Error(USAGE);
	const dir = positionals[0];
	if (values.env === undefined) {
		const stray = JOB_ONLY.filter((k) => values[k] !== undefined);
		if (stray.length) throw new Error(`--${stray[0]} is the training job's: it needs --env`);
	} else {
		parseKwargs(values.kwargs);
		const args = ["-m", "pi_embodied_services.rl.train", "--env", values.env, "--out", dir];
		for (const k of ["trainer", "init", "reward", "steps", "seed", "eval-episodes"])
			if (values[k] !== undefined) args.push(`--${k}`, values[k]);
		for (const m of values.import ?? []) args.push("--import", m);
		// As it was written: the job reads the same text, and decides there which kwargs are files.
		if (values.kwargs !== undefined) args.push("--kwargs", values.kwargs);
		for (const s of values.set ?? []) {
			const m = /^([a-z_]+)=(.*)$/s.exec(s);
			if (!m) throw new Error(`--set ${s}: expected <name>=<value>`);
			args.push(`--${m[1]}`, m[2]);
		}
		const python = jobPython(values.python);
		const ran = spawnSync(python, args, { stdio: ["ignore", "ignore", "inherit"], env: jobEnv() });
		if (ran.error) throw new Error(`${python}: ${ran.error.message}`);
		if (ran.status !== 0) throw new Error(`the training job exited ${ran.status ?? ran.signal}`);
	}
	const { training, reward } = readTraining(dir);
	const store = values.store?.trim() || process.env.PI_EMBODIED_DIRS_RECORDS?.trim();
	let record;
	if (store) {
		const parents = [];
		if (reward !== null) {
			const kept = writeArtifact(store, rewardRecord(reward, training.env));
			console.error(`${kept.existed ? "already stored" : "stored"} ${kept.record.id} in ${store}`);
			parents.push(kept.record.id);
		}
		const kept = writeArtifact(store, checkpointRecord(dir, training, parents));
		console.error(`${kept.existed ? "already stored" : "stored"} ${kept.record.id} in ${store}`);
		record = kept.record;
	} else record = checkpointRecord(dir, training);
	console.log(values.text ? trainingText(training) : JSON.stringify(record, null, 2));
} catch (e) {
	console.error(`rl-train: ${e instanceof Error ? e.message : e}`);
	process.exit(1);
}
