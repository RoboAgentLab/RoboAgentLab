/**
 * `act/reward` and `exec/rl_train` as records (./records.ts): a reward program is a `reward` record, and the policy a
 * training job made under it is a `checkpoint` record whose parent is that reward.
 *
 * A reward program is Python text that defines `reward(obs, action, next_obs, info)` (the services' `rl/reward.py`
 * states and checks the form). The training job (`python -m pi_embodied_services.rl.train`) writes a directory:
 * `train.json`, `policy.npz`, and `reward.py` when it trained under a program. This module reads such a directory,
 * whoever ran the job and wherever, and refuses one whose files are not the ones `train.json` names: the policy's and
 * the reward program's SHA-256 are checked against the bytes beside it.
 *
 * The checkpoint's body is the job's own account: the environment and the keyword arguments it was made with
 * (./env-kwargs.ts: `kwargs`, and `assets` for the ones that named a file, by the SHA-256 of its bytes), the
 * hyperparameters and seed, the curve, and the evaluation of the final policy under the environment's own reward,
 * which is the number a reward is judged by. The policy file stays where the job wrote it; the record carries its
 * name and digest. A kwarg's file stays where it was too: the account names its path and digest, and this reader
 * does not look for it, since a job may have run on another host.
 */

import { createHash } from "node:crypto";
import { existsSync, readFileSync } from "node:fs";
import { join, resolve } from "node:path";
import { fileURLToPath } from "node:url";
import { type Assets, accountKwargsError, type Kwargs } from "./env-kwargs.ts";
import { type Artifact, makeArtifact } from "./records.ts";

/** The parameters a reward program's `reward` takes (the services' `rl/reward.py` SIGNATURE). */
export const SIGNATURE = ["obs", "action", "next_obs", "info"] as const;

export type Reward = { language: "python"; signature: string[]; env: string; sha256: string; source: string };

export type Evaluation = {
	episodes: number;
	mean_task_return: number;
	min_task_return: number;
	mean_length: number;
	success_rate: number | null;
	/** Per evaluation episode, in seed order (jobs since `evo/reward`; older ones lack them). */
	task_returns?: number[];
	lengths?: number[];
	/** The environment's success flag per episode; null for an episode that reported none. */
	successes?: (boolean | null)[];
	/**
	 * How far each evaluation episode moved the body forward, in metres, and the mean: only from an environment whose
	 * every episode reports it (`PiSwimmer-v0`, `evo/morphology`).
	 */
	x_displacements?: number[];
	mean_x_displacement?: number;
	/** How many of those episodes ended unstable: each reports 0 m, which is no measurement. */
	unstable_episodes?: number;
};
export type CurvePoint = {
	steps: number;
	episodes: number;
	mean_return: number | null;
	mean_task_return: number | null;
	/** Per term, the mean of its sum over those episodes: only under a reward program that returned its terms. */
	terms?: Record<string, number>;
};
export type Training = {
	env: string;
	/** The keyword arguments the environment was made with (--kwargs) that named no file; jobs before them lack it. */
	kwargs?: Kwargs;
	/** The --kwargs that named a file, by kwarg name: the path the environment was given, and the bytes' SHA-256. */
	assets?: Assets;
	imports: string[];
	gymnasium: string;
	spaces: { obs_dim: number; kind: string; act_dim: number };
	reward_sha256: string | null;
	trainer: string;
	/** The versions of what trained, for a trainer that is not the services' own. */
	trainer_versions?: Record<string, string>;
	config: Record<string, number>;
	seed: number;
	curve: CurvePoint[];
	evaluation: Evaluation;
	/** The isolated job's judgement of the evaluation's episodes by a checker (--checker), when it was given one. */
	checker?: { sha256: string; horizon: number; verdicts: boolean[]; checker_rate: number } | null;
	/** The policy the isolated job started from (--init), when it was given one. */
	init?: { file: string; sha256: string } | null;
	policy: { file: string; sha256: string };
};

export const sha256 = (bytes: Buffer | string) => createHash("sha256").update(bytes).digest("hex");

/** The interpreter a services job runs under: the one given, else $PI_EMBODIED_RL_PYTHON, else python3. */
export const jobPython = (given?: string): string =>
	given?.trim() || process.env.PI_EMBODIED_RL_PYTHON?.trim() || "python3";

/** The environment of such a job: this one, with the repository's services first on the import path. */
export function jobEnv(): NodeJS.ProcessEnv {
	const services = fileURLToPath(new URL("../../../../services/", import.meta.url));
	return { ...process.env, PYTHONPATH: [services, process.env.PYTHONPATH].filter(Boolean).join(":") };
}

/**
 * The interpreter and environment of a job that is run in a directory of its own (spawn's `cwd`) instead of where the
 * operator stood. MuJoCo writes MUJOCO_LOG.TXT into the working directory when a simulation goes unstable, and a
 * launcher that runs many jobs must not leave that in the directory it was started from. What was relative to that
 * directory is made absolute here, since the job would read it against its own: an interpreter named by a path (a
 * bare command name is looked up on PATH as before), and every entry of an inherited PYTHONPATH. The job's own
 * arguments are the launcher's to make absolute.
 */
export function jobAt(python: string): { python: string; env: NodeJS.ProcessEnv } {
	const env = jobEnv();
	return {
		python: python.includes("/") ? resolve(python) : python,
		env: { ...env, PYTHONPATH: (env.PYTHONPATH ?? "").split(":").filter(Boolean).map((e) => resolve(e)).join(":") },
	}; // biome-ignore format: one object
}
const isObject = (v: unknown): v is Record<string, unknown> => !!v && typeof v === "object" && !Array.isArray(v);
const isNumber = (v: unknown): v is number => typeof v === "number" && Number.isFinite(v);

/** A reward program as a `reward` record; `env` is the environment it was written for. */
export function rewardRecord(source: string, env: string, parents: string[] = []): Artifact<Reward> {
	if (!source.trim()) throw new Error("the reward program is empty");
	const body: Reward = { language: "python", signature: [...SIGNATURE], env, sha256: sha256(source), source };
	return makeArtifact("reward", body, { pipeline: "act/reward", params: { provider: "file" }, parents });
}

/** What is wrong with a `train.json`'s content, or undefined. */
export function trainingError(t: unknown): string | undefined {
	if (!isObject(t)) return "not an object";
	if (typeof t.env !== "string" || !t.env) return "env is not a name";
	if (typeof t.trainer !== "string" || !t.trainer) return "trainer is not a name";
	if (!Number.isInteger(t.seed)) return "seed is not a whole number";
	if (t.reward_sha256 !== null && !(typeof t.reward_sha256 === "string" && /^[0-9a-f]{64}$/.test(t.reward_sha256)))
		return "reward_sha256 is neither null nor a SHA-256";
	if (!isObject(t.config) || !Object.values(t.config).every(isNumber)) return "config is not a table of numbers";
	if (!isObject(t.policy) || typeof t.policy.file !== "string" || !/^[\w.-]+$/.test(t.policy.file))
		return "policy.file is not a file name";
	if (typeof t.policy.sha256 !== "string" || !/^[0-9a-f]{64}$/.test(t.policy.sha256))
		return "policy.sha256 is not a SHA-256";
	const e = t.evaluation;
	if (!isObject(e) || !Number.isInteger(e.episodes) || (e.episodes as number) < 1)
		return "evaluation.episodes is not a count";
	if (!isNumber(e.mean_task_return)) return "evaluation.mean_task_return is not a number";
	if (e.success_rate !== null && !(isNumber(e.success_rate) && e.success_rate >= 0 && e.success_rate <= 1))
		return "evaluation.success_rate is neither null nor a rate";
	if (!Array.isArray(t.curve) || !t.curve.every((p) => isObject(p) && Number.isInteger(p.steps)))
		return "curve is not a list of points";
	if (!t.curve.every((p) => p.terms === undefined || (isObject(p.terms) && Object.values(p.terms).every(isNumber))))
		return "a curve point's terms are not a table of numbers";
	return accountKwargsError(t);
}

/**
 * A training job's directory: its `train.json`, and the reward program beside it when it trained under one. Throws
 * when `train.json` is missing or malformed, or when the policy file or the reward program is not the one it names.
 */
export function readTraining(dir: string): { training: Training; reward: string | null } {
	const file = join(dir, "train.json");
	if (!existsSync(file)) throw new Error(`${file}: no such file (the training job writes it last)`);
	let training: Training;
	try {
		training = JSON.parse(readFileSync(file, "utf8"));
	} catch (e) {
		throw new Error(`${file}: ${e instanceof Error ? e.message : e}`);
	}
	const wrong = trainingError(training);
	if (wrong) throw new Error(`${file}: ${wrong}`);
	const policy = join(dir, training.policy.file);
	if (!existsSync(policy)) throw new Error(`${policy}: no such file, though ${file} names it`);
	if (sha256(readFileSync(policy)) !== training.policy.sha256)
		throw new Error(`${policy} is not the policy ${file} names (its SHA-256 differs)`);
	if (training.reward_sha256 === null) return { training, reward: null };
	const program = join(dir, "reward.py");
	if (!existsSync(program)) throw new Error(`${program}: no such file, though ${file} trained under a reward program`);
	const reward = readFileSync(program, "utf8");
	if (sha256(reward) !== training.reward_sha256)
		throw new Error(`${program} is not the reward program ${file} trained under (its SHA-256 differs)`);
	return { training, reward };
}

/** A training as a `checkpoint` record of `exec/rl_train`; `parents` name the reward record it trained under. */
export function checkpointRecord(dir: string, training: Training, parents: string[] = []): Artifact<Training> {
	return makeArtifact("checkpoint", training, {
		pipeline: "exec/rl_train",
		params: { trainer: training.trainer, seed: training.seed, ...training.config },
		run: resolve(dir),
		parents,
	});
}

/** The training in a few lines, for a terminal. */
export function trainingText(t: Training): string {
	const last = t.curve.at(-1);
	const e = t.evaluation;
	return [
		`${t.env}: ${t.trainer}, ${last ? last.steps : 0} steps, seed ${t.seed}, ${t.reward_sha256 ? `reward program ${t.reward_sha256.slice(0, 12)}` : "the environment's own reward"}`,
		`evaluation over ${e.episodes} episodes: mean task return ${e.mean_task_return.toFixed(2)}${e.success_rate === null ? "" : `, success rate ${(100 * e.success_rate).toFixed(0)}%`}`,
	].join("\n");
}
