/**
 * `evo/reward`: a trained policy's evaluation as an `eval_report` (./eval-report.ts), so the revision gate (./gate.ts)
 * can keep a reward program only when the policy trained under it does better than the one trained under its parent.
 *
 * The report is built from an `exec/rl_train` job's directory (./rl-train.ts readTraining checks its policy and reward
 * program): one episode per evaluation episode, in seed order, judged by the job's checker when it was given one
 * (`--checker`, its per-episode verdicts), else by the environment's own success flag (every episode must report one).
 * A job whose episodes neither judged cannot be evidence. Its composition holds what must be equal for two rewards to be
 * compared: the environment (`robot` is `gym:<env>`), the keyword arguments it was made with (`kwargs` among the
 * params, when it was given any; the ones that named a file are `assets` instead, by the file's SHA-256, so no path is
 * compared), the trainer and its config, the seed, the evaluation's size, the judge (`checker:<sha256>` or `env`), the
 * policy it started from, and the modules `act/reward` and `exec/rl_train`; the reward program itself is not in it,
 * since it is what a reward revision changes (the gate's ALLOWED_DIFF for `reward` is empty, so everything else must
 * match). A job that ran before the jobs took kwargs made its environment with none, and its report composes with a
 * later one made with none.
 *
 *   node src/scripts/rl-report.mjs <job dir> --parent <reward record> --store <dir>
 */

import { assetDigests, kwargsParam } from "./env-kwargs.ts";
import type { Composition, Episode, EvalReport } from "./eval-report.ts";
import type { Training } from "./rl-train.ts";

export type Judged = { verdicts: boolean[]; judge: string };

/** The verdict of every evaluation episode, and who gave them; throws when the job cannot say. */
export function verdictsOf(t: Training): Judged {
	if (t.checker) {
		if (t.checker.verdicts.length !== t.evaluation.episodes || t.checker.verdicts.some((v) => typeof v !== "boolean"))
			throw new Error(
				`the checker judged ${t.checker.verdicts.length} episodes, the evaluation ran ${t.evaluation.episodes}`,
			);
		return { verdicts: t.checker.verdicts, judge: `checker:${t.checker.sha256}` };
	}
	const flags: unknown = t.evaluation.successes;
	if (!Array.isArray(flags))
		throw new Error(
			"the job records no per-episode results (it predates them, or is not an isolated training job): train it again",
		);
	if (flags.length !== t.evaluation.episodes || flags.some((f) => typeof f !== "boolean"))
		throw new Error(
			`${t.env} reported success on ${flags.filter((f) => typeof f === "boolean").length} of ${t.evaluation.episodes} evaluation episodes: give the training a checker (--checker) to judge every episode`,
		);
	return { verdicts: flags as boolean[], judge: "env" };
}

export function rlReport(t: Training): EvalReport {
	const { verdicts, judge } = verdictsOf(t);
	const lengths: unknown = t.evaluation.lengths;
	const steps = Array.isArray(lengths) && lengths.length === verdicts.length ? (lengths as number[]) : null;
	return jobReport(
		{
			robot: `gym:${t.env}`,
			planner: "rl_train",
			params: {
				trainer: t.trainer,
				config: t.config,
				seed: t.seed,
				imports: t.imports,
				gymnasium: t.gymnasium,
				eval_episodes: t.evaluation.episodes,
				judge,
				init: t.init?.sha256 ?? null,
				...kwargsParam(t),
			},
			modules: ["act/reward", "exec/rl_train"],
			assets: assetDigests(t),
		},
		verdicts,
		steps,
	);
}

/**
 * The report of a job that ran its own episodes with no language model (a training's evaluation, `exec/mpc`'s
 * planned episodes): one scored episode per verdict, `eval-<i>` in the job's order, under a composition that names
 * the environment, the job and its settings, the modules, and the files its environment was given (`assets`; none
 * when the job's account names none). `limits` is the digest of the limits file the job held its actions to
 * (`act/controller` with --limits), null for a job that takes none.
 */
export function jobReport(
	of: Pick<Composition, "robot" | "planner" | "params" | "modules"> & { assets?: Composition["assets"] },
	verdicts: boolean[],
	steps: number[] | null,
	limits: string | null = null,
): EvalReport {
	const composition: Composition = {
		...of,
		assets: of.assets ?? {},
		model: null,
		thinking: null,
		aux_models: null,
		code_api: null,
		prompts: null,
		memory: null,
		skills: null,
		profile: null,
		limits,
		demos: null,
		preferences: null,
		code: [],
	};
	const episodes: Episode[] = verdicts.map((v, e) => ({
		id: `eval-${e}`,
		split: null,
		status: v ? "success" : "failure",
		success: v,
		claimed: null,
		env_steps: steps ? steps[e] : null,
		turns: null,
		tool_calls: null,
		cost_usd: null,
		tokens: null,
		exit_code: null,
	}));
	const successes = verdicts.filter(Boolean).length;
	return {
		suite: null,
		composition,
		episodes,
		totals: {
			episodes: episodes.length,
			scored: episodes.length,
			successes,
			rate: episodes.length ? successes / episodes.length : null,
			claimed_but_failed: 0,
			invalid: {},
			cost_usd: 0,
			tokens: { input: 0, output: 0 },
			tool_calls: 0,
			env_steps: steps ? steps.reduce((a, b) => a + b, 0) : 0,
		},
		splits: {},
		score: null,
		unassigned: [],
	};
}
