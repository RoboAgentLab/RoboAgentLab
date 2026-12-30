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
 *
 * `evo/environment`: the same report may name the generated environment the job trained on as its parent, a `task`
 * record (./gen-task.ts) or a `scene` record (./gen-scene.ts), so the gate can keep an environment once a policy
 * trained on it passes. The job's own account must then be of that environment (`environmentTie`): a report that
 * names an environment its job did not run on is refused.
 *
 * `evo/morphology`: the parent may also be the body the job trained, an `asset` record that is a body (./asset.ts,
 * ./morphology.ts), held to the same kind of tie.
 */

import { isBodyAsset } from "./asset.ts";
import { assetDigests, kwargsParam } from "./env-kwargs.ts";
import type { Composition, Episode, EvalReport } from "./eval-report.ts";
import { isSceneTask, TASK_ENV_ID, TASK_ENV_MODULE } from "./gen-env.ts";
import { ENV_ID, ENV_MODULE, type SceneBody } from "./gen-scene.ts";
import type { TaskBody } from "./gen-task.ts";
import { ENV_ID as BODY_ENV_ID, ENV_MODULE as BODY_ENV_MODULE, BODY_KWARG } from "./morphology.ts";
import { canonical } from "./records.ts";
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

/**
 * What is wrong with naming the environment record `rec` as the one the job `t` trained on, or undefined. Only the
 * job's own account (`train.json`) is compared with the record's body, field by field.
 *
 * A `task`: the job's `env` is the task's `env`; its `checker.sha256` is the task's `checker_sha256` and its
 * `checker.horizon` the task's `horizon` (so the evaluation was judged by the task's own checker over episodes of
 * the task's length); and its environment was made as the task's was: `kwargs` equal (none and `{}` alike) and
 * `assets` equal by kwarg name and digest, never by path.
 *
 * A `task` on a scene (./gen-env.ts) has its goal in the environment, not in a checker: the job's `env` is PiTask-v0,
 * its `imports` exactly the one module that registers it, its only file the task's (`assets.task`, by digest), it had
 * no other kwargs and no checker.
 *
 * A `scene`: the job's `env` is PiScene-v0, and its `imports` are exactly the one module that registers that id
 * (`pi_embodied_services.scenes.env`); its `assets.scene.sha256` (the file the `scene` kwarg named) is the scene's
 * `xml_sha256`; and it had no checker, so the judge is the environment's own success flag. The id alone is a string
 * any imported module may register an environment under, and a later registration replaces an earlier one: with
 * another import, or one more, the success flag that judged the episodes need not be the platform's. The other kwargs
 * (the goal: `task`, `target`, `body`, `radius`, `start`) are the environment's, not the scene's, and are not compared.
 *
 * An `asset` that is a body (`evo/morphology`): the same tie as a scene's, on the body's environment. The job's `env`
 * is PiSwimmer-v0 and its `imports` exactly the one module that registers it (`pi_embodied_services.rl.swimmer`); its
 * `assets.body.sha256` (the file the `body` kwarg named) is the body's `xml_sha256`; and it had no checker. The other
 * kwarg (`min_dx`, the displacement that counts as success) is the environment's and is not compared: it stays in the
 * report's composition. An asset that is no body is no environment a job trains on.
 */
export function environmentTie(t: Training, rec: { id: string; kind: string; body: unknown }): string | undefined {
	if (rec.kind === "task" && isSceneTask(rec.body)) {
		if (t.env !== TASK_ENV_ID) return `the job ran on ${t.env}: a task on a scene is trained on in ${TASK_ENV_ID}`;
		if (!Array.isArray(t.imports) || t.imports.length !== 1 || t.imports[0] !== TASK_ENV_MODULE)
			return `the job imported ${Array.isArray(t.imports) && t.imports.length ? t.imports.join(", ") : "nothing"}: ${TASK_ENV_ID} is the platform's only when ${TASK_ENV_MODULE} is its one import (--import)`;
		if (canonical(assetDigests(t)) !== canonical(rec.body.assets))
			return "the job's task file is not the task's (assets.task.sha256 differs)";
		if (Object.keys(kwargsParam(t)).length) return "the job's environment was made with other kwargs than the task's";
		if (t.checker)
			return `the job was judged by a checker: the judge of a task on a scene is ${TASK_ENV_ID}'s own goal`;
		return undefined;
	}
	if (rec.kind === "task") {
		const task = rec.body as TaskBody;
		if (t.env !== task.env) return `the job ran on ${t.env}, the task is of ${task.env}`;
		if (!t.checker) return "the job had no checker: train it with the task's (--checker, --horizon)";
		if (t.checker.sha256 !== task.checker_sha256)
			return "the job was judged by another checker than the task's (its SHA-256 differs)";
		if (t.checker.horizon !== task.horizon)
			return `the job's checker judged episodes of ${t.checker.horizon} steps, the task's horizon is ${task.horizon}`;
		if (canonical(kwargsParam(t)) !== canonical(kwargsParam(task)))
			return "the job's environment was made with other kwargs than the task's";
		if (canonical(assetDigests(t)) !== canonical(task.assets ?? {}))
			return "the job's environment was given other files than the task's (assets differ by name or SHA-256)";
		return undefined;
	}
	if (rec.kind === "scene") {
		const scene = rec.body as SceneBody;
		if (t.env !== ENV_ID) return `the job ran on ${t.env}: a scene is trained on in ${ENV_ID}`;
		if (!Array.isArray(t.imports) || t.imports.length !== 1 || t.imports[0] !== ENV_MODULE)
			return `the job imported ${Array.isArray(t.imports) && t.imports.length ? t.imports.join(", ") : "nothing"}: ${ENV_ID} is the platform's only when ${ENV_MODULE} is its one import (--import)`;
		if (t.assets?.scene?.sha256 !== scene.xml_sha256)
			return "the job's scene file is not the scene's model (assets.scene.sha256 is not its xml_sha256)";
		if (t.checker) return `the job was judged by a checker: a scene's judge is ${ENV_ID}'s own success flag`;
		return undefined;
	}
	if (rec.kind === "asset" && isBodyAsset(rec.body)) {
		if (t.env !== BODY_ENV_ID) return `the job ran on ${t.env}: a body is trained in ${BODY_ENV_ID}`;
		if (!Array.isArray(t.imports) || t.imports.length !== 1 || t.imports[0] !== BODY_ENV_MODULE)
			return `the job imported ${Array.isArray(t.imports) && t.imports.length ? t.imports.join(", ") : "nothing"}: ${BODY_ENV_ID} is the platform's only when ${BODY_ENV_MODULE} is its one import (--import)`;
		if (t.assets?.[BODY_KWARG]?.sha256 !== rec.body.xml_sha256)
			return "the job's body file is not the body's model (assets.body.sha256 is not its xml_sha256)";
		if (t.checker) return `the job was judged by a checker: a body's judge is ${BODY_ENV_ID}'s own success flag`;
		return undefined;
	}
	return `${rec.id} is neither a task, a scene nor a body record`;
}

export function rlReport(t: Training): EvalReport {
	const { verdicts, judge } = verdictsOf(t);
	const lengths: unknown = t.evaluation.lengths;
	const steps = Array.isArray(lengths) && lengths.length === verdicts.length ? (lengths as number[]) : null;
	// Per-episode measurements a gate may compare (./gate.ts `metric`). A displacement is kept only when no episode
	// ended unstable: such an episode reports 0 m, which is no measurement, and the account does not say which it was.
	const each = (v: unknown) =>
		Array.isArray(v) && v.length === verdicts.length && v.every((x) => typeof x === "number" && Number.isFinite(x))
			? (v as number[])
			: null;
	const returns = each(t.evaluation.task_returns);
	const moved = t.evaluation.unstable_episodes ? null : each(t.evaluation.x_displacements);
	const metrics = { ...(returns ? { task_return: returns } : {}), ...(moved ? { x_displacement: moved } : {}) };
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
		null,
		metrics,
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
	metrics: Record<string, number[]> = {},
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
		harness: null,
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
		// Written only for a job with such numbers, so every other report keeps its bytes.
		...(Object.keys(metrics).length
			? { metrics: Object.fromEntries(Object.entries(metrics).map(([k, v]) => [k, v[e]])) }
			: {}),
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
