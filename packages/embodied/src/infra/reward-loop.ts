/**
 * `infra/reward_loop`: task → `reward`. A proposer (a planner model, or a folder of programs standing in for one)
 * writes reward programs for a gymnasium environment; each is trained by the isolated training job
 * (`python -m pi_embodied_services.rl.isolated`: the program runs in code mode's sandbox, the policy is scored outside
 * it by the environment's own reward); the next round's prompt carries the best program so far with its training
 * feedback, and the candidates that failed with their reason. This is the loop of Eureka (Ma et al., 2023), with the
 * environment's own return or success rate as the fitness the authors take from the task.
 *
 * A loop directory holds `loop.json` (the account, rewritten after every candidate) and per candidate
 * `round-<r>/<k>/`: `prompt.md` and `reply.md` (a model's), `reward.py` (the program taken), and `train/` (the job's
 * directory, read by ./rl-train.ts). With a record store every trained candidate is a `reward` record whose parent is
 * the best reward of the rounds before it, with its `checkpoint` record as child: the store keeps the lineage.
 *
 * With `--keep <k>` above 1 the loop keeps the k best programs so far instead of one (`mem/archive`, ./archive.ts):
 * the next round's prompt carries them best first, each with its feedback, the account names them per round, and with
 * a record store every round ends in an `archive` record. The archive is the loop's own selection: the lineage above,
 * and what a `reward` revision proposes to the gate, are the same with any k.
 *
 * Options, each off by default and then in no prompt and no account:
 * - `--terms`: a program may return `(total, {name: value})`. A program that does has each term's sum over an episode
 *   in its feedback, along the curve with its largest, mean and least value, and what to read from it: the reflection of
 *   Eureka (eureka/utils/prompts at 9eee428), as HARBOR and Agentic_Skill_Discovery also show per-term statistics.
 *   Terms in a program are taken without the flag too; the flag is what tells the proposer of them.
 * - `--source`: the prompt shows the environment's code with its reward cut out (rl/describe.py), as Eureka, DrEureka,
 *   AnyBipe, SDS, AutoStageRL, REvolve_2024 and CoRe show the proposer code of the environment.
 * - `--rank checker`: programs are ranked by the share of episodes the task's checker passes, not by the environment.
 * - `--corrections <n>`: a program that was refused or failed goes back with the reason for the same sample, as in
 *   Agentic_Skill_Discovery and Prompt2Policy, before the round goes on.
 * - `--archive <scheme>`: islands, MAP-Elites niches or a softmax draw over the k best (./population.ts). Each sample
 *   then has a prompt of its own, from the one or two parents drawn for it.
 */

import { createHash } from "node:crypto";
import type { Kwargs } from "./env-kwargs.ts";
import type { Origin, Scheme } from "./population.ts";
import type { Evaluation, Training } from "./rl-train.ts";

/** The environment as `rl.describe` prints it. */
export type EnvDescription = {
	env: string;
	observation_space: string;
	action_space: string;
	obs_dim: number;
	kind: "discrete" | "box";
	act_dim: number;
	action_low: number[] | null;
	action_high: number[] | null;
	max_episode_steps: number | null;
	reward_threshold: number | null;
	first_observation: number[];
	/** The keys of the numbers one step's info reports (what a generated task's checker sees). */
	info_keys?: string[];
	/** The environment's own documentation, without what it says of its reward; null when it has none. */
	documentation?: string | null;
	/** The environment class's code without its reward: only when it was asked for (`rl.describe --source`). */
	source?: string;
};

export type Candidate = {
	round: number;
	index: number;
	/** `trained`: scored; `refused`: no program in the reply, or the job refused it; `failed`: training failed. */
	status: "trained" | "refused" | "failed";
	sha256: string | null;
	error: string | null;
	score: number | null;
	evaluation: Evaluation | null;
	/** With the loop's `checker`: the share of the evaluation's episodes it passed (the job's own `checker_rate`). */
	checker_rate?: number;
	/** The job's directory, relative to the loop's. */
	train: string | null;
	/** Ids in the record store, when there was one. */
	records: { reward: string; checkpoint: string } | null;
	/** With --corrections: why each program of this sample before the last did not stand. */
	corrected?: string[];
	/** With --archive: what the program was proposed from. */
	origin?: Origin;
	/** With --archive cells: the numbers it is placed by, null when its training lacks one of them. */
	descriptor?: number[] | null;
};

/** The environment's own reward trained as every candidate is: what a program has to beat. */
export type Baseline = Pick<Candidate, "sha256" | "error" | "score" | "evaluation" | "checker_rate" | "train">;
/** The best program and the environment's own reward trained again on seeds the loop did not choose it by. */
export type Confirmation = { seeds: number[]; best: (number | null)[]; own: (number | null)[] };

export type Loop = {
	env: string;
	/** The environment's keyword arguments as --kwargs gave them (each training's account says which were files). */
	kwargs?: Kwargs;
	task: string;
	proposer: { kind: "model"; model: string } | { kind: "files"; dir: string };
	rounds: number;
	samples: number;
	/**
	 * The checker every training's evaluation was judged by as well (--checker), and the episode length it was given
	 * (--horizon; null: the job's default); an account without it had none.
	 */
	checker?: { file: string; sha256: string; horizon: number | null };
	/** The score a candidate is ranked by. */
	fitness: "success_rate" | "mean_task_return" | "checker_rate";
	/** --terms: the proposer was told that a program may return its terms. */
	terms?: true;
	/** --source: the SHA-256 of the environment's code as the prompts showed it. */
	source_sha256?: string;
	/** --corrections, when above 0. */
	corrections?: number;
	/** --archive: the scheme that keeps the programs, and with which numbers. */
	population?: Scheme;
	/** How many of the best programs the loop keeps (--keep), when more than one; an account without it kept one. */
	keep?: number;
	/** Left out of an account without one (--no-baseline). */
	baseline?: Baseline;
	candidates: Candidate[];
	best: { round: number; index: number; sha256: string; score: number } | null;
	/**
	 * With `keep`: per finished round, the elites' programs best first, and the `archive` record when there was a
	 * store.
	 */
	archive?: { round: number; elites: string[]; record: string | null }[];
	/** With --confirm, once the rounds are over: the scores by seed, null where a training failed. */
	confirm?: Confirmation;
};

/** The longest program a reply may hold (the job's own cap). */
export const PROGRAM_BYTES = 64 << 10;

export const SYSTEM_PROMPT = [
	"You write reward functions for reinforcement learning.",
	"A policy is trained with PPO on the environment under your reward, then judged only by the task's own measure: the environment's own return, or its success rate when it reports one.",
	"Reply with exactly one fenced ```python block that defines",
	"    def reward(obs, action, next_obs, info):",
	"returning one finite float. obs and next_obs are the observations before and after the step (numpy arrays), action the action taken, info the step's info dict; info['task_reward'] is the environment's own reward for the step.",
	"The program may import math and numpy only, and nothing else; keep the reward's scale moderate (roughly within [-10, 10] per step).",
	"Before the block, at most a few sentences on the idea.",
].join("\n");

/** What the system prompt adds with --terms. */
export const TERMS_TEXT = [
	"Better, return a pair: that float, and a dict of the terms it is the sum of, by name (at most 16; names are identifiers, values finite floats).",
	"You are then shown how each term went during training. Where a term is squashed, for example by an exponential, give it a scale of its own as a named constant.",
].join("\n");

/** What the system prompt adds with --rank checker, where the first lines name the environment's own measure. */
export const CHECKER_TEXT =
	"For this task the judge is a checker written for it, which passes or fails each episode of the trained policy: the share it passes is what counts, not the environment's own return.";

/** The proposer's system prompt: SYSTEM_PROMPT as it is unless an option adds to it. */
export const systemPrompt = (o: { terms?: boolean; checker?: boolean } = {}) =>
	[SYSTEM_PROMPT, ...(o.terms ? [TERMS_TEXT] : []), ...(o.checker ? [CHECKER_TEXT] : [])].join("\n");

/** The environment's own reward as a program: a loop's baseline. */
export const OWN_REWARD = 'def reward(obs, action, next_obs, info):\n    return float(info["task_reward"])\n';

/** What a prompt says of the baseline, after the task. */
export const baselineText = (feedback: string) =>
	[
		"",
		"",
		"The environment's own reward, info['task_reward'] returned as it is, trained in the same way:",
		feedback,
		"Your program is only of use when its policy does better than that one, and returning info['task_reward'] alone gives that policy again.",
	].join("\n");

const fmt = (v: number | null | undefined) => (v === null || v === undefined ? "n/a" : Number(v.toFixed(3)).toString());

/** The task and the environment, as the first part of every round's prompt. */
export function describeTask(task: string, d: EnvDescription): string {
	const lines = [
		`Task: ${task.trim()}`,
		"",
		`Environment: ${d.env}`,
		`Observation space: ${d.observation_space} (${d.obs_dim} numbers)`,
		`Action space: ${d.action_space} (${d.kind === "discrete" ? `one of ${d.act_dim} actions` : `${d.act_dim} numbers within [${d.action_low?.join(", ")}] .. [${d.action_high?.join(", ")}]`})`,
	];
	if (d.max_episode_steps !== null) lines.push(`Episodes end after at most ${d.max_episode_steps} steps.`);
	if (d.reward_threshold !== null) lines.push(`The environment counts a return of ${d.reward_threshold} as solved.`);
	lines.push(`A first observation (reset from seed 0): [${d.first_observation.join(", ")}]`);
	if (d.documentation) lines.push("", "The environment's own documentation:", d.documentation);
	if (d.source)
		lines.push(
			"",
			"The environment's code, without its reward (`...` stands where it was):",
			"```python",
			d.source.trimEnd(),
			"```",
			"reward() is given the observations, not this object: use the code to see what each number of them means.",
		);
	return lines.join("\n");
}

/** The terms' part of a feedback: per term its values along the shown points, their range, and what to read from them. */
function termsText(shown: Training["curve"]): string[] {
	const with_ = shown.filter((p) => p.terms);
	const names = [...new Set(with_.flatMap((p) => Object.keys(p.terms as Record<string, number>)))];
	if (!names.length) return [];
	return [
		"Each term's sum over an episode, at the same steps:",
		...names.map((n) => {
			const v = with_.map((p) => p.terms?.[n] ?? 0);
			const mean = v.reduce((a, b) => a + b, 0) / v.length;
			return `  ${n}: [${v.map(fmt).join(", ")}], max ${fmt(Math.max(...v))}, mean ${fmt(mean)}, min ${fmt(Math.min(...v))}`;
		}),
		"How to read the terms: a term whose values stay nearly the same is one the training could not optimise as it is, so change its scale or its constant, write it anew, or drop it; a term far larger than the others hides them, so scale it down; if the task itself never succeeds, write the whole reward anew.",
	];
}

/**
 * A trained candidate's training feedback: the fitness, then its curve (at most `points` points), then its terms when
 * its program returned any. `checked`: the programs are ranked by the checker's rate, which is then given too.
 */
export function feedback(t: Training, points = 10, checked = false): string {
	const e = t.evaluation;
	const step = Math.max(1, Math.ceil(t.curve.length / points));
	const shown = t.curve.filter((_, i) => i % step === 0 || i === t.curve.length - 1);
	return [
		`Evaluation of the final policy over ${e.episodes} episodes: mean task return ${fmt(e.mean_task_return)} (min ${fmt(e.min_task_return)}), mean episode length ${fmt(e.mean_length)}${e.success_rate === null ? "" : `, success rate ${fmt(e.success_rate)}`}.`,
		"During training (steps: mean reward under your program / mean task return, over the last finished episodes):",
		...shown.map((p) => `  ${p.steps}: ${fmt(p.mean_return)} / ${fmt(p.mean_task_return)}`),
		...termsText(shown),
		...(checked && t.checker
			? [
					`The task's checker passes ${fmt(t.checker.checker_rate)} of those evaluation episodes: programs are ranked by this.`,
				]
			: []),
	].join("\n");
}

/** A program a prompt shows: its text and its training feedback. */
export type Shown = { source: string; feedback: string };

/**
 * The bytes of programs one prompt carries when it shows more than one. A prompt is one argument of the proposer's
 * command, which Linux caps at 128 KiB, and a single program may already be PROGRAM_BYTES.
 */
export const ELITES_BYTES = 96 << 10;

/** The elites a prompt shows, best first: as many as fit `bytes` of program text, and always the best. */
export function fitting<S extends Shown>(elites: S[], bytes = ELITES_BYTES): S[] {
	let used = 0;
	return elites.filter((e, i) => {
		used += Buffer.byteLength(e.source);
		return i === 0 || used <= bytes;
	});
}

/**
 * Round `round`'s prompt: the task, then (after the first round) the best program with its feedback and what failed.
 * Given several programs (the loop's elites, best first), it shows each with its feedback; one of them reads as the
 * single best does.
 */
export function roundPrompt(
	head: string,
	round: number,
	best: Shown | Shown[] | null,
	failed: { error: string }[],
): string {
	const parts = [head, ""];
	const shown = best === null ? [] : Array.isArray(best) ? best : [best];
	if (round === 0 || !shown.length) parts.push("Write a reward function for this task.");
	else if (shown.length === 1)
		parts.push(
			"The best reward function so far:",
			"```python",
			shown[0].source.trimEnd(),
			"```",
			"",
			shown[0].feedback,
			"",
			"Write an improved reward function. Look at which parts of the training curve fall short of the task, and change the terms that should drive them; a term the policy ignores can be rescaled or dropped.",
		);
	else
		parts.push(
			`The ${shown.length} best reward functions so far, the best first:`,
			...shown.flatMap((e, i) => [
				"",
				`Reward function ${i + 1}:`,
				"```python",
				e.source.trimEnd(),
				"```",
				"",
				e.feedback,
			]),
			"",
			"Write a reward function that improves on all of them. Compare their training curves: keep the terms that the better ones share, and change the ones that fall short of the task; a term the policy ignores can be rescaled or dropped.",
		);
	parts.push(...reasonsText(failed));
	return parts.join("\n");
}

function reasonsText(failed: { error: string }[]): string[] {
	const reasons = [...new Set(failed.map((f) => f.error))].slice(0, 4);
	return reasons.length
		? ["", "Programs of earlier rounds that could not be trained, and why:", ...reasons.map((r) => `- ${r}`)]
		: [];
}

/**
 * The prompt for one candidate of an archive (--archive): from nothing, a change of one parent, or a combination of
 * two. The parents were drawn, so it does not call them the best.
 */
export function originPrompt(head: string, parents: Shown[], failed: { error: string }[]): string {
	const parts = [head, ""];
	const show = (e: Shown) => ["```python", e.source.trimEnd(), "```", "", e.feedback];
	if (!parents.length) parts.push("Write a reward function for this task.");
	else if (parents.length === 1)
		parts.push(
			"A reward function tried before:",
			...show(parents[0]),
			"",
			"Write a new reward function by changing this one: change, add or drop one term, guided by its training curve.",
		);
	else
		parts.push(
			...parents.flatMap((e, i) => [`${i ? "Another" : "A"} reward function tried before:`, ...show(e), ""]),
			"Write a new reward function that combines the two: take from each the terms its training curve speaks for.",
		);
	parts.push(...reasonsText(failed));
	return parts.join("\n");
}

/** The longest prompt a correction builds: it is one argument of a command, which Linux caps at 128 KiB. */
const ARGUMENT = 120 << 10;

/** The prompt that asks for the same sample again: the first prompt, the reply, and why its program did not stand. */
export function rewardCorrection(prompt: string, reply: string, reason: string): string {
	const fits = Buffer.byteLength(prompt) + Buffer.byteLength(reply) + 1024 <= ARGUMENT;
	return [
		prompt,
		"",
		"Your last reply:",
		fits ? reply.trim() : "(It is too long to be shown here.)",
		"",
		// After the reply: a model that reads the reply last copies it.
		`Its program could not be trained. Reason: ${reason}`,
		"Write the whole program again without that fault.",
	].join("\n");
}

/** `--corrections`: how many times a sample may be asked again, 0 to 3. */
export function correctionCount(given: string | undefined): number {
	if (given === undefined) return 0;
	if (!/^[0-3]$/.test(given)) throw new Error(`--corrections must be a whole number from 0 to 3, not ${given}`);
	return Number(given);
}

/**
 * The program in a reply: its last fenced block (```python, or a bare ```) that defines `reward`. An error sentence
 * when there is none, or when it is over the cap.
 */
export function extractProgram(reply: string): { source: string } | { error: string } {
	const blocks = [...reply.matchAll(/```[ \t]*(?:python|py)?[ \t]*\r?\n([\s\S]*?)```/g)].map((m) => m[1]);
	const found = blocks.filter((b) => /^\s*def\s+reward\s*\(/m.test(b)).at(-1);
	if (found === undefined) return { error: "the reply holds no fenced Python block that defines reward" };
	const source = `${found.trimEnd()}\n`;
	if (Buffer.byteLength(source) > PROGRAM_BYTES)
		return { error: `the program is ${Buffer.byteLength(source)} bytes; at most ${PROGRAM_BYTES} are taken` };
	return { source };
}

/**
 * The fitness of a trained candidate: its success rate when the environment reports one, else its mean task return; under
 * `checker_rate` the rate of the loop's checker, which every training of such a loop has.
 */
export function score(e: Evaluation, fitness: Loop["fitness"], checkerRate?: number): number {
	if (fitness === "checker_rate") {
		if (checkerRate === undefined) throw new Error("a loop ranked by its checker has a training without its rate");
		return checkerRate;
	}
	return fitness === "success_rate" && e.success_rate !== null ? e.success_rate : e.mean_task_return;
}

/**
 * The name of `score`'s rule, as an archive's `ranking` states it (./archive.ts): under `success_rate` a candidate
 * whose environment reported no success is scored by its mean task return, and the name says so.
 */
export const scoreRule = (fitness: Loop["fitness"]) =>
	fitness === "success_rate" ? "success_rate_else_mean_task_return" : fitness;

/** The best trained candidate: the highest score, the earlier one on a tie. */
export function bestOf(candidates: Candidate[]): Loop["best"] {
	let best: Loop["best"] = null;
	for (const c of candidates)
		if (c.status === "trained" && c.score !== null && c.sha256 && (best === null || c.score > best.score))
			best = { round: c.round, index: c.index, sha256: c.sha256, score: c.score };
	return best;
}

export const sha256 = (s: string) => createHash("sha256").update(s).digest("hex");

/** The last line of a job's stderr that says why it refused or failed (its `rl.<job>: ` line), else the tail. */
export function jobReason(stderr: string): string {
	const lines = stderr.trim().split("\n").filter(Boolean);
	const own = lines.filter((l) => /^rl\.\w+: /.test(l)).at(-1);
	const text = (own ?? lines.at(-1) ?? "the job failed without a reason").replace(/^rl\.\w+: /, "");
	return text.length > 600 ? `${text.slice(0, 600)}...` : text;
}

/**
 * The exit status of the isolated job when its --checker was at fault (the services' `rl/isolated.py` EXIT_CHECKER),
 * and of its `--check` when it refuses one. The checker is the operator's, not the model's: its refusal reads like a
 * program's ("the checker imports 'os'", "at most 65536 are taken"), so the status and not the sentence says whose
 * fault it was. A loop stops on it; the candidate is not recorded and the reason never reaches a prompt.
 */
export const CHECKER_FAULT = 4;

/**
 * Whether a job's refusal is about the program (the model's to fix) rather than the training. Asked only of a job
 * that did not exit CHECKER_FAULT: a checker's refusal matches too.
 */
export const refusedProgram = (reason: string) =>
	/^the reward program |^`reward` must take|imports '|at most \d+ are taken/.test(reason);

/** The loop in a few lines, for a terminal. */
export function loopText(l: Loop): string {
	const n = (s: Candidate["status"]) => l.candidates.filter((c) => c.status === s).length;
	// Ranked by the success rate only where the environment reported one for every trained candidate (`score`).
	const rate =
		l.fitness === "success_rate" && l.candidates.some((c) => c.evaluation && c.evaluation.success_rate !== null);
	const measure = l.fitness === "checker_rate" ? "checker rate" : rate ? "success rate" : "mean task return";
	const lines = [
		`${l.env}: ${l.candidates.length} candidates over ${l.rounds} rounds (${n("trained")} trained, ${n("refused")} refused, ${n("failed")} failed), ranked by ${measure}`,
	];
	for (let r = 0; r < l.rounds; r++) {
		const scores = l.candidates.filter((c) => c.round === r && c.score !== null).map((c) => c.score as number);
		if (scores.length) lines.push(`round ${r}: best ${fmt(Math.max(...scores))}`);
	}
	const last = l.archive?.at(-1);
	if (l.keep && last) lines.push(`archive: the best ${l.keep} kept, ${last.elites.length} after round ${last.round}`);
	if (l.population && last)
		lines.push(`archive: ${l.population.kind}, ${last.elites.length} kept after round ${last.round}`);
	const own = l.baseline;
	if (own)
		lines.push(
			`the environment's own reward: ${own.score === null ? `not trained: ${own.error}` : `${measure} ${fmt(own.score)}`}`,
		);
	lines.push(
		l.best
			? `best: round ${l.best.round} candidate ${l.best.index}, ${measure} ${fmt(l.best.score)} (reward ${l.best.sha256.slice(0, 12)})`
			: "best: none trained",
	);
	if (own && own.score !== null && l.best)
		lines.push(
			l.best.score > own.score
				? "the best scored higher than the environment's own reward, on one seed each"
				: "no program scored higher than the environment's own reward",
		);
	if (l.confirm) {
		const mean = (v: (number | null)[]) => {
			const got = v.filter((x): x is number => x !== null);
			return got.length
				? `${fmt(got.reduce((a, b) => a + b, 0) / got.length)} (${got.map(fmt).join(", ")}${got.length < v.length ? `; ${v.length - got.length} not trained` : ""})`
				: "not trained";
		};
		lines.push(
			`on the new seeds ${l.confirm.seeds.join(", ")}: mean ${mean(l.confirm.best)} for the best, ${mean(l.confirm.own)} for the environment's own reward`,
		);
	}
	return lines.join("\n");
}
