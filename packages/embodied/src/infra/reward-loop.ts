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
 */

import { createHash } from "node:crypto";
import type { Kwargs } from "./env-kwargs.ts";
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
	/** The job's directory, relative to the loop's. */
	train: string | null;
	/** Ids in the record store, when there was one. */
	records: { reward: string; checkpoint: string } | null;
};

export type Loop = {
	env: string;
	/** The environment's keyword arguments as --kwargs gave them (each training's account says which were files). */
	kwargs?: Kwargs;
	task: string;
	proposer: { kind: "model"; model: string } | { kind: "files"; dir: string };
	rounds: number;
	samples: number;
	/** The score a candidate is ranked by. */
	fitness: "success_rate" | "mean_task_return";
	candidates: Candidate[];
	best: { round: number; index: number; sha256: string; score: number } | null;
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
	return lines.join("\n");
}

/** A trained candidate's training feedback: the fitness, then its curve (at most `points` points). */
export function feedback(t: Training, points = 10): string {
	const e = t.evaluation;
	const step = Math.max(1, Math.ceil(t.curve.length / points));
	const shown = t.curve.filter((_, i) => i % step === 0 || i === t.curve.length - 1);
	return [
		`Evaluation of the final policy over ${e.episodes} episodes: mean task return ${fmt(e.mean_task_return)} (min ${fmt(e.min_task_return)}), mean episode length ${fmt(e.mean_length)}${e.success_rate === null ? "" : `, success rate ${fmt(e.success_rate)}`}.`,
		"During training (steps: mean reward under your program / mean task return, over the last finished episodes):",
		...shown.map((p) => `  ${p.steps}: ${fmt(p.mean_return)} / ${fmt(p.mean_task_return)}`),
	].join("\n");
}

/** Round `round`'s prompt: the task, then (after the first round) the best program with its feedback and what failed. */
export function roundPrompt(
	head: string,
	round: number,
	best: { source: string; feedback: string } | null,
	failed: { error: string }[],
): string {
	const parts = [head, ""];
	if (round === 0 || !best) parts.push("Write a reward function for this task.");
	else
		parts.push(
			"The best reward function so far:",
			"```python",
			best.source.trimEnd(),
			"```",
			"",
			best.feedback,
			"",
			"Write an improved reward function. Look at which parts of the training curve fall short of the task, and change the terms that should drive them; a term the policy ignores can be rescaled or dropped.",
		);
	const reasons = [...new Set(failed.map((f) => f.error))].slice(0, 4);
	if (reasons.length)
		parts.push("", "Programs of earlier rounds that could not be trained, and why:", ...reasons.map((r) => `- ${r}`));
	return parts.join("\n");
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

/** The fitness of a trained candidate: its success rate when the environment reports one, else its mean task return. */
export function score(e: Evaluation, fitness: Loop["fitness"]): number {
	return fitness === "success_rate" && e.success_rate !== null ? e.success_rate : e.mean_task_return;
}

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

/** Whether a job's refusal is about the program (the model's to fix) rather than the training. */
export const refusedProgram = (reason: string) =>
	/^the reward program |^`reward` must take|imports '|at most \d+ are taken/.test(reason);

/** The loop in a few lines, for a terminal. */
export function loopText(l: Loop): string {
	const n = (s: Candidate["status"]) => l.candidates.filter((c) => c.status === s).length;
	// Ranked by the success rate only where the environment reported one for every trained candidate (`score`).
	const rate =
		l.fitness === "success_rate" && l.candidates.some((c) => c.evaluation && c.evaluation.success_rate !== null);
	const measure = rate ? "success rate" : "mean task return";
	const lines = [
		`${l.env}: ${l.candidates.length} candidates over ${l.rounds} rounds (${n("trained")} trained, ${n("refused")} refused, ${n("failed")} failed), ranked by ${measure}`,
	];
	for (let r = 0; r < l.rounds; r++) {
		const scores = l.candidates.filter((c) => c.round === r && c.score !== null).map((c) => c.score as number);
		if (scores.length) lines.push(`round ${r}: best ${fmt(Math.max(...scores))}`);
	}
	lines.push(
		l.best
			? `best: round ${l.best.round} candidate ${l.best.index}, ${measure} ${fmt(l.best.score)} (reward ${l.best.sha256.slice(0, 12)})`
			: "best: none trained",
	);
	return lines.join("\n");
}
