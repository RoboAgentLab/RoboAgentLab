/**
 * `infra/curriculum`: a target task taught in stages (CurricuLLM, Eurekaverse). A proposer (a planner model, or a reply
 * file standing in for one) splits the task into a sequence of stages of rising difficulty, the last being the task
 * itself; each stage is an instruction, a reward program `reward(obs, action, next_obs, info)` and a checker
 * `check(observations, actions, infos)`. Stage by stage, the isolated training job (`python -m
 * pi_embodied_services.rl.isolated`, `infra/reward_loop`'s) trains under the stage's reward, starting from the previous
 * stage's policy (`--init`), and the stage's checker judges the trained policy's evaluation episodes in a sandboxed
 * child of its own (`--checker`). A stage is passed when the checker passes at least the advance rate of them; a stage
 * not passed is trained again from its own policy, up to the attempts allowed, and then the curriculum stalls there.
 *
 * Whether the stages helped is measured, not assumed: the baseline trains on the last stage's reward from scratch for
 * as many steps as the curriculum used in all, and is judged by the same checker and the environment's own reward.
 *
 * With `--samples <k>` a stage has k reward programs instead of one, as CurricuLLM trains three per stage: the
 * proposal's own, and k - 1 written for the stage with the programs chosen for the stages before it in the prompt. Each
 * is trained from the policy the last stage ended with, and the best by the stage's checker, then by the environment's
 * own return, goes on. (CurricuLLM has the model choose from statistics of the trajectories; here the checker does.)
 * `--final-steps` gives the last two stages a budget of their own, as its scripts do. It publishes no licence: what is
 * here follows its paper and its behaviour at 9d21f6c, not its text.
 *
 * The two other curricula of this module: ./task-sampler.ts (which task to practise or test next, from a ledger of
 * successes) and ./ladder.ts (how hard an environment is made, from the policy's success on it).
 *
 * This module holds the prompt, the reply's parsing, the account (`curriculum.json`) and the `checker` record a stage's
 * checker becomes; the trained stages are `reward` and `checkpoint` records (./rl-train.ts).
 */

import { createHash } from "node:crypto";
import type { Kwargs } from "./env-kwargs.ts";
import { CHECK } from "./gen-task.ts";
import { type Artifact, makeArtifact } from "./records.ts";
import { describeTask, ELITES_BYTES, type EnvDescription, fitting, PROGRAM_BYTES } from "./reward-loop.ts";
import type { Evaluation } from "./rl-train.ts";

/** The most stages a reply may propose. */
export const MAX_STAGES = 6;

export type Stage = { instruction: string; reward: string; checker: string };

export const SYSTEM_PROMPT = [
	"You design curricula for reinforcement learning: a target task taught as a sequence of easier stages.",
	"A policy is trained with PPO stage by stage, each stage starting from the policy the previous one ended with; a stage is passed when its checker accepts most of the trained policy's episodes, and only then does the next begin.",
	`Propose 2 to ${MAX_STAGES} stages of rising difficulty; the last stage is the target task itself.`,
	"Reply with:",
	'1. one fenced ```json block: {"stages": [{"instruction": "<one sentence>"}, ...]}, in order;',
	"2. then, for each stage in the same order, two fenced ```python blocks:",
	"   - one defining reward(obs, action, next_obs, info), returning one finite float (obs and next_obs numpy arrays, action the action, info the step's info dict; info['task_reward'] is the environment's own reward); keep it roughly within [-10, 10] per step;",
	"   - one defining check(observations, actions, infos), returning True or False for a finished episode (observations: one row per observation, T+1 rows; actions: the T actions; infos: T dicts of the numbers the environment reported).",
	"The programs may import math and numpy only. A stage's checker must not pass a policy that has not learned the stage.",
].join("\n");

/** The prompt: the target task and the environment. */
export function curriculumPrompt(task: string, d: EnvDescription): string {
	const parts = [describeTask(task, d)];
	if (d.info_keys)
		parts.push(`Numbers each step's info reports: ${d.info_keys.length ? d.info_keys.join(", ") : "none"}`);
	parts.push("", "Write the stages, then each stage's reward and checker.");
	return parts.join("\n");
}

/** The most reward programs a stage may have (--samples). */
export const MAX_SAMPLES = 8;

/**
 * The prompt for one more reward program of stage `at`: the task, the stages, and the programs chosen for the stages
 * before it, the latest first and as many as fit. Asked with the reward loop's system prompt.
 */
export function stagePrompt(task: string, d: EnvDescription, stages: Stage[], at: number, chosen: string[]): string {
	const before = fitting(chosen.map((source, i) => ({ source, feedback: "", i })).reverse(), ELITES_BYTES);
	return [
		describeTask(task, d),
		"",
		"The task is taught in stages, each starting from the policy the one before it ended with:",
		...stages.map((s, i) => `${i + 1}. ${s.instruction}`),
		"",
		...before.flatMap((b) => [
			`The reward function stage ${b.i + 1} was trained with:`,
			"```python",
			b.source.trimEnd(),
			"```",
			"",
		]),
		`Write the reward function for stage ${at + 1}: ${stages[at].instruction}`,
		...(before.length
			? [
					"Keep to the terms and scales of the earlier stages where they still serve, so that the policy is not made to unlearn them.",
				]
			: []),
	].join("\n");
}

const defines = (block: string, name: string) => new RegExp(`^def\\s+${name}\\s*\\(`, "m").test(block);

/**
 * The stages in a reply: the last JSON block's instructions, and the Python blocks that define `reward` and `check`,
 * taken in order (the k-th of each is stage k's); else an error sentence.
 */
export function extractCurriculum(reply: string): { stages: Stage[] } | { error: string } {
	const blocks = [...reply.matchAll(/```[ \t]*([A-Za-z]*)[ \t]*\r?\n([\s\S]*?)```/g)].map((m) => ({
		lang: m[1].toLowerCase(),
		body: m[2],
	}));
	const json = blocks.filter((b) => b.lang === "json").at(-1);
	if (!json) return { error: "the reply holds no fenced JSON block with the stages" };
	let meta: unknown;
	try {
		meta = JSON.parse(json.body);
	} catch {
		return { error: "the reply's JSON block does not parse" };
	}
	const list = (meta as { stages?: unknown })?.stages;
	if (!Array.isArray(list) || list.length < 1) return { error: "the reply's JSON block has no stages" };
	if (list.length > MAX_STAGES)
		return { error: `the reply proposes ${list.length} stages; at most ${MAX_STAGES} are taken` };
	const instructions: string[] = [];
	for (const [i, s] of list.entries()) {
		const text = (s as { instruction?: unknown })?.instruction;
		if (typeof text !== "string" || !text.trim()) return { error: `stage ${i} has no instruction` };
		instructions.push(text.trim());
	}
	const code = blocks.filter((b) => b.lang === "python" || b.lang === "py" || b.lang === "");
	const rewards = code.filter((b) => defines(b.body, "reward"));
	const checks = code.filter((b) => defines(b.body, "check"));
	if (rewards.length !== list.length)
		return { error: `the reply has ${rewards.length} Python blocks that define reward for ${list.length} stages` };
	if (checks.length !== list.length)
		return { error: `the reply has ${checks.length} Python blocks that define check for ${list.length} stages` };
	const stages: Stage[] = [];
	for (const [i, instruction] of instructions.entries()) {
		const reward = `${rewards[i].body.trimEnd()}\n`;
		const checker = `${checks[i].body.trimEnd()}\n`;
		for (const [what, source] of [
			["reward program", reward],
			["checker", checker],
		] as const)
			if (Buffer.byteLength(source) > PROGRAM_BYTES)
				return {
					error: `stage ${i}'s ${what} is ${Buffer.byteLength(source)} bytes; at most ${PROGRAM_BYTES} are taken`,
				};
		stages.push({ instruction, reward, checker });
	}
	return { stages };
}

/** One training of one stage. */
export type Attempt = {
	stage: number;
	attempt: number;
	/** With --samples: which program of the stage it trained (0: the proposal's own), and whether it went on. */
	sample?: number;
	chosen?: boolean;
	/** passed: its checker passed at least the advance rate; not passed: trained, below it; failed: the job failed. */
	status: "passed" | "not passed" | "failed";
	steps: number;
	init: string | null;
	train: string | null;
	checker_rate: number | null;
	evaluation: Evaluation | null;
	error: string | null;
	records: { reward: string; checker: string; checkpoint: string } | null;
};
/** A trained policy judged on the last stage: the curriculum's end, or the baseline's. */
export type Judged = { train: string; steps: number; checker_rate: number; evaluation: Evaluation };
export type Curriculum = {
	env: string;
	/** The environment's keyword arguments as --kwargs gave them (each training's account says which were files). */
	kwargs?: Kwargs;
	task: string;
	proposer: { kind: "model"; model: string } | { kind: "file"; file: string };
	stages: { instruction: string; reward_sha256: string; checker_sha256: string }[];
	stage_steps: number;
	/** --final-steps: the steps of each of the last two stages, when they are others. */
	final_steps?: number;
	/** --samples, when a stage has more than one program. */
	samples?: number;
	/** --init: the policy the first stage started from, and the checkpoint record it was found by. */
	init?: { file: string; sha256: string; record: string | null };
	attempts_per_stage: number;
	advance: number;
	attempts: Attempt[];
	/** completed: every stage passed; stalled: a stage was not passed within its attempts; failed: a job failed. */
	outcome: "completed" | "stalled" | "failed" | "running";
	/** How many stages were passed. */
	passed: number;
	/** The operator's checker for the target task, which judges the final policy and the baseline instead of the last stage's. */
	target_checker: { file: string; sha256: string } | null;
	final: Judged | null;
	baseline: Judged | null;
};

export const sha256 = (s: string | Buffer) => createHash("sha256").update(s).digest("hex");

/** A stage's checker as a `checker` record of `infra/curriculum`. */
export function checkerRecord(source: string, env: string, instruction: string, params: Record<string, unknown> = {}) {
	const body = {
		language: "python" as const,
		function: "check",
		signature: [...CHECK],
		env,
		instruction,
		sha256: sha256(source),
		source,
	};
	return makeArtifact("checker", body, { pipeline: "infra/curriculum", params }) as Artifact<typeof body>;
}

/** Of a stage's trainings the one that goes on: the highest checker rate, then the highest task return, then the first. */
export function chooseSample<T extends { checker_rate: number | null; evaluation: Evaluation | null }>(
	tried: T[],
): T | null {
	let best: T | null = null;
	const key = (t: T) => [t.checker_rate as number, t.evaluation?.mean_task_return as number];
	for (const t of tried) {
		if (t.checker_rate === null || !t.evaluation) continue;
		if (best === null || key(t)[0] > key(best)[0] || (key(t)[0] === key(best)[0] && key(t)[1] > key(best)[1]))
			best = t;
	}
	return best;
}

const pct = (v: number) => `${Number((100 * v).toFixed(1))}%`;
const ret = (e: Evaluation) => Number(e.mean_task_return.toFixed(2)).toString();

/** The curriculum in a few lines, for a terminal. */
export function curriculumText(c: Curriculum): string {
	const lines = [`${c.env}: ${c.stages.length} stages for "${c.task}"`];
	for (const a of c.attempts) {
		const head = `stage ${a.stage} attempt ${a.attempt}${a.sample === undefined ? "" : ` program ${a.sample}${a.chosen ? " (chosen)" : ""}`}: ${a.status}`;
		lines.push(
			a.status === "failed"
				? `${head} (${a.error})`
				: `${head}, checker ${pct(a.checker_rate as number)}, mean task return ${ret(a.evaluation as Evaluation)}`,
		);
	}
	lines.push(
		c.outcome === "completed"
			? `completed: all ${c.stages.length} stages passed`
			: `${c.outcome} after ${c.passed} of ${c.stages.length} stages`,
	);
	const by = c.target_checker ? "target checker" : "last stage's checker";
	const show = (name: string, j: Judged) =>
		`${name} (${j.steps} steps): ${by} ${pct(j.checker_rate)}, mean task return ${ret(j.evaluation)}`;
	if (c.final) lines.push(show("curriculum", c.final));
	if (c.baseline) lines.push(show("baseline from scratch", c.baseline));
	return lines.join("\n");
}
