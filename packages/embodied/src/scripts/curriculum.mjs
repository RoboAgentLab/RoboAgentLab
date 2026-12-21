#!/usr/bin/env node
/**
 * curriculum.mjs <dir> --env <id> --task <text> (--model <provider/id> | --proposal <file.md>)
 *                [--stage-steps 20000] [--attempts 2] [--advance 0.8] [--target-checker <check.py>] [--no-baseline] [--seed <n>]
 *                [--eval-episodes 10] [--horizon <n>] [--timeout <s>] [--import <module>]... [--kwargs <json object>]
 *                [--set <name>=<value>]...
 *                [--python <exe>] [--pi <exe>] [--thinking <level>] [--store <dir>] [--text]
 *
 * `infra/curriculum` (src/infra/curriculum.ts): the proposer splits the task in words --task on the gymnasium
 * environment --env into stages, each an instruction, a reward program and a checker. It is a planner model (--model,
 * asked once through pi in print mode without tools, extensions, skills or context files: --pi, else $PI_EMBODIED_PI,
 * else pi) or a reply file (--proposal, read as the model's reply would be). Stage by stage, the isolated job
 * (`python -m pi_embodied_services.rl.isolated`) trains --stage-steps steps under the stage's reward from the
 * previous stage's policy, and the stage's checker judges --eval-episodes episodes of the trained policy; at a rate of
 * at least --advance the next stage begins, else the stage is trained again from its own policy, up to --attempts
 * times, and then the curriculum stalls. Unless --no-baseline, the last stage's reward is then trained from scratch for
 * the steps the curriculum used in all, and judged the same way.
 *
 * The final judgement is on the target task. By default that is the last stage's checker, the proposer's own; a
 * --target-checker (the operator's `check(observations, actions, infos)` for the task in words) replaces it there, so
 * a proposer whose stages drift from the task is judged on the task and not on its own terms: the curriculum's last
 * policy is judged by it as it is (no steps), and the baseline trains on the last stage's reward and is judged by it.
 *
 * --kwargs is a JSON object of the keyword arguments the environment is made with (src/infra/env-kwargs.ts), checked
 * here first and given to the description and to every training, the baseline's included; each train.json records
 * them, a file among them by its SHA-256 (`assets`), and curriculum.json as given.
 *
 * Both programs of every stage run in code mode's sandbox; a host that cannot give them a uid of their own (not a
 * root Linux server) refuses them unless PI_EMBODIED_CODE_ALLOW_UNISOLATED=1 says it is isolated another way, and the
 * curriculum stops at its first training.
 *
 * <dir> must not hold a curriculum.json yet. The interpreter is --python, else $PI_EMBODIED_RL_PYTHON, else python3
 * (numpy and gymnasium). curriculum.json is printed at the end (--text: the summary); with a record store (--store,
 * else $PI_EMBODIED_DIRS_RECORDS) every trained stage is a `reward` and a `checker` record and a `checkpoint` record
 * whose parents are that reward and the checkpoint it started from. Exit 1 on a usage error, a proposer or
 * environment that does not answer, a reply that holds no curriculum, or a curriculum with no trained stage.
 */
import { spawnSync } from "node:child_process";
import { existsSync, mkdirSync, readFileSync, writeFileSync } from "node:fs";
import { join, resolve } from "node:path";
import { fileURLToPath } from "node:url";
import { parseArgs } from "node:util";
import { parseKwargs } from "../infra/env-kwargs.ts";
import {
	checkerRecord,
	curriculumPrompt,
	curriculumText,
	extractCurriculum,
	SYSTEM_PROMPT,
	sha256,
} from "../infra/curriculum.ts";
import { writeArtifact } from "../infra/records.ts";
import { jobReason, PROGRAM_BYTES } from "../infra/reward-loop.ts";
import { checkpointRecord, readTraining, rewardRecord } from "../infra/rl-train.ts";

const USAGE =
	"usage: curriculum.mjs <dir> --env <id> --task <text> (--model <provider/id> | --proposal <file.md>) [--stage-steps 20000] ...";
const PROPOSE_MS = 10 * 60_000;

const count = (name, v, min) => {
	if (v === undefined) return undefined;
	if (!/^\d+$/.test(v) || Number(v) < min) throw new Error(`--${name} must be a whole number >= ${min}, not ${v}`);
	return Number(v);
};

try {
	const { values, positionals } = parseArgs({
		allowPositionals: true,
		options: {
			env: { type: "string" },
			task: { type: "string" },
			model: { type: "string" },
			proposal: { type: "string" },
			"stage-steps": { type: "string" },
			attempts: { type: "string" },
			advance: { type: "string" },
			"no-baseline": { type: "boolean" },
			"target-checker": { type: "string" },
			seed: { type: "string" },
			"eval-episodes": { type: "string" },
			horizon: { type: "string" },
			timeout: { type: "string" },
			import: { type: "string", multiple: true },
			kwargs: { type: "string" },
			set: { type: "string", multiple: true },
			python: { type: "string" },
			pi: { type: "string" },
			thinking: { type: "string" },
			store: { type: "string" },
			text: { type: "boolean" },
		},
	});
	if (positionals.length !== 1 || !values.env?.trim() || !values.task?.trim()) throw new Error(USAGE);
	if ((values.model === undefined) === (values.proposal === undefined))
		throw new Error("name one proposer: --model <provider/id> or --proposal <file.md>");
	if (values.thinking !== undefined && values.model === undefined) throw new Error("--thinking is the model's: it needs --model");
	const dir = resolve(positionals[0]);
	if (existsSync(join(dir, "curriculum.json")))
		throw new Error(`${join(dir, "curriculum.json")} already exists: a curriculum never overwrites another's`);
	const stageSteps = count("stage-steps", values["stage-steps"], 1) ?? 20_000;
	const attempts = count("attempts", values.attempts, 1) ?? 2;
	const seed = count("seed", values.seed, 0) ?? 0;
	const evalEpisodes = count("eval-episodes", values["eval-episodes"], 1) ?? 10;
	count("horizon", values.horizon, 1);
	const advance = values.advance === undefined ? 0.8 : Number(values.advance);
	if (!(values.advance === undefined || (/^[\d.]+$/.test(values.advance) && advance >= 0 && advance <= 1)))
		throw new Error(`--advance must be a rate in [0, 1], not ${values.advance}`);
	if (values.timeout !== undefined && !(Number(values.timeout) > 0)) throw new Error(`--timeout must be > 0, not ${values.timeout}`);
	const given = parseKwargs(values.kwargs);
	const sets = (values.set ?? []).map((s) => {
		const m = /^([a-z_]+)=(.*)$/s.exec(s);
		if (!m) throw new Error(`--set ${s}: expected <name>=<value>`);
		if (m[1] === "steps") throw new Error("--set steps: the steps of a stage are --stage-steps");
		return [`--${m[1]}`, m[2]];
	});
	const python = values.python?.trim() || process.env.PI_EMBODIED_RL_PYTHON?.trim() || "python3";
	const pi = values.pi?.trim() || process.env.PI_EMBODIED_PI?.trim() || "pi";
	const services = fileURLToPath(new URL("../../../../services/", import.meta.url));
	const pyEnv = { ...process.env, PYTHONPATH: [services, process.env.PYTHONPATH].filter(Boolean).join(":") };
	const imports = (values.import ?? []).flatMap((m) => ["--import", m]);
	// --kwargs goes to every job as it was written: each reads the same text, and decides which kwargs are files.
	const kwargs = values.kwargs === undefined ? [] : ["--kwargs", values.kwargs];
	const store = values.store?.trim() || process.env.PI_EMBODIED_DIRS_RECORDS?.trim();
	const task = values.task.trim();
	let targetChecker = null;
	if (values["target-checker"] !== undefined) {
		const file = resolve(values["target-checker"]);
		targetChecker = readFileSync(file, "utf8");
		if (Buffer.byteLength(targetChecker) > PROGRAM_BYTES)
			throw new Error(`--target-checker is ${Buffer.byteLength(targetChecker)} bytes; at most ${PROGRAM_BYTES} are taken`);
		if (!/^def\s+check\s*\(/m.test(targetChecker)) throw new Error(`--target-checker ${file} defines no check(...)`);
	}

	mkdirSync(dir, { recursive: true });
	let reply;
	if (values.proposal) reply = readFileSync(resolve(values.proposal), "utf8");
	else {
		const described = spawnSync(python, ["-m", "pi_embodied_services.rl.describe", "--env", values.env, ...imports, ...kwargs], {
			env: pyEnv,
			encoding: "utf8",
		});
		if (described.error) throw new Error(`${python}: ${described.error.message}`);
		if (described.status !== 0) throw new Error(described.stderr.trim() || `rl.describe exited ${described.status}`);
		const prompt = curriculumPrompt(task, JSON.parse(described.stdout));
		writeFileSync(join(dir, "prompt.md"), `${prompt}\n`);
		const args = ["-p", "--no-session", "--no-tools", "--no-extensions", "--no-skills", "--no-context-files",
			"--model", values.model, "--system-prompt", SYSTEM_PROMPT]; // biome-ignore format: one list
		if (values.thinking) args.push("--thinking", values.thinking);
		const asked = spawnSync(pi, [...args, prompt], { encoding: "utf8", timeout: PROPOSE_MS, maxBuffer: 16 << 20 });
		if (asked.error) throw new Error(`${pi}: ${asked.error.message}`);
		if (asked.status !== 0)
			throw new Error(`the proposer exited ${asked.status ?? asked.signal}: ${(asked.stderr || "").trim().slice(-400)}`);
		reply = asked.stdout;
	}
	writeFileSync(join(dir, "reply.md"), reply);
	const got = extractCurriculum(reply);
	if ("error" in got) throw new Error(`no curriculum: ${got.error}`);
	const { stages } = got;

	/** @type {import("../infra/curriculum.ts").Curriculum} */
	const c = {
		env: values.env,
		kwargs: given,
		task,
		proposer: values.model ? { kind: "model", model: values.model } : { kind: "file", file: resolve(values.proposal) },
		stages: stages.map((s) => ({ instruction: s.instruction, reward_sha256: sha256(s.reward), checker_sha256: sha256(s.checker) })),
		stage_steps: stageSteps,
		attempts_per_stage: attempts,
		advance,
		attempts: [],
		outcome: "running",
		passed: 0,
		target_checker: targetChecker && { file: resolve(values["target-checker"]), sha256: sha256(targetChecker) },
		final: null,
		baseline: null,
	};
	const save = () => writeFileSync(join(dir, "curriculum.json"), `${JSON.stringify(c, null, 2)}\n`);
	const rel = (p) => p.slice(dir.length + 1);

	/** One isolated training; its account read back and checked, or the job's reason. */
	const train = (here, stage, init, steps) => {
		mkdirSync(here, { recursive: true });
		writeFileSync(join(here, "reward.py"), stage.reward);
		writeFileSync(join(here, "check.py"), stage.checker);
		const out = join(here, "train");
		const job = ["-m", "pi_embodied_services.rl.isolated", "--env", values.env, "--reward", join(here, "reward.py"),
			"--checker", join(here, "check.py"), "--out", out, "--steps", String(steps), "--seed", String(seed),
			"--eval-episodes", String(evalEpisodes), ...imports, ...kwargs]; // biome-ignore format: one list
		if (init) job.push("--init", init);
		for (const k of ["horizon", "timeout"]) if (values[k] !== undefined) job.push(`--${k}`, values[k]);
		for (const s of sets) job.push(...s);
		const ran = spawnSync(python, job, { env: pyEnv, encoding: "utf8", maxBuffer: 16 << 20 });
		if (ran.error) throw new Error(`${python}: ${ran.error.message}`);
		// 3: this host cannot isolate a program and isolation was not waived; no program will run here.
		if (ran.status === 3) throw new Error(jobReason(ran.stderr));
		if (ran.status !== 0) return { error: jobReason(ran.stderr) };
		const { training } = readTraining(out);
		if (!training.checker || training.checker.sha256 !== sha256(stage.checker))
			throw new Error(`${join(out, "train.json")} holds no judgement by this stage's checker`);
		return { out, training };
	};

	let policy = null; // the policy the next training starts from
	let parentCheckpoint = null;
	let used = 0;
	stages: for (const [i, stage] of stages.entries()) {
		for (let a = 0; a < attempts; a++) {
			const here = join(dir, `stage-${i}`, `attempt-${a}`);
			const r = train(here, stage, policy, stageSteps);
			/** @type {import("../infra/curriculum.ts").Attempt} */
			const at = { stage: i, attempt: a, status: "failed", steps: stageSteps, init: policy && rel(policy), train: null,
				checker_rate: null, evaluation: null, error: null, records: null }; // biome-ignore format: one object
			if ("error" in r) {
				at.error = r.error;
				c.attempts.push(at);
				c.outcome = "failed";
				save();
				console.error(`stage ${i} attempt ${a}: failed: ${r.error}`);
				break stages;
			}
			used += stageSteps;
			at.train = rel(r.out);
			at.evaluation = r.training.evaluation;
			at.checker_rate = r.training.checker.checker_rate;
			at.status = at.checker_rate >= advance ? "passed" : "not passed";
			if (store) {
				const rw = writeArtifact(store, rewardRecord(stage.reward, values.env));
				const ck = writeArtifact(store, checkerRecord(stage.checker, values.env, stage.instruction, { stage: i }));
				const parents = [rw.record.id, ...(parentCheckpoint ? [parentCheckpoint] : [])];
				const cp = writeArtifact(store, checkpointRecord(r.out, r.training, parents));
				at.records = { reward: rw.record.id, checker: ck.record.id, checkpoint: cp.record.id };
				parentCheckpoint = cp.record.id;
			}
			policy = join(r.out, r.training.policy.file);
			c.attempts.push(at);
			c.final = { train: at.train, steps: used, checker_rate: at.checker_rate, evaluation: at.evaluation };
			save();
			console.error(`stage ${i} attempt ${a}: ${at.status}, checker ${(100 * at.checker_rate).toFixed(0)}%`);
			if (at.status === "passed") {
				c.passed = i + 1;
				continue stages;
			}
		}
		c.outcome = "stalled";
		break;
	}
	if (c.outcome === "running") c.outcome = "completed";
	// The final judgement is on the last stage, the target task: a curriculum that stopped earlier has its last policy
	// judged there as it is (no steps).
	// With a target checker the last stage is trained under its own reward and judged by the operator's checker.
	const target = targetChecker ? { ...stages.at(-1), checker: targetChecker } : stages.at(-1);
	if (c.final && (targetChecker || c.attempts.filter((a) => a.train).at(-1).stage !== stages.length - 1)) {
		const r = train(join(dir, "final"), target, policy, 0);
		if ("error" in r) {
			console.error(`final judgement: failed: ${r.error}`);
			c.final = null;
		} else
			c.final = { train: rel(r.out), steps: used, checker_rate: r.training.checker.checker_rate, evaluation: r.training.evaluation };
	}
	if (c.final && !values["no-baseline"]) {
		const r = train(join(dir, "baseline"), target, null, used);
		if ("error" in r) console.error(`baseline: failed: ${r.error}`);
		else c.baseline = { train: rel(r.out), steps: used, checker_rate: r.training.checker.checker_rate, evaluation: r.training.evaluation };
	}
	save();
	console.log(values.text ? curriculumText(c) : JSON.stringify(c, null, 2));
	if (!c.attempts.some((a) => a.train)) process.exit(1);
} catch (e) {
	console.error(`curriculum: ${e instanceof Error ? e.message : e}`);
	process.exit(1);
}
