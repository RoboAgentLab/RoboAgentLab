#!/usr/bin/env node
/**
 * gen-task.mjs <dir> --env <id> (--model <provider/id> | --proposals <dir>) [--idea <text>] [--samples 4]
 *              [--episodes 10] [--horizon <n>] [--seed <n>] [--min-expert 0.8] [--max-random 0.2] [--timeout <s>]
 *              [--import <module>]... [--kwargs <json object>] [--python <exe>] [--pi <exe>] [--thinking <level>] [--store <dir>] [--text]
 *
 * `infra/gen_task` with `infra/gen_checker` and `infra/gen_expert` (src/infra/gen-task.ts): --samples times the proposer
 * writes a task for the gymnasium environment --env (an instruction, a checker and an expert), about --idea when one is
 * given and unlike the tasks admitted before it in this run; the admission job (`python -m
 * pi_embodied_services.rl.gen_task`) runs the expert and the checker each in its own sandboxed child and admits the task
 * only when the checker passes at least --min-expert of the expert's episodes and at most --max-random of a random
 * policy's. The proposer is a planner model (--model, asked through pi in print mode without tools, extensions, skills or
 * context files: --pi, else $PI_EMBODIED_PI, else pi), or a folder of replies (--proposals: `<k>.md`, read as a model's
 * reply; a missing one ends the run). --kwargs is a JSON object of the keyword arguments the environment is made with
 * (src/infra/env-kwargs.ts), checked here first and given to the description and to every admission; each task.json
 * records them, a file among them by its SHA-256 (`assets`), and gen.json as given.
 *
 * The admission job refuses a host where the programs cannot get a uid of their own unless
 * PI_EMBODIED_CODE_ALLOW_UNISOLATED=1 says it is isolated another way; the run then stops.
 *
 * <dir> must not hold a gen.json yet; per sample it gets `<k>/` with `prompt.md` and `reply.md` (a model's) and the
 * admission's directory `<k>/admission/`. gen.json is printed at the end (--text: one line per sample). With a record
 * store (--store, else $PI_EMBODIED_DIRS_RECORDS) every admitted task is stored as a `task` record whose parents are
 * its `checker` and `expert` records. Exit 1 on a usage error, a proposer or environment that does not answer, or no
 * admitted task.
 */
import { spawnSync } from "node:child_process";
import { existsSync, mkdirSync, readFileSync, writeFileSync } from "node:fs";
import { join, resolve } from "node:path";
import { fileURLToPath } from "node:url";
import { parseArgs } from "node:util";
import { parseKwargs } from "../infra/env-kwargs.ts";
import { admissionLine, extractTask, readAdmission, SYSTEM_PROMPT, taskPrompt, taskRecords } from "../infra/gen-task.ts";
import { writeArtifact } from "../infra/records.ts";
import { jobReason } from "../infra/reward-loop.ts";

const USAGE = "usage: gen-task.mjs <dir> --env <id> (--model <provider/id> | --proposals <dir>) [--idea <text>] [--samples 4] ...";
const PROPOSE_MS = 10 * 60_000;
const count = (name, v, min) => {
	if (v === undefined) return undefined;
	if (!/^\d+$/.test(v) || Number(v) < min) throw new Error(`--${name} must be a whole number >= ${min}, not ${v}`);
	return Number(v);
};
const rate = (name, v) => {
	if (v === undefined) return;
	if (!/^(0(\.\d+)?|1(\.0+)?)$/.test(v)) throw new Error(`--${name} must be a rate in [0, 1], not ${v}`);
};

try {
	const { values, positionals } = parseArgs({
		allowPositionals: true,
		options: {
			env: { type: "string" },
			idea: { type: "string" },
			model: { type: "string" },
			proposals: { type: "string" },
			samples: { type: "string" },
			episodes: { type: "string" },
			horizon: { type: "string" },
			seed: { type: "string" },
			"min-expert": { type: "string" },
			"max-random": { type: "string" },
			timeout: { type: "string" },
			import: { type: "string", multiple: true },
			kwargs: { type: "string" },
			python: { type: "string" },
			pi: { type: "string" },
			thinking: { type: "string" },
			store: { type: "string" },
			text: { type: "boolean" },
		},
	});
	if (positionals.length !== 1 || !values.env?.trim()) throw new Error(USAGE);
	if ((values.model === undefined) === (values.proposals === undefined))
		throw new Error("name one proposer: --model <provider/id> or --proposals <dir>");
	if (values.thinking !== undefined && values.model === undefined) throw new Error("--thinking is the model's: it needs --model");
	const dir = resolve(positionals[0]);
	if (existsSync(join(dir, "gen.json"))) throw new Error(`${join(dir, "gen.json")} already exists: a run never overwrites another's`);
	const samples = count("samples", values.samples, 1) ?? 4;
	count("episodes", values.episodes, 1);
	count("horizon", values.horizon, 1);
	count("seed", values.seed, 0);
	rate("min-expert", values["min-expert"]);
	rate("max-random", values["max-random"]);
	const given = parseKwargs(values.kwargs);
	if (values.timeout !== undefined && !(Number(values.timeout) > 0)) throw new Error(`--timeout must be > 0, not ${values.timeout}`);
	const python = values.python?.trim() || process.env.PI_EMBODIED_RL_PYTHON?.trim() || "python3";
	const pi = values.pi?.trim() || process.env.PI_EMBODIED_PI?.trim() || "pi";
	const services = fileURLToPath(new URL("../../../../services/", import.meta.url));
	const pyEnv = { ...process.env, PYTHONPATH: [services, process.env.PYTHONPATH].filter(Boolean).join(":") };
	const imports = (values.import ?? []).flatMap((m) => ["--import", m]);
	// --kwargs goes to every job as it was written: each reads the same text, and decides which kwargs are files.
	const kwargs = values.kwargs === undefined ? [] : ["--kwargs", values.kwargs];
	const store = values.store?.trim() || process.env.PI_EMBODIED_DIRS_RECORDS?.trim();

	const described = spawnSync(python, ["-m", "pi_embodied_services.rl.describe", "--env", values.env, ...imports, ...kwargs], {
		env: pyEnv,
		encoding: "utf8",
	});
	if (described.error) throw new Error(`${python}: ${described.error.message}`);
	if (described.status !== 0) throw new Error(described.stderr.trim() || `rl.describe exited ${described.status}`);
	const env = JSON.parse(described.stdout);

	mkdirSync(dir, { recursive: true });
	const gen = {
		env: values.env,
		kwargs: given,
		idea: values.idea?.trim() || null,
		proposer: values.model ? { kind: "model", model: values.model } : { kind: "files", dir: resolve(values.proposals) },
		samples: [],
	};
	const save = () => writeFileSync(join(dir, "gen.json"), `${JSON.stringify(gen, null, 2)}\n`);
	const admitted = [];
	for (let k = 0; k < samples; k++) {
		const here = join(dir, String(k));
		let reply;
		if (values.proposals) {
			const file = join(resolve(values.proposals), `${k}.md`);
			if (!existsSync(file)) break;
			reply = readFileSync(file, "utf8");
			mkdirSync(here, { recursive: true });
		} else {
			mkdirSync(here, { recursive: true });
			const prompt = taskPrompt(env, gen.idea, admitted);
			writeFileSync(join(here, "prompt.md"), `${prompt}\n`);
			const args = ["-p", "--no-session", "--no-tools", "--no-extensions", "--no-skills", "--no-context-files",
				"--model", values.model, "--system-prompt", SYSTEM_PROMPT]; // biome-ignore format: one list
			if (values.thinking) args.push("--thinking", values.thinking);
			const asked = spawnSync(pi, [...args, prompt], { encoding: "utf8", timeout: PROPOSE_MS, maxBuffer: 16 << 20 });
			if (asked.error) throw new Error(`${pi}: ${asked.error.message}`);
			if (asked.status !== 0)
				throw new Error(`the proposer exited ${asked.status ?? asked.signal}: ${(asked.stderr || "").trim().slice(-400)}`);
			reply = asked.stdout;
			writeFileSync(join(here, "reply.md"), reply);
		}
		const sample = { index: k, instruction: null, status: "refused", error: null, admission: null, records: null };
		const got = extractTask(reply);
		if ("error" in got) {
			sample.error = got.error;
		} else {
			sample.instruction = got.instruction;
			writeFileSync(join(here, "check.py"), got.checker);
			writeFileSync(join(here, "act.py"), got.expert);
			const out = join(here, "admission");
			const job = ["-m", "pi_embodied_services.rl.gen_task", "--env", values.env, "--checker", join(here, "check.py"),
				"--expert", join(here, "act.py"), "--out", out, ...imports, ...kwargs]; // biome-ignore format: one list
			const horizon = values.horizon ?? (got.horizon === null ? undefined : String(got.horizon));
			if (horizon !== undefined) job.push("--horizon", horizon);
			for (const o of ["episodes", "seed", "min-expert", "max-random", "timeout"]) if (values[o] !== undefined) job.push(`--${o}`, values[o]);
			const ran = spawnSync(python, job, { env: pyEnv, encoding: "utf8", maxBuffer: 16 << 20 });
			if (ran.error) throw new Error(`${python}: ${ran.error.message}`);
			if (ran.status !== 0) {
				sample.error = jobReason(ran.stderr);
				// 3: this host cannot isolate the programs and isolation was not waived; none will run here.
				if (ran.status === 3) throw new Error(sample.error);
				sample.status = "failed";
			} else {
				const read = readAdmission(out);
				sample.status = read.admission.admitted ? "admitted" : "rejected";
				sample.admission = {
					dir: join(String(k), "admission"),
					expert_rate: read.admission.expert.checker_rate,
					random_rate: read.admission.random.checker_rate,
					reasons: read.admission.reasons,
				};
				if (read.admission.admitted) {
					admitted.push(got.instruction);
					if (store) {
						const recs = taskRecords(out, got.instruction, read, { env: values.env });
						writeArtifact(store, recs.checker);
						writeArtifact(store, recs.expert);
						writeArtifact(store, recs.task);
						sample.records = { task: recs.task.id, checker: recs.checker.id, expert: recs.expert.id };
					}
				}
				console.error(`sample ${k}: ${admissionLine(read.admission)}`);
			}
		}
		if (sample.status === "refused" || sample.status === "failed") console.error(`sample ${k}: ${sample.status}: ${sample.error}`);
		gen.samples.push(sample);
		save();
	}
	save();
	console.log(
		values.text
			? gen.samples.map((s) => `${s.index} ${s.status}${s.instruction ? `: ${s.instruction}` : ""}${s.error ? ` (${s.error})` : ""}`).join("\n")
			: JSON.stringify(gen, null, 2),
	);
	if (!admitted.length) process.exit(1);
} catch (e) {
	console.error(`gen-task: ${e instanceof Error ? e.message : e}`);
	process.exit(1);
}
