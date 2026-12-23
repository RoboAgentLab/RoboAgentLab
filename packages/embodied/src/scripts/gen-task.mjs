#!/usr/bin/env node
/**
 * gen-task.mjs <dir> --env <id> (--model <provider/id> | --proposals <dir>) [--idea <text>] [--samples 4]
 *              [--corrections 2] [--episodes 10] [--horizon <n>] [--seed <n>] [--min-expert 0.8] [--max-random 0.2] [--timeout <s>]
 *              [--import <module>]... [--kwargs <json object>] [--python <exe>] [--pi <exe>] [--thinking <level>] [--store <dir>] [--text]
 *
 * `infra/gen_task` with `infra/gen_checker` and `infra/gen_expert` (src/infra/gen-task.ts): --samples times the proposer
 * writes a task for the gymnasium environment --env (an instruction, a checker and an expert), about --idea when one is
 * given, unlike the tasks admitted before it in this run and told the last that were not; the admission job (`python -m
 * pi_embodied_services.rl.gen_task`) runs the expert and the checker each in its own sandboxed child and admits the task
 * only when the checker passes at least --min-expert of the expert's episodes and at most --max-random of a random
 * policy's. A reply that is no task, whose program fails or whose task is not admitted goes back to the proposer at most
 * --corrections times (0 to 3) with the reason and, when it ran, both policies' returns and some steps of an episode that
 * shows it; a correction is admitted on the next --episodes seeds, not on those it was shown. The proposer is a planner model (--model, asked through pi in print mode without tools, extensions, skills or
 * context files: --pi, else $PI_EMBODIED_PI, else pi), or a folder of replies (--proposals: `<k>.md`, read as a model's
 * reply, a correction as `<k>-1.md`, ...; a missing `<k>.md` ends the run, a missing correction only that sample). --kwargs is a JSON object of the keyword arguments the environment is made with
 * (src/infra/env-kwargs.ts), checked here first and given to the description and to every admission; each task.json
 * records them, a file among them by its SHA-256 (`assets`), and gen.json as given.
 *
 * The admission job refuses a host where the programs cannot get a uid of their own unless
 * PI_EMBODIED_CODE_ALLOW_UNISOLATED=1 says it is isolated another way; the run then stops.
 *
 * <dir> must not hold a gen.json yet; per sample it gets `<k>/` with `prompt.md` and `reply.md` (a model's) and the
 * admission's directory `<k>/admission/`, and a correction's as `prompt-1.md`, `reply-1.md`, `admission-1/`. A sample's
 * `admission.dir` in gen.json is its last one, and `corrected` lists why the ones before it did not stand. gen.json is printed at the end (--text: one line per sample). With a record
 * store (--store, else $PI_EMBODIED_DIRS_RECORDS) every admitted task is stored as a `task` record whose parents are
 * its `checker` and `expert` records. Exit 1 on a usage error, a proposer or environment that does not answer, or no
 * admitted task.
 */
import { spawnSync } from "node:child_process";
import { existsSync, mkdirSync, readFileSync, writeFileSync } from "node:fs";
import { join, resolve } from "node:path";
import { fileURLToPath } from "node:url";
import { parseArgs } from "node:util";
import { askPi } from "../infra/ask-pi.ts";
import { parseKwargs } from "../infra/env-kwargs.ts";
import { admissionLine, evidence, extractTask, readAdmission, SYSTEM_PROMPT, taskCorrection, taskPrompt, taskRecords } from "../infra/gen-task.ts";
import { writeArtifact } from "../infra/records.ts";
import { jobReason } from "../infra/reward-loop.ts";

const USAGE = "usage: gen-task.mjs <dir> --env <id> (--model <provider/id> | --proposals <dir>) [--idea <text>] [--samples 4] ...";
/** The admission job's own --episodes (rl/gen_task.py). */
const EPISODES = 10;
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
			corrections: { type: "string" },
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
	if (values.corrections !== undefined && !/^[0-3]$/.test(values.corrections))
		throw new Error(`--corrections must be a whole number from 0 to 3, not ${values.corrections}`);
	const corrections = Number(values.corrections ?? 2);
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
	const rejected = [];
	const episodes = Number(values.episodes ?? EPISODES);
	/** The proposer's reply to `prompt`; `n` counts the corrections. Null where the folder of replies has none. */
	const answer = (prompt, k, n) => {
		const [here, tail] = [join(dir, String(k)), n ? `-${n}` : ""];
		if (values.proposals) {
			const file = join(resolve(values.proposals), `${k}${tail}.md`);
			return existsSync(file) ? readFileSync(file, "utf8") : null;
		}
		mkdirSync(here, { recursive: true });
		writeFileSync(join(here, `prompt${tail}.md`), `${prompt}\n`);
		const reply = askPi({ pi, model: values.model, system: SYSTEM_PROMPT, prompt, thinking: values.thinking, who: "the proposer" });
		writeFileSync(join(here, `reply${tail}.md`), reply);
		return reply;
	};
	/** What became of one reply, as a sample's fields; `seen` is what the simulator saw of a task it rejected. */
	const judge = (reply, k, n) => {
		const [here, tail] = [join(dir, String(k)), n ? `-${n}` : ""];
		const out = { instruction: null, status: "refused", error: null, admission: null, records: null, seen: null };
		const got = extractTask(reply);
		if ("error" in got) return { ...out, error: got.error };
		out.instruction = got.instruction;
		mkdirSync(here, { recursive: true });
		writeFileSync(join(here, `check${tail}.py`), got.checker);
		writeFileSync(join(here, `act${tail}.py`), got.expert);
		const to = join(here, `admission${tail}`);
		const job = ["-m", "pi_embodied_services.rl.gen_task", "--env", values.env, "--checker", join(here, `check${tail}.py`),
			"--expert", join(here, `act${tail}.py`), "--out", to, ...imports, ...kwargs]; // biome-ignore format: one list
		const horizon = values.horizon ?? (got.horizon === null ? undefined : String(got.horizon));
		if (horizon !== undefined) job.push("--horizon", horizon);
		// A correction has seen one of the last admission's episodes, so it is judged on others.
		const seed = n ? String(Number(values.seed ?? 0) + n * episodes) : values.seed;
		for (const [o, v] of Object.entries({ episodes: values.episodes, seed, "min-expert": values["min-expert"], "max-random": values["max-random"], timeout: values.timeout }))
			if (v !== undefined) job.push(`--${o}`, v); // biome-ignore format: one list
		const ran = spawnSync(python, job, { env: pyEnv, encoding: "utf8", maxBuffer: 16 << 20 });
		if (ran.error) throw new Error(`${python}: ${ran.error.message}`);
		if (ran.status !== 0) {
			const error = jobReason(ran.stderr);
			// 3: this host cannot isolate the programs and isolation was not waived; none will run here.
			if (ran.status === 3) throw new Error(error);
			return { ...out, status: "failed", error };
		}
		const read = readAdmission(to);
		const a = read.admission;
		console.error(`sample ${k}${n ? `, correction ${n}` : ""}: ${admissionLine(a)}`);
		out.status = a.admitted ? "admitted" : "rejected";
		out.admission = { dir: join(String(k), `admission${tail}`), expert_rate: a.expert.checker_rate, random_rate: a.random.checker_rate, reasons: a.reasons }; // biome-ignore format: one object
		if (!a.admitted) return { ...out, seen: evidence(a) };
		if (store) {
			const recs = taskRecords(to, got.instruction, read, { env: values.env });
			writeArtifact(store, recs.checker);
			writeArtifact(store, recs.expert);
			writeArtifact(store, recs.task);
			out.records = { task: recs.task.id, checker: recs.checker.id, expert: recs.expert.id };
		}
		return out;
	};
	for (let k = 0; k < samples; k++) {
		const prompt = taskPrompt(env, gen.idea, admitted, rejected);
		let reply = answer(prompt, k, 0);
		if (reply === null) break;
		let got = judge(reply, k, 0);
		const corrected = []; // why each reply before the last one did not stand
		for (;;) {
			const why = got.error ?? got.admission?.reasons.join("; ");
			if (got.error) console.error(`sample ${k}${corrected.length ? `, correction ${corrected.length}` : ""}: ${got.status}: ${got.error}`);
			if (got.status === "admitted" || corrected.length >= corrections) break;
			const next = answer(taskCorrection(prompt, reply, why, got.seen), k, corrected.length + 1);
			if (next === null) break;
			corrected.push(why);
			reply = next;
			got = judge(reply, k, corrected.length);
		}
		const { seen: _, ...last } = got;
		if (got.status === "admitted") admitted.push(got.instruction);
		else if (got.instruction !== null) rejected.push({ instruction: got.instruction, reason: got.error ?? got.admission.reasons.join("; ") });
		gen.samples.push({ index: k, ...last, corrected });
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
