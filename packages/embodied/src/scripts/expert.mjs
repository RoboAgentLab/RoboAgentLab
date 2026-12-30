#!/usr/bin/env node
/**
 * expert.mjs import <file | name> --robot <robot> [--suite <s>] [--task <t>] [--tier <tier>] --store <dir> [-- <pi flags>]
 * expert.mjs goals <goals.json> --robot <robot> [--suite <s>] --task <t> --tier <tier> --store <dir> [-- <pi flags>]
 * expert.mjs verify <expert id> --seeds 0-9 --out <dir> --store <dir> [--min-rate 0.8] [-j <n>]
 * expert.mjs generate --robot <robot> [--suite <s>] --task <t> --tier <tier> --instruction <text> --out <dir> --store <dir>
 *            (--model <provider/id> [--thinking <level>] | --proposals <dir>) [--corrections 2] [--episodes 10] [--seed 0]
 *            [--reference <file | name>]... [--have sam3,fingers] [--min-rate 0.8] [-j <n>] [-- <pi flags>]
 * expert.mjs run <expert id> --seeds <0-49 | kept> --out <dir> --store <dir> [-j <n>] [--admit <option>]...
 *
 * `infra/gen_expert` on a robot's simulator (src/infra/expert.ts). An expert is a program for the robot's code API at one
 * tier, kept as an `expert` record; it runs as `--code-oracle` does, through the robot's own eval.sh and the env server's
 * sandbox, and no model is asked. A tier with the simulator's state (`privileged`, `<tier>+privileged`) marks the record,
 * and the episodes it leaves.
 *
 * import    a hand-written program: a --code-oracle file, or a name in the robot's oracle folder. Its header's tier and
 *           task fields are taken, its prelude is inlined.
 * goals     a JSON list of {"pick": "red cube"} and {"place": "green cube", "above_m": 0.05} in turn, as a program over
 *           the tier's pose and motion primitives (high, privileged) or the grasp provider's (low).
 * verify    runs it from start to end on every seed and stores a second `expert` record, whose parent is the first, with
 *           the success rate by the simulator's own signal, the seeds it solved and the reason of every other. It is
 *           usable at --min-rate or above. A seed without a verdict (the environment failed) stops the step: the same
 *           command again runs only those.
 * generate  a model writes the program from the task, the tier's functions and reference programs of other tasks, and is
 *           told what its runs showed at most --corrections times (0 to 3). Every program is run on --episodes seeds that
 *           no earlier one was run on, from --seed. --proposals is a folder of replies in a model's place (`0.md`,
 *           `1.md`, ...). --have names the capabilities the env server will have, whose functions the prompt lists.
 * run       replays a usable expert over seeds (`kept`: the ones it solved) with --collect-flywheel-data, and gives the
 *           raw episodes, one per seed, to the admit step: a `dataset` record whose parent is the expert. Every episode
 *           says `planner: "expert"`. --admit adds one option of admit.mjs trajectories (--admit=--include-failures).
 *           The same command again runs only the seeds without a verdict.
 *
 * <out> gets `program/` (the file that ran), `cells/` (eval.sh's), and for `run` `data/` (the raw episodes) and run.json.
 * $PI is the pi that eval.sh runs. The record store is --store, else $PI_EMBODIED_DIRS_RECORDS. The result is one JSON object
 * on stdout. Exit 1 on a refusal, a seed without a verdict, an expert that is not usable, or a dataset that keeps nothing.
 */
import { spawnSync } from "node:child_process";
import { existsSync, mkdirSync, readFileSync, writeFileSync } from "node:fs";
import { join, resolve } from "node:path";
import { fileURLToPath } from "node:url";
import { parseArgs } from "node:util";
import { askPi } from "../infra/ask-pi.ts";
import {
	argsError,
	EXPERT_ROBOTS,
	evalArgs,
	expertBody,
	expertCorrection,
	expertFromFile,
	expertFromGoals,
	expertPrompt,
	expertRecord,
	expertRecordError,
	extractProgram,
	MIN_RATE,
	parseSeeds,
	programFile,
	rawEpisodes,
	readSeeds,
	runEvidence,
	SYSTEM_PROMPT,
	targetError,
	verify,
} from "../infra/expert.ts";
import { readArtifact, storeDir, writeArtifact } from "../infra/records.ts";

const USAGE = "usage: expert.mjs import | goals | verify | generate | run ... --store <dir> (see the head of the script)";
const here = (path) => fileURLToPath(new URL(path, import.meta.url));

/** The options each command reads; another's is refused, not ignored. */
const TARGET = ["robot", "suite", "task", "tier", "store"];
const READS = {
	import: TARGET,
	goals: TARGET,
	verify: ["seeds", "out", "store", "min-rate", "jobs"],
	generate: [...TARGET, "instruction", "out", "model", "thinking", "proposals", "corrections", "episodes", "seed", "reference", "have", "min-rate", "jobs", "pi"], // biome-ignore format: one list
	run: ["seeds", "out", "store", "jobs", "admit"],
};

const whole = (name, v, fallback, min, max = Number.MAX_SAFE_INTEGER) => {
	if (v === undefined) return fallback;
	if (!/^\d+$/.test(v) || Number(v) < min || Number(v) > max)
		throw new Error(`--${name} must be a whole number from ${min}${max < Number.MAX_SAFE_INTEGER ? ` to ${max}` : ""}, not ${v}`);
	return Number(v);
};
const need = (name, v) => {
	if (!v?.trim()) throw new Error(`--${name} is needed`);
	return v.trim();
};

/** Run a record's program over seeds in <out>/cells; what each seed gave. */
function runSeeds(record, seeds, out, { jobs, data }) {
	const file = programFile(record);
	mkdirSync(join(out, "program"), { recursive: true });
	const program = join(out, "program", file.name);
	writeFileSync(program, file.text);
	const cells = join(out, "cells");
	const args = evalArgs(record.body, program, cells, seeds, data !== undefined);
	const line =
		jobs > 1
			? [here("./eval-parallel.sh"), "-j", String(jobs), record.body.robot, ...args]
			: [here(`../robots/${record.body.robot}/eval.sh`), ...args];
	// What it prints is progress: stdout is this script's result.
	const ran = spawnSync("bash", line, {
		stdio: ["ignore", 2, 2],
		env: { ...process.env, ...(data === undefined ? {} : { PI_EMBODIED_DIRS_FLYWHEEL: data }) },
	});
	if (ran.error) throw new Error(`eval.sh: ${ran.error.message}`);
	if (ran.signal) throw new Error(`eval.sh was stopped (${ran.signal}); run it again to go on`);
	// Its own exit says only that a cell has no verdict, or that it refused the line; the cells say which.
	return readSeeds(cells, seeds, file.sha256);
}

function stored(store, record) {
	const { record: kept, existed } = writeArtifact(store, record);
	console.error(`${existed ? "already stored" : "stored"} ${kept.id} in ${store}`);
	return kept;
}
function expertOf(store, id) {
	const record = readArtifact(store, id);
	const error = expertRecordError(record);
	if (error) throw new Error(`${id}: ${error}`);
	return record;
}
const summary = (v) => `${v.successes} of ${v.seeds.length} seeds solved; ${v.usable ? "usable" : "not usable"} at a rate of ${v.min_rate}`;
const print = (v) => console.log(JSON.stringify(v, null, 2));

try {
	const { values, positionals } = parseArgs({
		allowPositionals: true,
		options: {
			robot: { type: "string" },
			suite: { type: "string" },
			task: { type: "string" },
			tier: { type: "string" },
			store: { type: "string" },
			seeds: { type: "string" },
			out: { type: "string" },
			"min-rate": { type: "string" },
			jobs: { type: "string", short: "j" },
			instruction: { type: "string" },
			model: { type: "string" },
			thinking: { type: "string" },
			proposals: { type: "string" },
			corrections: { type: "string" },
			episodes: { type: "string" },
			seed: { type: "string" },
			reference: { type: "string", multiple: true },
			have: { type: "string" },
			pi: { type: "string" },
			admit: { type: "string", multiple: true },
		},
	});
	const [command, ...rest] = positionals;
	if (!Object.hasOwn(READS, command ?? "")) throw new Error(USAGE);
	const stray = Object.keys(values).filter((k) => !READS[command].includes(k));
	if (stray.length) throw new Error(`${command} takes no ${stray.map((k) => `--${k}`).join(", ")}`);
	const ref = command === "generate" ? undefined : rest.shift();
	if (command !== "generate" && !ref) throw new Error(USAGE);
	if (rest.length && READS[command] !== TARGET && command !== "generate")
		throw new Error(`${command} takes no pi flags: the record holds them (${rest.join(" ")})`);
	const badArgs = argsError(rest);
	if (badArgs) throw new Error(badArgs);
	const store = storeDir(values.store);
	const jobs = whole("jobs", values.jobs, 1, 1, 64);
	const minRate = values["min-rate"] === undefined ? MIN_RATE : Number(values["min-rate"]);
	if (!(minRate > 0 && minRate <= 1)) throw new Error(`--min-rate must be above 0 and at most 1, not ${values["min-rate"]}`);
	const task = Object.fromEntries(["suite", "task"].filter((k) => values[k] !== undefined).map((k) => [k, values[k]]));
	const oracles = () => here(`../robots/${values.robot}/oracle/`);

	if (command === "import") {
		const robot = need("robot", values.robot);
		const { body, name } = expertFromFile(ref, oracles(), { robot, task, tier: values.tier, args: rest });
		print(stored(store, expertRecord(body, { params: { source: "file", name } })));
	} else if (command === "goals") {
		const goals = JSON.parse(readFileSync(ref, "utf8"));
		const body = expertFromGoals({ robot: need("robot", values.robot), task, tier: need("tier", values.tier), goals, args: rest });
		print(stored(store, expertRecord(body, { params: { source: "goals" } })));
	} else if (command === "verify") {
		const record = expertOf(store, ref);
		if (record.body.verification) throw new Error(`${ref} was verified; verify the expert it was made from (${record.parents.join(", ")})`);
		const out = resolve(need("out", values.out));
		const runs = runSeeds(record, parseSeeds(need("seeds", values.seeds)), out, { jobs });
		const verification = verify(runs, minRate);
		const done = stored(store, expertRecord({ ...record.body, verification }, { params: record.produced_by.params, run: out, parents: [record.id] }));
		console.error(`${done.id}: ${summary(verification)}`);
		print(done);
		if (!verification.usable) process.exitCode = 1;
	} else if (command === "generate") {
		const [robot, tier] = [need("robot", values.robot), need("tier", values.tier)];
		const wrong = targetError(robot, task, tier);
		if (wrong) throw new Error(wrong);
		if ((values.model === undefined) === (values.proposals === undefined))
			throw new Error("name one proposer: --model <provider/id> or --proposals <dir>");
		if (values.thinking !== undefined && values.model === undefined) throw new Error("--thinking is the model's: it needs --model");
		const out = resolve(need("out", values.out));
		if (existsSync(join(out, "gen.json"))) throw new Error(`${join(out, "gen.json")} already exists: a run never overwrites another's`);
		const corrections = whole("corrections", values.corrections, 2, 0, 3);
		const episodes = whole("episodes", values.episodes, 10, 1);
		const first = whole("seed", values.seed, 0, 0);
		const references = (values.reference ?? []).map((r) => {
			const got = expertFromFile(r, oracles(), { robot, task: {}, tier: undefined });
			if (JSON.stringify(got.body.task) === JSON.stringify(task))
				throw new Error(`${got.name} solves this very task: it is an expert already (expert.mjs import)`);
			return { name: got.name, source: got.body.source };
		});
		const have = (values.have ?? "sam3,fingers").split(",").map((h) => h.trim()).filter(Boolean);
		const prompt = expertPrompt({ robot, task, tier, instruction: need("instruction", values.instruction), have, references });
		const pi = values.pi?.trim() || process.env.PI_EMBODIED_PI?.trim() || "pi";
		mkdirSync(out, { recursive: true });
		const proposer = values.model ? { kind: "model", model: values.model } : { kind: "files", dir: resolve(values.proposals) };
		const gen = { robot, task, tier, instruction: values.instruction.trim(), proposer, attempts: [], expert: null };
		const save = () => writeFileSync(join(out, "gen.json"), `${JSON.stringify(gen, null, 2)}\n`);
		let ask = prompt;
		for (let k = 0; k <= corrections; k++) {
			const dir = join(out, String(k));
			let reply;
			if (values.proposals) {
				const file = join(resolve(values.proposals), `${k}.md`);
				if (!existsSync(file)) break;
				reply = readFileSync(file, "utf8");
			} else {
				mkdirSync(dir, { recursive: true });
				writeFileSync(join(dir, "prompt.md"), `${ask}\n`);
				reply = askPi({ pi, model: values.model, system: SYSTEM_PROMPT, prompt: ask, thinking: values.thinking, who: "the proposer" });
				writeFileSync(join(dir, "reply.md"), reply);
			}
			const got = extractProgram(reply);
			if ("error" in got) {
				gen.attempts.push({ expert: null, error: got.error, rate: null });
				save();
				ask = expertCorrection(prompt, null, `${got.error}.`);
				continue;
			}
			const params = { source: values.model ? "model" : "files", ...(values.model ? { model: values.model } : {}), instruction: gen.instruction, attempt: k };
			const record = stored(store, expertRecord(expertBody({ robot, task, tier, source: got.source, args: rest }), { params }));
			// A correction has seen the runs before it, so it is judged on other seeds.
			const seeds = Array.from({ length: episodes }, (_, i) => first + k * episodes + i);
			const runs = runSeeds(record, seeds, dir, { jobs });
			const verification = verify(runs, minRate);
			console.error(`attempt ${k}: ${summary(verification)}`);
			const done = stored(store, expertRecord({ ...record.body, verification }, { params, run: dir, parents: [record.id] }));
			gen.attempts.push({ expert: done.id, error: null, rate: verification.rate });
			if (verification.usable) gen.expert = done.id;
			save();
			if (verification.usable) break;
			ask = expertCorrection(prompt, got.source, runEvidence(runs));
		}
		save();
		print(gen);
		if (!gen.expert) process.exitCode = 1;
	} else {
		const record = expertOf(store, ref);
		const v = record.body.verification;
		if (!v) throw new Error(`${ref} was not verified: expert.mjs verify ${ref} first`);
		if (!v.usable) throw new Error(`${ref} is not usable: ${summary(v)}`);
		if (!EXPERT_ROBOTS[record.body.robot].records)
			throw new Error(`${record.body.robot}'s env server does not hand a program's steps back, so its episodes cannot be collected`);
		const seeds = values.seeds === "kept" ? v.kept : parseSeeds(need("seeds", values.seeds));
		const out = resolve(need("out", values.out));
		const data = join(out, "data");
		const runs = runSeeds(record, seeds, out, { jobs, data });
		// Every seed needs a verdict; how many it solved is the replay's own number, not a second verification.
		const { successes, failures, rate } = verify(runs, v.min_rate);
		const episodes = rawEpisodes(data, record.body.robot, record.id, seeds);
		const missing = seeds.filter((s) => !episodes.some((e) => e.seed === s));
		if (!episodes.length) throw new Error("no seed left a raw episode (the runs' stderr.log says why)");
		const spaces = [...new Set(episodes.map((e) => e.space))];
		if (spaces.length > 1) throw new Error(`the episodes are of several spaces (${spaces.join(", ")})`);
		const line = ["trajectories", "--robot", record.body.robot, ...(spaces[0] ? ["--space", spaces[0]] : []),
			...(record.body.privileged ? ["--include-privileged"] : []), "--parent", record.id, "--store", store,
			...(values.admit ?? []), ...episodes.map((e) => e.path)]; // biome-ignore format: one list
		const admit = spawnSync(process.execPath, [...process.execArgv, here("./admit.mjs"), ...line], {
			encoding: "utf8",
			maxBuffer: 1 << 30,
			stdio: ["ignore", "pipe", "inherit"],
		});
		if (admit.error) throw admit.error;
		if (admit.status !== 0) throw new Error("the admit step refused");
		const dataset = JSON.parse(admit.stdout);
		const done = { expert: record.id, privileged: record.body.privileged, seeds, successes, rate, failures, not_recorded: missing, dataset: dataset.id, totals: dataset.body.totals };
		writeFileSync(join(out, "run.json"), `${JSON.stringify(done, null, 2)}\n`);
		if (missing.length) console.error(`no raw episode for seed ${missing.join(", ")} (their stderr.log says why)`);
		print(done);
		if (!dataset.body.totals.kept) process.exitCode = 1;
	}
} catch (e) {
	console.error(`expert: ${e instanceof Error ? e.message : e}`);
	process.exit(1);
}
