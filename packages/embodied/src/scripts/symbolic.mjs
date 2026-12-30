#!/usr/bin/env node
/**
 * symbolic.mjs <dir> --world <name | dir> (--model <provider/id> | --proposals <dir>) [--write goal|problem]
 *              [--task <text>] [--attempts 3] [--search gbfs|bfs] [--max-nodes <n>] [--timeout <s>]
 *              [--fast-downward <fast-downward.py>] [--python <exe>] [--pi <exe>] [--thinking <level>] [--text]
 *
 * `act/symbolic` over `exec/pddl` on a symbolic world (`env/mock`; src/infra/symbolic.ts). The world is one shipped
 * with the services (`blocks`, `kitchen`) or a directory with domain.pddl, world.pddl (the true state and the operator's
 * goal) and task.md. The writer is shown the domain, the objects, the facts that hold and the instruction (--task, else
 * the world's task.md), never the world's goal, and writes PDDL: the goal (--write goal, the default) or the whole
 * problem (--write problem). The planning job (`python -m pi_embodied_services.symbolic.plan`) plans it and runs the plan
 * on the world. When the PDDL cannot be read, no plan is found, or the plan fails on the world, the writer gets the
 * reason and writes again, up to --attempts times; the first plan that runs through ends the run, and the world's goal
 * judges the state it left. The writer is a planner model (--model, asked through pi in print mode without tools,
 * extensions, skills or context files: --pi, else $PI_EMBODIED_PI, else pi) or a folder of replies (--proposals:
 * `<k>.md` for attempt k; a missing one ends the run). --fast-downward names a Fast Downward the operator installed, to
 * plan with instead of the built-in planner; --search is then lama-first (the default), lama, seq-opt-lmcut, astar-lmcut
 * or astar-blind.
 *
 * <dir> must not hold a run yet (a symbolic.json, a tamp.json or an attempt's folder); per attempt it gets `<k>/` with `prompt.md` and `reply.md` (a model's), the
 * PDDL extracted (`given.pddl`) and the job's directory `<k>/plan/`. symbolic.json is printed at the end (--text: one
 * line per attempt and the outcome). Exit 1 on a usage error, a writer or world that does not answer, or when no plan
 * ran on the world; a plan that ran but missed the world's goal exits 0 with `goal_met: false`.
 *
 * symbolic.mjs <dir> --world <name | dir> --tamp [--model <provider/id> | --proposals <dir>] [--seed 0] [--samples 16]
 *              [--max-samples 2000] [--skeletons 16] [--trust-refiners <dir>] [--search bfs|gbfs] ...
 *
 * `exec/tamp:bilevel` (src/infra/tamp.ts) on a world that also has a continuous state and refiners (`obstruction`
 * ships): the job is `python -m pi_embodied_services.symbolic.tamp`, which asks the planner for a skeleton, refines
 * each step with the world's refiners and, when a step cannot be refined, forbids it and asks for another. Without a
 * writer it plans the world's own goal, once, and asks no model; with one the writer writes the goal as above and is
 * told why no plan could be refined. A world that is a directory has its refiners.py run in the job's process, so the
 * operator names the folder a second time with --trust-refiners. <dir> must not hold a run of either kind yet; the job's
 * directory is `<k>/tamp/` (refined.json), and tamp.json is printed at the end: per attempt the skeletons tried with
 * each step's samples and failures, then the refined plan with its parameters, the world's verdict, the budgets, the
 * seed, the SHA-256 of the world's files and the modules that ran (the world alone when no job started). A job that a
 * budget ended (--timeout, --skeletons, --max-samples, --max-nodes) is `limit`, and the writer is told that and not
 * that the world refused a step. Exit 1 when no refined plan ran.
 */
import { spawnSync } from "node:child_process";
import { existsSync, mkdirSync, readdirSync, readFileSync, writeFileSync } from "node:fs";
import { join, resolve } from "node:path";
import { fileURLToPath } from "node:url";
import { parseArgs } from "node:util";
import { askPi } from "../infra/ask-pi.ts";
import {
	attemptOf,
	attemptReason,
	extractPddl,
	FAST_DOWNWARD_SEARCHES,
	revisionPrompt,
	SEARCHES,
	SYSTEM_PROMPT,
	symbolicPrompt,
	symbolicText,
	WRITES,
} from "../infra/symbolic.ts";
import { addTampResult, newTampAccount, TAMP_FLAGS, tampJobArgs, tampText } from "../infra/tamp.ts";

const USAGE = "usage: symbolic.mjs <dir> --world <name|dir> (--model <provider/id> | --proposals <dir> | --tamp) [--write goal|problem] ...";

try {
	const { values, positionals } = parseArgs({
		allowPositionals: true,
		options: {
			world: { type: "string" },
			task: { type: "string" },
			write: { type: "string" },
			model: { type: "string" },
			proposals: { type: "string" },
			attempts: { type: "string" },
			search: { type: "string" },
			"fast-downward": { type: "string" },
			"max-nodes": { type: "string" },
			timeout: { type: "string" },
			python: { type: "string" },
			pi: { type: "string" },
			thinking: { type: "string" },
			text: { type: "boolean" },
			tamp: { type: "boolean" },
			seed: { type: "string" },
			samples: { type: "string" },
			"max-samples": { type: "string" },
			skeletons: { type: "string" },
			"trust-refiners": { type: "string" },
		},
	});
	if (positionals.length !== 1 || !values.world?.trim()) throw new Error(USAGE);
	const tamp = values.tamp === true;
	const given = TAMP_FLAGS.filter((f) => values[f] !== undefined);
	if (!tamp && given.length) throw new Error(`--${given[0]} is the bilevel search's: it needs --tamp`);
	// Under --tamp a run without a writer plans the world's own goal; otherwise exactly one writer is named.
	const unwritten = tamp && values.model === undefined && values.proposals === undefined;
	if (!unwritten && (values.model === undefined) === (values.proposals === undefined))
		throw new Error("name one writer: --model <provider/id> or --proposals <dir>");
	if (unwritten && values.attempts !== undefined)
		throw new Error("--attempts is the writer's: without --model or --proposals the world's own goal is planned once");
	const tampJob = tamp ? tampJobArgs(values) : { args: [] };
	if ("error" in tampJob) throw new Error(tampJob.error);
	if (values.thinking !== undefined && values.model === undefined) throw new Error("--thinking is the model's: it needs --model");
	const write = values.write ?? "goal";
	if (!WRITES.includes(write)) throw new Error(`--write must be one of ${WRITES.join(", ")}, not ${write}`);
	const outside = values["fast-downward"]?.trim();
	if (outside === "") throw new Error("--fast-downward names the program: its fast-downward.py");
	if (outside !== undefined && tamp) throw new Error("--fast-downward plans no skeletons: the bilevel search asks the built-in planner");
	const searches = outside === undefined ? SEARCHES : FAST_DOWNWARD_SEARCHES;
	const search = values.search ?? searches[0];
	if (!searches.includes(search))
		throw new Error(`--search must be ${searches.slice(0, -1).join(", ")} or ${searches.at(-1)}${outside === undefined ? "" : " with --fast-downward"}, not ${search}`);
	if (outside !== undefined && values["max-nodes"] !== undefined)
		throw new Error("--max-nodes is the built-in planner's: --timeout limits Fast Downward");
	// Before a writer is asked for anything.
	if (outside !== undefined && !existsSync(outside)) throw new Error(`no Fast Downward at ${outside}: name its fast-downward.py`);
	if (values.attempts !== undefined && !(/^\d+$/.test(values.attempts) && Number(values.attempts) >= 1))
		throw new Error(`--attempts must be a whole number >= 1, not ${values.attempts}`);
	if (values["max-nodes"] !== undefined && !(/^\d+$/.test(values["max-nodes"]) && Number(values["max-nodes"]) >= 1))
		throw new Error(`--max-nodes must be a whole number >= 1, not ${values["max-nodes"]}`);
	if (values.timeout !== undefined && !(Number(values.timeout) > 0)) throw new Error(`--timeout must be > 0, not ${values.timeout}`);
	const attempts = unwritten ? 1 : Number(values.attempts ?? 3);
	const dir = resolve(positionals[0]);
	const record = tamp ? "tamp.json" : "symbolic.json";
	// Both kinds of run write <k>/prompt.md, reply.md and given.pddl, so the other kind's record, or an attempt's
	// folder without a record (a run that was cut short), marks the folder as taken too.
	const taken = [record, "symbolic.json", "tamp.json"].find((f) => existsSync(join(dir, f)))
		?? (existsSync(dir) ? readdirSync(dir).find((f) => /^\d+$/.test(f)) : undefined); // biome-ignore format: one expression
	if (taken !== undefined) throw new Error(`${join(dir, taken)} already exists: a run never overwrites another's`);
	const python = values.python?.trim() || "python3";
	const pi = values.pi?.trim() || process.env.PI_EMBODIED_PI?.trim() || "pi";
	const services = fileURLToPath(new URL("../../../../services/", import.meta.url));
	const pyEnv = { ...process.env, PYTHONPATH: [services, process.env.PYTHONPATH].filter(Boolean).join(":") };
	const worldArg = existsSync(values.world) ? resolve(values.world) : values.world;

	// Under --tamp the job describes the world itself, after checking its state and refiners: a world it would refuse
	// is refused here, before anything is written.
	const describe = ["-m", `pi_embodied_services.symbolic.${tamp ? "tamp" : "plan"}`, "--world", worldArg, "--describe"];
	if (values["trust-refiners"] !== undefined) describe.push("--trust-refiners", values["trust-refiners"]);
	const described = spawnSync(python, describe, { env: pyEnv, encoding: "utf8" });
	if (described.error) throw new Error(`${python}: ${described.error.message}`);
	if (described.status !== 0) throw new Error(described.stderr.trim() || `${describe[1]} exited ${described.status}`);
	const world = JSON.parse(described.stdout);
	const task = values.task?.trim() || world.task;
	if (!task && !unwritten) throw new Error(`${world.world} has no task.md: give the instruction with --task`);
	const writer = values.model
		? { kind: "model", model: values.model }
		: values.proposals
			? { kind: "files", dir: resolve(values.proposals) }
			: { kind: "world" };

	mkdirSync(dir, { recursive: true });
	const account = tamp ? newTampAccount(world.world, task ?? null, writer) : {
		world: world.world,
		task,
		write,
		search,
		writer: values.model ? { kind: "model", model: values.model } : { kind: "files", dir: resolve(values.proposals) },
		attempts: [],
		ran: null,
		planner: null,
		plan: null,
		goal_met: null,
	};
	const save = () => writeFileSync(join(dir, record), `${JSON.stringify(account, null, 2)}\n`);
	const first = unwritten ? "" : symbolicPrompt(world, task, write);
	let prompt = first;
	for (let k = 0; k < attempts; k++) {
		const here = join(dir, String(k));
		let reply;
		if (unwritten) {
			mkdirSync(here, { recursive: true });
		} else if (values.proposals) {
			const file = join(resolve(values.proposals), `${k}.md`);
			if (!existsSync(file)) break;
			reply = readFileSync(file, "utf8");
			mkdirSync(here, { recursive: true });
		} else {
			mkdirSync(here, { recursive: true });
			writeFileSync(join(here, "prompt.md"), `${prompt}\n`);
			reply = askPi({ pi, model: values.model, system: SYSTEM_PROMPT, prompt, thinking: values.thinking, who: "the writer" });
			writeFileSync(join(here, "reply.md"), reply);
		}
		const got = unwritten ? { pddl: null } : extractPddl(reply);
		let attempt;
		if ("error" in got) {
			attempt = { index: k, status: "refused", error: got.error, plan_length: null, expanded: null, goal_met: null };
			// A reply without PDDL never reached the job: the attempt has no samples, skeletons or digests.
			if (tamp) Object.assign(attempt, { samples: null, seconds: null, given_sha256: null, problem_sha256: null, skeletons: [] });
			prompt = `${first}\n\nYour previous reply had no usable PDDL: ${got.error}. Answer with one \`\`\`pddl block.`;
		} else if (tamp) {
			if (got.pddl !== null) writeFileSync(join(here, "given.pddl"), `${got.pddl}\n`);
			const out = join(here, "tamp");
			const job = ["-m", "pi_embodied_services.symbolic.tamp", "--world", worldArg, "--out", out, ...tampJob.args];
			if (got.pddl !== null) job.push("--goal", join(here, "given.pddl"));
			const limitMs = (Number(values.timeout ?? 60) + 60) * 1000;
			const ran = spawnSync(python, job, { env: pyEnv, encoding: "utf8", maxBuffer: 16 << 20, timeout: limitMs });
			if (ran.error) throw new Error(`${python}: ${ran.error.message}`);
			if (ran.status !== 0) throw new Error(ran.stderr.trim() || `symbolic.tamp exited ${ran.status ?? ran.signal}`);
			const reason = addTampResult(account, k, JSON.parse(readFileSync(join(out, "refined.json"), "utf8")));
			attempt = account.attempts.pop();
			if (reason !== null) prompt = revisionPrompt(first, got.pddl ?? "", reason);
		} else {
			writeFileSync(join(here, "given.pddl"), `${got.pddl}\n`);
			const out = join(here, "plan");
			const job = ["-m", "pi_embodied_services.symbolic.plan", "--world", worldArg, `--${write}`, join(here, "given.pddl"),
				"--out", out, "--search", search]; // biome-ignore format: one list
			if (values["max-nodes"] !== undefined) job.push("--max-nodes", values["max-nodes"]);
			if (values.timeout !== undefined) job.push("--timeout", values.timeout);
			if (outside !== undefined) job.push("--fast-downward", resolve(outside));
			const limitMs = (Number(values.timeout ?? 60) + 60) * 1000;
			const ran = spawnSync(python, job, { env: pyEnv, encoding: "utf8", maxBuffer: 16 << 20, timeout: limitMs });
			if (ran.error) throw new Error(`${python}: ${ran.error.message}`);
			if (ran.status !== 0) throw new Error(ran.stderr.trim() || `symbolic.plan exited ${ran.status ?? ran.signal}`);
			const result = JSON.parse(readFileSync(join(out, "plan.json"), "utf8"));
			attempt = attemptOf(k, result);
			const reason = attemptReason(result);
			if (reason === null) {
				account.ran = k;
				account.planner = result.planner;
				account.plan = result.plan;
				account.goal_met = result.world_run.goal_met;
			} else {
				prompt = revisionPrompt(first, got.pddl, reason);
			}
		}
		console.error(`attempt ${k}: ${attempt.status}${attempt.error ? `: ${attempt.error}` : ""}`);
		account.attempts.push(attempt);
		save();
		if (account.ran !== null) break;
	}
	save();
	console.log(values.text ? (tamp ? tampText(account) : symbolicText(account)) : JSON.stringify(account, null, 2));
	if (account.ran === null) process.exit(1);
} catch (e) {
	console.error(`symbolic: ${e instanceof Error ? e.message : e}`);
	process.exit(1);
}
