#!/usr/bin/env node
/**
 * symbolic.mjs <dir> --world <name | dir> (--model <provider/id> | --proposals <dir>) [--write goal|problem]
 *              [--task <text>] [--attempts 3] [--search gbfs|bfs] [--max-nodes <n>] [--timeout <s>]
 *              [--python <exe>] [--pi <exe>] [--thinking <level>] [--text]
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
 * `<k>.md` for attempt k; a missing one ends the run).
 *
 * <dir> must not hold a symbolic.json yet; per attempt it gets `<k>/` with `prompt.md` and `reply.md` (a model's), the
 * PDDL extracted (`given.pddl`) and the job's directory `<k>/plan/`. symbolic.json is printed at the end (--text: one
 * line per attempt and the outcome). Exit 1 on a usage error, a writer or world that does not answer, or when no plan
 * ran on the world; a plan that ran but missed the world's goal exits 0 with `goal_met: false`.
 */
import { spawnSync } from "node:child_process";
import { existsSync, mkdirSync, readFileSync, writeFileSync } from "node:fs";
import { join, resolve } from "node:path";
import { fileURLToPath } from "node:url";
import { parseArgs } from "node:util";
import {
	attemptOf,
	attemptReason,
	extractPddl,
	revisionPrompt,
	SYSTEM_PROMPT,
	symbolicPrompt,
	symbolicText,
	WRITES,
} from "../infra/symbolic.ts";

const USAGE = "usage: symbolic.mjs <dir> --world <name|dir> (--model <provider/id> | --proposals <dir>) [--write goal|problem] ...";
const ASK_MS = 10 * 60_000;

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
			"max-nodes": { type: "string" },
			timeout: { type: "string" },
			python: { type: "string" },
			pi: { type: "string" },
			thinking: { type: "string" },
			text: { type: "boolean" },
		},
	});
	if (positionals.length !== 1 || !values.world?.trim()) throw new Error(USAGE);
	if ((values.model === undefined) === (values.proposals === undefined))
		throw new Error("name one writer: --model <provider/id> or --proposals <dir>");
	if (values.thinking !== undefined && values.model === undefined) throw new Error("--thinking is the model's: it needs --model");
	const write = values.write ?? "goal";
	if (!WRITES.includes(write)) throw new Error(`--write must be one of ${WRITES.join(", ")}, not ${write}`);
	const search = values.search ?? "gbfs";
	if (!["gbfs", "bfs"].includes(search)) throw new Error(`--search must be gbfs or bfs, not ${search}`);
	if (values.attempts !== undefined && !(/^\d+$/.test(values.attempts) && Number(values.attempts) >= 1))
		throw new Error(`--attempts must be a whole number >= 1, not ${values.attempts}`);
	if (values["max-nodes"] !== undefined && !(/^\d+$/.test(values["max-nodes"]) && Number(values["max-nodes"]) >= 1))
		throw new Error(`--max-nodes must be a whole number >= 1, not ${values["max-nodes"]}`);
	if (values.timeout !== undefined && !(Number(values.timeout) > 0)) throw new Error(`--timeout must be > 0, not ${values.timeout}`);
	const attempts = Number(values.attempts ?? 3);
	const dir = resolve(positionals[0]);
	if (existsSync(join(dir, "symbolic.json")))
		throw new Error(`${join(dir, "symbolic.json")} already exists: a run never overwrites another's`);
	const python = values.python?.trim() || "python3";
	const pi = values.pi?.trim() || process.env.PI_EMBODIED_PI?.trim() || "pi";
	const services = fileURLToPath(new URL("../../../../services/", import.meta.url));
	const pyEnv = { ...process.env, PYTHONPATH: [services, process.env.PYTHONPATH].filter(Boolean).join(":") };
	const worldArg = existsSync(values.world) ? resolve(values.world) : values.world;

	const described = spawnSync(python, ["-m", "pi_embodied_services.symbolic.plan", "--world", worldArg, "--describe"], {
		env: pyEnv,
		encoding: "utf8",
	});
	if (described.error) throw new Error(`${python}: ${described.error.message}`);
	if (described.status !== 0) throw new Error(described.stderr.trim() || `symbolic.plan exited ${described.status}`);
	const world = JSON.parse(described.stdout);
	const task = values.task?.trim() || world.task;
	if (!task) throw new Error(`${world.world} has no task.md: give the instruction with --task`);

	mkdirSync(dir, { recursive: true });
	const account = {
		world: world.world,
		task,
		write,
		search,
		writer: values.model ? { kind: "model", model: values.model } : { kind: "files", dir: resolve(values.proposals) },
		attempts: [],
		ran: null,
		plan: null,
		goal_met: null,
	};
	const save = () => writeFileSync(join(dir, "symbolic.json"), `${JSON.stringify(account, null, 2)}\n`);
	const first = symbolicPrompt(world, task, write);
	let prompt = first;
	for (let k = 0; k < attempts; k++) {
		const here = join(dir, String(k));
		let reply;
		if (values.proposals) {
			const file = join(resolve(values.proposals), `${k}.md`);
			if (!existsSync(file)) break;
			reply = readFileSync(file, "utf8");
			mkdirSync(here, { recursive: true });
		} else {
			mkdirSync(here, { recursive: true });
			writeFileSync(join(here, "prompt.md"), `${prompt}\n`);
			const args = ["-p", "--no-session", "--no-tools", "--no-extensions", "--no-skills", "--no-context-files",
				"--model", values.model, "--system-prompt", SYSTEM_PROMPT]; // biome-ignore format: one list
			if (values.thinking) args.push("--thinking", values.thinking);
			const asked = spawnSync(pi, [...args, prompt], { encoding: "utf8", timeout: ASK_MS, maxBuffer: 16 << 20 });
			if (asked.error) throw new Error(`${pi}: ${asked.error.message}`);
			if (asked.status !== 0)
				throw new Error(`the writer exited ${asked.status ?? asked.signal}: ${(asked.stderr || "").trim().slice(-400)}`);
			reply = asked.stdout;
			writeFileSync(join(here, "reply.md"), reply);
		}
		const got = extractPddl(reply);
		let attempt;
		if ("error" in got) {
			attempt = { index: k, status: "refused", error: got.error, plan_length: null, expanded: null, goal_met: null };
			prompt = `${first}\n\nYour previous reply had no usable PDDL: ${got.error}. Answer with one \`\`\`pddl block.`;
		} else {
			writeFileSync(join(here, "given.pddl"), `${got.pddl}\n`);
			const out = join(here, "plan");
			const job = ["-m", "pi_embodied_services.symbolic.plan", "--world", worldArg, `--${write}`, join(here, "given.pddl"),
				"--out", out, "--search", search]; // biome-ignore format: one list
			if (values["max-nodes"] !== undefined) job.push("--max-nodes", values["max-nodes"]);
			if (values.timeout !== undefined) job.push("--timeout", values.timeout);
			const limitMs = (Number(values.timeout ?? 60) + 60) * 1000;
			const ran = spawnSync(python, job, { env: pyEnv, encoding: "utf8", maxBuffer: 16 << 20, timeout: limitMs });
			if (ran.error) throw new Error(`${python}: ${ran.error.message}`);
			if (ran.status !== 0) throw new Error(ran.stderr.trim() || `symbolic.plan exited ${ran.status ?? ran.signal}`);
			const result = JSON.parse(readFileSync(join(out, "plan.json"), "utf8"));
			attempt = attemptOf(k, result);
			const reason = attemptReason(result);
			if (reason === null) {
				account.ran = k;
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
	console.log(values.text ? symbolicText(account) : JSON.stringify(account, null, 2));
	if (account.ran === null) process.exit(1);
} catch (e) {
	console.error(`symbolic: ${e instanceof Error ? e.message : e}`);
	process.exit(1);
}
