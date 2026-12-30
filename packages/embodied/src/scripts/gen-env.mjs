#!/usr/bin/env node
/**
 * gen-env.mjs <dir> (--model <provider/id> [--samples 4] | --proposals <dir>) [--scene <spec.json | scene record id>]
 *             [--idea <text>] [--agent gripper|robot] [--assets <dir>] [--corrections 2] [--episodes 5] [--seed 0]
 *             [--settle <s>] [--min-expert 0.8] [--max-random 0] [--timeout <s>] [--python <exe>] [--pi <exe>]
 *             [--thinking <level>] [--store <dir>] [--text]
 * gen-env.mjs <dir> --judge <admission dir> --expert <act.py> [--task <task record id>] [--episodes 5] [--seed 0] ...
 *
 * `infra/gen_task` with `infra/gen_checker` and `infra/gen_expert` on a scene (src/infra/gen-env.ts): a proposer writes a
 * task whose goal is data over the scene's things, with the scene (--scene leaves that out: then every proposal is for
 * the scene, or the template of scenes, given there), functions for what a goal cannot say, and an expert. The
 * admission job (`python -m pi_embodied_services.scenes.task_gen`) tries it gate by gate: the scene stands, a seed gives
 * one episode, the goal does not hold at the start, neither nobody acting nor a random policy reaches it, and the expert
 * does. A program a reply holds runs under a uid of its own, so on a host that cannot give one (no root, or no Linux) the
 * run stops at the first.
 *
 * The proposer is a planner model asked through pi without tools, extensions, skills or context files, or a folder of
 * replies: <k>.md, and <k>-<n>.md for its n-th correction. A reply that is no task, is refused or is not admitted goes
 * back at most --corrections times with the reasons, a few steps of the episodes that show them, and how things in each
 * other could be parted. A correction is judged on seeds it has not seen. Each later proposal is told the tasks there are,
 * those of the store on the same scene among them, and one that asks the same of the same scene is refused.
 *
 * <dir> must not hold a gen.json yet; sample k gets `<k>/` with the prompts, the replies, `task.json`, `act.py` and the
 * job's directory `admission/` (-<n> for a correction). That directory is the environment: `PiTask-v0` with
 * `{"task": "<dir>/<k>/admission/task.json"}`, and the line that trains on it goes to stderr. With a record store
 * (--store, else $PI_EMBODIED_DIRS_RECORDS) an admitted task is kept as a `task` record with its `checker`, its `expert` and
 * the --scene record as parents. A task without an expert is admitted as not proven.
 *
 * --judge tries another expert on a task that was admitted; with a store and --task it is kept under that record.
 *
 * --assets is the store of mesh files and asset records a scene names by SHA-256; it is only read. The interpreter is
 * --python, else $PI_EMBODIED_RL_PYTHON, else python3; it needs numpy, scipy, gymnasium and mujoco. Exit 1 on a usage
 * error, a proposer or a job that does not answer, or nothing admitted.
 */
import { existsSync, mkdirSync, readdirSync, readFileSync, statSync, writeFileSync } from "node:fs";
import { join, resolve } from "node:path";
import { fileURLToPath } from "node:url";
import { parseArgs } from "node:util";
import { askPi } from "../infra/ask-pi.ts";
import {
	envCorrection, envEvidence, envLine, envPrompt, envRecords, extractEnv, judgedExpert, readEnvAdmission, SYSTEM_PROMPT,
	sameTask, TASK_ENV_ID, TASK_ENV_MODULE,
} from "../infra/gen-env.ts"; // biome-ignore format: one list
import { EXIT_REFUSED, jobReason, jobSeconds, runJob, settleArgs, shellLine } from "../infra/gen-scene.ts";
import { kindOfId, readArtifact, writeArtifact } from "../infra/records.ts";
import { jobAt, jobPython } from "../infra/rl-train.ts";

const USAGE = "usage: gen-env.mjs <dir> (--model <provider/id> | --proposals <dir> | --judge <admission dir> --expert <act.py>) [--scene <spec.json | scene id>] ...";
const JOB = "pi_embodied_services.scenes.task_gen";
/** The services' EXIT_NOT_ISOLATED: this host cannot run a program of a reply's, and no later one either. */
const NOT_ISOLATED = 3;

try {
	const { values, positionals } = parseArgs({
		allowPositionals: true,
		options: Object.fromEntries([
			...["model", "proposals", "judge", "expert", "task", "scene", "idea", "agent", "assets", "samples", "corrections", "episodes", "seed",
				"settle", "min-expert", "max-random", "timeout", "python", "pi", "thinking", "store"].map((o) => [o, { type: "string" }]),
			["text", { type: "boolean" }],
		]), // biome-ignore format: one list
	});
	if (positionals.length !== 1) throw new Error(USAGE);
	if (["model", "proposals", "judge"].filter((o) => values[o] !== undefined).length !== 1)
		throw new Error("name one of --model <provider/id>, --proposals <dir> and --judge <admission dir>");
	const only = (options, needs, whose) => {
		for (const o of options)
			if (values[o] !== undefined && values[needs] === undefined) throw new Error(`--${o} is ${whose}: it needs --${needs}`);
	};
	only(["thinking"], "model", "the model's");
	only(["expert", "task"], "judge", "for judging an expert");
	if (values.judge !== undefined) {
		if (values.expert === undefined) throw new Error("--judge needs --expert <act.py>");
		for (const o of ["scene", "idea", "agent", "assets", "samples", "corrections", "settle", "max-random"])
			if (values[o] !== undefined) throw new Error(`--${o} is not for --judge: the task stays as it was admitted`);
	}
	if (values.agent !== undefined && !(values.scene && ["gripper", "robot"].includes(values.agent)))
		throw new Error("--agent is gripper or robot, who acts in the scene --scene gives");
	const whole = (name, least, most, fallback) => {
		const given = values[name];
		if (given === undefined) return fallback;
		if (/^\d+$/.test(given) && Number(given) >= least && Number(given) <= most) return Number(given);
		throw new Error(`--${name} must be a whole number from ${least} to ${most}, not ${given}`);
	};
	const samples = whole("samples", 1, 1000, 4);
	const corrections = whole("corrections", 0, 3, 2);
	const episodes = whole("episodes", 1, 200, 5);
	const seed = whole("seed", 0, 2 ** 31, 0);
	const rates = [];
	for (const o of ["min-expert", "max-random"]) {
		if (values[o] === undefined) continue;
		if (!/^(\d+(\.\d*)?|\.\d+)$/.test(values[o]) || Number(values[o]) > 1) throw new Error(`--${o} must be a rate in [0, 1], not ${values[o]}`);
		rates.push(`--${o}`, values[o]);
	}
	const settle = settleArgs({ settle: values.settle });
	const timeout = jobSeconds(values.timeout);
	const assets = values.assets === undefined ? undefined : resolve(values.assets);
	if (assets !== undefined && !(existsSync(assets) && statSync(assets).isDirectory()))
		throw new Error(`--assets ${values.assets} is not a directory`);
	const store = values.store?.trim() || process.env.PI_EMBODIED_DIRS_RECORDS?.trim();
	const dir = resolve(positionals[0]);
	const { python, env } = jobAt(jobPython(values.python));
	const pi = values.pi?.trim() || process.env.PI_EMBODIED_PI?.trim() || "pi";
	const fromStore = assets ? ["--store", assets] : [];

	if (values.judge !== undefined) {
		const from = resolve(values.judge);
		const before = readEnvAdmission(from);
		if (!before.admission.admitted) throw new Error(`--judge ${values.judge}: the task was not admitted`);
		const task = values.task === undefined ? null : store ? readArtifact(store, values.task) : undefined;
		if (task === undefined) throw new Error("--task names a record: it needs --store");
		if (existsSync(join(dir, "admission.json"))) throw new Error(`${join(dir, "admission.json")} already exists: a run never overwrites another's`);
		mkdirSync(dir, { recursive: true });
		const ran = runJob(python, ["-m", JOB, "--judge", "--task", join(from, "task.json"), "--store", join(from, "files"), "--expert", resolve(values.expert),
			"--out", dir, "--episodes", String(episodes), "--seed", String(seed), ...rates], dir, env, timeout); // biome-ignore format: one line
		if (ran.late) throw new Error(`the expert was not judged in ${timeout} s`);
		if (ran.status !== 0) throw new Error(jobReason(ran.stderr, "scenes.task_gen"));
		const read = readEnvAdmission(dir);
		if (read.task !== before.task) throw new Error(`${dir} is the account of another task than ${from}`);
		console.error(envLine(read.admission));
		if (read.admission.proven && task) console.error(`stored ${writeArtifact(store, judgedExpert(dir, read, task)).record.id} in ${store}`);
		console.log(values.text ? envLine(read.admission) : JSON.stringify(read.admission, null, 2));
		process.exit(read.admission.proven ? 0 : 1);
	}

	if (existsSync(join(dir, "gen.json"))) throw new Error(`${join(dir, "gen.json")} already exists: a run never overwrites another's`);
	const replies = values.proposals === undefined ? null : resolve(values.proposals);
	if (replies !== null && !(existsSync(replies) && statSync(replies).isDirectory())) throw new Error(`--proposals ${values.proposals} is not a directory`);
	const parents = [];
	let scene = null;
	if (values.scene !== undefined) {
		if (kindOfId(values.scene) === "scene" && !existsSync(values.scene)) {
			if (!store) throw new Error("--scene names a record: it needs --store");
			const spec = readArtifact(store, values.scene).body.spec;
			parents.push(values.scene);
			scene = `${JSON.stringify(spec, null, 2)}\n`;
		} else if (existsSync(values.scene) && statSync(values.scene).isFile()) scene = readFileSync(values.scene);
		else throw new Error(`--scene ${values.scene} is neither a file nor the id of a scene record`);
	}
	mkdirSync(dir, { recursive: true });
	let described = null;
	if (scene !== null) {
		writeFileSync(join(dir, "scene.json"), scene);
		const ran = runJob(python, ["-m", JOB, "--describe", "--scene", join(dir, "scene.json"), ...(values.agent ? ["--agent", values.agent] : []), ...fromStore], dir, env, timeout);
		if (ran.late) throw new Error(`--scene ${values.scene} was not made in ${timeout} s`);
		if (ran.status !== 0) throw new Error(`--scene ${values.scene}: ${jobReason(ran.stderr, "scenes.task_gen")}`);
		described = JSON.parse(ran.stdout);
	}

	const gen = {
		idea: values.idea?.trim() || null,
		scene: values.scene ?? null,
		proposer: replies === null ? { kind: "model", model: values.model } : { kind: "files", dir: replies },
		samples: [],
	};
	const save = () => writeFileSync(join(dir, "gen.json"), `${JSON.stringify(gen, null, 2)}\n`);
	/** The tasks there are, by what they ask of which scene; what a proposer is told of them. */
	const same = new Map();
	const known = [];
	const kept = store && existsSync(join(store, "task")) ? readdirSync(join(store, "task")).filter((f) => f.endsWith(".json")).sort() : [];
	for (const f of kept) {
		const { id, body } = readArtifact(store, f.slice(0, -".json".length));
		if (body.env !== TASK_ENV_ID || typeof body.task !== "string") continue;
		same.set(sameTask(body.task), id);
	}
	const rejected = [];
	const trainer = fileURLToPath(new URL("./rl-train.mjs", import.meta.url));

	const answer = (prompt, k, n) => {
		const tail = n ? `-${n}` : "";
		if (replies !== null) {
			const file = join(replies, `${k}${tail}.md`);
			return existsSync(file) ? readFileSync(file, "utf8") : null;
		}
		const here = join(dir, String(k));
		mkdirSync(here, { recursive: true });
		writeFileSync(join(here, `prompt${tail}.md`), `${prompt}\n`);
		const reply = askPi({ pi, model: values.model, system: SYSTEM_PROMPT, prompt, thinking: values.thinking, who: "the proposer" });
		writeFileSync(join(here, `reply${tail}.md`), reply);
		return reply;
	};

	const judge = (reply, k, n) => {
		const [here, tail] = [join(dir, String(k)), n ? `-${n}` : ""];
		const out = { instruction: null, status: "refused", proven: false, error: null, admission: null, records: null, train: null, seen: null };
		const got = extractEnv(reply, scene !== null);
		if ("error" in got) return { ...out, error: got.error };
		out.instruction = got.instruction;
		if (values.agent && got.task.agent?.type !== undefined && got.task.agent.type !== values.agent)
			return { ...out, error: `the agent is the ${values.agent}, as --agent says` };
		if (values.agent) got.task.agent = { ...got.task.agent, type: values.agent };
		mkdirSync(here, { recursive: true });
		const [taskFile, to] = [join(here, `task${tail}.json`), join(here, `admission${tail}`)];
		writeFileSync(taskFile, values.agent ? `${JSON.stringify(got.task, null, 2)}\n` : got.text);
		const job = ["-m", JOB, "--task", taskFile, "--out", to, ...fromStore, ...(scene === null ? [] : ["--scene", join(dir, "scene.json")])];
		if (got.expert !== null) {
			writeFileSync(join(here, `act${tail}.py`), got.expert);
			job.push("--expert", join(here, `act${tail}.py`));
		}
		// A correction has seen episodes of the last admission, so it is judged on others.
		job.push("--episodes", String(episodes), "--seed", String(seed + n * episodes), ...settle, ...rates);
		const ran = runJob(python, job, here, env, timeout);
		if (ran.late) return { ...out, status: "failed", error: `it was not tried in ${timeout} s: use fewer shapes or a shorter horizon` };
		if (ran.status !== 0) {
			const error = jobReason(ran.stderr, "scenes.task_gen");
			// Any other failure is the host's and not the task's: no later one would run.
			if (ran.status === EXIT_REFUSED) return { ...out, error };
			throw new Error(ran.status === NOT_ISOLATED ? error : `the admission job exited ${ran.status ?? ran.signal}: ${error}`);
		}
		const read = readEnvAdmission(to);
		const a = read.admission;
		console.error(`sample ${k}${n ? `, correction ${n}` : ""}: ${envLine(a)}`);
		out.status = a.admitted ? "admitted" : "rejected";
		out.proven = a.proven;
		out.admission = { dir: join(String(k), `admission${tail}`), gates: a.gates, reasons: a.reasons, expert_rate: a.expert?.rate ?? null, random_rate: a.random?.rate ?? null }; // biome-ignore format: one object
		if (!a.admitted) return { ...out, seen: envEvidence(a) };
		const key = sameTask(read.task);
		if (same.has(key)) return { ...out, status: "refused", proven: false, error: `it is the same task as ${same.get(key)}` };
		same.set(key, `sample ${k}`);
		if (store) {
			const recs = envRecords(to, read, { proposer: gen.proposer.kind === "model" ? gen.proposer : { kind: "files" }, ...(gen.idea ? { idea: gen.idea } : {}) }, parents);
			for (const r of [recs.checker, recs.expert, recs.task]) if (r) writeArtifact(store, r);
			out.records = { task: recs.task.id, checker: recs.checker.id, expert: recs.expert?.id ?? null };
			console.error(`stored ${recs.task.id} in ${store}`);
		}
		const named = values.python?.trim();
		out.train = shellLine(["node", trainer, join(here, "train"), "--env", TASK_ENV_ID, "--import", TASK_ENV_MODULE,
			"--kwargs", JSON.stringify({ task: join(to, "task.json") }), ...(named ? ["--python", named] : [])]); // biome-ignore format: one line
		console.error(`train on it: ${out.train}`);
		return out;
	};

	// Of the store, a proposer is told what there is for the scene it was given.
	if (scene !== null)
		for (const f of kept) {
			const { body, parents: of } = readArtifact(store, f.slice(0, -".json".length));
			if (body.env === TASK_ENV_ID && (of.some((p) => parents.includes(p)) || sameScene(body.scene, scene))) known.push(body.instruction);
		}
	for (let k = 0; k < samples; k++) {
		const prompt = envPrompt(gen.idea, described, known, rejected);
		let reply = answer(prompt, k, 0);
		if (reply === null) break;
		let got = judge(reply, k, 0);
		const corrected = []; // why each reply before the last one did not stand
		for (;;) {
			const why = got.error ?? got.admission?.reasons.join("; ");
			if (got.error) console.error(`sample ${k}${corrected.length ? `, correction ${corrected.length}` : ""}: ${got.status}: ${got.error}`);
			if (got.status === "admitted" || corrected.length >= corrections) break;
			const next = answer(envCorrection(prompt, reply, why, got.seen), k, corrected.length + 1);
			if (next === null) break;
			corrected.push(why);
			reply = next;
			got = judge(reply, k, corrected.length);
		}
		const { seen: _, ...last } = got;
		if (got.status === "admitted") known.push(got.instruction);
		else if (got.instruction !== null) rejected.push({ instruction: got.instruction, reason: got.error ?? got.admission.reasons.join("; ") });
		gen.samples.push({ index: k, ...last, corrected });
		save();
	}
	save();
	console.log(
		values.text
			? gen.samples.map((s) => `${s.index} ${s.status}${s.status === "admitted" && !s.proven ? ", not proven" : ""}${s.instruction ? `: ${s.instruction}` : ""}${s.error ? ` (${s.error})` : ""}`).join("\n")
			: JSON.stringify(gen, null, 2),
	); // biome-ignore format: one line
	if (!gen.samples.some((s) => s.status === "admitted")) process.exit(1);
} catch (e) {
	console.error(`gen-env: ${e instanceof Error ? e.message : e}`);
	process.exit(1);
}

/** Whether two texts are the same scene, however they are written. */
function sameScene(a, b) {
	try {
		return sameTask(`{"scene":${a}}`) === sameTask(`{"scene":${b}}`);
	} catch {
		return false;
	}
}
