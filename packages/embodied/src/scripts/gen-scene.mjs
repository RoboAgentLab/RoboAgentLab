#!/usr/bin/env node
/**
 * gen-scene.mjs <dir> (--model <provider/id> --task <text> [--samples 1] | --proposals <dir> [--task <text>])
 *               [--settle <s>] [--penetration <m>] [--timeout <s>] [--python <exe>] [--pi <exe>] [--thinking <level>]
 *               [--store <dir>] [--text]
 *
 * `infra/gen_scene` (src/infra/gen-scene.ts): a proposer writes scenes as JSON specs of primitive bodies (the format:
 * services/pi_embodied_services/scenes/spec.py), and the scene job (`python -m pi_embodied_services.scenes.gen`)
 * validates each, compiles it to MJCF and audits it in MuJoCo: it must load, start with no two bodies in each other by
 * more than --penetration (0.001 m) and keep every body in the world for --settle (2) seconds (0.002 to 60: at least
 * one step of the simulation). The proposer is a planner model (--model, asked --samples times for a scene for --task through
 * pi in print mode without tools, extensions, skills or context files: --pi, else $PI_EMBODIED_PI, else pi), or a
 * folder of spec files (--proposals: every `*.json` in it, in name order). The interpreter is --python, else
 * $PI_EMBODIED_RL_PYTHON, else python3; it needs numpy and mujoco.
 *
 * A spec's `assets` places articulated objects (`infra/gen_asset`): each entry holds the object's `spec`, or names it
 * by the `record` a store keeps it under (gen-asset.mjs --store prints the id; needs --store) or, in a folder's spec, by
 * a `file` below the folder. A named one is put into the spec whole before the job sees it, so `proposal.json` and the
 * record need nothing else; the record of a scene names the asset records it was given as its parents.
 *
 * A proposer's text reaches MuJoCo only as a validated spec through the compiler. A spec that is refused (here, by
 * the checks that need no interpreter, or by the job's validation) or whose scene fails the audit is in the account
 * with the reason and is never stored. The job has --timeout seconds (300) for a scene and ends itself after them: most
 * take a second or two, and many shapes deep in each other can take the simulator many minutes. A scene whose job does
 * not finish is refused.
 *
 * <dir> must not hold a gen.json yet; per proposal it gets `<k>/` with `prompt.md` and `reply.md` (a model's),
 * `proposal.json` (the spec handed to the job) and the job's directory `<k>/scene/` (`scene.json`, `spec.json`, and
 * `scene.xml` or, failed, `rejected.xml`). The job runs with `<k>/` as its working directory, so MuJoCo's
 * MUJOCO_LOG.TXT of an audit that went unstable is beside the proposal and nothing is written where this was started.
 * gen.json is printed at the end (--text: one line per proposal). For each
 * scene that passed, the command that trains a policy on it (rl-train.mjs on PiScene-v0, with --python when this
 * line named one) goes to stderr and into gen.json. With a record store (--store, else $PI_EMBODIED_DIRS_RECORDS)
 * each is stored as a `scene` record. Exit 1 on a usage error, a proposer or a job that does not answer, or no scene
 * that passed.
 */
import { spawnSync } from "node:child_process";
import { createHash } from "node:crypto";
import { existsSync, mkdirSync, readdirSync, readFileSync, statSync, writeFileSync } from "node:fs";
import { join, resolve } from "node:path";
import { fileURLToPath } from "node:url";
import { parseArgs } from "node:util";
import {
	auditLine,
	EXIT_REFUSED,
	extractSpec,
	inlineAssets,
	jobReason,
	jobSeconds,
	MAX_SETTLE_S,
	MIN_SETTLE_S,
	readScene,
	runJob,
	SPEC_BYTES,
	SYSTEM_PROMPT,
	sceneRecord,
	scenePrompt,
	shellLine,
	specError,
	trainArgs,
} from "../infra/gen-scene.ts";
import { readArtifact, writeArtifact } from "../infra/records.ts";
import { jobAt, jobPython } from "../infra/rl-train.ts";

const USAGE = "usage: gen-scene.mjs <dir> (--model <provider/id> --task <text> [--samples 1] | --proposals <dir>) ...";
const PROPOSE_MS = 10 * 60_000;
const within = (name, v, min, max) => {
	if (v === undefined) return;
	if (!/^(\d+(\.\d*)?|\.\d+)(e-?\d+)?$/i.test(v) || !(Number(v) >= min && Number(v) <= max))
		throw new Error(`--${name} must be a number in [${min}, ${max}], not ${v}`);
};

try {
	const { values, positionals } = parseArgs({
		allowPositionals: true,
		options: {
			task: { type: "string" },
			model: { type: "string" },
			proposals: { type: "string" },
			samples: { type: "string" },
			settle: { type: "string" },
			penetration: { type: "string" },
			timeout: { type: "string" },
			python: { type: "string" },
			pi: { type: "string" },
			thinking: { type: "string" },
			store: { type: "string" },
			text: { type: "boolean" },
		},
	});
	if (positionals.length !== 1) throw new Error(USAGE);
	if ((values.model === undefined) === (values.proposals === undefined))
		throw new Error("name one proposer: --model <provider/id> or --proposals <dir>");
	for (const o of ["thinking", "samples"])
		if (values[o] !== undefined && values.model === undefined) throw new Error(`--${o} is the model's: it needs --model`);
	const task = values.task?.trim() || null;
	if (values.model !== undefined && !task) throw new Error("--model needs --task <text>: what the scene is for");
	if (values.samples !== undefined && (!/^\d+$/.test(values.samples) || Number(values.samples) < 1))
		throw new Error(`--samples must be a whole number >= 1, not ${values.samples}`);
	// The audit's own bounds, refused here before a directory is made or a proposer asked: a settling time under one
	// timestep would step nothing, and an audit that stepped nothing says nothing about the scene.
	within("settle", values.settle, MIN_SETTLE_S, MAX_SETTLE_S);
	within("penetration", values.penetration, 0, 1);
	const timeout = jobSeconds(values.timeout);
	const dir = resolve(positionals[0]);
	if (existsSync(join(dir, "gen.json"))) throw new Error(`${join(dir, "gen.json")} already exists: a run never overwrites another's`);
	let files = null;
	if (values.proposals !== undefined) {
		const from = resolve(values.proposals);
		if (!existsSync(from) || !statSync(from).isDirectory()) throw new Error(`--proposals ${values.proposals} is not a directory`);
		files = readdirSync(from).filter((f) => f.endsWith(".json") && statSync(join(from, f)).isFile()).sort(); // biome-ignore format: one chain
		if (!files.length) throw new Error(`--proposals ${values.proposals} holds no .json spec file`);
	}
	// The scene job runs in its proposal's directory, so the interpreter and its import path may not be relative to this one.
	const { python, env } = jobAt(jobPython(values.python));
	// Only an interpreter named on this line goes into the training command; one from the environment or the default
	// is what rl-train.mjs resolves by itself.
	const named = values.python?.trim() || undefined;
	const pi = values.pi?.trim() || process.env.PI_EMBODIED_PI?.trim() || "pi";
	const store = values.store?.trim() || process.env.PI_EMBODIED_DIRS_RECORDS?.trim();
	const trainer = fileURLToPath(new URL("./rl-train.mjs", import.meta.url));
	const sha256 = (b) => createHash("sha256").update(b).digest("hex");

	mkdirSync(dir, { recursive: true });
	const gen = {
		task,
		proposer: values.model ? { kind: "model", model: values.model } : { kind: "files", dir: resolve(values.proposals) },
		samples: [],
	};
	const save = () => writeFileSync(join(dir, "gen.json"), `${JSON.stringify(gen, null, 2)}\n`);
	const kept = [];
	const count = files ? files.length : Number(values.samples ?? 1);
	for (let k = 0; k < count; k++) {
		const here = join(dir, String(k));
		mkdirSync(here, { recursive: true });
		const sample = { index: k, source: files ? files[k] : null, name: null, status: "refused", error: null, reasons: [], scene: null, record: null, train: null }; // biome-ignore format: one object
		let proposal;
		if (files) {
			const file = join(resolve(values.proposals), files[k]);
			// A file past the limit is not read: its size is the refusal.
			const size = statSync(file).size;
			if (size > SPEC_BYTES) sample.error = `the spec is ${size} bytes; at most ${SPEC_BYTES} are taken`;
			else proposal = readFileSync(file);
		} else {
			const prompt = scenePrompt(task, kept);
			writeFileSync(join(here, "prompt.md"), `${prompt}\n`);
			const args = ["-p", "--no-session", "--no-tools", "--no-extensions", "--no-skills", "--no-context-files",
				"--model", values.model, "--system-prompt", SYSTEM_PROMPT]; // biome-ignore format: one list
			if (values.thinking) args.push("--thinking", values.thinking);
			const asked = spawnSync(pi, [...args, prompt], { encoding: "utf8", timeout: PROPOSE_MS, maxBuffer: 16 << 20 });
			if (asked.error) throw new Error(`${pi}: ${asked.error.message}`);
			if (asked.status !== 0)
				throw new Error(`the proposer exited ${asked.status ?? asked.signal}: ${(asked.stderr || "").trim().slice(-400)}`);
			writeFileSync(join(here, "reply.md"), asked.stdout);
			const got = extractSpec(asked.stdout);
			if ("error" in got) sample.error = got.error;
			else proposal = Buffer.from(got.text);
		}
		if (proposal !== undefined) sample.error = specError(proposal) ?? null;
		if (proposal !== undefined && sample.error === null) {
			// What the spec names of its assets is put in whole; a spec that names none stays the bytes it was.
			const got = inlineAssets(proposal, {
				...(files ? { file: (p) => readFileSync(join(resolve(values.proposals), p)) } : {}),
				...(store ? { record: (id) => readArtifact(store, id) } : {}),
			});
			if ("error" in got) sample.error = got.error;
			else if (got.placed.length) {
				proposal = Buffer.from(got.text);
				sample.assets = got.placed;
				sample.error = specError(proposal) ?? null;
			}
		}
		if (proposal !== undefined && sample.error === null) {
			writeFileSync(join(here, "proposal.json"), proposal);
			const out = join(here, "scene");
			const job = ["-m", "pi_embodied_services.scenes.gen", "--spec", join(here, "proposal.json"), "--out", out];
			for (const o of ["settle", "penetration"]) if (values[o] !== undefined) job.push(`--${o}`, values[o]);
			// In the proposal's directory: the audit steps physics, and MuJoCo logs an unstable simulation into the working
			// directory (MUJOCO_LOG.TXT). That belongs with the scene it is of, not where this was started. The paths are absolute.
			const ran = runJob(python, job, here, env, timeout);
			if (ran.late) sample.error = `the audit did not finish in ${timeout} s: use fewer shapes, and leave a gap between them`;
			else if (ran.status === EXIT_REFUSED) sample.error = jobReason(ran.stderr);
			// Any other failure is the job's, not the spec's (no MuJoCo, a directory it cannot write): no later one would run.
			else if (ran.status !== 0) throw new Error(`the scene job exited ${ran.status ?? ran.signal}: ${jobReason(ran.stderr)}`);
			else {
				const read = readScene(out);
				// The account is of the bytes this run handed over, or it is no account of this proposal.
				if (read.account.spec.sha256 !== sha256(proposal))
					throw new Error(`${join(out, "scene.json")} is the account of another spec than ${join(here, "proposal.json")}`);
				const a = read.account;
				sample.name = a.name;
				sample.status = a.passed ? "passed" : "failed";
				sample.reasons = a.audit.reasons;
				sample.scene = { dir: join(String(k), "scene"), bodies: a.bodies, spec_sha256: a.spec.sha256, xml: a.xml.file, xml_sha256: a.xml.sha256, mujoco: a.mujoco, at_rest: a.audit.at_rest ?? null }; // biome-ignore format: one object
				console.error(`proposal ${k}: ${auditLine(a)}`);
				if (a.passed) {
					kept.push(`${a.name} (${a.bodies} ${a.bodies === 1 ? "body" : "bodies"})`);
					if (store) {
						const proposer = values.model ? { kind: "model", model: values.model } : { kind: "files", file: files[k] };
						const parents = (sample.assets ?? []).flatMap((p) => ("record" in p ? [p.record] : []));
						const stored = writeArtifact(store, sceneRecord(out, read, { proposer, ...(task ? { task } : {}) }, parents));
						sample.record = stored.record.id;
						console.error(`${stored.existed ? "already stored" : "stored"} ${stored.record.id} in ${store}`);
					}
					sample.train = shellLine(["node", trainer, ...trainArgs(join(here, "train"), join(out, a.xml.file), named)]);
					console.error(`train on it: ${sample.train}`);
				}
			}
		}
		if (sample.status === "refused") console.error(`proposal ${k}: refused: ${sample.error}`);
		gen.samples.push(sample);
		save();
	}
	save();
	console.log(
		values.text
			? gen.samples.map((s) => `${s.index} ${s.status}${s.name ? `: ${s.name}` : ""}${s.error ? ` (${s.error})` : ""}${s.reasons.length ? ` (${s.reasons.join("; ")})` : ""}`).join("\n") // biome-ignore format: one line
			: JSON.stringify(gen, null, 2),
	);
	if (!kept.length) process.exit(1);
} catch (e) {
	console.error(`gen-scene: ${e instanceof Error ? e.message : e}`);
	process.exit(1);
}
