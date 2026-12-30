#!/usr/bin/env node
/**
 * gen-scene.mjs <dir> (--model <provider/id> --task <text> [--samples 1] | --proposals <dir> [--task <text>]
 *                      | --variants <template.json> [--count 1] [--seed 0] [--task <text>])
 *               [--settle <s>] [--penetration <m>] [--timeout <s>] [--python <exe>] [--pi <exe>] [--thinking <level>]
 *               [--store <dir>] [--assets <dir>] [--text]
 *
 * `infra/gen_scene` (src/infra/gen-scene.ts): a proposer writes scenes as JSON specs of primitive bodies (the format:
 * services/pi_embodied_services/scenes/spec.py), and the scene job (`python -m pi_embodied_services.scenes.gen`)
 * validates each, compiles it to MJCF and audits it in MuJoCo: it must load, start with no two bodies in each other by
 * more than --penetration (0.001 m) and keep every body in the world for --settle (2) seconds (0.002 to 60: at least
 * one step of the simulation). The proposer is a planner model (--model, asked --samples times for a scene for --task through
 * pi in print mode without tools, extensions, skills or context files: --pi, else $PI_EMBODIED_PI, else pi), or a
 * folder of spec files (--proposals: every `*.json` in it, in name order), or one spec of version 2 with a `variants`
 * block (--variants), of which --count scenes are drawn by --seed (`python -m pi_embodied_services.scenes.variants`). The
 * interpreter is --python, else $PI_EMBODIED_RL_PYTHON, else python3; it needs numpy and mujoco.
 *
 * The scenes drawn from a template are proposals like any other: each is a whole spec with a hash of its own, and is
 * audited and stored by itself. Its record's params name the template's hash, the seed, its number and what was drawn.
 *
 * A spec's `assets` places articulated objects (`infra/gen_asset`): each entry holds the object's `spec`, or names it
 * by the `record` a store keeps it under (gen-asset.mjs --store prints the id; needs --store) or, in a folder's spec or
 * a template, by a `file` below the folder it is in. A named one is put into the spec whole before the job sees it, so `proposal.json` and the
 * record need nothing else; the record of a scene names the asset records it was given as its parents.
 *
 * --assets is the store of mesh files and asset records a spec of version 2 names by SHA-256; `python -m
 * pi_embodied_services.scenes.asset_import` fills it from a URDF or an MJCF. It is not the record store, and only read here.
 *
 * A proposer's text reaches MuJoCo only as a validated spec through the compiler. A spec that is refused (here, by
 * the checks that need no interpreter, or by the job's validation) or whose scene fails the audit is in the account
 * with the reason and is never stored. Of a scene that fails for its overlaps the account has `fixes`, a sentence for
 * each on how the two could be parted: nothing here carries one out. The job has --timeout seconds (300) for a scene and ends itself after them: most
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
import { createHash } from "node:crypto";
import { existsSync, mkdirSync, readdirSync, readFileSync, statSync, writeFileSync } from "node:fs";
import { basename, dirname, join, resolve } from "node:path";
import { fileURLToPath } from "node:url";
import { parseArgs } from "node:util";
import { askPi } from "../infra/ask-pi.ts";
import {
	auditLine,
	EXIT_REFUSED,
	extractSpec,
	inlineAssets,
	jobReason,
	jobSeconds,
	MAX_SEED,
	MAX_VARIANTS,
	readScene,
	readVariants,
	runJob,
	SPEC_BYTES,
	SYSTEM_PROMPT,
	sceneRecord,
	scenePrompt,
	settleArgs,
	shellLine,
	specError,
	trainArgs,
} from "../infra/gen-scene.ts";
import { readArtifact, writeArtifact } from "../infra/records.ts";
import { jobAt, jobPython } from "../infra/rl-train.ts";

const USAGE = "usage: gen-scene.mjs <dir> (--model <provider/id> --task <text> [--samples 1] | --proposals <dir> | --variants <template.json>) ...";

try {
	const { values, positionals } = parseArgs({
		allowPositionals: true,
		options: {
			task: { type: "string" },
			model: { type: "string" },
			proposals: { type: "string" },
			samples: { type: "string" },
			variants: { type: "string" },
			count: { type: "string" },
			seed: { type: "string" },
			settle: { type: "string" },
			penetration: { type: "string" },
			timeout: { type: "string" },
			python: { type: "string" },
			pi: { type: "string" },
			thinking: { type: "string" },
			store: { type: "string" },
			assets: { type: "string" },
			text: { type: "boolean" },
		},
	});
	if (positionals.length !== 1) throw new Error(USAGE);
	if (["model", "proposals", "variants"].filter((o) => values[o] !== undefined).length !== 1)
		throw new Error("name one proposer: --model <provider/id>, --proposals <dir> or --variants <template.json>");
	for (const o of ["count", "seed"])
		if (values[o] !== undefined && values.variants === undefined) throw new Error(`--${o} is the template's: it needs --variants`);
	for (const o of ["thinking", "samples"])
		if (values[o] !== undefined && values.model === undefined) throw new Error(`--${o} is the model's: it needs --model`);
	const task = values.task?.trim() || null;
	if (values.model !== undefined && !task) throw new Error("--model needs --task <text>: what the scene is for");
	if (values.samples !== undefined && (!/^\d+$/.test(values.samples) || Number(values.samples) < 1))
		throw new Error(`--samples must be a whole number >= 1, not ${values.samples}`);
	const whole = (name, given, least, most) => {
		if (/^\d+$/.test(given) && Number(given) >= least && Number(given) <= most) return Number(given);
		throw new Error(`--${name} must be a whole number from ${least} to ${most}, not ${given}`);
	};
	const wanted = { count: whole("count", values.count ?? "1", 1, MAX_VARIANTS), seed: whole("seed", values.seed ?? "0", 0, MAX_SEED) };
	// Checked before a directory is made or a proposer asked.
	const audit = settleArgs(values);
	const assets = values.assets === undefined ? undefined : resolve(values.assets);
	if (assets !== undefined && !(existsSync(assets) && statSync(assets).isDirectory()))
		throw new Error(`--assets ${values.assets} is not a directory`);
	const timeout = jobSeconds(values.timeout);
	const dir = resolve(positionals[0]);
	if (existsSync(join(dir, "gen.json"))) throw new Error(`${join(dir, "gen.json")} already exists: a run never overwrites another's`);
	let files = null;
	let from = null;
	let template = null;
	if (values.proposals !== undefined) {
		from = resolve(values.proposals);
		if (!existsSync(from) || !statSync(from).isDirectory()) throw new Error(`--proposals ${values.proposals} is not a directory`);
		files = readdirSync(from).filter((f) => f.endsWith(".json") && statSync(join(from, f)).isFile()).sort(); // biome-ignore format: one chain
		if (!files.length) throw new Error(`--proposals ${values.proposals} holds no .json spec file`);
	}
	if (values.variants !== undefined) {
		const file = resolve(values.variants);
		if (!existsSync(file) || !statSync(file).isFile()) throw new Error(`--variants ${values.variants} is not a file`);
		from = dirname(file);
		const size = statSync(file).size;
		const wrong = size > SPEC_BYTES ? `the spec is ${size} bytes; at most ${SPEC_BYTES} are taken` : specError(readFileSync(file), true);
		if (wrong) throw new Error(`--variants ${values.variants}: ${wrong}`);
		template = { file: basename(file), text: readFileSync(file), placed: [] };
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

	/** What the spec names of its assets put in whole; a spec that names none stays the bytes it was. */
	const complete = (text) =>
		inlineAssets(text, {
			...(from ? { file: (p) => readFileSync(join(from, p)) } : {}),
			...(store ? { record: (id) => readArtifact(store, id) } : {}),
		});

	mkdirSync(dir, { recursive: true });
	let drawn = null;
	if (template) {
		// Put in once, before the scenes are drawn: each is then whole by itself.
		const got = complete(template.text);
		const wrong = "error" in got ? got.error : specError(got.text, true);
		if (wrong) throw new Error(`--variants ${values.variants}: ${wrong}`);
		template.text = Buffer.from(got.text);
		template.placed = got.placed;
		template.sha256 = sha256(template.text);
		writeFileSync(join(dir, "template.json"), template.text);
		const out = join(dir, "variants");
		const job = ["-m", "pi_embodied_services.scenes.variants", "--spec", join(dir, "template.json"), "--out", out, "--count", String(wanted.count), "--seed", String(wanted.seed), ...(assets ? ["--store", assets] : [])];
		const ran = runJob(python, job, dir, env, timeout);
		if (ran.late) throw new Error(`--variants ${values.variants}: ${wanted.count} scenes were not drawn in ${timeout} s`);
		if (ran.status !== 0) throw new Error(`--variants ${values.variants}: ${jobReason(ran.stderr, "scenes.variants")}`);
		drawn = readVariants(out, { template: template.sha256, ...wanted });
	}
	const gen = {
		task,
		proposer: values.model
			? { kind: "model", model: values.model }
			: template
				? { kind: "variants", file: resolve(values.variants), template_sha256: template.sha256, seed: wanted.seed }
				: { kind: "files", dir: from },
		samples: [],
	};
	const save = () => writeFileSync(join(dir, "gen.json"), `${JSON.stringify(gen, null, 2)}\n`);
	const kept = [];
	const count = drawn?.length ?? files?.length ?? Number(values.samples ?? 1);
	for (let k = 0; k < count; k++) {
		const here = join(dir, String(k));
		mkdirSync(here, { recursive: true });
		const sample = { index: k, source: drawn ? drawn[k].file : files ? files[k] : null, name: null, status: "refused", error: null, reasons: [], scene: null, record: null, train: null }; // biome-ignore format: one object
		let proposal;
		if (drawn) {
			const { spec, file, ...variant } = drawn[k];
			proposal = spec;
			sample.variant = variant;
			if (template.placed.length) sample.assets = template.placed;
		} else if (files) {
			const file = join(from, files[k]);
			// A file past the limit is not read: its size is the refusal.
			const size = statSync(file).size;
			if (size > SPEC_BYTES) sample.error = `the spec is ${size} bytes; at most ${SPEC_BYTES} are taken`;
			else proposal = readFileSync(file);
		} else {
			const prompt = scenePrompt(task, kept);
			writeFileSync(join(here, "prompt.md"), `${prompt}\n`);
			const answer = askPi({ pi, model: values.model, system: SYSTEM_PROMPT, prompt, thinking: values.thinking, who: "the proposer" });
			writeFileSync(join(here, "reply.md"), answer);
			const got = extractSpec(answer);
			if ("error" in got) sample.error = got.error;
			else proposal = Buffer.from(got.text);
		}
		if (proposal !== undefined) sample.error = specError(proposal) ?? null;
		if (proposal !== undefined && sample.error === null) {
			const got = complete(proposal);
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
			const job = ["-m", "pi_embodied_services.scenes.gen", "--spec", join(here, "proposal.json"), "--out", out, ...audit, ...(assets ? ["--store", assets] : [])];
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
				if (a.audit.start?.fixes?.length) {
					sample.fixes = a.audit.start.fixes.map((f) => f.text);
					for (const f of sample.fixes) console.error(`  ${f}`);
				}
				if (a.passed) {
					kept.push(`${a.name} (${a.bodies} ${a.bodies === 1 ? "body" : "bodies"})`);
					if (store) {
						const proposer = values.model
							? { kind: "model", model: values.model }
							: template
								? { kind: "variants", file: template.file, template_sha256: template.sha256, seed: wanted.seed, ...sample.variant }
								: { kind: "files", file: files[k] };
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
