#!/usr/bin/env node
/**
 * reconstruct.mjs <dir> (--views <views.npz> | --scene <scene.xml> | --env <gymnasium id> [--import <module>]...
 *                       [--kwargs <json object>] [--seed <n>])
 *                 [--view-count 3] [--distance <m>] [--elevation 40] [--fovy 45] | [--camera <a camera of the model>]...
 *                 [--size 320x240] [--objects a,b] [--noise <sd at 1 m> [--noise-seed <n>]]
 *                 [--name <name>] [--fixed a,b] [--density <kg/m3>] [--friction <x>] [--mass <object>=<kg>]...
 *                 [--largest 0.5] [--settle <s>] [--penetration <m>] [--parent <scene record>] [--keep-partial]
 *                 [--python <exe>] [--store <dir>] [--text]
 *
 * `infra/real2sim` (src/infra/real2sim.ts): posed depth views of things on a table or a floor become a scene of
 * primitive bodies. The views are a file (--views: services/pi_embodied_services/scenes/views.py states the format, and
 * `python -m pi_embodied_services.scenes.views` makes one from a camera's own files), or are taken here, with no
 * rendering, of a compiled scene (--scene) or of a gymnasium environment on MuJoCo (--env): the second and third lines
 * above are the capture's (`scenes/capture.py`, whose --views <n> is --view-count here). The reconstruction job
 * (`scenes/reconstruct.py`) fits one upright primitive to each thing and accounts for what the views do not say; its
 * spec then goes to the scene job of gen-scene.mjs, which alone decides whether the scene loads and stands (--settle,
 * --penetration). No model is asked for anything. The interpreter is --python, else $PI_EMBODIED_RL_PYTHON, else
 * python3; it needs numpy and mujoco, and gymnasium for --env.
 *
 * The status is `passed` when the scene passed its audit and every body explains its pixels well, `partial` when it
 * passed but a body explains them poorly or a thing the views name has no body, `failed` when the audit failed it, and
 * `refused` when the views are no views or show nothing to reconstruct. A scene that passed is kept, and with
 * --keep-partial a partial one too: the command that trains a policy on it goes to stderr, and with a record store
 * (--store, else $PI_EMBODIED_DIRS_RECORDS) it is stored as a `scene` record that says what it was made from. --parent
 * names the record of the scene the views were taken of; it is refused when the capture was of another.
 *
 * <dir> must not hold a real2sim.json yet. It gets `views.npz` (when captured here), `spec.json` and
 * `reconstruction.json` (the reconstruction's), the scene job's directory `scene/`, and real2sim.json, which is printed
 * at the end (--text: the scene and a line per body). The jobs run with <dir> as their working directory, so MuJoCo's
 * MUJOCO_LOG.TXT is not written where this was started; the capture of an environment alone runs there, as every job
 * that makes one does, since its files and modules are looked for there. A run that stopped after its capture is taken
 * up with --views <dir>/views.npz. Exit 1 on a usage error, a job that does not answer, or no scene that was kept.
 */
import { spawnSync } from "node:child_process";
import { existsSync, mkdirSync, writeFileSync } from "node:fs";
import { join, resolve } from "node:path";
import { fileURLToPath } from "node:url";
import { parseArgs } from "node:util";
import { parseKwargs } from "../infra/env-kwargs.ts";
import { auditLine, EXIT_REFUSED, jobReason, readScene, sceneRecord, settleArgs, shellLine, trainArgs } from "../infra/gen-scene.ts"; // biome-ignore format: one line
import { capturedFrom, readReconstruction, shortfalls, viewsOf, viewsText } from "../infra/real2sim.ts";
import { readArtifact, writeArtifact } from "../infra/records.ts";
import { jobAt, jobPython } from "../infra/rl-train.ts";

const USAGE = "usage: reconstruct.mjs <dir> (--views <views.npz> | --scene <scene.xml> | --env <gymnasium id>) ...";
const MANY = ["import", "camera", "mass"];
/** The words of each job, by the job's own names but for --view-count. */
const ENV = ["import", "kwargs", "seed"];
const CAPTURE = ["view-count", "distance", "elevation", "fovy", "camera", "size", "objects", "noise", "noise-seed"];
const FIT = ["name", "fixed", "density", "friction", "mass", "largest"];

try {
	const { values, positionals } = parseArgs({
		allowPositionals: true,
		options: {
			...Object.fromEntries(
				["views", "scene", "env", ...ENV, ...CAPTURE, ...FIT, "settle", "penetration", "parent", "python", "store"].map(
					(o) => [o, { type: "string", multiple: MANY.includes(o) }],
				),
			),
			"keep-partial": { type: "boolean" },
			text: { type: "boolean" },
		},
	});
	if (positionals.length !== 1) throw new Error(USAGE);
	if (["views", "scene", "env"].filter((o) => values[o] !== undefined).length !== 1)
		throw new Error("name what the views are, or are of: --views <file>, --scene <scene.xml> or --env <gymnasium id>");
	for (const o of ENV) if (values[o] !== undefined && values.env === undefined) throw new Error(`--${o} is an environment's: it needs --env`); // biome-ignore format: one line
	for (const o of CAPTURE)
		if (values[o] !== undefined && values.views !== undefined)
			throw new Error(`--${o} is the capture's: it needs --scene or --env`);
	parseKwargs(values.kwargs);
	const audit = settleArgs(values);
	const store = values.store?.trim() || process.env.PI_EMBODIED_DIRS_RECORDS?.trim();
	const parent = values.parent?.trim();
	let parentXml;
	if (parent) {
		if (!store) throw new Error("--parent is a record: it needs --store");
		const record = readArtifact(store, parent);
		if (record.kind !== "scene") throw new Error(`--parent ${parent} is no scene`);
		parentXml = record.body.xml_sha256;
	}
	const dir = resolve(positionals[0]);
	if (existsSync(join(dir, "real2sim.json"))) throw new Error(`${join(dir, "real2sim.json")} already exists: a run never overwrites another's`); // biome-ignore format: one line
	const views = values.views === undefined ? join(dir, "views.npz") : resolve(values.views);
	const { python, env } = jobAt(jobPython(values.python));
	const job = (name, args, cwd = dir) => {
		const ran = spawnSync(python, ["-m", `pi_embodied_services.${name}`, ...args], { cwd, env, encoding: "utf8", maxBuffer: 16 << 20 }); // biome-ignore format: one line
		if (ran.error) throw new Error(`${python}: ${ran.error.message}`);
		if (ran.status !== 0 && ran.status !== EXIT_REFUSED)
			throw new Error(`the ${name} job exited ${ran.status ?? ran.signal}: ${jobReason(ran.stderr, name)}`);
		return ran.status === 0 ? undefined : jobReason(ran.stderr, name);
	};
	/** The words of a job as this line gave them; one word each, since a value may begin with a dash. */
	const words = (names) =>
		names.flatMap((o) => [values[o] ?? []].flat().map((v) => `--${o === "view-count" ? "views" : o}=${v}`));

	mkdirSync(dir, { recursive: true });
	if (values.views === undefined) {
		const of = values.scene === undefined ? [`--env=${values.env}`, ...words(ENV)] : ["--scene", resolve(values.scene)];
		job("scenes.capture", ["--out", views, ...of, ...words(CAPTURE)], values.env === undefined ? dir : process.cwd());
	}
	const out = join(dir, "scene");
	let made;
	let error = job("scenes.reconstruct", ["--views", views, "--out", dir, ...words(FIT)]);
	if (!error) {
		made = readReconstruction(dir);
		if (parent && !capturedFrom(made).includes(parentXml))
			throw new Error(`--parent ${parent} is not the scene the views were taken of (its model's SHA-256 is another)`);
		error = job("scenes.gen", ["--spec", join(dir, made.spec.file), "--out", out, ...audit]);
	}
	const result = { status: "refused", error: error ?? null, reasons: [], views_file: views, views: null, scene: null, record: null, train: null }; // biome-ignore format: one line
	if (!error) {
		const read = readScene(out);
		const a = read.account;
		// The account is of the spec the reconstruction accounts for, or it is no account of this scene.
		if (a.spec.sha256 !== made.spec.sha256)
			throw new Error(`${join(out, "scene.json")} is the account of another spec than ${join(dir, made.spec.file)}`);
		result.reasons = a.passed ? shortfalls(made) : a.audit.reasons;
		result.status = !a.passed ? "failed" : result.reasons.length ? "partial" : "passed";
		result.views = viewsOf(made, a);
		result.scene = { dir: "scene", name: a.name, bodies: a.bodies, spec_sha256: a.spec.sha256, xml: a.xml.file, xml_sha256: a.xml.sha256, mujoco: a.mujoco, at_rest: a.audit.at_rest ?? null }; // biome-ignore format: one line
		console.error(`the audit: ${auditLine(a)}`);
		if (result.status === "passed" || (result.status === "partial" && values["keep-partial"])) {
			if (store) {
				const { options, constants } = made;
				const stored = writeArtifact(store, sceneRecord(out, read, { options, constants }, parent ? [parent] : [], result.views)); // biome-ignore format: one line
				result.record = stored.record.id;
				console.error(`${stored.existed ? "already stored" : "stored"} ${stored.record.id} in ${store}`);
			}
			const trainer = fileURLToPath(new URL("./rl-train.mjs", import.meta.url));
			// Only an interpreter named on this line goes into the command: any other is what rl-train.mjs finds by itself.
			const named = values.python?.trim() || undefined;
			result.train = shellLine(["node", trainer, ...trainArgs(join(dir, "train"), join(out, a.xml.file), named)]);
			console.error(`train on it: ${result.train}`);
		}
	}
	writeFileSync(join(dir, "real2sim.json"), `${JSON.stringify(result, null, 2)}\n`);
	const why = [result.error, ...result.reasons].filter(Boolean);
	console.log(
		values.text
			? [`${result.status}${result.scene ? `: ${result.scene.name}` : ""}${why.length ? ` (${why.join("; ")})` : ""}`, ...(result.views ? [viewsText(result.views)] : [])].join("\n") // biome-ignore format: one line
			: JSON.stringify(result, null, 2),
	);
	if (result.train === null) process.exit(1);
} catch (e) {
	console.error(`reconstruct: ${e instanceof Error ? e.message : e}`);
	process.exit(1);
}
