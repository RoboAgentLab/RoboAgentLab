#!/usr/bin/env node
/**
 * params-match.mjs <result.json>: whether a recorded episode ran with the configuration the eval
 * script runs now (PARAMS.md 2.6). The robot records `params` (every experiment flag's effective
 * value) and `params_default` (its default) in its result (src/infra/params.ts); PI_ARGS_JSON is
 * the pi arguments the script passes (a JSON list). A flag given on the command line must have
 * run with that value, every other one with its default; `--tier` / `--preset` stand for the flags
 * they expand to (src/infra/tiers.ts), which must have run with the expanded values. A flag whose
 * default was flipped (params.ts INTRODUCED) is compared against the default of this run, not the
 * one the result recorded: the table's, or the planner provider's (PROVIDER_DEFAULTS for the provider
 * `--model provider/id` or `--provider` names). A flag the result does not record was added after it
 * ran: it ran with the default the flag was introduced with, compared like a recorded one; a flag
 * listed nowhere is skipped and named on stderr as unrecorded. Exit 0 = the same configuration (or a result written before
 * `params` existed: the script's own checks judge it), 2 = another one (the differing flags on
 * stderr). The cell's own flags (task, seed, ...) are the directory's, not compared. A flag that names a file, or a
 * harness folder (DIGESTS), is compared by its content too: the same path may hold another one since the result ran.
 */
import { createHash } from "node:crypto";
import { readFileSync } from "node:fs";
import { resolve } from "node:path";
import { readHarness } from "../infra/harness.ts";
import { readOperatorAnswers } from "../infra/operator-answers.ts";
import { argvFlags, CELL_FLAGS as CELL, DEPLOYMENT, INTRODUCED, PI_FLAGS as PI, providerDefault } from "../infra/params.ts";
import { choose } from "../infra/tiers.ts";
import { readVerifyChecks } from "../infra/verify-checks.ts";

const limitsFile = {
	what: "a file of sha256",
	of: (res) => res.limits?.sha256,
	read: (path) => createHash("sha256").update(readFileSync(path)).digest("hex"),
};
/**
 * The flags that name a file or a folder: what it is, where a result records the digest of the one it ran with (`of`),
 * and the digest of what the path holds now (`read`).
 */
const DIGESTS = {
	"gym-limits": limitsFile,
	// The ROS 2 bridge's: with --ros-limits the result's limits are that file's (else the profile's own).
	"ros-limits": limitsFile,
	harness: {
		what: "a harness of digest",
		of: (res) => res.context_version?.harness_digest,
		read: (path) => readHarness(path).digest,
	},
	"skill-library": {
		what: "a skill library of digest",
		of: (res) => res.context_version?.skills_digest,
		read: (path) => skillLibrary.readSkillLibrary(path).digest,
	},
	"operator-answers": {
		what: "answers of digest",
		of: (res) => res.context_version?.operator_answers_digest,
		read: (path) => readOperatorAnswers(path).digest,
	},
	"verify-checks": {
		what: "checks of digest",
		of: (res) => res.context_version?.verify_checks_digest,
		read: (path) => readVerifyChecks(path).digest,
	},
};

const r = JSON.parse(readFileSync(process.argv[2], "utf8"));
if (!r.params || !r.params_default) process.exit(0);
// Every `--name[=value]` given, by pi's rules (the robot's and tier-flags.mjs' parse).
const given = argvFlags(JSON.parse(process.env.PI_ARGS_JSON || "[]"));
const norm = (v) => (v === null || v === undefined ? "" : v === "pure" ? "true" : String(v));
// Only with the flag: this runs once a cell, and the library's reader brings pi's YAML parser with it.
const skillLibrary = given.has("skill-library") ? await import("../infra/skill-library.ts") : undefined;
// The choice's flags read as its values unless given themselves (the robot's rule: tiers.ts `expand`).
const choice = choose(given.get("tier"), given.get("preset"));
const expanded = choice && !("error" in choice) ? choice.flags : {};
// The planner's provider this run asks for: `--model provider/id`, else `--provider`; unknown otherwise.
const model = given.get("model");
const provider =
	typeof model === "string" && model.includes("/")
		? model.slice(0, model.indexOf("/"))
		: typeof given.get("provider") === "string"
			? given.get("provider")
			: undefined;
const differ = [];
const unrecorded = [];
for (const name of new Set([...Object.keys(r.params), ...Object.keys(INTRODUCED), ...given.keys()])) {
	if (CELL.has(name) || DEPLOYMENT.has(name) || PI.has(name)) continue;
	const recorded = name in r.params;
	if (!recorded && !(name in INTRODUCED)) {
		// A file flag the result does not name is compared below: such a result ran without the file.
		if (!(name in DIGESTS)) unrecorded.push(`--${name}`);
		continue;
	}
	const ran = recorded ? r.params[name] : INTRODUCED[name].introduced;
	const def =
		name in INTRODUCED ? (providerDefault(name, provider) ?? INTRODUCED[name].default) : r.params_default[name];
	const want = given.has(name) ? given.get(name) : name in expanded && expanded[name] !== null ? expanded[name] : def;
	if (norm(ran) !== norm(want))
		differ.push(`--${name} ran ${JSON.stringify(ran)}${recorded ? "" : " (unrecorded: its default when introduced)"}, now ${JSON.stringify(want)}`);
}
for (const [name, { what, of, read }] of Object.entries(DIGESTS)) {
	const path = given.has(name) ? norm(given.get(name)).trim() : "";
	// A result written before the flag existed ran without a file, so it is not the configuration of a run with one
	// (a flag INTRODUCED lists is compared above already).
	if (!(name in r.params)) {
		if (path && !(name in INTRODUCED))
			differ.push(`--${name} ran without a file (the result predates the flag), now ${path}`);
		continue;
	}
	// Another path differs above already; the same one is read as the robot reads it, from this directory.
	if (!path || norm(r.params[name]).trim() !== path) continue;
	const ran = of(r) ?? "unrecorded";
	let now;
	try {
		now = read(resolve(path));
	} catch (e) {
		now = `unreadable (${e.code ?? e.message})`;
	}
	if (now !== ran) differ.push(`--${name} ${path} ran ${what} ${ran}, now ${now}`);
}
if (unrecorded.length) console.error(`${process.argv[2]}: unrecorded in the old result, not compared: ${unrecorded.join(", ")}`);
if (differ.length) {
	console.error(`${process.argv[2]}: another configuration: ${differ.join("; ")}`);
	process.exit(2);
}
