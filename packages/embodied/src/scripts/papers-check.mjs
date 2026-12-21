#!/usr/bin/env node
/**
 * Checks the paper declarations and the robot manifests' `provides` against the module registry
 * (../infra/modules/index.ts) and prints, per paper, the modules it still waits for, and per module, the papers that
 * use it:
 *
 *   node --experimental-strip-types packages/embodied/src/scripts/papers-check.mjs [--json]
 *
 * Exit status 1 when a declaration is wrong.
 */

import { readdirSync } from "node:fs";
import {
	checkPapers,
	checkProvides,
	loadPapers,
	loadRegistry,
	missing,
	PAPERS_DIR,
	reverseIndex,
} from "../infra/modules/index.ts";
import { checkReproduce, checkSuites, loadSuites, SUITES_DIR } from "../infra/modules/suites.ts";
import { loadManifest } from "../primitives/manifest.ts";

const registry = loadRegistry();
const papers = loadPapers();
const suites = loadSuites();
const robots = readdirSync(new URL("../primitives/manifests/", import.meta.url))
	.filter((f) => f.endsWith(".json"))
	.map((f) => f.slice(0, -5));
const problems = [
	...checkPapers(papers, registry, readdirSync(PAPERS_DIR)),
	...checkSuites(suites, registry, readdirSync(SUITES_DIR)),
	...checkReproduce(papers, suites),
	...checkProvides(robots.map(loadManifest), registry),
];
const index = reverseIndex(papers, registry);
if (process.argv.includes("--json")) {
	console.log(
		JSON.stringify(
			{ problems, missing: Object.fromEntries(papers.map((p) => [p.id, missing(p, registry)])), index: Object.fromEntries(index) },
			null,
			"\t",
		),
	);
} else {
	for (const p of papers) {
		const m = missing(p, registry);
		console.log(`${p.id}: ${p.mode}, ${p.settings.map((s) => [s.preset, ...Object.entries(s.flags ?? {}).map(([k, v]) => `--${k}=${v}`)].join(" ")).join(", ") || "no setting"}; waits for ${m.join(", ") || "nothing"}`);
	}
	const unused = registry.filter((m) => m.state !== "planned" && index.get(m.id)?.length === 0).map((m) => m.id);
	console.log(`${papers.length} declarations, ${registry.length} modules; present modules no declaration uses yet: ${unused.join(", ") || "none"}`);
	for (const u of suites)
		console.log(`suite ${u.id}: ${u.splits.length} split(s), ${u.episodes ?? "?"} episodes, ${u.eval.script}`);
	for (const line of problems) console.error(line);
}
process.exit(problems.length ? 1 : 0);
