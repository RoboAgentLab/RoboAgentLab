#!/usr/bin/env node
/**
 * diagnose.mjs <eval dir> [--suite <id>] [--store <dir>] [--text] [--locate]
 *              [(--model <provider/id> | --replies <dir>) [--settled] [--blind] [--taxonomy <file>] [--pictures 12]
 *               [--tries 3] [--thinking <level>] [--pi <exe>] [--keep <dir>]]
 *
 * The episodes of an eval dir that did not succeed, each with the cause its own records show (src/infra/diagnose.ts),
 * as one `diagnosis` record printed as JSON; `--text` prints the few-line summary instead. With a record store
 * (--store, else $PI_EMBODIED_DIRS_RECORDS) the dir's `eval_report` is stored first (the same record eval-report.mjs
 * makes, with --suite the suite's) and the diagnosis is stored as its child; both ids go to stderr. Exit 1 when the
 * dir holds no result, mixes compositions (with a store), or names an unknown suite.
 *
 * --locate adds where each failure began and which part is responsible, as far as rules on the session show it, and the
 * failures that are alike (src/infra/failure-origin.ts). With --model (asked through pi in print mode, --pi, else
 * $PI_EMBODIED_PI, else pi) a model reads the failures the rules leave open: their calls and at most --pictures camera
 * pictures, which go to its provider. --settled asks about the others too; --taxonomy {"<name>": "<meaning>"} has it name a
 * kind; --blind does not tell it that the episode failed and asks about the successes too, so that agree.mjs can score it.
 * An answer that does not hold is asked again, --tries (1 to 5) in all. --keep keeps every question, picture and reply;
 * --replies answers from such a folder. Exit 1 also when every question went without a reading.
 */
import { createHash } from "node:crypto";
import { parseArgs } from "node:util";
import { ASK_OPTIONS, asker, count } from "../infra/asker.ts";
import { diagnose, diagnosisRecord, diagnosisText } from "../infra/diagnose.ts";
import { buildReport, reportRecord } from "../infra/eval-report.ts";
import { DEFAULT_PICTURES, origins, originsText, readTaxonomy, system } from "../infra/failure-origin.ts";
import { loadSuites } from "../infra/modules/suites.ts";
import { TRIES } from "../infra/episode-view.ts";
import { canonical, writeArtifact } from "../infra/records.ts";

const USAGE = "usage: diagnose.mjs <eval dir> [--suite <id>] [--store <dir>] [--text] [--locate] [(--model <provider/id> | --replies <dir>) ...]";
try {
	const { values, positionals } = parseArgs({
		allowPositionals: true,
		options: {
			suite: { type: "string" },
			store: { type: "string" },
			text: { type: "boolean" },
			locate: { type: "boolean" },
			settled: { type: "boolean" },
			blind: { type: "boolean" },
			taxonomy: { type: "string" },
			...ASK_OPTIONS,
		},
	});
	if (positionals.length !== 1) throw new Error(USAGE);
	const out = positionals[0];
	let suite;
	if (values.suite !== undefined) {
		const suites = loadSuites();
		suite = suites.find((s) => s.id === values.suite);
		if (!suite) throw new Error(`--suite ${values.suite}: the suites are ${suites.map((s) => s.id).join(", ")}`);
	}
	const { model, replies, thinking, pi, keep } = values;
	const taxonomy = values.taxonomy === undefined ? null : readTaxonomy(values.taxonomy);
	const told = values.blind !== true;
	const by = asker(
		{ model, replies, thinking, pi, keep, tries: values.tries, pictures: values.pictures },
		system(taxonomy, told),
		"the reader",
	);
	if (!by && (taxonomy || values.blind || values.settled))
		throw new Error("--taxonomy, --blind and --settled are for a model: they need --model or --replies");
	const pictures = count("pictures", values.pictures, 0, 40, DEFAULT_PICTURES);
	const tries = count("tries", values.tries, 1, 5, TRIES);
	const body = diagnose(out);
	/** @type {Record<string, unknown> | undefined} */
	let how;
	if (by || values.locate) {
		const settled = values.settled === true;
		body.origins = origins(out, body, by && { ask: by.ask, pictures, tries, taxonomy, told, keep, settled });
		const kinds = taxonomy && createHash("sha256").update(canonical(taxonomy)).digest("hex");
		how = by ? { by: by.by, pictures, tries, told, settled, taxonomy: kinds } : { by: null };
	}
	const store = values.store?.trim() || process.env.PI_EMBODIED_DIRS_RECORDS?.trim();
	let record;
	if (store) {
		const report = writeArtifact(store, reportRecord(out, buildReport(out, suite)));
		console.error(`${report.existed ? "already stored" : "stored"} ${report.record.id} in ${store}`);
		const kept = writeArtifact(store, diagnosisRecord(out, body, [report.record.id], how));
		console.error(`${kept.existed ? "already stored" : "stored"} ${kept.record.id} in ${store}`);
		record = kept.record;
	} else record = diagnosisRecord(out, body, [], how);
	const text = [diagnosisText(body), ...(body.origins ? [originsText(body.origins)] : [])].join("\n");
	console.log(values.text ? text : JSON.stringify(record, null, 2));
	const asked = body.origins?.episodes.filter((e) => e.tries > 0) ?? [];
	if (asked.length && !asked.some((e) => e.reading)) throw new Error(`no reading of ${asked.length} episodes: ${asked[0].unread}`);
} catch (e) {
	console.error(`diagnose: ${e instanceof Error ? e.message : e}`);
	process.exit(1);
}
