#!/usr/bin/env node
/**
 * diagnose.mjs <eval dir> [--suite <id>] [--store <dir>] [--text]
 *
 * The episodes of an eval dir that did not succeed, each with the cause its own records show (src/infra/diagnose.ts),
 * as one `diagnosis` record printed as JSON; `--text` prints the few-line summary instead. With a record store
 * (--store, else $PI_EMBODIED_DIRS_RECORDS) the dir's `eval_report` is stored first (the same record eval-report.mjs
 * makes, with --suite the suite's) and the diagnosis is stored as its child; both ids go to stderr. Exit 1 when the
 * dir holds no result, mixes compositions (with a store), or names an unknown suite.
 */
import { parseArgs } from "node:util";
import { diagnose, diagnosisRecord, diagnosisText } from "../infra/diagnose.ts";
import { buildReport, reportRecord } from "../infra/eval-report.ts";
import { loadSuites } from "../infra/modules/suites.ts";
import { writeArtifact } from "../infra/records.ts";

const USAGE = "usage: diagnose.mjs <eval dir> [--suite <id>] [--store <dir>] [--text]";
try {
	const { values, positionals } = parseArgs({
		allowPositionals: true,
		options: { suite: { type: "string" }, store: { type: "string" }, text: { type: "boolean" } },
	});
	if (positionals.length !== 1) throw new Error(USAGE);
	const out = positionals[0];
	let suite;
	if (values.suite !== undefined) {
		const suites = loadSuites();
		suite = suites.find((s) => s.id === values.suite);
		if (!suite) throw new Error(`--suite ${values.suite}: the suites are ${suites.map((s) => s.id).join(", ")}`);
	}
	const body = diagnose(out);
	const store = values.store?.trim() || process.env.PI_EMBODIED_DIRS_RECORDS?.trim();
	let record;
	if (store) {
		const report = writeArtifact(store, reportRecord(out, buildReport(out, suite)));
		console.error(`${report.existed ? "already stored" : "stored"} ${report.record.id} in ${store}`);
		const kept = writeArtifact(store, diagnosisRecord(out, body, [report.record.id]));
		console.error(`${kept.existed ? "already stored" : "stored"} ${kept.record.id} in ${store}`);
		record = kept.record;
	} else record = diagnosisRecord(out, body);
	console.log(values.text ? diagnosisText(body) : JSON.stringify(record, null, 2));
} catch (e) {
	console.error(`diagnose: ${e instanceof Error ? e.message : e}`);
	process.exit(1);
}
