#!/usr/bin/env node
/**
 * agree.mjs <annotations record> <reference annotations record> [--tolerance 0] [--text]
 * agree.mjs <diagnosis record> [<labels.json>] [--tolerance 0] [--text]
 *
 * How far an annotator agrees with given labels, before what it wrote is used (src/infra/agreement.ts). Records are files
 * (what annotate.mjs and diagnose.mjs print) or ids of the store (--store, else $PI_EMBODIED_DIRS_RECORDS).
 *
 * Two annotations with subtasks (--provider rules or model) are compared by boundaries, overlap, labels and keyframes;
 * the reference may be a person's, in the same form. A diagnosis with a model's readings is compared with labels
 * {"labels": [{"id", "failed"?, "began"?, "part"?, "kind"?}, ...]}; without a file its `failed` is held against the
 * environment's verdicts, which only a --blind reading was not told. --tolerance is in positions: calls or steps.
 * Exit 1 when nothing can be compared.
 */
import { existsSync, readFileSync } from "node:fs";
import { parseArgs } from "node:util";
import { failureAgreement, failureLabels, segmentAgreement } from "../infra/agreement.ts";
import { count } from "../infra/asker.ts";
import { artifactError, readArtifact } from "../infra/records.ts";

const USAGE = "usage: agree.mjs <annotations | diagnosis record> [<reference record | labels.json>] [--tolerance <n>] [--store <dir>] [--text]";

try {
	const { values, positionals } = parseArgs({
		allowPositionals: true,
		options: { tolerance: { type: "string" }, store: { type: "string" }, text: { type: "boolean" } },
	});
	if (positionals.length < 1 || positionals.length > 2) throw new Error(USAGE);
	const tolerance = count("tolerance", values.tolerance, 0, 100000, 0);
	const store = values.store?.trim() || process.env.PI_EMBODIED_DIRS_RECORDS?.trim();
	/** @returns {any} */
	const read = (name) => {
		if (!existsSync(name)) {
			if (store) return readArtifact(store, name);
			throw new Error(`${name}: no such file, and no record store to look the id up in`);
		}
		const record = JSON.parse(readFileSync(name, "utf8"));
		const wrong = artifactError(record);
		if (wrong) throw new Error(`${name}: ${wrong}`);
		return record;
	};
	const [made, given] = positionals;
	const record = read(made);
	let out;
	if (record.kind === "annotations") {
		if (!given) throw new Error(USAGE);
		const reference = read(given);
		for (const [name, r] of [[made, record], [given, reference]])
			if (r.kind !== "annotations" || !r.body.episodes?.every((e) => Array.isArray(e.keyframes)))
				throw new Error(`${name} is no annotation with subtasks (annotate.mjs --provider rules or model)`);
		out = segmentAgreement(record.body, reference.body, tolerance);
	} else if (record.kind === "diagnosis") {
		const o = record.body.origins;
		if (!o?.episodes.some((e) => e.reading)) throw new Error(`${made} has no reading (diagnose.mjs --model)`);
		if (!given && record.produced_by.params.origins?.told !== false)
			throw new Error(`${made}: its reader was told that the episodes failed; give labels, or read with --blind`);
		const verdicts = o.episodes.filter((e) => e.status === "failure" || e.status === "success");
		const labels = given
			? failureLabels(JSON.parse(readFileSync(given, "utf8")))
			: verdicts.map((e) => ({ id: e.id, failed: e.status === "failure" }));
		out = failureAgreement(o, labels, tolerance);
	} else throw new Error(`${made} is a ${record.kind} record: nothing to compare`);
	if (!out.episodes.compared) throw new Error("no episode is on both sides");
	if (values.text) {
		const show = (v) => (v === null ? "-" : v.toFixed(3));
		const same = (s) => `${s.agree} of ${s.compared} agree (${show(s.share)}), kappa ${show(s.kappa)}`;
		const match = (m) => `precision ${show(m.precision)}, recall ${show(m.recall)}, F1 ${show(m.f1)} (${m.matched} matched, ${m.made} made, ${m.given} given)`;
		console.log(`${out.episodes.compared} episodes compared, tolerance ${tolerance}`);
		if (out.kind === "segments")
			console.log(
				[`boundaries: ${match(out.boundaries)}`, `overlap: ${show(out.overlap)}`, `labels: ${same(out.labels)}`, `keyframes: ${match(out.keyframes)}`].join("\n"),
			);
		else
			console.log(
				[
					`failed: ${same(out.failed)}`,
					`part: ${same(out.part)}`,
					`kind: ${same(out.taxonomy)}`,
					`began: ${out.began.within} of ${out.began.compared} within ${tolerance} calls, mean distance ${show(out.began.mean_distance)}`,
				].join("\n"),
			);
	} else console.log(JSON.stringify(out, null, 2));
} catch (e) {
	console.error(`agree: ${e instanceof Error ? e.message : e}`);
	process.exit(1);
}
