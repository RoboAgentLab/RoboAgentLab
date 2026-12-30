#!/usr/bin/env node
/**
 * rl-report.mjs <job dir> --parent <record> [--store <dir>] [--text]
 *
 * `evo/reward` (src/infra/rl-report.ts): the evaluation of an `exec/rl_train` job (rl-train.mjs, reward-loop.mjs,
 * curriculum.mjs, `python -m pi_embodied_services.rl.isolated`) as an `eval_report` record whose parent is the record it
 * evaluated: the `reward` record the job trained under (its program's SHA-256 must be the job's), or the job's
 * `checkpoint` record (its policy's SHA-256 must be the job's). Two such reports, of a parent reward and a candidate,
 * are the evidence a `reward` revision's gate reads:
 *
 *   node src/scripts/gate.mjs propose --kind reward --parent <reward A> --candidate <reward B> \
 *     --gate parent_vs_candidate --episodes 20 --threshold 0 --store <dir>
 *   node src/scripts/gate.mjs decide <revision> --evidence <report of A> --evidence <report of B> --store <dir>
 *
 * `evo/environment`: the parent may instead be the generated environment the job trained on, a `task` record
 * (gen-task.mjs; the job was judged by the task's checker: reward-loop.mjs --checker --horizon) or a `scene` record
 * (gen-scene.mjs; the job ran on PiScene-v0 with that scene's model). A task on a generated scene (gen-env.mjs) ran on
 * PiTask-v0 with that task's file, whose goal is the judge. The job's account must be of that environment
 * (src/infra/rl-report.ts environmentTie states the fields compared). The report is then the evidence of an
 * `environment` revision, which has no parent to beat: its gate is the policy's rate on the environment itself.
 *
 *   node src/scripts/gate.mjs propose --kind environment --candidate <task or scene> --gate train_success \
 *     --episodes 20 --threshold 0.8 --store <dir>
 *   node src/scripts/gate.mjs decide <revision> --evidence <report> --store <dir>
 *
 * `evo/morphology`: the parent may also be the body the job trained, an `asset` record of a body (morph.mjs; the job
 * ran on PiSwimmer-v0 with that body's model), under the same check. morph.mjs writes this report itself for every
 * body it trains; this script writes it for a job that ran elsewhere. The report is the evidence of a `morphology`
 * revision (`propose --kind morphology --candidate <asset>`, with `train_success`, or `parent_vs_candidate` against
 * another body).
 *
 * The store is --store, else $PI_EMBODIED_DIRS_RECORDS; the parent must be in it. The record's id is printed (--text: a
 * line with the rate too). Exit 1 when the job cannot be read, its episodes were not each judged, or the parent is
 * not the job's, not the environment it ran on or not the body it trained.
 */
import { parseArgs } from "node:util";
import { reportRecord, reportRate } from "../infra/eval-report.ts";
import { isBodyAsset } from "../infra/asset.ts";
import { hasArtifact, readArtifact, writeArtifact } from "../infra/records.ts";
import { environmentTie, rlReport } from "../infra/rl-report.ts";
import { readTraining } from "../infra/rl-train.ts";

const USAGE = "usage: rl-report.mjs <job dir> --parent <record> [--store <dir>] [--text]";

try {
	const { values, positionals } = parseArgs({
		allowPositionals: true,
		options: { parent: { type: "string" }, store: { type: "string" }, text: { type: "boolean" } },
	});
	if (positionals.length !== 1 || !values.parent?.trim()) throw new Error(USAGE);
	const store = values.store?.trim() || process.env.PI_EMBODIED_DIRS_RECORDS?.trim();
	if (!store) throw new Error("name the record store: --store <dir> or PI_EMBODIED_DIRS_RECORDS");
	const parent = values.parent.trim();
	if (!hasArtifact(store, parent)) throw new Error(`${parent} is not in the store ${store}`);
	const [dir] = positionals;
	const { training } = readTraining(dir);
	const rec = readArtifact(store, parent);
	if (rec.kind === "reward") {
		if (rec.body.sha256 !== training.reward_sha256)
			throw new Error(`${parent} is not the reward program ${dir} trained under (its SHA-256 differs)`);
	} else if (rec.kind === "checkpoint") {
		if (rec.body.policy?.sha256 !== training.policy.sha256)
			throw new Error(`${parent} is not ${dir}'s checkpoint (its policy's SHA-256 differs)`);
	} else if (rec.kind === "task" || rec.kind === "scene" || (rec.kind === "asset" && isBodyAsset(rec.body))) {
		const what = rec.kind === "asset" ? "body" : rec.kind;
		const wrong = environmentTie(training, rec);
		if (wrong) throw new Error(`${parent} is not the ${what} ${dir} trained${rec.kind === "asset" ? "" : " on"}: ${wrong}`);
	} else
		throw new Error(
			`${parent} is ${rec.kind === "asset" ? "an asset record that is no body" : `a ${rec.kind} record`}: a training's report evaluates a reward, a checkpoint, the task or scene it trained on, or the body it trained`,
		);
	const report = rlReport(training);
	const record = reportRecord(dir, report, [parent]);
	writeArtifact(store, record);
	const rate = reportRate(report);
	console.log(
		values.text
			? `${record.id}: ${report.totals.successes}/${report.totals.scored} (${rate === null ? "-" : rate.toFixed(3)}) judged by ${report.composition.params?.judge}, evaluating ${parent}`
			: record.id,
	);
} catch (e) {
	console.error(`rl-report: ${e instanceof Error ? e.message : e}`);
	process.exit(1);
}
