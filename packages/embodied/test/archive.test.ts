import assert from "node:assert/strict";
import { spawnSync } from "node:child_process";
import { mkdirSync, mkdtempSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import test from "node:test";
import { fileURLToPath } from "node:url";
import {
	type Account,
	type Archive,
	accountError,
	archiveError,
	archiveHeads,
	archiveOf,
	archiveRecord,
	chainText,
	type Elite,
	elitesError,
	KEEP_MAX,
	keepCount,
	readArchiveChain,
	stepError,
	topK,
} from "../src/infra/archive.ts";
import { KINDS, makeArtifact, recordPath, writeArtifact } from "../src/infra/records.ts";
import { bestOf, type Candidate } from "../src/infra/reward-loop.ts";
import { rewardRecord } from "../src/infra/rl-train.ts";

const SCRIPT = fileURLToPath(new URL("../src/scripts/archive.mjs", import.meta.url));
const OF = { search: "infra/reward_loop", keep: 3, score: "success_rate" };
const source = (round: number, index: number) =>
	`def reward(obs, action, next_obs, info):\n    return ${round}.${index}\n`;
/** A candidate of the loop's account; its program is `source(round, index)` unless `as` names another's place. */
const c = (
	round: number,
	index: number,
	score: number | null,
	status: Candidate["status"] = "trained",
	as?: [number, number],
): Candidate => ({
	round,
	index,
	status,
	sha256: status === "refused" ? null : rewardRecord(source(...(as ?? [round, index])), "CartPole-v1").body.sha256,
	error: status === "trained" ? null : "why",
	score,
	evaluation: score === null ? null : { episodes: 2, mean_task_return: score, min_task_return: score, mean_length: 9, success_rate: null }, // biome-ignore format: one object
	train: null,
	records: null,
});
const places = (cs: { round: number; index: number }[]) => cs.map((e) => `${e.round}/${e.index}`);

test("the top k: the higher score first, the earlier on a tie, each program once, only trained candidates", () => {
	const all = [c(0, 0, 3), c(0, 1, 9), c(0, 2, null, "failed"), c(1, 0, 9), c(1, 1, null, "refused"), c(1, 2, 5)];
	assert.deepEqual(places(topK(all, 3)), ["0/1", "1/0", "1/2"]);
	assert.deepEqual(places(topK(all, 8)), ["0/1", "1/0", "1/2", "0/0"], "fewer candidates than k");
	assert.deepEqual(topK([], 3), []);
	assert.deepEqual(topK([c(0, 0, null, "failed"), c(0, 1, null, "refused")], 3), []);
	// A candidate that is not trained is never one, whatever its account says of a score or a program.
	assert.deepEqual(topK([{ ...c(0, 0, 99), status: "failed" }, { ...c(0, 1, 98), sha256: null }, c(0, 2, 1)], 3).map((e) => e.score), [1]); // biome-ignore format: one line
	// The first is the loop's best, by the same rule, on every prefix of the list (ties included).
	for (let n = 0; n <= all.length; n++) {
		const [first] = topK(all.slice(0, n), 1);
		assert.deepEqual(first ? { round: first.round, index: first.index } : null, bestOf(all.slice(0, n)) && { round: bestOf(all.slice(0, n))?.round, index: bestOf(all.slice(0, n))?.index }); // biome-ignore format: one line
	}
	// The same program again: once, at its best rank (the earlier of two equal scores, the higher of two different).
	const twice = [c(0, 0, 5), c(0, 1, 7), c(1, 0, 7, "trained", [0, 1]), c(1, 1, 8, "trained", [0, 0]), c(1, 2, 1)];
	assert.deepEqual(places(topK(twice, 3)), ["1/1", "0/1", "1/2"]);
	assert.equal(keepCount(undefined), 1);
	assert.equal(keepCount(String(KEEP_MAX)), KEEP_MAX);
	assert.equal(KEEP_MAX, 8);
	for (const bad of ["0", String(KEEP_MAX + 1), "1.0", " 2", "0x2"])
		assert.throws(
			() => keepCount(bad, "--top"),
			new RegExp(`^Error: --top must be a whole number from 1 to 8, not ${bad}$`),
		);
});

test("an archive's body names the round, k, the rule and the elites of the rounds so far", () => {
	const all = [c(0, 0, 3), c(0, 1, 9), c(1, 0, 20), c(1, 1, null, "failed")];
	const r0 = archiveOf({ ...OF, round: 0 }, all, (x) => `reward-${String(x.index).padStart(16, "0")}`);
	assert.deepEqual(r0, {
		search: "infra/reward_loop",
		round: 0,
		keep: 3,
		ranking: { score: "success_rate", order: "highest_first", ties: "earliest_first", distinct: "sha256" },
		elites: [
			{ round: 0, index: 1, sha256: all[1].sha256, score: 9, evaluation: all[1].evaluation, record: "reward-0000000000000001" },
			{ round: 0, index: 0, sha256: all[0].sha256, score: 3, evaluation: all[0].evaluation, record: "reward-0000000000000000" },
		],
	}); // biome-ignore format: a table
	assert.equal(archiveError(r0), undefined);
	const r1 = archiveOf({ ...OF, round: 1 }, all);
	assert.deepEqual(r1.elites.map((e) => [e.round, e.index, e.record]), [[1, 0, null], [0, 1, null], [0, 0, null]]); // biome-ignore format: a table
	// A round where nothing trained has an archive too: it holds no elite.
	const none = archiveOf({ ...OF, round: 0 }, [c(0, 0, null, "failed")]);
	assert.deepEqual(none.elites, []);
	assert.equal(archiveError(none), undefined);
	const rec = archiveRecord(r1, "archive-0123456789abcdef", "/runs/loop");
	assert.deepEqual([rec.kind, rec.parents, rec.produced_by], ["archive", ["archive-0123456789abcdef"], { pipeline: "mem/archive", params: { provider: "top_k", search: "infra/reward_loop", keep: 3 }, run: "/runs/loop" }]); // biome-ignore format: one line
	assert.deepEqual(archiveRecord(r0, null).parents, []);
	assert.ok((KINDS as readonly string[]).includes("archive"));
});

/** The body after round 1 of four candidates, with `change` applied to a copy. */
function body(change: (b: Archive) => void = () => {}): Archive {
	const b = archiveOf({ ...OF, round: 1 }, [c(0, 0, 3), c(0, 1, 9), c(1, 0, 20), c(1, 1, 1)]);
	const copy: Archive = JSON.parse(JSON.stringify(b));
	change(copy);
	return copy;
}

test("an archive body is refused when its elites are out of order, twice, more than k, or not trained", () => {
	assert.equal(archiveError(body()), undefined);
	const refused = (change: (b: Archive) => void, why: RegExp) => {
		assert.match(archiveError(body(change)) ?? "held", why);
		// No record is made of such a body either: the same reason, after the round it is of.
		assert.throws(
			() => archiveRecord(body(change), null),
			(e: Error) => e.message.startsWith("the archive of round ") && why.test(e.message.replace(/^.*?: /, "")),
		);
	};
	refused(
		(b) => b.elites.reverse(),
		/^elite 1 \(score 9\) ranks before elite 0 \(score 3\): the elites are not in order$/,
	);
	// A tie is in order only with the earlier candidate first.
	refused((b) => {
		b.elites[1].score = 20;
	}, /^elite 1 \(score 20\) ranks before elite 0 \(score 20\)/);
	assert.equal(archiveError(body((b) => { b.elites[0] = { ...b.elites[0], round: 0, index: 0, score: 9 }; b.elites.pop(); })), undefined); // biome-ignore format: one line
	refused((b) => {
		// The same candidate under another program's name.
		b.elites[2] = { ...b.elites[1], score: 3, sha256: b.elites[2].sha256 };
	}, /^elite 2 \(round 0 candidate 1\) is in the archive twice$/);
	refused((b) => {
		b.elites[2] = { ...b.elites[2], sha256: b.elites[0].sha256 };
	}, /^elite 2 \(round 0 candidate 0\) is in the archive twice$/);
	refused((b) => {
		b.keep = 2;
	}, /^it holds 3 elites, more than the 2 it keeps$/);
	refused((b) => {
		(b.elites[1] as { score: unknown }).score = null;
	}, /^elite 1 \(round 0 candidate 1\) has no score: a candidate that was not trained is never an elite$/);
	refused((b) => {
		(b.elites[1] as { sha256: unknown }).sha256 = null;
	}, /^elite 1 \(round 0 candidate 1\) names no program \(sha256\)$/);
	refused((b) => {
		b.round = 0;
	}, /^elite 0 is a candidate of round 1, after the archive's round 0$/);
	refused((b) => {
		b.elites[0].record = "the first";
	}, /^elite 0: record is neither null nor a record id$/);
	refused((b) => {
		delete (b.elites[0] as Partial<Elite>).evaluation;
	}, /^elite 0 has no evaluation field/);
	refused((b) => {
		(b.elites[0] as { index: unknown }).index = "0";
	}, /^elite 0 does not name a candidate/);
	refused((b) => {
		b.keep = KEEP_MAX + 1;
	}, /^keep is not a whole number from 1 to 8$/);
	// An archive that keeps nothing is none, with no elite either.
	refused((b) => {
		b.keep = 0;
		b.elites = [];
	}, /^keep is not a whole number from 1 to 8$/);
	// A later round's candidate is refused at any rank, not only the first (here it is in order and there once).
	refused((b) => {
		b.elites[2].round = 2;
	}, /^elite 2 is a candidate of round 2, after the archive's round 1$/);
	// A program is named by a SHA-256 as the records write it: 64 lower-case hex digits.
	for (const bad of ["g".repeat(64), "a".repeat(63), "A".repeat(64), `${"a".repeat(64)}0`])
		refused((b) => {
			b.elites[1].sha256 = bad;
		}, /^elite 1 \(round 0 candidate 1\) names no program \(sha256\)$/);
	// An elite of the reward loop names a reward record; what another search's elites name is not known here.
	refused((b) => {
		b.elites[0].record = "checkpoint-0123456789abcdef";
	}, /^elite 0: checkpoint-0123456789abcdef is not a reward record, which an elite of infra\/reward_loop names$/);
	assert.equal(archiveError(body((b) => { b.search = "evo/skill"; b.elites[0].record = "checkpoint-0123456789abcdef"; })), undefined); // biome-ignore format: one line
	// An elite of the morphology search names the body's asset record.
	const morph = (record: string) => archiveError(body((b) => { b.search = "evo/morphology"; b.elites[0].record = record; })); // biome-ignore format: one line
	assert.equal(morph("asset-0123456789abcdef"), undefined);
	assert.equal(
		morph("checkpoint-0123456789abcdef"),
		"elite 0: checkpoint-0123456789abcdef is not an asset record, which an elite of evo/morphology names",
	);
	refused((b) => {
		b.round = -1;
	}, /^round is not a count$/);
	refused((b) => {
		b.search = "";
	}, /^search is not a module's name$/);
	refused((b) => {
		(b.ranking as { order: string }).order = "lowest_first";
	}, /^ranking is not a rule this reader knows/);
	refused((b) => {
		(b as { elites: unknown }).elites = {};
	}, /^elites is not a list$/);
	assert.equal(archiveError(null), "not an object");
});

test("against the search's account: an elite must be a trained candidate there, and the elites its top k", () => {
	const all = [c(0, 0, 3), c(0, 1, 9), c(1, 0, 20), c(1, 1, 1)];
	assert.equal(elitesError(body(), all), undefined);
	const failed = all.map((x) => (x.round === 0 && x.index === 1 ? { ...x, status: "failed" as const } : x));
	assert.equal(elitesError(body(), failed), "elite 1 (round 0 candidate 1) was failed: never an elite");
	assert.equal(elitesError(body(), all.slice(1)), "elite 2 (round 0 candidate 0) is not a candidate of the search");
	assert.equal(
		elitesError(body((b) => { b.elites[0].score = 21; }), all),
		"elite 0 (round 1 candidate 0) is not the program or the score the search recorded",
	); // biome-ignore format: one call
	assert.equal(
		elitesError(body(), all.map((x) => (x.index === 0 && x.round === 1 ? c(1, 0, 20, "trained", [5, 5]) : x))),
		"elite 0 (round 1 candidate 0) is not the program or the score the search recorded",
	); // biome-ignore format: one call
	// Each elite is real, but a better candidate was left out.
	assert.equal(elitesError(body(), [...all, c(1, 2, 15)]), "the elites are not the search's best 3 after round 1");
	assert.equal(elitesError(body((b) => { b.elites.pop(); }), all), "the elites are not the search's best 3 after round 1"); // biome-ignore format: one line
	// A candidate of a later round is none of this archive's business.
	assert.equal(elitesError(body(), [...all, c(2, 0, 99)]), undefined);
	// A program proposed twice is an elite at its best place: its lower-scored twin, with that twin's score, is not.
	const twins = [c(0, 0, 5), c(0, 1, 1), c(0, 2, 3, "trained", [0, 0])];
	const best = archiveOf({ ...OF, keep: 2, round: 0 }, twins, (x) => `reward-${String(x.index).padStart(16, "0")}`);
	assert.deepEqual(places(best.elites), ["0/0", "0/1"]);
	assert.equal(elitesError(best, twins), undefined);
	const twin = structuredClone(best);
	Object.assign(twin.elites[0], { index: 2, score: 3 });
	assert.equal(archiveError(twin), undefined);
	assert.equal(elitesError(twin, twins), "the elites are not the search's best 2 after round 0");
});

const FIVE = [[0, 0, 3], [0, 1, 9], [1, 0, 20], [2, 0, 1], [2, 1, 12]]; // biome-ignore format: a table
/**
 * A store with the rewards of some candidates (`[round, index, score]`; five by default) and the archives of their
 * rounds (k = 2), and the account a loop would have written of them.
 */
function chained(store: string, scores = FIVE) {
	const all: Candidate[] = [];
	const ids: string[] = [];
	for (const [round, index, score] of scores) {
		const reward = writeArtifact(store, rewardRecord(source(round, index), "CartPole-v1")).record.id;
		all.push({ ...c(round, index, score), records: { reward, checkpoint: "" } });
	}
	const account: Required<Omit<Account, "population">> = { keep: 2, candidates: all, archive: [] };
	for (let round = 0; round <= Math.max(...scores.map((s) => s[0])); round++) {
		const b = archiveOf({ ...OF, keep: 2, round }, all, (x) => x.records?.reward ?? null);
		ids.push(writeArtifact(store, archiveRecord(b, ids.at(-1) ?? null, "/runs/loop")).record.id);
		account.archive.push({ round, elites: b.elites.map((e) => e.sha256), record: ids[round] });
	}
	return { all, ids, account };
}
const script = (args: string[], env: Record<string, string> = {}) =>
	spawnSync(process.execPath, ["--experimental-strip-types", "--no-warnings", SCRIPT, ...args], {
		encoding: "utf8",
		env: { ...process.env, PI_EMBODIED_DIRS_RECORDS: "", ...env },
	});

test("a stored chain reads back round by round; archive.mjs prints it", () => {
	const store = mkdtempSync(join(tmpdir(), "archive-"));
	try {
		const { all, ids } = chained(store);
		const chain = readArchiveChain(store, ids[2]);
		assert.deepEqual(chain.map((a) => a.id), ids); // biome-ignore format: one line
		assert.deepEqual(chain.map((a) => places(a.body.elites)), [["0/1", "0/0"], ["1/0", "0/1"], ["1/0", "2/1"]]); // biome-ignore format: one line
		for (const a of chain) assert.equal(elitesError(a.body, all), undefined);
		assert.deepEqual(readArchiveChain(store, ids[0]).map((a) => a.id), [ids[0]]); // biome-ignore format: one line
		assert.deepEqual(archiveHeads(store), [ids[2]]);
		for (let r = 1; r < chain.length; r++) assert.equal(stepError(chain[r - 1].body, chain[r].body), undefined);
		const json = script(["--store", store]);
		assert.equal(json.status, 0, json.stderr);
		const printed = JSON.parse(json.stdout);
		assert.equal(printed.length, 1);
		assert.deepEqual(printed[0].map((a: { record: string; parent: string | null; round: number }) => [a.record, a.parent, a.round]), [[ids[0], null, 0], [ids[1], ids[0], 1], [ids[2], ids[1], 2]]); // biome-ignore format: a table
		assert.deepEqual(printed[0][2].elites, chain[2].body.elites);
		// One record's chain, and the store from the environment.
		const text = script([ids[1], "--text"], { PI_EMBODIED_DIRS_RECORDS: store });
		assert.equal(text.status, 0, text.stderr);
		assert.equal(text.stdout, `${chainText(chain.slice(0, 2))}\n`);
		assert.deepEqual(text.stdout.split("\n").slice(0, 3), [
			"infra/reward_loop: 2 rounds, the best 2 kept, ranked by success_rate (the highest first, the earliest on a tie)",
			`round 0 (${ids[0]}):`,
			`  1. 9  round 0 candidate 1  program ${all[1].sha256?.slice(0, 12)}  ${all[1].records?.reward}`,
		]);
		assert.equal(chainText([]), "no archive");
		// A store without one, and no store named.
		const empty = mkdtempSync(join(tmpdir(), "archive-"));
		try {
			assert.deepEqual(archiveHeads(empty), []);
			assert.equal(script(["--store", empty]).stdout, "[]\n");
			assert.equal(script(["--store", empty, "--text"]).stdout, `no archive record in ${empty}\n`);
		} finally {
			rmSync(empty, { recursive: true, force: true });
		}
		const none = script([]);
		assert.equal(none.status, 1);
		assert.match(none.stderr, /^archive: no record store: /);
		assert.match(script([ids[0], ids[1], "--store", store]).stderr, /^archive: usage: /);
	} finally {
		rmSync(store, { recursive: true, force: true });
	}
});

test("the reader refuses a chain with a broken link, and a record whose body does not hold", () => {
	const refused = (
		damage: (store: string, made: ReturnType<typeof chained>) => string | undefined,
		reason: RegExp | ((made: ReturnType<typeof chained>) => RegExp),
	) => {
		const store = mkdtempSync(join(tmpdir(), "archive-"));
		try {
			const made = chained(store);
			const from = damage(store, made) ?? made.ids[2];
			const why = reason instanceof RegExp ? reason : reason(made);
			assert.throws(() => readArchiveChain(store, from), why);
			const r = script([from, "--store", store]);
			assert.deepEqual([r.status, r.stdout], [1, ""]);
			assert.match(r.stderr.replace(/^archive: /, "Error: ").trimEnd(), why);
		} finally {
			rmSync(store, { recursive: true, force: true });
		}
	};
	// A stored record whose body `archiveRecord` would not have made: written as the store takes any record.
	const put = (store: string, b: Archive, parents: string[]) =>
		writeArtifact(store, makeArtifact("archive", b, { pipeline: "mem/archive", parents })).record;
	const read = (store: string, id: string) => readArchiveChain(store, id).at(-1)?.body as Archive;

	// The parent is gone from the store.
	refused((store, { ids }) => {
		rmSync(recordPath(store, ids[1]));
		return undefined;
	}, /^Error: archive-[0-9a-f]{16}: its parent archive-[0-9a-f]{16} is not in .*: the chain is broken$/);
	// A round after 0 with no parent, and round 0 with one.
	refused(
		(store, { ids }) => put(store, read(store, ids[2]), []).id,
		/is the archive of round 2 and has no parent: the chain is broken$/,
	);
	refused(
		(store, { ids }) => put(store, read(store, ids[0]), [ids[1]]).id,
		/is the archive of round 0 and has a parent \(archive-/,
	);
	// The parent is the archive of another round, of another k, or no archive.
	refused(
		(store, { ids }) => put(store, read(store, ids[2]), [ids[0]]).id,
		/\(round 2\) has archive-[0-9a-f]{16} as its parent, the archive of round 0, not of the round before$/,
	);
	refused(
		(store, { ids }) => put(store, { ...read(store, ids[2]), keep: 3 }, [ids[1]]).id,
		/are not of one search \(the search, k or ranking differs\)$/,
	);
	refused(
		(store, { ids }) => put(store, { ...read(store, ids[2]), search: "evo/skill" }, [ids[1]]).id,
		/are not of one search/,
	);
	// The parent ranks by another score: its order says nothing about this archive's.
	refused((store, { ids }) => {
		const b = read(store, ids[2]);
		return put(store, { ...b, ranking: { ...b.ranking, score: "mean_task_return" } }, [ids[1]]).id;
	}, /are not of one search \(the search, k or ranking differs\)$/);
	refused(
		(store, { ids, all }) => put(store, read(store, ids[2]), [all[0].records?.reward as string]).id,
		/^Error: reward-[0-9a-f]{16} is not an archive record$/,
	);
	refused(
		(store, { ids }) => put(store, read(store, ids[2]), [ids[0], ids[1]]).id,
		/has 2 parents: an archive has the one before it, or none$/,
	);
	refused((_, { all }) => all[0].records?.reward, /^Error: reward-[0-9a-f]{16} is not an archive record$/);
	// A body that does not hold, at the end of the chain or inside it.
	refused((store, { ids }) => {
		const b = read(store, ids[2]);
		return put(store, { ...b, elites: [...b.elites].reverse() }, [ids[1]]).id;
	}, /^Error: archive-[0-9a-f]{16}: elite 1 \(score 20\) ranks before elite 0 \(score 12\): the elites are not in order$/);
	refused((store, { ids }) => {
		const b = read(store, ids[1]);
		const p = put(store, { ...b, elites: [b.elites[0], { ...b.elites[1], score: null as unknown as number }] }, [
			ids[0],
		]);
		return put(store, read(store, ids[2]), [p.id]).id;
	}, /has no score: a candidate that was not trained is never an elite$/);
	// An elite's record is missing, or is the record of another program.
	refused((store, { all }) => {
		rmSync(recordPath(store, all[4].records?.reward as string));
		return undefined;
	}, /: the elite's record reward-[0-9a-f]{16} is not in /);
	refused((store, { ids, all }) => {
		const b = read(store, ids[2]);
		return put(store, { ...b, elites: [b.elites[0], { ...b.elites[1], record: all[0].records?.reward as string }] }, [
			ids[1],
		]).id;
	}, /reward-[0-9a-f]{16} is not the record of the elite's program \(its SHA-256 differs\)$/);
	// The same two in an earlier round's archive: every archive of the chain is read as the last is. Round 0's alone
	// holds candidate 0/0.
	refused(
		(store, { all }) => {
			rmSync(recordPath(store, all[0].records?.reward as string));
			return undefined;
		},
		({ ids, all }) => new RegExp(`^Error: ${ids[0]}: the elite's record ${all[0].records?.reward} is not in `),
	);
	let rechained = "";
	refused(
		(store, { ids, all }) => {
			const b = read(store, ids[0]);
			const elites = [b.elites[0], { ...b.elites[1], record: all[3].records?.reward as string }];
			rechained = put(store, { ...b, elites }, []).id;
			return put(store, read(store, ids[2]), [put(store, read(store, ids[1]), [rechained]).id]).id;
		},
		({ all }) =>
			new RegExp(`^Error: ${rechained}: ${all[3].records?.reward} is not the record of the elite's program \\(`),
	);
	// The reward loop's store has a reward record for every candidate that trained, so an elite without one did not.
	refused((store, { ids }) => {
		const b = read(store, ids[2]);
		return put(store, { ...b, elites: [b.elites[0], { ...b.elites[1], record: null }] }, [ids[1]]).id;
	}, /: round 2 candidate 1 is an elite without a reward record: infra\/reward_loop stores one for every candidate it trained$/);
	refused((store, { ids }) => {
		const b = read(store, ids[0]);
		const p0 = put(store, { ...b, elites: [{ ...b.elites[0], record: null }, b.elites[1]] }, []).id;
		return put(store, read(store, ids[2]), [put(store, read(store, ids[1]), [p0]).id]).id;
	}, /: round 0 candidate 1 is an elite without a reward record: /);
});

test("the reader refuses a round that contradicts the one before it, both ways", () => {
	const refused = (damage: (store: string, made: ReturnType<typeof chained>) => string, why: RegExp) => {
		const store = mkdtempSync(join(tmpdir(), "archive-"));
		try {
			const from = damage(store, chained(store));
			assert.throws(() => readArchiveChain(store, from), why);
			const r = script([from, "--store", store]);
			assert.deepEqual([r.status, r.stdout], [1, ""]);
			assert.match(r.stderr.replace(/^archive: /, "Error: ").trimEnd(), why);
		} finally {
			rmSync(store, { recursive: true, force: true });
		}
	};
	const put = (store: string, b: Archive, parents: string[]) =>
		writeArtifact(store, makeArtifact("archive", b, { pipeline: "mem/archive", parents })).record;
	const read = (store: string, id: string) => readArchiveChain(store, id).at(-1)?.body as Archive;
	// Round 1 kept 1/0 (20) and 0/1 (9); round 2 scored 2/0 (1) and 2/1 (12), and keeps 1/0 and 2/1.

	// A candidate the archive before had dropped is back (0/0 fell out after round 1).
	refused((store, { ids }) => {
		const b = read(store, ids[2]);
		const old = read(store, ids[0]).elites[1];
		return put(store, { ...b, elites: [b.elites[0], old] }, [ids[1]]).id;
	}, /: round 0 candidate 0 is an elite, though the archive before \(archive-[0-9a-f]{16}\) had dropped it$/);
	// An elite of an earlier round with another score than the archive before has for it.
	const differs =
		/^Error: archive-[0-9a-f]{16}: round 1 candidate 0 is not the elite the archive before \(archive-[0-9a-f]{16}\) holds \(its program, score or record differs\)$/;
	refused((store, { ids }) => {
		const b = read(store, ids[2]);
		return put(store, { ...b, elites: [{ ...b.elites[0], score: 25 }, b.elites[1]] }, [ids[1]]).id;
	}, differs);
	// With another record: the same program stored a second time, under another parent.
	refused((store, { ids, all }) => {
		const b = read(store, ids[2]);
		const again = writeArtifact(store, rewardRecord(source(1, 0), "CartPole-v1", [all[0].records?.reward as string]));
		assert.notEqual(again.record.id, b.elites[0].record);
		return put(store, { ...b, elites: [{ ...b.elites[0], record: again.record.id }, b.elites[1]] }, [ids[1]]).id;
	}, differs);
	// With another program (and so that program's record).
	refused((store, { ids, all }) => {
		const b = read(store, ids[2]);
		const other = { ...b.elites[0], sha256: all[0].sha256 as string, record: all[0].records?.reward as string };
		return put(store, { ...b, elites: [other, b.elites[1]] }, [ids[1]]).id;
	}, differs);
	// The other way. An elite of the archive before is gone though a kept one ranks after it: 1/0 (20) is not in an
	// archive that keeps 2/1 (12) and 2/0 (1).
	refused((store, { ids, all }) => {
		const b = read(store, ids[2]);
		const low = { ...b.elites[1], index: 0, score: 1, sha256: all[3].sha256 as string, record: all[3].records?.reward as string }; // biome-ignore format: one object
		return put(store, { ...b, elites: [b.elites[1], low] }, [ids[1]]).id;
	}, /: round 1 candidate 0, an elite of the archive before \(archive-[0-9a-f]{16}\), is gone, though it ranks before round 2 candidate 1, which is kept$/);
	// 0/1 (9) is gone for 2/0 (1), which ranks after it, while the first elite stayed.
	refused((store, { ids, all }) => {
		const b = read(store, ids[2]);
		const low = { ...b.elites[1], index: 0, score: 1, sha256: all[3].sha256 as string, record: all[3].records?.reward as string }; // biome-ignore format: one object
		return put(store, { ...b, elites: [b.elites[0], low] }, [ids[1]]).id;
	}, /: round 0 candidate 1, an elite of the archive before \(archive-[0-9a-f]{16}\), is gone, though it ranks before round 2 candidate 0, which is kept$/);
	// An elite is gone and nothing took its place: the archive has room for it.
	refused((store, { ids }) => {
		const b = read(store, ids[2]);
		return put(store, { ...b, elites: [b.elites[0]] }, [ids[1]]).id;
	}, /: round 0 candidate 1, an elite of the archive before \(archive-[0-9a-f]{16}\), is gone, though the archive holds 1 of the 2 it keeps$/);
});

test("the chain rule holds for the archives a search writes, and says which way a round contradicts the other", () => {
	// A program the round scored higher takes its own earlier place: 0/0 is gone from an archive with room for it.
	const again = [c(0, 0, 5), c(0, 1, 7), c(1, 0, 8, "trained", [0, 0])];
	const [r0, r1] = [0, 1].map((round) => archiveOf({ ...OF, round }, again));
	assert.deepEqual([places(r0.elites), places(r1.elites)], [["0/1", "0/0"], ["1/0", "0/1"]]); // biome-ignore format: a table
	assert.equal(stepError(r0, r1), undefined);
	// The same program scored lower, or the same, is not the elite: the earlier candidate stays.
	const lower = { ...r1, elites: [r1.elites[1], { ...r1.elites[0], score: 5 }] };
	assert.equal(archiveError(lower), undefined);
	assert.equal(
		stepError(r0, lower),
		"round 0 candidate 0, an elite of the archive before, is gone, though the archive holds 2 of the 3 it keeps",
	);
	// A search that stores no record of its candidates: the program alone differs.
	const p: Archive = { ...r0, search: "evo/skill" };
	const child: Archive = { ...r1, search: "evo/skill", elites: [r1.elites[0], { ...r1.elites[1], sha256: "0".repeat(64) }] }; // biome-ignore format: one object
	assert.equal(archiveError(child), undefined);
	assert.equal(
		stepError(p, child, "round 0's"),
		"round 0 candidate 1 is not the elite round 0's holds (its program, score or record differs)",
	);
	// Loops of every small shape: few programs (so many twice), few scores (so many ties), failures, k from 1 to 4.
	let seed = 7;
	const next = (n: number) => {
		seed = (seed * 1103515245 + 12345) % 2147483648;
		return Math.floor((seed / 2147483648) * n);
	};
	for (let loop = 0; loop < 300; loop++) {
		const keep = 1 + next(4);
		const all: Candidate[] = [];
		const rounds = 2 + next(4);
		for (let round = 0; round < rounds; round++)
			for (let index = 0; index < next(4); index++)
				all.push(
					next(5) === 0 ? c(round, index, null, "failed") : c(round, index, next(4), "trained", [0, next(6)]),
				);
		let before: Archive | null = null;
		for (let round = 0; round < rounds; round++) {
			const b = archiveOf({ ...OF, keep, round }, all);
			assert.equal(archiveError(b), undefined);
			if (before) assert.equal(stepError(before, b), undefined, JSON.stringify({ all, keep, round }));
			before = b;
		}
	}
});

test("a store with two chains, and with none: the heads are each chain's last round", () => {
	const store = mkdtempSync(join(tmpdir(), "archive-"));
	try {
		assert.deepEqual(archiveHeads(store), []);
		const first = chained(store);
		// Another loop over the same programs, two rounds long, in the same store.
		const second = chained(store, [[0, 0, 4], [0, 1, 8], [1, 0, 2]]); // biome-ignore format: a table
		assert.equal(new Set([...first.ids, ...second.ids]).size, 5);
		assert.deepEqual(archiveHeads(store).sort(), [first.ids[2], second.ids[1]].sort());
		const json = script(["--store", store]);
		assert.equal(json.status, 0, json.stderr);
		const printed = JSON.parse(json.stdout) as { record: string; elites: Elite[] }[][];
		assert.deepEqual(printed.map((chain) => chain.map((a) => a.record)).sort(), [first.ids, second.ids].sort());
		assert.deepEqual(printed.find((chain) => chain.length === 2)?.[1].elites.map((e) => e.score), [8, 4]); // biome-ignore format: one line
		const text = script(["--store", store, "--text"]);
		assert.deepEqual(
			text.stdout.trimEnd().split("\n\n").sort(),
			[first.ids[2], second.ids[1]].map((id) => chainText(readArchiveChain(store, id))).sort(),
		);
		// One chain is read alone, from any of its rounds.
		assert.deepEqual(JSON.parse(script([second.ids[1], "--store", store]).stdout).length, 1);
		assert.deepEqual(readArchiveChain(store, second.ids[1]).map((a) => a.id), second.ids); // biome-ignore format: one line
	} finally {
		rmSync(store, { recursive: true, force: true });
	}
});

test("archive.mjs --loop: the chain against the loop's account, where a failed or refused candidate is no elite", () => {
	const store = mkdtempSync(join(tmpdir(), "archive-"));
	try {
		const { ids, account } = chained(store);
		const other = chained(store, [[0, 0, 4], [0, 1, 8], [1, 0, 2]]); // biome-ignore format: a table
		let n = 0;
		/** The account with `change` applied, as a loop's directory. */
		const loop = (change: (a: Required<Account>) => void = () => {}) => {
			const dir = join(store, `loop-${n++}`);
			const copy: Required<Account> = JSON.parse(JSON.stringify(account));
			change(copy);
			mkdirSync(dir);
			writeFileSync(join(dir, "loop.json"), JSON.stringify(copy));
			return dir;
		};
		const chain = readArchiveChain(store, ids[2]);
		assert.equal(accountError(chain, account), undefined);
		// The account's own chain is the one read (the store holds another), from the directory or the file.
		const plain = script([ids[2], "--store", store]);
		const dir = loop();
		for (const given of [dir, join(dir, "loop.json")]) {
			const r = script(["--store", store, "--loop", given]);
			assert.deepEqual([r.status, r.stderr], [0, ""]);
			assert.equal(r.stdout, plain.stdout);
			assert.equal(JSON.parse(r.stdout).length, 1);
		}
		assert.equal(
			script([ids[1], "--store", store, "--loop", dir, "--text"]).stdout,
			`${chainText(chain.slice(0, 2))}\n`,
		);
		const refused = (change: (a: Required<Account>) => void, why: string, id: string | null = null) => {
			const at = loop(change);
			const r = script([...(id ? [id] : []), "--store", store, "--loop", at]);
			assert.deepEqual([r.status, r.stdout], [1, ""], why);
			assert.equal(r.stderr, `archive: ${why} (the account is ${join(at, "loop.json")})\n`);
			const copy: Required<Account> = JSON.parse(JSON.stringify(account));
			change(copy);
			assert.equal(accountError(readArchiveChain(store, id ?? ids[2]), copy), why);
		};
		const candidate = (a: Account, round: number, index: number) =>
			a.candidates.find((x) => x.round === round && x.index === index) as Candidate;
		// The archives give 0/1 its score and name the reward record of its program: from the store alone they hold.
		// The account says its training failed, or that it was refused.
		assert.equal(plain.status, 0);
		refused((a) => {
			Object.assign(candidate(a, 0, 1), { status: "failed", score: null, evaluation: null, error: "why" });
		}, `${ids[0]}: elite 0 (round 0 candidate 1) was failed: never an elite`);
		refused((a) => {
			Object.assign(candidate(a, 2, 1), { status: "refused", sha256: null, score: null, error: "why" });
		}, `${ids[2]}: elite 1 (round 2 candidate 1) was refused: never an elite`);
		refused((a) => {
			candidate(a, 1, 0).score = 21;
		}, `${ids[1]}: elite 0 (round 1 candidate 0) is not the program or the score the search recorded`);
		// A candidate the account scored above an elite, which no archive holds.
		refused((a) => {
			a.candidates.push(c(1, 1, 15));
		}, `${ids[1]}: the elites are not the search's best 2 after round 1`);
		// Another loop's chain, an account of another k, and an account that names another record or none.
		refused(() => {}, `${other.ids[0]}: the account's archive of round 0 is ${ids[0]}`, other.ids[1]);
		refused((a) => {
			a.keep = 3;
		}, `${ids[0]} keeps 2, the account 3`);
		refused((a) => {
			a.archive[1].record = null;
		}, `${ids[1]}: the account's archive of round 1 is no record`);
		refused((a) => {
			a.archive.splice(1, 1);
		}, `${ids[1]}: the account has no archive of round 1`);
		// An account that names no archive record: a loop that kept one program, or that had no store.
		const { keep: _, archive: __, ...one } = account;
		assert.equal(accountError(chain, one), `${ids[0]}: the account has no archive of round 0`);
		const none = loop((a) => {
			for (const x of a.archive) x.record = null;
		});
		const r = script(["--store", store, "--loop", none]);
		assert.deepEqual([r.status, r.stdout], [1, ""]);
		assert.equal(r.stderr, `archive: ${join(none, "loop.json")} names no archive record: the loop kept one program (--keep 1) or ran without a record store\n`); // biome-ignore format: one line
		// Not an account.
		writeFileSync(join(store, "not.json"), "{");
		writeFileSync(join(store, "other.json"), JSON.stringify({ archive: [] }));
		assert.match(
			script(["--store", store, "--loop", join(store, "not.json")]).stderr,
			/^archive: --loop: .*not\.json is not JSON: /,
		);
		assert.match(
			script(["--store", store, "--loop", join(store, "other.json")]).stderr,
			/^archive: --loop: .*other\.json is not a loop's account \(it lists no candidates\)\n$/,
		);
		assert.match(
			script(["--store", store, "--loop", join(store, "absent")]).stderr,
			/^archive: --loop: .*absent does not exist\n$/,
		);
	} finally {
		rmSync(store, { recursive: true, force: true });
	}
});
