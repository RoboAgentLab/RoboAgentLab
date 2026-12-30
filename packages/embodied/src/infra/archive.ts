/**
 * `mem/archive`: the candidates a search keeps from one round to the next, as records (./records.ts). The first
 * provider is the reward loop's top-k (`reward-loop.mjs --keep <k>`): after every round the k best programs so far
 * (the elites) are an `archive` record, and the next round's prompt carries them. The morphology search
 * (`morph.mjs --keep <k>`, ./morphology.ts) is the second: its candidates are bodies, and an elite's `sha256` is its
 * compiled model's.
 *
 * An elite is a candidate that was scored: one that was refused or whose training failed has no score and is never
 * one. The elites are ranked by the search's own rule, which for the reward loop is `bestOf`'s (./reward-loop.ts): the
 * higher score first, the earlier candidate on a tie. A program proposed twice is one elite, at its best rank, so k
 * elites are k different programs.
 *
 * An `archive` record's body is `{search, round, keep, ranking, elites}`: the module that searched, the round the
 * archive was taken after, k, the rule in words a reader can check (`ranking`), and the elites best first, each with
 * the candidate's round and index, its program's SHA-256, its score and evaluation as the search's account has them,
 * and the id of its own record when the search stored one. Its parent is the archive of the round before, none in
 * round 0, so a search's archives are a chain. The archive is the search's own selection, kept so the search can be
 * read afterwards. It is never a gate decision: nothing here proposes a revision, and the revision gate (./gate.ts)
 * takes no `archive` record as a parent or a candidate.
 *
 * The chain rule: a round's elites are the top k of the elites of the round before and the round's own candidates,
 * under the recorded ranking. A reader holds a chain to it both ways without the search's account (`stepError`): an
 * elite of an earlier round is an elite of the archive before, the same program, score and record; and an elite of
 * the archive before is absent only when the round's elites all rank before it and fill the archive, or when the
 * round scored the same program higher.
 *
 * The records alone cannot say that an elite was trained: a body that gives a refused or failed candidate a score
 * reads as any other. Two things can. The store: the reward loop stores a `reward` record for a trained candidate
 * only, so each of its elites must name one, of that program, in every round's archive. And the search's account
 * (`accountError`, the reward loop's loop.json): every elite is a trained candidate there with that program and
 * score, and each round's elites are the account's top k.
 *
 * With `population` in its body an archive is not the k best but what a scheme of ./population.ts keeps (islands,
 * MAP-Elites niches, or the k best with a softmax draw of the parent; `reward-loop.mjs --archive`). Every elite then
 * has its `place`, `keep` is the most the scheme holds, and the elites are still listed best first. The chain rule is
 * the scheme's: a niche once filled is given up only to a higher score, islands never lose their best candidate. The
 * rest of a round (which island, which parents, what migrated) follows from the seed and the candidates, and only the
 * search's account has those: `accountError` works the archive out again from it. Pareto fronts are not here: there is
 * one score.
 *
 *   node src/scripts/archive.mjs [<archive record>] --store <dir> [--loop <loop dir or loop.json>]
 */

import { type Bounds, capacity, evolve, type Grown, type Population, type Scheme, schemeError } from "./population.ts";
import {
	type Artifact,
	hasArtifact,
	type Kind,
	kindOfId,
	listArtifacts,
	makeArtifact,
	readArtifact,
} from "./records.ts";

/**
 * The most elites a search keeps. Each one is a whole program with its curve in every later prompt, and past a few
 * the prompt grows faster than what a proposer reads from it.
 */
export const KEEP_MAX = 8;

/** What the selection reads of a candidate (the reward loop's `Candidate` has these fields). */
export type Scored = {
	round: number;
	index: number;
	status: string;
	sha256: string | null;
	score: number | null;
	evaluation?: unknown;
};

export type Elite = {
	round: number;
	index: number;
	sha256: string;
	score: number;
	/** The candidate's evaluation as the search's account has it, null when the account has none. */
	evaluation: unknown;
	/** The candidate's own record (a `reward` record for the reward loop), null when the search stored none. */
	record: string | null;
	/** With a population: its island or niche. */
	place?: number;
	/** In a niche: the numbers it was placed by. */
	descriptor?: number[];
};

/**
 * The rule the elites are ordered by: the search's name for its score (the reward loop's `scoreRule`), and what
 * decides between equal ones.
 */
export type Ranking = { score: string; order: "highest_first"; ties: "earliest_first"; distinct: "sha256" };

export type Archive = {
	search: string;
	round: number;
	keep: number;
	ranking: Ranking;
	/** The scheme that kept the elites, and the range its niches were set by; without it they are the k best. */
	population?: { scheme: Scheme; bounds: Bounds | null };
	elites: Elite[];
};

/**
 * The kind of record an elite of a search names, for the searches this reader knows. The reward loop stores a `reward`
 * record for every candidate it trained and for no other, so an elite of its stored archive always names one. The
 * morphology search (./morphology.ts) does the same with an `asset` record per trained body.
 */
const ELITE_RECORD: Record<string, Kind> = { "infra/reward_loop": "reward", "evo/morphology": "asset" };
/**
 * Where such a record's body holds the digest an elite is named by (`sha256`): a reward's is of its program, a body's
 * of its compiled model.
 */
const ELITE_DIGEST: Record<string, string> = { "evo/morphology": "xml_sha256" };
const article = (kind: string) => `${/^[aeiou]/.test(kind) ? "an" : "a"} ${kind}`;

/** A whole number of elites a search may keep, 1 to KEEP_MAX; throws with the flag's name otherwise. */
export function keepCount(given: string | undefined, flag = "--keep"): number {
	if (given === undefined) return 1;
	if (!/^\d+$/.test(given) || Number(given) < 1 || Number(given) > KEEP_MAX)
		throw new Error(`${flag} must be a whole number from 1 to ${KEEP_MAX}, not ${given}`);
	return Number(given);
}

/** Whether a candidate was scored (`bestOf`'s own condition): trained, with a score and a program. */
const scored = (c: Scored): c is Scored & { sha256: string; score: number } =>
	c.status === "trained" && c.score !== null && !!c.sha256;

/**
 * The k best scored candidates, best first: the higher score, then the earlier in the list (so the first is
 * `bestOf`'s). A program that appears more than once counts once, at its best rank.
 */
export function topK<C extends Scored>(candidates: C[], k: number): C[] {
	const ranked = candidates
		.map((c, at) => ({ c, at }))
		.filter(({ c }) => scored(c))
		.sort((a, b) => (b.c.score as number) - (a.c.score as number) || a.at - b.at);
	const seen = new Set<string>();
	const out: C[] = [];
	for (const { c } of ranked) {
		if (out.length >= k) break;
		if (seen.has(c.sha256 as string)) continue;
		seen.add(c.sha256 as string);
		out.push(c);
	}
	return out;
}

/**
 * The archive after `round`: the top `keep` of the candidates up to that round. `score` names the number they are
 * ranked by; `recordOf` gives a candidate's own record id, when the search stored one.
 */
export function archiveOf<C extends Scored>(
	of: { search: string; round: number; keep: number; score: string },
	candidates: C[],
	recordOf: (c: C) => string | null = () => null,
): Archive {
	return {
		search: of.search,
		round: of.round,
		keep: of.keep,
		ranking: { score: of.score, order: "highest_first", ties: "earliest_first", distinct: "sha256" },
		elites: topK(
			candidates.filter((c) => c.round <= of.round),
			of.keep,
		).map((c) => ({
			round: c.round,
			index: c.index,
			sha256: c.sha256 as string,
			score: c.score as number,
			evaluation: c.evaluation ?? null,
			record: recordOf(c),
		})),
	};
}

/** The archive after `round` as a scheme keeps it (./population.ts). */
export function populationArchive<C extends Scored>(
	of: { search: string; round: number; score: string; scheme: Scheme },
	population: Population,
	candidates: C[],
	recordOf: (c: C) => string | null = () => null,
): Archive {
	return {
		search: of.search,
		round: of.round,
		keep: capacity(of.scheme),
		ranking: { score: of.score, order: "highest_first", ties: "earliest_first", distinct: "sha256" },
		population: { scheme: of.scheme, bounds: population.bounds },
		elites: population.members.map((m) => {
			const c = candidates.find((o) => o.round === m.round && o.index === m.index);
			return { ...m, record: c ? recordOf(c) : null };
		}),
	};
}

/** An archive as a record of `mem/archive`; `parent` is the archive of the round before, `run` the search's directory. */
export function archiveRecord(body: Archive, parent: string | null, run: string | null = null): Artifact<Archive> {
	const wrong = archiveError(body);
	if (wrong) throw new Error(`the archive of round ${body?.round}: ${wrong}`);
	return makeArtifact("archive", body, {
		pipeline: "mem/archive",
		params: { provider: body.population?.scheme.kind ?? "top_k", search: body.search, keep: body.keep },
		run,
		parents: parent ? [parent] : [],
	});
}

const isObject = (v: unknown): v is Record<string, unknown> => !!v && typeof v === "object" && !Array.isArray(v);
const isCount = (v: unknown): v is number => Number.isInteger(v) && (v as number) >= 0;
/** Whether `a` ranks before `b`: the higher score, then the earlier round and index. */
const before = (a: Elite, b: Elite) =>
	a.score > b.score || (a.score === b.score && (a.round < b.round || (a.round === b.round && a.index < b.index)));

/**
 * What is wrong with an archive's body, or undefined: its fields, no more elites than `keep`, every elite a scored
 * candidate of a round up to the archive's, none twice, the order the ranking states, and an elite's record of the
 * kind its search stores.
 */
export function archiveError(body: unknown): string | undefined {
	if (!isObject(body)) return "not an object";
	if (typeof body.search !== "string" || !body.search) return "search is not a module's name";
	if (!isCount(body.round)) return "round is not a count";
	const scheme = (body.population as Archive["population"])?.scheme;
	if (body.population !== undefined) {
		const wrong = schemeError(scheme);
		if (wrong) return `population: ${wrong}`;
		if (body.keep !== capacity(scheme as Scheme))
			return `keep is ${body.keep}, not the ${capacity(scheme as Scheme)} its population holds`;
		const bounds = (body.population as Archive["population"])?.bounds;
		const fits =
			Array.isArray(bounds) &&
			bounds.length === (scheme as Scheme).descriptors?.length &&
			bounds.every((b) => Array.isArray(b) && b.length === 2 && b.every((x) => Number.isFinite(x)) && b[0] <= b[1]);
		if (bounds !== null && !fits) return "population: bounds are not a range per descriptor";
	} else if (!isCount(body.keep) || body.keep < 1 || body.keep > KEEP_MAX)
		return `keep is not a whole number from 1 to ${KEEP_MAX}`;
	const r = body.ranking;
	if (
		!isObject(r) ||
		typeof r.score !== "string" ||
		!r.score ||
		r.order !== "highest_first" ||
		r.ties !== "earliest_first" ||
		r.distinct !== "sha256"
	)
		return "ranking is not a rule this reader knows (the highest score first, the earliest on a tie, each program once)";
	if (!Array.isArray(body.elites)) return "elites is not a list";
	if (body.elites.length > (body.keep as number))
		return `it holds ${body.elites.length} elites, more than the ${body.keep} it keeps`;
	const elites = body.elites as Elite[];
	for (const [i, e] of elites.entries()) {
		const at = `elite ${i}`;
		if (!isObject(e) || !isCount(e.round) || !isCount(e.index))
			return `${at} does not name a candidate (round, index)`;
		// A refused or failed candidate has no score in the search's account, and one never proposed has no program.
		if (typeof e.score !== "number" || !Number.isFinite(e.score))
			return `${at} (round ${e.round} candidate ${e.index}) has no score: a candidate that was not trained is never an elite`;
		if (typeof e.sha256 !== "string" || !/^[0-9a-f]{64}$/.test(e.sha256))
			return `${at} (round ${e.round} candidate ${e.index}) names no program (sha256)`;
		if (e.record !== null && !(typeof e.record === "string" && kindOfId(e.record)))
			return `${at}: record is neither null nor a record id`;
		const kind = ELITE_RECORD[body.search];
		if (e.record !== null && kind && kindOfId(e.record) !== kind)
			return `${at}: ${e.record} is not ${article(kind)} record, which an elite of ${body.search} names`;
		if (!("evaluation" in e)) return `${at} has no evaluation field (null when the search kept none)`;
		if (e.round > body.round)
			return `${at} is a candidate of round ${e.round}, after the archive's round ${body.round}`;
		const twin = elites
			.slice(0, i)
			.find((o) => o.sha256 === e.sha256 || (o.round === e.round && o.index === e.index));
		if (twin) return `${at} (round ${e.round} candidate ${e.index}) is in the archive twice`;
		const place = scheme && placeError(scheme, e, elites.slice(0, i));
		if (place) return `${at} (round ${e.round} candidate ${e.index}) ${place}`;
		if (i > 0 && !before(elites[i - 1], e))
			return `${at} (score ${e.score}) ranks before elite ${i - 1} (score ${elites[i - 1].score}): the elites are not in order`;
	}
	return undefined;
}

/** What is wrong with where a population's elite stands, given the ones listed before it. */
function placeError(s: Scheme, e: Elite, others: Elite[]): string | undefined {
	const places = s.kind === "islands" ? s.set.islands : s.kind === "cells" ? s.set.niches : 1;
	if (!isCount(e.place) || e.place >= places) return `has no place in its population of ${places}`;
	const there = others.filter((o) => o.place === e.place).length;
	if (s.kind === "cells" && there) return `is the second elite of niche ${e.place}`;
	if (s.kind === "islands" && there >= s.set.size) return `is one more than the ${s.set.size} island ${e.place} holds`;
	if (
		s.kind === "cells" &&
		!(
			Array.isArray(e.descriptor) &&
			e.descriptor.length === s.descriptors?.length &&
			e.descriptor.every(Number.isFinite)
		)
	)
		return "has no number for every descriptor";
	return undefined;
}

/**
 * What is wrong with an archive given the search's own account of its candidates, or undefined: every elite must be a
 * scored candidate there with that program and score, and the elites must be the account's top `keep`.
 */
export function elitesError(body: Archive, candidates: Scored[]): string | undefined {
	for (const [i, e] of body.elites.entries()) {
		const c = candidates.find((o) => o.round === e.round && o.index === e.index);
		const at = `elite ${i} (round ${e.round} candidate ${e.index})`;
		if (!c) return `${at} is not a candidate of the search`;
		if (!scored(c)) return `${at} was ${c.status === "trained" ? "not scored" : c.status}: never an elite`;
		if (c.sha256 !== e.sha256 || c.score !== e.score)
			return `${at} is not the program or the score the search recorded`;
	}
	if (body.population) {
		let own: Population;
		try {
			own = evolve(body.population.scheme, candidates as Grown[], body.round);
		} catch (e) {
			return e instanceof Error ? e.message : String(e);
		}
		const said = (m: Elite) => [m.round, m.index, m.place, m.descriptor ?? null];
		if (
			JSON.stringify(own.members.map(said)) !== JSON.stringify(body.elites.map(said)) ||
			JSON.stringify(own.bounds) !== JSON.stringify(body.population.bounds)
		)
			return `the elites are not the population the account's candidates make up to round ${body.round}`;
		return undefined;
	}
	const own = topK(
		candidates.filter((c) => c.round <= body.round),
		body.keep,
	);
	if (
		own.length !== body.elites.length ||
		own.some((c, i) => c.round !== body.elites[i].round || c.index !== body.elites[i].index)
	)
		return `the elites are not the search's best ${body.keep} after round ${body.round}`;
	return undefined;
}

/** The search's own account of what it kept, as the reward loop's loop.json has it (./reward-loop.ts `Loop`). */
export type Account = {
	keep?: number;
	/** The scheme of --archive, when the search had one. */
	population?: Scheme;
	candidates: Scored[];
	archive?: { round: number; elites: string[]; record: string | null }[];
};

/**
 * What is wrong with a chain given the search's account, or undefined. Every archive must be the record the account
 * names for its round, of the account's k, and hold against the account's candidates (`elitesError`): this is what
 * refuses an elite that was refused or failed, which the records alone cannot.
 */
export function accountError(chain: Artifact<Archive>[], account: Account): string | undefined {
	for (const a of chain) {
		const named = account.archive?.find((o) => o.round === a.body.round);
		if (!named) return `${a.id}: the account has no archive of round ${a.body.round}`;
		if (named.record !== a.id)
			return `${a.id}: the account's archive of round ${a.body.round} is ${named.record ?? "no record"}`;
		if (JSON.stringify(a.body.population?.scheme) !== JSON.stringify(account.population))
			return `${a.id} is not of the population the account names`;
		if (!account.population && a.body.keep !== account.keep)
			return `${a.id} keeps ${a.body.keep}, the account ${account.keep ?? 1}`;
		const wrong = elitesError(a.body, account.candidates);
		if (wrong) return `${a.id}: ${wrong}`;
	}
	return undefined;
}

/**
 * What is wrong with a round's archive `c` given the archive of the round before `p`, or undefined: the chain rule,
 * both ways. `c`'s elites must be the top k of `p`'s elites and the round's own candidates, so an elite of an earlier
 * round is one of `p`'s unchanged, and an elite of `p` is absent only when it was outranked. Both bodies hold
 * (`archiveError`) and are of one search, k and ranking; `parent` is how a message names `p`.
 */
export function stepError(p: Archive, c: Archive, parent = "the archive before"): string | undefined {
	const place = (e: Elite) => `round ${e.round} candidate ${e.index}`;
	const same = (a: Elite, b: Elite) => a.round === b.round && a.index === b.index;
	const kind = c.population?.scheme.kind;
	for (const e of c.elites) {
		if (e.round === c.round) continue;
		const was = p.elites.find((o) => same(o, e));
		if (!was) return `${place(e)} is an elite, though ${parent} had dropped it`;
		if (was.sha256 !== e.sha256 || was.score !== e.score || was.record !== e.record)
			return `${place(e)} is not the elite ${parent} holds (its program, score or record differs)`;
		// Only a migration moves a candidate, and only islands have one.
		if (
			kind !== "islands" &&
			(was.place !== e.place || JSON.stringify(was.descriptor) !== JSON.stringify(e.descriptor))
		)
			return `${place(e)} is not where ${parent} holds it`;
	}
	if (kind === "cells") {
		for (const o of p.elites) {
			const now = c.elites.find((e) => e.place === o.place);
			if (!now || !(same(now, o) || now.score > o.score))
				return `niche ${o.place} has lost ${place(o)}, an elite of ${parent}, to no higher score`;
		}
		return undefined;
	}
	if (kind === "islands") {
		if (p.elites.length && !(c.elites[0]?.score >= p.elites[0].score))
			return `${place(p.elites[0])}, the best of ${parent}, is gone, though no island gives up its best to a lower score`;
		return undefined;
	}
	for (const o of p.elites) {
		if (c.elites.some((e) => same(e, o))) continue;
		// A program counts once, at its best rank: the round scored this one higher, and that candidate is the elite.
		if (c.elites.some((e) => e.sha256 === o.sha256 && before(e, o))) continue;
		if (c.elites.length < c.keep)
			return `${place(o)}, an elite of ${parent}, is gone, though the archive holds ${c.elites.length} of the ${c.keep} it keeps`;
		const worse = c.elites.find((e) => before(o, e));
		if (worse)
			return `${place(o)}, an elite of ${parent}, is gone, though it ranks before ${place(worse)}, which is kept`;
	}
	return undefined;
}

/**
 * The chain that ends at the archive record `id`, round 0 first. Refused: a record that is no archive or whose body
 * does not hold; in any round's archive, an elite of a search that stores its candidates' records (`ELITE_RECORD`)
 * without one, and an elite whose record is not in the store or is of another program; a broken link (a parent that
 * is missing, is no archive, is not the round before, or is of another search, k or ranking; a round after 0 without
 * a parent, or round 0 with one); and a round that contradicts the one before it (`stepError`).
 */
export function readArchiveChain(store: string, id: string): Artifact<Archive>[] {
	const chain: Artifact<Archive>[] = [];
	let at: string | null = id;
	while (at !== null) {
		if (kindOfId(at) !== "archive") throw new Error(`${at} is not an archive record`);
		const a: Artifact<Archive> = readArtifact<Archive>(store, at);
		const wrong = archiveError(a.body);
		if (wrong) throw new Error(`${at}: ${wrong}`);
		for (const e of a.body.elites) {
			if (e.record === null) {
				// The store an archive is in is the search's own: a candidate it trained has its record there.
				if (ELITE_RECORD[a.body.search])
					throw new Error(
						`${at}: round ${e.round} candidate ${e.index} is an elite without ${article(ELITE_RECORD[a.body.search])} record: ${a.body.search} stores one for every candidate it trained`,
					);
				continue;
			}
			if (!hasArtifact(store, e.record)) throw new Error(`${at}: the elite's record ${e.record} is not in ${store}`);
			const field = ELITE_DIGEST[a.body.search] ?? "sha256";
			const named = (readArtifact(store, e.record).body as Record<string, unknown> | null)?.[field];
			if (named !== e.sha256)
				throw new Error(`${at}: ${e.record} is not the record of the elite's program (its SHA-256 differs)`);
		}
		const child = chain[0];
		if (child) {
			const [c, p] = [child.body, a.body];
			if (p.round !== c.round - 1)
				throw new Error(
					`${child.id} (round ${c.round}) has ${at} as its parent, the archive of round ${p.round}, not of the round before`,
				);
			if (
				p.search !== c.search ||
				p.keep !== c.keep ||
				JSON.stringify(p.ranking) !== JSON.stringify(c.ranking) ||
				JSON.stringify(p.population?.scheme) !== JSON.stringify(c.population?.scheme) ||
				// The niches are set once, by the first scored round.
				(p.population?.bounds && JSON.stringify(p.population.bounds) !== JSON.stringify(c.population?.bounds))
			)
				throw new Error(
					`${child.id} and its parent ${at} are not of one search (the search, k${c.population || p.population ? ", population" : ""} or ranking differs)`,
				);
			const step = stepError(p, c, `the archive before (${at})`);
			if (step) throw new Error(`${child.id}: ${step}`);
		}
		chain.unshift(a);
		if (a.parents.length > 1)
			throw new Error(`${at} has ${a.parents.length} parents: an archive has the one before it, or none`);
		const parent: string | null = a.parents[0] ?? null;
		if (parent === null && a.body.round !== 0)
			throw new Error(`${at} is the archive of round ${a.body.round} and has no parent: the chain is broken`);
		if (parent !== null && a.body.round === 0)
			throw new Error(`${at} is the archive of round 0 and has a parent (${parent})`);
		if (parent !== null && !hasArtifact(store, parent))
			throw new Error(`${at}: its parent ${parent} is not in ${store}: the chain is broken`);
		at = parent;
	}
	return chain;
}

/** The archives of a store that no other archive has as its parent: the last round of every chain, oldest first. */
export function archiveHeads(store: string): string[] {
	const all = listArtifacts(store, "archive");
	const parents = new Set(all.flatMap((a) => a.parents));
	return all.filter((a) => !parents.has(a.id)).map((a) => a.id);
}

/** A chain in a few lines, for a terminal. */
export function chainText(chain: Artifact<Archive>[]): string {
	const last = chain.at(-1);
	if (!last) return "no archive";
	const b = last.body;
	const lines = [
		`${b.search}: ${chain.length} rounds, ${b.population ? `${b.population.scheme.kind} of at most ${b.keep}` : `the best ${b.keep}`} kept, ranked by ${b.ranking.score} (the highest first, the earliest on a tie)`,
	];
	for (const a of chain) {
		lines.push(`round ${a.body.round} (${a.id}): ${a.body.elites.length ? "" : "no elite"}`.trimEnd());
		for (const [i, e] of a.body.elites.entries())
			lines.push(
				`  ${i + 1}. ${e.score}  round ${e.round} candidate ${e.index}  program ${e.sha256.slice(0, 12)}${b.population && b.population.scheme.kind !== "softmax" ? `  ${b.population.scheme.kind === "cells" ? "niche" : "island"} ${e.place}` : ""}${e.record ? `  ${e.record}` : ""}`,
			);
	}
	return lines.join("\n");
}
