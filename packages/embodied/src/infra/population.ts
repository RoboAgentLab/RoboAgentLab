/**
 * The archives of `mem/archive` that are more than the k best (./archive.ts `topK`): what a search keeps between rounds,
 * and from which kept candidates it proposes the next one. `reward-loop.mjs --archive <scheme>` uses them.
 *
 * - `islands` (REvolve_2024, `evolutionary_utils/entities.py` at eee636b, MIT): separate populations. Round 0 puts each
 *   candidate on a random island. Later an island is drawn by the softmax of its mean score and its parents by the
 *   softmax of theirs: one for a mutation, two for a crossover. The child joins that island when it scores at least
 *   the island's mean, and an island over its size drops its lowest. With probability `migration` a round ends in a
 *   reset: the weaker half of the islands (by their best) keep only their best and each receives one member, not the
 *   best, of a stronger island.
 * - `cells` (TacEvo, cfcd336: described here from its behaviour, no code taken): MAP-Elites. A candidate's
 *   descriptors, numbers of its training, are scaled by the first scored round's range (5% wider on each side) and
 *   clipped; the unit cube is split into niches around centroids (CVT) and each niche keeps the best candidate that
 *   fell in it. Parents are drawn evenly from the `top` best elites.
 * - `softmax` (AgentCanvas, 086e119, Apache-2.0): the k best, as `--keep` has it, with one parent drawn from
 *   `mix`/k + (1 - `mix`) x softmax(`alpha` x score x `scale`).
 *
 * Every draw is seeded by the search's seed, the round and the candidate, and by nothing else, so the archive after
 * any round follows from the account of the candidates (`evolve`): a reader checks it by doing it again
 * (./archive.ts `accountError`).
 */

import { createHash } from "node:crypto";
import type { Elite, Scored } from "./archive.ts";

export const SCHEMES = {
	islands: { islands: 4, size: 8, crossover: 0.5, migration: 0.3, temperature: 1 },
	cells: { niches: 25, crossover: 0.15, top: 3, margin: 0.05 },
	softmax: { keep: 4, alpha: 0.2, mix: 0.3, scale: 100 },
} as const satisfies Record<string, Record<string, number>>;
export type SchemeKind = keyof typeof SCHEMES;

/** What a scheme's numbers may be: [lowest, highest, whole]. */
const RANGES: Record<string, [number, number, boolean]> = {
	islands: [1, 16, true],
	size: [1, 32, true],
	crossover: [0, 1, false],
	migration: [0, 1, false],
	temperature: [1e-6, 1e6, false],
	niches: [2, 256, true],
	top: [1, 32, true],
	margin: [0, 1, false],
	keep: [1, 8, true],
	alpha: [0, 1e6, false],
	mix: [0, 1, false],
	scale: [1e-6, 1e6, false],
};

export type Scheme = {
	kind: SchemeKind;
	/** The scheme's numbers, every one of them. */
	set: Record<string, number>;
	/** The numbers a candidate is placed by (`cells`): names of `describeTraining`. */
	descriptors?: string[];
	seed: number;
};

/** A kept candidate, and where: its island or its niche (0 for `softmax`). */
export type Member = Elite & { place: number; descriptor?: number[] };
export type Bounds = [number, number][];
export type Population = { members: Member[]; bounds: Bounds | null };
/** How a candidate came to be: from nothing, one parent or two, and the island it was made for (null elsewhere). */
export type Origin = { operator: "new" | "mutation" | "crossover"; parents: string[]; place: number | null };
/** What a population reads of a candidate. */
export type Grown = Scored & { origin?: Origin; descriptor?: number[] | null };

export const EMPTY: Population = { members: [], bounds: null };

/** The scheme `--archive` names (`islands`, `softmax`, `cells:<descriptor>,<descriptor>`) with `--archive-set`'s numbers. */
export function parseScheme(given: string, sets: string[], seed: number): Scheme {
	const [kind, ...rest] = given.split(":");
	if (!Object.hasOwn(SCHEMES, kind))
		throw new Error(`--archive is islands, softmax or cells:<descriptor>[,<descriptor>], not ${given}`);
	const set: Record<string, number> = { ...SCHEMES[kind as SchemeKind] };
	for (const s of sets) {
		const m = /^([a-z]+)=(-?[\d.]+(?:e-?\d+)?)$/.exec(s);
		if (!m) throw new Error(`--archive-set ${s}: expected <name>=<number>`);
		if (!Object.hasOwn(set, m[1]))
			throw new Error(`--archive-set ${m[1]}: ${kind} has ${Object.keys(set).join(", ")}`);
		set[m[1]] = Number(m[2]);
	}
	const scheme: Scheme = { kind: kind as SchemeKind, set, seed };
	const names = rest.join(":").split(",").filter(Boolean);
	if (kind === "cells") scheme.descriptors = names;
	else if (rest.length) throw new Error(`--archive ${kind} takes no descriptors, not ${rest.join(":")}`);
	const wrong = schemeError(scheme);
	if (wrong) throw new Error(`--archive ${given}: ${wrong}`);
	return scheme;
}

/** What is wrong with a scheme, or undefined. */
export function schemeError(s: unknown): string | undefined {
	const v = s as Scheme;
	if (!v || typeof v !== "object" || typeof v.kind !== "string" || !Object.hasOwn(SCHEMES, v.kind))
		return "no scheme this reader knows (islands, cells, softmax)";
	if (!Number.isInteger(v.seed) || v.seed < 0) return "seed is not a count";
	const names = Object.keys(SCHEMES[v.kind]);
	if (!v.set || typeof v.set !== "object" || Object.keys(v.set).sort().join() !== [...names].sort().join())
		return `${v.kind} has the numbers ${names.join(", ")}`;
	for (const n of names) {
		const [low, high, whole] = RANGES[n];
		const x = v.set[n];
		if (typeof x !== "number" || !(x >= low && x <= high) || (whole && !Number.isInteger(x)))
			return `${n} is a ${whole ? "whole " : ""}number from ${low} to ${high}, not ${x}`;
	}
	if (v.kind === "cells") {
		const d = v.descriptors;
		if (!Array.isArray(d) || d.length < 1 || d.length > 4 || new Set(d).size !== d.length)
			return "cells take 1 to 4 different descriptors";
		if (!d.every((n) => typeof n === "string" && /^[A-Za-z_][\w.]*$/.test(n)))
			return "a descriptor is a name like mean_length or terms.<name>";
	} else if (v.descriptors !== undefined) return `${v.kind} takes no descriptors`;
	return undefined;
}

/** The most candidates a scheme keeps. */
export const capacity = (s: Scheme) =>
	s.kind === "islands" ? s.set.islands * s.set.size : s.kind === "cells" ? s.set.niches : s.set.keep;

// --- draws

/** Numbers in [0, 1) that `parts` alone decide (mulberry32 from their SHA-256). */
export function draws(...parts: (string | number)[]): () => number {
	let a = createHash("sha256").update(parts.join("/")).digest().readUInt32LE(0);
	return () => {
		a = (a + 0x6d2b79f5) | 0;
		let t = Math.imul(a ^ (a >>> 15), 1 | a);
		t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
		return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
	};
}

export function softmax(scores: number[], temperature = 1): number[] {
	const top = Math.max(...scores);
	const e = scores.map((s) => Math.exp((s - top) / temperature));
	const sum = e.reduce((a, b) => a + b, 0);
	return e.map((x) => x / sum);
}

/** An index drawn by weight; the weights need not add up to 1. */
export function pick(weights: number[], random: () => number): number {
	const sum = weights.reduce((a, b) => a + b, 0);
	if (!(sum > 0)) throw new Error("nothing has a weight to be drawn by");
	let at = random() * sum;
	for (const [i, w] of weights.entries()) {
		at -= w;
		if (at < 0 && w > 0) return i;
	}
	return weights.findLastIndex((w) => w > 0);
}

/** `n` different items, each drawn by the softmax of what is left. */
function pickSome<T>(items: T[], n: number, weigh: (left: T[]) => number[], random: () => number): T[] {
	const left = [...items];
	const out: T[] = [];
	while (out.length < n && left.length) out.push(...left.splice(pick(weigh(left), random), 1));
	return out;
}

const mean = (v: number[]) => v.reduce((a, b) => a + b, 0) / v.length;
const ranked = (m: Member[]) => [...m].sort((a, b) => b.score - a.score || a.round - b.round || a.index - b.index || 0);
const islandsOf = (p: Population, n: number) =>
	Array.from({ length: n }, (_, i) => p.members.filter((m) => m.place === i));

/** Where candidate `index` of `round` comes from, given the archive the round began with. */
export function originOf(s: Scheme, p: Population, round: number, index: number): Origin {
	const random = draws(s.seed, round, index, "origin");
	const from = (parents: Member[], place: number | null): Origin => ({
		operator: parents.length > 1 ? "crossover" : "mutation",
		parents: parents.map((m) => m.sha256),
		place,
	});
	if (s.kind === "islands") {
		const all = islandsOf(p, s.set.islands).map((members, place) => ({ members, place }));
		if (!p.members.length) return { operator: "new", parents: [], place: Math.floor(random() * s.set.islands) };
		let need = random() < s.set.crossover ? 2 : 1;
		// REvolve draws islands until one is large enough: the draw among those that are.
		let able = all.filter((i) => i.members.length >= need);
		if (!able.length) {
			need = 1;
			able = all.filter((i) => i.members.length);
		}
		const chosen =
			able[
				pick(softmax(able.map((i) => mean(i.members.map((m) => m.score))), s.set.temperature), random) // biome-ignore format: one draw
			];
		const weigh = (left: Member[]) => softmax(left.map((m) => m.score), s.set.temperature); // biome-ignore format: one line
		return from(pickSome(ranked(chosen.members), need, weigh, random), chosen.place);
	}
	if (!p.members.length) return { operator: "new", parents: [], place: null };
	const best = ranked(p.members);
	if (s.kind === "cells") {
		const need = random() < s.set.crossover ? 2 : 1;
		return from(
			pickSome(best.slice(0, s.set.top), need, (left) => left.map(() => 1), random),
			null,
		);
	}
	const soft = softmax(best.map((m) => s.set.alpha * m.score * s.set.scale));
	return from(
		[
			best[
				pick(
					soft.map((w) => s.set.mix / best.length + (1 - s.set.mix) * w),
					random,
				)
			],
		],
		null,
	);
}

// --- niches

const niches = new Map<string, number[][]>();
/** `k` centroids of the unit cube (CVT): Lloyd's algorithm on 4,000 even draws, the same for the same k and dimension. */
export function centroids(k: number, dim: number): number[][] {
	const key = `${k}/${dim}`;
	const had = niches.get(key);
	if (had) return had;
	const random = draws("cvt", k, dim);
	const points = Array.from({ length: 4000 }, () => Array.from({ length: dim }, random));
	let at = points.slice(0, k);
	for (let i = 0; i < 40; i++) {
		const sums = at.map(() => ({ n: 0, v: new Array<number>(dim).fill(0) }));
		for (const p of points) {
			const s = sums[nearest(at, p)];
			s.n++;
			for (let d = 0; d < dim; d++) s.v[d] += p[d];
		}
		at = at.map((c, j) => (sums[j].n ? sums[j].v.map((x) => x / sums[j].n) : c));
	}
	niches.set(key, at);
	return at;
}

function nearest(centres: number[][], p: number[]): number {
	let best = 0;
	let least = Number.POSITIVE_INFINITY;
	for (const [i, c] of centres.entries()) {
		let d = 0;
		for (let k = 0; k < c.length; k++) d += (c[k] - p[k]) ** 2;
		if (d < least) [best, least] = [i, d];
	}
	return best;
}

/** The niche a descriptor falls in: 0.5 where the first round had no range, clipped where it is outside it. */
export function nicheOf(s: Scheme, bounds: Bounds, descriptor: number[]): number {
	const unit = descriptor.map((x, i) => {
		const [low, high] = bounds[i];
		return high > low ? Math.min(1, Math.max(0, (x - low) / (high - low))) : 0.5;
	});
	return nearest(centroids(s.set.niches, unit.length), unit);
}

/** The numbers of a training a candidate can be placed by: its evaluation's, and `terms.<name>` of its last curve point. */
export function describeTraining(t: {
	evaluation: object;
	curve?: { terms?: Record<string, number> }[];
	checker?: { checker_rate: number } | null;
}): Record<string, number> {
	const out: Record<string, number> = {};
	const add = (k: string, v: unknown) => {
		if (typeof v === "number" && Number.isFinite(v)) out[k] = v;
	};
	for (const [k, v] of Object.entries(t.evaluation)) add(k, v);
	add("checker_rate", t.checker?.checker_rate);
	for (const [k, v] of Object.entries(t.curve?.at(-1)?.terms ?? {})) add(`terms.${k}`, v);
	return out;
}

// --- a round

/** The archive after `round`, from the one before it and the round's candidates in their order. */
export function step(s: Scheme, before: Population, round: number, given: Grown[]): Population {
	const next: Population = { members: [...before.members], bounds: before.bounds };
	const scored = given.filter((c) => c.round === round && c.status === "trained" && c.score !== null && c.sha256);
	const member = (c: Grown, place: number): Member => ({
		round: c.round,
		index: c.index,
		sha256: c.sha256 as string,
		score: c.score as number,
		evaluation: c.evaluation ?? null,
		record: null,
		place,
		...(s.kind === "cells" ? { descriptor: c.descriptor as number[] } : {}),
	});
	const twin = (c: Grown) => next.members.some((m) => m.sha256 === c.sha256);
	if (s.kind === "softmax") {
		for (const c of scored) if (!twin(c)) next.members.push(member(c, 0));
		next.members = ranked(next.members).slice(0, s.set.keep);
		return next;
	}
	if (s.kind === "cells") {
		const placed = scored.filter((c) => c.descriptor);
		if (!next.bounds && placed.length)
			next.bounds = (s.descriptors as string[]).map((_, i) => {
				const v = placed.map((c) => (c.descriptor as number[])[i]);
				const [low, high] = [Math.min(...v), Math.max(...v)];
				return [low - s.set.margin * (high - low), high + s.set.margin * (high - low)];
			});
		for (const c of placed) {
			if (twin(c)) continue;
			const place = nicheOf(s, next.bounds as Bounds, c.descriptor as number[]);
			const had = next.members.find((m) => m.place === place);
			// The elite stays until it is beaten.
			if (had && !((c.score as number) > had.score)) continue;
			next.members = [...next.members.filter((m) => m !== had), member(c, place)];
		}
		next.members = ranked(next.members);
		return next;
	}
	const islands = islandsOf(before, s.set.islands);
	const averages = islands.map((i) => (i.length ? mean(i.map((m) => m.score)) : null));
	for (const c of scored) {
		if (twin(c)) continue;
		const place = c.origin?.place;
		if (!Number.isInteger(place) || !islands[place as number]) continue;
		const least = averages[place as number];
		if (least !== null && (c.score as number) < least) continue;
		islands[place as number].push(member(c, place as number));
		next.members = islands.flat();
	}
	let kept = islands.map((i) => ranked(i).slice(0, s.set.size));
	const random = draws(s.seed, round, "migration");
	if (round > 0 && s.set.islands > 1 && random() < s.set.migration) kept = migrate(kept, s, random);
	next.members = ranked(kept.flat());
	return next;
}

/** REvolve's reset: the weaker half keep their best, and each receives a member, not the best, of a stronger island. */
function migrate(islands: Member[][], s: Scheme, random: () => number): Member[][] {
	const order = islands
		.map((m, i) => ({ i, best: m.length ? m[0].score : Number.NEGATIVE_INFINITY }))
		.sort((a, b) => a.best - b.best || a.i - b.i)
		.map((x) => x.i);
	const weak = order.slice(0, Math.floor(order.length / 2));
	const out = islands.map((m, i) => (weak.includes(i) ? m.slice(0, 1) : m));
	for (const w of weak) {
		const from = order.filter((i) => !weak.includes(i) && out[i].length > 1);
		if (!from.length) break;
		const donor = from[Math.floor(random() * from.length)];
		const rest = out[donor].slice(1);
		const moved = rest[pick(softmax(rest.map((m) => m.score), s.set.temperature), random)]; // biome-ignore format: one draw
		out[donor] = out[donor].filter((m) => m !== moved);
		out[w] = ranked([...out[w], { ...moved, place: w }]);
	}
	return out;
}

/**
 * The archive after `round`, from the search's candidates alone. Throws when a candidate's `origin` is not the one
 * the scheme draws: it was then not proposed from this archive.
 */
export function evolve(s: Scheme, candidates: Grown[], round: number): Population {
	let p = EMPTY;
	for (let r = 0; r <= round; r++) {
		for (const c of candidates.filter((o) => o.round === r)) {
			const own = originOf(s, p, r, c.index);
			if (JSON.stringify(c.origin) !== JSON.stringify(own))
				throw new Error(`round ${r} candidate ${c.index} was not proposed from the parents this archive draws`);
		}
		p = step(s, p, r, candidates);
	}
	return p;
}
