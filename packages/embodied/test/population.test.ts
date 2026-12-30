/** The archives that are more than the k best (src/infra/population.ts) and their records (src/infra/archive.ts). */
import assert from "node:assert/strict";
import { createHash } from "node:crypto";
import test from "node:test";
import {
	type Account,
	accountError,
	archiveError,
	archiveRecord,
	elitesError,
	populationArchive,
	stepError,
} from "../src/infra/archive.ts";
import {
	capacity,
	centroids,
	describeTraining,
	draws,
	EMPTY,
	evolve,
	type Grown,
	nicheOf,
	originOf,
	type Population,
	parseScheme,
	pick,
	type Scheme,
	softmax,
	step,
} from "../src/infra/population.ts";

const sha = (s: string) => createHash("sha256").update(s).digest("hex");
const of = (kind: string, sets: string[] = [], seed = 0) => parseScheme(kind, sets, seed);
const share = (n: number, f: (i: number) => boolean) => {
	let yes = 0;
	for (let i = 0; i < n; i++) if (f(i)) yes++;
	return yes / n;
};
const near = (a: number, b: number, by = 0.04) => assert.ok(Math.abs(a - b) < by, `${a} is not near ${b}`);

/** A search of `rounds` x 6 candidates with made-up scores, each from its draw, as the loop makes it. */
function grow(s: Scheme, rounds: number) {
	const all: Grown[] = [];
	const pops: Population[] = [];
	let p = EMPTY;
	for (let r = 0; r < rounds; r++) {
		const random = draws("scores", s.seed, r);
		for (let k = 0; k < 6; k++) {
			const status = k === 5 ? "failed" : "trained";
			const score = status === "failed" ? null : Math.round(100 * random()) / 10 + r;
			const descriptor = s.kind === "cells" ? { descriptor: status === "failed" ? null : [random(), 5 * random()] } : {}; // biome-ignore format: one line
			all.push({ round: r, index: k, status, sha256: sha(`${r}/${k}`), score, origin: originOf(s, p, r, k), ...descriptor }); // biome-ignore format: one line
		}
		p = step(s, p, r, all);
		pops.push(p);
	}
	return { all, pops };
}
const body = (s: Scheme, p: Population, all: Grown[], round: number) =>
	populationArchive({ search: "infra/reward_loop", round, score: "mean_task_return", scheme: s }, p, all);

test("a scheme is its kind and all its numbers; one that is not is refused", () => {
	const s = of("islands", ["size=3"], 7);
	assert.deepEqual(s, { kind: "islands", set: { islands: 4, size: 3, crossover: 0.5, migration: 0.3, temperature: 1 }, seed: 7 }); // biome-ignore format: one line
	assert.equal(capacity(s), 12);
	assert.equal(capacity(of("cells:mean_length")), 25);
	assert.equal(capacity(of("softmax")), 4);
	for (const [kind, sets, why] of [
		["grid", [], /islands, softmax or cells/],
		["islands:x", [], /takes no descriptors/],
		["cells", [], /1 to 4 different descriptors/],
		["cells:a,a", [], /1 to 4 different descriptors/],
		["cells:a b", [], /a descriptor is a name/],
		["islands", ["niches=3"], /islands has islands, size/],
		["islands", ["size=1.5"], /size is a whole number from 1 to 32, not 1.5/],
		["islands", ["migration=2"], /migration is a number from 0 to 1/],
		["islands", ["size"], /expected <name>=<number>/],
		["constructor", [], /islands, softmax or cells/],
	] as const)
		assert.throws(() => of(kind, [...sets]), why);
});

test("draws are the same for the same parts, and follow the weights", () => {
	const [a, b] = [draws(1, 2, "x"), draws(1, 2, "x")];
	assert.deepEqual([a(), a()], [b(), b()]);
	assert.notEqual(draws(1, 2, "x")(), draws(1, 3, "x")());
	near(softmax([0, Math.log(3)])[1], 0.75, 1e-9);
	near(softmax([1e6, 1e6 + 1], 1)[1], Math.E / (1 + Math.E), 1e-9);
	const random = draws("weights");
	near(
		share(4000, () => pick([1, 0, 3], random) === 2),
		0.75,
	);
	assert.throws(() => pick([0, 0], random), /nothing has a weight/);
});

test("islands: round 0 is spread at random; later the island and the parents are drawn by the softmax of the scores", () => {
	const s = of("islands", ["islands=2", "crossover=0"]);
	const first = share(2000, (i) => originOf(s, EMPTY, 0, i).place === 0);
	near(first, 0.5);
	const m = (index: number, place: number, score: number) => ({ round: 0, index, sha256: sha(`${index}`), score, evaluation: null, record: null, place }); // biome-ignore format: one line
	const p: Population = { members: [m(0, 0, 1), m(1, 0, 3), m(2, 1, 1)], bounds: null };
	// Island 0 averages 2, island 1 averages 1: e / (1 + e) of the draws.
	near(
		share(4000, (i) => originOf(s, p, 1, i).place === 0),
		Math.E / (1 + Math.E),
	);
	const from0 = Array.from({ length: 4000 }, (_, i) => originOf(s, p, 1, i)).filter((o) => o.place === 0);
	near(from0.filter((o) => o.parents[0] === sha("1")).length / from0.length, Math.exp(2) / (1 + Math.exp(2)));
	assert.ok(from0.every((o) => o.operator === "mutation" && o.parents.length === 1));
	// A crossover needs two: only island 0 has them, and they differ.
	const cross = of("islands", ["islands=2", "crossover=1"]);
	for (let i = 0; i < 50; i++) {
		const o = originOf(cross, p, 1, i);
		assert.deepEqual([o.operator, o.place, new Set(o.parents).size], ["crossover", 0, 2]);
	}
	// None has two: a mutation.
	assert.equal(originOf(cross, { members: [m(2, 1, 1)], bounds: null }, 1, 0).operator, "mutation");
});

test("islands: a child joins its island at the island's mean or above, and an island over its size drops its lowest", () => {
	const s = of("islands", ["islands=2", "size=2", "migration=0"]);
	const c = (round: number, index: number, score: number | null, place: number): Grown => ({
		round,
		index,
		status: score === null ? "failed" : "trained",
		sha256: sha(`${round}/${index}`),
		score,
		origin: { operator: "new", parents: [], place },
	});
	const at = (p: Population) => p.members.map((x) => [x.round, x.index, x.place]);
	let p = step(s, EMPTY, 0, [c(0, 0, 2, 0), c(0, 1, 6, 0), c(0, 2, null, 1)]);
	assert.deepEqual(at(p), [[0, 1, 0], [0, 0, 0]]); // biome-ignore format: one line
	p = step(s, p, 1, [c(1, 0, 3.9, 0), c(1, 1, 4, 0), c(1, 2, -50, 1)]);
	// 3.9 is below the mean of 2 and 6; 4 is not and puts 2 out; an empty island takes anything.
	assert.deepEqual(at(p), [[0, 1, 0], [1, 1, 0], [1, 2, 1]]); // biome-ignore format: one line
	// The same where the island has room: below the mean is not enough.
	const wide = of("islands", ["islands=2", "size=9", "migration=0"]);
	p = step(wide, step(wide, EMPTY, 0, [c(0, 0, 2, 0), c(0, 1, 6, 0)]), 1, [c(1, 0, 3.9, 0), c(1, 1, 4, 0)]);
	assert.deepEqual(at(p), [[0, 1, 0], [1, 1, 0], [0, 0, 0]]); // biome-ignore format: one line
});

test("islands: a migration leaves the weaker half their best and brings each a member that is not the donor's best", () => {
	const s = of("islands", ["islands=2", "size=4", "migration=1"]);
	const m = (index: number, place: number, score: number) => ({ round: 0, index, sha256: sha(`${index}`), score, evaluation: null, record: null, place }); // biome-ignore format: one line
	const before: Population = { members: [m(0, 0, 9), m(1, 0, 8), m(2, 1, 5), m(3, 1, 4)], bounds: null };
	const p = step(s, before, 1, []);
	assert.deepEqual(p.members.map((x) => [x.index, x.place]), [[0, 0], [1, 1], [2, 1]]); // biome-ignore format: one line
	// Whatever is drawn, the donor keeps its best.
	for (let seed = 0; seed < 20; seed++)
		assert.deepEqual(step({ ...s, seed }, before, 1, []).members.map((x) => [x.index, x.place]), [[0, 0], [1, 1], [2, 1]]); // biome-ignore format: one line
	assert.equal(step(s, before, 0, []).members.length, 4, "round 0 has no migration");
	assert.equal(step(of("islands", ["islands=2", "migration=0"]), before, 1, []).members.length, 4);
});

test("cells: niches split the first round's range evenly, and an elite stays until it is beaten", () => {
	const s = of("cells:a,b", ["niches=4"]);
	assert.equal(centroids(25, 2).length, 25);
	assert.ok(centroids(25, 2).flat().every((x) => x > 0 && x < 1)); // biome-ignore format: one line
	// An even split: of 25 niches none gets more than three times its share of even points.
	const random = draws("points");
	const counts = new Array(25).fill(0);
	const c25 = of("cells:a,b");
	for (let i = 0; i < 5000; i++) counts[nicheOf(c25, [[0, 1], [0, 1]], [random(), random()])]++; // biome-ignore format: one line
	assert.ok(Math.min(...counts) > 60 && Math.max(...counts) < 600, counts.join());
	const c = (round: number, index: number, score: number, d: number[] | null): Grown => ({
		round,
		index,
		status: "trained",
		sha256: sha(`${round}/${index}`),
		score,
		descriptor: d,
	});
	let p = step(s, EMPTY, 0, [c(0, 0, 5, [0, 7]), c(0, 1, 1, [10, 7]), c(0, 2, 99, null)]);
	assert.deepEqual(p.bounds, [[-0.5, 10.5], [7, 7]]); // biome-ignore format: one line
	assert.equal(p.members.length, 2, "a candidate without its numbers is in no niche");
	const [low, high] = p.members.map((m) => m.place);
	assert.notEqual(low, high);
	p = step(s, p, 1, [c(1, 0, 5, [0, 7]), c(1, 1, 2, [99, 7])]);
	assert.deepEqual(p.members.map((m) => [m.round, m.index, m.place]), [[0, 0, low], [1, 1, high]]); // biome-ignore format: one line
	assert.deepEqual(p.bounds, [[-0.5, 10.5], [7, 7]], "set once"); // biome-ignore format: one line
	assert.deepEqual(describeTraining({ evaluation: { mean_length: 3, lengths: [3], success_rate: null }, curve: [{}, { terms: { a: 1 } }], checker: { checker_rate: 0.5 } }), { mean_length: 3, checker_rate: 0.5, "terms.a": 1 }); // biome-ignore format: one line
});

test("cells and softmax: the parent is one of the best few, evenly, or by a softmax mixed with an even draw", () => {
	const m = (index: number, score: number) => ({ round: 0, index, sha256: sha(`${index}`), score, evaluation: null, record: null, place: index, descriptor: [0] }); // biome-ignore format: one line
	const p: Population = { members: [m(0, 0.9), m(1, 0.5), m(2, 0.4), m(3, 0.1)], bounds: [[0, 1]] };
	const cells = of("cells:a", ["crossover=0"]);
	const got = Array.from({ length: 3000 }, (_, i) => originOf(cells, p, 1, i).parents[0]);
	for (const i of [0, 1, 2]) near(got.filter((x) => x === sha(`${i}`)).length / 3000, 1 / 3);
	assert.ok(!got.includes(sha("3")));
	// alpha 0.2 x 100: the best has all of the softmax to within 1e-3, so 0.7 + 0.3 / 4.
	near(
		share(3000, (i) => originOf(of("softmax"), p, 1, i).parents[0] === sha("0")),
		0.775,
	);
	near(
		share(3000, (i) => originOf(of("softmax", ["mix=1"]), p, 1, i).parents[0] === sha("0")),
		0.25,
	);
});

test("the archive after any round follows from the candidates, and its record holds what the scheme says", () => {
	for (const s of [
		of("islands", ["islands=3", "size=3", "migration=0.6"], 5),
		of("cells:a,b", ["niches=9"], 5),
		of("softmax", [], 5),
	]) {
		const { all, pops } = grow(s, 6);
		for (const [r, p] of pops.entries()) {
			assert.deepEqual(evolve(s, all, r), p);
			const b = body(s, p, all, r);
			assert.equal(archiveError(b), undefined);
			assert.equal(archiveRecord(b, null).kind, "archive");
			assert.ok(b.elites.length <= capacity(s));
			if (r) assert.equal(stepError(body(s, pops[r - 1], all, r - 1), b), undefined);
		}
		assert.throws(() => evolve({ ...s, seed: 6 }, all, 5), /was not proposed from the parents/);
	}
});

test("a population's record that breaks its scheme, or a round that contradicts the last, is refused", () => {
	const s = of("cells:a,b", ["niches=9"], 5);
	const { all, pops } = grow(s, 2);
	const [a, b] = [body(s, pops[0], all, 0), body(s, pops[1], all, 1)];
	type Body = typeof a;
	const bent = (from: Body, change: (x: Body) => void) => {
		const x = structuredClone(from);
		change(x);
		return x;
	};
	const wrong = (from: Body, why: RegExp, change: (x: Body) => void) =>
		assert.match(String(archiveError(bent(from, change))), why);
	wrong(a, /keep is 8, not the 9/, (x) => {
		x.keep = 8;
	});
	wrong(a, /second elite of niche/, (x) => {
		x.elites[1].place = x.elites[0].place;
	});
	wrong(a, /no place in its population/, (x) => {
		x.elites[0].place = 9;
	});
	wrong(a, /no number for every descriptor/, (x) => {
		x.elites[0].descriptor = [1];
	});
	wrong(a, /bounds are not a range/, (x) => {
		(x.population as NonNullable<Body["population"]>).bounds = [[1, 0], [0, 1]]; // biome-ignore format: one line
	});
	wrong(a, /population: niches is a whole number/, (x) => {
		(x.population as NonNullable<Body["population"]>).scheme.set.niches = 0;
	});
	const old = b.elites.find((e) => e.round === 0) as Body["elites"][number];
	const lost = bent(b, (x) => {
		x.elites = x.elites.filter((e) => !(e.round === old.round && e.index === old.index));
	});
	assert.match(String(stepError(a, lost)), /has lost round 0 candidate/);
	const moved = bent(b, (x) => {
		for (const e of x.elites) if (e.round === old.round && e.index === old.index) e.descriptor = [0, 0];
	});
	assert.match(String(stepError(a, moved)), /is not where/);
	const isl = of("islands", ["islands=2", "size=2", "migration=0"], 1);
	const g = grow(isl, 2);
	const best = body(isl, g.pops[0], g.all, 0);
	const worse = bent(body(isl, g.pops[1], g.all, 1), (x) => {
		x.elites = x.elites.filter((e) => e.score < best.elites[0].score);
	});
	assert.match(String(stepError(best, worse)), /no island gives up its best/);
	assert.match(
		String(archiveError(bent(best, (x) => { for (const e of x.elites) e.place = 0; x.elites = [...x.elites, ...x.elites].slice(0, 3); }))), // biome-ignore format: one line
		/in the archive twice|one more than the 2 island 0 holds/,
	);
});

test("against the search's account the population is grown again: a dropped member or another scheme is refused", () => {
	const s = of("cells:a,b", ["niches=9"], 5);
	const { all, pops } = grow(s, 2);
	const good = body(s, pops[1], all, 1);
	assert.equal(elitesError(good, all), undefined);
	const lost = structuredClone(good);
	lost.elites.pop();
	assert.equal(archiveError(lost), undefined, "the record alone does not show it");
	assert.match(String(elitesError(lost, all)), /not the population the account's candidates make up to round 1/);
	const shifted = structuredClone(good);
	shifted.elites[0].place = [0, 1, 2, 3, 4, 5, 6, 7, 8].find((n) => !good.elites.some((e) => e.place === n)) as number;
	assert.match(String(elitesError(shifted, all)), /not the population/);
	const first = archiveRecord(body(s, pops[0], all, 0), null);
	const account = { archive: [{ round: 0, record: first.id }], candidates: all, population: s };
	assert.equal(accountError([first], account as unknown as Account), undefined);
	const other = { ...account, population: { ...s, seed: 6 } };
	assert.match(String(accountError([first], other as unknown as Account)), /not of the population the account names/);
	assert.match(
		String(accountError([first], { ...account, population: undefined } as unknown as Account)),
		/not of the population the account names/,
	);
});
