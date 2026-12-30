/**
 * How far an annotator agrees with given labels (`agree.mjs`): what to know of a model's annotations (./subtasks.ts) or
 * readings of failures (./failure-origin.ts) before they are used. Only episodes both sides hold are compared; the
 * others are counted. Nothing here decides what is good enough.
 *
 *   segments    boundaries: precision, recall and F1, an annotator's cut matching at most one given cut at most
 *               `tolerance` positions away; overlap: the mean, over the given segments, of the best intersection over
 *               union; labels: over the positions, the share with the same label and Cohen's kappa, where both sides
 *               have labels (in any case and punctuation); keyframes: precision, recall and F1 as for boundaries
 *   failures    whether the episode failed, the part and the kind: the share that agree and Cohen's kappa; the call it
 *               began at: the share within `tolerance` calls and the mean distance
 */

import type { Origins } from "./failure-origin.ts";
import type { SubtaskAnnotations, SubtaskEpisode } from "./subtasks.ts";

export type Match = {
	matched: number;
	given: number;
	made: number;
	precision: number | null;
	recall: number | null;
	f1: number | null;
};
export type Same = { compared: number; agree: number; share: number | null; kappa: number | null };

const ratio = (a: number, b: number) => (b > 0 ? a / b : null);

/** The most pairs of `made` and `given` positions at most `tolerance` apart, each used once. */
export function matched(made: number[], given: number[], tolerance: number): number {
	const a = [...made].sort((x, y) => x - y);
	const b = [...given].sort((x, y) => x - y);
	let [i, j, n] = [0, 0, 0];
	// On a line, pairing the earliest that fit each other is a largest matching.
	while (i < a.length && j < b.length) {
		if (Math.abs(a[i] - b[j]) <= tolerance) {
			n++;
			i++;
			j++;
		} else if (a[i] < b[j]) i++;
		else j++;
	}
	return n;
}

const match = (n: number, made: number, given: number): Match => ({
	matched: n,
	given,
	made,
	precision: ratio(n, made),
	recall: ratio(n, given),
	f1: ratio(2 * n, made + given),
});

/** Agreement of pairs of names. Kappa is null when chance alone would agree on everything. */
export function same(pairs: [string, string][]): Same {
	const n = pairs.length;
	const agree = pairs.filter(([a, b]) => a === b).length;
	const [left, right] = [new Map<string, number>(), new Map<string, number>()];
	for (const [a, b] of pairs) {
		left.set(a, (left.get(a) ?? 0) + 1);
		right.set(b, (right.get(b) ?? 0) + 1);
	}
	const chance = [...left].reduce((sum, [k, x]) => sum + (x * (right.get(k) ?? 0)) / (n * n), 0);
	return {
		compared: n,
		agree,
		share: ratio(agree, n),
		kappa: n > 0 && chance < 1 - 1e-12 ? (agree / n - chance) / (1 - chance) : null,
	};
}

const cuts = (e: SubtaskEpisode) => e.segments.slice(0, -1).map((s) => s.end);
const name = (s: string | null | undefined) =>
	(s ?? "")
		.toLowerCase()
		.replace(/[^\p{L}\p{N}]+/gu, " ")
		.trim();

function overlap(made: SubtaskEpisode, given: SubtaskEpisode): number[] {
	return given.segments.map((g) =>
		Math.max(
			0,
			...made.segments.map((m) => {
				const both = Math.min(g.end, m.end) - Math.max(g.start, m.start) + 1;
				return both > 0 ? both / (Math.max(g.end, m.end) - Math.min(g.start, m.start) + 1) : 0;
			}),
		),
	);
}

/** Each position's label on both sides, where both have one. */
function labelPairs(made: SubtaskEpisode, given: SubtaskEpisode): [string, string][] {
	const out: [string, string][] = [];
	for (const g of given.segments)
		for (const m of made.segments) {
			const both = Math.min(g.end, m.end) - Math.max(g.start, m.start) + 1;
			if (name(m.label) && name(g.label)) for (let i = 0; i < both; i++) out.push([name(m.label), name(g.label)]);
		}
	return out;
}

export type SegmentAgreement = {
	kind: "segments";
	tolerance: number;
	episodes: { compared: number; only_made: string[]; only_given: string[] };
	boundaries: Match;
	overlap: number | null;
	labels: Same;
	keyframes: Match;
};

/** How far the segments of `made` agree with `given`. Throws when an episode of both is not the same one on both sides. */
export function segmentAgreement(
	made: SubtaskAnnotations,
	given: SubtaskAnnotations,
	tolerance: number,
): SegmentAgreement {
	const theirs = new Map(given.episodes.map((e) => [e.id, e]));
	const both = made.episodes.flatMap((e): [SubtaskEpisode, SubtaskEpisode][] => {
		const g = theirs.get(e.id);
		if (!g) return [];
		if (e.unit !== g.unit || e.first !== g.first || e.last !== g.last || e.source.sha256 !== g.source.sha256)
			throw new Error(`${e.id} is not the same recording on both sides`);
		return [[e, g]];
	});
	const total = (f: (m: SubtaskEpisode, g: SubtaskEpisode) => number) => both.reduce((n, [m, g]) => n + f(m, g), 0);
	const over = both.flatMap(([m, g]) => overlap(m, g));
	const keys = (e: SubtaskEpisode) => e.keyframes.map((k) => k.at);
	const mine = new Set(made.episodes.map((e) => e.id));
	return {
		kind: "segments",
		tolerance,
		episodes: {
			compared: both.length,
			only_made: [...mine].filter((id) => !theirs.has(id)),
			only_given: [...theirs.keys()].filter((id) => !mine.has(id)),
		},
		boundaries: match(
			total((m, g) => matched(cuts(m), cuts(g), tolerance)),
			total((m) => cuts(m).length),
			total((_, g) => cuts(g).length),
		),
		overlap: ratio(
			over.reduce((a, b) => a + b, 0),
			over.length,
		),
		labels: same(both.flatMap(([m, g]) => labelPairs(m, g))),
		keyframes: match(
			total((m, g) => matched(keys(m), keys(g), tolerance)),
			total((m) => keys(m).length),
			total((_, g) => keys(g).length),
		),
	};
}

/** Labels of failures as a person gives them; a field that is left out is not compared. */
export type FailureLabel = { id: string; failed?: boolean; began?: number; part?: string; kind?: string };
export type FailureAgreement = {
	kind: "failures";
	tolerance: number;
	episodes: { compared: number; unread: string[]; only_given: string[] };
	failed: Same;
	part: Same;
	taxonomy: Same;
	began: { compared: number; within: number; share: number | null; mean_distance: number | null };
};

/** How far a model's readings agree with `labels`. An episode it gave no reading of is `unread`, not a disagreement. */
export function failureAgreement(o: Origins, labels: FailureLabel[], tolerance: number): FailureAgreement {
	const mine = new Map(o.episodes.map((e) => [e.id, e.reading]));
	const both = labels.flatMap((l) => {
		const r = mine.get(l.id);
		return r ? [{ r, l }] : [];
	});
	const pairs = (f: (x: (typeof both)[number]) => [unknown, unknown]): Same =>
		same(
			both
				.map(f)
				.filter(([, b]) => b !== undefined)
				.map(([a, b]) => [String(a), String(b)]),
		);
	const far = both.flatMap(({ r, l }) =>
		l.began !== undefined && r.began !== null ? [Math.abs(r.began - l.began)] : [],
	);
	const within = far.filter((d) => d <= tolerance).length;
	return {
		kind: "failures",
		tolerance,
		episodes: {
			compared: both.length,
			unread: labels.filter((l) => mine.get(l.id) === null).map((l) => l.id),
			only_given: labels.filter((l) => !mine.has(l.id)).map((l) => l.id),
		},
		failed: pairs(({ r, l }) => [r.failed, l.failed]),
		part: pairs(({ r, l }) => [r.part, l.part]),
		taxonomy: pairs(({ r, l }) => [r.kind, l.kind]),
		began: {
			compared: far.length,
			within,
			share: ratio(within, far.length),
			mean_distance: ratio(
				far.reduce((a, b) => a + b, 0),
				far.length,
			),
		},
	};
}

/** A labels file: {"labels": [{"id", "failed"?, "began"?, "part"?, "kind"?}, ...]}, each episode once. */
export function failureLabels(v: unknown): FailureLabel[] {
	const list = (v as { labels?: unknown } | null)?.labels;
	if (!Array.isArray(list) || !list.length)
		throw new Error('labels are {"labels": [{"id", "failed"?, "began"?, "part"?, "kind"?}, ...]}');
	const seen = new Set<string>();
	for (const [i, l] of (list as Record<string, unknown>[]).entries()) {
		const stray = Object.keys(l ?? {}).filter((k) => !["id", "failed", "began", "part", "kind"].includes(k));
		const bad =
			typeof l?.id !== "string" ||
			(l.failed !== undefined && typeof l.failed !== "boolean") ||
			(l.began !== undefined && !Number.isInteger(l.began)) ||
			(l.part !== undefined && typeof l.part !== "string") ||
			(l.kind !== undefined && typeof l.kind !== "string") ||
			stray.length > 0;
		if (bad) throw new Error(`label ${i + 1} is not {"id", "failed"?, "began"?, "part"?, "kind"?}`);
		if (seen.has(l.id as string)) throw new Error(`${l.id} is labelled twice`);
		seen.add(l.id as string);
	}
	return list as FailureLabel[];
}
