/**
 * Searching an index of assets on disk (`infra/gen_asset`): the index the services' `scenes/library.py` writes over a
 * folder of assets the operator has, by the words of a query or by embeddings (./retrieval.ts, the ranking every other
 * library here has), among the assets that pass the filters.
 *
 * With a `size` wanted, the ranking has two stages, as SceneSmith's has (MIT, 67cc408f): the best by the text are
 * candidates, and these are put in the order of how far their edges, sorted by length, are from those wanted, so that a thing
 * that lies on its side counts the same. An asset of unknown size comes after those of a known one.
 */

import { readFileSync } from "node:fs";
import { type RetrievalMode, rankTexts, type VectorIndex } from "./retrieval.ts";

export const PLACEMENTS = ["floor", "wall", "ceiling", "object"] as const;
export type Placement = (typeof PLACEMENTS)[number];
export type LibraryItem = {
	id: string;
	name: string;
	category: string;
	description: string;
	tags: string[];
	/** Metres along x, y and z; null where the library does not say. */
	size: [number, number, number] | null;
	placement: Placement[];
	file: string;
	format: string;
	source: string;
	/** What the asset or the operator says; null when nobody knows. */
	licence: string | null;
};
export type LibraryIndex = {
	format: 1;
	library: string;
	layout: string;
	root: string;
	items: LibraryItem[];
	skipped: Record<string, number>;
};

const isObject = (v: unknown): v is Record<string, unknown> => !!v && typeof v === "object" && !Array.isArray(v);
const isSize = (v: unknown): v is [number, number, number] =>
	Array.isArray(v) && v.length === 3 && v.every((x) => typeof x === "number" && Number.isFinite(x) && x > 0);

/** What is wrong with an index's content, or undefined. */
export function indexError(v: unknown): string | undefined {
	if (!isObject(v) || v.format !== 1) return "it is no index of scenes.library";
	for (const key of ["library", "layout", "root"]) if (typeof v[key] !== "string") return `${key} is no text`;
	if (!Array.isArray(v.items)) return "items is no list";
	const seen = new Set<string>();
	for (const [i, item] of v.items.entries()) {
		if (!isObject(item)) return `items[${i}] is no object`;
		for (const key of ["id", "name", "category", "description", "file", "format", "source"])
			if (typeof item[key] !== "string") return `items[${i}].${key} is no text`;
		for (const key of ["tags", "placement"])
			if (!Array.isArray(item[key]) || (item[key] as unknown[]).some((t) => typeof t !== "string"))
				return `items[${i}].${key} is no list of words`;
		if (item.size !== null && !isSize(item.size)) return `items[${i}].size is neither null nor three lengths`;
		if (item.licence !== null && typeof item.licence !== "string")
			return `items[${i}].licence is no text and not null`;
		if (seen.has(item.id as string)) return `items[${i}].id is there twice`;
		seen.add(item.id as string);
	}
	return undefined;
}

export function readIndex(file: string): LibraryIndex {
	let v: unknown;
	try {
		v = JSON.parse(readFileSync(file, "utf8"));
	} catch (e) {
		throw new Error(`${file}: ${e instanceof Error ? e.message : e}`);
	}
	const wrong = indexError(v);
	if (wrong) throw new Error(`${file}: ${wrong}`);
	return v as LibraryIndex;
}

/** What an asset is found by. */
export const itemText = (a: LibraryItem): string =>
	[...new Set([a.name, a.category, ...a.tags, a.description].map((t) => t.trim()).filter(Boolean))].join(". ");

export type Filter = {
	/** A word of the category, the tags or, where an asset has neither, its name; a plural and capitals count the same. */
	category?: string;
	placement?: Placement;
	/** The longest edge, in metres, at least and at most. An asset of unknown size does not pass. */
	min?: number;
	max?: number;
	/** Only assets whose licence is known, or only those whose licence is this one of the words. */
	licensed?: boolean;
	licences?: string[];
};

const words = (s: string) =>
	s
		.toLowerCase()
		.split(/[^\p{L}\p{N}]+/u)
		.filter(Boolean)
		.map((w) => (w.length > 3 && w.endsWith("s") && !w.endsWith("ss") ? w.slice(0, -1) : w));
const has = (text: string, wanted: string) => {
	const [all, some] = [` ${words(text).join(" ")} `, words(wanted).join(" ")];
	return some !== "" && all.includes(` ${some} `);
};

export function passes(a: LibraryItem, f: Filter): boolean {
	if (f.category !== undefined) {
		const of = [a.category, ...a.tags].filter(Boolean);
		if (!(of.length ? of : [a.name]).some((t) => has(t, f.category as string))) return false;
	}
	if (f.placement && !a.placement.includes(f.placement)) return false;
	if (f.min !== undefined || f.max !== undefined) {
		if (!a.size) return false;
		const long = Math.max(...a.size);
		if (long < (f.min ?? 0) || long > (f.max ?? Infinity)) return false;
	}
	if (f.licensed && a.licence === null) return false;
	const licence = a.licence?.trim().toLowerCase();
	return !f.licences || f.licences.some((l) => l.trim().toLowerCase() === licence);
}

/** How far three edges are from three others in the mean, each sorted by length. */
export function sizeGap(a: number[], b: number[]): number {
	const [x, y] = [a, b].map((s) => [...s].sort((p, q) => p - q));
	return x.reduce((sum, v, i) => sum + Math.abs(v - y[i]), 0) / x.length;
}

export type Found = LibraryItem & { score: number; size_gap?: number | null };

/** The `k` assets that are most like `query` among those that pass `filter`, best first. */
export async function searchLibrary(
	index: LibraryIndex,
	query: string,
	k: number,
	o: {
		mode: RetrievalMode;
		minScore?: number;
		vectors?: VectorIndex;
		filter?: Filter;
		size?: [number, number, number];
		/** How many the text chooses for the size to put in order. */
		candidates?: number;
		signal?: AbortSignal;
	},
): Promise<Found[]> {
	const items = index.items.filter((a) => passes(a, o.filter ?? {}));
	const take = o.size ? Math.max(k, o.candidates ?? 5 * k) : k;
	const ranked = await rankTexts(items.map(itemText), query, take, {
		mode: o.mode,
		minScore: o.minScore,
		index: o.vectors,
		signal: o.signal,
	});
	const found: Found[] = ranked.map((r) => ({ ...items[r.index], score: r.score }));
	const { size } = o;
	if (!size) return found;
	for (const a of found) a.size_gap = a.size ? Number(sizeGap(a.size, size).toFixed(6)) : null;
	const gap = (a: Found) => a.size_gap ?? Infinity;
	// Sorting is stable: of two that are as far off, the text's order holds.
	return found.sort((a, b) => (gap(a) === gap(b) ? 0 : gap(a) - gap(b))).slice(0, k);
}

/** An asset in a line, for a terminal. */
export const foundLine = (a: Found): string =>
	`${a.score.toFixed(3)} ${a.id}: ${a.name}${a.category && a.category !== a.name ? ` (${a.category})` : ""}, ${
		a.size ? `${a.size.join(" x ")} m` : "size not known"
	}, ${a.licence === null ? "licence not known" : a.licence}`;
