/**
 * Reference assets (OpenETA's object memory bank, agent/tools/object_memory.py `retrieve_asset_reference`):
 * what a named object looks like and how it behaves, read from the memory corpus. OpenETA fetches a
 * ZIP bundle from a private HTTP service (`OPENETA_OBJECT_MEMORY_BANK_URL`, not public); here the same
 * data lives in files under the memory home, so it travels with the corpus and needs no server:
 *
 *   <memory home>/assets/<namespace>/<asset_id>/manifest.json   {label, aliases[], shape?, size_m?, grasp?, notes?, ...}
 *   <memory home>/assets/<namespace>/<asset_id>/front.png|side.png|top.png   (the three reference views)
 *
 * The namespace is the robot (libero, robocasa, ...; OpenETA's environment namespace), or a query
 * `<namespace>/<asset_id>` picks one explicitly. Resolution follows OpenETA's search rules: an exact
 * key, then an exact alias, then token and fuzzy matches scored 0-1, taken only when the best is at
 * least 0.75 and 0.10 ahead of the next (else the candidates are returned, nothing chosen).
 *
 * Retrieval by image (OpenETA's `semantic` match type, done by its server) is not reproduced: there
 * is no local image index. Name retrieval covers the tool OpenETA exposes to the planner.
 */

import { readdirSync, readFileSync, realpathSync, statSync } from "node:fs";
import { homedir } from "node:os";
import { join, sep } from "node:path";

export const MIN_SCORE = 0.75;
export const MIN_MARGIN = 0.1;
const VIEWS = ["front", "side", "top"] as const;
/** The most bytes of one view the tool hands the model. */
export const MAX_VIEW_BYTES = 8 * 1024 * 1024;
/** The eight bytes every PNG file begins with. */
const PNG_SIGNATURE = Buffer.from([0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a]);

export type Asset = {
	key: string;
	namespace: string;
	asset_id: string;
	label: string;
	aliases: string[];
	dir: string;
	manifest: Record<string, unknown>;
};
export type Candidate = {
	key: string;
	label: string;
	score: number;
	match_type: "exact_key" | "exact_alias" | "token" | "fuzzy";
};

export const assetsHome = () =>
	join(process.env.PI_EMBODIED_MEMORY || join(homedir(), ".pi", "embodied", "memory"), "assets");
/** OpenETA's key component: lowercase, runs of other characters to `_`. */
export const keyOf = (s: string) =>
	s
		.trim()
		.toLowerCase()
		.replace(/[^a-z0-9]+/g, "_")
		.replace(/^_+|_+$/g, "");

/** The bank's root as the system resolves it (the root itself may be reached through links), or undefined. */
function bankOf(root: string): string | undefined {
	try {
		return realpathSync.native(root);
	} catch {
		return undefined;
	}
}

/**
 * `path` as the system resolves it, when that is a directory or a regular file (`want`) inside `bank`; else undefined.
 * Nothing in the bank leads out of it (a link to a file elsewhere would hand that file to the model), and a pipe or a
 * device is no file (reading one would wait for ever).
 */
function inBank(bank: string, path: string, want: "dir" | "file"): string | undefined {
	try {
		const real = realpathSync.native(path);
		if (real !== bank && !real.startsWith(bank.endsWith(sep) ? bank : bank + sep)) return undefined;
		const s = statSync(real);
		return (want === "dir" ? s.isDirectory() : s.isFile()) ? real : undefined;
	} catch {
		return undefined;
	}
}

/** The assets of one namespace directory. */
export function listAssets(root: string, namespace: string): Asset[] {
	const bank = bankOf(root);
	// A namespace whose key is empty (".." or "/" as typed) names no directory of the bank, not the bank itself.
	const dir = bank && keyOf(namespace) ? inBank(bank, join(bank, keyOf(namespace)), "dir") : undefined;
	if (!bank || !dir) return [];
	const out: Asset[] = [];
	for (const id of readdirSync(dir).sort()) {
		const d = inBank(bank, join(dir, id), "dir");
		const m = d && inBank(bank, join(d, "manifest.json"), "file");
		if (!d || !m) continue;
		let manifest: Record<string, unknown>;
		try {
			manifest = JSON.parse(readFileSync(m, "utf8"));
		} catch {
			continue;
		}
		if (typeof manifest !== "object" || manifest === null || Array.isArray(manifest)) continue;
		const aliases = Array.isArray(manifest.aliases) ? manifest.aliases.map(String) : [];
		out.push({
			key: `${keyOf(namespace)}/${keyOf(id)}`,
			namespace: keyOf(namespace),
			asset_id: keyOf(id),
			label: String(manifest.label ?? id.replace(/_/g, " ")),
			aliases,
			dir: d,
			manifest,
		});
	}
	return out;
}

const tokens = (s: string) => new Set(keyOf(s).split("_").filter(Boolean));
const trigrams = (s: string) => {
	const t = `  ${keyOf(s).replace(/_/g, " ")} `;
	const g = new Set<string>();
	for (let i = 0; i + 3 <= t.length; i++) g.add(t.slice(i, i + 3));
	return g;
};
const jaccard = (a: Set<string>, b: Set<string>) => {
	let n = 0;
	for (const x of a) if (b.has(x)) n++;
	return a.size + b.size - n ? n / (a.size + b.size - n) : 0;
};

/** Every asset scored against `query` (an asset id, label or alias), best first. */
export function rank(assets: Asset[], query: string): Candidate[] {
	const q = keyOf(query.includes("/") ? query.split("/")[1] : query);
	return assets
		.map((a): Candidate => {
			if (a.asset_id === q) return { key: a.key, label: a.label, score: 1, match_type: "exact_key" };
			const names = [a.label, ...a.aliases];
			if (names.some((n) => keyOf(n) === q))
				return { key: a.key, label: a.label, score: 0.98, match_type: "exact_alias" };
			const tok = Math.max(...[a.asset_id, ...names].map((n) => jaccard(tokens(n), tokens(q))));
			const fuzzy = Math.max(...[a.asset_id, ...names].map((n) => jaccard(trigrams(n), trigrams(q))));
			return tok >= fuzzy
				? { key: a.key, label: a.label, score: Number(tok.toFixed(3)), match_type: "token" }
				: { key: a.key, label: a.label, score: Number(fuzzy.toFixed(3)), match_type: "fuzzy" };
		})
		.filter((c) => c.score > 0)
		.sort((x, y) => y.score - x.score || x.key.localeCompare(y.key));
}

/** OpenETA's selection: an exact key wins; else the best, if confident and unambiguous. */
export function select(ranked: Candidate[]): { chosen?: Candidate; reason?: string } {
	const exact = ranked.filter((c) => c.match_type === "exact_key");
	if (exact.length === 1) return { chosen: exact[0] };
	if (!ranked.length) return { reason: "no_candidates" };
	if (ranked[0].score < MIN_SCORE) return { reason: "low_confidence" };
	if (ranked.length > 1 && ranked[0].score - ranked[1].score < MIN_MARGIN) return { reason: "ambiguous_candidates" };
	return { chosen: ranked[0] };
}

/** Resolve `name` in `namespace` (or `<namespace>/<id>`); the manifest and up to three reference view PNGs. */
export function retrieve(root: string, namespace: string, name: string) {
	const ns = name.includes("/") ? name.split("/")[0] : namespace;
	const assets = listAssets(root, ns);
	const ranked = rank(assets, name);
	const { chosen, reason } = select(ranked);
	if (!chosen) return { found: false as const, namespace: keyOf(ns), reason, candidates: ranked.slice(0, 5) };
	const a = assets.find((x) => x.key === chosen.key) as Asset;
	const bank = bankOf(root) as string;
	const order = (f: string) => {
		const i = VIEWS.findIndex((v) => f.toLowerCase().includes(v));
		return i < 0 ? 9 : i;
	};
	// Up to three views, each a regular file of the bank that is a PNG of at most MAX_VIEW_BYTES; once three are
	// taken no more are read, and one that cannot be read is passed over.
	const views: { name: string; data: Buffer }[] = [];
	const names = readdirSync(a.dir)
		.filter((f) => /\.png$/i.test(f))
		.sort((x, y) => order(x) - order(y) || x.localeCompare(y));
	for (const f of names) {
		if (views.length === 3) break;
		const path = inBank(bank, join(a.dir, f), "file");
		if (!path) continue;
		try {
			if (statSync(path).size > MAX_VIEW_BYTES) continue;
			const data = readFileSync(path);
			if (data.subarray(0, 8).equals(PNG_SIGNATURE)) views.push({ name: f.replace(/\.png$/i, ""), data });
		} catch {}
	}
	return {
		found: true as const,
		key: a.key,
		label: a.label,
		match: chosen,
		manifest: a.manifest,
		views: views.map((v) => v.name),
		pngs: views.map((v) => v.data),
	};
}
