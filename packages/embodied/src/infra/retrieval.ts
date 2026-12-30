/**
 * Ranking texts by a query (`mem/retrieval`), the same call over every library: earlier episodes, the examples of a
 * demos file, the notes of a memory library and a harness's tools (./episodes.ts, ../capabilities/recall.ts).
 *
 * Three ways (`--retrieval`):
 *   lexical   the TF-IDF cosine ./episodes.ts always ranked by; needs no model (the default)
 *   dense     the cosine of text embeddings
 *   hybrid    both rankings fused by reciprocal rank: an item's score is the sum over the two of 1 / (60 + its rank),
 *             and one the TF-IDF scores 0 has no rank there
 * An item below `minScore` is not returned, whatever its rank: the embeddings' cosine for dense and hybrid, the TF-IDF
 * cosine for lexical. Equal scores keep the items' order.
 *
 * Embeddings come from one of two servers. The local one (`services.embed`, services'
 * components/embed_server.py: E5) names the model it holds by the digest of its weights. With `--embedding-model <name>`,
 * `services.embed` is instead the base URL of an OpenAI-compatible API (`.../v1`), which is asked for that model with
 * the key in $PI_EMBODIED_EMBEDDING_KEY, and is sent the texts. Its identity is the name it was asked by: who
 * serves it is not checked.
 *
 * No answer from the server is an error, never a silent change to the lexical ranking: two episodes of one evaluation
 * would then have been shown examples chosen in two ways.
 *
 * Vectors are kept beside the records, so that a text is embedded once (VectorIndex): one file per model, a vector per
 * text under the SHA-256 of the text. A changed text has another digest, and another model another file, so a vector is
 * never used for a text or beside a model it was not made with.
 */

import { createHash, randomUUID } from "node:crypto";
import { mkdirSync, readFileSync, renameSync, rmSync, writeFileSync } from "node:fs";
import { basename, dirname, join } from "node:path";
import { tfidf } from "./episodes.ts";
import { refuseUnderPi } from "./real-path.ts";
import { digestOf } from "./records.ts";
import { NdArray, parseEndpoint, RpcClient } from "./rpc.ts";

export const RETRIEVAL_MODES = ["lexical", "dense", "hybrid"] as const;
export type RetrievalMode = (typeof RETRIEVAL_MODES)[number];
/** The constant of reciprocal rank fusion. */
export const RRF_K = 60;
/** The most texts one request carries. */
export const BATCH = 64;
export const KEY_ENV = "PI_EMBODIED_EMBEDDING_KEY";

const sha256 = (s: string) => createHash("sha256").update(s).digest("hex");
const message = (e: unknown) => (e instanceof Error ? e.message : String(e));

export type Embedder = {
	/** Names the model for good: a vector is only ever compared with vectors of the same id. */
	id: string;
	/** Unit vectors, one per text, in order. A query and a passage are embedded differently by some models (E5). */
	embed(texts: string[], kind: "query" | "passage", signal?: AbortSignal): Promise<Float32Array[]>;
};

/** `v` with length 1; refuses one that has no direction. */
function unit(v: ArrayLike<number>, where: string): Float32Array {
	let n = 0;
	for (let i = 0; i < v.length; i++) n += v[i] * v[i];
	n = Math.sqrt(n);
	if (!Number.isFinite(n) || n === 0) throw new Error(`${where}: a vector is empty, zero or not finite`);
	return Float32Array.from(v, (x) => x / n);
}

/** The local embedding server at `endpoint` (services/PROTOCOL.md `embed.*`), asked now which model it holds. */
export async function serviceEmbedder(endpoint: string, timeoutMs = 60_000): Promise<Embedder> {
	const { url, token } = parseEndpoint(endpoint);
	const rpc = new RpcClient(url);
	rpc.token = token;
	const where = `embedding server ${url}`;
	const info = await rpc.call<{ model?: unknown }>("embed.info", {}, 10_000);
	if (typeof info?.model !== "string" || !info.model) throw new Error(`${where}: it names no model`);
	const id = info.model;
	return {
		id,
		async embed(texts, kind, signal) {
			const out: Float32Array[] = [];
			for (let i = 0; i < texts.length; i += BATCH) {
				const batch = texts.slice(i, i + BATCH);
				const r = await rpc.call<{ model?: unknown; vectors?: unknown }>(
					"embed.encode",
					{ texts: batch, kind },
					timeoutMs,
					[],
					signal,
				);
				// The server may have been restarted with another model since it was asked.
				if (r?.model !== id) throw new Error(`${where}: it now holds ${String(r?.model)}, not ${id}`);
				const v = r.vectors;
				if (!(v instanceof NdArray) || v.shape.length !== 2 || v.shape[0] !== batch.length)
					throw new Error(`${where}: not one vector per text`);
				const flat = v.toArray();
				for (let n = 0; n < batch.length; n++)
					out.push(unit(flat.slice(n * v.shape[1], (n + 1) * v.shape[1]), where));
			}
			return out;
		},
	};
}

/** An OpenAI-compatible embeddings API: `POST <base>/embeddings {model, input}`. It is sent the texts. */
export function apiEmbedder(base: string, model: string, key?: string, timeoutMs = 60_000): Embedder {
	const url = `${base.split("#")[0].replace(/\/+$/, "")}/embeddings`;
	const where = `embedding API ${url}`;
	return {
		id: `api:${model}`,
		async embed(texts, _kind, signal) {
			const out: Float32Array[] = [];
			for (let i = 0; i < texts.length; i += BATCH) {
				const batch = texts.slice(i, i + BATCH);
				const limit = AbortSignal.timeout(timeoutMs);
				let r: Response;
				let body: { data?: unknown };
				try {
					r = await fetch(url, {
						method: "POST",
						// A redirect would carry the key to another host.
						redirect: "error",
						headers: { "Content-Type": "application/json", ...(key ? { Authorization: `Bearer ${key}` } : {}) },
						body: JSON.stringify({ model, input: batch, encoding_format: "float" }),
						signal: signal ? AbortSignal.any([signal, limit]) : limit,
					});
					// The body of an error is not repeated: it can quote the key.
					if (!r.ok) throw new Error(`HTTP ${r.status}`);
					body = (await r.json()) as { data?: unknown };
				} catch (e) {
					throw new Error(`${where}: ${message(e)}`);
				}
				const got = new Array<Float32Array | undefined>(batch.length).fill(undefined);
				for (const d of Array.isArray(body?.data) ? (body.data as { index?: unknown; embedding?: unknown }[]) : [])
					if (Number.isInteger(d?.index) && Array.isArray(d.embedding) && (d.index as number) < batch.length)
						got[d.index as number] = unit(d.embedding as number[], where);
				if (got.some((v) => v === undefined)) throw new Error(`${where}: not one vector per text`);
				out.push(...(got as Float32Array[]));
			}
			return out;
		},
	};
}

type IndexFile = { model: string; dim: number; vectors: Record<string, string> };

const b64 = (v: Float32Array) => Buffer.from(v.buffer, v.byteOffset, v.byteLength).toString("base64");
const unb64 = (s: string) => {
	const b = Buffer.from(s, "base64");
	return new Float32Array(b.buffer.slice(b.byteOffset, b.byteOffset + (b.byteLength & ~3)));
};

/** Where the vectors of the records at `path` (a folder or a file) are kept: beside it, never in it. */
export const vectorsBeside = (path: string) => join(dirname(path), `${basename(path)}.vectors`);

/**
 * The passages' vectors of one model: read from `<dir>/<digest of the model's id>.json`, and written back with what had
 * to be embedded. Without a `dir`, with one under ~/.pi or one that cannot be written, they are kept for the session
 * only. A file that is damaged, or that says it is of another model, is not used, and is replaced.
 */
export class VectorIndex {
	embedder: Embedder;
	path: string | undefined;
	#vectors = new Map<string, Float32Array>();
	#dim: number | undefined;
	#readFrom: string | undefined;
	/** What happened to the texts asked for: embedded now, or found; and whether the last write reached the disk. */
	stats: { embedded: number; reused: number; stored: boolean } = { embedded: 0, reused: 0, stored: false };

	constructor(embedder: Embedder, dir?: string) {
		this.embedder = embedder;
		if (!dir) return;
		try {
			this.path = join(refuseUnderPi(dir, "retrieval: a vector index"), `${sha256(embedder.id).slice(0, 16)}.json`);
		} catch {
			this.path = undefined;
		}
	}

	/** Take the file's vectors that are not held yet. */
	#read() {
		if (!this.path) return;
		let f: IndexFile;
		try {
			const text = readFileSync(this.path, "utf8");
			const digest = sha256(text);
			if (digest === this.#readFrom) return;
			this.#readFrom = digest;
			f = JSON.parse(text);
		} catch {
			return;
		}
		if (f?.model !== this.embedder.id || !f.vectors || typeof f.vectors !== "object") return;
		for (const [digest, s] of Object.entries(f.vectors)) {
			if (this.#vectors.has(digest) || typeof s !== "string") continue;
			const v = unb64(s);
			if (v.length !== f.dim || v.length !== (this.#dim ?? v.length) || !v.every(Number.isFinite)) continue;
			this.#dim ??= v.length;
			this.#vectors.set(digest, v);
		}
	}

	#write() {
		this.stats.stored = false;
		if (!this.path || !this.#vectors.size) return;
		// What another worker of the same evaluation stored meanwhile is kept.
		this.#read();
		const file: IndexFile = {
			model: this.embedder.id,
			dim: this.#dim as number,
			vectors: Object.fromEntries(
				[...this.#vectors].sort(([a], [b]) => (a < b ? -1 : 1)).map(([k, v]) => [k, b64(v)]),
			),
		};
		const tmp = `${this.path}.${randomUUID()}.tmp`;
		try {
			mkdirSync(dirname(this.path), { recursive: true });
			writeFileSync(tmp, JSON.stringify(file), { flag: "wx" });
			renameSync(tmp, this.path);
			this.stats.stored = true;
		} catch {
			rmSync(tmp, { force: true });
		}
	}

	/** The passages' vectors, in order; those not held are embedded, and then stored. */
	async passages(texts: string[], signal?: AbortSignal): Promise<Float32Array[]> {
		this.#read();
		const digests = texts.map(sha256);
		const missing = new Map<string, string>();
		for (const [i, d] of digests.entries()) if (!this.#vectors.has(d)) missing.set(d, texts[i]);
		this.stats.reused += new Set(digests).size - missing.size;
		if (missing.size) {
			const made = await this.embedder.embed([...missing.values()], "passage", signal);
			for (const [i, d] of [...missing.keys()].entries()) {
				this.#check(made[i]);
				this.#vectors.set(d, made[i]);
			}
			this.stats.embedded += missing.size;
			this.#write();
		} else if (texts.length) this.stats.stored = this.path !== undefined && this.#readFrom !== undefined;
		return digests.map((d) => this.#vectors.get(d) as Float32Array);
	}

	#check(v: Float32Array) {
		this.#dim ??= v.length;
		if (v.length !== this.#dim)
			throw new Error(
				`${this.embedder.id} gives vectors of ${v.length} numbers and the index holds ${this.#dim}: it is not the model that made them`,
			);
	}

	async query(text: string, signal?: AbortSignal): Promise<Float32Array> {
		const [v] = await this.embedder.embed([text], "query", signal);
		this.#check(v);
		return v;
	}
}

/** An item's place: its index among the texts, the score it was ranked by, and the two similarities it has. */
export type Ranked = { index: number; score: number; lexical?: number; cosine?: number };

/** The k of `texts` most like `query`, best first. `index` is needed for dense and hybrid. */
export async function rankTexts(
	texts: string[],
	query: string,
	k: number,
	o: { mode: RetrievalMode; minScore?: number; index?: VectorIndex; signal?: AbortSignal },
): Promise<Ranked[]> {
	if (!texts.length || k <= 0) return [];
	const round = (x: number) => Number(x.toFixed(6));
	const best = (xs: Ranked[]) => xs.sort((a, b) => b.score - a.score || a.index - b.index);
	const lexical = o.mode === "dense" ? undefined : tfidf(texts, query);
	if (o.mode === "lexical")
		return best((lexical as number[]).map((score, index) => ({ index, score })))
			.filter((r) => r.score > 0 && r.score >= (o.minScore ?? 0))
			.slice(0, k);
	if (!o.index) throw new Error(`${o.mode} retrieval needs embeddings`);
	const vectors = await o.index.passages(texts, o.signal);
	const q = await o.index.query(query, o.signal);
	const cosine = vectors.map((v) => round(v.reduce((s, x, i) => s + x * q[i], 0)));
	const kept = (r: Ranked) => (r.cosine as number) >= (o.minScore ?? -Infinity);
	if (!lexical)
		return best(cosine.map((c, index) => ({ index, score: c, cosine: c })))
			.filter(kept)
			.slice(0, k);
	const share = (scores: number[], ranked: (s: number) => boolean) => {
		const order = scores.map((s, i) => ({ s, i })).filter((x) => ranked(x.s));
		order.sort((a, b) => b.s - a.s || a.i - b.i);
		return new Map(order.map((x, rank) => [x.i, 1 / (RRF_K + rank + 1)]));
	};
	const byWord = share(lexical, (s) => s > 0);
	const byVector = share(cosine, () => true);
	return best(
		texts.map((_, i) => ({
			index: i,
			score: round((byWord.get(i) ?? 0) + (byVector.get(i) ?? 0)),
			lexical: lexical[i],
			cosine: cosine[i],
		})),
	)
		.filter(kept)
		.slice(0, k);
}

/**
 * How a run ranks its in-context examples, when not by the TF-IDF alone (../capabilities/demos.ts): `index` gives the
 * vectors kept beside a demos file, or without one the episode store's.
 */
export type Ranking = {
	mode: RetrievalMode;
	minScore: number | undefined;
	index: (demosFile?: string) => VectorIndex | undefined;
};

/** The digest of a corpus as retrieval reads it: its texts, whatever their order. */
export const corpusDigest = (texts: string[]) => digestOf(texts.map(sha256).sort());
