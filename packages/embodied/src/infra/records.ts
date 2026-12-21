/**
 * Artifact records: the one record every pipeline (`infra/*`) and the revision gate (`evo/gate`, ./gate.ts) share.
 * A record is `{kind, id, digest, parents, produced_by: {pipeline, params, run}, created, body}`: `body` is what the
 * pipeline made (an eval report, a memory snapshot's file list, a skill's code, the elites a search kept), `digest` is the SHA-256 of its
 * canonical JSON, and `id` is `<kind>-<16 hex>` of the SHA-256 of the body with the parents: the same content made from
 * the same records always has the same id, and a report of the same episodes for another parent is another record.
 *
 * A store is a directory, `<store>/<kind>/<id>.json`, one file per record. A record is never rewritten: writing one
 * whose id is already there keeps the first (the same body and parents, so only `created` and `produced_by` could
 * differ), and a pipeline therefore never writes into another pipeline's artifact. Every parent must already be in the
 * store.
 *
 *   node src/scripts/eval-report.mjs <out dir> --suite libero --store <dir>     (an eval_report record)
 *   node src/scripts/gate.mjs ...                                                (revisions over these records)
 */

import { createHash } from "node:crypto";
import { existsSync, linkSync, mkdirSync, readdirSync, readFileSync, rmSync, writeFileSync } from "node:fs";
import { join } from "node:path";

export const KINDS = [
	"asset",
	"scene",
	"task",
	"checker",
	"expert",
	"trajectories",
	"annotations",
	"dataset",
	"reward",
	"checkpoint",
	"eval_report",
	"diagnosis",
	"skill",
	"memory",
	"harness",
	"archive",
] as const;
export type Kind = (typeof KINDS)[number];

export type Artifact<B = unknown> = {
	kind: Kind;
	id: string;
	digest: string;
	parents: string[];
	produced_by: { pipeline: string; params: Record<string, unknown>; run: string | null };
	created: string;
	body: B;
};

/** JSON with every object's keys sorted, no spaces: the bytes a digest is taken over. `undefined` is not JSON: refused. */
export function canonical(v: unknown): string {
	if (v === undefined || typeof v === "function" || typeof v === "symbol" || typeof v === "bigint")
		throw new Error(`canonical: ${typeof v} is not JSON`);
	if (typeof v === "number" && !Number.isFinite(v)) throw new Error(`canonical: ${v} is not JSON`);
	if (v === null || typeof v !== "object") return JSON.stringify(v);
	if (Array.isArray(v)) return `[${v.map(canonical).join(",")}]`;
	const keys = Object.keys(v).sort();
	return `{${keys.map((k) => `${JSON.stringify(k)}:${canonical((v as Record<string, unknown>)[k])}`).join(",")}}`;
}

export const digestOf = (body: unknown) => createHash("sha256").update(canonical(body)).digest("hex");

/** A record's id: its kind and the first 16 hex of the SHA-256 of `{body, parents}` (parents sorted). */
export const idOf = (kind: Kind, body: unknown, parents: string[]) =>
	`${kind}-${createHash("sha256")
		.update(canonical({ body, parents: [...parents].sort() }))
		.digest("hex")
		.slice(0, 16)}`;

const ID = /^([a-z_]+)-([0-9a-f]{16})$/;

/** The kind an id names, or undefined when it is not `<kind>-<16 hex>` of a known kind. */
export function kindOfId(id: string): Kind | undefined {
	const m = ID.exec(id);
	return m && (KINDS as readonly string[]).includes(m[1]) ? (m[1] as Kind) : undefined;
}

export function makeArtifact<B>(
	kind: Kind,
	body: B,
	o: { pipeline: string; params?: Record<string, unknown>; run?: string | null; parents?: string[]; created?: string },
): Artifact<B> {
	const parents = [...new Set(o.parents ?? [])].sort();
	return {
		kind,
		id: idOf(kind, body, parents),
		digest: digestOf(body),
		parents,
		produced_by: { pipeline: o.pipeline, params: o.params ?? {}, run: o.run ?? null },
		created: o.created ?? new Date().toISOString(),
		body,
	};
}

/** What is wrong with a record, or undefined: its fields, its kind, and that its id and digest are its body's. */
export function artifactError(a: unknown): string | undefined {
	if (!a || typeof a !== "object" || Array.isArray(a)) return "not an object";
	const r = a as Partial<Artifact>;
	if (!(KINDS as readonly unknown[]).includes(r.kind))
		return `kind ${JSON.stringify(r.kind)} is not one of ${KINDS.join(", ")}`;
	if (!("body" in r) || r.body === undefined) return "no body";
	if (!Array.isArray(r.parents) || r.parents.some((p) => typeof p !== "string" || !kindOfId(p)))
		return "parents must be a list of record ids";
	const p = r.produced_by;
	if (!p || typeof p.pipeline !== "string" || !p.pipeline || !p.params || typeof p.params !== "object")
		return "produced_by needs a pipeline and params";
	if (p.run !== null && typeof p.run !== "string") return "produced_by.run must be a string or null";
	if (typeof r.created !== "string" || Number.isNaN(Date.parse(r.created))) return "created is not a time";
	let digest: string;
	try {
		digest = digestOf(r.body);
	} catch (e) {
		return (e as Error).message;
	}
	if (r.digest !== digest) return `digest ${r.digest} is not its body's (${digest})`;
	const id = idOf(r.kind as Kind, r.body, r.parents);
	if (r.id !== id) return `id ${r.id} is not ${id}`;
	return undefined;
}

export const recordPath = (store: string, id: string) => {
	const kind = kindOfId(id);
	if (!kind) throw new Error(`${id} is not a record id (<kind>-<16 hex>)`);
	return join(store, kind, `${id}.json`);
};

/** Read one record; refused when it is missing or does not hold (artifactError), or holds another id. */
export function readArtifact<B = unknown>(store: string, id: string): Artifact<B> {
	const path = recordPath(store, id);
	if (!existsSync(path)) throw new Error(`${id}: no such record in ${store}`);
	const a = JSON.parse(readFileSync(path, "utf8")) as Artifact<B>;
	const bad = artifactError(a);
	if (bad) throw new Error(`${path}: ${bad}`);
	if (a.id !== id) throw new Error(`${path} holds ${a.id}, not ${id}`);
	return a;
}

export const hasArtifact = (store: string, id: string) => !!kindOfId(id) && existsSync(recordPath(store, id));

/**
 * Write a record. Returns the record the store holds and whether it was there already (then the first one is kept).
 * Refused: a record that does not hold, or a parent the store does not have.
 */
export function writeArtifact<B>(store: string, a: Artifact<B>): { record: Artifact<B>; existed: boolean } {
	const bad = artifactError(a);
	if (bad) throw new Error(`record ${a?.id ?? "?"}: ${bad}`);
	for (const p of a.parents)
		if (!hasArtifact(store, p)) throw new Error(`record ${a.id}: parent ${p} is not in ${store}`);
	const path = recordPath(store, a.id);
	if (existsSync(path)) return { record: readArtifact<B>(store, a.id), existed: true };
	mkdirSync(join(store, a.kind), { recursive: true });
	const tmp = `${path}.${process.pid}.tmp`;
	try {
		writeFileSync(tmp, `${JSON.stringify(a, null, 2)}\n`, { flag: "wx" });
		// A link never replaces a file: when another writer stored the same id meanwhile, its record (the same body) stays.
		linkSync(tmp, path);
	} catch (e) {
		if ((e as NodeJS.ErrnoException).code === "EEXIST" && existsSync(path))
			return { record: readArtifact<B>(store, a.id), existed: true };
		throw e;
	} finally {
		rmSync(tmp, { force: true });
	}
	return { record: a, existed: false };
}

/** The records of a store, of one kind or all, oldest first (then by id). */
export function listArtifacts(store: string, kind?: Kind): Artifact[] {
	const kinds = kind ? [kind] : KINDS.filter((k) => existsSync(join(store, k)));
	const out: Artifact[] = [];
	for (const k of kinds) {
		if (!existsSync(join(store, k))) continue;
		for (const f of readdirSync(join(store, k)).sort())
			if (f.endsWith(".json") && kindOfId(f.slice(0, -5)) === k) out.push(readArtifact(store, f.slice(0, -5)));
	}
	return out.sort((a, b) => (a.created === b.created ? (a.id < b.id ? -1 : 1) : a.created < b.created ? -1 : 1));
}

/** The store a script uses: `--store`, else $PI_EMBODIED_DIRS_RECORDS; refused when neither names one. */
export function storeDir(given: string | undefined): string {
	const s = given?.trim() || process.env.PI_EMBODIED_DIRS_RECORDS?.trim();
	if (!s) throw new Error("no record store: pass --store <dir> or set PI_EMBODIED_DIRS_RECORDS");
	return s;
}
