/**
 * The body of an `asset` record (./records.ts): one definition, so every pipeline that makes assets writes the same
 * record and every reader (the revision gate, a training's report) tells them apart the same way.
 *
 * An asset says what it is in `asset`. There are two sorts: `body`, a robot body compiled from parameters
 * (`evo/morphology`, ./morphology.ts), and `articulated`, an object of links and joints compiled from a spec
 * (`infra/gen_asset`, ./gen-asset.ts). A later sort (a mesh, a texture) adds its own type to `AssetBody` and its own
 * `asset` value; a reader that asks `isBodyAsset` keeps reading the others as it did.
 */

import { type Artifact, digestOf, makeArtifact } from "./records.ts";

/**
 * A parametric body: the parameters in the normal form the body job states them in (with the compiler, the whole
 * body), their digest (`params_sha256`: of their canonical JSON, ./records.ts `digestOf`, so a reader can check it
 * and the same body written with other spacing or key order is the same record), the SHA-256 of the compiled model's
 * bytes (`body.xml`: the digest a job trained on it records under `assets.body`), and the versions of the compiler
 * and the MuJoCo that loaded the model. The model itself is not in the record: the compiler writes it again from
 * `params`.
 */
export type BodyAsset = {
	asset: "body";
	family: string;
	format: number;
	params: unknown;
	params_sha256: string;
	xml_sha256: string;
	compiler: number;
	mujoco: string;
};

/**
 * An articulated object: the spec as it was written (its JSON, parsed; with the compiler, the whole object) and the
 * digest of that (`spec_sha256`: of its canonical JSON, so other spacing or key order is the same), the SHA-256 of the
 * model of the object by itself (`asset.xml`), the versions of the compiler and of MuJoCo, and the checks that verified
 * it: their version, thresholds and readings by test. Only a verified object is a record, so `verdict` has one value;
 * a test that had nothing to say (`not_applicable`: no prior, no ground) is named and gave no reading. The readings are
 * a simulation's, so the same object checked on another MuJoCo is another record.
 */
export type ArticulatedAsset = {
	asset: "articulated";
	format: number;
	name: string;
	mount: "standing" | "mounted";
	links: number;
	joints: number;
	spec: unknown;
	spec_sha256: string;
	xml_sha256: string;
	compiler: number;
	mujoco: string;
	check: {
		version: number;
		verdict: "verified";
		thresholds: Record<string, unknown>;
		readings: Record<string, unknown>;
		not_applicable: string[];
	};
};

/** Every sort of asset a record's body may be. */
export type AssetBody = BodyAsset | ArticulatedAsset;

const SHA = /^[0-9a-f]{64}$/;
const isObject = (v: unknown): v is Record<string, unknown> => !!v && typeof v === "object" && !Array.isArray(v);

/** What is wrong with a body asset's fields, or undefined. */
export function bodyAssetError(body: unknown): string | undefined {
	if (!isObject(body)) return "not an object";
	if (body.asset !== "body") return 'asset is not "body"';
	if (typeof body.family !== "string" || !/^[a-z][a-z0-9_]{0,31}$/.test(body.family)) return "family is not a name";
	if (!Number.isInteger(body.format) || (body.format as number) < 1) return "format is not a version";
	if (!isObject(body.params)) return "params is not an object";
	if (!SHA.test(String(body.params_sha256))) return "params_sha256 is not a SHA-256";
	if (body.params_sha256 !== digestOf(body.params)) return "params_sha256 is not the digest of params";
	if (!SHA.test(String(body.xml_sha256))) return "xml_sha256 is not a SHA-256";
	if (!Number.isInteger(body.compiler) || (body.compiler as number) < 1) return "compiler is not a version";
	if (typeof body.mujoco !== "string" || !/^[\w.+-]{1,40}$/.test(body.mujoco)) return "mujoco is not a version";
	return undefined;
}

/** Whether an `asset` record's body is a body whose fields hold. Any other asset is not one, and is read as before. */
export const isBodyAsset = (body: unknown): body is BodyAsset => bodyAssetError(body) === undefined;

/** A body as an `asset` record; `pipeline` is the module that made it, `run` its directory. */
export function bodyAssetRecord(
	body: BodyAsset,
	o: { pipeline: string; params?: Record<string, unknown>; run?: string | null; parents?: string[] },
): Artifact<BodyAsset> {
	const wrong = bodyAssetError(body);
	if (wrong) throw new Error(`the body asset: ${wrong}`);
	return makeArtifact("asset", body, o);
}

/** What is wrong with an articulated asset's fields, or undefined. */
export function articulatedAssetError(body: unknown): string | undefined {
	if (!isObject(body)) return "not an object";
	if (body.asset !== "articulated") return 'asset is not "articulated"';
	if (!Number.isInteger(body.format) || (body.format as number) < 1) return "format is not a version";
	if (typeof body.name !== "string" || !/^[a-z][a-z0-9_]{0,31}$/.test(body.name)) return "name is not a name";
	if (body.mount !== "standing" && body.mount !== "mounted") return "mount is not standing or mounted";
	if (!Number.isInteger(body.links) || (body.links as number) < 2) return "links is not a count of links";
	if (body.joints !== (body.links as number) - 1) return "joints is not one less than the links";
	if (!isObject(body.spec)) return "spec is not an object";
	if (!SHA.test(String(body.spec_sha256))) return "spec_sha256 is not a SHA-256";
	if (body.spec_sha256 !== digestOf(body.spec)) return "spec_sha256 is not the digest of spec";
	if (!SHA.test(String(body.xml_sha256))) return "xml_sha256 is not a SHA-256";
	if (!Number.isInteger(body.compiler) || (body.compiler as number) < 1) return "compiler is not a version";
	if (typeof body.mujoco !== "string" || !/^[\w.+-]{1,40}$/.test(body.mujoco)) return "mujoco is not a version";
	const check = body.check;
	if (!isObject(check) || !Number.isInteger(check.version) || !isObject(check.thresholds) || !isObject(check.readings))
		return "check is not a report";
	if (!Array.isArray(check.not_applicable) || check.not_applicable.some((n) => typeof n !== "string"))
		return "check does not name the tests that did not apply";
	if (check.verdict !== "verified") return "the asset was not verified";
	return undefined;
}

/** Whether an `asset` record's body is an articulated object whose fields hold. */
export const isArticulatedAsset = (body: unknown): body is ArticulatedAsset =>
	articulatedAssetError(body) === undefined;

/** A verified articulated object as an `asset` record; `pipeline` is the module that made it, `run` its directory. */
export function articulatedAssetRecord(
	body: ArticulatedAsset,
	o: { pipeline: string; params?: Record<string, unknown>; run?: string | null; parents?: string[] },
): Artifact<ArticulatedAsset> {
	const wrong = articulatedAssetError(body);
	if (wrong) throw new Error(`the articulated asset: ${wrong}`);
	return makeArtifact("asset", body, o);
}
