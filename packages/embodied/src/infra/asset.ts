/**
 * The body of an `asset` record (./records.ts): one definition, so every pipeline that makes assets writes the same
 * record and every reader (the revision gate, a training's report) tells them apart the same way.
 *
 * An asset says what it is in `asset`. The one sort there is today is `body`: a robot body compiled from parameters
 * (`evo/morphology`, ./morphology.ts). A later sort (a mesh, a texture, an articulated object of `infra/gen_asset`)
 * adds its own type to `AssetBody` and its own `asset` value; a reader that asks `isBodyAsset` keeps reading the
 * others as it did.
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

/** Every sort of asset a record's body may be. */
export type AssetBody = BodyAsset;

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
