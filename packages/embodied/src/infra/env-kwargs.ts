/**
 * The keyword arguments a services job makes its gymnasium environment with (`--kwargs`), on this side: the check a
 * launcher runs before an interpreter starts, and the reading of what a job's account says of them.
 *
 * `--kwargs` is one JSON object (the services' `rl/env_kwargs.py` states the same rules and checks them again): its
 * names are keyword names (Python identifiers; `id` is `gymnasium.make`'s own), its values any JSON. A whole number
 * past 2^53 - 1 is refused, as mpc.ts refuses such a seed: it is rounded when the account is read back, and the record
 * would name an argument the environment was not given. A launcher passes the text on as it was written.
 *
 * The job decides which kwargs are files (a string with a `/` in it that names an existing regular file, read against
 * the job's working directory, which is the launcher's) and writes two fields into its account: `kwargs`, the others as
 * given, and `assets`, the files by kwarg name with the path the environment was given and the SHA-256 of the bytes.
 * A report's composition (./eval-report.ts) compares the digests alone, as `assets`; the paths are never compared.
 */

export type Kwargs = Record<string, unknown>;
/** A job's account of the kwargs that named a file, by kwarg name. */
export type Assets = Record<string, { file: string; sha256: string }>;

const NAME = /^[A-Za-z_][A-Za-z0-9_]*$/;
const isObject = (v: unknown): v is Record<string, unknown> => !!v && typeof v === "object" && !Array.isArray(v);

/**
 * What is wrong with a kwargs object's names or numbers, or undefined. Which whole numbers are too large is judged
 * where the text is at hand (`parseKwargs`): read back from an account, a float the job was given (1e300) and a whole
 * number are the same double.
 */
export function kwargsError(v: unknown): string | undefined {
	if (!isObject(v)) return "not an object of keyword arguments";
	for (const name of Object.keys(v)) {
		if (!NAME.test(name)) return `${JSON.stringify(name)} is not a keyword argument's name (a Python identifier)`;
		if (name === "id") return "id is gymnasium.make's own argument, the environment's id (--env)";
	}
	const number = (x: unknown, where: string): string | undefined => {
		if (typeof x === "number") {
			if (!Number.isFinite(x)) return `${where} is not a finite number`;
		} else if (Array.isArray(x)) {
			for (const [i, y] of x.entries()) {
				const wrong = number(y, `${where}[${i}]`);
				if (wrong) return wrong;
			}
		} else if (isObject(x))
			for (const [k, y] of Object.entries(x)) {
				const wrong = number(y, `${where}.${k}`);
				if (wrong) return wrong;
			}
		return undefined;
	};
	for (const [name, x] of Object.entries(v)) {
		const wrong = number(x, name);
		if (wrong) return wrong;
	}
	return undefined;
}

/**
 * The object `--kwargs` holds (none given: no arguments), checked before an interpreter starts; throws otherwise.
 * A whole number is judged by how it was written: `1e300` is a float to the job's Python and is taken, while a
 * literal of digits past 2^53 - 1 is refused even where a double happens to hold it.
 */
export function parseKwargs(text: string | undefined): Kwargs {
	if (text === undefined) return {};
	let value: unknown;
	let large: string | undefined;
	try {
		value = JSON.parse(text, function (this: unknown, _key: string, v: unknown, context?: { source?: string }) {
			// Without the literal's text (a runtime before JSON.parse gave it), every whole double counts as one.
			const source = context?.source;
			const whole = source === undefined ? Number.isInteger(v) : /^-?\d+$/.test(source);
			if (typeof v === "number" && whole && !Number.isSafeInteger(v)) large ??= source ?? String(v);
			return v;
		} as (key: string, value: unknown) => unknown);
	} catch (e) {
		throw new Error(`--kwargs is not JSON: ${e instanceof Error ? e.message : e}`);
	}
	if (!isObject(value))
		throw new Error(`--kwargs must be a JSON object of keyword arguments, not ${text.trim().slice(0, 80)}`);
	if (large !== undefined)
		throw new Error(
			`--kwargs: ${large} is a whole number past ${Number.MAX_SAFE_INTEGER}: a record keeps no larger one exactly`,
		);
	const wrong = kwargsError(value);
	if (wrong) throw new Error(`--kwargs: ${wrong}`);
	return value;
}

/**
 * What is wrong with the `kwargs` and `assets` of a job's account, or undefined. An account written before the jobs
 * took kwargs has neither, and says so of an environment made with none; one field without the other is no account.
 */
export function accountKwargsError(account: Record<string, unknown>): string | undefined {
	const { kwargs, assets } = account;
	if (kwargs === undefined && assets === undefined) return undefined;
	if (kwargs === undefined || assets === undefined) return "kwargs and assets are not both there";
	const wrong = kwargsError(kwargs);
	if (wrong) return `kwargs: ${wrong}`;
	if (!isObject(assets)) return "assets is not a table of files by kwarg name";
	for (const [name, a] of Object.entries(assets)) {
		if (!NAME.test(name)) return `assets: ${JSON.stringify(name)} is not a keyword argument's name`;
		// Its own names only: `in` would find `constructor` and `toString` in every object.
		if (Object.hasOwn(kwargs as Kwargs, name)) return `assets: ${name} is among kwargs too`;
		if (!isObject(a) || typeof a.file !== "string" || !a.file) return `assets.${name}.file is not a path`;
		if (typeof a.sha256 !== "string" || !/^[0-9a-f]{64}$/.test(a.sha256))
			return `assets.${name}.sha256 is not a SHA-256`;
	}
	return undefined;
}

/**
 * The kwargs among a composition's params: `{kwargs}` with the ones that are no files, as given, and nothing when
 * there are none. So the params of a job given no kwargs are the ones a job wrote before the jobs took any, and the
 * two compose (a key that is null on one side and missing on the other would not: ./eval-report.ts compositionDiff).
 */
export const kwargsParam = (account: { kwargs?: Kwargs }): { kwargs?: Kwargs } =>
	account.kwargs && Object.keys(account.kwargs).length ? { kwargs: account.kwargs } : {};

/** The files an account's composition compares (`assets`): each kwarg's SHA-256, and no path. */
export const assetDigests = (account: { assets?: Assets }): Record<string, string> =>
	Object.fromEntries(Object.entries(account.assets ?? {}).map(([name, a]) => [name, a.sha256]));
