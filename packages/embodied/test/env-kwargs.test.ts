import assert from "node:assert/strict";
import test from "node:test";
import { accountKwargsError, assetDigests, kwargsError, kwargsParam, parseKwargs } from "../src/infra/env-kwargs.ts";

const SHA = "ab".repeat(32);

test("--kwargs is one JSON object of keyword names, with whole numbers a record keeps exactly", () => {
	assert.deepEqual(parseKwargs(undefined), {});
	assert.deepEqual(parseKwargs("{}"), {});
	const text =
		'{"g": 9.81, "mode": "rgb", "n": -9007199254740991, "big": 1e300, "flag": true, "none": null, "nest": {"a b": [1, "x"]}}';
	assert.deepEqual(parseKwargs(text), {
		g: 9.81,
		mode: "rgb",
		n: -Number.MAX_SAFE_INTEGER,
		big: 1e300,
		flag: true,
		none: null,
		nest: { "a b": [1, "x"] },
	});
	// A string of digits is a string, and a float that is whole is a float to the job's Python.
	assert.deepEqual(parseKwargs('{"s": "9007199254740993", "f": 9007199254740993.0, "e": 1e16}'), {
		s: "9007199254740993",
		f: 9007199254740992,
		e: 1e16,
	});
	for (const [bad, why] of [
		["{g: 1}", /^--kwargs is not JSON: /],
		["", /^--kwargs is not JSON: /],
		["[1]", /^--kwargs must be a JSON object of keyword arguments, not \[1\]$/],
		['"g=1"', /^--kwargs must be a JSON object of keyword arguments, not "g=1"$/],
		["3", /^--kwargs must be a JSON object of keyword arguments, not 3$/],
		["null", /^--kwargs must be a JSON object of keyword arguments, not null$/],
		['{"a b": 1}', /^--kwargs: "a b" is not a keyword argument's name \(a Python identifier\)$/],
		['{"1a": 1}', /^--kwargs: "1a" is not a keyword argument's name/],
		['{"": 1}', /^--kwargs: "" is not a keyword argument's name/],
		['{"a\\n": 1}', /is not a keyword argument's name/],
		['{"a-b": 1}', /is not a keyword argument's name/],
		['{"id": "X-v0"}', /^--kwargs: id is gymnasium\.make's own argument, the environment's id \(--env\)$/],
		['{"n": 9007199254740992}', /^--kwargs: 9007199254740992 is a whole number past 9007199254740991: /],
		['{"n": -9007199254740992}', /^--kwargs: -9007199254740992 is a whole number past 9007199254740991/],
		['{"a": [0, {"b": 9007199254740993}]}', /^--kwargs: 9007199254740993 is a whole number past/],
		['{"x": 1e999}', /^--kwargs: x is not a finite number$/],
		['{"a": {"x": [-1e999]}}', /^--kwargs: a\.x\[0\] is not a finite number$/],
		['{"x": NaN}', /^--kwargs is not JSON: /],
	] as [string, RegExp][])
		assert.throws(
			() => parseKwargs(bad),
			(e: Error) => why.test(e.message),
			bad,
		);
	assert.throws(
		() => parseKwargs(`[${"1".repeat(200)}]`),
		(e: Error) => e.message.length < 140,
	);
});

test("an account's kwargs and assets are both there or neither, and a kwarg is in one of them", () => {
	const assets = { scene: { file: "/data/scene.xml", sha256: SHA } };
	assert.equal(accountKwargsError({}), undefined);
	assert.equal(accountKwargsError({ kwargs: {}, assets: {} }), undefined);
	assert.equal(accountKwargsError({ kwargs: { g: 1.5, big: 1e300, n: [1, { m: null }] }, assets }), undefined);
	for (const [account, why] of [
		[{ kwargs: {} }, "kwargs and assets are not both there"],
		[{ assets: {} }, "kwargs and assets are not both there"],
		[{ kwargs: null, assets: {} }, "kwargs: not an object of keyword arguments"],
		[{ kwargs: [], assets: {} }, "kwargs: not an object of keyword arguments"],
		[{ kwargs: "{}", assets: {} }, "kwargs: not an object of keyword arguments"],
		[{ kwargs: { "a b": 1 }, assets: {} }, 'kwargs: "a b" is not a keyword argument\'s name (a Python identifier)'],
		[{ kwargs: { id: 1 }, assets: {} }, "kwargs: id is gymnasium.make's own argument, the environment's id (--env)"],
		[{ kwargs: { x: [Number.POSITIVE_INFINITY] }, assets: {} }, "kwargs: x[0] is not a finite number"],
		[{ kwargs: { x: { y: Number.NaN } }, assets: {} }, "kwargs: x.y is not a finite number"],
		[{ kwargs: {}, assets: null }, "assets is not a table of files by kwarg name"],
		[{ kwargs: {}, assets: [] }, "assets is not a table of files by kwarg name"],
		[{ kwargs: {}, assets: { "a b": assets.scene } }, 'assets: "a b" is not a keyword argument\'s name'],
		[{ kwargs: { scene: "x" }, assets }, "assets: scene is among kwargs too"],
		[{ kwargs: {}, assets: { scene: SHA } }, "assets.scene.file is not a path"],
		[{ kwargs: {}, assets: { scene: null } }, "assets.scene.file is not a path"],
		[{ kwargs: {}, assets: { scene: { file: "", sha256: SHA } } }, "assets.scene.file is not a path"],
		[{ kwargs: {}, assets: { scene: { file: 3, sha256: SHA } } }, "assets.scene.file is not a path"],
		[{ kwargs: {}, assets: { scene: { file: "/f" } } }, "assets.scene.sha256 is not a SHA-256"],
		[
			{ kwargs: {}, assets: { scene: { file: "/f", sha256: SHA.toUpperCase() } } },
			"assets.scene.sha256 is not a SHA-256",
		],
		[{ kwargs: {}, assets: { scene: { file: "/f", sha256: `${SHA}0` } } }, "assets.scene.sha256 is not a SHA-256"],
	] as [Record<string, unknown>, string][])
		assert.equal(accountKwargsError(account), why, JSON.stringify(account));
	assert.equal(kwargsError({ big: 2 ** 60 }), undefined, "read back, a large float and a whole number are one double");
});

test("a composition compares the kwargs that are no files, and the files by digest without their paths", () => {
	// No kwargs is no key at all, as in a composition written before the jobs took any.
	assert.deepEqual(kwargsParam({}), {});
	assert.deepEqual(kwargsParam({ kwargs: {} }), {});
	assert.deepEqual(kwargsParam({ kwargs: { g: 0 } }), { kwargs: { g: 0 } });
	assert.deepEqual(assetDigests({}), {});
	assert.deepEqual(assetDigests({ assets: {} }), {});
	assert.deepEqual(
		assetDigests({
			assets: { scene: { file: "/a/scene.xml", sha256: SHA }, robot: { file: "/b", sha256: "c".repeat(64) } },
		}),
		{ scene: SHA, robot: "c".repeat(64) },
	);
});

test("a kwarg may bear a name every object inherits: only an account's own names count", () => {
	const file = { file: "/data/scene.xml", sha256: SHA };
	// As the launcher reads an account: JSON text, where `__proto__` is a name like any other.
	const account = (text: string) => JSON.parse(text) as Record<string, unknown>;
	const names = ["constructor", "toString", "valueOf", "hasOwnProperty", "__proto__"];
	for (const name of names) {
		// A file kwarg of that name, beside none and beside other kwargs: it is not "among kwargs too".
		assert.equal(accountKwargsError(account(`{"kwargs": {}, "assets": {"${name}": ${JSON.stringify(file)}}}`)), undefined, name); // biome-ignore format: one line
		assert.equal(accountKwargsError(account(`{"kwargs": {"g": 1}, "assets": {"${name}": ${JSON.stringify(file)}}}`)), undefined, name); // biome-ignore format: one line
		// A plain kwarg of that name, beside a file.
		assert.equal(accountKwargsError(account(`{"kwargs": {"${name}": 1}, "assets": {"scene": ${JSON.stringify(file)}}}`)), undefined, name); // biome-ignore format: one line
		// In both it is refused, as any name is.
		assert.equal(accountKwargsError(account(`{"kwargs": {"${name}": 1}, "assets": {"${name}": ${JSON.stringify(file)}}}`)), `assets: ${name} is among kwargs too`); // biome-ignore format: one line
		// --kwargs keeps it as the job's Python will read it, and a composition carries it.
		const parsed = parseKwargs(`{"${name}": "rgb", "g": 1}`);
		assert.deepEqual(Object.keys(parsed), [name, "g"]);
		assert.ok(Object.hasOwn(parsed, name) && parsed[name] === "rgb", name);
		assert.deepEqual(Object.keys(kwargsParam({ kwargs: parsed }).kwargs ?? {}), [name, "g"]);
		const digests = assetDigests(account(`{"assets": {"${name}": ${JSON.stringify(file)}}}`) as never);
		assert.ok(Object.hasOwn(digests, name) && digests[name] === SHA, name);
		assert.equal(JSON.stringify(digests), `{"${name}":"${SHA}"}`);
		// A number that is not finite under such a name is still found.
		assert.equal(kwargsError({ [name === "__proto__" ? "p" : name]: [Number.NaN] })?.endsWith("[0] is not a finite number"), true); // biome-ignore format: one line
	}
});
