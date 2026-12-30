import assert from "node:assert/strict";
import { spawnSync } from "node:child_process";
import { chmodSync, existsSync, mkdtempSync, readFileSync, rmSync, writeFileSync } from "node:fs";
import { createServer } from "node:http";
import type { AddressInfo } from "node:net";
import { tmpdir } from "node:os";
import { join } from "node:path";
import test, { type TestContext } from "node:test";
import { fileURLToPath } from "node:url";
import {
	foundLine,
	indexError,
	itemText,
	type LibraryIndex,
	type LibraryItem,
	passes,
	readIndex,
	searchLibrary,
	sizeGap,
} from "../src/infra/asset-library.ts";
import { VectorIndex } from "../src/infra/retrieval.ts";

const SCRIPT = fileURLToPath(new URL("../src/scripts/asset-library.mjs", import.meta.url));
const tmp = (t: TestContext) => {
	const dir = mkdtempSync(join(tmpdir(), "asset-library-"));
	t.after(() => rmSync(dir, { recursive: true, force: true }));
	return dir;
};
const run = (args: string[], env: Record<string, string> = {}) =>
	spawnSync(process.execPath, ["--experimental-strip-types", "--no-warnings", SCRIPT, ...args], {
		encoding: "utf8",
		env: { ...process.env, ...env },
	});

const item = (id: string, more: Partial<LibraryItem> = {}): LibraryItem => ({
	id,
	name: id,
	category: "",
	description: "",
	tags: [],
	size: null,
	placement: [],
	file: `${id}.glb`,
	format: "glb",
	source: "",
	licence: null,
	...more,
});
const LIBRARY: LibraryIndex = {
	format: 1,
	library: "things",
	layout: "manifest",
	root: "/nowhere",
	items: [
		item("chair_a", { category: "chairs", description: "a wooden chair", size: [0.5, 0.5, 1], placement: ["floor"], licence: "MIT" }),
		item("chair_b", { category: "chair", description: "a small wooden toy chair", size: [0.1, 0.05, 0.05], placement: ["object"] }),
		item("chair_c", { category: "office chair", description: "a wooden chair of unknown size" }),
		item("lamp", { category: "lamp", description: "a tall floor lamp", size: [1.6, 0.3, 0.3], placement: ["floor"], licence: "CC BY 4.0" }),
	], // biome-ignore format: a line each
	skipped: {},
};
const ids = (found: LibraryItem[]) => found.map((a) => a.id);

test("a search finds by words, among what passes the filters", async () => {
	const search = (query: string, o = {}) => searchLibrary(LIBRARY, query, 10, { mode: "lexical", ...o });
	assert.deepEqual(ids(await search("lamp")), ["lamp"]);
	assert.deepEqual(new Set(ids(await search("wooden chair"))), new Set(["chair_a", "chair_b", "chair_c"]));
	assert.deepEqual(await search("piano"), []);
	assert.deepEqual(ids(await search("wooden chair", { filter: { licensed: true } })), ["chair_a"]);
});

test("a filter says what an asset must be, and what is not known does not pass", () => {
	const kept = (f: Parameters<typeof passes>[1]) => ids(LIBRARY.items.filter((a) => passes(a, f)));
	assert.deepEqual(kept({ category: "Chairs" }), ["chair_a", "chair_b", "chair_c"]);
	assert.deepEqual(kept({ category: "office" }), ["chair_c"]);
	assert.deepEqual(kept({ category: "hair" }), [], "a part of a word is no word");
	assert.deepEqual(kept({ category: " " }), []);
	assert.deepEqual(kept({ placement: "floor" }), ["chair_a", "lamp"]);
	assert.deepEqual(kept({ max: 1 }), ["chair_a", "chair_b"]);
	assert.deepEqual(kept({ min: 0.5, max: 1.2 }), ["chair_a"]);
	assert.deepEqual(kept({ licences: ["mit", "CC0"] }), ["chair_a"]);
	assert.deepEqual(kept({}), ids(LIBRARY.items));
});

test("of the best by the words, those nearest to a size come first", async () => {
	const by = (size: [number, number, number], candidates?: number) =>
		searchLibrary(LIBRARY, "wooden chair", 3, { mode: "lexical", size, candidates });
	assert.deepEqual(ids(await by([0.05, 0.1, 0.05])), ["chair_b", "chair_a", "chair_c"]);
	// On its side it is the same size, and the lamp, though its size is near, is no chair.
	const large = await by([1, 0.5, 0.5]);
	assert.deepEqual(ids(large), ["chair_a", "chair_b", "chair_c"]);
	assert.equal(large[0].size_gap, 0);
	assert.equal(large[2].size_gap, null);
	assert.ok(Math.abs(sizeGap([1, 2, 3], [3, 2, 2]) - 1 / 3) < 1e-9);
});

test("a dense search asks the embedder and keeps its vectors", async (t) => {
	const dir = tmp(t);
	let asked = 0;
	const embedder = {
		id: "stand-in",
		async embed(texts: string[]) {
			asked += texts.length;
			// A stand-in: one direction for what one sits on, another for the rest.
			return texts.map((x) => Float32Array.from(/chair|seat/.test(x) ? [1, 0] : [0, 1]));
		},
	};
	const search = () =>
		searchLibrary(LIBRARY, "a seat", 9, { mode: "dense", minScore: 0.5, vectors: new VectorIndex(embedder, dir) });
	assert.deepEqual(ids(await search()), ["chair_a", "chair_b", "chair_c"]);
	assert.equal(asked, 5);
	await search();
	assert.equal(asked, 6, "only the query is new");
	await assert.rejects(() => searchLibrary(LIBRARY, "a seat", 9, { mode: "dense" }), /needs embeddings/);
});

test("an index that is none is refused", (t) => {
	assert.equal(indexError(LIBRARY), undefined);
	const bad = (change: object, why: RegExp) =>
		assert.match(indexError({ ...LIBRARY, items: [{ ...LIBRARY.items[0], ...change }] }) ?? "", why);
	bad({ licence: undefined }, /licence/);
	bad({ size: [1, 2] }, /size/);
	bad({ size: [1, 2, -1] }, /size/);
	bad({ tags: [1] }, /tags/);
	bad({ file: 1 }, /file/);
	assert.match(indexError({ ...LIBRARY, items: [LIBRARY.items[0], LIBRARY.items[0]] }) ?? "", /twice/);
	assert.match(indexError([]) ?? "", /no index/);
	const file = join(tmp(t), "x.json");
	writeFileSync(file, "{");
	assert.throws(() => readIndex(file), /x\.json/);
});

test("what an asset is found by, and its line", () => {
	assert.equal(itemText(LIBRARY.items[0]), "chair_a. chairs. a wooden chair");
	const lines = LIBRARY.items.map((a) => foundLine({ ...a, score: 0.5 }));
	assert.equal(lines[0], "0.500 chair_a: chair_a (chairs), 0.5 x 0.5 x 1 m, MIT");
	assert.match(lines[2], /size not known, licence not known$/);
});

test("the launcher searches, and says what is wrong with a line", (t) => {
	const file = join(tmp(t), "index.json");
	writeFileSync(file, JSON.stringify(LIBRARY));
	const out = run(["search", file, "wooden chair", "--k", "1", "--size", "0.1,0.05,0.05", "--category", "chair"]);
	assert.equal(out.status, 0, out.stderr);
	assert.deepEqual(ids(JSON.parse(out.stdout)), ["chair_b"]);
	assert.match(run(["search", file, "lamp", "--text"]).stdout, /^\S+ lamp: lamp, 1\.6 x/);
	const none = run(["search", file, "piano"]);
	assert.deepEqual([none.status, none.stdout.trim()], [1, "[]"]);
	for (const [args, why] of [
		[["search", file], /takes an index and the words/],
		[["search", file, "x", "--k", "0"], /--k/],
		[["search", file, "x", "--size", "1,2"], /--size/],
		[["search", file, "x", "--placement", "sky"], /--placement/],
		[["search", file, "x", "--retrieval", "dense"], /needs --embed/],
		[["search", file, "x", "--embed", "127.0.0.1:1"], /are for --retrieval/],
		[["take", file, "lamp"], /needs --assets/],
		[["take", file, "--assets", "s"], /usage/],
		[["fetch"], /usage/],
	] as [string[], RegExp][]) {
		const ran = run(args);
		assert.equal(ran.status, 1, args.join(" "));
		assert.match(ran.stderr, why);
	}
});

test("the launcher hands a job's options on as they are, and its refusal back", (t) => {
	const dir = tmp(t);
	const python = join(dir, "python");
	const seen = join(dir, "seen");
	// A stand-in for the interpreter: it writes down its arguments, one a line.
	writeFileSync(python, `#!/bin/sh\nprintf '%s\\n' "$@" > "${seen}"\n[ -z "$SAY" ] || { echo "scenes.library: $SAY" >&2; exit 4; }\necho '{"asset": "x"}'\n`); // biome-ignore format: one line
	chmodSync(python, 0o755);
	const args = () => readFileSync(seen, "utf8").trimEnd().split("\n");
	const took = run([
		"take",
		join(dir, "i.json"),
		"-odd id",
		"--assets",
		join(dir, "store"),
		"--mass",
		"0.3",
		"--python",
		python,
	]);
	assert.equal(took.status, 0, took.stderr);
	assert.equal(took.stdout, '{"asset": "x"}\n');
	assert.deepEqual(args(), ["-m", "pi_embodied_services.scenes.library", "take", "--index", join(dir, "i.json"), "--id=-odd id", "--store", join(dir, "store"), "--mass", "0.3"]); // biome-ignore format: one line
	run(["make", `--assets=${join(dir, "store")}`, "--text", "a $HOME; box", "--provider", "p"], {
		PI_EMBODIED_RL_PYTHON: python,
	});
	assert.deepEqual(args().slice(1), ["pi_embodied_services.scenes.generated", "--store", join(dir, "store"), "--text", "a $HOME; box", "--provider", "p"]); // biome-ignore format: one line
	const refused = run(["take", "i.json", "x", "--assets", "s", "--python", python], {
		SAY: "the index has no asset 'x'",
	});
	assert.equal(refused.status, 4);
	assert.equal(refused.stderr, "asset-library: the index has no asset 'x'\n");
});

test("the launcher asks an embedding API for a dense search and keeps the vectors beside the index", async (t) => {
	const dir = tmp(t);
	const file = join(dir, "index.json");
	writeFileSync(file, JSON.stringify(LIBRARY));
	const server = createServer((req, res) => {
		let body = "";
		req.on("data", (d) => {
			body += d;
		});
		req.on("end", () => {
			const { input } = JSON.parse(body) as { input: string[] };
			res.setHeader("content-type", "application/json");
			res.end(JSON.stringify({ data: input.map((x, index) => ({ index, embedding: /lamp|light/.test(x) ? [1, 0] : [0, 1] })) })); // biome-ignore format: one line
		});
	});
	await new Promise<void>((done) => server.listen(0, "127.0.0.1", done));
	t.after(() => server.close());
	const { spawn } = await import("node:child_process");
	const base = `http://127.0.0.1:${(server.address() as AddressInfo).port}/v1`;
	const child = spawn(process.execPath, ["--experimental-strip-types", "--no-warnings", SCRIPT, "search", file, "something that gives light", "--k", "1", "--retrieval", "dense", "--embed", base, "--embedding-model", "stand-in"]); // biome-ignore format: one line
	let [out, err] = ["", ""];
	child.stdout.on("data", (d) => {
		out += d;
	});
	child.stderr.on("data", (d) => {
		err += d;
	});
	assert.equal(await new Promise((done) => child.on("close", done)), 0, err);
	assert.deepEqual(ids(JSON.parse(out)), ["lamp"]);
	assert.ok(existsSync(`${file}.vectors`));
});
