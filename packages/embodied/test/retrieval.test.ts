import assert from "node:assert/strict";
import {
	existsSync,
	mkdirSync,
	mkdtempSync,
	readdirSync,
	readFileSync,
	realpathSync,
	rmSync,
	symlinkSync,
	writeFileSync,
} from "node:fs";
import { createServer } from "node:http";
import type { AddressInfo } from "node:net";
import { tmpdir } from "node:os";
import { join } from "node:path";
import test, { type TestContext } from "node:test";
import type { ExtensionAPI } from "@earendil-works/pi-coding-agent";
import { Type } from "typebox";
import {
	clipped,
	lessonItems,
	MAX_RECALL_CHARS,
	RECALL_ENTRY,
	RECALL_TOOL,
	recall,
} from "../src/capabilities/recall.ts";
import { tfidf } from "../src/infra/episodes.ts";
import { buildReport, compositionDiff } from "../src/infra/eval-report.ts";
import { apiEmbedder, BATCH, type Embedder, rankTexts, serviceEmbedder, VectorIndex } from "../src/infra/retrieval.ts";
import { NON_MOTION } from "../src/planner/closed-loop.ts";
import { defineRobot, RESULT_ENTRY } from "../src/robot.ts";
import { deployFlags, useDeployment } from "./helpers/deployment.ts";

function tmp(t: TestContext) {
	const d = realpathSync(mkdtempSync(join(tmpdir(), "retrieval-")));
	t.after(() => rmSync(d, { recursive: true, force: true }));
	return d;
}

/** A stand-in for meaning: each group of words is one direction, so a paraphrase is near and shares no word. */
const MEANING = [
	["mug", "cup"],
	["saucer", "dish", "plate"],
	["stove", "hob", "burner"],
	["ignite", "turn", "light"],
	["drawer", "cabinet"],
];
const vectorOf = (text: string) => {
	const words = text.toLowerCase().split(/\W+/);
	return [...MEANING.map((g) => words.filter((w) => g.includes(w)).length), 0.1];
};
const unit = (v: number[]) => {
	const n = Math.hypot(...v);
	return Float32Array.from(v, (x) => x / n);
};
function standIn(id = "stand-in@1", of = vectorOf) {
	const asked: { texts: string[]; kind: string }[] = [];
	const embedder: Embedder = {
		id,
		async embed(texts, kind) {
			asked.push({ texts, kind });
			return texts.map((x) => unit(of(x)));
		},
	};
	return { embedder, asked };
}

const TEXTS = ["open the cabinet drawer", "put the cup on the dish", "turn on the stove", "wipe the table"];

/** The embedding server's RPC (services' components/embed_server.py) and an OpenAI-compatible API on one address. */
async function server(t: TestContext) {
	const state = {
		model: "stand-in@1",
		fail: false,
		short: false,
		calls: [] as { method: string; body: any; key?: string }[],
	};
	const http = createServer((req, res) => {
		let raw = "";
		req.on("data", (c) => {
			raw += c;
		});
		req.on("end", () => {
			const body = raw ? JSON.parse(raw) : {};
			const send = (status: number, value: unknown) => {
				res.writeHead(status, { "Content-Type": "application/json" });
				res.end(JSON.stringify(value));
			};
			if (req.url?.endsWith("/embeddings")) {
				state.calls.push({ method: "api", body, key: req.headers.authorization });
				if (state.fail) return send(401, { error: { message: `bad key ${req.headers.authorization}` } });
				const data = body.input.map((x: string, index: number) => ({ index, embedding: vectorOf(x) }));
				// Any order is allowed; `index` says which text each is of.
				return send(200, { data: (state.short ? data.slice(1) : data).reverse() });
			}
			const { method, params, kwargs } = body;
			const args = params ?? kwargs ?? {};
			if (req.method === "GET" || method === "healthz")
				return send(200, { ok: true, result: { status: "ok", service: "embed" }, status: "ok", service: "embed" });
			state.calls.push({ method, body: args });
			if (state.fail) return send(200, { ok: false, error: "out of memory" });
			if (method === "embed.info") return send(200, { ok: true, result: { model: state.model, dim: 6 } });
			const texts = state.short ? args.texts.slice(1) : args.texts;
			const flat = Float32Array.from(texts.flatMap((x: string) => [...unit(vectorOf(x))]));
			const vectors = {
				__ndarray__: Buffer.from(flat.buffer).toString("base64"),
				dtype: "<f4",
				shape: [texts.length, 6],
			};
			send(200, { ok: true, result: { vectors: { ...vectors, dtype: "float32" }, model: state.model, cut: 0 } });
		});
	});
	await new Promise<void>((r) => http.listen(0, "127.0.0.1", r));
	const close = () => {
		http.closeAllConnections();
		http.close();
	};
	t.after(close);
	return { state, close, url: `http://127.0.0.1:${(http.address() as AddressInfo).port}` };
}

test("lexical ranks by the TF-IDF, dense by the cosine, hybrid by both ranks: a paraphrase is found only with embeddings", async () => {
	const { embedder, asked } = standIn();
	const index = new VectorIndex(embedder);
	const query = "set a mug upon its saucer";
	assert.deepEqual(await rankTexts(TEXTS, query, 3, { mode: "lexical" }), []);
	const dense = await rankTexts(TEXTS, query, 2, { mode: "dense", index });
	assert.equal(dense[0].index, 1);
	assert.equal(dense[0].score, dense[0].cosine);
	assert.deepEqual(
		asked.map((a) => a.kind),
		["passage", "query"],
	);
	// "turn on the cup": the words favour the stove's text, the meaning the cup's; fused, each has 1/61 + 1/62.
	const both = await rankTexts(TEXTS, "the table cup", 4, { mode: "hybrid", index });
	const lexical = tfidf(TEXTS, "the table cup");
	assert.deepEqual(
		both.map((r) => r.lexical),
		both.map((r) => lexical[r.index]),
	);
	const cup = both.find((r) => r.index === 1);
	assert.ok(cup && cup.score > 1 / 61, "found by both");
	const drawer = both.find((r) => r.index === 0);
	assert.ok(
		drawer && drawer.lexical === 0 && drawer.score < 1 / 61,
		"without a shared word only the cosine's rank counts",
	);
	assert.deepEqual(await rankTexts([], query, 3, { mode: "dense", index }), []);
	assert.deepEqual(await rankTexts(TEXTS, query, 0, { mode: "dense", index }), []);
	await assert.rejects(rankTexts(TEXTS, query, 3, { mode: "hybrid" }), /needs embeddings/);
});

test("the least score is a similarity, in every mode, and equal scores keep their order", async () => {
	const index = new VectorIndex(standIn().embedder);
	const at = async (mode: "lexical" | "dense" | "hybrid", minScore?: number, query = "light the hob") =>
		(await rankTexts(TEXTS, query, 9, { mode, minScore, index })).map((r) => r.index);
	assert.deepEqual(await at("dense", 0.9), [2]);
	assert.deepEqual(await at("hybrid", 0.9), [2], "the fused score is far below 0.9: the cosine is compared");
	assert.equal((await at("dense")).length, 4);
	assert.deepEqual(await at("lexical", 0.99, "wipe the table"), [3]);
	assert.deepEqual(await at("lexical", 0.99, "wipe the stove"), []);
	const same = await rankTexts(["cup", "mug", "cup"], "mug", 3, { mode: "dense", index });
	assert.deepEqual(
		same.map((r) => r.index),
		[0, 1, 2],
	);
});

test("vectors are kept by text and model: reused, recomputed for a changed text, never mixed between models", async (t) => {
	const dir = join(tmp(t), "store.vectors");
	const run = async (texts: string[], s = standIn()) => {
		const index = new VectorIndex(s.embedder, dir);
		const vectors = await index.passages(texts);
		return { ...index.stats, asked: s.asked.flatMap((a) => a.texts), vectors };
	};
	const first = await run([...TEXTS, TEXTS[0]]);
	assert.deepEqual([first.embedded, first.reused, first.stored], [4, 0, true], "a repeated text is embedded once");
	const again = await run(TEXTS);
	assert.deepEqual([again.embedded, again.reused, again.stored, again.asked], [0, 4, true, []]);
	assert.deepEqual(again.vectors, first.vectors.slice(0, 4), "the same numbers from the file");
	const edited = await run([...TEXTS.slice(1), "open the top drawer"]);
	assert.deepEqual([edited.embedded, edited.reused, edited.asked], [1, 3, ["open the top drawer"]]);

	const other = await run(TEXTS, standIn("stand-in@2"));
	assert.deepEqual([other.embedded, other.reused], [4, 0]);
	assert.equal(readdirSync(dir).length, 2, "a file per model, and no temporary file left");

	// A file under this model's name that says it is another's, is cut short or holds a damaged vector is not used.
	const mine = readdirSync(dir).find((f) => JSON.parse(readFileSync(join(dir, f), "utf8")).model === "stand-in@1");
	const file = join(dir, mine as string);
	const good = JSON.parse(readFileSync(file, "utf8"));
	const all = (vectors: string) => Object.fromEntries(Object.keys(good.vectors).map((k) => [k, vectors]));
	const nan = Buffer.from(new Float32Array(6).fill(Number.NaN).buffer).toString("base64");
	for (const bad of [
		JSON.stringify({ ...good, model: "stand-in@2" }),
		"{",
		"null",
		JSON.stringify({ ...good, vectors: all("AAAA") }),
		JSON.stringify({ ...good, vectors: all(nan) }),
	]) {
		writeFileSync(file, bad);
		const r = await run(TEXTS);
		assert.deepEqual([r.embedded, r.reused, r.stored], [4, 0, true], bad.slice(0, 40));
		assert.deepEqual(r.vectors, first.vectors.slice(0, 4));
	}
	// Two workers of one evaluation: the later write keeps what the other stored.
	const [a, b] = [new VectorIndex(standIn().embedder, dir), new VectorIndex(standIn().embedder, dir)];
	await Promise.all([a.passages(["mug"]), b.passages(["hob"])]);
	assert.deepEqual((await run(["mug", "hob"])).embedded, 0);
});

test("an index that cannot be written is kept for the session; a model whose vectors change length is refused", async (t) => {
	const d = tmp(t);
	writeFileSync(join(d, "file"), "");
	const s = standIn();
	const index = new VectorIndex(s.embedder, join(d, "file", "vectors"));
	await index.passages(TEXTS);
	assert.deepEqual(index.stats, { embedded: 4, reused: 0, stored: false });
	await index.passages(TEXTS);
	assert.deepEqual([index.stats.embedded, index.stats.reused, s.asked.length], [4, 4, 1]);
	const grown = new VectorIndex(standIn("x", (x) => [...vectorOf(x), ...(x === "mug" ? [1] : [])]).embedder);
	await grown.passages(TEXTS);
	await assert.rejects(grown.query("mug"), /vectors of 7 numbers and the index holds 6/);
});

test("the local server: its model is asked first and must stay the same; a wrong answer is an error", async (t) => {
	const { state, url, close } = await server(t);
	const e = await serviceEmbedder(url);
	assert.equal(e.id, "stand-in@1");
	const many = Array.from({ length: BATCH + 1 }, (_, i) => `cup ${i}`);
	assert.equal((await e.embed(many, "passage")).length, BATCH + 1);
	assert.deepEqual(
		state.calls.map((c) => [c.method, c.body.kind, c.body.texts?.length]),
		[
			["embed.info", undefined, undefined],
			["embed.encode", "passage", BATCH],
			["embed.encode", "passage", 1],
		],
	);
	state.short = true;
	await assert.rejects(e.embed(["cup", "mug"], "query"), /not one vector per text/);
	state.short = false;
	state.model = "stand-in@2";
	await assert.rejects(e.embed(["cup"], "query"), /it now holds stand-in@2, not stand-in@1/);
	state.fail = true;
	await assert.rejects(e.embed(["cup"], "query"), /out of memory/);
	close();
	await assert.rejects(serviceEmbedder(url));
});

test("an OpenAI-compatible API: the model and key it is sent, vectors by index at length 1, and no key in an error", async (t) => {
	const { state, url } = await server(t);
	const e = apiEmbedder(`${url}/v1/`, "embed-small", "k-secret");
	assert.equal(e.id, "api:embed-small");
	const [mug, hob] = await e.embed(["mug", "hob"], "query");
	assert.deepEqual([mug, hob], [unit(vectorOf("mug")), unit(vectorOf("hob"))]);
	const { body, key } = state.calls[0];
	assert.deepEqual([body.model, body.input, key], ["embed-small", ["mug", "hob"], "Bearer k-secret"]);
	await apiEmbedder(url, "m").embed(["mug"], "query");
	assert.equal(state.calls[1].key, undefined);
	state.short = true;
	await assert.rejects(e.embed(["mug", "hob"], "query"), /not one vector per text/);
	state.fail = true;
	await assert.rejects(
		e.embed(["mug"], "query"),
		(err: Error) => /HTTP 401/.test(err.message) && !/secret/.test(err.message),
	);
});

test("lessons are the regular Markdown files of global/ and suite/, searched by title, when they apply and body", (t) => {
	const root = tmp(t);
	for (const d of ["global", "suite", "task_only", "_internal"]) mkdirSync(join(root, d));
	const note = "---\ntitle: Grasp a mug\napplies_when: the handle faces away\n---\nTurn the wrist first.\n";
	writeFileSync(join(root, "global", "mug.md"), note);
	writeFileSync(join(root, "suite", "plain.md"), "No frontmatter here.\n");
	writeFileSync(join(root, "suite", "empty.md"), "\n");
	writeFileSync(join(root, "global", "data.json"), "{}");
	writeFileSync(join(root, "task_only", "t.md"), "one task's recipe");
	writeFileSync(join(root, "_internal", "i.md"), "internal");
	symlinkSync(join(root, "_internal", "i.md"), join(root, "global", "link.md"));
	const items = lessonItems(root);
	assert.deepEqual(
		items.map((x) => x.id),
		["global/mug.md", "suite/plain.md"],
	);
	assert.equal(items[0].text, "Grasp a mug\nthe handle faces away\nTurn the wrist first.");
	assert.equal(items[0].shown, note.trim());
	assert.deepEqual(lessonItems(join(root, "none")), []);
	assert.deepEqual(clipped(["a", "b"]), ["a", "b"]);
	const long = clipped(["x".repeat(MAX_RECALL_CHARS - 1), "yyy", "z"]);
	assert.deepEqual([long.length, long[1]], [2, "y\n(cut: 2 more characters)"]);
});

/** The capability alone over a stub pi, with a memory library and a harness's tools. */
function alone(values: Record<string, unknown>, root?: string, skills: any[] = []) {
	const flags: Record<string, unknown> = {};
	const given = deployFlags(values);
	const entries: any[] = [];
	const tools = new Map<string, any>();
	const pi = {
		registerFlag: (name: string, spec: { default?: unknown }) => {
			flags[name] = name in given ? given[name] : spec.default;
		},
		getFlag: (name: string) => (name in flags ? flags[name] : given[name]),
		registerTool: (x: any) => tools.set(x.name, x),
		appendEntry: (type: string, data: any) => entries.push({ type, data }),
	} as unknown as ExtensionAPI;
	const rc = recall(pi, {
		robot: "toy",
		task: () => ({ task: "a", seed: "1" }),
		step: () => 4,
		memory: () => root,
		skills: () => skills,
		demos: () => undefined,
	});
	const call = async (args: Record<string, unknown>) => {
		const r = await tools.get(RECALL_TOOL).execute("1", args, undefined, undefined, {});
		assert.equal(r.content[0].text, JSON.stringify(r.details));
		return r.details;
	};
	return { rc, call, entries };
}

test("recall searches lessons and skills with the same call, and says when a library is missing or nothing is close", async (t) => {
	const root = tmp(t);
	mkdirSync(join(root, "global"));
	writeFileSync(join(root, "global", "cup.md"), "Lift the cup by its rim.");
	const { url } = await server(t);
	const skills = [{ name: "light_burner", source: "def light_burner():\n    '''Turn the knob.'''\n", sha256: "0" }];
	const f = alone({ recall: true, retrieval: "hybrid", embed: url }, root, skills);
	assert.equal(f.rc.configError(), undefined);
	await f.rc.start();
	assert.deepEqual(f.rc.tools(), [RECALL_TOOL]);
	const lesson = await f.call({ query: "hold a mug", from: "lessons", k: 1 });
	assert.deepEqual([lesson.matches[0].id, lesson.matches[0].text], ["global/cup.md", "Lift the cup by its rim."]);
	const skill = await f.call({ query: "ignite the hob", from: "skills" });
	assert.equal(skill.matches[0].text, skills[0].source.trim());
	assert.match((await f.call({ query: "x", from: "episodes" })).error, /no episodes library; it has lessons, skills/);
	assert.match((await f.call({ query: "  ", from: "lessons" })).error, /1 to 1000 characters/);
	assert.deepEqual(
		f.entries.map((e) => [e.type, e.data.from, e.data.step, "error" in e.data]),
		[
			[RECALL_ENTRY, "lessons", 4, false],
			[RECALL_ENTRY, "skills", 4, false],
			[RECALL_ENTRY, "episodes", 4, true],
			[RECALL_ENTRY, "lessons", 4, true],
		],
	);
	const { retrieval } = f.rc.result() as any;
	assert.deepEqual([retrieval.recalls, retrieval.recall_errors], [{ lessons: 1, skills: 1 }, 2]);
	assert.ok(
		!existsSync(join(root, "_internal")) && readdirSync(root).length === 1,
		"nothing is written in the library",
	);

	const words = alone({ recall: true }, root);
	assert.equal(words.rc.configError(), undefined);
	await words.rc.start();
	words.rc.tools();
	const none = await words.call({ query: "hold a mug", from: "lessons" });
	assert.deepEqual([none.searched, none.matches], [1, []]);
	assert.match(none.note, /go by what you observe/);
	assert.equal((await words.call({ query: "lift a cup", from: "lessons" })).matches[0].id, "global/cup.md");
	await assert.rejects(alone({ recall: true }).rc.start(), /--recall has nothing to search/);
});

const episode = (id: string, language: string, summary: string, o: Record<string, unknown> = {}) => ({
	id,
	robot: "toy",
	task: { task: language, seed: "3" } as Record<string, string>,
	success: true,
	summary,
	planner: "model",
	models: ["m"],
	turns: 1,
	calls: [{ name: "move", args: { x: 1 } }],
	calls_omitted: 0,
	source: { file: `${id}.jsonl`, sha256: id },
	created: null,
	...o,
});
function storeOf(
	d: string,
	episodes = [
		episode("aa", "put the cup on the dish", "set it down"),
		episode("bb", "turn on the stove", "rotated the knob"),
		episode("cc", "stow the kettle", "left it by the drawer"),
		episode("dd", "light the hob", "failed", { success: false }),
		episode("ee", "ignite the hob", "this very instance", { task: { task: "ignite the hob", seed: "1" } }),
	],
) {
	const store = join(d, "store");
	mkdirSync(join(store, "toy"), { recursive: true });
	for (const e of episodes) writeFileSync(join(store, "toy", `${e.id}.json`), JSON.stringify(e));
	return store;
}

/** A toy robot through defineRobot; `values` are its command line. */
async function toy(values: Record<string, unknown>, o: { provider?: string } = {}) {
	const handlers = new Map<string, ((e: any, c: any) => any)[]>();
	const flags: Record<string, unknown> = {};
	const given: Record<string, unknown> = deployFlags({ task: "ignite the hob", seed: "1", ...values });
	const entries: { type: string; data: any }[] = [];
	const tools = new Map<string, any>();
	const notes: string[] = [];
	let active: string[] = [];
	const pi = {
		on: (name: string, fn: any) => handlers.set(name, [...(handlers.get(name) ?? []), fn]),
		registerFlag: (name: string, spec: { default?: unknown }) => {
			flags[name] = name in given ? given[name] : spec.default;
		},
		getFlag: (name: string) => (name in flags ? flags[name] : given[name]),
		registerProvider: () => {},
		registerTool: (tool: any) => tools.set(tool.name, tool),
		registerCommand: () => {},
		setActiveTools: (names: string[]) => {
			active = names;
		},
		getActiveTools: () => active,
		getThinkingLevel: () => "off",
		appendEntry: (type: string, data: any) => entries.push({ type, data }),
		events: { emit: () => {}, on: () => () => {} },
	} as unknown as ExtensionAPI;
	const ctx = {
		hasUI: true,
		cwd: "/",
		ui: { notify: (text: string) => notes.push(text), setWidget: () => {} },
		model: { provider: o.provider ?? "p", id: "m" },
		sessionManager: { getBranch: () => [], getSessionId: () => "s" },
		abort: () => {},
		shutdown: () => {},
		waitForIdle: async () => {},
	};
	const error = console.error;
	console.error = (...a: unknown[]) => notes.push(a.map(String).join(" "));
	let started = false;
	try {
		defineRobot(pi, {
			name: "toy",
			task: ["task", "seed"],
			keepImages: 1,
			prompt: () => "TOY PROMPT",
			start: async () => {
				started = true;
				return ["finish"];
			},
			result: () => ({}),
			finish: {
				description: "finish",
				parameters: Type.Object({ status: Type.String(), summary: Type.String() }),
				result: (p) => ({ content: [{ type: "text", text: p.status }], details: p }),
			},
		});
		for (const fn of handlers.get("session_start") ?? []) await fn({ type: "session_start" }, ctx);
	} finally {
		console.error = error;
		process.exitCode = undefined;
	}
	const emit = async (name: string, extra = {}) => {
		const out = [];
		for (const fn of handlers.get(name) ?? []) out.push(await fn({ type: name, ...extra }, ctx));
		return out;
	};
	return {
		started: () => started,
		tools,
		active: () => active,
		refused: notes.find((l) => l.includes("toy unavailable") || l.includes("[toy] unavailable")),
		entries,
		recall: async (args: Record<string, unknown>) =>
			(await tools.get(RECALL_TOOL).execute("1", args, undefined, undefined, ctx)).details,
		prompt: async () => {
			let systemPrompt = "BASE";
			for (const fn of handlers.get("before_agent_start") ?? [])
				systemPrompt = (await fn({ type: "before_agent_start", systemPrompt }, ctx))?.systemPrompt ?? systemPrompt;
			return systemPrompt;
		},
		result: async () => {
			await emit("agent_start");
			await emit("session_shutdown");
			return entries.find((e) => e.type === RESULT_ENTRY)?.data;
		},
	};
}

test("without the flags a run is what it was: the TF-IDF's examples, no tool, no field, no digest", async (t) => {
	const store = storeOf(tmp(t));
	const f = await toy({ demos: "2", "demos-dir": store });
	assert.equal(f.refused, undefined);
	assert.ok(!f.tools.has(RECALL_TOOL));
	await f.prompt();
	const r = await f.result();
	assert.ok(!("retrieval" in r) && !("retrieval" in r.demos) && !("retrieval_digest" in r.context_version));
	assert.deepEqual(r.demos.retrieved, [], "no word is shared");
	assert.ok(!existsSync(join(store, "toy.vectors")));
});

test("--demos with embeddings shows the paraphrase, keeps the vectors beside the store and records how", async (t) => {
	const { url } = await server(t);
	const store = storeOf(tmp(t));
	const run = async (retrieval: string, extra = {}) => {
		const f = await toy({ demos: "1", "demos-dir": store, retrieval, embed: url, ...extra });
		assert.equal(f.refused, undefined);
		return { prompt: await f.prompt(), r: await f.result() };
	};
	const { prompt, r } = await run("dense");
	assert.match(prompt, /turn on the stove/);
	assert.doesNotMatch(prompt, /light the hob|very instance/, "neither a failure nor the same task instance");
	assert.deepEqual([r.demos.retrieval, r.demos.retrieved[0].id], ["dense", "bb"]);
	assert.equal(r.demos.retrieved[0].cosine, r.demos.retrieved[0].score);
	assert.deepEqual(r.retrieval, {
		mode: "dense",
		min_score: null,
		embedding: "stand-in@1",
		index: { episodes: { embedded: 3, reused: 0, stored: true } },
	});
	assert.match(r.context_version.retrieval_digest, /^[0-9a-f]{64}$/);
	assert.equal(readdirSync(join(store, "toy.vectors")).length, 1);
	const second = await run("hybrid");
	assert.deepEqual(second.r.retrieval.index.episodes, { embedded: 0, reused: 3, stored: true });
	assert.equal(second.r.demos.retrieved[0].lexical, 0);
	const none = await run("dense", { task: "stow the mug", "retrieval-min-score": "0.9" });
	assert.deepEqual(none.r.demos.retrieved, []);
	assert.ok(none.r.modules.includes("mem/retrieval"));
});

test("a demos file is ranked by embeddings too, its vectors beside the file", async (t) => {
	const { url } = await server(t);
	const d = tmp(t);
	const file = join(d, "demos.json");
	const example = (id: string, task: string) => ({ id, task: { task }, text: `how ${id} was done` });
	writeFileSync(
		file,
		JSON.stringify({
			source: "a paper",
			examples: [example("e1", "stow the cup"), example("e2", "turn on the stove")],
		}),
	);
	const f = await toy({ demos: "1", "demos-file": file, retrieval: "dense", embed: url });
	assert.equal(f.refused, undefined);
	assert.match(await f.prompt(), /how e2 was done/);
	const r = await f.result();
	assert.deepEqual([r.demos.retrieval, r.demos.retrieved[0].id], ["dense", "e2"]);
	assert.ok(existsSync(join(d, "demos.json.vectors")) && !readFileSync(file, "utf8").includes("stand-in"));
	assert.ok(!r.modules.includes("mem/episodes"));
});

test("--recall searches the store: whole episodes, none of this instance or failed; a failure is an error, not other results", async (t) => {
	const { url, state } = await server(t);
	const store = storeOf(tmp(t));
	const f = await toy({ recall: true, "demos-dir": store, retrieval: "hybrid", embed: url });
	assert.equal(f.refused, undefined);
	assert.ok(f.active().includes(RECALL_TOOL) && NON_MOTION.has(RECALL_TOOL));
	const got = await f.recall({ query: "ignite the hob", from: "episodes", k: 9 });
	assert.deepEqual([got.searched, got.matches.length, got.matches[0].id], [3, 3, "bb"]);
	assert.match(got.matches[0].text, /turn on the stove/);
	assert.match(got.matches[0].text, /rotated the knob/);
	state.fail = true;
	const down = await f.recall({ query: "turn on the stove", from: "episodes" });
	assert.deepEqual(Object.keys(down), ["error"]);
	const r = await f.result();
	assert.deepEqual([r.extras, r.retrieval.recalls, r.retrieval.recall_errors], [["recall"], { episodes: 1 }, 1]);
	assert.ok(r.modules.includes("mem/retrieval") && r.modules.includes("mem/episodes"));
	assert.ok(!r.modules.includes("loop/demos"));
});

test("what cannot work stops the robot before it boots", async (t) => {
	const d = tmp(t);
	const store = storeOf(d);
	const { url, state, close } = await server(t);
	const demos = { demos: "1", "demos-dir": store };
	const refused = async (values: Record<string, unknown>, why: RegExp, o = {}) => {
		const f = await toy(values, o);
		assert.match(f.refused ?? "", why, JSON.stringify(values));
		assert.ok(!f.started());
	};
	await refused({ ...demos, retrieval: "bm25" }, /--retrieval is one of lexical, dense, hybrid/);
	await refused({ ...demos, "retrieval-min-score": "high" }, /a number from -1 to 1/);
	await refused({ ...demos, "retrieval-min-score": "1.5" }, /a number from -1 to 1/);
	await refused({ ...demos, "embedding-model": "m" }, /--embedding-model needs --retrieval dense or hybrid/);
	await refused({ retrieval: "dense", embed: url }, /--retrieval dense ranks nothing here/);
	await refused({ "retrieval-min-score": "0.5" }, /--retrieval-min-score ranks nothing here/);
	await refused({ recall: true }, /--recall has nothing to search/);
	const on = { recall: true, "demos-dir": store };
	await refused({ ...on, "vla-alone": "pi0" }, /--recall cannot run with --vla-alone/);
	await refused({ ...on, units: "true" }, /--recall cannot run in pure --units mode/);
	await refused(on, /--recall cannot run with a replay\/ model/, { provider: "replay" });
	useDeployment({ services: { embed: "off" } });
	await refused({ ...demos, retrieval: "dense", embed: "off" }, /needs services\.embed/);
	state.fail = true;
	await refused({ ...demos, retrieval: "dense", embed: url }, /--retrieval dense: .*out of memory/);
	await refused({ ...demos, retrieval: "dense", embed: `${url}/v1`, "embedding-model": "m" }, /HTTP 401/);
	close();
	await refused({ ...demos, retrieval: "hybrid", embed: url }, /--retrieval hybrid: .*--serve-models embed/);
});

test("the report keeps old runs as they were and tells apart another mode, model and store", async (t) => {
	const { url, state } = await server(t);
	const d = tmp(t);
	const store = storeOf(d);
	const run = async (values: Record<string, unknown>) => {
		const f = await toy({ demos: "1", "demos-dir": store, ...values });
		assert.equal(f.refused, undefined);
		await f.prompt();
		return f.result();
	};
	let n = 0;
	const report = (r: Record<string, unknown>) => {
		const dir = join(d, `eval-${n++}`);
		mkdirSync(join(dir, "ep"), { recursive: true });
		writeFileSync(join(dir, "ep", "result.json"), JSON.stringify(r));
		return buildReport(dir);
	};
	const plain = await run({});
	const flags = ["retrieval", "retrieval-min-score", "embedding-model", "recall"];
	const params = Object.fromEntries(Object.entries(plain.params).filter(([k]) => !flags.includes(k)));
	assert.equal(JSON.stringify(report(plain).composition), JSON.stringify(report({ ...plain, params }).composition));
	const dense = { retrieval: "dense", embed: url };
	const a = report(await run(dense)).composition;
	assert.deepEqual(compositionDiff(a, report(await run(dense)).composition), {}, "a kept index changes nothing");
	assert.ok("params" in compositionDiff(report(plain).composition, a));
	state.model = "stand-in@2";
	assert.deepEqual(Object.keys(compositionDiff(a, report(await run(dense)).composition)), ["retrieval"]);
	state.model = "stand-in@1";
	writeFileSync(join(store, "toy", "ff.json"), JSON.stringify(episode("ff", "wipe the table", "wiped")));
	assert.ok("retrieval" in compositionDiff(a, report(await run(dense)).composition));
});
