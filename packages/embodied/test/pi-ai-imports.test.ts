import assert from "node:assert/strict";
import { existsSync, readdirSync, readFileSync } from "node:fs";
import { dirname, join, relative, resolve } from "node:path";
import { test } from "node:test";
import { fileURLToPath } from "node:url";
import type { Model } from "@earendil-works/pi-ai";
// A test runs under plain node, where pi-ai's subpaths resolve: these are the originals ../src/planner/fan-out.ts copies.
import { sendsTemperature as piSendsTemperature } from "@earendil-works/pi-ai/api/openai-temperature";
import { resolveSamplingParams as piResolveSamplingParams } from "@earendil-works/pi-ai/api/simple-options";
import { resolveSamplingParams, sendsTemperature } from "../src/planner/fan-out.ts";

/** The repository's packages. */
const PACKAGES = fileURLToPath(new URL("../../", import.meta.url));
const SRC = join(PACKAGES, "embodied/src");
/** What pi loads an extension's imports with (packages/coding-agent/src/core/extensions). */
const EXTENSIONS = join(PACKAGES, "coding-agent/src/core/extensions");
/** The module a built pi gives an extension for `@earendil-works/pi-ai`. */
const VIEW = join(EXTENSIONS, "pi-ai-extension-view.ts");
const ROOT = "@earendil-works/pi-ai";

/** The pi-ai specifiers one of pi's module maps names as its keys (`"@earendil-works/pi-ai/...": ...`). */
const keysIn = (file: string) =>
	new Set(
		[
			...readFileSync(join(EXTENSIONS, file), "utf8").matchAll(/["'](@earendil-works\/pi-ai(?:\/[^"']+)?)["']\s*:/g),
		].map((m) => m[1]),
	);

/** The files under `dir` jiti would load as modules. */
const sources = (dir: string) =>
	readdirSync(dir, { withFileTypes: true, recursive: true })
		.filter((e) => e.isFile() && /\.[cm]?[jt]s$/.test(e.name))
		.map((e) => join(e.parentPath, e.name));

/** Where a pi-ai source's `export *` leads: a file beside it, or pi-ai's entry point (dist/<x>.js is built from src/<x>.ts). */
function moduleFile(from: string, specifier: string): string {
	const entry = /^@earendil-works\/pi-ai(?:\/(.+))?$/.exec(specifier);
	const file = specifier.startsWith(".")
		? resolve(dirname(from), specifier).replace(/\.js$/, ".ts")
		: entry
			? join(PACKAGES, "ai/src", `${entry[1] ?? "index"}.ts`)
			: undefined;
	assert.ok(
		file && existsSync(file),
		`${relative(PACKAGES, from)} re-exports ${specifier}, which this test cannot follow`,
	);
	return file;
}

/**
 * The names a module's source exports, types among them, following its `export *` chains. A line-start reading of
 * biome-formatted sources: the test checks it against the names the view exports when it is loaded.
 */
function exportsOf(file: string, seen = new Set<string>()): Set<string> {
	const names = new Set<string>();
	if (seen.has(file)) return names;
	seen.add(file);
	const src = readFileSync(file, "utf8");
	for (const [, specifier] of src.matchAll(/^export\s+\*\s+from\s+["']([^"']+)["']/gm))
		for (const name of exportsOf(moduleFile(file, specifier), seen)) names.add(name);
	for (const [, name] of src.matchAll(/^export\s+\*\s+as\s+([\w$]+)/gm)) names.add(name);
	for (const [, list] of src.matchAll(/^export\s+(?:type\s+)?\{([^}]*)\}/gm))
		for (const item of list.split(",")) {
			const name = item
				.trim()
				.replace(/^type\s+/, "")
				.split(/\s+as\s+/)
				.at(-1);
			if (name) names.add(name);
		}
	for (const [, name] of src.matchAll(
		/^export\s+(?:declare\s+)?(?:async\s+)?(?:abstract\s+)?(?:function\*?|class|const\s+enum|const|let|var|enum|type|interface|namespace)\s+([\w$]+)/gm,
	))
		names.add(name);
	return names;
}

test("what ../src imports from pi-ai a built pi gives an extension: the root or a subpath pi's loader maps, and from the root only names its extension view exports", async () => {
	// A built pi (packages/coding-agent/src/core/extensions/loader.ts) maps the pi-ai root, and a few of its subpaths, to
	// modules of its own; the root is its extension view. Any other subpath lands under the view's file and cannot be
	// found, so the extension fails to load, which tests that import ../src directly never see. A compiled pi names
	// the same modules in virtual-modules.ts: a subpath must be in both maps.
	const loader = keysIn("loader.ts");
	const virtual = keysIn("virtual-modules.ts");
	assert.ok(loader.has(ROOT) && virtual.has(ROOT), "the maps were read from loader.ts and virtual-modules.ts");
	const mapped = [...loader].filter((s) => virtual.has(s));
	const view: Record<string, unknown> = await import(VIEW);
	const viewNames = exportsOf(VIEW);
	for (const name of Object.keys(view))
		assert.ok(viewNames.has(name), `the view's export ${name} was read from its source`);

	const problems: string[] = [];
	let roots = 0;
	for (const file of sources(SRC)) {
		const src = readFileSync(file, "utf8");
		const at = relative(SRC, file);
		// Quoted, as code writes a specifier (a comment's backticks name one), or a template literal imported at run time.
		const specifiers = [
			...src.matchAll(/(["'])(@earendil-works\/pi-ai(?:\/[^"'\s]*)?)\1|import\(\s*`(@earendil-works\/pi-ai[^`]*)`/g),
		].map((m) => m[2] ?? m[3]);
		for (const s of specifiers) if (!mapped.includes(s)) problems.push(`${at}: ${s} is no module pi's loader maps`);
		// Each root import is a declaration at a line's start (biome's layout) that names what it takes.
		const declarations = [
			...src.matchAll(/^(?:import|export)\s+(?:(type)\s+)?(?:([^;]*?)\s+from\s+)?["']@earendil-works\/pi-ai["']/gm),
		];
		const named = specifiers.filter((s) => s === ROOT).length;
		if (declarations.length !== named)
			problems.push(
				`${at}: ${named - declarations.length} of its imports of the root are not declarations this test reads`,
			);
		for (const [, whole, clause = ""] of declarations) {
			const items = (/\{([^}]*)\}/.exec(clause)?.[1] ?? "")
				.split(",")
				.map((x) => x.trim())
				.filter(Boolean);
			const outside = clause
				.replace(/\{[^}]*\}/, "")
				.replace(/,/g, " ")
				.trim();
			if (outside.startsWith("*"))
				problems.push(`${at}: ${clause} takes the whole root, whose names this test cannot check: name them`);
			else if (outside) items.push("default");
			for (const item of items) {
				const type = Boolean(whole) || item.startsWith("type ");
				const name = item.replace(/^type\s+/, "").split(/\s+as\s+/)[0];
				roots++;
				// A value is looked up in the view pi loads; a type, which pi's loader erases, among the names its source
				// exports.
				if (!(type ? viewNames.has(name) : name in view))
					problems.push(`${at}: ${name}${type ? " (a type)" : ""} is not exported by the extension view`);
			}
		}
	}
	assert.ok(roots > 0, "the root imports were read");
	assert.deepEqual(problems, []);
});

test("../src/planner/fan-out.ts's copies of pi-ai's sendsTemperature and resolveSamplingParams answer as pi-ai's own", () => {
	for (const supports of [true, false, "effort-none"] as const)
		for (const effort of [undefined, "none", "minimal", "low", "high"])
			assert.equal(
				sendsTemperature(supports, effort),
				piSendsTemperature(supports, effort),
				`${supports} at ${effort}`,
			);
	const base: Model<"openai-completions"> = {
		id: "m",
		name: "m",
		api: "openai-completions",
		provider: "p",
		baseUrl: "",
		reasoning: true,
		input: ["text"],
		cost: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0 },
		contextWindow: 65_536,
		maxTokens: 16_384,
	};
	const byLevel = { off: { temperature: 0.2 }, low: { temperature: 0.6, top_k: 40 }, high: { top_p: 0.8 } };
	const models: Model<"openai-completions">[] = [
		base,
		{ ...base, samplingParams: { temperature: 0.7, top_p: 0.9 } },
		{ ...base, samplingParamsByThinkingLevel: byLevel },
		{ ...base, samplingParams: { temperature: 0.7, top_p: 0.9 }, samplingParamsByThinkingLevel: byLevel },
		// The level is clamped to the model's first: no reasoning is off; xhigh without a mapping is high; a level the
		// model maps to null is taken to the next one it has.
		{ ...base, reasoning: false, samplingParamsByThinkingLevel: byLevel },
		{ ...base, thinkingLevelMap: { low: null }, samplingParamsByThinkingLevel: byLevel },
	];
	const levels = ["off", "minimal", "low", "medium", "high", "xhigh", "max"] as const;
	const requests = [undefined, {}, { temperature: 0.3 }, { top_p: 0.5, seed: 7 }];
	for (const [i, model] of models.entries())
		for (const level of levels)
			for (const request of requests)
				assert.deepEqual(
					resolveSamplingParams(model, level, request),
					piResolveSamplingParams(model, level, request),
					`model ${i} at ${level} with ${JSON.stringify(request)}`,
				);
});
