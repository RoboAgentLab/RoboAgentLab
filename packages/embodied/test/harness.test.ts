import assert from "node:assert/strict";
import { spawnSync } from "node:child_process";
import { createHash } from "node:crypto";
import {
	existsSync,
	mkdirSync,
	mkdtempSync,
	readdirSync,
	readFileSync,
	renameSync,
	rmSync,
	symlinkSync,
	writeFileSync,
} from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { test } from "node:test";
import { fileURLToPath } from "node:url";
import type { ExtensionAPI } from "@earendil-works/pi-coding-agent";
import { Type } from "typebox";
import { harness as harnessCapability } from "../src/capabilities/harness.ts";
import { changedFlags, changedTools, harnessArgs, MAX_TOOL_BYTES, MAX_TOOLS, readHarness, readHarnessRecord, undeclarable } from "../src/infra/harness.ts"; // biome-ignore format: one line
import { checkoutLibrary, libraryDigest, snapshotLibrary } from "../src/infra/libraries.ts";
import { argvFlags, CELL_FLAGS, DEPLOYMENT, EVALUATION_FLAGS, PI_FLAGS } from "../src/infra/params.ts";
import { makeArtifact, writeArtifact } from "../src/infra/records.ts";
import type { UnitsSpec } from "../src/modes/units/index.ts";
import { FLAG as CACHE_BREAKPOINTS } from "../src/planner/cache-breakpoints.ts";
import { CALLS_PER_TURN } from "../src/planner/calls-per-turn.ts";
import { CONTEXT_VERSION_ENTRY } from "../src/planner/context-version.ts";
import { REPLAN_EVERY, REPLAN_ON } from "../src/planner/replan.ts";
import { FLAG as REPLAY_THINKING } from "../src/planner/replay-thinking.ts";
import { TEXT_ACTIONS } from "../src/planner/text-actions.ts";
import { EXTRAS, sectionUnread } from "../src/primitives/optional.ts";
import { defineRobot, RESULT_ENTRY } from "../src/robot.ts";
import { deployFlags, useDeployment } from "./helpers/deployment.ts";

const SRC = fileURLToPath(new URL("../src/", import.meta.url));
const script = (name: string) => join(SRC, "scripts", name);
const node = (name: string, args: string[], env: Record<string, string> = {}) =>
	spawnSync(process.execPath, ["--experimental-strip-types", script(name), ...args], {
		encoding: "utf8",
		env: { ...process.env, ...env },
	});

function tmp(t: { after: (f: () => void) => void }) {
	const d = mkdtempSync(join(tmpdir(), "harness-"));
	t.after(() => rmSync(d, { recursive: true, force: true }));
	return d;
}

/** A harness folder under `dir` with these files (a value that is no text or bytes is written as JSON). */
function put(dir: string, name: string, files: Record<string, unknown>): string {
	const at = join(dir, name);
	mkdirSync(at, { recursive: true });
	for (const [file, body] of Object.entries(files))
		writeFileSync(join(at, file), typeof body === "string" || body instanceof Buffer ? body : JSON.stringify(body));
	return at;
}
const flags = (f: Record<string, unknown>) => ({ "harness.json": { flags: f } });

/** Runs `f` to its end with HOME set to `home`, so that `~/.pi` is a temporary folder (never the real one). */
async function withHome<T>(home: string, f: () => T | Promise<T>): Promise<T> {
	const was = process.env.HOME;
	process.env.HOME = home;
	try {
		return await f();
	} finally {
		if (was === undefined) delete process.env.HOME;
		else process.env.HOME = was;
	}
}

test("a harness folder is its flags and its prompt as written, under the digest its record has", (t) => {
	const d = tmp(t);
	const text = "\n# Balance\r\n\nPush the cart toward the lean.\n\n";
	const dir = put(d, "h", {
		...flags({ "max-turns": 100, units: "both", verify: true, vdm: false }),
		"prompt.md": text,
	});
	const h = readHarness(dir);
	assert.deepEqual(h.flags, { "max-turns": 100, units: "both", verify: true, vdm: false });
	assert.deepEqual([h.dir, h.prompt], [dir, text]);
	const store = join(d, "store");
	const { record } = snapshotLibrary(store, "harness", dir, { pipeline: "evo/harness" });
	assert.deepEqual([h.digest, h.digest], [record.digest, libraryDigest(dir, "harness")]);
	// The record gives the same harness back, from its bytes in the store, and so does its checkout.
	const { dir: _, ...rest } = h;
	assert.deepEqual(readHarnessRecord(store, record.id), rest);
	const out = checkoutLibrary(store, record.id).dir;
	assert.deepEqual(readHarness(out), { ...h, dir: out });
	// No flags and no prompt is a harness: the root that stands for today's runs.
	const root = readHarness(put(d, "root", flags({})));
	assert.deepEqual([root.flags, root.prompt], [{}, null]);
	assert.notEqual(root.digest, h.digest);
	// Other bytes are another digest, whatever they say.
	assert.notEqual(readHarness(put(d, "spaced", { "harness.json": '{ "flags": {} }' })).digest, root.digest);
	// A record written by hand names no harness.json: it is no harness folder.
	for (const body of [{ n: 1 }, { files: { "a.md": "0".repeat(64) } }, { files: ["harness.json"] }, null]) {
		const a = makeArtifact("harness", body, { pipeline: "test" });
		writeArtifact(store, a);
		assert.equal(readHarnessRecord(store, a.id), null, JSON.stringify(body));
	}
	// Which flags two harnesses do not declare alike: 100 and "100" are one value, and off is not the same as unsaid.
	const like = (f: Record<string, unknown>) => readHarness(put(d, "other", flags(f)));
	assert.deepEqual(changedFlags(h, like({ "max-turns": "100", units: "both", verify: true, vdm: false })), []);
	assert.deepEqual(changedFlags(h, like({ "max-turns": 50, units: "both", detections: true })), [
		"detections",
		"max-turns",
		"vdm",
		"verify",
	]);
});

test("a folder that is no harness is refused, naming what is wrong, and no record is made of it", async (t) => {
	const d = tmp(t);
	const store = join(d, "store");
	let n = 0;
	const refused = (make: string | Record<string, unknown>, why: RegExp) => {
		const dir = typeof make === "string" ? make : put(d, `bad${n++}`, make);
		assert.throws(() => readHarness(dir), (e: Error) => e.message.startsWith(`harness: ${dir}: `) && why.test(e.message), String(why)); // biome-ignore format: one line
		return dir;
	};
	refused(join(d, "nothing"), /: no such folder$/);
	writeFileSync(join(d, "file"), "{}");
	refused(join(d, "file"), /: not a folder$/);
	refused({ "prompt.md": "x" }, /: it has no harness\.json$/);
	// Any other file, folder or key: a run would not read it, and it would be in the digest.
	refused({ ...flags({}), "README.md": "x", "run.py": "x" }, /: it holds README\.md, run\.py: a harness is harness\.json, prompt\.md and tools\/<name>\.py only$/); // biome-ignore format: one line
	const nested = put(d, "nested", flags({}));
	mkdirSync(join(nested, "skills"));
	refused(nested, /: it holds skills: /);
	refused({ "harness.json": { flags: {}, version: 1, name: "x" } }, /: harness\.json has version, name: /);
	refused({ "harness.json": '{"flags": {}, "__proto__": {}}' }, /: harness\.json has __proto__: /);
	for (const shape of [
		"[]",
		'["max-turns"]',
		"null",
		"1",
		"{}",
		'{"flags": null}',
		'{"flags": []}',
		'{"flags": "max-turns"}',
	])
		refused({ "harness.json": shape }, /: harness\.json is not \{"flags": /);
	for (const broken of ["", "{", "\ufeff{}", Buffer.from([0x7b, 0xff, 0x7d])])
		refused({ "harness.json": broken }, /: harness\.json is not JSON; it holds \{"flags": /);
	// Only regular files, as a record holds: a link's target is not in the digest, and a folder is no text.
	for (const file of ["harness.json", "prompt.md"]) {
		const linked = put(d, `linked-${file}`, file === "harness.json" ? {} : flags({}));
		symlinkSync(join(put(d, "target", { ...flags({}), "prompt.md": "x" }), file), join(linked, file));
		refused(linked, new RegExp(`: ${file.replace(".", "\\.")} is not a regular file$`));
	}
	// A prompt with nothing in it, or that is no text.
	for (const blank of ["", " \n\t\n", "\ufeff\n"])
		refused({ ...flags({}), "prompt.md": blank }, /: prompt\.md is blank: leave the file out/);
	refused({ ...flags({}), "prompt.md": Buffer.from([0x4c, 0xe9, 0x67]) }, /: prompt\.md is not UTF-8 text$/);
	// A value the eval scripts could not pass, or that is no flag's value.
	const value = (v: unknown, why: RegExp) => refused(flags({ "max-turns": v }), why);
	for (const v of ["a b", " ", "a\tb", "a\n", "a\u0000b", "a\u00a0b"])
		value(v, /cannot declare --max-turns: its value holds white space or a control character$/);
	for (const v of [null, [1], { a: 1 }]) value(v, /--max-turns: its value must be a string, a number, true or false$/);
	refused(
		{ "harness.json": '{"flags": {"max-turns": 1e999}}' },
		/its value must be a string, a number, true or false$/,
	);
	// Every flag that is wrong is named, each with its reason.
	refused(flags({ "max-turns": 1, seed: 1, "Max Turns": 1, verify: "a b" }), /cannot declare --seed: it picks the episode, .*; --Max Turns: no flag has such a name; --verify: its value holds/); // biome-ignore format: one line
	refused({ "harness.json": '{"flags": {"__proto__": 1}}' }, /--__proto__: no flag has such a name$/);
	// Under ~/.pi, by the path as written and through a link, before anything there is read.
	const home = join(d, "home");
	const under = put(join(home, ".pi"), "harness", flags({}));
	symlinkSync(under, join(d, "into-pi"));
	await withHome(home, () => {
		for (const dir of [under, join(d, "into-pi")])
			assert.throws(() => readHarness(dir), /^Error: harness: a folder is never under .*\.pi \(pi's own state\)/);
	});
	// library.mjs reads the folder as a run would before it records it.
	const snapshot = (dir: string) => node("library.mjs", ["snapshot", dir, "--kind", "harness", "--store", store]);
	const no = snapshot(put(d, "no", flags({ seed: 1 })));
	assert.equal(no.status, 1);
	assert.match(no.stderr, /^library: harness: .*no: harness\.json cannot declare --seed: it picks the episode/);
	assert.ok(!existsSync(store));
	const yes = snapshot(put(d, "yes", { ...flags({ "max-turns": 100 }), "prompt.md": "x\n" }));
	assert.equal(yes.status, 0, yes.stderr);
	assert.equal(JSON.parse(yes.stdout).digest, readHarness(join(d, "yes")).digest);
	// A record whose bytes are no harness (written another way) is refused when it is read, by its id.
	const lib = put(d, "lib", { "harness.json": { flags: { seed: "3" } } });
	const { record } = snapshotLibrary(store, "harness", lib);
	assert.throws(() => readHarnessRecord(store, record.id), new RegExp(`^Error: ${record.id}: harness\\.json cannot declare --seed: `)); // biome-ignore format: one line
	writeFileSync(join(lib, "notes.md"), "x");
	const more = snapshotLibrary(store, "harness", lib).record.id;
	assert.throws(() => readHarnessRecord(store, more), new RegExp(`^Error: ${more}: it holds notes\\.md: `));
});

test("a harness may not declare what an episode is judged by, the simulator's answers, or what the operator or the deployment sets", () => {
	const why = (names: Iterable<string>, reason: RegExp) => {
		for (const name of names) assert.match(undeclarable(name) ?? "", reason, name);
	};
	why(CELL_FLAGS, /^it picks the episode, which the evaluation does$/);
	why(EVALUATION_FLAGS, /^it belongs to the evaluation .*: a harness could loosen what it is judged by$/);
	// Of the platform's own: the flags that word an episode's task, start it again, or end it.
	const again = ["explore", "explore-sessions", "explore-attempts-per-session", "mm-home"];
	const ends = ["vla-alone-steps", "ft-max-steps", "ft-ignore-done", "mm-budget-s", "mm-max-replans"];
	why(["ft-task", ...again, ...ends], /^it belongs to the evaluation/);
	why(PI_FLAGS, /^it is pi's own flag/);
	why(DEPLOYMENT, /^it says where things run/);
	why(["harness"], /^it names the folder itself$/);
	why(["tier", "preset"], /^it stands for other flags: declare those/);
	why(["privileged", "nav-scene-graph"], /^it gives the planner the simulator's answers$/);
	why(["code-oracle"], /^it runs a reference program in place of the model$/);
	why(["approval", "approval-large-move", "approval-model", "approval-timeout"], /^it is the operator's to set/);
	why(
		["listen", "listen-as", "listen-wait", "listen-wake", "operator", "ask-operator", "code-real"],
		/^it is the operator's to set/,
	);
	why(["gumi-operator", "gumi-operator-confidence", "gumi-operator-max-steps"], /^it is the operator's to set/);
	// How far and where a real arm may go: in one call, in one program, and by a limits file.
	why(["max-move", "max-rotate", "max-yaw", "workspace-xy", "z-floor"], /^it is the operator's to set/);
	why(["code-max-move", "gym-limits", "ros-limits", "rl-trust"], /^it is the operator's to set/);
	// Where things run: an address or a port, what a machine starts beside a run and on which GPU, and its checkouts.
	const elsewhere = [
		...["xpolicy", "xpolicy-bridge", "lerobot-url", "rl-url", "viser-host", "viser-port", "dashboard-allowed-hosts"],
		...["serve-models", "serve-cuda-device", "serve-min-free", "serve-timeout", "lerobot-device"],
		...["viser", "viser-interval", "xpolicylab"],
	];
	why(elsewhere, /^it says where things run, which is the deployment's$/);
	why(["max-api-concurrency"], /^it says how many model calls a machine makes at once, which is the deployment's$/);
	const stores = ["policy-store", "object-memory-dir", "gumi-record"];
	why(stores, /^it says where a machine keeps what its runs write, which is the deployment's$/);
	why(["ft-api-key", "dashboard-token"], /^it is a secret, and a harness is stored and recorded as written$/);
	// A run's `params` leave DEPLOYMENT out: a server or a store that makes a run another configuration is not in it.
	for (const name of [...elsewhere, ...stores]) assert.ok(!DEPLOYMENT.has(name), name);
	// A file or folder that a run reads as its input is a harness's to declare.
	const inputs = [
		...["demos-file", "demos-dir", "flash-plan", "asset-references-dir", "units-video-ref", "roles", "replay"],
		...["ft-prompt-file", "ft-task-config", "ft-affordance-config", "lerobot-policy", "rl-policy"],
	];
	for (const name of inputs) assert.equal(undeclarable(name), undefined, name);
	// The platform's own budgets are a harness's to declare (the gate's reason names each one that changed).
	for (const name of ["max-turns", "time-limit", "max-tool-calls", "max-tokens", "max-cost", "keep-images"])
		assert.equal(undeclarable(name), undefined, name);
	for (const name of ["", "-x", "Verify", "a=b", "a b", "a_b", "--verify"])
		assert.equal(undeclarable(name), "no flag has such a name", name);
	assert.equal(undeclarable("constructor"), undefined, "no flag of a robot's, which its start refuses");
});

/**
 * The flags a harness may declare: what the planner is shown and told, how it plans and moves, and the platform's own
 * budgets; none of it what an episode is, where things run or how far a real arm may go. It sorts by name alone: whether
 * a robot has the flag is asked as it starts, so one of an extension that is loaded beside the robot is refused there.
 */
const DECLARABLE = [
	"action-clips", "align-wrist", "anchor-image", "ask-image", "asset-references-dir", "auto-merge-memory",
	"aux-model", "back-project", "cache-breakpoints", "calls-per-turn", "code", "code-api", "code-helpers",
	"code-max-calls", "code-timeout", "code-value-map", "collect-flywheel-data", "critic", "curobo-batch-size", "demos",
	"demos-dir", "demos-file", "depth", "detections", "detector", "embedding-model",
	"ensemble-models", "ensemble-synth-model", "ensemble-temps", "ensemble-timeout", "eta0", "fallback-after", "fallback-model",
	"fallback-on", "fallback-retry-primary", "fallback-timeout", "flash-plan", "flash-reanchor", "ft-affordance-config",
	"ft-agentview", "ft-cameras", "ft-gripper-color", "ft-max-tokens", "ft-model", "ft-observe", "ft-oov",
	"ft-phase-steps", "ft-prompt", "ft-prompt-file", "ft-stuck-guard-mm", "ft-surface", "ft-swap", "ft-task-config",
	"ft-wrist", "geometry", "grasp", "grasp-advisor", "grasp-advisor-model", "grasp-max-tilt", "gym-limits-mode",
	"gym-render", "hi-res", "humanclaw-json-format", "humanclaw-max-tokens", "humanclaw-mode",
	"humanclaw-proprioception", "humanclaw-reasoning", "humanclaw-video", "ik", "image-size", "image-trim-every",
	"keep-images", "lerobot-policy", "lerobot-rename", "lerobot-revision", "libero-prompt", "libero-side-camera", "map-bounds", "map-load", "map-voxel",
	"max-cost", "max-tokens", "max-tool-calls", "max-turns", "memory-profile", "mm", "mm-budget", "mm-monitor", "mm-role-models",
	"mm-step-timeout", "molmo-set", "nav-back-project", "nav-map", "nav-scan", "object-memory", "object-models", "only-tools", "place", "point",
	"preferences", "preferences-write", "prime", "probe-axes", "progress", "recall", "replan-every", "replan-on", "replay",
	"replay-thinking", "require-skills", "retrieval", "retrieval-min-score", "rl-policy", "rl-revision",
	"robotwin-mm-arm", "roles", "roles-timeout", "ros-limits-mode", "ruar1", "ruar1-openai", "score-by", "score-context", "score-models",
	"score-n", "score-temperature", "score-timeout", "score-when", "scripted", "segment", "setpoints", "skill-library", "spatial", "stateless", "step-history",
	"text-actions", "time-limit", "touch", "unit-tol", "units", "units-ablation", "units-coarse-step", "units-plugins",
	"units-point-verify", "units-rt", "units-stage-steps", "units-verify", "units-video-ref", "units-video-ref-frames",
	"vdm", "vdm-timeout", "vdm-video", "vdm-video-frames", "vdm-wrist", "verify", "verify-evidence", "verify-refusals",
	"verify-subgoals", "video-overlay", "view-select", "vla",
	"vla-adapter", "vla-alone", "vla-seed", "waypoints", "web-tools", "xpolicy-action", "xpolicy-connect-timeout",
	"xpolicy-encode-images", "xpolicy-precision", "xpolicy-timeout",
]; // biome-ignore format: several a line

test("every flag the platform registers is sorted: a harness may declare it, or it is refused by name", () => {
	/** The flags registered under a constant's name. */
	const constants = new Map(
		Object.entries({ CACHE_BREAKPOINTS, CALLS_PER_TURN, REPLAN_EVERY, REPLAN_ON, REPLAY_THINKING, TEXT_ACTIONS }),
	);
	const all = new Set<string>();
	for (const file of readdirSync(SRC, { recursive: true, encoding: "utf8" }).filter((f) => f.endsWith(".ts")))
		for (const [call, literal, word] of readFileSync(join(SRC, file), "utf8").matchAll(
			/(?<!`)\b(?:registerFlag\(|optionalTools(?:<[^>]*>)?\(\s*\w+,)\s*(?:"([^"]+)"|(\w+))?/g,
		)) {
			// optionalTools registers the switch each caller names, and the callers are read here as well.
			if (file === join("primitives", "optional.ts") && word === "flag") continue;
			const name = literal ?? constants.get(word);
			// A flag this test could not see would go unsorted.
			assert.ok(name, `${file}: ${call}: a flag is registered under a literal name, or a constant of this test's`);
			all.add(name);
		}
	// One flag of each place, and each way it is registered: a flag that the scan does not find is not sorted.
	for (const name of ["gym-success", "code-max-move", "approval", "geometry", "roles", "viser", CACHE_BREAKPOINTS])
		assert.ok(all.has(name), name);
	assert.ok(all.size > 200, String(all.size));
	const free = [...all].filter((name) => undeclarable(name) === undefined).sort();
	assert.deepEqual(
		free.filter((name) => !DECLARABLE.includes(name)),
		[],
		"a new flag: put it in EVALUATION_FLAGS (src/infra/params.ts) if it says what an episode is, how it is judged or when it ends; in REFUSED (src/infra/harness.ts) if it gives the simulator's answers, or is the operator's (how far and where a real arm may go among it), the deployment's or a secret; else in this test's list",
	);
	assert.deepEqual(free, DECLARABLE, "a flag of the list is refused by name, or nothing registers it any more");
	// No name of the set is left over from a flag that is gone.
	assert.deepEqual(
		[...EVALUATION_FLAGS].filter((name) => !all.has(name)),
		[],
	);
	// The sets sort each flag once.
	for (const name of EVALUATION_FLAGS)
		assert.ok(!CELL_FLAGS.has(name) && !PI_FLAGS.has(name) && !DEPLOYMENT.has(name), name);
});

test("harness-flags.mjs prints the folder and its flags on one line, as pi and the eval scripts read them", (t) => {
	const d = tmp(t);
	const dir = put(d, "h", {
		...flags({
			"max-turns": 100,
			"units-plugins": "recovery,point",
			units: true,
			"code-api": "",
			"aux-model": "openai/x=y",
			"grasp-max-tilt": -0.5,
			verify: true,
			vdm: false,
			progress: true,
		}),
		"prompt.md": "Look twice.\n",
	});
	const r = node("harness-flags.mjs", [dir]);
	assert.equal(r.status, 0, r.stderr);
	assert.equal(
		r.stdout,
		`--harness=${dir} --max-turns=100 --units-plugins=recovery,point --units=true --code-api= --aux-model=openai/x=y --grasp-max-tilt=-0.5 --verify=true --progress=true\n`,
	);
	// The line split at white space, as eval-parallel.sh splits a variant's, is what pi's rules read back.
	const args = r.stdout.trimEnd().split(" ");
	assert.deepEqual(args, harnessArgs(readHarness(dir)));
	const { vdm: _, ...on } = readHarness(dir).flags;
	assert.deepEqual(
		Object.fromEntries(argvFlags(args)),
		Object.fromEntries([["harness", dir], ...Object.entries(on).map(([k, v]) => [k, String(v)])]),
	);
	// eval-options.sh takes them, knows the ones it keeps, and refuses a switch turned off by a value, which is why a
	// flag declared false is left out.
	const parsed = (words: string[]) =>
		spawnSync(
			"bash",
			[
				"-c",
				'source "$1" && shift && eval_options_defaults && eval_parse_options "$@" && eval_normalize_options && echo "$turns|$units|$vdm_model|$extras"',
				"bash",
				script("eval-options.sh"),
				...words,
			],
			{ encoding: "utf8" },
		);
	const eo = parsed(args);
	assert.deepEqual([eo.status, eo.stdout], [0, "100|true+plugins=recovery,point|openai/x=y|progress\n"], eo.stderr);
	assert.equal(parsed([...args, "--vdm=false"]).status, 2);
	// A relative folder is printed absolute, and an empty harness is the folder alone.
	put(d, "root", flags({}));
	const at = spawnSync(process.execPath, ["--experimental-strip-types", script("harness-flags.mjs"), "root"], { cwd: d, encoding: "utf8" }); // biome-ignore format: one line
	assert.match(at.stdout, /^--harness=\/\S*\/root\n$/);
	// Refusals: nothing on stdout, so a script that took the line has none to run with.
	const spaced = put(d, "my harness", flags({}));
	for (const [words, why] of [
		[
			[spaced],
			/^harness-flags: harness: .*my harness: the folder's path holds white space, where eval-parallel\.sh splits/,
		],
		[[join(d, "nothing")], /^harness-flags: harness: .*nothing: no such folder/],
		[[], /^harness-flags: usage: harness-flags\.mjs <folder>/],
		[[dir, dir], /^harness-flags: usage: /],
		[[""], /^harness-flags: usage: /],
	] as const) {
		const x = node("harness-flags.mjs", [...words]);
		assert.deepEqual([x.status, x.stdout], [1, ""]);
		assert.match(x.stderr, why);
	}
});

/** What else a test gives the toy robot: units mode, and flags of its own, registered as a robot's file does. */
type Has = { units?: UnitsSpec; own?: (pi: ExtensionAPI) => void };
/**
 * The toy robot through defineRobot, with `values` as its command line and `deployment` as its deployment. `prompt()`
 * chains before_agent_start as pi does; `episode()` runs one that finishes at once and returns the result row.
 */
function toyRobot(
	values: Record<string, unknown>,
	o: { provider?: string; deployment?: Parameters<typeof useDeployment>[0] } & Has = {},
) {
	const handlers = new Map<string, ((e: any, c: any) => any)[]>();
	const registered: Record<string, unknown> = {};
	const given: Record<string, unknown> = deployFlags({ task: "stack", seed: "3", ...values });
	useDeployment(o.deployment ?? {});
	const entries: { type: string; customType: string; data: any }[] = [];
	const tools = new Map<string, any>();
	const notes: string[] = [];
	let active: string[] = [];
	const pi = {
		on: (name: string, fn: any) => handlers.set(name, [...(handlers.get(name) ?? []), fn]),
		registerFlag: (name: string, spec: { default?: unknown }) => {
			registered[name] = name in given ? given[name] : spec.default;
		},
		// the toy robot registers no task or mode flags of its own: they read as given on the command line
		getFlag: (name: string) => (name in registered ? registered[name] : given[name]),
		registerProvider: () => {},
		registerTool: (tool: any) => tools.set(tool.name, tool),
		registerCommand: () => {},
		setActiveTools: (names: string[]) => {
			active = names;
		},
		getActiveTools: () => active,
		appendEntry: (type: string, data: any) => entries.push({ type: "custom", customType: type, data }),
		events: { emit: () => {}, on: () => () => {} },
	} as unknown as ExtensionAPI;
	const ctx = {
		hasUI: true,
		cwd: "/",
		ui: { notify: (text: string) => notes.push(text) },
		model: o.provider ? { provider: o.provider, id: "m" } : undefined,
		sessionManager: { getBranch: () => entries, getSessionId: () => "s" },
		abort: () => {},
	};
	defineRobot(pi, {
		name: "toy",
		task: ["task", "seed"],
		keepImages: 1,
		prompt: () => "TOY PROMPT",
		start: async () => ["finish"],
		result: () => ({}),
		finish: {
			description: "finish",
			parameters: Type.Object({ status: Type.String(), summary: Type.String() }),
			result: (p) => ({ content: [{ type: "text", text: p.status }], details: p }),
		},
		units: o.units,
	});
	o.own?.(pi);
	const emit = async (name: string) => {
		for (const fn of handlers.get(name) ?? []) await fn({ type: name }, ctx);
	};
	const prompt = async () => {
		let text = "PI DEFAULT";
		for (const fn of handlers.get("before_agent_start") ?? []) {
			const r = await fn({ type: "before_agent_start", systemPrompt: text }, ctx);
			if (r?.systemPrompt) text = r.systemPrompt;
		}
		return text;
	};
	const episode = async () => {
		await emit("agent_start");
		await tools.get("finish").execute("1", { status: "success", summary: "ok" });
		await emit("agent_end");
		return entries.filter((e) => e.customType === RESULT_ENTRY).map((e) => e.data)[0];
	};
	const start = async () => {
		await emit("session_start");
		return notes.join("\n");
	};
	return { start, prompt, episode, entries, tools, active: () => active };
}

test("without --harness a run is what it was; with one that is empty it adds its record and nothing else", async (t) => {
	const d = tmp(t);
	const root = put(d, "root", flags({}));
	const off = toyRobot({});
	assert.equal(await off.start(), "");
	const prompt = await off.prompt();
	const r = await off.episode();
	assert.ok(!("harness" in r) && !("harness_digest" in r.context_version));
	assert.equal(r.params.harness, "");
	const on = toyRobot({ harness: root });
	assert.equal(await on.start(), "");
	assert.equal(await on.prompt(), prompt);
	assert.deepEqual([on.active(), [...on.tools.keys()]], [off.active(), [...off.tools.keys()]]);
	const { harness, ...row } = await on.episode();
	const { digest } = readHarness(root);
	assert.deepEqual(harness, { dir: root, digest, flags: {} });
	// The run evolves nothing, so its modules are the same; the flag is a parameter like the others.
	assert.deepEqual([row.modules, row.params], [r.modules, { ...r.params, harness: root }]);
	const { harness_digest, ...cv } = row.context_version;
	assert.deepEqual([harness_digest, cv], [digest, r.context_version]);
	assert.equal(on.entries.find((e) => e.customType === CONTEXT_VERSION_ENTRY)?.data.harness_digest, digest);
	assert.deepEqual(Object.keys(row).sort(), Object.keys(r).sort());
	assert.ok(!(EXTRAS as readonly string[]).includes("harness"));
	// Blanks name no folder.
	const blank = toyRobot({ harness: "  " });
	assert.equal(await blank.start(), "");
	assert.ok(!("harness" in (await blank.episode())));
});

test("--harness adds prompt.md as written after the robot's prompt, before examples and preferences, for the whole session", async (t) => {
	const d = tmp(t);
	const text = "# Balance\r\n[tool:nothing]kept[/tool:nothing] {{memory}}\n\n";
	const dir = put(d, "h", { ...flags({ "max-turns": 100, verify: false }), "prompt.md": text });
	const plain = toyRobot({ "max-turns": "100" });
	await plain.start();
	const own = await plain.prompt();
	const toy = toyRobot({ harness: dir, "max-turns": "100" });
	assert.equal(await toy.start(), "");
	const prompt = await toy.prompt();
	assert.equal(prompt, `${own}\n\n${text}`);
	// The folder is edited, then gone, while the session runs: its prompt and its record stay the start's.
	const { digest } = readHarness(dir);
	put(d, "h", { ...flags({ "max-turns": 5 }), "prompt.md": "Something else.\n" });
	assert.equal(await toy.prompt(), prompt);
	rmSync(dir, { recursive: true });
	assert.equal(await toy.prompt(), prompt);
	const r = await toy.episode();
	assert.deepEqual(r.harness, { dir, digest, flags: { "max-turns": 100, verify: false } });
	assert.equal(r.context_version.harness_digest, digest);
	// An edit between the start and the first prompt changes nothing either: what was checked is what is shown.
	put(d, "h", { ...flags({ "max-turns": 100 }), "prompt.md": "CHECKED\n" });
	const early = toyRobot({ harness: dir, "max-turns": "100" });
	assert.equal(await early.start(), "");
	put(d, "h", { ...flags({ seed: 1 }), "prompt.md": "UNCHECKED\n" });
	assert.equal(await early.prompt(), `${own}\n\nCHECKED\n`);
	assert.deepEqual((await early.episode()).harness.flags, { "max-turns": 100 });
	// The text is in no template: those are registered for the whole process, and a later session would name it.
	assert.deepEqual(r.context_version.templates, (await plain.episode()).context_version.templates);
	// The order of the sections: the robot's, the harness's, the examples, the user's preferences.
	put(d, "h", { ...flags({}), "prompt.md": "HARNESS TEXT\n" });
	const demos = join(d, "demos.json");
	writeFileSync(demos, JSON.stringify({ source: "a test", examples: [{ task: { task: "stack" }, text: "EXAMPLE TEXT" }] })); // biome-ignore format: one line
	const store = join(d, "preferences");
	mkdirSync(store);
	const preference = { text: "PREFERENCE TEXT", added: "2026-12-22T10:00:00.000Z", source: "operator" };
	writeFileSync(join(store, "alice.json"), JSON.stringify({ user: "alice", preferences: [preference] }));
	const all = toyRobot(
		{ harness: dir, "demos-file": demos, preferences: "alice" },
		{ deployment: { dirs: { preferences: store } } },
	);
	assert.equal(await all.start(), "");
	const sections = await all.prompt();
	const at = ["TOY PROMPT", "HARNESS TEXT", "EXAMPLE TEXT", "PREFERENCE TEXT"].map((s) => sections.indexOf(s));
	assert.ok(at.every((i) => i >= 0) && at.every((i, k) => k === 0 || i > at[k - 1]), String(at));
});

/** Starts the toy robot on a harness folder in `d` with these flags: what it says, with DIR for the folder. */
const starts =
	(d: string) =>
	async (f: Record<string, unknown>, values: Record<string, unknown> = {}, provider?: string, has: Has = {}) => {
		const dir = put(d, "h", flags(f));
		const toy = toyRobot({ harness: dir, ...values }, { provider, ...has });
		const why = await toy.start();
		assert.equal(toy.active().includes("finish"), !why, why);
		return why.replace(dir, "DIR");
	};

test("a run that does not have what its harness declares does not start, and says both values", async (t) => {
	const d = tmp(t);
	const said = starts(d);
	// The robot sets nothing from the folder: without the flags the run has their defaults.
	assert.equal(
		await said({ "max-turns": 100, progress: true, "time-limit": 60 }, { "time-limit": "60" }),
		'toy unavailable: --harness DIR declares --max-turns "100" and the run has "0", --progress "true" and the run has "false": give the run the flags src/scripts/harness-flags.mjs prints for the folder (a switch that is on by default cannot be declared off)',
	);
	assert.equal(await said({ "max-turns": 100, progress: true }, { "max-turns": "100", progress: true }), "");
	// Declared off, and at a default: held to it as well.
	assert.equal(await said({ progress: false, "max-turns": 0 }), "");
	assert.match(await said({ progress: false }, { progress: true }), /--progress "false" and the run has "true"/);
	// The effective value counts, as the result records it: here the default of the planner's provider.
	assert.match(await said({ "keep-images": 1 }, { "keep-images": "4" }), /--keep-images "1" and the run has "4"/);
	assert.equal(await said({ "image-trim-every": 8 }, {}, "selfhost"), "");
	assert.match(await said({ "image-trim-every": 8 }, {}, "openai"), /--image-trim-every "8" and the run has "0"/);
	// A flag of another robot's, or of none: gym-limits-mode is the gym bridge's.
	assert.equal(
		await said({ "gym-limits-mode": "clamp", "max-turns": 100, constructor: 1 }),
		"toy unavailable: --harness DIR declares --gym-limits-mode, --constructor, which this robot does not have",
	);
	// A folder that is no harness.
	assert.match(await said({ seed: 1 }), /^toy unavailable: harness: DIR: harness\.json cannot declare --seed: /);
	const gone = toyRobot({ harness: join(d, "nothing") });
	assert.match(await gone.start(), /^toy unavailable: harness: .*nothing: no such folder$/);
	const home = join(d, "home");
	const under = put(join(home, ".pi"), "harness", flags({}));
	await withHome(home, async () => {
		assert.match(await toyRobot({ harness: under }).start(), /harness: a folder is never under .*\.pi/);
	});
});

test("a flag that takes a string and is not off by default is declared off as a string, which the refusal says", async (t) => {
	const d = tmp(t);
	const has: Has = {
		units: {
			vectors: { MV_FWD: [1, 0, 0], MV_BACK: [-1, 0, 0], MV_LEFT: [0, -1, 0], MV_RIGHT: [0, 1, 0], MV_UP: [0, 0, 1], MV_DOWN: [0, 0, -1] }, // biome-ignore format: one line
			stepM: 0.02,
			apply: async () => ({ content: [], details: {} }),
		},
		own: (pi) => pi.registerFlag("gym-render", { type: "boolean", default: true }),
	};
	// Each run is given what harness-flags.mjs prints for the folder, on its command line, as pi reads it.
	const said = async (f: Record<string, unknown>, provider?: string) => {
		const args = harnessArgs(readHarness(put(d, "h", flags(f))));
		const was = process.argv;
		process.argv = [...was.slice(0, 2), ...args];
		try {
			return await starts(d)(f, Object.fromEntries(argvFlags(args)), provider, has);
		} finally {
			process.argv = was;
		}
	};
	const print =
		"give the run the flags src/scripts/harness-flags.mjs prints for the folder (a switch that is on by default cannot be declared off)";
	const declare = (names: string) =>
		`declare ${names} as the string "false" (src/scripts/harness-flags.mjs prints nothing for a flag declared false, which leaves one that takes a string at its default)`;
	// Its own default is not off, or the default of the planner's provider is not.
	const verify = 'toy unavailable: --harness DIR declares --units-verify "false" and the run has "auto"';
	assert.equal(await said({ "units-verify": false }), `${verify}: ${declare("--units-verify")}`);
	assert.equal(await said({ "units-verify": "false" }), "");
	const marked = 'toy unavailable: --harness DIR declares --cache-breakpoints "false" and the run has "true"';
	assert.equal(await said({ "cache-breakpoints": false }, "selfhost"), `${marked}: ${declare("--cache-breakpoints")}`);
	assert.equal(await said({ "cache-breakpoints": "false" }, "selfhost"), "");
	assert.equal(await said({ "cache-breakpoints": false }, "openai"), "");
	// No string turns off a switch that is on by default, and a flag that is off by default is on because the run was
	// given it: both keep the advice to give the run the script's flags.
	const render = '--gym-render "false" and the run has "true"';
	assert.equal(await said({ "gym-render": false }), `toy unavailable: --harness DIR declares ${render}: ${print}`);
	assert.equal(
		await starts(d)({ "cache-breakpoints": false }, { "cache-breakpoints": "true" }, "openai"),
		`${marked}: ${print}`,
	);
	// Of each kind one, with the values of all of them first.
	assert.equal(
		await said({ "units-verify": false, "gym-render": false, "cache-breakpoints": false }, "selfhost"),
		`${verify}, ${render}, --cache-breakpoints "false" and the run has "true": ${print}; ${declare("--units-verify, --cache-breakpoints")}`,
	);
});

test("a harness with a prompt is refused where no model would read it; without one it runs there", async (t) => {
	const d = tmp(t);
	const bare = put(d, "bare", flags({}));
	const worded = put(d, "worded", { ...flags({}), "prompt.md": "Look twice.\n" });
	const start = (harness: string, values: Record<string, unknown>, provider?: string) =>
		toyRobot({ harness, ...values }, { provider }).start();
	for (const [values, provider, why] of [
		[
			{ "vla-alone": "pi0" },
			undefined,
			"--harness cannot run with --vla-alone (the VLA runs alone: no planner reads the harness's prompt); drop one",
		],
		[
			{ "code-oracle": "ref" },
			undefined,
			"--harness cannot run with --code-oracle (the reference program runs without a planner: nothing reads the harness's prompt); drop one",
		],
		[
			{ mm: "true" },
			undefined,
			"--harness cannot run in MotorMind mode (the mission is played from its own prompt: no model would read the harness's prompt); drop it",
		],
		[
			{},
			"flash",
			"--harness cannot run with a flash/ model (Flash replays recorded plans: its requests do not carry the prompt's harness section); drop --harness",
		],
		[
			{},
			"replay",
			"--harness cannot run with a replay/ model (a recorded session is replayed: its requests do not carry the prompt's harness section); drop --harness",
		],
	] as const) {
		assert.equal(await start(worded, values, provider), `toy unavailable: ${why}`);
		assert.equal(await start(bare, values, provider), "", why);
	}
	for (const provider of ["finetuned", "humanclaw-psv"])
		assert.match(await start(worded, {}, provider), new RegExp(`--harness cannot run with a ${provider}/ model`));
	for (const provider of ["openai", "selfhost", "ensemble", "roles", "human", "toString"])
		assert.equal(await start(worded, {}, provider), "", provider);
	const pi = { getFlag: () => undefined } as unknown as ExtensionAPI;
	assert.equal(sectionUnread(pi, "harness", "the harness's prompt"), undefined);
});

test("an eval script takes a result as a run with --harness only when it ran with that folder as it is now", (t) => {
	const d = tmp(t);
	const dir = put(d, "h", { ...flags({ "max-turns": 100, verify: false }), "prompt.md": "Look twice.\n" });
	const match = (result: { params: object; context_version?: object }, args: string[]) => {
		const file = join(d, "result.json");
		writeFileSync(file, JSON.stringify({ params_default: { "max-turns": "0", verify: false }, ...result }));
		return node("params-match.mjs", [file], { PI_ARGS_JSON: JSON.stringify(args) });
	};
	const args = harnessArgs(readHarness(dir));
	const params = { "max-turns": "100", verify: false };
	const ran = { params: { ...params, harness: dir }, context_version: { harness_digest: readHarness(dir).digest } };
	const same = match(ran, args);
	assert.deepEqual([same.status, same.stderr], [0, ""]);
	// A result written before the flag existed read no harness: the same configuration only for a run without one.
	assert.equal(match({ params }, ["--max-turns=100"]).status, 0);
	const old = match({ params }, args);
	assert.equal(old.status, 2);
	assert.equal(
		old.stderr.split("another configuration: ")[1],
		`--harness ran "" (unrecorded: its default when introduced), now "${dir}"\n`,
	);
	// Without the flag now, with another folder, and with a declared flag at another value.
	assert.match(match(ran, ["--max-turns=100"]).stderr, /--harness ran ".*h", now ""/);
	const moved = put(d, "elsewhere", { ...flags({ "max-turns": 100, verify: false }), "prompt.md": "Look twice.\n" });
	assert.match(match(ran, harnessArgs(readHarness(moved))).stderr, /--harness ran ".*h", now ".*elsewhere"/);
	assert.match(match(ran, [...args, "--max-turns=50"]).stderr, /: --max-turns ran "100", now "50"$/m);
	// The same path after an edit, and after the folder went.
	writeFileSync(join(dir, "prompt.md"), "Look once.\n");
	const edited = match(ran, args);
	assert.equal(edited.status, 2);
	assert.ok(
		edited.stderr.endsWith(
			`: --harness ${dir} ran a harness of digest ${ran.context_version.harness_digest}, now ${readHarness(dir).digest}\n`,
		),
		edited.stderr,
	);
	renameSync(dir, `${dir}-gone`);
	assert.match(
		match(ran, args).stderr,
		/ran a harness of digest [0-9a-f]{64}, now unreadable \(harness: .*no such folder\)/,
	);
	// Not a folder's digest at all: the row does not say what it read.
	renameSync(`${dir}-gone`, dir);
	assert.match(match({ params: ran.params }, args).stderr, /ran a harness of digest unrecorded, now [0-9a-f]{64}/);
});

const TOOL = (name: string, body = "return v") => `def ${name}(v):\n    """Doc."""\n    ${body}\n`;
/** A harness folder under `dir` with these tools (a file name under tools/ to its bytes) and whatever else. */
function withTools(dir: string, name: string, tools: Record<string, string | Buffer>, files: Record<string, unknown> = flags({})) {
	const at = put(dir, name, files);
	mkdirSync(join(at, "tools"));
	for (const [file, body] of Object.entries(tools)) writeFileSync(join(at, "tools", file), body);
	return at;
} // biome-ignore format: one line

test("a harness's tools are its tools/<name>.py as written, sorted, in its digest and in its record", (t) => {
	const d = tmp(t);
	const store = join(d, "store");
	const bom = `\ufeff${TOOL("zed")}`;
	const dir = withTools(d, "h", { "zed.py": bom, "aim_2.py": TOOL("aim_2") });
	const h = readHarness(dir);
	const sha = (s: string) => createHash("sha256").update(s).digest("hex");
	assert.deepEqual(h.tools, [
		{ name: "aim_2", source: TOOL("aim_2"), sha256: sha(TOOL("aim_2")) },
		{ name: "zed", source: bom, sha256: sha(bom) },
	]);
	assert.equal(h.digest, libraryDigest(dir, "harness"), "the digest a snapshot of the folder has");
	const { record } = snapshotLibrary(store, "harness", dir);
	assert.deepEqual(Object.keys(record.body.files).sort(), ["harness.json", "tools/aim_2.py", "tools/zed.py"]);
	assert.deepEqual(readHarnessRecord(store, record.id), { flags: {}, prompt: null, tools: h.tools, digest: h.digest });
	assert.deepEqual(readHarness(put(d, "none", flags({}))).tools, []);
	// A changed byte of a tool is another harness; so is a tool more.
	const other = readHarness(withTools(d, "o", { "zed.py": TOOL("zed", "return -v"), "new.py": TOOL("new") }));
	assert.notEqual(other.digest, h.digest);
	assert.deepEqual(changedTools(h, other), { changed: ["new", "zed"], removed: ["aim_2"] });
	assert.deepEqual(changedTools(h, h), { changed: [], removed: [] });
	assert.deepEqual(changedTools(other, h), { changed: ["aim_2", "zed"], removed: ["new"] });
});

test("what is no tool of a harness is refused by name, and nothing of it is cut to fit", (t) => {
	const d = tmp(t);
	let n = 0;
	const refused = (tools: Record<string, string | Buffer>, why: RegExp) => {
		const dir = withTools(d, `bad${n++}`, tools);
		assert.throws(() => readHarness(dir), (e: Error) => e.message.startsWith(`harness: ${dir}: `) && why.test(e.message), String(why)); // biome-ignore format: one line
		return dir;
	};
	refused({}, /: tools\/ is empty: leave the folder out for a harness without tools$/);
	for (const file of ["Aim.py", "aim.txt", "2aim.py", "a-b.py", ".py", "aim.py.bak", "aim"])
		refused({ [file]: TOOL("aim") }, new RegExp(`: tools/${file.replace(".", "\\.")} is no tool: a tool's file is named \\[a-z\\]\\[a-z0-9_\\]\\*\\.py, after its function$`)); // biome-ignore format: one line
	refused({ "aim.py": Buffer.from([0x64, 0xff, 0x66]) }, /: tools\/aim\.py is not UTF-8 text$/);
	const nested = withTools(d, "nested", { "aim.py": TOOL("aim") });
	mkdirSync(join(nested, "tools", "lib"));
	assert.throws(() => readHarness(nested), /: tools\/lib is a folder: tools\/ holds <name>\.py files only$/);
	const file = put(d, "file", { ...flags({}), tools: "x" });
	assert.throws(() => readHarness(file), /: tools is not a folder: a harness's tools are tools\/<name>\.py$/);
	const many = (k: number) => Object.fromEntries(Array.from({ length: k }, (_, i) => [`t${i}.py`, TOOL(`t${i}`)]));
	assert.equal(readHarness(withTools(d, "most", many(MAX_TOOLS))).tools.length, 32);
	refused(many(MAX_TOOLS + 1), /: it has 33 tools: a harness holds at most 32$/);
	const pad = (bytes: number) => `${TOOL("big")}#${"x".repeat(bytes - TOOL("big").length - 1)}`;
	assert.equal(readHarness(withTools(d, "full", { "big.py": pad(MAX_TOOL_BYTES) })).tools[0].source.length, 65536);
	refused({ "big.py": pad(MAX_TOOL_BYTES), "one.py": "#" }, /: its tools are 65537 bytes of source together: a harness holds at most 65536$/); // biome-ignore format: one line
	// A record that was not made from a folder is held to the same.
	const store = join(d, "store");
	const good = snapshotLibrary(store, "harness", withTools(d, "good", { "aim.py": TOOL("aim") })).record;
	const body = (files: Record<string, string>) => {
		const a = makeArtifact("harness", { files: { ...good.body.files, ...files } }, { pipeline: "test" });
		writeArtifact(store, a);
		return a.id;
	};
	const hash = good.body.files["tools/aim.py"];
	assert.throws(() => readHarnessRecord(store, body({ "tools/lib/aim.py": hash })), /: tools\/lib\/aim\.py is in a folder inside tools\/, which holds <name>\.py files only$/); // biome-ignore format: one line
	assert.throws(() => readHarnessRecord(store, body({ "tools/Aim.py": hash })), /: tools\/Aim\.py is no tool: /);
	assert.throws(
		() => readHarnessRecord(store, body({ "toolsx/aim.py": hash })),
		/: it holds toolsx\/aim\.py: a harness is /,
	);
	// A record's tools are counted as a folder's are.
	const raw = snapshotLibrary(
		store,
		"memory",
		withTools(d, "raw", { "big.py": pad(MAX_TOOL_BYTES), "one.py": "#" }, {}),
	).record;
	const tools = Object.fromEntries(Object.entries(raw.body.files).map(([rel, h]) => [rel, h]));
	assert.throws(() => readHarnessRecord(store, body(tools)), /^Error: harness-[0-9a-f]{16}: its tools are 655\d\d bytes of source together: a harness holds at most 65536$/); // biome-ignore format: one line
});

test("a harness with tools is refused with the fine-tuned planner's code surface, which never names them", (t) => {
	const d = tmp(t);
	const dir = withTools(d, "h", { "aim.py": TOOL("aim") });
	const start = (values: Record<string, unknown>, provider?: string, real = false) => {
		const pi = { registerFlag: () => {}, getFlag: (name: string) => values[name], on: () => {} } as unknown as ExtensionAPI;
		return harnessCapability(pi, { real: () => real }).configError(provider);
	}; // biome-ignore format: one line
	const surface =
		/^--harness .* has tools \(aim\), which --ft-surface code would never name: the fine-tuned planner writes the API's text itself$/;
	assert.match(start({ harness: dir, code: "both", "ft-surface": "code" }, "finetuned") ?? "", surface);
	// The flag alone moves nothing under another planner, and the student's other surfaces run no program.
	assert.equal(start({ harness: dir, code: "both", "ft-surface": "code" }, "anthropic"), undefined);
	assert.equal(start({ harness: dir, code: "both", "ft-surface": "tools" }, "finetuned"), undefined);
	assert.equal(start({ harness: dir, code: true }), undefined);
	assert.match(start({ harness: dir, code: true }, undefined, true) ?? "", /on a real robot the operator confirms/);
	assert.match(start({ harness: dir, code: false }) ?? "", /which only a program of code mode can call/);
	assert.match(start({ harness: dir }) ?? "", /which only a program of code mode can call/);
	// The tools a run is given are those of the start's read, whatever is written to the folder since.
	const pi = { registerFlag: () => {}, getFlag: (name: string) => ({ harness: dir, code: true })[name], on: () => {} } as unknown as ExtensionAPI; // biome-ignore format: one line
	const h = harnessCapability(pi);
	assert.equal(h.configError(), undefined);
	writeFileSync(join(dir, "tools", "aim.py"), TOOL("aim", "return -v"));
	assert.deepEqual(h.tools().map((tool) => tool.source), [TOOL("aim")]); // biome-ignore format: one line
	assert.equal(h.result().harness && (h.result().harness as { tools: { sha256: string }[] }).tools[0].sha256, createHash("sha256").update(TOOL("aim")).digest("hex")); // biome-ignore format: one line
	// Without tools none of this is asked.
	assert.equal(start({ harness: put(d, "plain", flags({})), "ft-surface": "code" }, "finetuned", true), undefined);
});
