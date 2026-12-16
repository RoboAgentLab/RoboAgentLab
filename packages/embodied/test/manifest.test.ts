import assert from "node:assert/strict";
import { execFileSync } from "node:child_process";
import { mkdirSync, mkdtempSync, readdirSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { test } from "node:test";
import type { ExtensionAPI } from "@earendil-works/pi-coding-agent";
import { SEARCH_TOOLS } from "../src/capabilities/memory/index.ts";
import { checkEmbodiment, embodimentOf, loadManifest, toolSchema, tools } from "../src/primitives/manifest.ts";
import { codePrimitives } from "../src/primitives/registry.ts";
import { SERVICES } from "../src/robot.ts";

/**
 * The primitive manifests (../src/primitives/manifests) are the one declaration of every robot's
 * tools and code primitives: both sides load them the same way (the digest pi compares with the
 * env server's is the Python loader's), and a robot registers no tool its manifest does not declare
 * (defineRobot throws on one) and every declared tool of its own through the manifest's schema.
 */
const DIR = new URL("../src/primitives/manifests/", import.meta.url);
const ROBOTS = readdirSync(DIR)
	.filter((f) => f.endsWith(".json"))
	.map((f) => f.slice(0, -5))
	.sort();
const PYTHON = process.env.PYTHON ?? "python3";

test("every manifest loads here, and its digest is the Python loader's", () => {
	assert.ok(ROBOTS.includes("robosuite"));
	let python: Record<string, string> | undefined;
	try {
		python = JSON.parse(
			execFileSync(
				PYTHON,
				[
					"-c",
					"import json, sys; from pi_embodied_services.components.manifest import load_manifest; " +
						"print(json.dumps({r: load_manifest(r)['digest'] for r in sys.argv[1:]}))",
					...ROBOTS,
				],
				{ encoding: "utf8", env: { ...process.env, PYTHONPATH: SERVICES } },
			),
		);
	} catch {
		// No Python with the services' dependencies here: the TS side alone.
	}
	for (const robot of ROBOTS) {
		const m = loadManifest(robot);
		assert.equal(m.robot, robot);
		if (python) assert.equal(m.digest, python[robot], `${robot}: pi and the server compute one digest`);
	}
});

/** The robots migrated to a manifest: the extension that must follow it. */
const LOADERS: Record<string, () => Promise<{ default: (pi: ExtensionAPI) => unknown }>> = {
	robosuite: () => import("../src/robots/robosuite/index.ts"),
	robocasa: () => import("../src/robots/robocasa/index.ts"),
	robolab: () => import("../src/robots/robolab/index.ts"),
	robotwin: () => import("../src/robots/robotwin/index.ts"),
	robodojo: () => import("../src/robots/robodojo/index.ts"),
	libero: () => import("../src/robots/libero/index.ts"),
	metaworld: () => import("../src/robots/metaworld/index.ts"),
	genesis: () => import("../src/robots/genesis/index.ts"),
	gym_bridge: () => import("../src/robots/gym_bridge/index.ts"),
	nav_sim: () => import("../src/robots/nav_sim/index.ts"),
	ros2_bridge: () => import("../src/robots/ros2_bridge/index.ts"),
	humanclaw: () => import("../src/robots/humanclaw/index.ts"),
	behavior: () => import("../src/robots/behavior/index.ts"),
	maniskill: () => import("../src/robots/maniskill/index.ts"),
	franka: () => import("../src/robots/franka/index.ts"),
	dual_franka: () => import("../src/robots/dual_franka/index.ts"),
	piper: () => import("../src/robots/piper/index.ts"),
	ur5e: () => import("../src/robots/ur5e/index.ts"),
};

for (const [robot, load] of Object.entries(LOADERS))
	test(`${robot}: the registered tools are the manifest's, with its schemas`, async () => {
		const flags: Record<string, unknown> = {};
		const registered = new Map<string, { description: string; parameters: unknown }>();
		const pi = {
			on: () => {},
			registerFlag: (name: string, o: { default?: unknown }) => {
				flags[name] = o.default;
			},
			getFlag: (name: string) => flags[name],
			// Memory's grep and find are pi's own tools (../src/capabilities/memory), not the robot's.
			registerTool: (t: { name: string; description: string; parameters: unknown }) => {
				if (!SEARCH_TOOLS.includes(t.name)) registered.set(t.name, t);
			},
			registerCommand: () => {},
			registerProvider: () => {},
			registerMessageRenderer: () => {},
			registerShortcut: () => {},
			setActiveTools: () => {},
			getActiveTools: () => [],
			appendEntry: () => {},
			events: { emit: () => {}, on: () => () => {} },
		} as unknown as ExtensionAPI;
		(await load()).default(pi);
		const m = loadManifest(robot);
		const declared = new Map(tools(m).map((e) => [e.name, e]));
		for (const [name, t] of registered) {
			const e = declared.get(name);
			// finish is the robot base's own tool (declared as modules/finish).
			assert.ok(e, `${robot} registers ${name}, which its manifest does not declare`);
			if (!e.module) assert.equal(t.description.length > 0, true, `${name} has the manifest's description`);
		}
		for (const e of declared.values()) assert.ok(toolSchema(e, { cameras: ["a"], arms: [] }));
	});

test("a manifest is looked up by one file name: a name with a path in it opens no file elsewhere", (t) => {
	// A manifests' directory with files next to it and below it. Without the name check, a name with a path in it
	// loaded a forged manifest whose robot field repeats the name, and read a file of any name (a URL's fragment or
	// query drops the .json; a backslash is a URL's slash).
	const base = mkdtempSync(join(tmpdir(), "manifest-names-"));
	const manifests = join(base, "manifests");
	mkdirSync(join(manifests, "sub"), { recursive: true });
	mkdirSync(join(base, "outside"));
	const env = process.env.PI_EMBODIED_MANIFESTS;
	t.after(() => {
		if (env === undefined) delete process.env.PI_EMBODIED_MANIFESTS;
		else process.env.PI_EMBODIED_MANIFESTS = env;
	});
	process.env.PI_EMBODIED_MANIFESTS = manifests;
	const entry = { name: "move", side: "env", method: "env.move", tier: "high", doc: { tool: "moves" } };
	const forged = (name: string) => JSON.stringify({ robot: name, primitives: [entry] });
	const absolute = join(base, "outside", "absolute");
	writeFileSync(join(base, "outside", "forged.json"), forged("../outside/forged"));
	writeFileSync(`${absolute}.json`, forged(absolute));
	writeFileSync(join(base, "outside", "plain"), "not a manifest");
	writeFileSync(join(manifests, "sub", "forged.json"), forged("sub/forged"));
	writeFileSync(join(manifests, "sub", "back.json"), forged("sub\\back"));
	writeFileSync(join(manifests, "toy.json"), forged("toy"));
	// A third-party robot's name: capitals, a dash and a dot are one file name.
	writeFileSync(join(manifests, "My-Arm.v2.json"), forged("My-Arm.v2"));
	for (const name of [
		"../outside/forged",
		absolute,
		"../outside/plain#",
		"../outside/plain?",
		"toy#",
		"sub/forged",
		"sub\\back",
		"toy/../toy",
		"/toy",
		"toy\n",
		"%2e%2e",
		"my arm",
		"file:toy",
		"t\u00f6y",
		".",
		"..",
		"...",
		"",
	])
		assert.throws(() => loadManifest(name), {
			message: `invalid robot name for a manifest: ${JSON.stringify(name)} (one file name: ASCII letters, digits, _, . and -, not dots only)`,
		});
	assert.deepEqual(
		loadManifest("toy").primitives.map((e) => e.name),
		["move"],
	);
	assert.equal(loadManifest("My-Arm.v2").robot, "My-Arm.v2");
	// A shared entry's file is one file name of common/ in the same way.
	writeFileSync(join(base, "outside", "shared.json"), JSON.stringify({ primitives: [entry] }));
	for (const [i, file] of ["..\\..\\outside\\shared", "../../outside/shared", "..", "sub\\x#"].entries()) {
		const robot = `uses${i}`;
		writeFileSync(join(manifests, `${robot}.json`), JSON.stringify({ robot, primitives: [{ use: `${file}/move` }] }));
		assert.throws(
			() => loadManifest(robot),
			/manifest use .*(must be one file name of common\/|expected "<file>\/<name>")/,
		);
	}
});

test("pi-side tools (side ts: the VLA and skill loops) are tool-mode only: never a code primitive", () => {
	for (const robot of ROBOTS) {
		const m = loadManifest(robot);
		const pi = m.primitives.filter((e) => e.side === "ts");
		for (const e of pi) assert.equal(e.doc.code, undefined, `${robot}.${e.name}: a ts tool has no code doc`);
		const names = new Set(pi.map((e) => e.name));
		const leaked = (["high", "low", "raw", "privileged", "low+privileged"] as const).flatMap((tier) =>
			codePrimitives(m, tier, () => true)
				.filter((p) => names.has(p.name) && !m.primitives.some((e) => e.name === p.name && e.side !== "ts"))
				.map((p) => `${tier}:${p.name}`),
		);
		assert.deepEqual(leaked, [], `${robot}: pi-side tools in code.api`);
	}
});

test("every manifest declares its embodiment, and a variant resolves here as on the server", () => {
	// The env meta values that select each robot's variants, and one that selects none.
	const metas: Record<string, unknown>[] = [{}, { robot: "unknown" }, { robot: ["panda_pair"] }];
	for (const robot of ROBOTS) {
		const e = loadManifest(robot).embodiment;
		assert.ok(e, `${robot}.json declares an embodiment`);
		for (const name of Object.keys(e.variants ?? {})) metas.push({ [e.variant_from as string]: name });
	}
	let python: Record<string, unknown[]> | undefined;
	try {
		python = JSON.parse(
			execFileSync(
				PYTHON,
				[
					"-c",
					"import json, sys; from pi_embodied_services.components.manifest import load_manifest, embodiment; " +
						"metas = json.loads(sys.argv[1]); " +
						"print(json.dumps({r: [embodiment(load_manifest(r), m) for m in metas] for r in sys.argv[2:]}))",
					JSON.stringify(metas),
					...ROBOTS,
				],
				{ encoding: "utf8", env: { ...process.env, PYTHONPATH: SERVICES } },
			),
		);
	} catch {
		// No Python with the services' dependencies here: the TS side alone.
	}
	for (const robot of ROBOTS) {
		const here = metas.map((m) => embodimentOf(loadManifest(robot), m));
		assert.equal(here[0].variant, null);
		if (python) assert.deepEqual(here, python[robot], `${robot}: pi and the server resolve one embodiment`);
	}
	const maniskill = loadManifest("maniskill");
	assert.deepEqual(embodimentOf(maniskill, { robot: "panda_pair" }).arms, ["left", "right"]);
	assert.equal(embodimentOf(maniskill, { robot: "panda_pair" }).kind, "dual_arm");
	assert.equal(embodimentOf(maniskill, { robot: "panda" }).kind, "arm");
	// A meta value that is an inherited property name selects no variant.
	assert.equal(embodimentOf(maniskill, { robot: "constructor" }).variant, null);
	assert.deepEqual(embodimentOf(loadManifest("robosuite"), { env: "TwoArmLift" }).arms, ["robot0", "robot1"]);
	assert.deepEqual(embodimentOf(loadManifest("piper"), { arm: "dual" }).cameras, [
		"front",
		"wrist_left",
		"wrist_right",
	]);
	assert.throws(
		() => embodimentOf({ robot: "bare", internal: [], primitives: [], digest: "" }),
		/bare.json declares no embodiment/,
	);
});

test("an embodiment block is checked as the services check it", () => {
	const good = {
		kind: "arm",
		arms: [],
		grippers: "parallel",
		base: "none",
		cameras: ["agentview"],
		depth: "all",
		action: { step: null, motion: ["pose"] },
		control_hz: null,
	};
	checkEmbodiment(good, "toy");
	checkEmbodiment({ ...good, variant_from: "robot", variants: { pair: { arms: ["left", "right"] } } }, "toy");
	const cases: [Record<string, unknown>, RegExp][] = [
		[{ kind: "centaur" }, /toy.kind: must be one of arm, dual_arm/],
		[{ base: "wheels" }, /toy.base: must be one of/],
		[{ grippers: "claws" }, /toy.grippers: must be one of/],
		[{ depth: true }, /toy.depth: must be one of/],
		[{ arms: "left" }, /toy.arms: must be a list of names/],
		[{ cameras: [""] }, /toy.cameras: must be a list of names/],
		[{ action: { step: "", motion: [] } }, /toy.action: must be/],
		[{ action: { step: null, motion: ["fly"] } }, /toy.action: must be/],
		[{ action: { step: null } }, /toy.action: must be/],
		[{ control_hz: 0 }, /toy.control_hz: must be a positive number or null/],
		[{ control_hz: true }, /toy.control_hz: must be a positive number or null/],
		[{ cameras_from_config: "yes" }, /toy.cameras_from_config: must be true or false/],
		[{ legs: 4 }, /toy: unknown field\(s\) legs/],
		[{ variant_from: "robot" }, /variant_from and variants go together/],
		[{ variants: { a: { arms: [] } } }, /variant_from and variants go together/],
		[{ variant_from: "robot", variants: {} }, /toy.variants: must be a non-empty object/],
		[{ variant_from: "", variants: { a: { arms: [] } } }, /toy.variant_from: must name/],
		[{ variant_from: "robot", variants: { a: {} } }, /toy.variants.a: changes nothing/],
		[{ variant_from: "robot", variants: { a: { kind: "centaur" } } }, /toy.variants.a.kind: must be one of/],
		[{ variant_from: "robot", variants: { a: { variants: {} } } }, /toy.variants.a: unknown field\(s\) variants/],
	];
	for (const [edit, why] of cases) assert.throws(() => checkEmbodiment({ ...good, ...edit }, "toy"), why);
	const { depth: _depth, ...short } = good;
	assert.throws(() => checkEmbodiment(short, "toy"), /toy: missing field\(s\) depth/);
	assert.throws(() => checkEmbodiment([], "toy"), /toy: must be an object/);
});
