import assert from "node:assert/strict";
import test from "node:test";
import type { ExtensionAPI } from "@earendil-works/pi-coding-agent";
import { runModules } from "../src/infra/modules/run.ts";
import { onlyTools } from "../src/primitives/only-tools.ts";

function setup(flagValues: Record<string, unknown>) {
	const flags: Record<string, unknown> = { ...flagValues };
	const pi = {
		registerFlag: (name: string, o: { default?: unknown }) => {
			if (!(name in flags)) flags[name] = o.default;
		},
		getFlag: (name: string) => flags[name],
	} as unknown as ExtensionAPI;
	return onlyTools(pi);
}
const TOOLS = ["view", "pick", "place", "open_drawer", "finish"];

test("without --only-tools the robot keeps all its tools", () => {
	const o = setup({});
	assert.equal(o.on(), false);
	assert.deepEqual(o.filter("toy", TOOLS), TOOLS);
	assert.equal(o.configError(), undefined);
});

test("the list narrows the robot's tools in the robot's order and keeps finish", () => {
	const o = setup({ "only-tools": " place, pick ,pick,, " });
	assert.equal(o.on(), true);
	assert.deepEqual(o.names(), ["place", "pick"]);
	assert.deepEqual(o.filter("toy", TOOLS), ["pick", "place", "finish"]);
	assert.deepEqual(o.filter("toy", ["pick", "place"]), ["pick", "place"]);
	assert.equal(o.configError(), undefined);
});

test("a name the robot does not offer in this run refuses the start and lists what it offers", () => {
	const o = setup({ "only-tools": "pick,pour,wipe" });
	assert.throws(
		() => o.filter("toy", TOOLS),
		/^Error: --only-tools: toy does not offer pour, wipe in this run \(its tools: view, pick, place, open_drawer\)$/,
	);
});

test("finish in the list and a mode with its own tools are refused", () => {
	assert.match(setup({ "only-tools": "pick,finish" }).configError() ?? "", /finish is always available; leave it out/);
	for (const [flags, mode] of [
		[{ units: "true" }, "pure --units mode"],
		[{ units: "pure" }, "pure --units mode"],
		[{ code: "true" }, "pure --code mode"],
		[{ code: true }, "pure --code mode"],
		[{ mm: "true" }, "MotorMind mode"],
		[{ mm: true, units: "true" }, "MotorMind mode"],
	] as const)
		assert.match(
			setup({ "only-tools": "pick", ...flags }).configError() ?? "",
			new RegExp(`--only-tools cannot run in ${mode}, which mounts its own tools`),
		);
	for (const flags of [{ units: "both" }, { code: "both" }, { units: "false", code: "false", mm: "false" }])
		assert.equal(setup({ "only-tools": "pick", ...flags }).configError(), undefined);
	assert.equal(setup({ units: "true" }).configError(), undefined);
});

test("a skills run records act/skills in place of act/tools, also beside code", () => {
	const facts = {
		robot: "toy",
		units: false,
		vdm: false,
		privileged: false,
		anchored: false,
		xpolicy: false,
		motormind: false,
		verified: false,
		keepImages: 0,
		memory: false,
		planner: "model",
		requires: [],
		tools: [],
	};
	const act = (over: object) => runModules({ ...facts, ...over }).filter((m) => m.startsWith("act/"));
	assert.deepEqual(act({ skills: true }), ["act/skills"]);
	assert.deepEqual(act({}), ["act/tools"]);
	assert.deepEqual(act({ skills: true, code: "both" }), ["act/code", "act/skills"]);
	assert.deepEqual(act({ skills: true, code: "true" }), ["act/code"]);
});
