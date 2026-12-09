import assert from "node:assert/strict";
import { test } from "node:test";
import type { ExtensionAPI } from "@earendil-works/pi-coding-agent";
import { SCRIPTED_TOOLS, scriptedArgs, scriptedOn, scriptedTools } from "../src/primitives/scripted.ts";
import libero from "../src/robots/libero/index.ts";
import maniskill from "../src/robots/maniskill/index.ts";
import { deployFlags } from "./helpers/deployment.ts";

function fakePi(flagValues: Record<string, unknown> = {}) {
	flagValues = deployFlags(flagValues);
	const flags: Record<string, unknown> = {};
	const tools = new Map<string, unknown>();
	const api: Record<string, unknown> = {
		on: () => {},
		registerFlag: (name: string, o: { default?: unknown }) => {
			flags[name] = name in flagValues ? flagValues[name] : o.default;
		},
		getFlag: (name: string) => flags[name],
		registerTool: (t: { name: string }) => tools.set(t.name, t),
		registerCommand: () => {},
		setActiveTools: () => {},
		getActiveTools: () => [],
		appendEntry: () => {},
		events: { emit: () => {}, on: () => () => {} },
	};
	const pi = new Proxy(api, { get: (t, k: string) => t[k] ?? (() => {}) }) as unknown as ExtensionAPI;
	return { pi, flags, tools };
}

test("--scripted is off by default; on, push and pull mount once, at the first start, and the env server gets --scripted", () => {
	const off = fakePi();
	const none: string[] = [];
	const activateOff = scriptedTools(off.pi, (name) => none.push(name));
	assert.equal(off.flags.scripted, false);
	assert.equal(scriptedOn(off.pi), false);
	assert.deepEqual(scriptedArgs(off.pi), []);
	assert.deepEqual(activateOff(), []);
	assert.deepEqual(none, [], "nothing is registered with the flag off");
	const on = fakePi({ scripted: true });
	const mounted: string[] = [];
	const activate = scriptedTools(on.pi, (name) => mounted.push(name));
	assert.equal(scriptedOn(on.pi), true);
	assert.deepEqual(scriptedArgs(on.pi), ["--scripted"]);
	assert.deepEqual(mounted, [], "not at load");
	assert.deepEqual(activate(), [...SCRIPTED_TOOLS]);
	assert.deepEqual(activate(), [...SCRIPTED_TOOLS]);
	assert.deepEqual(mounted, [...SCRIPTED_TOOLS], "mounted once");
	// The robots register the flag, and no tool at load.
	for (const load of [libero, maniskill]) {
		const r = fakePi({ scripted: true });
		load(r.pi);
		assert.ok("scripted" in r.flags);
		assert.ok(!r.tools.has("push") && !r.tools.has("pull"));
	}
});
