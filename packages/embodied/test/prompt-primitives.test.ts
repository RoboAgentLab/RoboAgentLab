import assert from "node:assert/strict";
import { test } from "node:test";
import type { SessionEntry } from "@earendil-works/pi-coding-agent";
import { renderPrimitives } from "../src/modes/code/index.ts";
import { sessionCodeApi } from "../src/modes/finetuned/sessions_to_sft.ts";
import { loadManifest } from "../src/primitives/manifest.ts";
import { PROMPT_ENTRY, promptPrimitives, sessionPrimitives } from "../src/primitives/prompt-primitives.ts";
import { codePrimitives } from "../src/primitives/registry.ts";
import { SYSTEM_PROMPT_ENTRY } from "../src/robot.ts";

const PROMPT = `TASK: go

PRIMITIVES (low tier):
def look():
    Look.

def pick(p: number[]):
    Pick at p.

    Moves the robot.

def push():
    Push.

SKILLS (these):
def pick(other):
    Not a primitive.
`;

test("promptPrimitives: the PRIMITIVES section alone, block by block", () => {
	assert.equal(PROMPT_ENTRY, SYSTEM_PROMPT_ENTRY);
	const got = promptPrimitives(PROMPT) as Map<string, string>;
	assert.deepEqual([...got.keys()], ["look", "pick", "push"]);
	assert.equal(got.get("pick"), "def pick(p: number[]):\n    Pick at p.\n\n    Moves the robot.");
	assert.equal(promptPrimitives("TOOLS (x):\ndef a():\n    b"), null);
	const entry = (text: string) => ({ type: "custom", customType: PROMPT_ENTRY, data: { text } });
	assert.deepEqual([...(sessionPrimitives([entry("none"), entry(PROMPT)]) ?? []).keys()].length, 3);
	assert.equal(sessionPrimitives([entry(PROMPT), entry("none")]), null);
	assert.equal(sessionPrimitives([entry(PROMPT), { ...entry("none"), customType: "note" }])?.size, 3);
	assert.equal(sessionPrimitives([]), null);
	// What code mode renders is what is read back.
	const toy = codePrimitives(loadManifest("robosuite"), "low", () => true);
	const text = renderPrimitives(toy);
	const back = promptPrimitives(`PRIMITIVES (low tier):\n${text}\n\nHELPERS (x):\n`) as Map<string, string>;
	assert.deepEqual([...back.keys()], toy.map((p) => p.name)); // biome-ignore format: one line
	assert.equal([...back.values()].join("\n\n"), text);
});

test("sessionCodeApi: the primitives the run had, under --privileged on the low tier too", () => {
	const m = loadManifest("robosuite");
	const entry = (customType: string, data: object) =>
		({ type: "custom", customType, data }) as unknown as SessionEntry;
	const privileged = codePrimitives(m, "privileged", () => true).map((p) => p.name);
	const listed = { tier: "privileged", available: privileged.filter((n) => n !== "ground_truth_poses") };
	const low = codePrimitives(m, "low+privileged", (c) => c !== "scripted");
	const had = low.map((p) => p.name).filter((n) => n !== "goto_pose");
	const text = `PRIMITIVES (low+privileged tier):\n${renderPrimitives(low.filter((p) => had.includes(p.name)))}\n`;
	const row = entry("robot_result", { code_api: "low+privileged" });
	const names = (entries: SessionEntry[], explicit = "") => [...sessionCodeApi(entries, m, {}, explicit).api.matchAll(/^def (\w+)/gm)].map((x) => x[1]); // biome-ignore format: one line
	// The session's own prompt says it, whatever the registry entry lists.
	assert.deepEqual(names([entry("code_api", listed), entry(PROMPT_ENTRY, { text }), row]), had);
	// Without a prompt the entry speaks of its own tier alone: a low-tier primitive is not absent for not being in it.
	const guessed = names([entry("code_api", listed), row]);
	const outside = low.map((p) => p.name).filter((n) => !privileged.includes(n));
	assert.ok(outside.length > 0 && outside.every((n) => guessed.includes(n)), guessed.join(", "));
	assert.ok(!guessed.includes("ground_truth_poses"), "the entry's tier has it, and the run did not");
	// Another tier asked for is not the one the prompt lists.
	const other = names([entry(PROMPT_ENTRY, { text }), row], "high");
	assert.deepEqual(other, codePrimitives(m, "high", () => true).map((p) => p.name)); // biome-ignore format: one line
});
