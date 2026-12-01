// The robot base in a real pi session (../src/robot.ts): pi's agent loop and its boundary events, which the robot's
// handlers rely on.

import assert from "node:assert/strict";
import { mkdtempSync, realpathSync, rmSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { test } from "node:test";
import { fauxAssistantMessage, fauxToolCall } from "@earendil-works/pi-ai/providers/faux";
import type { ExtensionAPI } from "@earendil-works/pi-coding-agent";
import { Type } from "typebox";
import { defineRobot, RESULT_ENTRY, UNPARSED_CALL_ENTRY } from "../src/robot.ts";
import { withSession } from "./helpers/pi-session.ts";

/** A toy robot with `move` and `finish`; `moved` counts the moves that ran. */
const toy = (moved: { n: number }) => (pi: ExtensionAPI) => {
	const r = defineRobot(pi, {
		name: "toy",
		task: [],
		keepImages: 1,
		start: async () => ["move", "finish"],
		result: () => ({}),
		status: () => ({ step: moved.n }),
		finish: {
			description: "finish",
			parameters: Type.Object({ status: Type.String(), summary: Type.String() }),
			result: (p: { status: string }) => ({ content: [{ type: "text" as const, text: p.status }], details: p }),
		},
	});
	r.tool("move", "move", Type.Object({}), async () => {
		moved.n++;
		return { content: [{ type: "text", text: "moved" }], details: {} };
	});
};

const LEAKED = '<atem:function_calls>\n<atem:invoke name="move">\n</atem:invoke>\n</atem:function_calls>';

test("in a real session a reply that holds its tool call as text is sent back, and the episode goes on to its finish", async (t) => {
	const base = realpathSync(mkdtempSync(join(tmpdir(), "robot-session-")));
	t.after(() => rmSync(base, { recursive: true, force: true }));
	const moved = { n: 0 };
	await withSession(base, [toy(moved)], async ({ session, faux }) => {
		faux.setResponses([
			fauxAssistantMessage(LEAKED),
			fauxAssistantMessage([fauxToolCall("move", {})], { stopReason: "toolUse" }),
			fauxAssistantMessage([fauxToolCall("finish", { status: "success", summary: "moved" })], {
				stopReason: "toolUse",
			}),
			fauxAssistantMessage("done"),
		]);
		await session.prompt("Solve the task.");
		assert.equal(moved.n, 1);
		const notes = session.sessionManager
			.getEntries()
			.filter((e) => e.type === "custom_message" && e.customType === UNPARSED_CALL_ENTRY);
		assert.equal(notes.length, 1);
		const results = session.sessionManager
			.getEntries()
			.flatMap((e) =>
				e.type === "custom" && e.customType === RESULT_ENTRY ? [e.data as Record<string, unknown>] : [],
			);
		assert.deepEqual(
			results.map((r) => [r.claimed, r.planner_error, r.planner_unparsed_call]),
			[["success", null, false]],
		);
	});
});

test("in a real session a planner that keeps its calls in its text is sent back twice, then the episode is scored", async (t) => {
	const base = realpathSync(mkdtempSync(join(tmpdir(), "robot-session-")));
	t.after(() => rmSync(base, { recursive: true, force: true }));
	const moved = { n: 0 };
	await withSession(base, [toy(moved)], async ({ session, faux }) => {
		faux.setResponses([fauxAssistantMessage(LEAKED), fauxAssistantMessage(LEAKED), fauxAssistantMessage(LEAKED)]);
		await session.prompt("Solve the task.");
		const entries = session.sessionManager.getEntries();
		assert.equal(
			entries.filter((e) => e.type === "custom_message" && e.customType === UNPARSED_CALL_ENTRY).length,
			2,
		);
		assert.equal(session.messages.filter((m) => m.role === "assistant").length, 3);
		assert.equal(moved.n, 0);
		await session.extensionRunner.emit({ type: "session_shutdown", reason: "quit" });
		const rows = session.sessionManager
			.getEntries()
			.flatMap((e) =>
				e.type === "custom" && e.customType === RESULT_ENTRY ? [e.data as Record<string, unknown>] : [],
			);
		assert.deepEqual(
			rows.map((r) => [r.planner_error, r.planner_unparsed_call]),
			[[null, true]],
		);
	});
});

test("in a real session a reply that holds its call as text after the budget is spent is not sent back: the episode ends there, scored, with the budget named", async (t) => {
	const base = realpathSync(mkdtempSync(join(tmpdir(), "robot-session-")));
	t.after(() => rmSync(base, { recursive: true, force: true }));
	const moved = { n: 0 };
	await withSession(
		base,
		[toy(moved)],
		async ({ session, faux }) => {
			faux.setResponses([
				fauxAssistantMessage([fauxToolCall("move", {})], { stopReason: "toolUse" }),
				fauxAssistantMessage(LEAKED),
				fauxAssistantMessage(LEAKED),
			]);
			await session.prompt("Solve the task.");
			await session.extensionRunner.emit({ type: "session_shutdown", reason: "quit" });
			const entries = session.sessionManager.getEntries();
			assert.equal(
				entries.filter((e) => e.type === "custom_message" && e.customType === UNPARSED_CALL_ENTRY).length,
				0,
			);
			assert.equal(session.messages.filter((m) => m.role === "assistant").length, 2);
			const row = entries.flatMap((e) =>
				e.type === "custom" && e.customType === RESULT_ENTRY ? [e.data as Record<string, unknown>] : [],
			);
			assert.deepEqual(
				row.map((r) => [r.planner_budget_exhausted, r.planner_unparsed_call, r.planner_error]),
				[["turns", true, null]],
			);
		},
		{ flags: { "max-turns": "1" } },
	);
});
