/**
 * Thinking that an endpoint binds to the conversation before it.
 *
 * Anthropic's newer models (Claude Fable 5.2) sign a thinking block together with what came before it: a request
 * that sends the block back after different content is refused ("Invalid `signature` in `thinking` block ... Content before this block
 * differs from when it was created"). The robot base stubs older camera frames in every request (../robot.ts,
 * --keep-images), which rewrites tool results that lie before a reply's thinking. So a block is sent back only
 * while the frames stubbed before it are the ones that were stubbed when it was made; otherwise it is left out, as
 * the endpoint's error asks. Only the outgoing request changes: the session keeps every block. The rule goes by
 * the api, not by the model: a Claude model that does not bind its thinking loses the replay of it too, as every
 * other planner's earlier thinking leaves the request by default (./replay-thinking.ts). With the default cut,
 * which moves at every look, that is every reply's thinking but the first's.
 *
 * The count is of this run's flags: a session resumed with another --keep-images, --image-trim-every or
 * --anchor-image, and a compaction, change the content before a block in ways the count does not see.
 *
 * The frames stubbed are the oldest, so a count tells which: `stubbed(n)` is how many of n frames a request with n
 * frames stubs. A reply made after `before` frames saw `stubbed(before)` of them stubbed; a request with `total`
 * frames stubs `min(before, stubbed(total))` of those. Leaving a block out changes nothing for the blocks kept:
 * a block is kept only if the stubs before it are unchanged, and then every block before it is kept or left out
 * as it was when the block was made.
 */

import type { AgentMessage } from "@earendil-works/pi-agent-core";
import type { AssistantMessage } from "@earendil-works/pi-ai";

/** The apis whose thinking blocks are signed with the conversation before them. */
const BOUND: ReadonlySet<string> = new Set(["anthropic-messages", "bedrock-converse-stream"]);

/** How many of `frames` camera frames a request stubs: all but --keep-images, in steps of --image-trim-every. */
export const stubbedFrames = (frames: number, keep: number, every: number) =>
	every > 0 ? every * Math.floor(Math.max(0, frames - keep) / every) : Math.max(0, frames - keep);

/**
 * `messages` without the thinking of the bound replies whose earlier frames are stubbed otherwise than when they
 * were made, or undefined when nothing changes. `anchor` is the tool result whose first frame is never stubbed
 * (--anchor-image) and is not counted. New arrays, never edited in place.
 */
export function dropUnboundThinking(
	messages: readonly AgentMessage[],
	stubbed: (frames: number) => number,
	anchor?: AgentMessage,
): { messages: AgentMessage[] } | undefined {
	const framesOf = (m: AgentMessage) =>
		m.role === "toolResult" ? m.content.filter((p) => p.type === "image").length - (m === anchor ? 1 : 0) : 0;
	const total = messages.reduce((n, m) => n + framesOf(m), 0);
	const now = stubbed(total);
	let before = 0;
	let changed = false;
	const out = messages.map((m) => {
		const seen = before;
		before += framesOf(m);
		if (m.role !== "assistant") return m;
		const a = m as AssistantMessage;
		if (!BOUND.has(a.api) || !Array.isArray(a.content) || !a.content.some((b) => b.type === "thinking")) return m;
		if (stubbed(seen) === Math.min(seen, now)) return m;
		changed = true;
		return { ...a, content: a.content.filter((b) => b.type !== "thinking") };
	});
	return changed ? { messages: out } : undefined;
}

/**
 * `messages` without any thinking of the bound replies: for a context that leaves earlier turns out (--stateless),
 * where the content before every reply kept is no longer what it was signed with.
 */
export function withoutBoundThinking<M extends { role: string; content?: unknown }>(messages: M[]): M[] {
	return messages.map((m) => {
		const a = m as unknown as AssistantMessage;
		if (m.role !== "assistant" || !BOUND.has(a.api) || !Array.isArray(a.content)) return m;
		if (!a.content.some((b) => b.type === "thinking")) return m;
		return { ...m, content: a.content.filter((b) => b.type !== "thinking") };
	});
}
