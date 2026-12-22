/**
 * A user's rule from a few of their placements, for the preference store (./preferences.ts): what TidyBot does before a
 * run. A model summarises where a person put a handful of objects into one general rule, with the first prompt of the
 * paper's protocol (./preferences-bench.ts), and the rule becomes one entry of the user's file with the source `model`.
 *
 * An examples file is `{"room"?, "receptacles": ["<name>"], "seen": [{"object", "receptacle"}]}`, a scenario of that
 * benchmark without its id and its unseen objects, held to the same rules. The rule is held to what the store takes
 * (`checkedText`): one line of at most MAX_TEXT characters. A longer reply is refused and not cut, as half a rule can
 * say the opposite of the whole.
 */

import { checkedText, MAX_TEXT } from "./preferences.ts";
import { checkScenarios, readJson, type Scenario, summaryOf, summaryPrompt } from "./preferences-bench.ts";

export const LEARN_SYSTEM = `You write down what a person likes, for a household robot that will put other objects away later. Reply with exactly what the prompt asks for and nothing else. The summary must have at most ${MAX_TEXT} characters.`;

const KEYS = ["room", "receptacles", "seen"];

/** The examples of a parsed file, or an error that names what is wrong. */
export function checkExamples(value: unknown, where: string): Scenario {
	if (!value || typeof value !== "object" || Array.isArray(value)) throw new Error(`${where}: not a JSON object`);
	const extra = Object.keys(value).filter((k) => !KEYS.includes(k));
	if (extra.length)
		throw new Error(`${where}: unknown key ${extra.join(", ")} (an examples file holds ${KEYS.join(", ")})`);
	return checkScenarios({ source: "examples", scenarios: [{ ...value, id: "examples" }] }, where, true).scenarios[0];
}

export function readExamples(path: string): { examples: Scenario; sha256: string } {
	const { value, sha256 } = readJson(path, "examples");
	return { examples: checkExamples(value, `examples ${path}`), sha256 };
}

export const learnPrompt = (examples: Scenario) => summaryPrompt(examples);

/** The rule a reply holds, as the store would keep it, or why it holds none. */
export function ruleOf(reply: string): { error: string } | { text: string } {
	const rule = summaryOf(reply);
	return rule ? checkedText(rule) : { error: "the reply holds no summary" };
}
