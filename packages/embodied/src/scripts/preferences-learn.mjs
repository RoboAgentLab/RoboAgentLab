#!/usr/bin/env node
/**
 * preferences-learn.mjs <examples.json> --user <name> (--model <provider/id> | --reply <file>) [--write]
 *                       [--dir <store>] [--thinking <level>] [--pi <bin>]
 *
 * A user's rule from a few of their placements (src/infra/preferences-learn.ts): a model summarises the examples into
 * one line, which is printed, and with --write added to the user's file in the preference store (--dir, else
 * $PI_EMBODIED_DIRS_PREFERENCES). A run reads it with --preferences <name>. --model asks
 * pi in print mode, one call (--pi, else $PI_EMBODIED_PI, else `pi`); --reply reads the answer from a file instead.
 *
 * Prints JSON: the user, the rule, the examples' digest, and `stored` (null without --write, else whether it was added,
 * how many entries the file has and its digest). A rule the store refuses is an error, and nothing is written. Exit 1 on
 * an error.
 */
import { spawnSync } from "node:child_process";
import { readFileSync } from "node:fs";
import { parseArgs } from "node:util";
import { appendPreference, readPreferences, userError } from "../infra/preferences.ts";
import { LEARN_SYSTEM, learnPrompt, readExamples, ruleOf } from "../infra/preferences-learn.ts";

const USAGE =
	"usage: preferences-learn.mjs <examples.json> --user <name> (--model <provider/id> | --reply <file>) [--write] [--dir <store>] [--thinking <level>] [--pi <bin>]";
const ASK_MS = 300_000;
try {
	const { values, positionals } = parseArgs({
		allowPositionals: true,
		options: {
			user: { type: "string" },
			model: { type: "string" },
			reply: { type: "string" },
			write: { type: "boolean" },
			dir: { type: "string" },
			thinking: { type: "string" },
			pi: { type: "string" },
		},
	});
	const model = values.model?.trim();
	if (positionals.length !== 1 || values.user === undefined || (values.reply === undefined) === !model) throw new Error(USAGE);
	if (values.reply !== undefined && (values.thinking || values.pi)) throw new Error(USAGE);
	const bad = userError(values.user);
	if (bad) throw new Error(bad);
	// Before the model is asked: a store that cannot take the rule would waste the call.
	const store = values.dir?.trim() || process.env.PI_EMBODIED_DIRS_PREFERENCES?.trim() || "";
	if (values.write) readPreferences(store, values.user);
	const { examples, sha256 } = readExamples(positionals[0]);
	let reply;
	if (values.reply !== undefined) reply = readFileSync(values.reply, "utf8");
	else {
		const pi = values.pi?.trim() || process.env.PI_EMBODIED_PI?.trim() || "pi";
		const args = ["-p", "--no-session", "--no-tools", "--no-extensions", "--no-skills", "--no-context-files",
			"--model", model, "--system-prompt", LEARN_SYSTEM]; // biome-ignore format: one list
		if (values.thinking) args.push("--thinking", values.thinking);
		const asked = spawnSync(pi, [...args, learnPrompt(examples)], { encoding: "utf8", timeout: ASK_MS, maxBuffer: 16 << 20 });
		if (asked.error) throw new Error(`${pi}: ${asked.error.message}`);
		if (asked.status !== 0)
			throw new Error(`the model's call exited ${asked.status ?? asked.signal}: ${(asked.stderr || "").trim().slice(-400)}`);
		reply = asked.stdout;
	}
	const rule = ruleOf(reply);
	if ("error" in rule) throw new Error(`${rule.error} (the reply: ${JSON.stringify(reply.trim().slice(0, 400))})`);
	const stored = values.write
		? await appendPreference(store, values.user, { text: rule.text, added: new Date().toISOString(), source: "model" })
		: null;
	console.log(JSON.stringify({ user: values.user, text: rule.text, model: model ?? null, placements: examples.seen.length, examples_sha256: sha256, stored }, null, 2));
} catch (e) {
	console.error(`preferences-learn: ${e instanceof Error ? e.message : e}`);
	process.exit(1);
}
