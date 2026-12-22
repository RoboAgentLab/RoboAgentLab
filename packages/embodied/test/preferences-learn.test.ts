import assert from "node:assert/strict";
import { spawnSync } from "node:child_process";
import { chmodSync, existsSync, mkdtempSync, readFileSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { test } from "node:test";
import { fileURLToPath } from "node:url";
import { MAX_TEXT, readPreferences } from "../src/infra/preferences.ts";
import { checkExamples, LEARN_SYSTEM, learnPrompt, ruleOf } from "../src/infra/preferences-learn.ts";

const SCRIPT = fileURLToPath(new URL("../src/scripts/preferences-learn.mjs", import.meta.url));
const EXAMPLES = {
	room: "bedroom",
	receptacles: ["drawer", "closet"],
	seen: [
		{ object: "white socks", receptacle: "drawer" },
		{ object: "wool coat", receptacle: "closet" },
	],
};
const RULE = "Put small clothes in the drawer and coats in the closet.";

test("the examples are a scenario without id and unseen objects, held to the benchmark's rules", () => {
	const s = checkExamples(EXAMPLES, "x");
	assert.deepEqual(
		[s.room, s.receptacles, s.seen, s.unseen],
		[EXAMPLES.room, EXAMPLES.receptacles, EXAMPLES.seen, []],
	);
	const prompt = learnPrompt(s);
	assert.match(
		prompt,
		/in the bedroom.*\n\nobjects = \["white socks", "wool coat"\]\nreceptacles = \["drawer", "closet"\]\npick_and_place\("white socks", "drawer"\)/,
	);
	assert.throws(() => checkExamples([], "x"), /x: not a JSON object/);
	assert.throws(() => checkExamples({ ...EXAMPLES, unseen: [] }, "x"), /x: unknown key unseen/);
	assert.throws(() => checkExamples({ ...EXAMPLES, seen: [] }, "x"), /seen must be a list of at least one placement/);
	assert.throws(
		() => checkExamples({ ...EXAMPLES, seen: [{ object: "hat", receptacle: "sofa" }] }, "x"),
		/not one of its receptacles/,
	);
});

test("ruleOf: one line the store takes; a longer one is refused, not cut", () => {
	assert.deepEqual(ruleOf(`# Summary:\n ${RULE}\n`), { text: RULE });
	assert.deepEqual(ruleOf("# Summary: \n"), { error: "the reply holds no summary" });
	assert.deepEqual(ruleOf("x".repeat(MAX_TEXT)), { text: "x".repeat(MAX_TEXT) });
	assert.match((ruleOf("x".repeat(MAX_TEXT + 1)) as { error: string }).error, /over 200 characters/);
	assert.match((ruleOf("a >>> b") as { error: string }).error, /must not hold/);
});

test("preferences-learn.mjs: prints the rule, stores it only with --write, and asks pi without tools", (t) => {
	const dir = mkdtempSync(join(tmpdir(), "preferences-learn-"));
	t.after(() => rmSync(dir, { recursive: true, force: true }));
	const [examples, reply, store, pi, argv] = ["examples.json", "reply.txt", "store", "pi", "argv"].map((f) =>
		join(dir, f),
	);
	writeFileSync(examples, JSON.stringify(EXAMPLES));
	writeFileSync(reply, `# Summary: ${RULE}\n`);
	const env = { ...process.env, PI_EMBODIED_DIRS_PREFERENCES: store, PI_EMBODIED_PI: "" };
	const run = (args: string[], over = {}) =>
		spawnSync(process.execPath, [SCRIPT, ...args], { encoding: "utf8", env: { ...env, ...over } });
	const base = [examples, "--user", "ana"];
	const shown = run([...base, "--reply", reply]);
	assert.equal(shown.status, 0, shown.stderr);
	const o = JSON.parse(shown.stdout);
	assert.deepEqual([o.user, o.text, o.model, o.placements, o.stored], ["ana", RULE, null, 2, null]);
	assert.match(o.examples_sha256, /^[0-9a-f]{64}$/);
	assert.ok(!existsSync(store), "nothing is written without --write");

	writeFileSync(pi, `#!/bin/sh\nfor a in "$@"; do printf '%s\\0' "$a"; done > "${argv}"\ncat "${reply}"\n`);
	chmodSync(pi, 0o755);
	const wrote = run([...base, "--model", "p/m", "--thinking", "low", "--pi", pi, "--write"]);
	assert.equal(wrote.status, 0, wrote.stderr);
	const kept = readPreferences(store, "ana");
	assert.deepEqual(
		kept.preferences.map((p) => [p.text, p.source]),
		[[RULE, "model"]],
	);
	assert.deepEqual(JSON.parse(wrote.stdout).stored, { added: true, entries: 1, digest: kept.digest });
	const args = readFileSync(argv, "utf8").split("\0").slice(0, -1);
	for (const f of ["-p", "--no-session", "--no-tools", "--no-extensions", "--no-skills", "--no-context-files"])
		assert.ok(args.includes(f), f);
	assert.equal(args[args.indexOf("--system-prompt") + 1], LEARN_SYSTEM);
	assert.equal(args[args.indexOf("--thinking") + 1], "low");
	assert.equal(args.at(-1), learnPrompt(checkExamples(EXAMPLES, "x")));
	// The same rule again is not a second entry.
	assert.equal(JSON.parse(run([...base, "--reply", reply, "--write"]).stdout).stored.added, false);

	const refused = (a: string[], why: RegExp, over = {}) => {
		rmSync(argv, { force: true });
		const r = run(a, over);
		assert.equal(r.status, 1);
		assert.match(r.stderr, why);
		assert.ok(!existsSync(argv), "the model is not asked");
	};
	const model = ["--model", "p/m", "--pi", pi];
	refused(base, /usage/);
	refused([...base, "--reply", reply, "--model", "p/m"], /usage/);
	refused([examples, "--user", "../ana", ...model], /not a user name/);
	refused([...base, ...model, "--write"], /no store is named/, { PI_EMBODIED_DIRS_PREFERENCES: "" });
	writeFileSync(reply, "x".repeat(MAX_TEXT + 1));
	refused([...base, "--reply", reply, "--write"], /over 200 characters.*the reply: "xxx/);
	writeFileSync(join(store, "ana.json"), "{");
	refused([...base, ...model, "--write"], /not JSON/);
});
