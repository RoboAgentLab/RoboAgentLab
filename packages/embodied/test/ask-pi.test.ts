import assert from "node:assert/strict";
import { spawnSync } from "node:child_process";
import { chmodSync, mkdtempSync, readdirSync, readFileSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { test } from "node:test";
import { ASK_TIMEOUT, askPi, askSeconds } from "../src/infra/ask-pi.ts";

const dir = mkdtempSync(join(tmpdir(), "ask-pi-"));
const script = (name: string, body: string) => {
	const file = join(dir, name);
	writeFileSync(file, `#!/bin/bash\n${body}\n`);
	chmodSync(file, 0o755);
	return file;
};
const Q = { model: "p/m", system: "sys", prompt: "a question", who: "the proposer" };
const limit = (value: string | undefined, run: () => void) => {
	const before = process.env[ASK_TIMEOUT];
	if (value === undefined) delete process.env[ASK_TIMEOUT];
	else process.env[ASK_TIMEOUT] = value;
	try {
		run();
	} finally {
		if (before === undefined) delete process.env[ASK_TIMEOUT];
		else process.env[ASK_TIMEOUT] = before;
	}
};

test("askPi: one question in print mode, with nothing a model could act with", () => {
	limit(undefined, () => {
		const pi = script("echo", `printf '%s\\n' "$@"`);
		const flags =
			"-p --no-session --no-tools --no-extensions --no-skills --no-context-files --model p/m --system-prompt sys";
		assert.equal(askPi({ pi, ...Q }), `${flags.split(" ").join("\n")}\na question\n`);
		assert.match(askPi({ pi, ...Q, thinking: "low" }), /\nsys\n--thinking\nlow\na question\n$/);
		assert.throws(
			() => askPi({ pi: script("bad", "echo no key >&2; exit 3"), ...Q }),
			/^Error: the proposer exited 3: no key$/,
		);
		assert.throws(() => askPi({ pi: join(dir, "none"), ...Q }), /none: .*ENOENT/);
	});
});

test("askPi: the time limit is the operator's, and an answer that is late says so", () => {
	const pi = script("slow", "exec sleep 20");
	limit("1", () =>
		assert.throws(
			() => askPi({ pi, ...Q, seconds: 600 }),
			/^Error: the proposer did not answer within 1 s \(PI_EMBODIED_ASK_TIMEOUT_S sets the limit\)$/,
		),
	);
	limit(undefined, () => {
		assert.throws(() => askPi({ pi, ...Q, seconds: 1 }), /did not answer within 1 s/);
		assert.equal(askSeconds(300), 300);
	});
	limit(" 1800 ", () => assert.equal(askSeconds(300), 1800));
	limit("", () => assert.equal(askSeconds(300), 300));
	for (const bad of ["0", "-5", "ten", "NaN", "Infinity", "86401"])
		limit(bad, () => assert.throws(() => askSeconds(300), /must be 1 to 86400 seconds, not /));
});

test("every script that asks a model asks through askPi", () => {
	const scripts = new URL("../src/scripts/", import.meta.url);
	for (const f of readdirSync(scripts).filter((n) => n.endsWith(".mjs"))) {
		const text = readFileSync(new URL(f, scripts), "utf8");
		assert.doesNotMatch(text, /"--no-context-files"/, f);
	}
	const late = spawnSync(
		process.execPath,
		[
			...[
				"--no-warnings",
				"--experimental-strip-types",
				new URL("symbolic.mjs", scripts).pathname,
				join(dir, "run"),
			],
			...["--world", "blocks", "--model", "p/m", "--pi", script("slow2", "exec sleep 20")],
		],
		{ encoding: "utf8", env: { ...process.env, [ASK_TIMEOUT]: "1" } },
	);
	assert.equal(late.status, 1);
	assert.match(late.stderr, /the writer did not answer within 1 s/);
});
