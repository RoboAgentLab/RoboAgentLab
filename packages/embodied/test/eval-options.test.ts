import assert from "node:assert/strict";
import { spawnSync } from "node:child_process";
import { mkdtempSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { test } from "node:test";

const helper = new URL("../src/scripts/eval-options.sh", import.meta.url).pathname;

function parse(args: string[], defaults = "") {
	const dir = mkdtempSync(join(tmpdir(), "eval-options-"));
	try {
		const harness = join(dir, "parse.sh");
		writeFileSync(
			harness,
			`#!/usr/bin/env bash
set -uo pipefail
source "$1"
shift
eval_options_defaults ${defaults}
robot=panda
eval_robot_option() { case $1 in --robot) robot=$2 ;; --robot=*) robot=\${1#*=} ;; esac; }
eval_parse_options "$@"
eval_normalize_options
echo "extras=$extras" >&2
node -e 'console.log(JSON.stringify(process.argv.slice(1)))' "$model" "$turns" "$units" "$CODE_BUDGET_FLAGS" "$vdm_video" "$robot" "$@"
`,
		);
		return spawnSync("bash", [harness, helper, ...args], {
			encoding: "utf8",
			env: { ...process.env, units_opts: "+stale=true", units_plugins: "stale" },
		});
	} finally {
		rmSync(dir, { recursive: true, force: true });
	}
}

test("shared eval options preserve pi argv and robot options while normalizing equivalent spellings", () => {
	const variants = [
		[
			"--model",
			"provider/model",
			"--max-turns",
			"12",
			"--units",
			"pure",
			"--units-plugins",
			"",
			"--code-max-calls",
			"7",
			"--vdm-video",
			"--vdm-video-frames",
			"4",
			"--robot",
			"fetch",
		],
		[
			"--model=provider/model",
			"--max-turns=12",
			"--units=pure",
			"--units-plugins=",
			"--code-max-calls=7",
			"--vdm-video=true",
			"--vdm-video-frames=4",
			"--robot=fetch",
		],
	];
	for (const flags of variants) {
		const args = [...flags, "--future-option=value", "@task.md"];
		const result = parse(args);
		assert.equal(result.status, 0, result.stderr);
		assert.deepEqual(JSON.parse(result.stdout), [
			"provider/model",
			"12",
			"true+plugins=",
			"timeout=+max_calls=7+max_move=+helpers=false",
			"4",
			"fetch",
			...args,
		]);
	}
});

test("shared defaults exclude inherited experiment suffixes and preserve protocol turn defaults", () => {
	for (const [defaults, turns] of [
		["", "0"],
		["100", "100"],
	]) {
		const result = parse(["--units"], defaults);
		assert.equal(result.status, 0, result.stderr);
		const values = JSON.parse(result.stdout);
		assert.equal(values[1], turns);
		assert.equal(values[2], "true");
	}
});

test("explicit planner options override protocol defaults and repeated scalar flags use the last value", () => {
	const result = parse(["--max-turns=10", "--max-turns", "20", "--code-oracle=grasp"], "100");
	assert.equal(result.status, 0, result.stderr);
	const values = JSON.parse(result.stdout);
	assert.equal(values[1], "20");
	assert.equal(values[3], "timeout=+max_calls=+max_move=+helpers=false+oracle");
});

test("--code-value-map is keyed as pi runs it, apart from --code-helpers, and a run without it keeps its key", () => {
	for (const args of [
		["--code-value-map"],
		["--code-value-map=true"],
		["--code-value-map", "--model", "m/x"],
		["--code-value-map", "@task.md"],
	]) {
		// biome-ignore format: one line
		const result = parse(args);
		assert.equal(result.status, 0, `${args.join(" ")}: ${result.stderr}`);
		assert.equal(
			JSON.parse(result.stdout)[3],
			"timeout=+max_calls=+max_move=+helpers=false+value_map",
			args.join(" "),
		);
	}
	const key = (args: string[]) => JSON.parse(parse(args).stdout)[3];
	assert.equal(key(["--code-value-map", "--code-helpers"]), "timeout=+max_calls=+max_move=+helpers=true+value_map");
	assert.equal(key(["--code-helpers"]), "timeout=+max_calls=+max_move=+helpers=true");
	assert.equal(key(["--code-value-map", "--code-oracle", "x.py"]), "timeout=+max_calls=+max_move=+helpers=false+value_map+oracle"); // biome-ignore format: one line
	assert.equal(key(["--code-rehearse", "4"]), "timeout=+max_calls=+max_move=+helpers=false+rehearse=4");
	assert.equal(key(["--code-value-map", "--code-rehearse=4", "--code-oracle", "a.py,b.py"]), "timeout=+max_calls=+max_move=+helpers=false+value_map+rehearse=4+oracle"); // biome-ignore format: one line
	const swallowed = parse(["--code-value-map", "yes"]);
	assert.equal(swallowed.status, 2);
	assert.match(swallowed.stderr, /--code-value-map takes no value: pi would inject value_map and swallow 'yes'/);
	assert.match(parse(["--code-value-map=false"]).stderr, /omit --code-value-map for a run without it/);
});

test("--code-helpers is keyed as pi runs it: on in every accepted spelling", () => {
	for (const args of [
		["--code-helpers"],
		["--code-helpers=true"],
		["--code-helpers", "--model", "m/x"],
		["--code-helpers", "@task.md"],
	]) {
		const result = parse(args);
		assert.equal(result.status, 0, `${args.join(" ")}: ${result.stderr}`);
		assert.equal(JSON.parse(result.stdout)[3], "timeout=+max_calls=+max_move=+helpers=true", args.join(" "));
	}
	assert.equal(JSON.parse(parse([]).stdout)[3], "timeout=+max_calls=+max_move=+helpers=false");
});

test("boolean values that pi would interpret differently are rejected before running a task", () => {
	// --code-helpers too (audit 92245e3 CM-4): `--code-helpers=false` ran with the helpers, keyed as without.
	for (const flag of [
		"stateless",
		"privileged",
		"anchor-image",
		"vdm",
		"vdm-wrist",
		"vdm-video",
		"waypoints",
		"object-memory",
		"progress",
		"ask-image",
		"ask-operator",
		"recall",
		"preferences-write",
		"code-helpers",
		"code-value-map",
	]) {
		for (const args of [[`--${flag}=false`], [`--${flag}`, "false"]]) {
			const result = parse(args);
			assert.equal(result.status, 2, `${args.join(" ")}: ${result.stderr}`);
			assert.equal(result.stdout, "");
		}
	}
});

/** The `extras` a run with these arguments is keyed by (the list valid() compares with a result's). */
const extrasOf = (args: string[]) => {
	const result = parse(args);
	assert.equal(result.status, 0, `${args.join(" ")}: ${result.stderr}`);
	return /^extras=(.*)$/m.exec(result.stderr)?.[1];
};

test("the run's extras are every flag the robot records as one: --listen with a folder, --progress and --ask-image too", () => {
	assert.equal(extrasOf(["--listen", "/x", "--progress", "--ask-image"]), "ask-image,listen,progress");
	assert.equal(
		extrasOf(["--waypoints", "--listen=/x", "--progress=true", "--ask-image=true", "--web-tools"]),
		"ask-image,listen,progress,waypoints,web-tools",
	);
	// '' and a missing value name no folder: the robot runs without listening.
	for (const off of [["--listen="], ["--listen", ""], ["--listen", " "], ["--listen"], ["--listen", "--progress"], []])
		assert.equal(extrasOf(off), off.includes("--progress") ? "progress" : "", JSON.stringify(off));
	assert.equal(extrasOf(["--listen", "@clips.md"]), "", "an @file is no value");
	// The last one given counts, as pi reads a flag given twice.
	assert.equal(extrasOf(["--listen", "/x", "--listen="]), "");
	assert.equal(extrasOf(["--listen=", "--listen", "/x"]), "listen");
	// The folder's name is not the next flag's: what follows it is still read.
	assert.equal(extrasOf(["--listen", "/x", "--ask-image"]), "ask-image,listen");
	// So is the question to the operator; the script that answers it is a parameter, compared by its digest.
	assert.equal(extrasOf(["--ask-operator", "--operator-answers", "/x.json"]), "ask-operator");
	// And the search of the libraries; how it ranks is a parameter.
	assert.equal(extrasOf(["--recall", "--retrieval", "hybrid"]), "recall");
	// The tool that writes a user's preference is an extra; reading them (--preferences <user>) mounts no tool and is
	// a parameter of the run, not an extra.
	assert.equal(extrasOf(["--preferences", "alice", "--preferences-write"]), "preferences-write");
	assert.equal(
		extrasOf(["--preferences-write=true", "--progress", "--preferences=alice"]),
		"preferences-write,progress",
	);
	assert.equal(extrasOf(["--preferences", "alice"]), "");
});
