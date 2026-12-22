#!/usr/bin/env node
/**
 * harness-flags.mjs <folder>: the pi arguments of a run with that harness (src/infra/harness.ts), on one line:
 * `--harness=<absolute folder>`, then each flag its harness.json declares, as `--<flag>=<value>`. One declared false
 * prints nothing, because pi turns a switch on whatever value follows it (a string flag takes "false"). The robot checks
 * the declared flags and never sets them (src/capabilities/harness.ts), so this is what puts them on the command line,
 * where the eval scripts and params-match.mjs read them too:
 *
 *   P=$(node harness-flags.mjs <folder>) && C=$(node harness-flags.mjs <folder>) &&
 *     eval-parallel.sh --variant parent="$P" --variant candidate="$C" <robot> <out> <selection> ...
 *
 * Into a variable first: written inside --variant, a failure here is lost and the variant runs without its harness.
 * eval-parallel.sh splits a variant's arguments at white space, so a folder whose absolute path holds any is refused, as
 * readHarness refuses such a value. Exit 1 on an error.
 */
import { harnessArgs, readHarness } from "../infra/harness.ts";

try {
	const args = process.argv.slice(2);
	// An empty name is a `$(library.mjs checkout ...)` that failed, not the current directory.
	if (args.length !== 1 || !args[0].trim()) throw new Error("usage: harness-flags.mjs <folder>");
	console.log(harnessArgs(readHarness(args[0])).join(" "));
} catch (e) {
	console.error(`harness-flags: ${e instanceof Error ? e.message : e}`);
	process.exit(1);
}
