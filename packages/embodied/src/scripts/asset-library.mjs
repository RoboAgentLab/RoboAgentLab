#!/usr/bin/env node
/**
 * asset-library.mjs index <dir> --out <index.json> [--layout auto] [--name <text>] [--licence <text>]
 * asset-library.mjs search <index.json> <words> [--k 10] [--category <word>] [--placement floor|wall|ceiling|object]
 *                   [--min <m>] [--max <m>] [--size <x>,<y>,<z>] [--licensed] [--licences <a>,<b>] [--min-score <n>]
 *                   [--retrieval lexical|dense|hybrid] [--embed <address>] [--embedding-model <name>] [--text]
 * asset-library.mjs take <index.json> <id> --assets <store> [options of the job]
 * asset-library.mjs make --assets <store> --provider <name> [options of the job]
 * asset-library.mjs export --assets <store> --to usd|sdf --out <dir> (--scene <scene.xml> | --asset <SHA-256>)
 *
 * Assets for the scenes of `infra/gen_scene` from what the operator has (src/infra/asset-library.ts). Nothing is downloaded.
 *
 * `index` lists the assets of a folder in one of the layouts the services' `scenes/library.py` names, with what the library
 * says of each: kind, words, size, where it goes and its licence, which is null when nobody knows. `--licence` is the
 * operator's word for a library that says none. `search` prints the assets most like the words, as JSON (--text: a line
 * each). `--size` asks for edges in metres: of the best by the words, those come first that are nearest to it. dense and
 * hybrid need an embedding server (--embed: the services' own, or with --embedding-model an OpenAI-compatible address, whose
 * key is $PI_EMBODIED_EMBEDDING_KEY); the vectors are kept beside the index. `take` makes the one named a record of the
 * asset store and prints its SHA-256, by which a spec of version 2 names it (gen-scene.mjs --assets). `make` has a model the
 * operator runs, a command or a service, make a mesh of a picture or a text, which becomes a record in the same way
 * (`scenes/generated.py`). `export` writes a scene or an asset as USD or SDF (`scenes/export.py`), and says what is lost.
 *
 * The last three and `index` are jobs of the services: their options are `python -m pi_embodied_services.scenes.library`,
 * `.generated` and `.export`'s own, and go to them as they are. The interpreter is --python, else $PI_EMBODIED_RL_PYTHON,
 * else python3, with numpy and scipy, and Pillow for pictures. Exit 1 on an error, 4 when the job refuses what it was given,
 * and 1 when a search finds nothing.
 */
import { spawnSync } from "node:child_process";
import { resolve } from "node:path";
import { parseArgs } from "node:util";
import { foundLine, PLACEMENTS, readIndex, searchLibrary } from "../infra/asset-library.ts";
import { EXIT_REFUSED, jobReason } from "../infra/gen-scene.ts";
import { apiEmbedder, KEY_ENV, RETRIEVAL_MODES, serviceEmbedder, VectorIndex, vectorsBeside } from "../infra/retrieval.ts";
import { jobEnv, jobPython } from "../infra/rl-train.ts";

const USAGE = "usage: asset-library.mjs index <dir> ... | search <index.json> <words> ... | take <index.json> <id> ... | make ... | export ...";

/** `args` without the option `name`, and its value. */
function without(args, name) {
	const at = args.findIndex((a) => a === `--${name}` || a.startsWith(`--${name}=`));
	if (at < 0) return [args, undefined];
	if (args[at].includes("=")) return [args.toSpliced(at, 1), args[at].slice(name.length + 3)];
	if (args[at + 1] === undefined) throw new Error(`--${name} needs a value`);
	return [args.toSpliced(at, 2), args[at + 1]];
}

/** Runs a job of the services, with what it says on its stdout as this one's. */
function job(module, args) {
	const [rest, python] = without(args, "python");
	const ran = spawnSync(jobPython(python), ["-m", `pi_embodied_services.${module}`, ...rest], { env: jobEnv(), encoding: "utf8", stdio: ["ignore", "pipe", "pipe"], maxBuffer: 64 << 20 }); // biome-ignore format: one line
	if (ran.error) throw new Error(ran.error.message);
	if (ran.status !== 0) {
		console.error(`asset-library: ${jobReason(ran.stderr, module)}`);
		process.exit(ran.status === EXIT_REFUSED ? EXIT_REFUSED : 1);
	}
	process.stdout.write(ran.stdout);
}

const number = (name, v) => {
	if (v === undefined) return undefined;
	if (!/^(\d+(\.\d*)?|\.\d+)$/.test(v)) throw new Error(`--${name} must be a number, not ${v}`);
	return Number(v);
};

async function search(args) {
	const { values, positionals } = parseArgs({
		args,
		allowPositionals: true,
		options: {
			k: { type: "string" },
			category: { type: "string" },
			placement: { type: "string" },
			min: { type: "string" },
			max: { type: "string" },
			size: { type: "string" },
			licensed: { type: "boolean" },
			licences: { type: "string" },
			"min-score": { type: "string" },
			retrieval: { type: "string" },
			embed: { type: "string" },
			"embedding-model": { type: "string" },
			text: { type: "boolean" },
		},
	});
	if (positionals.length !== 2 || !positionals[1].trim()) throw new Error("search takes an index and the words to look for");
	const k = number("k", values.k) ?? 10;
	if (!Number.isInteger(k) || k < 1) throw new Error(`--k must be a whole number >= 1, not ${values.k}`);
	const mode = values.retrieval ?? "lexical";
	if (!RETRIEVAL_MODES.includes(mode)) throw new Error(`--retrieval must be one of ${RETRIEVAL_MODES.join(", ")}`);
	if (values.placement !== undefined && !PLACEMENTS.includes(values.placement)) throw new Error(`--placement must be one of ${PLACEMENTS.join(", ")}`); // biome-ignore format: one line
	const size = values.size?.split(",").map((v) => number("size", v.trim()));
	if (size && (size.length !== 3 || size.some((v) => !v))) throw new Error("--size must be three lengths in metres: x,y,z");
	if (mode === "lexical" && (values.embed || values["embedding-model"])) throw new Error("--embed and --embedding-model are for --retrieval dense or hybrid"); // biome-ignore format: one line
	if (mode !== "lexical" && !values.embed) throw new Error(`--retrieval ${mode} needs --embed <address> of an embedding server`);
	const file = resolve(positionals[0]);
	const index = readIndex(file);
	let vectors;
	if (mode !== "lexical") {
		const model = values["embedding-model"];
		const embedder = model ? apiEmbedder(values.embed, model, process.env[KEY_ENV]?.trim()) : await serviceEmbedder(values.embed);
		vectors = new VectorIndex(embedder, vectorsBeside(file));
	}
	const found = await searchLibrary(index, positionals[1], k, {
		mode,
		minScore: number("min-score", values["min-score"]),
		vectors,
		size,
		filter: {
			category: values.category,
			placement: values.placement,
			min: number("min", values.min),
			max: number("max", values.max),
			licensed: values.licensed,
			licences: values.licences?.split(","),
		},
	});
	console.log(values.text ? found.map(foundLine).join("\n") || "nothing found" : JSON.stringify(found, null, 2));
	return found.length;
}

try {
	const [command, ...args] = process.argv.slice(2);
	const [rest, assets] = command === "search" ? [args] : without(args, "assets");
	const store = () => {
		if (!assets?.trim()) throw new Error(`${command} needs --assets <store>`);
		return ["--store", resolve(assets)];
	};
	const named = (n) => {
		if (rest.length < n || rest.slice(0, n).some((a) => a.startsWith("--"))) throw new Error(USAGE);
		return [rest.slice(0, n), rest.slice(n)];
	};
	if (command === "index") {
		const [[dir], more] = named(1);
		job("scenes.library", ["index", "--root", resolve(dir), ...more]);
	} else if (command === "search") {
		process.exitCode = (await search(rest)) ? 0 : 1;
	} else if (command === "take") {
		const [[file, id], more] = named(2);
		job("scenes.library", ["take", "--index", resolve(file), `--id=${id}`, ...store(), ...more]);
	} else if (command === "make") job("scenes.generated", [...store(), ...rest]);
	else if (command === "export") job("scenes.export", [...store(), ...rest]);
	else throw new Error(USAGE);
} catch (e) {
	console.error(`asset-library: ${e instanceof Error ? e.message : e}`);
	process.exit(1);
}
