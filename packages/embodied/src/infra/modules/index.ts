/**
 * The module registry and the paper declarations (docs/modules-and-papers.md).
 *
 * `registry.json` names the shared modules a run is composed from, in eight classes (`env`, `obs`, `act`, `exec`,
 * `loop`, `mem`, `infra`, `evo`), each with a state: `exists`, `partial` (present, but not yet behind the module's
 * contract) or `planned`. `papers/<id>.json` declares one paper: the modules its method is composed from, the
 * `--preset` or `--tier` settings that run it here, and the numbers it reports. A declaration holds no code.
 *
 * `checkPapers` is what the tests and `src/scripts/papers-check.mjs` run: every module a declaration names is in the
 * registry, every setting is a preset the platform has, and the modules that setting stands for (`implied`) are in
 * the declaration and exist.
 */

import { readdirSync, readFileSync } from "node:fs";
import { fileURLToPath } from "node:url";
import { type Choice, choose, PRESET_NAMES } from "../tiers.ts";

export const CLASSES = ["env", "obs", "act", "exec", "loop", "mem", "infra", "evo"] as const;
export type ModuleClass = (typeof CLASSES)[number];
export type ModuleState = "exists" | "partial" | "planned";
export type Module = {
	id: string;
	state: ModuleState;
	title: string;
	tier?: "O1" | "O2" | "O3";
	level?: "A1" | "A2" | "A3";
};

export const GATES = ["none", "train_success", "held_out", "parent_vs_candidate", "human"] as const;
export const MODES = ["native", "bridge", "catalog"] as const;
/** `not_run`: declared only. The others are claims about a run here, so each needs `measured`. */
export const LEVELS = ["not_run", "runnable", "protocol", "matched", "blocked"] as const;

export type Reproduce = {
	suite: string;
	setting?: string;
	metric: string;
	episodes: number | null;
	reported: { value: number; source: string } | null;
	level: (typeof LEVELS)[number];
	measured: { value: number; episodes: number; run: string } | null;
	blocked?: string;
};
export type PaperDeclaration = {
	id: string;
	paper: { name: string; arxiv: string | null; repo: string; sha: string; license: string | null };
	taxonomy: { role: "actor" | "infrastructure" | "evolver"; cell: string; also?: string[] };
	mode: (typeof MODES)[number];
	compose: Record<Exclude<ModuleClass, "evo">, string[]> & { evo: { module: string; gate: (typeof GATES)[number] }[] };
	settings: { preset: string }[];
	reproduce: Reproduce[];
};

const DIR = fileURLToPath(new URL(".", import.meta.url));
export const PAPERS_DIR = `${DIR}papers`;

export function loadRegistry(file = `${DIR}registry.json`): Module[] {
	return (JSON.parse(readFileSync(file, "utf8")) as { modules: Module[] }).modules;
}

/** The declarations in `dir`, by file name; a file that is not `<id>.json` is reported by `checkPapers`. */
export function loadPapers(dir = PAPERS_DIR): PaperDeclaration[] {
	return readdirSync(dir)
		.filter((f) => f.endsWith(".json"))
		.sort()
		.map((f) => JSON.parse(readFileSync(`${dir}/${f}`, "utf8")) as PaperDeclaration);
}

/** `obs/segmenter:sam3` names the module `obs/segmenter` with the implementation `sam3`. */
export const moduleOf = (ref: string): string => ref.split(":")[0];

/**
 * The modules a `--preset` / `--tier` choice stands for, read from what it expands to (../tiers.ts): the action
 * surface, what the planner is fed back, and what the preset needs mounted. Only what the expansion settles; a
 * setting uses more (its robot's perception tools, for one), which the declaration lists under `compose`.
 */
export function implied(c: Choice): string[] {
	if ("error" in c) return [];
	const out = new Set<string>();
	if (c.kind === "tier") out.add("act/code");
	const { feedback, privileged } = c.axes;
	if (feedback === "image" || feedback === "image+vdm") out.add("obs/rgb");
	if (feedback === "vdm" || feedback === "image+vdm") out.add("obs/vqa");
	if (privileged) out.add("obs/gt_poses");
	const needs: Record<string, string[]> = {
		units: ["act/units"],
		humanclaw: ["act/units"],
		memory: ["mem/lessons"],
		vla: ["exec/vla", "act/subgoal"],
		vdm: ["obs/vqa"],
		xpolicy: ["exec/policy"],
		motormind: [],
		code: ["act/code"],
		detections: ["obs/segmenter"],
		rosbridge: ["env/ros2-bridge"],
	};
	for (const n of c.needs) for (const m of needs[n]) out.add(m);
	return [...out].sort();
}

/** The setting names a declaration may use: the presets, `capx-<tier>` included. */
export const SETTINGS = PRESET_NAMES;

/** What is wrong with the declarations, one message per problem; empty when they hold. */
export function checkPapers(papers: PaperDeclaration[], registry: Module[], files?: string[]): string[] {
	const out: string[] = [];
	const state = new Map(registry.map((m) => [m.id, m.state]));
	const seen = new Set<string>();
	for (const m of registry) {
		const cls = m.id.split("/")[0];
		if (!(CLASSES as readonly string[]).includes(cls) || !/^[a-z]+\/[a-z0-9_-]+$/.test(m.id))
			out.push(`registry: ${m.id} is not <class>/<name> with a class in ${CLASSES.join(", ")}`);
		if (seen.has(m.id)) out.push(`registry: ${m.id} is listed twice`);
		seen.add(m.id);
	}
	for (const f of files ?? [])
		if (!/^[a-z0-9-]+\.json$/.test(f)) out.push(`papers/${f}: only <id>.json declarations belong here`);
	const ids = new Set<string>();
	for (const p of papers) {
		const at = `papers/${p.id}.json`;
		if (ids.has(p.id)) out.push(`${at}: the id is used twice`);
		ids.add(p.id);
		if (files && !files.includes(`${p.id}.json`)) out.push(`${at}: the file is not named after its id`);
		if (!(MODES as readonly string[]).includes(p.mode))
			out.push(`${at}: mode ${p.mode} is not one of ${MODES.join(", ")}`);
		const declared = new Set<string>();
		for (const cls of CLASSES) {
			const refs = cls === "evo" ? p.compose.evo.map((e) => e.module) : p.compose[cls];
			for (const ref of refs ?? []) {
				const id = moduleOf(ref);
				declared.add(id);
				if (!state.has(id)) out.push(`${at}: ${ref} is not in the module registry`);
				else if (!id.startsWith(`${cls}/`)) out.push(`${at}: ${ref} is listed under ${cls}`);
			}
		}
		for (const e of p.compose.evo)
			if (!(GATES as readonly string[]).includes(e.gate))
				out.push(`${at}: ${e.module} has the gate ${e.gate}; the gates are ${GATES.join(", ")}`);
		if (p.mode !== "catalog" && p.settings.length === 0) out.push(`${at}: a ${p.mode} declaration names no setting`);
		for (const s of p.settings) {
			if (!SETTINGS.includes(s.preset)) {
				out.push(`${at}: ${s.preset} is not a preset; the presets are ${SETTINGS.join(", ")}`);
				continue;
			}
			const c = choose(undefined, s.preset);
			for (const id of c ? implied(c) : []) {
				// Frames with depth are frames: a paper that lists obs/rgbd has listed obs/rgb.
				if (id === "obs/rgb" && declared.has("obs/rgbd")) continue;
				if (!declared.has(id)) out.push(`${at}: --preset ${s.preset} runs ${id}, which compose does not list`);
				else if (state.get(id) === "planned")
					out.push(`${at}: --preset ${s.preset} runs ${id}, which the registry marks planned`);
			}
		}
		for (const [i, r] of p.reproduce.entries()) {
			const where = `${at}: reproduce[${i}]`;
			if (!(LEVELS as readonly string[]).includes(r.level))
				out.push(`${where}: level ${r.level} is not one of ${LEVELS.join(", ")}`);
			if (r.reported && !r.reported.source?.trim()) out.push(`${where}: the reported value has no source`);
			if (r.level === "blocked" ? !r.blocked?.trim() : r.blocked !== undefined)
				out.push(`${where}: a reason goes with the level blocked, and with no other`);
			const ran = r.level === "runnable" || r.level === "protocol" || r.level === "matched";
			if (ran !== (r.measured !== null))
				out.push(`${where}: level ${r.level} ${ran ? "needs" : "takes no"} measured value`);
			if (r.level === "matched" && !r.reported) out.push(`${where}: matched needs a reported value to match`);
		}
	}
	return out;
}

/**
 * What is wrong with the manifests' `provides` (../../primitives/manifest.ts): a reference to a module the registry
 * does not have, or marks planned (an entry that provides a module is that module, in part at least). One message per
 * reference.
 */
export function checkProvides(
	manifests: { robot: string; primitives: { name: string; provides?: string[] }[] }[],
	registry: Module[],
): string[] {
	const state = new Map(registry.map((m) => [m.id, m.state]));
	return manifests.flatMap((m) =>
		m.primitives.flatMap((e) =>
			(e.provides ?? []).flatMap((ref) => {
				const s = state.get(moduleOf(ref));
				if (s === undefined)
					return [`${m.robot}.json ${e.name}: provides ${ref}, which is not in the module registry`];
				if (s === "planned")
					return [`${m.robot}.json ${e.name}: provides ${ref}, which the registry marks planned`];
				return [];
			}),
		),
	);
}

/** Per module: the papers that declare it. A module no paper declares has an empty list. */
export function reverseIndex(papers: PaperDeclaration[], registry: Module[]): Map<string, string[]> {
	const idx = new Map<string, string[]>(registry.map((m) => [m.id, []]));
	for (const p of papers)
		for (const cls of CLASSES)
			for (const ref of cls === "evo" ? p.compose.evo.map((e) => e.module) : (p.compose[cls] ?? [])) {
				const users = idx.get(moduleOf(ref));
				if (users && !users.includes(p.id)) users.push(p.id);
			}
	return idx;
}

/** Per paper: the modules it declares that the registry marks planned (what stands between it and a full run). */
export function missing(p: PaperDeclaration, registry: Module[]): string[] {
	const planned = new Set(registry.filter((m) => m.state === "planned").map((m) => m.id));
	const refs = CLASSES.flatMap((cls) => (cls === "evo" ? p.compose.evo.map((e) => e.module) : (p.compose[cls] ?? [])));
	return [...new Set(refs.map(moduleOf).filter((id) => planned.has(id)))].sort();
}
