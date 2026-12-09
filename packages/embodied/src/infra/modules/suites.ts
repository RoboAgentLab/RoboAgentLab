/**
 * Evaluation suites (./suites/<id>.json): for a benchmark, the splits a headline number is taken over, how many
 * tasks, seeds and episodes each has, which eval script runs it and how the splits combine into the score. A paper
 * declaration's `reproduce[].suite` names one, so two works measured on the same suite are measured on the same
 * episodes. A count the source does not give is null and listed under `open`.
 */

import { existsSync, readdirSync, readFileSync } from "node:fs";
import { dirname, resolve } from "node:path";
import { fileURLToPath } from "node:url";
import type { Module, PaperDeclaration } from "./index.ts";

export const SUITES_DIR = resolve(dirname(fileURLToPath(import.meta.url)), "suites");
const SRC = resolve(dirname(fileURLToPath(import.meta.url)), "../..");

/** `episodes`: the score is successes over episodes; `groups`: the equal-weight mean of each group's rate. */
export const SCORES = ["episodes", "groups"] as const;

export type Split = {
	id: string;
	/** The eval script's selection for this split, when it takes one. */
	select?: string;
	/** With score `groups`: the group this split's episodes count in. */
	group?: string;
	tasks: number | null;
	seeds: number | null;
	episodes: number | null;
};
export type Suite = {
	id: string;
	title: string;
	/** The robot (manifest name) and its env module. */
	robot: string;
	env: string;
	/** Where the counts come from: a URL, or a file of this repository. */
	source: string;
	metric: string;
	/** The result field that says an episode succeeded. */
	success: string;
	score: (typeof SCORES)[number];
	eval: { script: string; args: string[]; flags: string[] };
	splits: Split[];
	episodes: number | null;
	open?: string[];
};

export function loadSuites(dir = SUITES_DIR): Suite[] {
	return readdirSync(dir)
		.filter((f) => f.endsWith(".json"))
		.map((f) => JSON.parse(readFileSync(`${dir}/${f}`, "utf8")) as Suite)
		.sort((a, b) => (a.id < b.id ? -1 : 1));
}

const count = (v: unknown) => v === null || (Number.isInteger(v) && (v as number) > 0);

/** What is wrong with the suites, one line each; empty when they are sound. */
export function checkSuites(suites: Suite[], registry: Module[], files?: string[]): string[] {
	const out: string[] = [];
	const modules = new Set(registry.map((m) => m.id));
	const seen = new Set<string>();
	for (const s of suites) {
		const at = `suite ${s.id}`;
		if (!/^[a-z0-9]+(-[a-z0-9]+)*$/.test(s.id ?? ""))
			out.push(`${at}: id must be lower-case words joined by hyphens`);
		if (seen.has(s.id)) out.push(`${at}: declared twice`);
		seen.add(s.id);
		for (const key of ["title", "robot", "source", "metric", "success"] as const)
			if (typeof s[key] !== "string" || !s[key]) out.push(`${at}: ${key} is missing`);
		if (!modules.has(s.env)) out.push(`${at}: env ${s.env} is not in the registry`);
		if (!SCORES.includes(s.score)) out.push(`${at}: score must be one of ${SCORES.join(", ")}`);
		if (!s.eval || !existsSync(`${SRC}/${s.eval.script}`))
			out.push(`${at}: eval script ${s.eval?.script} does not exist`);
		if (!Array.isArray(s.eval?.args) || !Array.isArray(s.eval?.flags)) out.push(`${at}: eval needs args and flags`);
		if (!Array.isArray(s.splits) || !s.splits.length) {
			out.push(`${at}: needs at least one split`);
			continue;
		}
		const ids = new Set<string>();
		for (const p of s.splits) {
			const sat = `${at} split ${p.id}`;
			if (!p.id || ids.has(p.id)) out.push(`${sat}: split ids must be present and distinct`);
			ids.add(p.id);
			for (const key of ["tasks", "seeds", "episodes"] as const)
				if (!count(p[key])) out.push(`${sat}: ${key} must be a positive integer or null`);
			if (p.tasks && p.seeds && p.episodes !== p.tasks * p.seeds)
				out.push(`${sat}: ${p.tasks} tasks x ${p.seeds} seeds is not ${p.episodes} episodes`);
			if ((s.score === "groups") !== (typeof p.group === "string" && p.group.length > 0))
				out.push(`${sat}: a split has a group exactly when the suite's score is groups`);
		}
		if (!count(s.episodes)) out.push(`${at}: episodes must be a positive integer or null`);
		const known = s.splits.every((p) => p.episodes !== null);
		const total = s.splits.reduce((n, p) => n + (p.episodes ?? 0), 0);
		if (known ? s.episodes !== total : s.episodes !== null)
			out.push(
				`${at}: episodes must be the sum of its splits (${known ? total : "null while a split's is unknown"})`,
			);
		const unknown = s.episodes === null || s.splits.some((p) => p.tasks === null || p.seeds === null);
		if (unknown && !s.open?.length) out.push(`${at}: a count that is null must be explained under open`);
	}
	if (files) {
		const want = new Set(suites.map((s) => `${s.id}.json`));
		for (const f of files)
			if (f.endsWith(".json") && !want.has(f)) out.push(`suites/${f}: the file name must be <id>.json`);
	}
	return out;
}

/** What is wrong between the paper declarations and the suites: an unknown suite, or an episode count that differs. */
export function checkReproduce(papers: PaperDeclaration[], suites: Suite[]): string[] {
	const out: string[] = [];
	const by = new Map(suites.map((s) => [s.id, s]));
	for (const p of papers)
		for (const r of p.reproduce) {
			const s = by.get(r.suite);
			if (!s) out.push(`${p.id}: reproduces on ${r.suite}, which is no suite (${[...by.keys()].join(", ")})`);
			else if (r.episodes !== null && s.episodes !== null && r.episodes !== s.episodes)
				out.push(`${p.id}: ${r.suite} has ${s.episodes} episodes, the declaration says ${r.episodes}`);
		}
	return out;
}

/** The score of a suite from per-split (successes, episodes), by its rule; null when nothing was run. */
export function score(suite: Suite, results: Record<string, { successes: number; episodes: number }>): number | null {
	const ran = suite.splits.filter((p) => (results[p.id]?.episodes ?? 0) > 0);
	if (!ran.length) return null;
	const rate = (splits: Split[]) =>
		splits.reduce((n, p) => n + results[p.id].successes, 0) / splits.reduce((n, p) => n + results[p.id].episodes, 0);
	if (suite.score === "episodes") return rate(ran);
	const groups = [...new Set(ran.map((p) => p.group))];
	return groups.reduce((n, g) => n + rate(ran.filter((p) => p.group === g)), 0) / groups.length;
}
