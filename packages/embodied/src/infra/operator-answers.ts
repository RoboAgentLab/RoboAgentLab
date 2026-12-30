/**
 * A scripted operator's answers (`--operator-answers <file>`, ../capabilities/ask-operator.ts): what a simulated
 * person says to the planner's questions, for a benchmark that has one and runs without a UI.
 *
 *   { "source"?: "<where the answers come from>",
 *     "answers": [ { "question" | "pattern": "...", "answer": "...", "task"?: { "<task field>": "<value>" } } ],
 *     "default"?: "..." }
 *
 * `question` is the question's exact text (runs of white space count as one space); `pattern` is a JavaScript regular
 * expression searched in it, in any case. `task` limits an entry to the episodes whose task fields have those values,
 * so one file serves a suite in which the same question has another answer per task. The exact entries are tried
 * before the patterns, each in file order, and the first that matches answers. A question nothing matches gets
 * `default`, and without one no answer: the planner is told so, and nothing is made up for it.
 *
 * A file that is not of this shape is refused whole, naming what is wrong: an entry that could never answer (the same
 * question for the same task twice, a task field the robot does not have) is refused too, since the run would
 * otherwise go on with a script that is not what its author wrote. `digest` is the SHA-256 of the canonical JSON of
 * the file's answers and default, so another spacing, key order or `source` is the same script.
 */

import { readFileSync, statSync } from "node:fs";
import { refuseUnderPi } from "./real-path.ts";
import { canonical, digestOf } from "./records.ts";

export type AnswerRule = { question?: string; pattern?: string; answer: string; task?: Record<string, string> };
export type OperatorAnswers = { answers: AnswerRule[]; default?: string; digest: string };
/** The answer of a script, and what gave it: an entry's index in `answers`, or the default. */
export type Scripted = { answer: string; rule: number | "default" };

export const MAX_FILE_BYTES = 4 * 1024 * 1024;

/** One line with single spaces: how a question is compared. */
export const oneLine = (s: string) => s.trim().replace(/\s+/g, " ");

const isObject = (v: unknown): v is Record<string, unknown> => typeof v === "object" && v !== null && !Array.isArray(v);

/** The script a parsed file holds; `where` starts an error's message. */
export function parseOperatorAnswers(value: unknown, where: string): OperatorAnswers {
	function fail(why: string): never {
		throw new Error(`${where}: ${why}`);
	}
	const text = (v: unknown, at: string): string =>
		typeof v === "string" && v.trim() ? v.trim() : fail(`${at} is not a non-empty string`);
	const only = (o: Record<string, unknown>, keys: string[], at: string) => {
		const extra = Object.keys(o).filter((k) => !keys.includes(k));
		if (extra.length) fail(`${at}unknown key ${extra.join(", ")} (known: ${keys.join(", ")})`);
	};
	if (!isObject(value)) fail("not a JSON object");
	only(value, ["source", "answers", "default"], "");
	if (value.source !== undefined) text(value.source, "source");
	if (!Array.isArray(value.answers)) fail("answers is not a list");
	const seen = new Map<string, number>();
	const answers = value.answers.map((e: unknown, i): AnswerRule => {
		const at = `answers[${i}]`;
		if (!isObject(e)) fail(`${at} is not an object`);
		only(e, ["question", "pattern", "answer", "task"], `${at}: `);
		if ((e.question === undefined) === (e.pattern === undefined))
			fail(`${at} must have either question (the exact text) or pattern (a regular expression)`);
		const rule: AnswerRule = { answer: text(e.answer, `${at}.answer`) };
		if (e.question !== undefined) rule.question = oneLine(text(e.question, `${at}.question`));
		else {
			// As written: white space at a pattern's ends is part of it.
			text(e.pattern, `${at}.pattern`);
			rule.pattern = e.pattern as string;
			try {
				new RegExp(rule.pattern, "iu");
			} catch (err) {
				fail(`${at}.pattern: ${(err as Error).message}`);
			}
		}
		if (e.task !== undefined) {
			if (!isObject(e.task) || !Object.keys(e.task).length) fail(`${at}.task is not an object of task fields`);
			rule.task = Object.fromEntries(
				Object.entries(e.task).map(([k, v]) =>
					typeof v === "string" || typeof v === "number"
						? [k, String(v)]
						: fail(`${at}.task.${k} is not a string or a number`),
				),
			);
		}
		const { answer: _, ...asked } = rule;
		const key = canonical(asked);
		const twin = seen.get(key);
		if (twin !== undefined) fail(`${at} asks what answers[${twin}] does, so it could never answer`);
		seen.set(key, i);
		return rule;
	});
	const fallback = value.default === undefined ? undefined : text(value.default, "default");
	if (!answers.length && fallback === undefined) fail("it has no answer and no default");
	return {
		answers,
		...(fallback === undefined ? {} : { default: fallback }),
		digest: digestOf({ answers, default: fallback ?? null }),
	};
}

/** The script of `path`. Throws, naming the file, when it is under ~/.pi, no readable file or not of the shape. */
export function readOperatorAnswers(path: string): OperatorAnswers {
	const where = `operator answers: ${path}`;
	const abs = refuseUnderPi(path, "operator answers: a file");
	let raw: string;
	try {
		const s = statSync(abs);
		// Only a regular file: reading a FIFO or a device would block the run or never end.
		if (!s.isFile()) throw new Error("not a file");
		if (s.size > MAX_FILE_BYTES) throw new Error(`over ${MAX_FILE_BYTES} bytes`);
		raw = readFileSync(abs, "utf8");
	} catch (e) {
		const code = (e as NodeJS.ErrnoException).code;
		throw new Error(`${where}: ${code === "ENOENT" ? "no such file" : (e as Error).message}`);
	}
	let value: unknown;
	try {
		value = JSON.parse(raw);
	} catch (e) {
		throw new Error(`${where}: not JSON (${(e as Error).message})`);
	}
	return parseOperatorAnswers(value, where);
}

/** The task fields the script's entries name that are not among `fields`: such an entry would never answer. */
export const unknownFields = (script: OperatorAnswers, fields: readonly string[]) => [
	...new Set(script.answers.flatMap((r) => Object.keys(r.task ?? {})).filter((k) => !fields.includes(k))),
];

/** What the script answers to `question` in an episode of `task`, else undefined. */
export function scriptedAnswer(
	script: OperatorAnswers,
	question: string,
	task: Readonly<Record<string, unknown>>,
): Scripted | undefined {
	const asked = oneLine(question);
	const here = (r: AnswerRule) =>
		Object.entries(r.task ?? {}).every(([k, v]) => Object.hasOwn(task, k) && String(task[k]) === v);
	const find = (match: (r: AnswerRule) => boolean) => script.answers.findIndex((r) => match(r) && here(r));
	let i = find((r) => r.question === asked);
	if (i < 0) i = find((r) => r.pattern !== undefined && new RegExp(r.pattern, "iu").test(asked));
	if (i >= 0) return { answer: script.answers[i].answer, rule: i };
	return script.default === undefined ? undefined : { answer: script.default, rule: "default" };
}
