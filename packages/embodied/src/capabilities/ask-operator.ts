/**
 * The planner asks a person (--ask-operator): `ask_operator(question, options?)` puts one question to the operator and
 * waits for the answer. Every robot has it, a simulated one too, and it needs no --operator (whose verdicts and
 * resets it does not touch).
 *
 * The question goes the way of request_operator_verdict (./operator.ts `operatorChannel`): a `ctx.ui.select` dialog
 * with options, a `ctx.ui.input` one without, which the TUI shows and an RPC client answers as an
 * `extension_ui_request`; a dismissed dialog is still answered with /operator <id> <answer>, where the operator may
 * also say something that is not among the options. An abort (the time budget's included) ends the wait. One request
 * is open at a time. Without a UI there is nobody to ask: the call returns an error at once.
 *
 * `--operator-answers <file>` (../infra/operator-answers.ts) puts a script in the person's place, for a benchmark with
 * a simulated person: it answers every question, with a UI or without, and the person is never asked. The planner sees
 * the same tool and the same form of answer either way. A question the script does not answer is an error to it.
 *
 * Records: an `operator_event` entry per question (kind `question`: the question, the options, the answer or the
 * error, the option's index, `source` person | script | none, the script's `rule`, `ms`); in the result
 * `operator_questions` {asked, answered, source} and `person_answered`; the module `loop/human`; the script's digest
 * as `context_version.operator_answers_digest`. The environment still judges the run: an answer is no verdict.
 */

import type { ExtensionAPI, ExtensionContext } from "@earendil-works/pi-coding-agent";
import { Type } from "typebox";
import {
	type OperatorAnswers,
	oneLine,
	readOperatorAnswers,
	scriptedAnswer,
	unknownFields,
} from "../infra/operator-answers.ts";
import { OPERATOR_ENTRY, type OperatorChannel } from "./operator.ts";

export const ASK_OPERATOR_TOOL = "ask_operator";
export const MAX_QUESTION = 1000;
export const MAX_OPTION = 200;
export const MAX_OPTIONS = 10;

export const ASK_OPERATOR_TOOL_SCHEMA = {
	name: ASK_OPERATOR_TOOL,
	description:
		"Ask the person who oversees the robot one question and wait for the answer. It moves nothing and takes a person's time: ask when the request or the scene leaves a choice that your own observations cannot settle (which of two objects is meant, where something goes), not for what you can look up or check yourself. With options, the person picks one or answers in their own words. The answer is what a person said, not a measurement and not a verdict on the task.",
	parameters: Type.Object({
		question: Type.String({
			description: "One self-contained question, e.g. 'There are two mugs. Which one do you mean?'",
		}),
		options: Type.Optional(
			Type.Array(Type.String(), {
				description: `The answers to choose from, 2 to ${MAX_OPTIONS}, each different, e.g. ["the red mug", "the blue mug"]`,
			}),
		),
	}),
};

export type AskOperatorOptions = {
	channel: OperatorChannel;
	/** Throws once the operator ended the run (./operator.ts `check`). */
	check: () => void;
	/** The robot's task fields, and this episode's values. */
	fields: readonly string[];
	task: () => Readonly<Record<string, unknown>>;
	step: () => number | undefined;
};

const message = (e: unknown) => (e instanceof Error ? e.message : String(e));

/** The index of the option an answer is (in any case, runs of white space as one), else null. */
export function optionIndex(answer: string, options: readonly string[]): number | null {
	const key = (s: string) => oneLine(s).toLowerCase();
	const i = options.findIndex((o) => key(o) === key(answer));
	return i < 0 ? null : i;
}

/** The question and the options as they are asked, or why they cannot be. */
function checkedQuestion(p: { question?: unknown; options?: unknown }) {
	const question = typeof p.question === "string" ? oneLine(p.question) : "";
	if (!question) return { error: "question must be non-empty" };
	if (question.length > MAX_QUESTION) return { error: `question is over ${MAX_QUESTION} characters` };
	if (p.options === undefined || p.options === null) return { question };
	const given = Array.isArray(p.options) ? p.options : [];
	const options = given.map((o) => (typeof o === "string" ? oneLine(o) : ""));
	if (options.length < 2 || options.length > MAX_OPTIONS)
		return { error: `options must be 2 to ${MAX_OPTIONS} answers; leave them out for an open question` };
	if (options.some((o) => !o || o.length > MAX_OPTION))
		return { error: `each option must be a text of at most ${MAX_OPTION} characters` };
	if (options.some((o, i) => optionIndex(o, options) !== i)) return { error: "the options must differ" };
	return { question, options };
}

export function askOperator(pi: ExtensionAPI, o: AskOperatorOptions) {
	pi.registerFlag("ask-operator", {
		type: "boolean",
		default: false,
		description: `Add ${ASK_OPERATOR_TOOL}: the planner asks the operator a question and waits for the answer (needs a UI, or --operator-answers)`,
	});
	pi.registerFlag("operator-answers", {
		type: "string",
		default: "",
		description: `A JSON file that answers ${ASK_OPERATOR_TOOL} in the operator's place, for a benchmark with a simulated person (needs --ask-operator)`,
	});
	const on = () => pi.getFlag("ask-operator") === true;
	const file = () => String(pi.getFlag("operator-answers") ?? "").trim();
	let script: OperatorAnswers | undefined;
	let asked = 0;
	let answered = 0;
	let registered = false;

	/** Why the robot must not start with these flags, else undefined; reads the script, which the session then keeps. */
	function configError(): string | undefined {
		script = undefined;
		if (!file()) return undefined;
		if (!on()) return "--operator-answers needs --ask-operator: without it nothing asks what the file answers";
		try {
			const read = readOperatorAnswers(file());
			const unknown = unknownFields(read, o.fields);
			if (unknown.length)
				return `--operator-answers ${file()}: no task field of this robot: ${unknown.join(", ")} (it has ${o.fields.join(", ")})`;
			script = read;
			return undefined;
		} catch (err) {
			return `--operator-answers: ${message(err)}`;
		}
	}

	type Answer = { answer: string; source: "person" | "script"; rule?: number | "default" };
	/** The answer, or why there is none. */
	async function get(
		question: string,
		options: string[] | undefined,
		ctx: ExtensionContext,
		signal?: AbortSignal,
	): Promise<Answer | { error: string }> {
		if (file()) {
			// The start's check read it; a host that never ran the check has no script, and asks no person either.
			const hit = script && scriptedAnswer(script, question, o.task());
			return hit
				? { ...hit, source: "script" }
				: { error: "the operator has no answer to this question; decide from the request and what you observe" };
		}
		if (!ctx.hasUI)
			return {
				error: "no operator is here to answer (the run has no UI); decide from the request and what you observe",
			};
		const answer = await o.channel.ask(
			ctx,
			{
				kind: "question",
				prompt: `The agent asks: ${question}`,
				hint: (id) => `Or reply${options ? " in your own words" : ""}: /operator ${id} <answer>`,
				dialog: (s) =>
					options
						? ctx.ui.select(`The agent asks: ${question}`, options, { signal: s })
						: ctx.ui.input(`The agent asks: ${question}`, "", { signal: s }),
			},
			signal,
		);
		return answer?.trim() ? { answer: answer.trim(), source: "person" } : { error: "the operator gave no answer" };
	}

	function register() {
		if (registered) return;
		registered = true;
		// Robots without --operator's flow have no /operator command yet.
		o.channel.mount();
		pi.registerTool({
			...ASK_OPERATOR_TOOL_SCHEMA,
			label: ASK_OPERATOR_TOOL,
			executionMode: "sequential",
			async execute(_id, p, signal, _onUpdate, ctx: ExtensionContext) {
				const reply = (r: Record<string, unknown>) => ({
					content: [{ type: "text" as const, text: JSON.stringify(r) }],
					details: r,
				});
				o.check();
				const q = checkedQuestion(p);
				if (q.error !== undefined) return reply({ error: q.error });
				const { question, options } = q;
				const started = Date.now();
				asked++;
				const record = (fields: Record<string, unknown>) =>
					pi.appendEntry(OPERATOR_ENTRY, {
						kind: "question",
						step: o.step() ?? null,
						timestamp: Date.now() / 1000,
						question,
						...(options ? { options } : {}),
						...fields,
						ms: Date.now() - started,
					});
				let got: Answer | { error: string };
				try {
					got = await get(question, options, ctx, signal ?? ctx.signal);
					o.check();
				} catch (err) {
					record({ source: "none", error: message(err) });
					throw err;
				}
				if ("error" in got) {
					record({ source: "none", error: got.error });
					return reply({ error: got.error });
				}
				answered++;
				const index = options ? { option_index: optionIndex(got.answer, options) } : {};
				record({
					source: got.source,
					...(got.rule === undefined ? {} : { rule: got.rule }),
					answer: got.answer,
					...index,
				});
				return reply({ answer: got.answer, ...index });
			},
		});
	}

	pi.on("session_start", () => {
		asked = answered = 0;
	});

	return {
		on,
		configError,
		/** The tool to activate (none without --ask-operator); registered at the first start that has it on. */
		tools(): string[] {
			if (!on()) return [];
			register();
			return [ASK_OPERATOR_TOOL];
		},
		/** The script's digest (`context_version.operator_answers_digest`); undefined without one. */
		digest: (): string | undefined => (on() ? script?.digest : undefined),
		/** The result's fields (none without --ask-operator). */
		result(): Record<string, unknown> {
			if (!on()) return {};
			const source = file() ? "script" : "person";
			return {
				operator_questions: { asked, answered, source },
				person_answered: source === "person" && answered > 0,
			};
		},
	};
}
