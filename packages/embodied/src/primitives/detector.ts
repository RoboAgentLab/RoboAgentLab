/**
 * What finds the objects the planner names (`obs/detector`), beside SAM 3's own `detect` (./detections.ts):
 *
 *   pi -e packages/embodied/src/robots/libero --detector grounding-dino+sam3 --serve-models detector,sam3
 *
 * `--detector` is
 * - `sam3` (the default)     nothing beyond `--detections`' `detect`;
 * - `sam3-prompts`           `segment_at`: a SAM 3 mask from labelled points, a box, or a text mask corrected by points;
 * - `grounding-dino`, `owlv2`  `detect_objects`: boxes for several phrases in one call, from the server at
 *                            services.detector (services' components/detector_server.py);
 * - `aux-model`              `detect_objects` with the boxes a vision-language model gives (--aux-model, else the
 *                            session's), asked in the box convention of MotorMind's locate (../modes/motormind/locate.ts);
 * - one of the last three with `+sam3`: each box is cut into a mask by SAM 3's box prompt, and `segment_at` is there too.
 *
 * The env server does the work on its current observation (services utils/perception.py: `env.detect_objects`,
 * `env.segment_at`), so the ids are of one kind with detect's: they die with the observation, and one with a mask serves
 * select_detection, reject_detection and plan_grasp. An env server that finds with another provider than the flag
 * names, or whose detector or SAM 3 does not answer, stops the start: a run never falls back to another detector.
 *
 * Records: `detector` in the result {provider, model, thresholds, masks: the SAM 3 checkpoint, calls, errors};
 * `context_version.detector_digest`, the same without the counts, which the evaluation report compares; for `aux-model`
 * a `robot_detector_model` entry per question. Without the flag none of this exists.
 */

import { createHash } from "node:crypto";
import type { ExtensionAPI, ExtensionContext } from "@earendil-works/pi-coding-agent";
import { type TSchema, Type } from "typebox";
import { auxModel, requireService } from "../infra/config.ts";
import type { ModelService } from "../infra/model-services.ts";
import { encodePng } from "../infra/png.ts";
import { NdArray } from "../infra/rpc.ts";
import { toPixels } from "../modes/motormind/geometry.ts";
import { parseLocateReply } from "../modes/motormind/locate.ts";
import { askVlm, parseJson, VLM_COST_EVENT, type VlmPrompt } from "../modes/units/vlm.ts";
import { type Json, message, rgbOf, toolResult } from "../robot.ts";
import { StringEnum } from "../string-enum.ts";
import type { DetectionRig } from "./detections.ts";

export const DETECT_OBJECTS = "detect_objects";
export const SEGMENT_AT = "segment_at";
export const DETECTOR_MODEL_ENTRY = "robot_detector_model";
/** The providers behind services.detector. */
export const SERVED = ["grounding-dino", "owlv2"] as const;
const BOXES = [...SERVED, "aux-model"] as const;
export const DETECTORS = ["sam3", "sam3-prompts", ...BOXES, ...BOXES.map((p) => `${p}+sam3`)];
export const MAX_PHRASES = 32;
export const MAX_POINTS = 32;
/** Seconds the auxiliary model may take over one frame. */
export const ASK_TIMEOUT_S = 90;

export type DetectorChoice = {
	/** What finds the boxes; undefined for `sam3-prompts`. */
	boxes?: (typeof BOXES)[number];
	/** SAM 3 is there: it cuts the boxes into masks, and segment_at is offered. */
	sam3: boolean;
};

const flagOf = (pi: ExtensionAPI) => String(pi.getFlag("detector") ?? "").trim() || "sam3";

/** What `--detector` asks for; undefined for its default. An unknown value throws. */
export function detectorChoice(pi: ExtensionAPI): DetectorChoice | undefined {
	const v = flagOf(pi);
	if (v === "sam3") return undefined;
	if (!DETECTORS.includes(v)) throw new Error(`--detector ${v}: one of ${DETECTORS.join(", ")}`);
	if (v === "sam3-prompts") return { sam3: true };
	const [boxes, masks] = v.split("+");
	return { boxes: boxes as DetectorChoice["boxes"], sam3: masks === "sam3" };
}

/** Whether the run finds with the server at services.detector. */
export const servedDetector = (pi: ExtensionAPI): string | undefined => {
	const v = flagOf(pi).split("+")[0];
	return (SERVED as readonly string[]).includes(v) ? v : undefined;
};

export function registerDetectorFlag(pi: ExtensionAPI) {
	pi.registerFlag("detector", {
		type: "string",
		default: "sam3",
		description: `What finds the objects the planner names: sam3 (--detections' detect); sam3-prompts (${SEGMENT_AT}: SAM 3 from points, a box, or text corrected by points); grounding-dino, owlv2 (services.detector) or aux-model (--aux-model): ${DETECT_OBJECTS}, boxes for several phrases; with +sam3 each box is cut into a mask`,
	});
}

/** The env server arguments for `--detector`; SAM 3's address only when the robot has not passed it (`sam3` false). */
export function detectorArgs(pi: ExtensionAPI, o: { sam3: boolean }): string[] {
	const choice = detectorChoice(pi);
	if (!choice) return [];
	const need = (key: "sam3" | "detector") => {
		const s = requireService(pi, key, `--detector ${flagOf(pi)}`);
		if ("error" in s) throw new Error(s.error);
		return s.url;
	};
	const sam3 = choice.sam3 ? need("sam3") : "";
	return [
		...(sam3 && o.sam3 ? ["--sam3", sam3] : []),
		"--detector",
		choice.boxes === undefined ? "sam3" : choice.boxes === "aux-model" ? "given" : need("detector"),
	];
}

/** What the env server says of its detector (`capabilities.perception.detector`). */
export type DetectorCaps = {
	provider?: string;
	model?: string;
	box_threshold?: number;
	text_threshold?: number | null;
	nms_iou?: number;
	error?: string;
	sam3_model?: string;
	sam3_error?: string;
};

type Mounted = { rig?: DetectionRig; caps?: DetectorCaps };
/** The robot's rig and what its env server started with, between the robot's module and the base's. */
const MOUNTED = new WeakMap<ExtensionAPI, Mounted>();
const mounted = (pi: ExtensionAPI): Mounted => {
	let m = MOUNTED.get(pi);
	if (!m) {
		m = {};
		MOUNTED.set(pi, m);
	}
	return m;
};
export const mountDetector = (pi: ExtensionAPI, rig: DetectionRig) => {
	mounted(pi).rig = rig;
};
/** That rig, for what else works on the same frames (./spatial.ts). */
export const mountedRig = (pi: ExtensionAPI) => mounted(pi).rig;

/**
 * The env server's detector is the one the flag names, and it answers; else this throws and the robot does not start.
 * Returns whether its ids carry masks, so that select_detection and reject_detection have something to choose.
 */
export function checkDetector(pi: ExtensionAPI, caps: DetectorCaps | undefined): boolean {
	const choice = detectorChoice(pi);
	mounted(pi).caps = undefined;
	if (!choice) {
		if (caps)
			throw new Error(
				`the env server runs --detector (${caps.provider ?? "not answering"}), which this run does not ask for`,
			);
		return false;
	}
	const flag = `--detector ${flagOf(pi)}`;
	if (!caps) throw new Error(`${flag}: the env server was started without --detector`);
	if (caps.error) throw new Error(`${flag}: the detector server does not answer (${caps.error})`);
	const wanted = choice.boxes === undefined ? "sam3" : choice.boxes === "aux-model" ? "given" : choice.boxes;
	if (caps.provider !== wanted)
		throw new Error(`${flag}: the env server's detector is ${caps.provider}, not ${wanted}`);
	if (choice.sam3 && !caps.sam3_model)
		throw new Error(
			`${flag}: SAM 3 does not answer (${caps.sam3_error ?? "the env server was started without --sam3"})`,
		);
	mounted(pi).caps = caps;
	return choice.sam3;
}

/** The detector's server; the run's provider is its argument, DETECTOR_MODEL (a folder or a Hub id) and DETECTOR_DEVICE its model and place. */
export const DETECTOR = (pi: ExtensionAPI): ModelService => ({
	name: "detector",
	service: "detector",
	module: "pi_embodied_services.components.detector_server",
	pythonEnv: "PI_EMBODIED_DETECTOR_PYTHON",
	inAll: () => servedDetector(pi) !== undefined,
	args: () => [
		...["--provider", servedDetector(pi) ?? SERVED[0]],
		...(process.env.DETECTOR_MODEL ? ["--model", process.env.DETECTOR_MODEL] : []),
		...(process.env.DETECTOR_DEVICE ? ["--device", process.env.DETECTOR_DEVICE] : []),
	],
});

const same = (s: string) =>
	s
		.toLowerCase()
		.replace(/[\s.]+/g, " ")
		.trim();

/** The question to a vision-language model, in the box convention MotorMind's locate asks for. */
export function boxPrompt(phrases: string[], width: number, height: number, all: boolean): VlmPrompt {
	return {
		system: "You say where the named things are in one picture, as a single JSON object. You never describe motion.",
		content: [
			{
				type: "text",
				text: [
					`This picture is ${width} x ${height} pixels.`,
					"",
					`Find: ${phrases.map((p) => JSON.stringify(p)).join(", ")}`,
					"",
					`Give ${all ? "every instance you can see of each" : "the one best match of each"} a box. "label" is the name exactly as it is written above. Boxes are "bbox_2d": [x0, y0, x1, y1] in normalised coordinates from 0 to 1000, origin at the top-left corner, independent of the pixel size. A box covers the whole thing and nothing else.`,
					"Leave out a name you do not see: a wrong object is worse than none.",
					"",
					'Return only this JSON: {"objects": [{"label": "...", "bbox_2d": [x0, y0, x1, y1]}, ...]}',
				].join("\n"),
			},
		],
	};
}

/**
 * The boxes of a model's reply, in pixels: MotorMind's lenient reading of it, each label one of the phrases asked
 * for. `other` counts the boxes with another label, or without an area.
 */
export function modelBoxes(
	reply: string,
	phrases: string[],
	width: number,
	height: number,
	all: boolean,
): { boxes: { box: number[]; phrase: string }[]; other: number } {
	const json = parseJson(reply);
	if (json === undefined || !Array.isArray((json as Json).objects)) throw new Error("the model gave no boxes as JSON");
	const listed = ((json as Json).objects as unknown[]).length;
	const boxes: { box: number[]; phrase: string }[] = [];
	const done = new Set<string>();
	let extra = 0;
	for (const o of parseLocateReply(json).inventory) {
		const phrase = phrases.find((p) => same(p) === same(o.label));
		const box = toPixels(o.box, { width, height } as Parameters<typeof toPixels>[1]);
		if (phrase === undefined || !(box[0] < box[2] && box[1] < box[3])) continue;
		if (!all && done.has(phrase)) {
			extra++;
			continue;
		}
		done.add(phrase);
		boxes.push({ box, phrase });
	}
	return { boxes, other: listed - boxes.length - extra };
}

export type DetectorTool = {
	name: string;
	description: string;
	parameters: TSchema;
	run: (p: Json, signal: AbortSignal | undefined, ctx: ExtensionContext) => Promise<Json>;
};

/** The schemas of the two tools for a robot's cameras. */
export function detectorSchemas(rig: Pick<DetectionRig, "cameras">, o: { boxes?: string; masks: boolean }) {
	const camera = Type.Optional(
		rig.cameras.length
			? StringEnum(rig.cameras as unknown as [string, ...string[]], { description: `Default ${rig.cameras[0]}` })
			: Type.String({ description: "Camera name (default: the main camera)" }),
	);
	const least: Record<string, TSchema> =
		o.boxes === "aux-model"
			? {}
			: {
					min_score: Type.Optional(
						Type.Number({
							minimum: 0,
							maximum: 1,
							description: "Least score of a box (default: the detector's own)",
						}),
					),
				};
	return {
		[DETECT_OBJECTS]: {
			description: `Find the things you name on a camera's current image: a box for each, with a short id (d3), ${
				o.masks
					? "and a mask cut out of the box, drawn on the returned overlay"
					: "outlined on the returned overlay"
			} in rank order (red, blue, green, yellow, ...). Give one phrase per kind of thing, short and visual ('red mug', 'drawer handle'); several in one call are told apart by \`phrase\`. all=true returns every instance instead of the best of each phrase. Check the overlay: a detector can box the wrong thing.${
				o.masks
					? ""
					: " There is no mask: centroid_pixel is the box's centre, and depth_m the median depth around it, which may be what lies behind a thin or hollow thing."
			} Ids die with the observation: detect again after any motion.`,
			parameters: Type.Object({
				phrases: Type.Array(Type.String(), { minItems: 1, maxItems: MAX_PHRASES, description: "What to find" }),
				camera,
				...least,
				all: Type.Optional(Type.Boolean({ description: "Every instance, not only the best (default false)" })),
			}),
		},
		[SEGMENT_AT]: {
			description:
				"One SAM 3 mask on a camera's current image from where you point, with a short id (d3) drawn on the returned overlay: points [row, col] with labels (1 on the object, 0 off it: put a 0 on what the mask should leave out), a box [x0, y0, x1, y1] in pixels, or both. With `prompt` (text) and points, the best mask of the text is corrected by the points. Ids die with the observation: segment again after any motion.",
			parameters: Type.Object({
				points: Type.Optional(
					Type.Array(Type.Array(Type.Integer(), { minItems: 2, maxItems: 2 }), {
						minItems: 1,
						maxItems: MAX_POINTS,
					}),
				),
				labels: Type.Optional(
					Type.Array(Type.Integer({ minimum: 0, maximum: 1 }), {
						maxItems: MAX_POINTS,
						description: "One per point (default: all 1)",
					}),
				),
				box: Type.Optional(Type.Array(Type.Number(), { minItems: 4, maxItems: 4 })),
				prompt: Type.Optional(Type.String({ description: "Text whose mask the points correct" })),
				camera,
				min_score: Type.Optional(Type.Number({ minimum: 0, maximum: 1, description: "Default 0.2" })),
			}),
		},
	};
}

export function detector(
	pi: ExtensionAPI,
	o: {
		/** Run while holding the robot. */
		exclusive: <T>(signal: AbortSignal | undefined, run: () => Promise<T>) => Promise<T>;
		/** The shape a detection reaches the planner in, and the ids that expired (./detections.ts `detectionReport`). */
		report: (rig: DetectionRig) => {
			plain: (camera: string, d: Json) => Promise<Json>;
			expired: (tool: string, res: Json) => void;
		};
	},
) {
	const choice = () => detectorChoice(pi);
	const on = () => flagOf(pi) !== "sam3";
	let registered = "";
	let calls: Record<string, number> = {};
	let errors = 0;

	async function askModel(
		rgb: NdArray,
		phrases: string[],
		all: boolean,
		signal: AbortSignal | undefined,
		ctx: ExtensionContext,
	) {
		const img = rgbOf(rgb);
		const started = Date.now();
		const entry = { phrases, all };
		try {
			const r = await askVlm(
				ctx,
				auxModel(pi, "vdm"),
				pi.getThinkingLevel(),
				boxPrompt(phrases, img.width, img.height, all),
				[
					{
						type: "image",
						data: encodePng(img.rgb, img.width, img.height).toString("base64"),
						mimeType: "image/png",
					},
				],
				signal ?? ctx.signal,
				{ deadlineMs: ASK_TIMEOUT_S * 1000 },
			);
			pi.events.emit(VLM_COST_EVENT, r.cost);
			pi.appendEntry(DETECTOR_MODEL_ENTRY, { ...entry, model: r.model, reply: r.text, ms: Date.now() - started });
			return modelBoxes(r.text, phrases, img.width, img.height, all);
		} catch (err) {
			if ((signal ?? ctx.signal)?.aborted) throw err;
			pi.appendEntry(DETECTOR_MODEL_ENTRY, { ...entry, error: message(err), ms: Date.now() - started });
			throw err;
		}
	}

	function defs(rig: DetectionRig, c: DetectorChoice): DetectorTool[] {
		const schemas = detectorSchemas(rig, { boxes: c.boxes, masks: c.sam3 });
		const { plain, expired } = o.report(rig);
		const cameraOf = (p: Json) =>
			String(p.camera ?? (rig.cameras.length ? rig.cameras[0] : (rig.defaultCamera?.() ?? "")));
		const answer = async (tool: string, camera: string, res: Json, more: Json = {}) => {
			expired(tool, res);
			const counts = {
				...(res.left_out ? { left_out: res.left_out } : {}),
				...(res.unsegmented ? { unsegmented: res.unsegmented } : {}),
				...more,
			};
			if (!res.found) return { found: false, camera, error: res.reason ?? "nothing found", ...counts };
			const detections = await Promise.all(
				((res.detections ?? []) as Json[]).map(async (d) => ({
					...(d.phrase !== undefined ? { phrase: d.phrase } : {}),
					...(d.text ? { matched: d.text } : {}),
					...(await plain(camera, d)),
					...(d.region === "box" ? { region: "box" } : {}),
				})),
			);
			const out: Json = { found: true, camera, observation: res.observation, ids: res.ids, ...counts, detections };
			if (res.overlay instanceof NdArray) {
				const img = rgbOf(res.overlay);
				out._pngs = [encodePng(img.rgb, img.width, img.height)];
			}
			return out;
		};
		const find: DetectorTool = {
			name: DETECT_OBJECTS,
			...schemas[DETECT_OBJECTS],
			run: async (p, signal, ctx) => {
				const camera = cameraOf(p);
				const phrases = [
					...new Map((p.phrases as unknown[]).map((x) => [same(String(x)), String(x).trim()])).values(),
				];
				if (phrases.some((x) => !same(x))) throw new Error("each phrase must be non-empty");
				const all = p.all === true;
				const shared = { camera, all, masks: c.sam3 };
				if (c.boxes !== "aux-model") {
					const least = p.min_score === undefined ? {} : { min_score: p.min_score };
					const res = await o.exclusive(signal, () =>
						rig.call("env.detect_objects", { ...shared, phrases, ...least }, 600_000),
					);
					return answer(DETECT_OBJECTS, camera, res);
				}
				const frame = await o.exclusive(signal, () => rig.call("env.detector_frame", { camera }, 60_000));
				expired(DETECT_OBJECTS, frame);
				if (!(frame.rgb instanceof NdArray)) throw new Error("the env server sent no frame");
				// The question is asked while others may act; boxes of an observation that has passed are refused there.
				const { boxes, other } = await askModel(frame.rgb, phrases, all, signal, ctx);
				const res = await o.exclusive(signal, () =>
					rig.call("env.detect_objects", { ...shared, boxes, observation: frame.observation }, 600_000),
				);
				return answer(DETECT_OBJECTS, camera, res, other ? { boxes_not_asked_for: other } : {});
			},
		};
		const at: DetectorTool = {
			name: SEGMENT_AT,
			...schemas[SEGMENT_AT],
			run: async (p, signal) => {
				const camera = cameraOf(p);
				const { points, labels, box } = p;
				const prompt = String(p.prompt ?? "").trim();
				const res = await o.exclusive(signal, () =>
					rig.call(
						"env.segment_at",
						{
							camera,
							...(points ? { points } : {}),
							...(labels ? { labels } : {}),
							...(box ? { box } : {}),
							...(prompt ? { prompt } : {}),
							min_score: p.min_score ?? 0.2,
						},
						180_000,
					),
				);
				return answer(SEGMENT_AT, camera, res);
			},
		};
		return [...(c.boxes ? [find] : []), ...(c.sam3 ? [at] : [])];
	}

	function describe(): Json | undefined {
		const c = on() ? choice() : undefined;
		const caps = mounted(pi).caps;
		if (!c || !caps) return undefined;
		const served = c.boxes && c.boxes !== "aux-model";
		return {
			provider: c.boxes ?? "sam3-prompts",
			// The model the auxiliary role names; empty: the session's own, which planner_models has.
			model: served ? (caps.model ?? null) : c.boxes ? auxModel(pi, "vdm") || "session" : null,
			...(served
				? {
						box_threshold: caps.box_threshold ?? null,
						text_threshold: caps.text_threshold ?? null,
						nms_iou: caps.nms_iou ?? null,
					}
				: {}),
			masks: c.sam3 ? (caps.sam3_model ?? null) : null,
		};
	}

	pi.on("session_start", () => {
		calls = {};
		errors = 0;
	});

	return {
		on,
		/** Why the robot must not start with this --detector, else undefined. */
		configError(): string | undefined {
			let c: DetectorChoice | undefined;
			try {
				c = choice();
			} catch (err) {
				return message(err);
			}
			if (!c) return undefined;
			if (!mounted(pi).rig) return "--detector: this robot has no detection tools for it to serve";
			const pure = (flag: string) => [true, "true", "pure"].includes(pi.getFlag(flag) as string);
			const mode = ["mm", "units", "code"].find(pure);
			return mode
				? `--detector cannot run in pure --${mode} mode (its tools are not mounted there)${mode === "mm" ? "" : `; use --${mode}=both`} or drop it`
				: undefined;
		},
		/** The tools to activate (none by default); registered at the first start that asks for them. */
		tools(): string[] {
			const c = on() ? choice() : undefined;
			const rig = mounted(pi).rig;
			if (!c || !rig || !mounted(pi).caps) return [];
			const list = defs(rig, c);
			const key = JSON.stringify(list.map((d) => [d.name, d.description, d.parameters]));
			if (registered !== key) {
				registered = key;
				for (const d of list)
					pi.registerTool({
						name: d.name,
						label: d.name,
						description: d.description,
						parameters: d.parameters,
						executionMode: "sequential",
						async execute(_id, p, signal, _onUpdate, ctx) {
							calls[d.name] = (calls[d.name] ?? 0) + 1;
							try {
								const { _pngs, ...rest } = await d.run(p as Json, signal, ctx);
								return toolResult(rest, (_pngs as Buffer[] | undefined) ?? []);
							} catch (err) {
								if ((signal ?? ctx.signal)?.aborted) throw err;
								errors++;
								return toolResult({ error: message(err) });
							}
						},
					});
			}
			return list.map((d) => d.name);
		},
		/** The modules the run's provider stands for (../infra/modules/run.ts). */
		modules(): string[] {
			const c = on() && mounted(pi).caps ? choice() : undefined;
			return c ? [...(c.boxes ? [`obs/detector:${c.boxes}`] : []), ...(c.sam3 ? ["obs/segmenter:sam3"] : [])] : [];
		},
		/** `context_version.detector_digest`; undefined without the flag. */
		digest(): string | undefined {
			const d = describe();
			return d && createHash("sha256").update(JSON.stringify(d)).digest("hex");
		},
		/** The result's `detector`; none without the flag. */
		result(): Json {
			const d = describe();
			return d ? { detector: { ...d, calls: { ...calls }, errors } } : {};
		},
	};
}
