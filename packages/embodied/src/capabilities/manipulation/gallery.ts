// The live route and the portable review file use the same tasks and permission matrix.
import { existsSync, readFileSync } from "node:fs";
import { join } from "node:path";
import { base, panels, previews } from "./originals.ts";
import { practicePanels, practiceReady, practiceTasks } from "./robopanda.ts";
import type { Profile } from "./session.ts";

type Guide = {
	title: string;
	family: string;
	input: string;
	observation: string;
	action: string;
	license: string;
	layout: string;
	how: string;
	file: string;
	preview: string;
	rebuilt: boolean;
};
const guides: Record<string, Guide> = JSON.parse(readFileSync(join(base, "gallery.json"), "utf8"));
export const goals: Record<string, string> = JSON.parse(readFileSync(join(base, "goals.json"), "utf8"));
export const families = [
	{ id: "jog", name: "末端微调", reuse: "把按键、点按或动作队列换算成末端位移和夹爪指令。" },
	{ id: "goal", name: "三维航点", reuse: "用手柄或点云指定目标位姿，由当前机械臂的控制器执行。" },
	{ id: "pixel", name: "画面选点", reuse: "用同一帧的相机标定和深度，把像素轨迹换成空间路径。" },
	{ id: "skill", name: "参数化技能", reuse: "把目标和参数交给同一组接近、抓取、抬升等动作。" },
	{
		id: "joint",
		name: "滑杆控制",
		reuse: "支持关节目标的任务用弧度控制。仅支持末端的任务可用 XYZ 滑杆，单位为毫米。",
	},
];

function entryFor(panel: (typeof panels)[number]) {
	const id = panel.id;
	const guide = guides[id];
	if (!guide) throw new Error(`Missing guide ${id}`);
	const repo = `https://github.com/${panel.repo}`;
	const fileBase = `${repo}/blob/${panel.commit}/`;
	return {
		...panel,
		...guide,
		repo,
		ui: fileBase + guide.file,
		terms: `${fileBase + (id === "moss" ? "live/" : "")}LICENSE`,
	};
}
export const entries = panels.map(entryFor);
const practiceEntries = practicePanels.map(entryFor);

// One discoverable recipe per surface. The trace determines the actual task,
// panels and seed so the gallery and manual console cannot drift apart.
export const examples = Object.entries({
	transfer: "ACT · 双臂交接方块",
	lift: "robosuite · 提起方块",
	"hil-pick": "gym-hil · Panda 抓取",
	sawyer: "MetaWorld · Sawyer 搬运",
	one: "OGBench · 单方块就位",
	two: "OGBench · 双方块就位",
	"panda-goal": "Panda · MOSS 三步抓放",
	"urai-pass": "URAI · 两点抓放",
	stack: "五套界面 · 叠方块",
	robipick: "RobiButler · 选点与拾放",
	degrees: "YAM · 关节、夹爪与末端拖动",
	picked: "MOSS → Skydive Touch · 夹持与松开",
	dual: "GUMI → RoboARCade · 双臂与航点",
	queue: "UIverse · 双臂队列",
	twopads: "BiGym 2.0 → RoboClock · 双臂遥操作",
	sliders: "YAM → InSpatio → Strands · 关节控制",
	boxes: "TidyBot · 移动红色方块",
}).map(([id, label]) => {
	const trace: { profile: { id: string }; seed: number; operations: { gui: string }[] } = JSON.parse(
		readFileSync(join(base, "examples", `${id}.json`), "utf8"),
	);
	const guis = [...new Set(trace.operations.map((op) => op.gui))];
	return { id, label, profile: trace.profile.id, seed: trace.seed, guis };
});

export function shell(name: "gallery" | "page" | "practice") {
	return readFileSync(join(base, `${name}.html`), "utf8")
		.replace("<!--RAL_MATRIX-->", () => readFileSync(join(base, "matrix.html"), "utf8"))
		.replace("<!--RAL_PICKER-->", () => readFileSync(join(base, "picker.html"), "utf8"))
		.replace("<!--RAL_BRIEF-->", () => readFileSync(join(base, "brief.html"), "utf8"));
}

type ProfileView = Profile & { installed: boolean; panels: string[] };
export function reviewData<P extends ProfileView>(data: { profiles: P[]; mode: string }) {
	const includePractice = data.mode === "manual" && practiceReady();
	const tasks = includePractice ? practiceTasks.map((p) => ({ ...p, installed: true })) : [];
	return {
		profiles: [...data.profiles, ...tasks],
		methods: includePractice ? [...entries, ...practiceEntries] : entries,
	};
}

export function gallery(data: { profiles: ProfileView[]; mode: string; seed?: number }, portable = false) {
	const { profiles, methods } = reviewData(data);
	const items = methods.map((item) => {
		const path = join(base, "previews", `${item.id}.webp`);
		if (portable && !existsSync(path)) throw new Error(`Missing preview ${item.id}`);
		const image = existsSync(path) ? `data:image/webp;base64,${readFileSync(path).toString("base64")}` : "";
		const scenes = profiles
			.filter(
				(p) => p.installed && p.panels.includes(item.id) && existsSync(join(previews, p.id, `${item.id}.webp`)),
			)
			.map((p) => p.id);
		return { ...item, image, scenes };
	});
	const payload = JSON.stringify({
		profiles,
		examples: data.mode === "attached" ? [] : examples,
		mode: data.mode,
		seed: data.seed,
		families,
		items,
	}).replaceAll("<", "\\u003c");
	return shell("gallery").replace("/*RAL_DATA*/", () => payload);
}
