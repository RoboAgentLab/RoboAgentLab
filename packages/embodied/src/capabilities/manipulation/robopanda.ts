// The upstream robo-panda practice simulator runs in WebAssembly. It has its own
// tasks, clock and scoring. It cannot take over a Gym Bridge or pi session.
import { readFileSync } from "node:fs";
import { layoutPin, source } from "./originals.ts";

const pin = layoutPin("robopanda");
export const practicePanels = [
	{ id: "rp-xyz", name: "Panda XYZ", control: "XYZ 点动", work: "robo-panda", ...pin },
	{ id: "rp-drag", name: "Panda Drag", control: "拖动与升降", work: "robo-panda", ...pin },
];

// Native task IDs and display names from src/catalog.js at the same revision
// as sim.html. The live scene supplies the instructions, including its order.
const names: Record<string, string> = {
	stack: "三色堆叠",
	swap: "交换方块",
	cover: "遮挡记忆",
	tubes: "试管入架",
	"push-t": "推 T 对位",
	sweep: "清扫积木",
	align: "积木排队",
	sort: "双色分类",
	pack: "装箱收纳",
	press: "按序确认",
	"obj-soup": "浓汤罐入篮",
	"obj-cheese": "奶酪盒入篮",
	"obj-dressing": "沙拉酱入篮",
	"obj-bbq": "烧烤酱入篮",
	"obj-ketchup": "番茄酱入篮",
	"obj-tomato": "番茄罐入篮",
	"obj-butter": "黄油盒入篮",
	"obj-milk": "牛奶盒入篮",
	"obj-pudding": "布丁杯入篮",
	"obj-juice": "橙汁盒入篮",
	"space-center": "桌心取碗",
	"space-beside": "盘边取碗",
	"space-between": "中间取碗",
	"space-cookie": "饼干盒旁取碗",
	"bowl-plate": "黑碗上盘",
	"bowl-stove": "黑碗上灶",
	"plate-push": "推盘到灶前",
	"cheese-bowl": "奶酪入碗",
	"pair-soup-tomato": "浓汤罐与番茄罐",
	"pair-cheese-butter": "奶酪盒与黄油盒",
	"pair-soup-cheese": "浓汤罐与奶酪盒",
	cups: "双杯配盘",
	lift: "单块提起",
	"stack-two": "双块堆叠",
	"dual-lift": "双臂端盘",
	bins: "双格分拣",
	gate: "窄门推送",
	detour: "绕障推送",
	turn: "横竖转位",
	bridge: "双墩架桥",
	unlock: "按键后上台",
	relay: "两站接力",
	breakfast: "早餐备餐",
	condiments: "调料归位",
	"place-setting": "摆好餐具",
	"tea-clear": "收拾茶杯",
	"shape-sort": "按形状分拣",
	shelf: "罐头陈列",
};

export const practiceTasks = Object.entries(names).map(([task, label]) => ({
	id: `rp-${task}`,
	task,
	label,
	driver: "robopanda",
	work: "robo-panda",
	slug: "robo-panda",
	robot: "2 × Franka Panda",
	panels: practicePanels.map((p) => p.id),
	comparison: undefined,
}));

export function practiceReady() {
	try {
		simulator();
		return true;
	} catch {
		return false;
	}
}

// Verify the asset before use. An unavailable optional package must never
// prevent the other local backends from starting.
let verified: string | undefined;
function simulator() {
	verified ??= source("robopanda", "sim.html");
	return verified;
}

export function practiceRoute(params: URLSearchParams) {
	const task = practiceTasks.find((p) => p.id === params.get("profile"));
	const panel = practicePanels.find((p) => p.id === params.get("gui"));
	if (!task || !panel) throw new Error("未知的 robo-panda 任务或控制面板");
	return { task, panel };
}

export function practicePage(template: string, params: URLSearchParams) {
	const { task, panel } = practiceRoute(params);
	const query = new URLSearchParams({
		lang: "zh",
		practice: "1",
		task: task.task,
		start: "1",
		panel: panel.id === "rp-xyz" ? "xyz" : "drag",
	});
	const data = { task, panel, src: `/practice/sim.html?${query}`, tasks: practiceTasks, panels: practicePanels };
	return template.replace("/*RAL_PRACTICE*/", () => JSON.stringify(data).replaceAll("<", "\\u003c"));
}

export function practiceFrame(params: URLSearchParams) {
	const id = params.get("task");
	if (
		!practiceTasks.some((p) => p.task === id) ||
		!["drag", "xyz"].includes(params.get("panel") ?? "") ||
		params.get("practice") !== "1" ||
		params.get("start") !== "1" ||
		params.get("lang") !== "zh" ||
		params.size !== 5
	)
		throw new Error("选择有效的 robo-panda 练习任务");
	// Only observe the native UI. Never inject targets, actions or scores.
	return simulator().replace(
		/<\/body>\s*<\/html>\s*$/i,
		() => `${readFileSync(new URL("./practice-observer.html", import.meta.url), "utf8")}</body></html>`,
	);
}
