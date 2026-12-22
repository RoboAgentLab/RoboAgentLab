/** Wire format shared by the tool and manual primitive frontends. */
import { Type } from "typebox";
import { StringEnum } from "../../string-enum.ts";

const tokens = Type.Union([Type.String(), Type.Array(Type.String(), { maxItems: 64 })]);
const vec = (n: number, desc: string) => Type.Array(Type.Number(), { minItems: n, maxItems: n, description: desc });
export const command = Type.Object(
	{
		type: StringEnum(["gumi", "jog", "joints", "grip", "waypoint", "pixel", "line", "skill", "view", "end"] as const),
		arm: Type.Optional(StringEnum(["arm", "left", "right"] as const)),
		command: Type.Optional(Type.String({ description: "GUMI keys. Use L:w R:k on a dual arm." })),
		left: Type.Optional(tokens),
		right: Type.Optional(tokens),
		unit: Type.Optional(Type.String()),
		units: Type.Optional(tokens),
		mm: Type.Optional(Type.Union([Type.Number(), vec(3, "Cartesian delta (mm)")])),
		degrees: Type.Optional(Type.Number()),
		deg: Type.Optional(vec(3, "Delta rotation (degrees)")),
		xyz: Type.Optional(vec(3, "World position (m)")),
		settle: Type.Optional(
			Type.Boolean({
				description:
					"Approach a position waypoint in bounded native steps, without a rotation delta. Inspect the measured final position.",
			}),
		),
		radians: Type.Optional(Type.Array(Type.Number(), { minItems: 1, maxItems: 8 })),
		opening: Type.Optional(Type.Number({ minimum: 0, maximum: 1, description: "0 closed, 1 open" })),
		uv: Type.Optional(vec(2, "Normalized image coordinates, from the top left")),
		start: Type.Optional(vec(2, "Start pixel (u,v)")),
		end: Type.Optional(vec(2, "End pixel (u,v)")),
		lift: Type.Optional(Type.Number()),
		name: Type.Optional(Type.String()),
		object: Type.Optional(Type.String()),
		yaw: Type.Optional(Type.Number()),
		pitch: Type.Optional(Type.Number()),
		distance: Type.Optional(Type.Number()),
	},
	{ additionalProperties: false },
);
