# Copyright 2026 The pi-embodied Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
#
# Ported from github.com/RLinf/RPent @b732f22 (Copyright 2026 The RPent Authors, Apache License, Version 2.0):
# robots/rl/toolkit.py (system_prompt, the action models and the tool texts), robots/rl/perception.py (the perception
# tools' texts), robots/rl/units.py (the centimetre interface and the schema pipeline), robots/rl/protocol/validation.py
# (the relations and the hints), rpent/tools/base.py (ToolResult.to_text) and the 128K evaluation protocol of
# robots/rl/eval. Modified by pi-embodied: RPent renders the four tool schemas with pydantic and pydantic-ai and checks
# arguments with python-jsonschema; neither is a dependency here, so the rendered schemas are written out below (the
# pipeline after them is RPent's code) and ``schema_errors`` checks the keywords those schemas use, in
# python-jsonschema's words.

"""What a RUA-R1 model reads on LIBERO: the system prompt, the four tool schemas in centimetres, and the checks."""

from __future__ import annotations

import json
import math
import re
from copy import deepcopy
from decimal import Decimal
from pathlib import Path
from typing import Any

#: The model-facing camera names, in RPent's order (the first is the default of segment and back_project).
CAMERAS = ("agentview", "wrist")
ENVIRONMENT = "libero"
MAX_TOOL_TEXT_BYTES = 60000

#: The 128K evaluation protocol (robots/rl/eval/README.md and eval/scripts/run_tier1_eval.py) and the rollout's
#: defaults (eval/rollout/rollout.py).
CONFIG: dict[str, Any] = {
    "max_turns": 100,
    "max_tokens": 8192,
    "context_window": 131072,
    "max_episode_steps": 25000,
    "temperature": 0.6,
    "top_p": 0.90,
    "top_k": 20,
    "thinking": True,
    "max_actions_per_call": 4,
    "max_parallel_read_calls": 1,
    "max_output_retries": 1,
    "include_jaw_mm": True,
    "compaction": {
        "strategy": "dynamic",
        "max_tokens": 115000,
        "keep_messages": 10,
        "keep_recent_images": 4,
        "keep_recent_thinking": 4,
        "preserve_opening_images": True,
    },
}

USER_MESSAGE = "The task and the measured initial state follow."

_REASONING_GUIDANCE = (
    "Keep thinking concise and act-then-observe. "
    "Never spend long derivations proving exact contact geometry or rotation matrices. "
    "Reason briefly about the next decision using observations, not hypothetical completed actions, "
    "and refine from measured feedback."
)
_PROMPTS = Path(__file__).parent / "prompts"


# ---- centimetres (robots/rl/units.py) -----------------------------------------------------------------------------

_LENGTH_FIELDS = frozenset({"xyz", "world_xyz", "tcp_xyz", "base_xyz", "vx", "vy"})
_LINEAR_BOUNDS = frozenset(
    {"minimum", "maximum", "exclusiveMinimum", "exclusiveMaximum", "multipleOf"}
)
_SCALE_FACTOR = Decimal(100)


def _scale(value: Any, to_model: bool) -> Any:
    if value is None:
        return None
    if isinstance(value, (list, tuple)):
        return [_scale(item, to_model) for item in value]
    if (
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not math.isfinite(value)
    ):
        raise ValueError("A linear quantity must contain finite numbers")
    decimal_value = Decimal(str(float(value)))
    scaled = (
        decimal_value * _SCALE_FACTOR if to_model else decimal_value / _SCALE_FACTOR
    )
    return 0.0 if scaled == 0 else float(scaled)


class Centimeters:
    """Translate model-facing centimetres and native metres."""

    def field(self, name: str, *, to_model: bool = True) -> str:
        old, new = ("_m", "_cm") if to_model else ("_cm", "_m")
        return name[: -len(old)] + new if name.endswith(old) else name

    def payload(self, value: Any, *, to_model: bool = True) -> Any:
        """Convert structured feedback or arguments."""
        if isinstance(value, list):
            return [self.payload(item, to_model=to_model) for item in value]
        if not isinstance(value, dict):
            return value
        result = {}
        for key, item in value.items():
            native_key = key if to_model else self.field(key, to_model=False)
            output_key = self.field(key, to_model=to_model)
            if native_key in _LENGTH_FIELDS or native_key.endswith("_m"):
                result[output_key] = _scale(item, to_model)
            elif key == "units" and isinstance(item, dict):
                result[key] = {
                    **item,
                    "position": "centimetres" if to_model else "metres",
                }
            else:
                result[output_key] = self.payload(item, to_model=to_model)
        return result

    def description(self, text: str, *, strip_examples: bool = True) -> str:
        text = re.sub(r"\b([a-zA-Z_][a-zA-Z_0-9]*)_m\b", r"\1_cm", text)
        if strip_examples:
            text = re.sub(r"\s*Example:.*", "", text, flags=re.S)
        text = re.sub(
            r"(?<![\w.])([+-]?(?:\d+\.?\d*|\.\d+))\s*(?:metres?|meters?|m)(?=/s|\b)",
            lambda match: f"{float(match[1]) * 100:g} cm",
            text,
        )
        text = re.sub(r"\b(metres?|meters?)\b", r"centi\1", text)
        return re.sub(r"\bm/s\b", "cm/s", text)

    def schema(self, schema: dict[str, Any]) -> dict[str, Any]:
        """Rename fields and scale numeric bounds at their actual property nodes."""

        def walk(node: Any, linear: bool = False) -> Any:
            if isinstance(node, list):
                return [walk(item, linear) for item in node]
            if not isinstance(node, dict):
                return node
            result = {}
            for key, value in node.items():
                if key == "properties":
                    result[key] = {
                        self.field(name): walk(
                            child, name in _LENGTH_FIELDS or name.endswith("_m")
                        )
                        for name, child in value.items()
                    }
                elif key == "required":
                    result[key] = [self.field(name) for name in value]
                elif key == "description":
                    result[key] = self.description(value)
                elif linear and key in _LINEAR_BOUNDS:
                    result[key] = _scale(value, True)
                else:
                    result[key] = walk(value, linear)
            return result

        return walk(schema)


CENTIMETERS = Centimeters()


# ---- the system prompt (robots/rl/toolkit.py, system_prompt) ------------------------------------------------------


def system_prompt(
    *,
    reasoning: bool = True,
    max_actions_per_call: int = 4,
    include_jaw_mm: bool = True,
) -> str:
    """RPent's system prompt of a LIBERO episode, in centimetres: the general rules, the orientation cheat sheet, the
    LIBERO section, the episode rules, then the batch limit (and what jaw_mm is)."""
    names = [
        "general.md",
        "orientation_cheatsheet.md",
        "libero_general.md",
        "episode.md",
    ]
    sections = [(_PROMPTS / name).read_text(encoding="utf-8").strip() for name in names]
    if not reasoning:
        sections[-1] = sections[-1].replace(
            _REASONING_GUIDANCE,
            "Call the next tool directly without reasoning or explanatory text.",
        )
    action_lines = [
        f"Batch limit: execute_actions accepts 1 to {max_actions_per_call} ordered physical items per call. "
        "The coordinates block is provided at episode start and whenever frame_version changes.",
    ]
    if include_jaw_mm:
        action_lines.append(
            "jaw_mm reports the measured physical inner clearance between the two gripper pads in millimetres; "
            "compare it with object size_xyz_cm to help judge whether an object is held."
        )
    sections.append(" ".join(action_lines))
    return CENTIMETERS.description("\n\n".join(sections), strip_examples=False)


# ---- the tool declarations ----------------------------------------------------------------------------------------
#
# What RPent's ``@tool`` renders for each function before the publishing pipeline (rpent/tools/base.py: pydantic-ai's
# schema of the signature with _ToolJsonSchema, which drops titles and defaults, writes ``T | None`` as a type list and
# sorts the keys as pydantic does). Written out by hand from the signatures and docstrings: RPent's renderer was not
# run. The descriptions are the docstrings' texts.

_VECTOR3 = {"items": {"type": "number"}, "maxItems": 3, "minItems": 3}
_PIXEL = {"items": {"type": "integer"}, "maxItems": 2, "minItems": 2}

_VIEW_ENV = {
    "name": "view_env",
    "description": "Read the latest recorded RGB and image dimensions. Request a named camera or all. Each view uses its own height and width; use the returned step and camera for perception.",
    "parameters": {"properties": {"camera": {"type": "string"}}, "type": "object"},
}

_SEGMENT = {
    "name": "segment",
    "description": "Segment one object with SAM3 in a recorded image and measure its visible surface. Provide exactly one non-empty prompt or point, not both. Returns mask_id, box [row_min, col_min, row_max, col_max] (max exclusive), and geometry in the current result frame of the visible points: world_xyz (per-axis median), top_z_m (95th-percentile z), size_xyz_m (5th to 95th percentile extent), and axis_yaw (major xy direction in [-pi/2, pi/2), null when the surface is not elongated).",
    "parameters": {
        "properties": {
            "prompt": {
                "description": 'Non-empty text naming one visible object; omit point. Example: {"prompt":"red cup"}.',
                "type": ["string", "null"],
            },
            "point": {
                "description": "One pixel [row, col] on the target in the named image; omit prompt and provide that image's step.",
                **_PIXEL,
                "type": ["array", "null"],
            },
            "camera": {
                "description": "Named camera; defaults to the overview.",
                "type": ["string", "null"],
            },
            "step": {
                "description": "Recorded observation step matching the image; required for point. Text queries default to latest when omitted.",
                "minimum": 0,
                "type": ["integer", "null"],
            },
        },
        "type": "object",
    },
}

_BACK_PROJECT = {
    "name": "back_project",
    "description": "Return the current-frame position of a pixel's surface point, or the per-axis median of the valid points in a box or segment mask. Box regions include any background they cover.",
    "parameters": {
        "properties": {
            "pixel": {
                "description": "[row, col]; requires step.",
                **_PIXEL,
                "type": ["array", "null"],
            },
            "box": {
                "description": "[row_min, col_min, row_max, col_max], max exclusive; requires step.",
                "items": {"type": "integer"},
                "maxItems": 4,
                "minItems": 4,
                "type": ["array", "null"],
            },
            "mask_id": {
                "description": "A mask_id from segment; it binds the step and camera (omit them or pass matching values).",
                "type": ["string", "null"],
            },
            "camera": {
                "description": "Named camera for pixel and box (optional matching camera for mask_id); defaults to the overview.",
                "type": ["string", "null"],
            },
            "step": {
                "description": "Observation step for pixel and box (optional matching step for mask_id).",
                "minimum": 0,
                "type": ["integer", "null"],
            },
            "z_range_m": {
                "description": "For box or mask, keep points with result-frame z in [low, high].",
                "items": {"type": "number"},
                "maxItems": 2,
                "minItems": 2,
                "type": ["array", "null"],
            },
        },
        "type": "object",
    },
}

_EXECUTE_ACTIONS = {
    "name": "execute_actions",
    "description": 'Execute 1..K move_to/set_gripper actions strictly in list order. The entire list is validated before any movement. Each item finishes and is measured before the next begins. Stop immediately on native success, truncation, error, motion partial or gripper timeout; set_gripper contact partial (blocked/opening_differs/binary_gripper) is recorded and continues to the next item (e.g. lifting). Returns compact per-item outcomes, executed_count, zero-based stopped_at, stop_reason and final_state. Set observe to a camera name or "all" to capture RGB immediately after the batch without an extra view_env turn. Example: {"actions":[{"action":"move_to","xyz":[0.1,0,0.3]},{"action":"set_gripper","opening":0}],"observe":"wrist"}.',
    "parameters": {
        "$defs": {
            "GripperAction": {
                "description": "One normalized gripper target.",
                "properties": {
                    "action": {"const": "set_gripper", "type": "string"},
                    "opening": {
                        "description": "0 closed, 1 fully open; contact is not proof of grasp.",
                        "maximum": 1,
                        "minimum": 0,
                        "type": "number",
                    },
                },
                "required": ["action", "opening"],
                "type": "object",
            },
            "MoveAction": {
                "anyOf": [
                    {"properties": {"xyz": {"type": "array"}}, "required": ["xyz"]},
                    {
                        "properties": {"orientation_rpy": {"type": "array"}},
                        "required": ["orientation_rpy"],
                    },
                ],
                "description": "One absolute grasp TCP target; omitted parts keep measured values.",
                "properties": {
                    "action": {"const": "move_to", "type": "string"},
                    "xyz": {
                        "description": "Absolute grasp TCP xyz in the selected world frame, metres.",
                        **_VECTOR3,
                        "type": ["array", "null"],
                    },
                    "orientation_rpy": {
                        "description": "Absolute grasp TCP fixed-axis XYZ roll,pitch,yaw, radians; Rz@Ry@Rx.",
                        **_VECTOR3,
                        "type": ["array", "null"],
                    },
                },
                "required": ["action"],
                "type": "object",
            },
        },
        "properties": {
            "actions": {
                "description": "Ordered list, at most the configured K; each item is move_to with xyz/orientation_rpy or set_gripper with opening. Omitted move targets keep the state measured at that item's start. The list contains only physical actions.",
                "items": {
                    "discriminator": {
                        "mapping": {
                            "move_to": "#/$defs/MoveAction",
                            "set_gripper": "#/$defs/GripperAction",
                        },
                        "propertyName": "action",
                    },
                    "oneOf": [
                        {"$ref": "#/$defs/MoveAction"},
                        {"$ref": "#/$defs/GripperAction"},
                    ],
                },
                "minItems": 1,
                "type": "array",
            },
            "observe": {
                "description": 'Optional post-batch camera capture ("none", "all", or one declared camera name). Defaults to "none".',
                "type": "string",
            },
        },
        "required": ["actions"],
        "type": "object",
    },
}


def _present(name: str, kind: str) -> dict[str, Any]:
    return {"required": [name], "properties": {name: {"type": kind}}}


def complete_schema_alternatives(schema: dict[str, Any]) -> dict[str, Any]:
    """Normalize nullable anyOf and expand object alternative branches (robots/rl/units.py)."""

    def normalize_nullable(node: Any) -> None:
        if isinstance(node, list):
            for child in node:
                normalize_nullable(child)
        elif isinstance(node, dict):
            for child in list(node.values()):
                normalize_nullable(child)
            choices = node.get("anyOf")
            if isinstance(choices, list) and len(choices) == 2 and "type" not in node:
                values = [x for x in choices if x.get("type") != "null"]
                nulls = [x for x in choices if x.get("type") == "null"]
                if len(values) == len(nulls) == 1 and isinstance(
                    values[0].get("type"), str
                ):
                    fields = {k: v for k, v in node.items() if k != "anyOf"}
                    node.clear()
                    node.update(values[0])
                    node.update(fields)
                    node["type"] = [values[0]["type"], "null"]

    def expand(node: Any) -> None:
        if isinstance(node, list):
            for child in node:
                expand(child)
        elif isinstance(node, dict):
            for child in list(node.values()):
                expand(child)
            properties = node.get("properties")
            if not isinstance(properties, dict):
                return
            for key in ("anyOf", "oneOf"):
                for branch in node.get(key, []):
                    if not isinstance(branch, dict) or "$ref" in branch:
                        continue
                    overrides = branch.get("properties", {})
                    combined = deepcopy(properties)
                    for name, value in overrides.items():
                        combined[name] = {**combined.get(name, {}), **value}
                    branch["properties"] = combined
                    branch["type"] = node.get("type", "object")
                    branch["required"] = list(
                        dict.fromkeys(
                            [*node.get("required", []), *branch.get("required", [])]
                        )
                    )
                    if "additionalProperties" in node:
                        branch["additionalProperties"] = node["additionalProperties"]

    normalize_nullable(schema)
    expand(schema)
    return schema


def _strict(name: str, schema: dict[str, Any], cameras: tuple[str, ...]) -> dict:
    """Mutually exclusive query schemas with camera enums and strict objects (robots/rl/units.py, strict_tool)."""
    schema = deepcopy(schema)

    def normalize(value: Any) -> None:
        if isinstance(value, dict):
            if value.get("type") == "object" and "properties" in value:
                value["additionalProperties"] = False
            if value.get("type") == "string" and value.get("minLength", 0) >= 1:
                value["pattern"] = r"^[\s\S]*\S[\s\S]*$"
            for child in value.values():
                normalize(child)
        elif isinstance(value, list):
            for child in value:
                normalize(child)

    normalize(schema)
    schema["additionalProperties"] = False
    properties = schema.get("properties", {})
    for field in ("prompt", "mask_id"):
        if field in properties:
            properties[field]["minLength"] = 1
            properties[field]["pattern"] = r"^[\s\S]*\S[\s\S]*$"
    for field, count in (("point", 2), ("pixel", 2), ("box", 4)):
        if field in properties:
            properties[field].update(
                minItems=count,
                maxItems=count,
                items={"type": "integer", "minimum": 0},
            )
    if cameras and "camera" in properties:
        properties["camera"]["enum"] = [
            *cameras,
            *(["all"] if name == "view_env" else []),
            *([None] if name in {"segment", "back_project"} else []),
        ]
    if cameras and "observe" in properties and name == "execute_actions":
        properties["observe"]["enum"] = ["none", "all", *cameras]
    if name == "segment":
        text, point = _present("prompt", "string"), _present("point", "array")
        text["properties"]["point"] = {"type": "null"}
        point["properties"]["prompt"] = {"type": "null"}
        point["required"].append("step")
        point["properties"]["step"] = {"type": "integer"}
        schema["oneOf"] = [text, point]
    elif name == "back_project":
        branches = []
        for field, kind in (
            ("pixel", "array"),
            ("box", "array"),
            ("mask_id", "string"),
        ):
            branch = _present(field, kind)
            for other in ("pixel", "box", "mask_id"):
                if other != field:
                    branch["properties"][other] = {"type": "null"}
            if field != "mask_id":
                branch["required"].append("step")
                branch["properties"]["step"] = {"type": "integer"}
            if field == "pixel":
                branch["properties"]["z_range_m"] = {"type": "null"}
            branches.append(branch)
        schema["oneOf"] = branches
    return complete_schema_alternatives(schema)


def _general_frame(value: Any) -> Any:
    """World and grip_site phrasing as the shared general frame (robots/rl/units.py, coordinate_definition)."""
    if isinstance(value, dict):
        return {k: _general_frame(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_general_frame(v) for v in value]
    if isinstance(value, str):
        text = value.replace("grip_site", "native grasp TCP").replace(
            "grip-site", "native grasp TCP"
        )
        return re.sub(r"\bworld(?:-frame)?(?:\s+frame)?\b", "general frame", text)
    return value


def tools(
    max_actions_per_call: int = 4, cameras: tuple[str, ...] = CAMERAS
) -> list[dict[str, Any]]:
    """The four tools as OpenAI function definitions, published as RPent's ``publish_tool_schema`` does: the general
    frame's wording, strict alternatives with the camera names, then centimetres."""
    batch = deepcopy(_EXECUTE_ACTIONS)
    batch["parameters"]["properties"]["actions"]["maxItems"] = max_actions_per_call
    batch["description"] = batch["description"].replace(
        "1..K", f"1..{max_actions_per_call}"
    )
    out = []
    for declared in (_VIEW_ENV, _SEGMENT, _BACK_PROJECT, batch):
        name = declared["name"]
        schema = _strict(name, _general_frame(declared["parameters"]), cameras)
        out.append(
            {
                "type": "function",
                "function": {
                    "name": name,
                    "description": CENTIMETERS.description(
                        _general_frame(declared["description"])
                    ),
                    "parameters": CENTIMETERS.schema(schema),
                },
            }
        )
    return out


# ---- checking a call (robots/rl/protocol/validation.py and conversation.py) -----------------------------------------


def validate_relations(arguments: dict[str, Any]) -> None:
    """Cross-field box and z-range invariants a JSON Schema does not say."""
    box = arguments.get("box")
    if box is not None:
        if not isinstance(box, list) or len(box) != 4:
            raise ValueError("box must be [row_min, col_min, row_max, col_max]")
        if box[0] >= box[2] or box[1] >= box[3]:
            raise ValueError("box must have row_min < row_max and col_min < col_max")
    z_key = "z_range_cm" if "z_range_cm" in arguments else "z_range_m"
    z = arguments.get(z_key)
    if z is not None:
        if not isinstance(z, list) or len(z) != 2:
            raise ValueError(f"{z_key} must have 2 elements [low, high]")
        if z[0] > z[1]:
            raise ValueError(f"{z_key} must be [low,high] with low <= high")


def argument_hint(name: str) -> str:
    """Short actionable feedback on invalid tool arguments (a single arm's)."""
    if name == "execute_actions":
        return (
            "Supply a non-empty actions list within K; each item must be "
            "move_to with a target or set_gripper with opening 0..1, and "
            "optional observe must be none, all, or a declared camera."
        )
    return {
        "segment": "Supply exactly one non-empty prompt or point [row,col]; follow the tool's camera/step requirements.",
        "back_project": "Supply exactly one pixel, box or mask_id; pixel/box must match the displayed camera and frame.",
    }.get(name, "Follow the declared required fields and value ranges.")


_TYPES = {
    "array": lambda v: isinstance(v, list),
    "boolean": lambda v: isinstance(v, bool),
    "integer": lambda v: (
        not isinstance(v, bool)
        and (isinstance(v, int) or (isinstance(v, float) and v.is_integer()))
    ),
    "null": lambda v: v is None,
    "number": lambda v: not isinstance(v, bool) and isinstance(v, (int, float)),
    "object": lambda v: isinstance(v, dict),
    "string": lambda v: isinstance(v, str),
}


def _unbool(value: Any) -> Any:
    """python-jsonschema's: True and False are not the numbers 1 and 0."""
    return ("bool", value) if isinstance(value, bool) else value


def _equal(a: Any, b: Any) -> bool:
    if isinstance(a, list) and isinstance(b, list):
        return len(a) == len(b) and all(_equal(x, y) for x, y in zip(a, b))
    if isinstance(a, dict) and isinstance(b, dict):
        return a.keys() == b.keys() and all(_equal(a[k], b[k]) for k in a)
    return _unbool(a) == _unbool(b)


def schema_errors(schema: dict, instance: Any, root: dict | None = None, path=()):
    """The errors of ``instance`` under ``schema`` as (path, message), in the order and the words python-jsonschema's
    Draft 2020-12 validator gives them (keywords in the schema's own order). Only the keywords the four tool schemas
    use are known; any other is ignored, as an annotation is."""
    root = schema if root is None else root
    number = _TYPES["number"](instance)
    for keyword, value in schema.items():
        if keyword == "$ref":
            target = root
            for part in value.removeprefix("#/").split("/"):
                target = target[part]
            yield from schema_errors(target, instance, root, path)
        elif keyword == "type":
            names = [value] if isinstance(value, str) else list(value)
            if not any(_TYPES[name](instance) for name in names):
                reprs = ", ".join(repr(name) for name in names)
                yield path, f"{instance!r} is not of type {reprs}"
        elif keyword == "properties":
            if isinstance(instance, dict):
                for name, sub in value.items():
                    if name in instance:
                        yield from schema_errors(
                            sub, instance[name], root, (*path, name)
                        )
        elif keyword == "required":
            if isinstance(instance, dict):
                for name in value:
                    if name not in instance:
                        yield path, f"{name!r} is a required property"
        elif keyword == "additionalProperties":
            if isinstance(instance, dict) and value is False:
                extras = sorted(
                    (k for k in instance if k not in schema.get("properties", {})),
                    key=str,
                )
                if extras:
                    verb = "was" if len(extras) == 1 else "were"
                    names = ", ".join(repr(extra) for extra in extras)
                    yield (
                        path,
                        f"Additional properties are not allowed ({names} {verb} unexpected)",
                    )
        elif keyword == "items":
            if isinstance(instance, list):
                for index, item in enumerate(instance):
                    yield from schema_errors(value, item, root, (*path, index))
        elif keyword == "minItems":
            if isinstance(instance, list) and len(instance) < value:
                message = "should be non-empty" if value == 1 else "is too short"
                yield path, f"{instance!r} {message}"
        elif keyword == "maxItems":
            if isinstance(instance, list) and len(instance) > value:
                message = "is expected to be empty" if value == 0 else "is too long"
                yield path, f"{instance!r} {message}"
        elif keyword == "minLength":
            if isinstance(instance, str) and len(instance) < value:
                message = "should be non-empty" if value == 1 else "is too short"
                yield path, f"{instance!r} {message}"
        elif keyword == "pattern":
            if isinstance(instance, str) and not re.search(value, instance):
                yield path, f"{instance!r} does not match {value!r}"
        elif keyword == "minimum":
            if number and instance < value:
                yield path, f"{instance!r} is less than the minimum of {value!r}"
        elif keyword == "maximum":
            if number and instance > value:
                yield path, f"{instance!r} is greater than the maximum of {value!r}"
        elif keyword == "enum":
            if not any(_equal(instance, each) for each in value):
                yield path, f"{instance!r} is not one of {value!r}"
        elif keyword == "const":
            if not _equal(instance, value):
                yield path, f"{value!r} was expected"
        elif keyword == "anyOf":
            if all(_invalid(sub, instance, root) for sub in value):
                yield (
                    path,
                    f"{instance!r} is not valid under any of the given schemas",
                )
        elif keyword == "oneOf":
            valid = [sub for sub in value if not _invalid(sub, instance, root)]
            if not valid:
                yield (
                    path,
                    f"{instance!r} is not valid under any of the given schemas",
                )
            elif len(valid) > 1:
                # python-jsonschema names the later valid ones first, then the first.
                reprs = ", ".join(repr(sub) for sub in [*valid[1:], valid[0]])
                yield path, f"{instance!r} is valid under each of {reprs}"


def _invalid(schema: dict, instance: Any, root: dict) -> bool:
    return next(schema_errors(schema, instance, root), None) is not None


def call_error(
    name: str, arguments: Any, declared: list[dict[str, Any]]
) -> tuple[str, str] | None:
    """Why a model's call is not run, as (kind, feedback) in the words of RPent's ``validate_tool_calls_batch``, or
    None. ``declared`` is ``tools()``."""
    schemas = {t["function"]["name"]: t["function"]["parameters"] for t in declared}
    if not name or name not in schemas:
        return "tool_name", f"Unknown tool name: {name}. No tool executed."
    try:
        if not isinstance(arguments, dict):
            raise ValueError("tool arguments must be a JSON object")
        # NaN and Infinity are no JSON.
        json.dumps(arguments, allow_nan=False)
        first = next(schema_errors(schemas[name], arguments), None)
        if first is not None:
            location = ".".join(str(item) for item in first[0])
            raise ValueError(f"{location or name}: {first[1]}")
        validate_relations(arguments)
    except (ValueError, TypeError, IndexError) as exc:
        return (
            "tool_arguments",
            f"Invalid tool arguments: {exc}. {argument_hint(name)} No tool executed.",
        )
    return None


def toolkit_error(name: str, problem: str) -> str:
    """The toolkit's own answer to arguments it refuses after the schema passed (robots/rl/toolkit.py, execute_tool)."""
    return (
        f"Invalid {name} arguments: {problem}. {argument_hint(name)} "
        "No tool executed; correct the arguments and try again."
    )


def to_text(data: dict[str, Any]) -> str:
    """A tool result as the model reads it (rpent/tools/base.py, ToolResult.to_text)."""
    text = json.dumps(data, indent=2, allow_nan=False, ensure_ascii=True, default=str)
    if len(text) <= MAX_TOOL_TEXT_BYTES:
        return text
    suffix = "\n[truncated]"
    return text[: MAX_TOOL_TEXT_BYTES - len(suffix)] + suffix
