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

"""A robot's primitive manifest: the one declaration of its tools and code primitives.

``packages/embodied/src/primitives/manifests/<robot>.json`` (shared entries in ``common/*.json``)
is read by pi (tool schemas, the code-mode prompt) and here (``code.api``, the whitelist a
program's calls go through, the server's startup self-check). Python finds it by repo-relative
path from this package; ``PI_EMBODIED_MANIFESTS`` points elsewhere (services/README.md).

Entry fields: ``name``; ``side`` (``env``: a facade RPC method runs it for the tool and the
program alike; ``ts``: a pi-side tool; ``code``: a code primitive without a tool); ``method`` (env,
code); ``tier`` (one of high, low, raw, privileged); ``mutating``; ``requires`` (capabilities the
run must have, e.g. ``sam3``, ``ik``, ``grasp``, ``privileged``); ``params`` (name ->
``{type, required, description, values, items, minimum, maximum, modes}``); ``doc`` (``tool`` and
``code``; the code doc's ``Example:`` section is dropped in the S4 tier); ``result`` (tool
display: ``motion`` or ``read``). ``{"use": "<file>/<name>", ...}`` pulls a shared entry from
``common/<file>.json`` and overrides the fields given.
"""

from __future__ import annotations

import copy
import hashlib
import inspect
import json
import os
import re
from collections.abc import Callable, Iterable, Mapping
from pathlib import Path
from typing import Any

from pi_embodied_services.components import code_api as registry

#: ``services/pi_embodied_services/components`` -> the repo root -> the manifests.
DEFAULT_DIR = (
    Path(__file__).resolve().parents[3]
    / "packages"
    / "embodied"
    / "src"
    / "primitives"
    / "manifests"
)
MANIFEST_ENV = "PI_EMBODIED_MANIFESTS"

SIDES = ("env", "ts", "code")
TIERS = ("high", "low", "raw", "privileged")
PARAM_TYPES = (
    "number",
    "integer",
    "boolean",
    "string",
    "enum",
    "vec3",
    "quat",
    "array",
    "object",
)
ENTRY_KEYS = {
    "name",
    "side",
    "method",
    "tier",
    "mutating",
    "requires",
    "params",
    "doc",
    "result",
    "module",
    "provides",
}
#: A module reference in ``provides``: a registry id, and the implementation after a colon when it names one.
MODULE_REF = re.compile(r"[a-z]+/[a-z0-9_-]+(?::[a-z0-9_.-]+)?")
PARAM_KEYS = {
    "type",
    "required",
    "description",
    "values",
    "items",
    "minItems",
    "maxItems",
    "minimum",
    "maximum",
    "modes",
}
#: RPC methods every facade serves that are not primitives (the transport's and code mode's own).
FRAMEWORK_RPC = frozenset(
    {
        "code.api",
        "env.describe",
        "code.run",
        "code.helpers",
        "code.preflight",
        "code.tools",
        "code.set_limits",
        "env.get_env_meta",
        "env.reset",
    }
)


#: The env contract, version 1: the methods every env server serves, whatever its robot. `env.describe` reports
#: the ones a server lacks (`contract.missing`); nothing refuses to start over them yet.
CONTRACT_VERSION = 1
REQUIRED_RPC = ("code.api", "env.describe", "env.get_env_meta", "env.reset")

#: RPC methods a program must never reach, whatever a manifest says.
NEVER_PRIMITIVES = frozenset(
    {
        "stop",
        "cancel",
        "shutdown",
        "healthz",
        "env.reset",
        "code.run",
        "code.api",
        "code.helpers",
        "code.preflight",
        "code.tools",
        "code.set_limits",
    }
)


class ManifestError(ValueError):
    """A manifest that does not parse, or does not match its server."""


def manifest_dir() -> Path:
    return Path(os.environ.get(MANIFEST_ENV) or DEFAULT_DIR)


def _read(path: Path, files: dict[str, bytes] | None = None) -> dict:
    try:
        data = path.read_bytes()
        if files is not None:
            files[
                path.name if path.parent.name != "common" else f"common/{path.name}"
            ] = data
        return json.loads(data.decode("utf-8"))
    except FileNotFoundError as exc:
        raise ManifestError(
            f"no primitive manifest {path} (set {MANIFEST_ENV})"
        ) from exc
    except json.JSONDecodeError as exc:
        raise ManifestError(f"{path}: {exc}") from exc


def _common(
    ref: str, root: Path, cache: dict[str, dict], files: dict[str, bytes]
) -> dict:
    if "/" not in ref:
        raise ManifestError(f"use {ref!r}: expected '<file>/<name>'")
    file, name = ref.split("/", 1)
    if file not in cache:
        raw = _read(root / "common" / f"{file}.json", files)
        cache[file] = {e["name"]: e for e in raw["primitives"]}
        cache[file]["\0internal"] = list(raw.get("internal", []))
    try:
        return copy.deepcopy(cache[file][name])
    except KeyError:
        raise ManifestError(
            f"use {ref!r}: common/{file}.json has no {name!r}"
        ) from None


def check_entry(e: Mapping[str, Any], where: str) -> None:
    """Raise ManifestError when an entry does not follow the schema."""
    unknown = set(e) - ENTRY_KEYS
    if unknown:
        raise ManifestError(f"{where}: unknown field(s) {sorted(unknown)}")
    name = e.get("name")
    if not isinstance(name, str) or not name.isidentifier():
        raise ManifestError(f"{where}: name {name!r} is not an identifier")
    if e.get("side") not in SIDES:
        raise ManifestError(f"{where}: side must be one of {SIDES}")
    if e.get("tier") not in TIERS:
        raise ManifestError(
            f"{where}: tier must be one of {TIERS}, got {e.get('tier')!r}"
        )
    if e["side"] in ("env", "code") and not isinstance(e.get("method"), str):
        raise ManifestError(f"{where}: side {e['side']} needs an RPC method")
    if e.get("method") in NEVER_PRIMITIVES:
        raise ManifestError(f"{where}: {e['method']} is never a primitive")
    if e["side"] == "ts" and "method" in e:
        raise ManifestError(f"{where}: a ts tool has no RPC method")
    doc = e.get("doc") or {}
    if set(doc) - {"tool", "code"} or not doc:
        raise ManifestError(f"{where}: doc must have tool and/or code")
    if e["side"] == "code" and "tool" in doc:
        raise ManifestError(f"{where}: a code-side primitive has no tool doc")
    if e["side"] == "ts" and "code" in doc:
        raise ManifestError(f"{where}: a ts tool has no code doc")
    if not isinstance(e.get("requires", []), list):
        raise ManifestError(f"{where}: requires must be a list")
    provides = e.get("provides", [])
    if not isinstance(provides, list) or not all(
        isinstance(r, str) and MODULE_REF.fullmatch(r) for r in provides
    ):
        raise ManifestError(
            f"{where}: provides must be a list of module references"
            " (<class>/<name>[:<implementation>])"
        )
    for k, p in (e.get("params") or {}).items():
        if not k.isidentifier():
            raise ManifestError(f"{where}: parameter {k!r} is not an identifier")
        if set(p) - PARAM_KEYS:
            raise ManifestError(
                f"{where}.{k}: unknown field(s) {sorted(set(p) - PARAM_KEYS)}"
            )
        if p.get("type") not in PARAM_TYPES:
            raise ManifestError(f"{where}.{k}: type must be one of {PARAM_TYPES}")
        if p["type"] == "enum" and not p.get("values"):
            raise ManifestError(f"{where}.{k}: an enum needs values")


EMBODIMENT_KINDS = (
    "arm",
    "dual_arm",
    "mobile_manipulator",
    "mobile_base",
    "humanoid",
    "quadruped",
    "drone",
    "multi_robot",
)
EMBODIMENT_BASES = ("none", "planar", "legged", "aerial")
EMBODIMENT_GRIPPERS = ("parallel", "dexterous", "suction", "none")
EMBODIMENT_DEPTH = ("all", "some", "none")
EMBODIMENT_MOTION = ("pose", "joint", "nav")
EMBODIMENT_KEYS = {
    "kind",
    "arms",
    "grippers",
    "base",
    "cameras",
    "depth",
    "action",
    "control_hz",
    "cameras_from_config",
}


def _names(v: Any) -> bool:
    return isinstance(v, list) and all(isinstance(x, str) and x for x in v)


def _check_embodiment_fields(e: Mapping[str, Any], where: str, partial: bool) -> None:
    if not isinstance(e, Mapping):
        raise ManifestError(f"{where}: must be an object")
    if set(e) - EMBODIMENT_KEYS:
        raise ManifestError(
            f"{where}: unknown field(s) {sorted(set(e) - EMBODIMENT_KEYS)}"
        )
    required = EMBODIMENT_KEYS - {"cameras_from_config"}
    if not partial and required - set(e):
        raise ManifestError(f"{where}: missing field(s) {sorted(required - set(e))}")
    for key, allowed in (
        ("kind", EMBODIMENT_KINDS),
        ("base", EMBODIMENT_BASES),
        ("grippers", EMBODIMENT_GRIPPERS),
        ("depth", EMBODIMENT_DEPTH),
    ):
        if key in e and e[key] not in allowed:
            raise ManifestError(f"{where}.{key}: must be one of {allowed}")
    for key in ("arms", "cameras"):
        if key in e and not _names(e[key]):
            raise ManifestError(f"{where}.{key}: must be a list of names")
    if "action" in e:
        a = e["action"]
        if (
            not isinstance(a, Mapping)
            or set(a) != {"step", "motion"}
            or not (a["step"] is None or (isinstance(a["step"], str) and a["step"]))
            or not isinstance(a["motion"], list)
            or any(m not in EMBODIMENT_MOTION for m in a["motion"])
        ):
            raise ManifestError(
                f"{where}.action: must be {{step: text or null, motion: list of {EMBODIMENT_MOTION}}}"
            )
    if "control_hz" in e:
        hz = e["control_hz"]
        if hz is not None and (
            isinstance(hz, bool) or not isinstance(hz, (int, float)) or hz <= 0
        ):
            raise ManifestError(
                f"{where}.control_hz: must be a positive number or null"
            )
    if "cameras_from_config" in e and not isinstance(e["cameras_from_config"], bool):
        raise ManifestError(f"{where}.cameras_from_config: must be true or false")


def check_embodiment(e: Any, where: str) -> None:
    """The manifest's ``embodiment`` block: what the robot is (kind, arms, grippers, base), what
    it sees (cameras, depth) and how it is driven (the native step, the motion styles, the
    control rate). ``variants`` are partial blocks by the value of the env meta field
    ``variant_from`` (ManiSkill's robot, Piper's arm, robosuite's env)."""
    if not isinstance(e, Mapping):
        raise ManifestError(f"{where}: must be an object")
    base = {k: v for k, v in e.items() if k not in ("variant_from", "variants")}
    _check_embodiment_fields(base, where, partial=False)
    if ("variant_from" in e) != ("variants" in e):
        raise ManifestError(f"{where}: variant_from and variants go together")
    if "variants" in e:
        if not isinstance(e["variant_from"], str) or not e["variant_from"]:
            raise ManifestError(f"{where}.variant_from: must name an env meta field")
        if not isinstance(e["variants"], Mapping) or not e["variants"]:
            raise ManifestError(f"{where}.variants: must be a non-empty object")
        for name, v in e["variants"].items():
            _check_embodiment_fields(v, f"{where}.variants.{name}", partial=True)
            if not v:
                raise ManifestError(f"{where}.variants.{name}: changes nothing")


def embodiment(
    manifest: Mapping[str, Any], meta: Mapping[str, Any] | None = None
) -> dict:
    """The embodiment a server with this manifest runs: the block, with the variant named by
    ``meta[variant_from]`` laid over it (``variant`` is its name, or None for the base block)."""
    e = manifest.get("embodiment")
    if e is None:
        raise ManifestError(f"{manifest.get('robot')}.json declares no embodiment")
    out = {k: v for k, v in e.items() if k not in ("variant_from", "variants")}
    name = (meta or {}).get(e.get("variant_from", "")) if "variants" in e else None
    variant = name if isinstance(name, str) and name in e.get("variants", {}) else None
    if variant is not None:
        out.update(e["variants"][variant])
    return {**out, "variant": variant}


def load_manifest(robot: str, root: Path | None = None) -> dict:
    """The robot's manifest with its shared entries resolved and every entry checked."""
    root = root or manifest_dir()
    files: dict[str, bytes] = {}
    raw = _read(root / f"{robot}.json", files)
    if raw.get("robot") != robot:
        raise ManifestError(f"{robot}.json names robot {raw.get('robot')!r}")
    cache: dict[str, dict] = {}
    entries = []
    for i, e in enumerate(raw.get("primitives", [])):
        if "use" in e:
            base = _common(e["use"], root, cache, files)
            base.update({k: v for k, v in e.items() if k != "use"})
            e = base
        check_entry(e, f"{robot}.json primitives[{i}] ({e.get('name')})")
        entries.append(e)
    seen: dict[tuple[str, str], int] = {}
    for e in entries:
        key = (e["name"], "privileged" if e["tier"] == "privileged" else "open")
        if key in seen:
            raise ManifestError(f"{robot}.json declares {e['name']!r} twice")
        seen[key] = 1
    internal = list(raw.get("internal", []))
    for c in cache.values():
        internal += c.get("\0internal", [])
    out = {
        "robot": robot,
        "internal": internal,
        "primitives": entries,
        "digest": digest(files),
    }
    if "embodiment" in raw:
        check_embodiment(raw["embodiment"], f"{robot}.json embodiment")
        out["embodiment"] = raw["embodiment"]
    return out


def digest(files: Mapping[str, bytes]) -> str:
    """The manifest's version: sha256 over its file and the shared files it uses, by name in
    sorted order (pi computes the same from the same bytes and refuses a server of another)."""
    h = hashlib.sha256()
    for name in sorted(files):
        h.update(name.encode() + b"\0" + files[name] + b"\0")
    return h.hexdigest()


def available(entry: Mapping[str, Any], have: Callable[[str], bool]) -> bool:
    return all(have(r) for r in entry.get("requires", []))


def code_primitives(
    manifest: Mapping[str, Any], have: Callable[[str], bool]
) -> list[registry.Primitive]:
    """The manifest's code primitives this run has (``requires`` met)."""
    out = []
    for e in manifest["primitives"]:
        if e["side"] == "ts" or "code" not in e["doc"] or not available(e, have):
            continue
        params = {
            k: registry.Param(
                p["type"],
                p.get("description", ""),
                bool(p.get("required", False)),
                # "{{var}}": a list only pi knows (e.g. the arms of this task); the server's
                # method checks the value itself.
                tuple(p["values"]) if isinstance(p.get("values"), list) else (),
                p.get("minimum"),
                p.get("maximum"),
            )
            for k, p in (e.get("params") or {}).items()
            if "code" in p.get("modes", ["tool", "code"])
        }
        out.append(
            registry.Primitive(
                e["name"],
                e["method"],
                e["doc"]["code"],
                params,
                mutating=bool(e.get("mutating", False)),
                tiers=(e["tier"],),
            )
        )
    return out


def self_check(
    facade: Any, manifest: Mapping[str, Any], have: Callable[[str], bool]
) -> None:
    """Fail closed at server start: every available env/code entry has its RPC method, and every
    business RPC method is declared (by some entry, whatever its requirements) or internal."""
    rpc = facade._rpc
    missing = [
        f"{e['name']} ({e['method']})"
        for e in manifest["primitives"]
        if e["side"] != "ts" and available(e, have) and e["method"] not in rpc
    ]
    declared = {e["method"] for e in manifest["primitives"] if e["side"] != "ts"}
    internal = set(manifest.get("internal", [])) | FRAMEWORK_RPC
    extra = sorted(m for m in rpc if m not in declared and m not in internal)
    problems = []
    if missing:
        problems.append("declared but not served: " + ", ".join(missing))
    if extra:
        problems.append("served but neither declared nor internal: " + ", ".join(extra))
    for e in manifest["primitives"]:
        fn = rpc.get(e.get("method", ""))
        if e["side"] == "ts" or fn is None:
            continue
        # A tool-only parameter (modes ["tool"]) is pi's; the method never sees it.
        mismatch = _signature_mismatch(
            fn,
            {
                k: p
                for k, p in (e.get("params") or {}).items()
                if "code" in p.get("modes", ["tool", "code"])
            },
        )
        if mismatch:
            problems.append(f"{e['name']}: {mismatch}")
    if problems:
        raise ManifestError(
            f"{manifest['robot']} manifest does not match its env server: "
            + "; ".join(problems)
        )


def _signature_mismatch(fn: Callable[..., Any], params: Mapping[str, Any]) -> str:
    try:
        sig = inspect.signature(fn)
    except (TypeError, ValueError):
        return ""
    ps = sig.parameters
    if any(p.kind is p.VAR_KEYWORD for p in ps.values()):
        return ""
    names = {k for k, p in ps.items() if p.kind is not p.VAR_POSITIONAL}
    unknown = [k for k in params if k not in names]
    required = [
        k
        for k, p in ps.items()
        if p.default is p.empty and p.kind in (p.POSITIONAL_OR_KEYWORD, p.KEYWORD_ONLY)
    ]
    not_required = [k for k in required if not params.get(k, {}).get("required")]
    out = []
    if unknown:
        out.append(f"parameter(s) the method does not take: {', '.join(unknown)}")
    if not_required:
        out.append(
            f"required by the method but not declared required: {', '.join(not_required)}"
        )
    return "; ".join(out)


def tier_digest(manifest_digest: str, tier: str | None, names: Iterable[str]) -> str:
    """``code_tier_digest``: the manifest version, the tier and the primitives available in it."""
    blob = json.dumps(
        [manifest_digest, tier, sorted(names)], separators=(",", ":")
    ).encode()
    return hashlib.sha256(blob).hexdigest()


def serve_code_api(
    facade: Any, manifest: Mapping[str, Any], have: Callable[[str], bool]
) -> registry.CodeApi:
    """Self-check the server against its manifest (fail closed), then serve ``code.api``: the
    manifest digest and the primitives this run has in a tier (pi renders them from its own copy
    of the manifest and refuses a server whose digest differs)."""
    self_check(facade, manifest, have)
    api = registry.CodeApi(code_primitives(manifest, have), facade._rpc)

    def code_api(tier: str | None = None) -> dict:
        names = [p.name for p in api.primitives(tier)]
        return {
            "manifest_digest": manifest["digest"],
            "tier": tier,
            "available": names,
            "digest": tier_digest(manifest["digest"], tier, names),
        }

    facade._rpc["code.api"] = code_api
    facade._readonly_methods.add("code.api")
    if "embodiment" in manifest:

        def describe() -> dict:
            # The variant follows the server's own meta (which robot, which arm set, which task).
            meta = (
                facade._rpc["env.get_env_meta"]()
                if "env.get_env_meta" in facade._rpc
                else {}
            )
            out = {
                "robot": manifest["robot"],
                "manifest_digest": manifest["digest"],
                **embodiment(manifest, meta if isinstance(meta, Mapping) else {}),
                # Read at call time: a server may register methods after this one.
                "contract": {
                    "version": CONTRACT_VERSION,
                    "missing": [m for m in REQUIRED_RPC if m not in facade._rpc],
                },
            }
            # A server that holds its commands to the shared filter (components/limits.py) serves its bounds, so a
            # planner can read them before it acts.
            held = getattr(facade, "command_limits", None)
            if held is not None:
                out["limits"] = held.to_dict()
            # A server whose control rate its own configuration sets (the ROS 2 bridge's profile), which no manifest
            # can name, serves that rate.
            hz = getattr(facade, "control_hz", None)
            if hz is not None:
                out["control_hz"] = hz
            return out

        # Not a read-only method: it asks the server's meta, so it waits its turn like any call.
        facade._rpc["env.describe"] = describe
    facade.code_api = api
    facade.manifest = manifest
    return api
