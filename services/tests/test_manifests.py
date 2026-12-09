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

"""The primitive manifests (packages/embodied/src/primitives/manifests): every file loads, every
entry has one tier and a valid schema, the shared entries resolve, and the loader refuses what the
schema forbids. Each robot's own test runs its server's startup self-check against its manifest."""

from __future__ import annotations

import json

import pytest

from pi_embodied_services.components import manifest as M

ROBOTS = sorted(p.stem for p in M.manifest_dir().glob("*.json"))


def test_the_manifests_are_found_from_the_repo():
    assert M.manifest_dir().is_dir()
    assert "robosuite" in ROBOTS


@pytest.mark.parametrize("robot", ROBOTS)
def test_every_manifest_loads_with_one_tier_per_entry(robot):
    m = M.load_manifest(robot)
    assert m["primitives"]
    for e in m["primitives"]:
        assert e["tier"] in M.TIERS
        assert e["side"] in M.SIDES
    assert m["digest"] == M.load_manifest(robot)["digest"]


def write(tmp_path, robot: dict, common: dict | None = None):
    (tmp_path / "common").mkdir()
    for name, body in (common or {}).items():
        (tmp_path / "common" / f"{name}.json").write_text(json.dumps(body))
    (tmp_path / f"{robot['robot']}.json").write_text(json.dumps(robot))
    return tmp_path


def entry(**kw):
    return {
        "name": "move",
        "side": "env",
        "method": "env.move",
        "tier": "low",
        "doc": {"code": "Move."},
        **kw,
    }


@pytest.mark.parametrize(
    "bad, match",
    [
        (entry(tier="medium"), "tier must be one of"),
        (entry(side="server"), "side must be one of"),
        (entry(method="env.reset"), "never a primitive"),
        (entry(method="stop"), "never a primitive"),
        (entry(doc={}), "doc must have"),
        (entry(extra=1), "unknown field"),
        (entry(params={"x": {"type": "tensor"}}), "type must be one of"),
        (entry(params={"x": {"type": "enum"}}), "enum needs values"),
        (entry(provides="obs/back_project"), "provides must be a list of module"),
        (entry(provides=["back_project"]), "provides must be a list of module"),
        (entry(provides=["obs/back_project:"]), "provides must be a list of module"),
        (entry(provides=["Obs/back_project"]), "provides must be a list of module"),
        (entry(provides=["obs/back_project\n"]), "provides must be a list of module"),
        (entry(provides=[1]), "provides must be a list of module"),
        (
            {
                "name": "t",
                "side": "ts",
                "tier": "low",
                "method": "env.t",
                "doc": {"tool": "t"},
            },
            "no RPC method",
        ),
    ],
)
def test_the_loader_refuses_what_the_schema_forbids(tmp_path, bad, match):
    root = write(tmp_path, {"robot": "r", "primitives": [bad]})
    with pytest.raises(M.ManifestError, match=match):
        M.load_manifest("r", root)


def test_an_entry_names_the_modules_it_provides(tmp_path):
    refs = ["obs/back_project", "exec/planner:curobo"]
    root = write(tmp_path, {"robot": "r", "primitives": [entry(provides=refs)]})
    assert M.load_manifest("r", root)["primitives"][0]["provides"] == refs


def test_shared_entries_resolve_with_overrides_and_bring_their_internal_methods(
    tmp_path,
):
    root = write(
        tmp_path,
        {"robot": "r", "primitives": [{"use": "kit/move", "tier": "high"}]},
        {"kit": {"internal": ["env.kit_state"], "primitives": [entry()]}},
    )
    m = M.load_manifest("r", root)
    assert (
        m["primitives"][0]["tier"] == "high"
        and m["primitives"][0]["method"] == "env.move"
    )
    assert "env.kit_state" in m["internal"]
    # The digest names the bytes of every file used.
    before = m["digest"]
    (root / "common" / "kit.json").write_text(
        json.dumps(
            {
                "internal": ["env.kit_state"],
                "primitives": [entry(doc={"code": "Moves."})],
            }
        )
    )
    assert M.load_manifest("r", root)["digest"] != before


def test_a_name_may_repeat_only_as_its_privileged_variant(tmp_path):
    root = write(
        tmp_path, {"robot": "r", "primitives": [entry(), entry(method="env.move2")]}
    )
    with pytest.raises(M.ManifestError, match="twice"):
        M.load_manifest("r", root)
    root2 = tmp_path / "b"
    root2.mkdir()
    write(
        root2,
        {
            "robot": "r",
            "primitives": [entry(), entry(method="env.truth", tier="privileged")],
        },
    )
    assert len(M.load_manifest("r", root2)["primitives"]) == 2


@pytest.mark.parametrize("robot", ROBOTS)
def test_pi_side_tools_are_tool_mode_only_and_never_reach_code_api(robot):
    """The VLA / skill loops (pi0_pick, rldx_skill, lingbot_act, the Franka VLA grasps, ...) are
    ``side: ts``: pi runs them as tools; no source spec (CaP-X's API, RPent's skills) puts them in a
    program's namespace. Guard the boundary: no code doc, never in the whitelist."""
    m = M.load_manifest(robot)
    pi_side = {e["name"] for e in m["primitives"] if e["side"] == "ts"}
    for e in m["primitives"]:
        if e["side"] == "ts":
            assert "code" not in e["doc"], (
                f"{robot}.{e['name']}: a ts tool has no code doc"
            )
            assert "method" not in e, (
                f"{robot}.{e['name']}: a ts tool has no RPC method"
            )
    served = {p.name for p in M.code_primitives(m, lambda _c: True)}
    other = {e["name"] for e in m["primitives"] if e["side"] != "ts"}
    assert not (pi_side - other) & served, f"{robot}: pi-side tools in code.api"


EMBODIMENT = {
    "kind": "arm",
    "arms": [],
    "grippers": "parallel",
    "base": "none",
    "cameras": ["agentview", "wrist"],
    "depth": "all",
    "action": {"step": "[dx, dy, dz, gripper]", "motion": ["pose"]},
    "control_hz": 20,
}


@pytest.mark.parametrize("robot", ROBOTS)
def test_every_manifest_declares_its_embodiment(robot):
    m = M.load_manifest(robot)
    e = M.embodiment(m)
    assert e["variant"] is None
    assert e["kind"] in M.EMBODIMENT_KINDS
    # A robot whose tools take an arm name has more than one arm, or is robosuite (robot0).
    assert (len(e["arms"]) >= 2) == (
        e["kind"] in ("dual_arm", "mobile_manipulator") and bool(e["arms"])
    )
    for name in m["embodiment"].get("variants", {}):
        assert (
            M.embodiment(m, {m["embodiment"]["variant_from"]: name})["variant"] == name
        )


def test_a_variant_is_laid_over_the_block_by_the_servers_meta():
    m = M.load_manifest("maniskill")
    assert M.embodiment(m, {"robot": "panda"})["arms"] == []
    pair = M.embodiment(m, {"robot": "panda_pair"})
    assert (pair["variant"], pair["kind"], pair["arms"]) == (
        "panda_pair",
        "dual_arm",
        ["left", "right"],
    )
    assert pair["cameras"] == ["agentview", "wrist"]
    assert M.embodiment(m, {"robot": "panda_stick"})["grippers"] == "none"
    # Another field, a missing field and a value that is no name leave the base block.
    for meta in (
        {"arm": "panda_pair"},
        {},
        {"robot": ["panda_pair"]},
        {"robot": "unknown"},
    ):
        assert M.embodiment(m, meta)["variant"] is None
    assert M.embodiment(M.load_manifest("piper"), {"arm": "dual"})["arms"] == [
        "left",
        "right",
    ]
    assert M.embodiment(M.load_manifest("piper"), {"arm": "left"})["kind"] == "arm"
    two = M.embodiment(M.load_manifest("robosuite"), {"env": "TwoArmLift"})
    assert (two["kind"], two["arms"]) == ("dual_arm", ["robot0", "robot1"])
    assert M.embodiment(M.load_manifest("robosuite"), {"env": "Lift"})["arms"] == [
        "robot0"
    ]


@pytest.mark.parametrize(
    "edit, match",
    [
        ({"kind": "centaur"}, "kind: must be one of"),
        ({"base": "wheels"}, "base: must be one of"),
        ({"grippers": "claws"}, "grippers: must be one of"),
        ({"depth": True}, "depth: must be one of"),
        ({"arms": "left"}, "arms: must be a list of names"),
        ({"cameras": [""]}, "cameras: must be a list of names"),
        ({"action": {"step": "", "motion": []}}, "action: must be"),
        ({"action": {"step": None, "motion": ["fly"]}}, "action: must be"),
        ({"action": {"step": None}}, "action: must be"),
        ({"control_hz": 0}, "control_hz: must be a positive number or null"),
        ({"control_hz": True}, "control_hz: must be a positive number or null"),
        ({"cameras_from_config": "yes"}, "cameras_from_config: must be true or false"),
        ({"legs": 4}, "unknown field"),
        ({"variant_from": "robot"}, "variant_from and variants go together"),
        (
            {"variants": {"a": {"arms": ["l", "r"]}}},
            "variant_from and variants go together",
        ),
        (
            {"variant_from": "robot", "variants": {}},
            "variants: must be a non-empty object",
        ),
        (
            {"variant_from": "", "variants": {"a": {"arms": []}}},
            "variant_from: must name",
        ),
        (
            {"variant_from": "robot", "variants": {"a": {}}},
            "variants.a: changes nothing",
        ),
        (
            {"variant_from": "robot", "variants": {"a": {"kind": "centaur"}}},
            "variants.a.kind",
        ),
        (
            {"variant_from": "robot", "variants": {"a": {"variants": {}}}},
            "variants.a: unknown field",
        ),
    ],
)
def test_an_embodiment_block_is_validated(tmp_path, edit, match):
    root = write(
        tmp_path,
        {"robot": "toy", "embodiment": {**EMBODIMENT, **edit}, "primitives": [entry()]},
    )
    with pytest.raises(M.ManifestError, match=match):
        M.load_manifest("toy", root)


def test_an_embodiment_block_needs_every_field_and_a_manifest_may_have_none(tmp_path):
    short = {k: v for k, v in EMBODIMENT.items() if k != "depth"}
    root = write(
        tmp_path, {"robot": "toy", "embodiment": short, "primitives": [entry()]}
    )
    with pytest.raises(M.ManifestError, match=r"missing field\(s\) \['depth'\]"):
        M.load_manifest("toy", root)
    (root / "bare.json").write_text(
        json.dumps({"robot": "bare", "primitives": [entry()]})
    )
    bare = M.load_manifest("bare", root)
    assert "embodiment" not in bare
    with pytest.raises(M.ManifestError, match="declares no embodiment"):
        M.embodiment(bare)


class _Facade:
    def __init__(self, meta=None):
        self._rpc = {"env.move": lambda: None}
        self._readonly_methods = set()
        if meta is not None:
            self._rpc["env.get_env_meta"] = lambda: meta


def test_the_server_answers_env_describe_from_its_manifest_and_meta(tmp_path):
    block = {
        **EMBODIMENT,
        "variant_from": "robot",
        "variants": {"pair": {"kind": "dual_arm", "arms": ["left", "right"]}},
    }
    root = write(
        tmp_path, {"robot": "toy", "embodiment": block, "primitives": [entry()]}
    )
    m = M.load_manifest("toy", root)
    for meta, variant, arms in (
        ({"robot": "pair"}, "pair", ["left", "right"]),
        ({"robot": "solo"}, None, []),
        (None, None, []),
    ):
        f = _Facade(meta)
        M.serve_code_api(f, m, lambda _c: True)
        got = f._rpc["env.describe"]()
        assert (got["robot"], got["manifest_digest"], got["variant"], got["arms"]) == (
            "toy",
            m["digest"],
            variant,
            arms,
        )
        assert "variants" not in got and "variant_from" not in got
        # It asks the server's meta, so it is not served while another call runs.
        assert "env.describe" not in f._readonly_methods
    (root / "bare.json").write_text(
        json.dumps({"robot": "bare", "primitives": [entry()]})
    )
    f = _Facade()
    M.serve_code_api(f, M.load_manifest("bare", root), lambda _c: True)
    assert "env.describe" not in f._rpc


def test_env_describe_reports_the_contract_methods_the_server_lacks(tmp_path):
    root = write(
        tmp_path, {"robot": "toy", "embodiment": EMBODIMENT, "primitives": [entry()]}
    )
    m = M.load_manifest("toy", root)
    f = _Facade()
    M.serve_code_api(f, m, lambda _c: True)
    assert f._rpc["env.describe"]()["contract"] == {
        "version": 1,
        "missing": ["env.get_env_meta", "env.reset"],
    }
    # Methods registered after serve_code_api count: the list is read when asked.
    f._rpc["env.get_env_meta"] = lambda: {}
    assert f._rpc["env.describe"]()["contract"]["missing"] == ["env.reset"]
    f._rpc["env.reset"] = lambda: None
    assert f._rpc["env.describe"]()["contract"] == {"version": 1, "missing": []}
    # Every required method is a framework method: a manifest never has to declare one.
    assert set(M.REQUIRED_RPC) <= M.FRAMEWORK_RPC
    assert list(M.REQUIRED_RPC) == sorted(M.REQUIRED_RPC)
