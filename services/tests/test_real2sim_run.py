"""``infra/real2sim`` from a recording to a scene and the replay in it, by the command that runs all stages. A box and a can are what the camera
saw; what comes out are meshes. Steps MuJoCo."""

from __future__ import annotations

import json

import numpy as np
import pytest
import real2sim_recording as made

from pi_embodied_services.scenes import gen
from pi_embodied_services.scenes import spec as base
from pi_embodied_services.scenes.asset_store import AssetStore
from pi_embodied_services.scenes.real2sim import cli, rigid

pytest.importorskip("mujoco")

LIST = {
    "format": 1,
    "things": [
        {"name": "can", "prompt": "can", "mass": 0.2},
        {"name": "carton", "prompt": "carton"},
    ],
}


@pytest.mark.timeout(900)
def test_a_recording_becomes_a_scene_of_meshes_that_stands_and_can_be_worked_in(tmp_path, capsys):  # fmt: skip
    made.make(tmp_path / "rec", before=8, after=2, held=3, times=2)
    (tmp_path / "things.json").write_text(json.dumps(LIST))
    words = {"recording": "rec", "things": "things.json", "store": "store", "out": "out"}  # fmt: skip
    words = [w for k, v in words.items() for w in (f"--{k}", str(tmp_path / v))]
    lots = made.Lots(tries=(((1.06, 0.93, 1.04), (0.008, -0.006, 0.004)),))
    asked = [*words, "--seeds", "1", "--keep", "1", "--workers", "1"]
    assert cli.main(asked, segmenter=made.Colours(), modeller=lots) == 0
    out = tmp_path / "out"
    assert capsys.readouterr().out.strip() == str(out / "reconstruction.json")
    account = json.loads((out / "reconstruction.json").read_text())
    assert set(account["things"]) == {"can", "carton"} and not account["left_out"]
    level = np.array(account["scene_from_recording"])
    assert np.degrees(rigid.angle(level)) < 0.3
    spec = json.loads((out / "spec.json").read_text())
    store = AssetStore(tmp_path / "store")
    for name, sizes in (("can", (60, 60, 90)), ("carton", (120, 80, 60))):
        got = account["things"][name]
        assert np.sort(got["size_mm"]) == pytest.approx(np.sort(sizes), abs=3)
        assert got["fit"]["stands_on"] == "board" and got["fit"]["overlap"] > 0.95
        # What is drawn and what is bumped into are meshes, and no box or cylinder of the simulator's own.
        record = json.loads(store.get(got["asset"], 1 << 20, "the record"))
        (link,) = record["links"]
        assert link["visuals"] and link["geoms"]
        assert {g["type"] for g in link["geoms"]} == {"mesh"}
    assert not spec["bodies"]
    # Where the can was, in the scene.
    (can,) = [a for a in spec["assets"] if a["name"] == "can"]
    assert base.load(json.dumps(spec), store).name == "bench"
    assert np.linalg.norm(rigid.put(level, made.CAN_AT[:3, 3])[:2] - can["pos"][:2]) < 0.004  # fmt: skip
    # The platform's own scene job takes it.
    asked = ["--spec", out / "spec.json", "--out", out / "scene", "--store", tmp_path / "store"]  # fmt: skip
    assert gen.main(list(map(str, asked))) == 0
    audit = json.loads((out / "scene" / "scene.json").read_text())
    assert audit["passed"], audit["audit"]["reasons"]
    # And the recorded gripper takes the can along, tied to it and by friction alone.
    replay = json.loads((out / "replay.json").read_text())
    assert replay["spec_sha256"] == account["spec"]["sha256"]
    for way in ("tied", "friction"):
        assert replay[way]["held_s"] == pytest.approx(2.0, abs=0.05)
        assert replay[way]["carried_s"] > 0.95 * replay[way]["held_s"]
        ends = {p["thing"]: p["end_mm"] for p in replay[way]["places"]}
        assert ends["carton"] < 2 and ends["can"] < 12
