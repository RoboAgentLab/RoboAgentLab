"""LeRobot v3.0 written again as v2.1 (flywheel/v21.py): on hand-written files, so without lerobot; the video cut needs PyAV."""

import json

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from pi_embodied_services.flywheel import cli
from pi_embodied_services.flywheel.v21 import cut_video, to_v21

LENGTHS = [3, 2, 4]


def v30(root, *, stats=True, lengths=LENGTHS):
    """A v3.0 dataset of three episodes, the first two in one file, with one image column."""
    (root / "meta/episodes/chunk-000").mkdir(parents=True)
    (root / "data/chunk-000").mkdir(parents=True)
    column = {"dtype": "float32", "shape": [2], "names": ["x", "y"], "fps": 10}
    number = {"dtype": "int64", "shape": [1], "names": None, "fps": 10}
    info = {
        "codebase_version": "v3.0",
        "robot_type": "toy",
        "fps": 10,
        "splits": {"train": "0:3"},
        "data_files_size_in_mb": 100,
        "data_path": "data/chunk-{chunk_index:03d}/file-{file_index:03d}.parquet",
        "video_path": None,
        "features": {
            "observation.images.top": {
                "dtype": "image",
                "shape": [1, 1, 3],
                "names": None,
            },
            "observation.state": column,
            **{k: number for k in ("frame_index", "episode_index", "task_index")},
        },
    }
    (root / "meta/info.json").write_text(json.dumps(info))
    pq.write_table(
        pa.table({"task_index": [1, 0], "__index_level_0__": ["放下", "pick"]}),
        root / "meta/tasks.parquet",
    )
    of_state = {"_type": "List", "length": 2, "feature": {"_type": "Value"}}
    types = {
        "observation.images.top": {"_type": "Image"},
        "observation.state": of_state,
    }
    note = {b"huggingface": json.dumps({"info": {"features": types}}).encode()}
    rows, at = [], 0
    for e, n in enumerate(lengths):
        table = pa.table(
            {
                "observation.images.top": [
                    {"bytes": f"png{e}{i}".encode(), "path": None} for i in range(n)
                ],
                "observation.state": pa.array(
                    [[e, i] for i in range(n)], pa.list_(pa.float32(), 2)
                ),
                "frame_index": list(range(n)),
                "episode_index": [e] * n,
                "task_index": [e % 2] * n,
            }
        )
        rows.append(table)
        at += n
    for f, part in enumerate((rows[:2], rows[2:])):
        pq.write_table(
            pa.concat_tables(part).replace_schema_metadata(note),
            root / f"data/chunk-000/file-{f:03d}.parquet",
        )
    numbers = {s: [0.5, 1.5] for s in ("min", "max", "mean", "std", "q01")} | {
        "count": [3]
    }
    columns = {}
    for key in info["features"]:
        for s, v in numbers.items():
            if stats or (key, s) != ("observation.state", "std"):
                columns[f"stats/{key}/{s}"] = [v] * 3
    pq.write_table(
        pa.table(
            {
                "episode_index": [0, 1, 2],
                "tasks": [["pick"], ["放下"], ["pick"]],
                "length": LENGTHS,
                "data/chunk_index": [0, 0, 0],
                "data/file_index": [0, 0, 1],
                **columns,
            }
        ),
        root / "meta/episodes/chunk-000/file-000.parquet",
    )
    (root / "meta/stats.json").write_text(
        json.dumps({"observation.state": {"mean": [1, 2], "q01": [0, 0]}})
    )
    (root / "meta/flywheel.json").write_text(
        json.dumps({"codebase_version": "v3.0", "robot": "toy"})
    )
    return root


def lines(path):
    return [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines()]


def test_every_episode_gets_its_own_file_and_the_tables_are_json_lines(
    tmp_path, capsys
):
    src, out = v30(tmp_path / "src"), tmp_path / "out"
    before = {p: p.read_bytes() for p in src.rglob("*") if p.is_file()}
    argv = ["to-v21", str(src), "--output", str(out)]
    argv += ["--rename", "observation.state=state"]
    argv += ["--rename", "observation.images.top=image"]
    assert cli.main(argv) == 0
    told = json.loads(capsys.readouterr().out)
    assert (told["episode_count"], told["frame_count"]) == (3, 9)
    assert {p: p.read_bytes() for p in src.rglob("*") if p.is_file()} == before
    for e, n in enumerate(LENGTHS):
        t = pq.read_table(out / f"data/chunk-000/episode_{e:06d}.parquet")
        assert t["state"].to_pylist() == [[e, i] for i in range(n)]
        assert [r["bytes"] for r in t["image"].to_pylist()] == [
            f"png{e}{i}".encode() for i in range(n)
        ]
        # datasets before 4 knows no List.
        note = json.loads(t.schema.metadata[b"huggingface"])["info"]["features"]
        assert note["state"]["_type"] == "Sequence" and note["state"]["length"] == 2
        assert note["image"] == {"_type": "Image"}
    info = json.loads((out / "meta/info.json").read_text())
    assert info["codebase_version"] == "v2.1"
    assert (info["total_episodes"], info["total_frames"]) == (3, 9)
    assert (info["total_chunks"], info["total_videos"]) == (1, 0)
    assert info["video_path"] is None and "data_files_size_in_mb" not in info
    assert info["features"]["state"] == {
        "dtype": "float32",
        "shape": [2],
        "names": ["x", "y"],
    }
    assert lines(out / "meta/tasks.jsonl") == [
        {"task_index": 0, "task": "pick"},
        {"task_index": 1, "task": "放下"},
    ]
    assert lines(out / "meta/episodes.jsonl")[1] == {
        "episode_index": 1,
        "tasks": ["放下"],
        "length": 2,
    }
    stats = lines(out / "meta/episodes_stats.jsonl")
    assert [s["episode_index"] for s in stats] == [0, 1, 2]
    assert set(stats[0]["stats"]["state"]) == {"min", "max", "mean", "std", "count"}
    assert json.loads((out / "meta/stats.json").read_text()) == {
        "state": {"mean": [1, 2]}
    }
    own = json.loads((out / "meta/flywheel.json").read_text())
    assert (own["codebase_version"], own["converted_from"]) == ("v2.1", "v3.0")
    assert own["renamed"]["observation.state"] == "state"


@pytest.mark.parametrize(
    ("rename", "says"),
    [
        ({"nothing": "x"}, "the dataset's columns are"),
        ({"observation.state": "observation.images.top"}, "two columns the name"),
        ({"observation.state": "index"}, "not a column name"),
        ({"observation.state": "../x"}, "not a column name"),
        ({"observation.state": ""}, "not a column name"),
        ({"episode_index": "e"}, "the dataset's columns are"),
    ],
)
def test_a_rename_that_does_not_fit_is_refused_before_anything_is_written(
    tmp_path, rename, says
):
    src = v30(tmp_path / "src")
    with pytest.raises(ValueError, match=says):
        to_v21(src, tmp_path / "out", rename)
    assert [p.name for p in tmp_path.iterdir()] == ["src"]


def test_what_cannot_be_converted_is_refused(tmp_path):
    src = v30(tmp_path / "src")
    with pytest.raises(ValueError, match="inside the dataset"):
        to_v21(src, src / "out")
    (tmp_path / "there").mkdir()
    with pytest.raises(FileExistsError):
        to_v21(src, tmp_path / "there")
    with pytest.raises(ValueError, match="no LeRobot dataset"):
        to_v21(tmp_path / "there", tmp_path / "out")
    with pytest.raises(ValueError, match="no std of observation.state"):
        to_v21(v30(tmp_path / "b", stats=False), tmp_path / "out")
    # The rows and the episode table disagree.
    with pytest.raises(ValueError, match="1 rows of episode 1, its length is 2"):
        to_v21(v30(tmp_path / "c", lengths=[3, 1, 4]), tmp_path / "out")
    assert not (tmp_path / "out").exists()
    to_v21(src, tmp_path / "v21")
    with pytest.raises(ValueError, match="only v3.0 is converted"):
        to_v21(tmp_path / "v21", tmp_path / "again")


def test_a_video_is_cut_at_its_episodes_without_a_changed_frame(tmp_path):
    av = pytest.importorskip("av")

    def frames(path):
        with av.open(str(path)) as c:
            return [
                (float(f.pts * f.time_base), f.to_ndarray()) for f in c.decode(video=0)
            ]

    # Key frames at 0, 10 and 20, with B frames between them.
    whole = tmp_path / "whole.mp4"
    with av.open(str(whole), "w") as c:
        s = c.add_stream(
            "libx264", rate=10, options={"g": "10", "bf": "2", "sc_threshold": "0"}
        )
        s.width, s.height, s.pix_fmt = 64, 48, "yuv420p"
        for i in range(30):
            image = np.full((48, 64, 3), i * 8, np.uint8)
            c.mux(s.encode(av.VideoFrame.from_ndarray(image, format="rgb24")))
        c.mux(s.encode())
    source = frames(whole)
    for start, n in ((0, 10), (10, 10), (20, 10), (10, 20)):
        cut = tmp_path / f"{start}_{n}.mp4"
        cut_video(whole, cut, start / 10, n, 10)
        got = frames(cut)
        assert [round(t, 6) for t, _ in got] == [i / 10 for i in range(n)]
        for (_, a), (_, b) in zip(got, source[start : start + n], strict=True):
            assert (a == b).all()
    with pytest.raises(ValueError, match="does not start at a key frame"):
        cut_video(whole, tmp_path / "x.mp4", 0.5, 5, 10)
    with pytest.raises(ValueError, match="the episode has 11"):
        cut_video(whole, tmp_path / "y.mp4", 2.0, 11, 10)
