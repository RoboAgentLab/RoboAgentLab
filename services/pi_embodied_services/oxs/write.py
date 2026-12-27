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
"""Writes an OXS-Format v1.0 (Level 1) dataset from the episodes ``record`` left::

    python -m pi_embodied_services.oxs.write --card card.json --out <dataset> <record dir> ...

``card.json`` holds what a record cannot know: ``dataset_id``, ``display_name``, ``affiliation``, ``authors``,
``license``, ``contact_url``, ``source`` (``repo`` and ``commit`` of the environment's code), ``assets`` (rows of the
asset manifest), and optionally ``stack_image`` or ``lock_file`` (a path here; the file goes into the dataset), ``task_ids`` and ``tasks_zh`` by task text, and
``generation_source``. The dataset is one LeRobot v3.0 loads as it is. Its robot is the recorder's: one Panda under
robosuite's OSC_POSE. A record whose session is given (``<record dir>/session.jsonl``, pi's) also fills ``agent.*``.

Needs pyarrow, pandas and PyAV, which the simulator's own environment need not have.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

POSE = ["x", "y", "z", "qw", "qx", "qy", "qz"]
DELTA = ["dx", "dy", "dz", "rx", "ry", "rz"]
#: Everything a reset may draw is in the record's init file, and its actions are the env's own.
VIDEO = "videos/{video_key}/chunk-{chunk_index:03d}/file-{file_index:03d}.mp4"
DATA = "data/chunk-{chunk_index:03d}/file-{file_index:03d}.parquet"


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_session(path: Path) -> dict[str, Any]:
    """The pi session's id, its model and its tool calls (session event id, tool, arguments) in order."""
    out: dict[str, Any] = {"id": None, "model": None, "calls": []}
    for line in path.read_text().splitlines():
        event = json.loads(line)
        if event.get("type") == "session":
            out["id"] = event["id"]
        elif event.get("type") == "model_change":
            out["model"] = f"{event['provider']}/{event['modelId']}"
        elif (
            event.get("type") == "message"
            and event["message"].get("role") == "assistant"
        ):
            content = event["message"].get("content")
            for part in content if isinstance(content, list) else []:
                if part.get("type") == "toolCall":
                    out["calls"].append(
                        (event["id"], part["name"], part.get("arguments") or {})
                    )
    return out


def _frames(path: Path, shape: tuple) -> np.ndarray:
    """The whole frames of a camera's file; the last one can be half written."""
    data = np.memmap(path, np.uint8, "r")
    size = int(np.prod(shape[1:]))
    return data[: len(data) // size * size].reshape(shape)


def load(record: Path) -> list[dict]:
    """The episodes of a record folder that took a step."""
    server = json.loads((record / "server.json").read_text())
    session = (
        read_session(record / "session.jsonl")
        if (record / "session.jsonl").exists()
        else None
    )
    out = []
    for folder in sorted(record.glob("episode_*")):
        if not (folder / "meta.json").exists():
            continue
        meta = json.loads((folder / "meta.json").read_text())
        if not meta["steps"]:
            continue
        with np.load(folder / "steps.npz") as f:
            steps = {k: f[k] for k in f.files}
        shape = (-1, *meta["resolution"], 3)
        frames = {k: _frames(folder / f"{k}.rgb", shape) for k in meta["cameras"]}
        n = meta["steps"]
        # An env killed while it stepped leaves frames past the last call it finished: the record ends at that call.
        frames = {k: v[:n] for k, v in frames.items()}
        if (
            len(steps["actions"]) != n
            or len(steps["state"]) != n + 1
            or any(len(v) != n for v in frames.values())
        ):
            raise ValueError(
                f"{folder}: steps, states and frames do not count the same: the record was cut off"
            )
        out.append(
            dict(
                folder=folder,
                meta=meta,
                steps=steps,
                frames=frames,
                server=server,
                session=session,
            )
        )
    return out


def mapping(meta: dict) -> list[dict]:
    """``control_mapping``: what each stretch of the state and action vectors is."""
    links, controller = meta["links"], meta["controller"]
    if controller["input_type"] != "delta":
        raise ValueError(
            f"only OSC_POSE's delta actions are written, not {controller['input_type']!r}"
        )
    achieved = controller["goal_update_mode"] == "achieved"
    frame = {
        "frame": "base" if controller["input_ref_frame"] == "base" else "env",
        "reference_link": links["base"],
    }

    def pose(field: str, at: list[int], link: str) -> dict:
        return dict(
            path=f"arm.{field}",
            part="arm",
            field=field,
            dim=7,
            state_slice=at,
            action_slice=None,
            unit="m_wxyz",
            source="measured",
            frame="base",
            reference_link=links["base"],
            point_link=link,
        )

    return [
        dict(
            path="arm.joint_pos",
            part="arm",
            field="joint_pos",
            dim=7,
            state_slice=[0, 7],
            action_slice=None,
            unit="rad",
            source="measured",
            joints=meta["joints"],
        ),
        pose("ee_pose", [7, 14], links["hand"]),
        pose("tcp_pose", [14, 21], links["tcp"]),
        dict(
            path="arm.tcp_pose",
            part="arm",
            field="tcp_pose",
            dim=6,
            state_slice=None,
            action_slice=[0, 6],
            unit="m_rotvec",
            mode="delta",
            delta_from="measured" if achieved else "last_command",
            zero_rotation="hold_measured" if achieved else "hold_last_target",
            **frame,
            point_link=links["tcp"],
        ),
        dict(
            path="gripper.joint_pos",
            part="gripper",
            field="joint_pos",
            dim=2,
            state_slice=[21, 23],
            action_slice=None,
            unit="m",
            source="measured",
            joints=meta["fingers"],
        ),
        dict(
            path="gripper.gripper_pos",
            part="gripper",
            field="gripper_pos",
            dim=1,
            state_slice=None,
            action_slice=[6, 7],
            unit="normalized",
            mode="absolute",
            joints=meta["fingers"],
        ),
    ]


def embodiment(meta: dict, rows: list[dict]) -> dict:
    controller, hz = meta["controller"], meta["control_hz"]
    height, width = meta["resolution"]
    cameras = {
        k: dict(
            mount_link=c["link"],
            resolution=[height, width],
            fps=int(hz),
            intrinsics=c["intrinsics"],
            extrinsics=c["pose"],
        )
        for k, c in meta["cameras"].items()
    }
    params = {
        k: controller[k]
        for k in (
            "kp",
            "kd",
            "input_range",
            "output_min",
            "output_max",
            "goal_update_mode",
        )
    }
    parts = dict(
        arm=dict(joint_dim=7, control_dim=6), gripper=dict(joint_dim=2, control_dim=1)
    )
    return dict(
        robot_spec=dict(
            robot_name="franka_panda",
            is_mobile=False,
            base_link=meta["links"]["base"],
            parts=parts,
        ),
        control_mapping=rows,
        controllers=dict(osc_pose=dict(type="osc_pose", control_hz=hz, params=params)),
        camera_spec=cameras,
    )


def _video(path: Path, clips: list[np.ndarray], fps: int) -> None:
    import av

    path.parent.mkdir(parents=True)
    height, width = clips[0].shape[1:3]
    with av.open(str(path), "w") as out:
        stream = out.add_stream("libx264", rate=fps)
        codec = stream.codec_context
        codec.width, codec.height, codec.pix_fmt = width, height, "yuv420p"
        codec.options = {"crf": "18", "g": "2"}
        for clip in clips:
            for image in clip:
                for packet in stream.encode(
                    av.VideoFrame.from_ndarray(
                        np.ascontiguousarray(image), format="rgb24"
                    )
                ):
                    out.mux(packet)
        for packet in stream.encode():
            out.mux(packet)


def _stats(values: np.ndarray, axes: int | tuple = 0) -> dict:
    return {
        q: getattr(values.astype(np.float64), q)(axes)
        for q in ("min", "max", "mean", "std")
    }


def write(records: list[Path], card: dict, root: Path) -> dict:
    """The dataset at ``root`` (which must not exist); its card."""
    import pandas as pd
    import pyarrow as pa
    import pyarrow.parquet as pq

    episodes = [e for r in records for e in load(r)]
    if not episodes:
        raise ValueError("no episode with a step in these records")
    first = episodes[0]["meta"]
    fps, rows = int(first["control_hz"]), mapping(first)
    if fps != first["control_hz"]:
        raise ValueError(
            f"LeRobot needs a whole number of frames a second, not {first['control_hz']}"
        )
    for e in episodes:
        same = (
            "resolution",
            "control_hz",
            "physics_dt",
            "versions",
            "controller",
            "links",
            "joints",
            "fingers",
        )
        if any(e["meta"][k] != first[k] for k in same):
            raise ValueError(
                f"{e['folder']}: another robot, controller or version: write it as its own dataset"
            )
    root.mkdir(parents=True)
    counts = [e["meta"]["steps"] for e in episodes]
    total = sum(counts)
    texts = list(dict.fromkeys(e["server"]["language"] for e in episodes))

    def join(key: str) -> np.ndarray:
        return np.concatenate([e["steps"][key][:n] for e, n in zip(episodes, counts)])

    def put(path: str, columns: dict) -> None:
        (root / path).parent.mkdir(parents=True, exist_ok=True)
        pq.write_table(pa.table(columns), root / path)

    # data/ and videos/
    native, controller = join("actions"), first["controller"]
    low, high = controller["input_range"]
    out_low, out_high = (
        np.array(controller["output_min"]),
        np.array(controller["output_max"]),
    )
    moved = (np.clip(native[:, :6], low, high) - low) / (high - low) * (
        out_high - out_low
    ) + out_low
    action = np.concatenate(
        [moved, (1 - np.clip(native[:, 6:], -1, 1)) / 2], 1
    )  # robosuite closes on +1
    state = np.concatenate([join(k) for k in ("joint_pos", "ee", "tcp", "finger")], 1)
    last = np.zeros(total, bool)
    last[np.cumsum(counts) - 1] = True
    success = join("success").astype(bool)
    frame = np.concatenate([np.arange(n) for n in counts])
    columns = {
        "observation.state": state.astype(np.float32),
        "action": action.astype(np.float32),
        "native_action": native,
        "next.reward": join("reward").astype(np.float32),
        "next.terminated": last & success,
        "next.truncated": last & ~success,
        "next.done": last,
        "next.success": success,
        "timestamp": (frame / fps).astype(np.float32),
        "frame_index": frame,
        "episode_index": np.repeat(np.arange(len(counts)), counts),
        "index": np.arange(total),
        "task_index": np.repeat(
            [texts.index(e["server"]["language"]) for e in episodes], counts
        ),
    }
    names: dict[str, list[str]] = {"observation.state": [], "action": []}
    for row in rows:
        key = "observation.state" if row["state_slice"] else "action"
        axes = (
            row["joints"]
            if row["dim"] == len(row.get("joints", []))
            else {7: POSE, 6: DELTA, 1: ["0"]}[row["dim"]]
        )
        names[key] += [f"{row['path']}.{a}" for a in axes]
    names["native_action"] = names["action"]
    features = {
        k: dict(
            dtype=str(v.dtype),
            shape=[1] if v.ndim == 1 else [v.shape[1]],
            names=names.get(k),
        )
        for k, v in columns.items()
    }
    put(
        DATA.format(chunk_index=0, file_index=0),
        {
            k: pa.array(v)
            if v.ndim == 1
            else pa.FixedSizeListArray.from_arrays(pa.array(v.reshape(-1)), v.shape[1])
            for k, v in columns.items()
        },
    )
    stats = {
        k: {q: np.atleast_1d(s).tolist() for q, s in _stats(v).items()}
        | {"count": [total]}
        for k, v in columns.items()
    }
    height, width = first["resolution"]
    for name in first["cameras"]:
        key = f"observation.images.{name}"
        clips = [e["frames"][name] for e in episodes]
        _video(
            root / VIDEO.format(video_key=key, chunk_index=0, file_index=0), clips, fps
        )
        features[key] = dict(
            dtype="video",
            shape=[height, width, 3],
            names=["height", "width", "channels"],
        )
        some = np.concatenate([c[::8] for c in clips]) / 255
        stats[key] = {
            q: s.reshape(3, 1, 1).tolist() for q, s in _stats(some, (0, 1, 2)).items()
        } | {"count": [len(some)]}

    # meta/
    (root / "meta/init_states").mkdir(parents=True)
    (root / "meta/assets").mkdir()

    def dump(path: str, value: Any) -> None:
        (root / path).write_text(json.dumps(value, ensure_ascii=False, indent=1))

    dump(
        "meta/info.json",
        dict(
            codebase_version="v3.0",
            robot_type="franka_panda",
            fps=fps,
            total_episodes=len(episodes),
            total_frames=total,
            total_tasks=len(texts),
            chunks_size=1000,
            data_files_size_in_mb=100,
            video_files_size_in_mb=200,
            data_path=DATA,
            video_path=VIDEO,
            splits={"train": f"0:{len(episodes)}"},
            features=features,
        ),
    )
    dump("meta/stats.json", stats)
    dump("meta/assets/manifest.json", card["assets"])
    manifest = dict(
        path="meta/assets/manifest.json",
        sha256=sha256(root / "meta/assets/manifest.json"),
    )
    engine = dict(name="MuJoCo", version=first["versions"]["mujoco"])
    framework = dict(name="robosuite", version=first["versions"]["robosuite"])
    renderer = dict(name="MuJoCo", version=engine["version"])
    stack = {k: card[k] for k in ("stack_image",) if k in card}
    if "lock_file" in card:
        kept = f"meta/assets/{Path(card['lock_file']).name}"
        (root / kept).write_bytes(Path(card["lock_file"]).read_bytes())
        stack["lock_file"] = dict(path=kept, sha256=sha256(root / kept))
    profile = dict(
        framework=framework,
        physics=engine,
        renderer=renderer,
        source=card["source"],
        **stack,
        physics_dt_s=first["physics_dt"],
        decimation=round(1 / fps / first["physics_dt"]),
        control_hz=fps,
        record_stride=1,
        asset_manifest=manifest,
        determinism="unknown",
    )
    dump(
        "meta/episode_metadata.json",
        dict(
            embodiments={"libero_panda": embodiment(first, rows)},
            sim_profiles={"libero": profile},
        ),
    )
    ids = card.get("task_ids", {})
    pd.DataFrame(
        dict(
            task_index=range(len(texts)),
            task_zh=[card.get("tasks_zh", {}).get(t) for t in texts],
            task_id=[ids.get(t) for t in texts],
        ),
        index=pd.Index(texts, name="task"),
    ).to_parquet(root / "meta/tasks.parquet")
    located = all(a.get("sha256") or a.get("revision") for a in card["assets"])
    complete = bool(stack) and located and bool(card["source"].get("commit"))
    table, turns, at = [], [], 0
    poses: dict[str, list] = {
        k: [] for k in ("episode_index", "frame_index", "object_id", "pose", "vel")
    }
    touching: dict[str, list] = {
        k: []
        for k in ("episode_index", "frame_index", "body_a", "body_b", "force_norm")
    }
    states: dict[str, list] = {
        k: [] for k in ("episode_index", "frame_index", "sim_state")
    }
    for i, (e, n) in enumerate(zip(episodes, counts)):
        init = f"meta/init_states/{i:06d}.npz"
        (root / init).write_bytes((e["folder"] / "init.npz").read_bytes())
        text, steps, session = e["server"]["language"], e["steps"], e["session"]
        row = {
            "episode_index": i,
            "length": n,
            "tasks": [text],
            "dataset_from_index": at,
            "dataset_to_index": at + n,
            "data/chunk_index": 0,
            "data/file_index": 0,
            "meta/episodes/chunk_index": 0,
            "meta/episodes/file_index": 0,
        }
        for name in first["cameras"]:
            v = f"videos/observation.images.{name}"
            row |= {
                f"{v}/chunk_index": 0,
                f"{v}/file_index": 0,
                f"{v}/from_timestamp": at / fps,
                f"{v}/to_timestamp": (at + n) / fps,
            }
        row |= {
            "split": "train",
            "embodiment_id": "libero_panda",
            "controller_id": "osc_pose",
            "sim_profile_id": "libero",
            "scene_id": ids.get(text),
            "task_id": ids.get(text),
            "sim_repro.status": "complete" if complete else "partial",
            "sim_repro.seed": e["server"]["seed"],
            "sim_repro.init_state": init,
            "sim_repro.init_state_sha256": sha256(root / init),
            # Solved at some step: LIBERO's own rule, which latches.
            "verification.success": bool(steps["success"].any()),
            "verification.success_by": "simulator",
            "verification.success_metric": "LIBERO check_success, at any step",
            "verification.return": float(steps["reward"].sum()),
            "generation_source": card.get("generation_source", "agent"),
            "agent.session_id": session and session["id"],
            "agent.harness": session and "RoboAgentLab",
            "agent.model": session and session["model"],
            "agent.session_uri": None,
        }
        table.append(row)
        at += n
        calls = list(session["calls"]) if session else []
        for j, turn in enumerate(e["meta"]["turns"]):
            # The session's calls in order, by name and arguments; one that took no step has no turn and is passed
            # over. A turn no call answers to (a program of the harness's own) keeps no event.
            tool, event = turn["name"].split(".", 1)[1], None
            given = json.loads(turn["arguments"])
            for k, (event_id, name, asked) in enumerate(calls):
                same = all(given[a] == v for a, v in asked.items() if a in given)
                if same and (name == tool or (tool == "run" and name == "run_code")):
                    event, calls = event_id, calls[k + 1 :]
                    break
            turns.append(
                dict(
                    episode_index=i,
                    turn_index=j,
                    start_frame=turn["start"],
                    end_frame=turn["end"],
                    tool_name=tool,
                    arguments_json=turn["arguments"],
                    session_event_id=event,
                )
            )
        for t in range(n + 1):  # and after the last step
            states["episode_index"].append(i)
            states["frame_index"].append(t)
            states["sim_state"].append(steps["state"][t].tolist())
            for j, name in enumerate(e["meta"]["objects"]):
                values = (
                    i,
                    t,
                    name,
                    steps["object_pose"][t, j].tolist(),
                    steps["object_vel"][t, j].tolist(),
                )
                for key, v in zip(poses, values):
                    poses[key].append(v)
            for pair in e["meta"]["contacts"][t]:
                for key, v in zip(touching, (i, t, *pair)):
                    touching[key].append(v)
    (root / "meta/episodes/chunk-000").mkdir(parents=True)
    pd.DataFrame(table).to_parquet(
        root / "meta/episodes/chunk-000/file-000.parquet", index=False
    )
    for name, part in (("objects", poses), ("contacts", touching), ("states", states)):
        put(f"privileged/{name}/chunk-000/file-000.parquet", part)
    capabilities = ["privileged"] + (["reproducible"] if complete else [])
    present = [
        "rgb",
        "joint_pos",
        "ee_pose",
        "tcp_pose",
        "privileged_objects",
        "privileged_contacts",
        "privileged_states",
    ]
    if turns:
        (root / "meta/annotations").mkdir()
        pd.DataFrame(turns).to_parquet(
            root / "meta/annotations/agent_turns.parquet", index=False
        )
        capabilities.append("annotations")
        present.append("agent_turns")
    if all(e["session"] for e in episodes):
        capabilities.append("agent_session")
    now = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    keep = (
        "dataset_id",
        "display_name",
        "affiliation",
        "authors",
        "license",
        "contact_url",
    )
    done = dict(
        schema_version="OXS-Format-v1.0",
        **{k: card[k] for k in keep},
        dataset_version="0.1.0",
        stage="2_schema_check",
        filed_at=now,
        updated_at=now,
        access_tier=card.get("access_tier", "open"),
        sim_frameworks=[framework],
        physics_simulators=[engine],
        render_engines=[renderer],
        domain_categories=["manipulation"],
        embodiment_types=["single_arm"],
        generation_sources=[card.get("generation_source", "agent")],
        compliance_level="level_1",
        capabilities=capabilities,
        statistics=dict(
            total_episodes=len(episodes),
            total_frames=total,
            total_duration_hours=total / fps / 3600,
            success_rate=float(np.mean([r["verification.success"] for r in table])),
            modalities_present=present,
        ),
    )
    dump("meta/dataset_card.json", done)
    checksums(root)
    return done


def checksums(root: Path) -> None:
    listed = root / "meta/checksums.sha256"
    files = sorted(p for p in root.rglob("*") if p.is_file() and p != listed)
    listed.write_text("".join(f"{sha256(p)}  {p.relative_to(root)}\n" for p in files))


def verified(root: Path, results: list[dict], engine: str) -> None:
    """Writes what ``replay`` found into the dataset: ``verification.replay_*`` and, when every episode was replayed,
    the ``replay_verified`` capability."""
    import pandas as pd

    path = root / "meta/episodes/chunk-000/file-000.parquet"
    table = pd.read_parquet(path)
    by = {r["episode"]: r for r in results}
    if set(by) != set(table["episode_index"]):
        raise ValueError("not every episode was replayed")
    order = [by[i] for i in table["episode_index"]]
    table["verification.replay_verified"] = [r["verified"] for r in order]
    table["verification.replay_state_error"] = [r["state_error"] for r in order]
    table["verification.replay_mode"] = "same_stack"
    table["verification.replay_engine"] = engine
    table.to_parquet(path, index=False)
    path = root / "meta/dataset_card.json"
    card = json.loads(path.read_text())
    if "replay_verified" not in card["capabilities"]:
        card["capabilities"].append("replay_verified")
    path.write_text(json.dumps(card, ensure_ascii=False, indent=1))
    checksums(root)


def replay_inputs(root: Path, out: Path) -> None:
    """The dataset's episodes as ``replay`` reads them, with numpy alone."""
    import av
    import pandas as pd

    data = pd.read_parquet(root / "data")
    states = pd.read_parquet(root / "privileged/states")
    table = pd.read_parquet(root / "meta/episodes")
    out.mkdir(parents=True)
    for _, row in table.iterrows():
        i = row["episode_index"]
        mine = data[data["episode_index"] == i].sort_values("frame_index")
        rows = states[states["episode_index"] == i].sort_values("frame_index")
        # One recorded picture is enough to see that the scene is the same one.
        with av.open(
            str(
                root
                / VIDEO.format(
                    video_key="observation.images.agentview",
                    chunk_index=0,
                    file_index=0,
                )
            )
        ) as v:
            for k, frame in enumerate(v.decode(video=0)):
                if k == row["dataset_from_index"]:
                    picture = frame.to_ndarray(format="rgb24")
                    break
        np.savez(
            out / f"{i:06d}.npz",
            actions=np.stack(mine["native_action"].to_numpy()),
            picture=picture,
            success=mine["next.success"].to_numpy(),
            state=np.stack(rows["sim_state"].to_numpy()),
        )
        (out / f"{i:06d}.init.npz").write_bytes(
            (root / row["sim_repro.init_state"]).read_bytes()
        )


def main() -> None:
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument(
        "records",
        nargs="*",
        type=Path,
        help="record folders (an env server's --record-dir)",
    )
    p.add_argument("--card", type=Path, help="JSON with what the records do not know")
    p.add_argument(
        "--out",
        type=Path,
        required=True,
        help="the dataset to write, or --replay-inputs' folder",
    )
    p.add_argument(
        "--replay-inputs",
        type=Path,
        metavar="DATASET",
        help="write what `replay` reads instead",
    )
    p.add_argument(
        "--replayed",
        type=Path,
        metavar="JSON",
        help="put `replay`'s results into the dataset at --out",
    )
    args = p.parse_args()
    if args.replay_inputs:
        replay_inputs(args.replay_inputs, args.out)
    elif args.replayed:
        found = json.loads(args.replayed.read_text())
        verified(args.out, found["episodes"], found["engine"])
    else:
        if not args.card or not args.records:
            p.error("a dataset needs --card and at least one record folder")
        done = write(args.records, json.loads(args.card.read_text()), args.out)
        print(json.dumps(done["statistics"]))


if __name__ == "__main__":
    main()
