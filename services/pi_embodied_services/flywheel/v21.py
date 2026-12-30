"""A LeRobot v3.0 dataset written again as v2.1, for programs that read only that layout (RLinf's VLA fine-tuning).

v3.0 puts many episodes into one Parquet file and one mp4 per camera, and its tables into Parquet; v2.1 has one file
of each per episode and its tables as JSON lines. LeRobot converts v2.1 to v3.0 (``convert_dataset_v21_to_v30.py``)
and not back. Here every number is the source's: rows are cut out by the source's own episode bounds, images stay the
bytes they are, and a video's packets are copied, not encoded again.

A video can be cut without encoding only where an episode starts at a key frame. LeRobot's recorder and its converter
join whole episodes, so theirs do; one that does not is refused.

``rename`` gives columns the names a training configuration reads (RLinf's LIBERO one: ``image``, ``state``,
``actions``). It changes names only: whether a state means what the configuration takes it to mean is for the user to
know.
"""

from __future__ import annotations

import json
import os
from collections.abc import Iterator
from pathlib import Path
from typing import Any

V21, V30 = "v2.1", "v3.0"
CHUNK = 1000
DATA = "data/chunk-{episode_chunk:03d}/episode_{episode_index:06d}.parquet"
VIDEO = "videos/chunk-{episode_chunk:03d}/{video_key}/episode_{episode_index:06d}.mp4"
#: The statistics v2.1 has; v3.0's quantiles have no place there.
STATS = ("min", "max", "mean", "std", "count")
#: The columns every LeRobot dataset has under these names.
FIXED = ("timestamp", "frame_index", "episode_index", "index", "task_index")


def _legacy_types(value: Any) -> Any:
    """The ``datasets`` feature table with the list type its older releases know (4 writes ``List``)."""
    if isinstance(value, dict):
        out = {k: _legacy_types(v) for k, v in value.items()}
        return {**out, "_type": "Sequence"} if out.get("_type") == "List" else out
    return value


def _schema(schema: Any, names: dict[str, str]) -> Any:
    """``schema`` with its columns renamed, in ``datasets``' own table too, and without pandas' note."""
    import pyarrow as pa

    given = schema.metadata or {}
    metadata = {}
    if b"huggingface" in given:
        table = json.loads(given[b"huggingface"])
        features = table.get("info", {}).get("features", {})
        features = {names.get(k, k): _legacy_types(v) for k, v in features.items()}
        metadata[b"huggingface"] = json.dumps({"info": {"features": features}}).encode()
    fields = [f.with_name(names.get(f.name, f.name)) for f in schema]
    return pa.schema(fields, metadata=metadata or None)


def _names(features: dict[str, Any], rename: dict[str, str]) -> dict[str, str]:
    for old, new in rename.items():
        if old not in features or old in FIXED:
            has = ", ".join(k for k in features if k not in FIXED)
            raise ValueError(f"--rename {old}: the dataset's columns are {has}")
        # A name is a directory of the videos too.
        if not new or "/" in new or new.startswith(".") or new in FIXED:
            raise ValueError(f"--rename {old}={new}: not a column name")
    after = [rename.get(k, k) for k in features]
    twice = sorted({n for n in after if after.count(n) > 1})
    if twice:
        raise ValueError(f"--rename gives two columns the name {', '.join(twice)}")
    return rename


def _episodes(root: Path) -> list[dict[str, Any]]:
    import pyarrow.parquet as pq

    rows = []
    for path in sorted((root / "meta" / "episodes").glob("*/*.parquet")):
        rows += pq.read_table(path).to_pylist()
    rows.sort(key=lambda r: r["episode_index"])
    if not rows or [r["episode_index"] for r in rows] != list(range(len(rows))):
        raise ValueError(
            f"{root}: its episodes are not numbered 0, 1, 2, ... without a gap"
        )
    return rows


def _tasks(root: Path) -> list[dict[str, Any]]:
    import pyarrow.parquet as pq

    table = pq.read_table(root / "meta" / "tasks.parquet")
    # The task is the index of a pandas frame: its column has the index's name, or pandas' own for none.
    column = next(
        (c for c in ("task", "__index_level_0__") if c in table.column_names), None
    )
    if column is None:
        raise ValueError(f"{root}/meta/tasks.parquet has no column of tasks")
    rows = zip(table["task_index"].to_pylist(), table[column].to_pylist(), strict=True)
    return [{"task_index": i, "task": t} for i, t in sorted(rows)]


def _stats(episode: dict[str, Any], features: dict[str, Any], names: dict[str, str]):
    out: dict[str, dict[str, Any]] = {}
    for key in features:
        given = {s: episode.get(f"stats/{key}/{s}") for s in STATS}
        if all(v is not None for v in given.values()):
            out[names.get(key, key)] = given
        elif features[key]["dtype"] != "string":
            missing = ", ".join(s for s, v in given.items() if v is None)
            raise ValueError(
                f"episode {episode['episode_index']} has no {missing} of {key}: v2.1 needs every episode's statistics"
            )
    return out


def cut_video(
    source: Path, target: Path, start: float, frames: int, fps: float
) -> None:
    """The ``frames`` frames of ``source`` from ``start`` seconds on, their packets copied, as a video that starts at 0."""
    import av

    target.parent.mkdir(parents=True, exist_ok=True)
    with av.open(str(source)) as src, av.open(str(target), "w") as dst:
        stream = src.streams.video[0]
        base = stream.time_base
        out = dst.add_stream_from_template(stream, opaque=True)
        first = round(start / base)
        # Half a frame of tolerance: the bounds are seconds, the packets whole ticks.
        slack = 0.5 / fps / float(base)
        end = first + frames / fps / float(base)
        src.seek(max(0, first), stream=stream, backward=True)
        count, origin = 0, None
        for packet in src.demux(stream):
            if packet.pts is None or packet.pts < first - slack:
                continue
            if packet.pts >= end - slack:
                # Packets come in decoding order: a later one may still be shown earlier.
                if packet.dts is not None and packet.dts >= end - slack:
                    break
                continue
            if origin is None:
                if not packet.is_keyframe:
                    raise ValueError(
                        f"{source.name}: the episode at {start:.3f} s does not start at a key frame, so it cannot "
                        "be cut out without encoding it again"
                    )
                origin = packet.pts
            packet.pts -= origin
            if packet.dts is not None:
                packet.dts -= origin
            packet.stream = out
            dst.mux(packet)
            count += 1
    if count != frames:
        raise ValueError(
            f"{source.name}: {count} frames from {start:.3f} s on, the episode has {frames}"
        )


def _rows(root: Path, info: dict[str, Any], episodes: list[dict]) -> Iterator[Any]:
    """Each episode's rows, one data file in memory at a time."""
    import pyarrow.compute as pc
    import pyarrow.parquet as pq

    held, table = None, None
    for e in episodes:
        path = root / info["data_path"].format(
            chunk_index=e["data/chunk_index"], file_index=e["data/file_index"]
        )
        if path != held:
            held, table = path, pq.read_table(path)
        rows = table.filter(pc.equal(table["episode_index"], e["episode_index"]))
        if rows.num_rows != e["length"]:
            raise ValueError(
                f"{path}: {rows.num_rows} rows of episode {e['episode_index']}, its length is {e['length']}"
            )
        if rows["frame_index"].to_pylist() != list(range(e["length"])):
            raise ValueError(
                f"{path}: the frames of episode {e['episode_index']} are not in order"
            )
        yield rows


def _jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    text = "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)
    path.write_text(text, encoding="utf-8")


def to_v21(
    dataset: Path | str, output: Path | str, rename: dict[str, str] | None = None
) -> dict[str, Any]:
    """Write the v3.0 dataset at ``dataset`` to the new directory ``output`` as v2.1; the source is only read."""
    import pyarrow.parquet as pq

    root = Path(dataset).expanduser().resolve()
    target = Path(output).expanduser().resolve()
    partial = target.with_name(f"{target.name}.partial")
    try:
        info = json.loads((root / "meta" / "info.json").read_text(encoding="utf-8"))
    except FileNotFoundError:
        raise ValueError(f"{root} is no LeRobot dataset: no meta/info.json") from None
    if info.get("codebase_version") != V30:
        raise ValueError(
            f"{root} is LeRobot {info.get('codebase_version')}: only {V30} is converted"
        )
    if target.exists() or partial.exists():
        raise FileExistsError(f"{target} (or its .partial) already exists")
    if target.is_relative_to(root):
        raise ValueError("the output lies inside the dataset")
    features, fps = info["features"], info["fps"]
    names = _names(features, rename or {})
    videos = [k for k, f in features.items() if f["dtype"] == "video"]
    episodes, tasks = _episodes(root), _tasks(root)
    # Everything that can be refused without reading a frame is, before anything is written.
    stats = [_stats(e, features, names) for e in episodes]

    (partial / "meta").mkdir(parents=True)
    for e, rows in zip(episodes, _rows(root, info, episodes), strict=True):
        i = e["episode_index"]
        path = partial / DATA.format(episode_chunk=i // CHUNK, episode_index=i)
        path.parent.mkdir(parents=True, exist_ok=True)
        schema = _schema(rows.schema, names)
        pq.write_table(rows.rename_columns(schema.names).cast(schema), path)
        for key in videos:
            source = root / info["video_path"].format(
                video_key=key,
                chunk_index=e[f"videos/{key}/chunk_index"],
                file_index=e[f"videos/{key}/file_index"],
            )
            cut = VIDEO.format(
                episode_chunk=i // CHUNK,
                video_key=names.get(key, key),
                episode_index=i,
            )
            cut_video(
                source,
                partial / cut,
                e[f"videos/{key}/from_timestamp"],
                e["length"],
                fps,
            )

    def feature(f: dict[str, Any]) -> dict[str, Any]:
        # v3.0 writes the rate beside every column; v2.1 has it in a video's own table alone.
        return {k: v for k, v in f.items() if k != "fps" or f["dtype"] == "video"}

    frames = sum(e["length"] for e in episodes)
    told = {
        "codebase_version": V21,
        "robot_type": info.get("robot_type"),
        "total_episodes": len(episodes),
        "total_frames": frames,
        "total_tasks": len(tasks),
        "total_videos": len(videos) * len(episodes),
        "total_chunks": (len(episodes) - 1) // CHUNK + 1,
        "chunks_size": CHUNK,
        "fps": fps,
        "splits": info.get("splits") or {"train": f"0:{len(episodes)}"},
        "data_path": DATA,
        "video_path": VIDEO if videos else None,
        "features": {names.get(k, k): feature(f) for k, f in features.items()},
    }
    meta = partial / "meta"
    (meta / "info.json").write_text(json.dumps(told, indent=4) + "\n", encoding="utf-8")
    _jsonl(meta / "tasks.jsonl", tasks)
    _jsonl(
        meta / "episodes.jsonl",
        [{k: e[k] for k in ("episode_index", "tasks", "length")} for e in episodes],
    )
    _jsonl(
        meta / "episodes_stats.jsonl",
        [{"episode_index": i, "stats": s} for i, s in enumerate(stats)],
    )
    whole = root / "meta" / "stats.json"
    if whole.exists():
        given = json.loads(whole.read_text(encoding="utf-8"))
        kept = {
            names.get(k, k): {s: v[s] for s in STATS if s in v}
            for k, v in given.items()
        }
        (meta / "stats.json").write_text(
            json.dumps(kept, indent=4) + "\n", encoding="utf-8"
        )
    own = root / "meta" / "flywheel.json"
    if own.exists():
        manifest = json.loads(own.read_text(encoding="utf-8"))
        manifest |= {"codebase_version": V21, "converted_from": V30}
        if names:
            manifest["renamed"] = names
        (meta / "flywheel.json").write_text(
            json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
    os.replace(partial, target)
    return {
        "dataset_path": str(target),
        "codebase_version": V21,
        "episode_count": len(episodes),
        "frame_count": frames,
        "columns": [names.get(k, k) for k in features],
    }
