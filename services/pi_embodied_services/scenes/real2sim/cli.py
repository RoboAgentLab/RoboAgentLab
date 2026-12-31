"""The reconstruction job (``infra/real2sim``): a recording in, a scene out, stage by stage.

    python -m pi_embodied_services.scenes.real2sim --recording <dir> --things <list.json> --store <dir> --out <dir>
        [--corrections <file.json>] [--sam3 <url>] [--sam3d <url>] [--gripper <name>=<gripper.json>]... [--until <stage>] [--again <stage>]
        [--rounds 1] [--seeds 2] [--keep 2] [--device cpu|cuda] [--workers 2] [--patience 1.0]

    stage       what it makes                                              with
    outlines    which pixels show which thing, and who held what when      SAM 3
    shapes      the meshes each thing may have, ranked by the pictures     SAM 3, SAM 3D Objects
    place       the one that fits, where it stood, and where the board is
    track       where everything was in every picture
    colliders   each thing as convex pieces                                CoACD
    room        what stands around the things, as slabs and pieces         SAM 3, CoACD
    scene       spec.json and reconstruction.json                          MuJoCo
    replay      the recorded grippers once more, in the scene: replay.json MuJoCo

``capture.py`` states the recording's format, ``things.py`` that of the list, and ``corrections.py`` that of what is known better than the list
and the stages: things to add or to leave out, other words for them, who had what when. ``--store`` is the asset store the records and meshes go
to, and which ``scenes.gen`` then needs with the spec. ``--sam3`` and ``--sam3d`` are the services ``components/sam3_server.py`` and
``components/sam3d_server.py``; each is only asked by the stages that name it above.

``<out>`` keeps what every stage made under ``stages/``, and one that is there is not made again: a run that was stopped goes on where it
was, on another machine too. ``--until`` ends after a stage. ``--again`` makes a stage and all after it anew. A folder of another recording
or of one whose files have changed, of another list, other corrections or other options is refused. With more ``--rounds`` the first three stages are gone through again (as ``outlines-2`` and so
on), now that the things' own shapes tell them from their like beside them; what is seen as before keeps its shapes.

``--gripper`` gives a model for the replay (``verify.py`` states its format); a gripper without one is its two pads. A replay by another
model than this run's is made anew. ``--device cuda`` draws
through nvdiffrast, in one process whatever ``--workers`` says. ``--patience`` gives CoACD that many times as long
for each cut as it has: some seconds of two processors, whatever else they do.

Exit 0 when the last stage asked for is done, and the path of what it made is the last line printed; 4 when the recording, the list, the
corrections or the scene is refused; 1 on anything else. The reason is the last line of stderr.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import shutil
import sys
import time
from collections.abc import Callable
from importlib import metadata
from pathlib import Path

import numpy as np

from pi_embodied_services.scenes import spec as base
from pi_embodied_services.scenes.asset_store import AssetStore
from pi_embodied_services.scenes.gen import EXIT_REFUSED
from pi_embodied_services.scenes.real2sim import (
    collide,
    corrections,
    cutouts,
    ground,
    kept,
    outlines,
    place,
    render,
    rigid,
    scene,
    shapes,
    surroundings,
    verify,
)
from pi_embodied_services.scenes.real2sim import things as listed
from pi_embodied_services.scenes.real2sim import track as tracks
from pi_embodied_services.scenes.real2sim.capture import Recording, span
from pi_embodied_services.scenes.real2sim.collide import Collider
from pi_embodied_services.scenes.real2sim.crew import each
from pi_embodied_services.scenes.real2sim.outlines import Outlines
from pi_embodied_services.scenes.real2sim.place import Placing
from pi_embodied_services.scenes.real2sim.placed import Placed
from pi_embodied_services.scenes.real2sim.segment import Segmenter
from pi_embodied_services.scenes.real2sim.shapes import Candidate, Modeller
from pi_embodied_services.scenes.real2sim.things import Thing
from pi_embodied_services.scenes.real2sim.track import Track
from pi_embodied_services.scenes.spec import SpecError
from pi_embodied_services.utils.sam3_segment import Sam3

logger = logging.getLogger("scenes.real2sim")

FORMAT = 1
SAM3, SAM3D = "http://127.0.0.1:18300", "http://127.0.0.1:18930"
#: Gone through once for each round, and then the others.
ROUND = ("outlines", "shapes", "place")
AFTER = ("track", "colliders", "room", "scene", "replay")
#: A thing is known to the next round by its shape when that fills this share of its outlines, in so many pictures.
KNOWN, KNOWN_BY = 0.75, 3
#: Two cut-outs that have this much of their outline in common are the same.
SAME = 0.93
#: The options a scene depends on.
OPTIONS = ("rounds", "seeds", "keep", "patience")


class Job:
    """One run and its folder."""

    def __init__(self, args, segmenter: Segmenter, modeller: Modeller):
        self.args, self.segmenter, self.modeller = args, segmenter, modeller
        self.out, self.stages = Path(args.out), Path(args.out) / "stages"
        self.recording = Recording.load(args.recording)
        self.list = Path(args.things).read_bytes()
        self.things = listed.parse(self.list)
        self.said = corrections.read(args.corrections) if args.corrections else None
        known = corrections.parse(self.said) if self.said else corrections.Corrections()
        self.things = known.of(self.things, self.recording)
        self.known = known.during(span(self.recording))
        self.hands = self._hands()
        self.drawer = render.drawer(args.device)
        # The graphics card's drawer stays in this process, and with it what draws.
        self.drawers = 1 if args.device == "cuda" else args.workers
        self.order = [_named(s, n) for n in range(1, args.rounds + 1) for s in ROUND] + list(AFTER)  # fmt: skip
        for option in ("until", "again"):
            if (stage := getattr(args, option)) not in (None, *self.order):
                raise ValueError(f"--{option} {stage} is none of {', '.join(self.order)}")  # fmt: skip
        self._claim()

    def _hands(self) -> dict[str, verify.Hand]:
        """The models given for the recording's grippers."""
        hands, known = {}, self.recording.grippers
        for given in self.args.gripper or ():
            name, _, path = given.partition("=")
            if name not in known or not path:
                raise ValueError(f"--gripper {given}: name one of the recording's grippers and its file, as {next(iter(known), 'right')}=gripper.json")  # fmt: skip
            hands[name] = verify.load(path)
        return hands

    def _claim(self) -> None:
        """The folder is this run's, or none's yet, and holds nothing of what is to be made again."""
        mine = {"recording": self.recording.sha256, "files": self.recording.files()}
        mine["things"] = hashlib.sha256(self.list).hexdigest()
        mine["corrections"] = self.said and hashlib.sha256(self.said).hexdigest()
        mine |= {o: getattr(self.args, o) for o in OPTIONS}
        path = self.stages / "run.json"
        theirs = json.loads(path.read_text()) if path.exists() else mine
        apart = [k for k in mine if mine[k] != theirs.get(k)]
        if apart and self.args.again != self.order[0]:
            raise SpecError(f"{self.out} holds a run that differs in its {' and '.join(apart)}: name another folder, or begin --again {self.order[0]}")  # fmt: skip
        if self.args.again:
            anew = self.order[self.order.index(self.args.again) :]
            old = [
                self.stages / f"{s}.{kind}" for s in anew for kind in ("npz", "json")
            ]
            old += [self.out / "replay.json"]
            if "scene" in anew:
                old += [self.out / "spec.json", self.out / "reconstruction.json"]
            for file in old:
                file.unlink(missing_ok=True)
            for stage in anew:
                if (self.stages / stage).is_dir():
                    shutil.rmtree(self.stages / stage)
        kept.write(path, _text(mine))

    def done(self, stage: str, make: Callable):
        """What a stage made: once, and read from its file after that."""
        path = self.stages / f"{stage}.npz"
        if path.exists():
            return kept.load(path)
        began = time.monotonic()
        got = make()
        kept.save(path, got)
        logger.info("%s: %.0f s", stage, time.monotonic() - began)
        return got

    def ends(self, stage: str) -> bool:
        return self.args.until == stage

    # -- a round -------------------------------------------------------------------

    def shapes_of(self, stage: str, got: Outlines, before: str | None) -> dict[str, dict]:  # fmt: skip
        """For each thing the shapes it may have, the cut-outs they are from and the model that made them. Each thing has a file of its
        own, for a shape takes minutes."""
        sharp, out = outlines.Sharp(self.recording), {}
        for name, guess in got.guesses.items():
            path = self.stages / stage / f"{name}.npz"
            if not path.exists():
                kept.save(path, self._shaped(got, guess, sharp, before and self.stages / before / f"{name}.npz"))  # fmt: skip
            out[name] = kept.load(path)
        return out

    def _shaped(self, got: Outlines, guess, sharp, before: Path | None) -> dict:
        thing, way = guess.thing, got.ways[guess.thing.name]
        cuts = [] if thing.boards else cutouts.of(self.recording, self.segmenter, got.labels, guess, way, sharp)  # fmt: skip
        if before is not None and before.exists():
            old = kept.load(before)
            if cuts and all(any(cutouts.same(a, b) >= SAME for b in old["cuts"]) for a in cuts):  # fmt: skip
                return old
        began = time.monotonic()
        found = shapes.of(self.modeller, self.recording, got.labels, guess, way, cuts, seeds=self.args.seeds, keep=self.args.keep)  # fmt: skip
        logger.info("the shape of %s: %s, %.0f s", thing.name, ", ".join(f"{c.how} {c.score:.2f}" for c in found) or "none", time.monotonic() - began)  # fmt: skip
        by_model = any(c.how == "sam-3d-objects" for c in found)
        return {"cuts": cuts, "candidates": found, "model": self.modeller.name if by_model else None}  # fmt: skip

    def round(self, n: int, before: tuple[Outlines, Placing] | None) -> tuple[Outlines, dict, Placing] | None:  # fmt: skip
        """The outlines, the shapes and the placed things; None when the run ends in it."""
        things, known = self.things, {}
        if before is not None:
            known = _known(before[1])
            # What the list had missed is a thing like any other once it has a shape.
            things = [t for t in before[0].things if t.name not in before[0].missed or t.name in known]  # fmt: skip
        a, b, c = (_named(s, n) for s in ROUND)
        got = self.done(a, lambda: outlines.found(self.recording, self.segmenter, things, known, self.known.held, self.known.dropped))  # fmt: skip
        for words in got.unknown:
            logger.warning("SAM 3 finds nothing by %r: give what it is of other words (names in --corrections)", words)  # fmt: skip
        if self.ends(a):
            return None
        shaped = self.shapes_of(b, got, _named("shapes", n - 1) if n > 1 else None)
        if self.ends(b):
            return None
        candidates: dict[str, list[Candidate]] = {k: s["candidates"] for k, s in shaped.items()}  # fmt: skip
        placing = self.done(c, lambda: place.of(self.recording, got, candidates, self.drawer, workers=self.drawers))  # fmt: skip
        return None if self.ends(c) else (got, shaped, placing)

    # -- the rest --------------------------------------------------------------------

    def track(self, got: Outlines, placing: Placing) -> Track:
        """Where the things were, as ``track.json`` and ``track.npz`` say it: whatever wrote those."""
        text, numbers = self.stages / "track.json", self.stages / "track.npz"
        if not (text.exists() and numbers.exists()):
            ways = {p.thing.name: p.way for p in placing.things}
            inside = {p.thing.name: p.thing.inside for p in placing.things}
            made = tracks.by_holds(self.recording.moved(placing.level), ways, got.holds, inside)  # fmt: skip
            made = made.moved(rigid.inverse(placing.level))
            kept.write_arrays(numbers, made.arrays())
            kept.write(text, _text(made.text()))
        with np.load(numbers, allow_pickle=False) as read:
            return Track.read(json.loads(text.read_text()), dict(read)).moved(placing.level)  # fmt: skip

    def room(self, got: Outlines, placing: Placing, colliders: dict[str, Collider], track: Track) -> dict:  # fmt: skip
        """The board in the pictures and what stands around the things; nothing where there is no depth."""
        if not surroundings.rooms(self.recording):
            return {"labels": got.labels, "surroundings": None}
        here = self.recording.moved(placing.level)
        soles = [place.foot_part(p.vertices)[:, :2] for p in placing.things if p.account.get("stands_on") == "board"]  # fmt: skip
        labels, hard = ground.boards(here, got.labels, soles, self.segmenter)
        found = surroundings.found(here, labels, placing.things, colliders, track, self.drawer, hard=hard, patience=self.args.patience, workers=self.args.workers)  # fmt: skip
        return {"labels": labels, "surroundings": found}

    def scene(self, got: Outlines, shaped: dict, placing: Placing, colliders: dict[str, Collider], track: Track, room: dict) -> None:  # fmt: skip
        """``spec.json`` and ``reconstruction.json``."""
        store = AssetStore(self.args.store)
        model = next((s["model"] for s in shaped.values() if s["model"]), None)
        here = self.recording.moved(placing.level)
        built = scene.build(here, room["labels"], placing.things, colliders, track, room["surroundings"], store, drawer=self.drawer, model=model)  # fmt: skip
        raw = _text(built.spec)
        account = {
            "format": FORMAT,
            "name": self.recording.name,
            "recording": {
                "sha256": self.recording.sha256,
                "pictures": len(self.recording.pictures),
                "labelled": len(got.labels.of),
                "cameras": len(self.recording.cameras),
                "depth_from": self.recording.depth_from,
                "up": self.recording.up,
            },
            "spec": {"file": "spec.json", "sha256": hashlib.sha256(raw).hexdigest()},
            "scene_from_recording": (built.shift @ placing.level).tolist(),
            "things": {
                p.thing.name: _account_of(p, colliders[p.thing.name], built.things[p.thing.name], track)
                for p in placing.things
                if p.thing.name in built.things
            },
            "corrections": self.said and json.loads(self.said),
            "missed": got.missed,
            "unknown_words": got.unknown,
            "left_out": got.left_out + placing.left_out + built.left_out,
            "ground": placing.ground,
            "room": built.room,
            "holds": track.text()["holds"],
            "made_with": {
                "outlines": "sam3",
                "shapes": model,
                **{p: _version(p) for p in ("mujoco", "coacd")},
                "drawn_on": self.args.device,
            },
            "options": {o: getattr(self.args, o) for o in OPTIONS},
        }  # fmt: skip
        kept.write(self.out / "spec.json", raw)
        kept.write(self.out / "reconstruction.json", _text(account))
        # Last: with this one there the stage is done.
        kept.write(self.stages / "scene.json", _text({"shift": built.shift.tolist()}))

    def replayed(self) -> bool:
        """There is a replay, and of these grippers."""
        path = self.out / "replay.json"
        return path.exists() and json.loads(path.read_text()).get("grippers") == self._models()  # fmt: skip

    def _models(self) -> dict[str, str]:
        return {name: hand.sha256 for name, hand in self.hands.items()}

    def replay(self, placing: Placing, track: Track) -> None:
        """``replay.json``: the recorded grippers through the scene, with what they carried tied to them and by friction alone."""
        shift = np.array(json.loads((self.stages / "scene.json").read_text())["shift"])
        raw = (self.out / "spec.json").read_bytes()
        made = base.load(raw, AssetStore(self.args.store))
        here, track = self.recording.moved(shift @ placing.level), track.moved(shift)
        body = {"format": FORMAT, "spec_sha256": hashlib.sha256(raw).hexdigest()}
        body["grippers"] = self._models()
        for way, tied in (("tied", True), ("friction", False)):
            run = verify.replay(made, here, track, hands=self.hands, tied=tied)
            body[way] = verify.report(run, track)
            logger.info("%s: carried for %.1f of %.1f s, on the recorded way for %.1f s", way, *(body[way][k] for k in ("carried_s", "held_s", "on_its_way_s")))  # fmt: skip
        kept.write(self.out / "replay.json", _text(body))

    # -- all of it -------------------------------------------------------------------

    def run(self) -> Path:
        """Up to the last stage that is asked for, and what that one made."""
        before = got = shaped = placing = None
        for n in range(1, self.args.rounds + 1):
            found = self.round(n, before)
            if found is None:
                return self.stages
            got, shaped, placing = found
            before = got, placing
        track = self.track(got, placing)
        if self.ends("track"):
            return self.stages / "track.json"
        jobs = [(p, self.args.patience) for p in placing.things]
        names = [p.thing.name for p in placing.things]
        colliders = self.done("colliders", lambda: dict(zip(names, each(_collider, jobs, self.args.workers))))  # fmt: skip
        if self.ends("colliders"):
            return self.stages
        room = self.done("room", lambda: self.room(got, placing, colliders, track))
        if self.ends("room"):
            return self.stages
        account = self.out / "reconstruction.json"
        if not (self.stages / "scene.json").exists():
            self.scene(got, shaped, placing, colliders, track, room)
        if self.ends("scene") or not self.recording.grippers:
            return account
        if not self.replayed():
            self.replay(placing, track)
        return account


def _named(stage: str, n: int) -> str:
    return stage if n == 1 else f"{stage}-{n}"


def _text(value) -> bytes:
    return (json.dumps(value, indent=1, allow_nan=False) + "\n").encode()


def _version(package: str) -> str | None:
    try:
        return metadata.version(package)
    except metadata.PackageNotFoundError:
        return None


def _known(placing: Placing) -> dict[str, np.ndarray]:
    """Points of the things that came out well, in the recording's world."""
    back, rng, out = rigid.inverse(placing.level), np.random.default_rng(0), {}
    for p in placing.things:
        if p.overlap >= KNOWN and p.account["pictures"] >= KNOWN_BY:
            v = p.vertices
            out[p.thing.name] = rigid.put(back, v[rng.permutation(len(v))[:3000]])
    return out


def _collider(p: Placed, patience: float) -> Collider:
    if p.thing.boards:
        return collide.of_boards(p.thing.boards)
    return collide.collider(p.shape.vertices, p.shape.faces, patience=patience)


def _account_of(p: Placed, c: Collider, built: dict, track: Track) -> dict:
    """Everything that is known of how a thing came out."""
    thing: Thing = p.thing
    segments = track.things[thing.name]
    return {
        "prompt": thing.prompt,
        "kind": thing.kind,
        "material": thing.material,
        **built,
        "size_mm": np.round(1e3 * np.ptp(p.shape.vertices, axis=0), 1).tolist(),
        "pieces": len(c.pieces),
        "collider": c.account,
        "fit": p.account,
        "carried_by": sorted(
            {s.mode for s in segments if s.rides is None} - {tracks.REST}
        ),  # fmt: skip
    }


def main(argv=None, *, segmenter: Segmenter | None = None, modeller: Modeller | None = None) -> int:  # fmt: skip
    """``segmenter`` and ``modeller`` stand in for the two services."""
    ap = argparse.ArgumentParser(prog="python -m pi_embodied_services.scenes.real2sim", description=__doc__.split("\n\n")[0])  # fmt: skip
    ap.add_argument("--recording", required=True)
    ap.add_argument("--things", required=True)
    ap.add_argument("--corrections")
    ap.add_argument("--store", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--sam3", default=SAM3)
    ap.add_argument("--sam3d", default=SAM3D)
    ap.add_argument("--gripper", action="append")
    ap.add_argument("--until")
    ap.add_argument("--again")
    ap.add_argument("--rounds", type=int, choices=(1, 2, 3), default=1)
    ap.add_argument("--seeds", type=int, default=shapes.SEEDS)
    ap.add_argument("--keep", type=int, default=shapes.KEEP)
    ap.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--patience", type=float, default=1.0)
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, stream=sys.stderr, format="%(message)s")
    try:
        if min(args.seeds, args.keep, args.workers) < 1 or not 0.1 <= args.patience <= 100:  # fmt: skip
            raise ValueError("--seeds, --keep and --workers are at least 1, and --patience is 0.1 to 100")  # fmt: skip
        done = Job(args, segmenter or Segmenter(Sam3(args.sam3)), modeller or Modeller(args.sam3d)).run()  # fmt: skip
    except SpecError as e:
        print(f"scenes.real2sim: {e}", file=sys.stderr)
        return EXIT_REFUSED
    except (ValueError, OSError, ImportError, RuntimeError) as e:
        print(f"scenes.real2sim: {e}", file=sys.stderr)
        return 1
    print(done)
    return 0
