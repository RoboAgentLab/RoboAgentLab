"""Load an allowlisted OXS installation into a fresh local_run process."""

from __future__ import annotations

import importlib.util
import json
import os
import shutil
import sys
import tempfile
from pathlib import Path

from .benchmarks import Libero, MetaWorld
from .bimanual import DuoBench, GuidedVision
from .drivers import Franka, Hil, PandaBullet, Suite, Xarm
from .joints import SO101, Aloha
from .tabletop import OGBench, RoboDesk, RoboPal, TaskZoo

DRIVERS = {
    "panda": Franka,
    "hil": Hil,
    "xarm": Xarm,
    "so101": SO101,
    "act": Aloha,
    "guided": GuidedVision,
    "duo": DuoBench,
    "suite": Suite,
    "bullet": PandaBullet,
    "libero": Libero,
    "metaworld": MetaWorld,
    "zoo": TaskZoo,
    "ogbench": OGBench,
    "robodesk": RoboDesk,
    "robopal": RoboPal,
}
PROFILES = {
    item["id"]: item
    for item in json.loads(Path(__file__).with_name("profiles.json").read_text())
}


def initialize(key, seed, *, interactive=False):
    profile = PROFILES[key]
    root = Path(sys.prefix)
    _, python, revision = (root / ".ready").read_text().strip().split()
    if root.name != profile["slug"] or python != ".".join(
        map(str, sys.version_info[:2])
    ):
        raise RuntimeError("Wrong task runtime. Run prepare.sh again.")
    if revision != "-":
        src = root / "src" / revision
        if (src / ".pinned").read_text().strip() != revision:
            raise RuntimeError("Wrong environment revision")
        if profile["driver"] == "guided":
            src = src / "gym_guided_vision"
        sys.path.insert(0, str(src))
    if profile["driver"] == "so101":
        # Nexus writes temporary XML beside its model. Never write into OXS's venv.
        src = Path(importlib.util.find_spec("so101_nexus").origin).parent
        cache = Path.cwd() / ("nexus-" + revision)
        if not cache.exists():
            with tempfile.TemporaryDirectory(dir=Path.cwd()) as d:
                shutil.copytree(src, Path(d, "so101_nexus"))
                try:
                    os.rename(d, cache)
                except OSError:
                    if not cache.exists():
                        raise
        sys.path.insert(0, str(cache))
    driver = DRIVERS[profile["driver"]]({**profile, "interactive": interactive}, seed)
    # These adapters own the Gymnasium environment directly. GymDriver handles
    # the others at creation, before the Gym bridge takes ownership of it.
    if profile["driver"] in {"ogbench", "duo", "guided"}:
        driver.env = driver.gym_environment(driver.env)
    return driver
