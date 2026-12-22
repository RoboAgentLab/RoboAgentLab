"""Install a pinned, minimal asset set, without running code from upstream checkouts."""

import argparse
import hashlib
import os
import shutil
import subprocess
import tempfile
from pathlib import Path
from xml.etree import ElementTree as ET

from .prepare import extract

CACHE = Path(
    os.environ.get(
        "RAL_DEXTERITY_CACHE", Path.home() / "Library/Caches/RoboAgentLab/dexterity"
    )
)
ASSETS = CACHE / "assets-v2"
MODELS = (
    "sharpa-robotics/sharpa-urdf-usd-xml",
    "8007f8aba499373bf6cae0e5c2d8fd10148cae36",
)
SENSORS = (
    "sharpa-robotics/sharpa-tactile-sensor-assets",
    "f07d6731abbc86b61761ae91188e0a1b00043ab8",
)
SCENES = (
    "real2worlds2real/real2worlds2real",
    "e59869add74d33d11280e010f3d74f0dddeb3850",
)
MODEL_FILE = Path(
    "d01/ha2.0/d01-s-w01/mjcf/D01S-W01-T5-WF-FTX-01-precise-collision.xml"
)
PEG_SHA = "ee72559c312db606227732215b182d630d6eaeca262bf8c354954fc4795f8008"
CUPS_SHA = "294dadf77899ab9cbb72e1db4ef501d090d3b2bb217f3a635130f87709c080c8"


def fetch(tmp, project, paths):
    name, revision = project
    root = tmp / name.split("/")[-1]
    print("Fetching", name, revision[:12], flush=True)
    subprocess.run(["git", "init", "--quiet", "-b", "assets", str(root)], check=True)

    def git(*args):
        subprocess.run(
            ["git", "-C", str(root), *args],
            check=True,
            env={**os.environ, "GIT_LFS_SKIP_SMUDGE": "1", "GIT_TERMINAL_PROMPT": "0"},
        )

    git("remote", "add", "origin", "https://github.com/" + name + ".git")
    git("fetch", "--quiet", "--depth=1", "--filter=blob:none", "origin", revision)
    git("update-ref", "refs/heads/assets", revision)
    git("sparse-checkout", "set", "--no-cone", *["/" + p for p in paths])
    git("read-tree", "-mu", "HEAD")
    return root


def copy(root, target, paths):
    for rel in paths:
        dst = target / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(root / rel, dst)


def meshes(root):
    path = root / MODEL_FILE
    return sorted(
        {
            (path.parent / tag.attrib["file"]).resolve().relative_to(root.resolve())
            for tag in ET.parse(path).findall("asset/mesh")
        }
    )


def robot(tmp, target):
    files = ["LICENSE.txt", "NOTICE.txt", "README.md", MODEL_FILE.as_posix()]
    folders = [
        "d01/mesh/" + kind + "/" + suffix
        for kind in ("precise-collision", "visual")
        for suffix in ("common", "wave/w01")
    ]
    folders.append("d01/mesh/visual/chassis/lower_body_base_link_d01s.STL")
    root = fetch(tmp, MODELS, files[:3] + ["d01"])
    paths = meshes(root)
    pointers = {}
    for path in paths:
        pointer = (root / path).read_bytes()
        if pointer.startswith(b"version https://git-lfs.github.com/"):
            pointers[path] = pointer.split(b"oid sha256:")[1].splitlines()[0].decode()
    if pointers:
        subprocess.run(
            ["git", "-C", str(root), "lfs", "install", "--local", "--skip-repo"],
            check=True,
        )
        subprocess.run(
            [
                "git",
                "-C",
                str(root),
                "lfs",
                "pull",
                "--include="
                + ",".join(p if p.endswith(".STL") else p + "/**" for p in folders),
            ],
            check=True,
        )
        for path, digest in pointers.items():
            if hashlib.sha256((root / path).read_bytes()).hexdigest() != digest:
                raise ValueError(f"Unresolved mesh pointer or hash mismatch for {path}")
    copy(root, target, files + paths)


def sensor(tmp, target):
    files = ["LICENSE", "README.md"] + [
        f"W01/tactileSensor_map_{finger}_{what}.npy"
        for finger in ["4F", "TH"]
        for what in ["normal", "point"]
    ]
    root = fetch(tmp, SENSORS, files)
    copy(root, target, files)


def scene(tmp, target):
    files = ["LICENSE", "README.md", "THIRD_PARTY.md"]
    root = fetch(
        tmp,
        SCENES,
        files
        + [
            "examples/README.md",
            "examples/assets/nesting-cups.usdz",
            "examples/assets/peg-in-hole.usdz",
        ],
    )
    copy(root, target, files)
    shutil.copyfile(root / "examples/README.md", target / "EXAMPLES.md")
    for name in ("nesting-cups.usdz", "peg-in-hole.usdz"):
        shutil.copyfile(root / "examples/assets" / name, target / name)


def prepare(folder):
    source = folder / "source/nesting-cups.usdz"
    if hashlib.sha256(source.read_bytes()).hexdigest() != CUPS_SHA:
        raise ValueError("Unexpected Real2Worlds2Real cups")
    extract(source, folder / "cups", ("blue_cup", "white_cup"))
    peg = folder / "source/peg-in-hole.usdz"
    if hashlib.sha256(peg.read_bytes()).hexdigest() != PEG_SHA:
        raise ValueError("Unexpected Real2Worlds2Real insertion scene")
    extract(peg, folder / "insertion", ("peg", "hole_block"))


def check(folder):
    root = folder / "models"
    for path in meshes(root):
        if (root / path).stat().st_size < 150:
            raise ValueError(f"Missing STL data for {path}")
    for name, color in (
        ("cups", "blue"),
        ("cups", "white"),
        ("insertion", "peg"),
        ("insertion", "hole_block"),
    ):
        for ext in ("json", "obj", "png"):
            if not (folder / name / f"{color}.{ext}").is_file():
                raise ValueError("Missing object data")
    for finger in ("TH", "4F"):
        for what in ("point", "normal"):
            if not (
                folder / "sensor/W01" / f"tactileSensor_map_{finger}_{what}.npy"
            ).is_file():
                raise ValueError("Missing W01 geometry")


def install(folder):
    if folder.exists():
        check(folder)
        return
    folder.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=folder.parent) as name:
        tmp = Path(name)
        staged = tmp / "staged"
        robot(tmp, staged / "models")
        sensor(tmp, staged / "sensor")
        scene(tmp, staged / "source")
        prepare(staged)
        check(staged)
        staged.rename(folder)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--target", type=Path, default=ASSETS)
    install(parser.parse_args().target.resolve())
