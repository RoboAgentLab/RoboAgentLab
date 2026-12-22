"""Posed depth views of a MuJoCo scene as a views file (``infra/real2sim``).

    python -m pi_embodied_services.scenes.capture --out views.npz
        (--scene <scene.xml> | --env <gymnasium id> [--import <module>]... [--kwargs <json object>] [--seed 0])
        [--views 3] [--distance <m>] [--elevation 40] [--fovy 45] | [--camera <a camera of the model>]...
        [--size 320x240] [--objects a,b] [--noise <sd at 1 m> [--noise-seed 0]]

``--scene`` is a compiled scene (``scenes.gen``) in the pose its spec gives; ``--env`` any gymnasium
environment whose unwrapped ``model`` and ``data`` are MuJoCo's, after a reset from ``--seed``. The depth
is not rendered: one ray is cast per pixel (``mj_multiRay``), so no OpenGL is needed and a headless host
will do. The rays see what MuJoCo's viewer shows by default, the geoms of groups 0 to 2 that are not
wholly transparent, and give metres along the optical axis. ``rgb`` is each pixel's geom in its own
flat colour, without light or texture.

The cameras stand on a ring around the objects and look at their middle, at ``--distance`` (as far as shows
all of them, when it is left out) and ``--elevation`` degrees above the horizon; or they are the model's
own, with ``--camera``. The objects are the bodies with a free joint that carry no other joint, so a robot
and an articulated asset are none, or the bodies ``--objects`` names; ``ids`` says which object a pixel
shows and is 0 on everything else.

``source`` in the file says what was captured: the scene's name and SHA-256, or the environment's id,
kwargs and seed. ``truth`` holds each object's solids in the world, for the reconstruction's
``fidelity``; a mesh or an ellipsoid is there as its box, and ``approximate``. ``--noise`` adds to every
depth z a normal error of that much times z^2, as a depth camera's grows, drawn from ``--noise-seed``;
both are in ``source``.

Exit 0 when the file was written, 1 on anything else (the reason is the last line of stderr).
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import importlib
import math
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from pi_embodied_services.rl.env_kwargs import MAX_INT, EnvKwargs
from pi_embodied_services.scenes import rays, spec, views
from pi_embodied_services.scenes.compile import SCENE_BYTES, read_scene
from pi_embodied_services.utils.object_pose import wxyz_of_matrix

VIEWS = 3
#: Degrees: the ring's height above the horizon, the first camera's turn about the vertical (so that a box
#: that is square to the world shows two of its sides), and the cameras' upright field of view.
ELEVATION = 40.0
FIRST = 30.0
FOVY = 45.0
SIZE = (320, 240)
#: The distance that shows all objects is this much more than what just would, and at least so many metres.
ROOM = 1.2
NEAREST = 0.4
#: The geom groups the rays see (MuJoCo's viewer shows these unless it is told otherwise; robots keep the
#: shapes they collide with in the later ones).
GROUPS = (1, 1, 1, 0, 0, 0)


@dataclass(frozen=True)
class Camera:
    name: str
    K: np.ndarray
    cam2world: np.ndarray


@dataclass(frozen=True)
class Shown:
    """An object of the capture: its name, the model's bodies it is made of, and whether it is held."""

    name: str
    bodies: frozenset[int]
    fixed: bool


def _name(model, kind, index: int, what: str) -> str:
    import mujoco

    return mujoco.mj_id2name(model, kind, index) or f"{what}_{index}"


def _below(model, top: int) -> frozenset[int]:
    """A body and all the bodies it carries."""
    out = {top}
    for b in range(top + 1, model.nbody):
        # A model lists a body after the one that carries it.
        if int(model.body_parentid[b]) in out:
            out.add(b)
    return frozenset(out)


def objects_of(model, named: list[str] | None) -> list[Shown]:
    """The bodies the capture is about; ValueError when there is none."""
    import mujoco

    kind = mujoco.mjtObj.mjOBJ_BODY
    tops = []
    if named is not None:
        for name in named:
            top = mujoco.mj_name2id(model, kind, name)
            if top <= 0:
                have = [_name(model, kind, b, "body") for b in range(1, model.nbody)]
                raise ValueError(
                    f"--objects: {name} is not a body of the model: {', '.join(have[:40])}"
                )
            tops.append(top)
    else:
        for joint in range(model.njnt):
            if model.jnt_type[joint] == mujoco.mjtJoint.mjJNT_FREE:
                top = int(model.jnt_bodyid[joint])
                if sum(int(model.body_jntnum[b]) for b in _below(model, top)) == 1:
                    tops.append(top)
        if not tops:
            raise ValueError(
                "the model has no body that is free and carries no joint: name the objects with --objects"
            )
    return [
        Shown(
            _name(model, kind, top, "body"),
            _below(model, top),
            int(model.body_weldid[top]) == 0,
        )
        for top in tops
    ]


def _rgba(model, geom: int) -> np.ndarray:
    material = int(model.geom_matid[geom])
    return model.mat_rgba[material] if material >= 0 else model.geom_rgba[geom]


def _seen(model, geom: int) -> bool:
    return bool(GROUPS[int(model.geom_group[geom])]) and _rgba(model, geom)[3] > 0


def _solid(model, data, geom: int) -> tuple[dict, bool]:
    """A geom posed in the world as a spec writes one, and whether that is only its box."""
    import mujoco

    kinds = mujoco.mjtGeom
    size, kind = model.geom_size[geom], int(model.geom_type[geom])
    turn = data.geom_xmat[geom].reshape(3, 3)
    pos = data.geom_xpos[geom]
    round_ = {int(kinds.mjGEOM_CYLINDER): "cylinder", int(kinds.mjGEOM_CAPSULE): "capsule"}  # fmt: skip
    approximate = False
    if kind == kinds.mjGEOM_BOX:
        out: dict = {"type": "box", "size": 2 * size}
    elif kind == kinds.mjGEOM_SPHERE:
        out = {"type": "sphere", "radius": size[0]}
    elif kind in round_:
        out = {"type": round_[kind], "radius": size[0], "length": 2 * size[1]}
    else:
        # The box around it, which need not be centred on the geom's own frame.
        middle, half = np.split(model.geom_aabb[geom], 2)
        pos, approximate = pos + turn @ middle, True
        out = {"type": "box", "size": 2 * half}
    low, high = spec.DIMENSION
    for key in ("size", "radius", "length"):
        if key in out:
            value = np.clip(out[key], low, high)
            approximate |= bool(np.any(value != out[key]))
            out[key] = value.tolist()
    return {**out, "pos": pos.tolist(), "quat": wxyz_of_matrix(turn).tolist()}, approximate  # fmt: skip


def truth_of(model, data, shown: list[Shown]) -> dict:
    """The objects' visible solids in the world."""
    out = {}
    for o in shown:
        geoms = [g for g in range(model.ngeom) if int(model.geom_bodyid[g]) in o.bodies and _seen(model, g)]  # fmt: skip
        if not geoms:
            raise ValueError(f"{o.name} has no geom the rays see")
        solids = [_solid(model, data, g) for g in geoms]
        out[o.name] = {"geoms": [s for s, _ in solids], "approximate": any(a for _, a in solids)}  # fmt: skip
    return {"objects": out}


# ---------------------------------------------------------------------------
# Cameras


def pinhole(size: tuple[int, int], fovy: float) -> np.ndarray:
    """A camera of so many pixels (width, height) and that upright field of view, looking through its middle."""
    f = size[1] / 2 / math.tan(math.radians(fovy) / 2)
    return np.array([[f, 0, (size[0] - 1) / 2], [0, f, (size[1] - 1) / 2], [0, 0, 1]])


def looking(eye: np.ndarray, at: np.ndarray) -> np.ndarray:
    """The pose of a camera (x right, y down, z forward) at ``eye`` that looks at ``at`` with the world's z up."""
    z = (at - eye) / np.linalg.norm(at - eye)
    x = np.cross(z, (0.0, 0.0, 1.0))
    x /= np.linalg.norm(x)
    out = np.eye(4)
    out[:3, :3] = np.stack([x, np.cross(z, x), z], axis=1)
    out[:3, 3] = eye
    return out


def ring(truth: dict, args, size: tuple[int, int]) -> tuple[list[Camera], dict]:
    """The cameras around the objects, and what was chosen for them."""
    solids = rays.together([rays.of_geoms([{"quat": spec.IDENTITY, **g} for g in o["geoms"]]) for o in truth["objects"].values()])  # fmt: skip
    around = solids.bound()[:, None]
    low, high = (solids.pos - around).min(0), (solids.pos + around).max(0)
    middle, reach = (low + high) / 2, float(np.linalg.norm(high - low)) / 2
    fovy = FOVY if args.fovy is None else args.fovy
    half = math.radians(fovy) / 2
    half = min(half, math.atan(math.tan(half) * size[0] / size[1]))
    distance = args.distance or max(NEAREST, ROOM * reach / math.sin(half))
    elevation = ELEVATION if args.elevation is None else args.elevation
    n = VIEWS if args.views is None else args.views
    out = []
    for i in range(n):
        a, e = math.radians(FIRST + 360 * i / n), math.radians(elevation)
        way = np.array([math.cos(a) * math.cos(e), math.sin(a) * math.cos(e), math.sin(e)])  # fmt: skip
        out.append(Camera(f"view_{i + 1}", pinhole(size, fovy), looking(middle + distance * way, middle)))  # fmt: skip
    return out, {"views": n, "distance": round(distance, 4), "elevation": elevation, "fovy": fovy}  # fmt: skip


def own_cameras(model, data, names: list[str], size: tuple[int, int]) -> list[Camera]:
    """The model's cameras of those names, where they are now."""
    import mujoco

    kind = mujoco.mjtObj.mjOBJ_CAMERA
    out = []
    for name in names:
        c = mujoco.mj_name2id(model, kind, name)
        if c < 0:
            have = [_name(model, kind, i, "camera") for i in range(model.ncam)]
            raise ValueError(
                f"--camera: {name} is not a camera of the model: {', '.join(have) or 'it has none'}"
            )
        if model.cam_sensorsize[c].any():
            raise ValueError(
                f"--camera: {name} has a sensor size of its own, and only a camera given by its fovy is taken"
            )
        pose = np.eye(4)
        # MuJoCo's cameras look along their -z with y up.
        pose[:3, :3] = data.cam_xmat[c].reshape(3, 3) * (1, -1, -1)
        pose[:3, 3] = data.cam_xpos[c]
        out.append(Camera(name, pinhole(size, float(model.cam_fovy[c])), pose))
    return out


def cast(model, data, camera: Camera, size: tuple[int, int]) -> tuple[np.ndarray, np.ndarray]:  # fmt: skip
    """The depth (H, W; 0 where a ray meets nothing) and the geom each pixel shows (-1 for none)."""
    import mujoco

    wide, high = size
    cols, rows = np.meshgrid(np.arange(wide), np.arange(high))
    way = rays.ways(camera.K, camera.cam2world[:3, :3], rows.ravel(), cols.ravel())
    geom, far = np.full(len(way), -1, dtype=np.int32), np.zeros(len(way))
    # The distance MuJoCo gives is in lengths of the ray it was given, and these are one metre deep.
    try:
        mujoco.mj_multiRay(
            m=model,
            d=data,
            pnt=camera.cam2world[:3, 3],
            vec=way.ravel(),
            geomgroup=np.array(GROUPS, dtype=np.uint8),
            flg_static=1,
            bodyexclude=-1,
            geomid=geom,
            dist=far,
            nray=len(way),
            cutoff=mujoco.mjMAXVAL,
        )
    except TypeError as e:
        raise ValueError(
            f"MuJoCo {mujoco.__version__} casts rays by other arguments than 3.3.0, which this is written for: {e}"
        ) from None
    return np.where(geom >= 0, far, 0.0).reshape(high, wide), geom.reshape(high, wide)


# ---------------------------------------------------------------------------
# The job


def _scene(path: Path):
    import mujoco

    with open(path, "rb") as f:
        raw = f.read(SCENE_BYTES + 1)
    _, facts = read_scene(raw)
    model = mujoco.MjModel.from_xml_string(raw.decode("utf-8"))
    data = mujoco.MjData(model)
    said = {"name": facts["name"], "sha256": hashlib.sha256(raw).hexdigest()}
    return model, data, {"scene": said}


def _env(args):
    import gymnasium
    import mujoco

    for module in args.imports:
        importlib.import_module(module)
    kwargs = EnvKwargs.read(args.kwargs)
    try:
        env = kwargs.make(args.env)
    except gymnasium.error.Error as e:
        raise ValueError(f"--env: {e}") from None
    try:
        env.reset(seed=args.seed)
        inner = env.unwrapped
        model, data = getattr(inner, "model", None), getattr(inner, "data", None)
        if not isinstance(model, mujoco.MjModel) or not isinstance(data, mujoco.MjData):
            raise ValueError(
                f"{args.env} is not MuJoCo's: its unwrapped model and data are {type(model).__name__} and {type(data).__name__}"
            )
        # What the environment holds stays as it was: the forward pass below would write into it.
        model, data = copy.deepcopy(model), copy.deepcopy(data)
    finally:
        env.close()
    said = {"id": args.env, "imports": list(args.imports), **kwargs.record(), "seed": args.seed}  # fmt: skip
    # The files by what was in them; where they were is this host's.
    said["assets"] = kwargs.digests()
    return model, data, {"env": said}


def _size(text: str) -> tuple[int, int]:
    parts = text.lower().split("x")
    if len(parts) != 2 or not all(p.isascii() and p.isdigit() for p in parts):
        raise ValueError(f"--size must be <width>x<height> in pixels, not {text}")
    size = int(parts[0]), int(parts[1])
    if not all(8 <= n <= views.MAX_SIDE for n in size):
        raise ValueError(f"--size must be 8 to {views.MAX_SIDE} pixels a side, not {text}")  # fmt: skip
    return size


def _check(args) -> None:
    for name, low, high in (
        ("views", 1, views.MAX_CAMERAS),
        ("distance", 0.05, 100),
        ("elevation", -80, 89),
        ("fovy", 5, 150),
        ("noise", 0, 0.1),
        # A reader of the file's JSON keeps no larger whole number exactly.
        ("seed", 0, MAX_INT),
        ("noise-seed", 0, MAX_INT),
    ):
        value = getattr(args, name.replace("-", "_"))
        if value is not None and not low <= value <= high:
            raise ValueError(f"--{name} must be in [{low}, {high}], not {value}")
    if args.camera:
        for name in ("views", "distance", "elevation", "fovy"):
            if getattr(args, name) is not None:
                raise ValueError(
                    f"--{name} places a ring of cameras: it does not go with --camera"
                )
    if args.scene is not None:
        for name, given in (("import", args.imports), ("kwargs", args.kwargs)):
            if given:
                raise ValueError(f"--{name} is an environment's: it needs --env")


def run(args) -> views.Views:
    _check(args)
    size = _size(args.size)
    import mujoco

    model, data, source = _scene(Path(args.scene)) if args.scene is not None else _env(args)  # fmt: skip
    mujoco.mj_forward(model, data)
    named = [n.strip() for n in args.objects.split(",")] if args.objects else None
    shown = objects_of(model, named)
    truth = truth_of(model, data, shown)
    if args.camera:
        cameras, said = own_cameras(model, data, args.camera, size), {}
    else:
        cameras, said = ring(truth, args, size)
    owner = np.zeros(model.nbody, dtype=np.int64)
    for k, o in enumerate(shown):
        owner[list(o.bodies)] = k + 1
    colour = np.array([_rgba(model, g)[:3] for g in range(model.ngeom)] + [(0, 0, 0)])
    draw = np.random.default_rng(args.noise_seed)
    out = []
    for camera in cameras:
        depth, geom = cast(model, data, camera, size)
        ids = np.where(geom >= 0, owner[model.geom_bodyid[geom]], 0)
        if args.noise:
            error = draw.normal(size=depth.shape) * args.noise * depth**2
            # A reading stays one: none is made of a depth, and none taken away.
            depth = np.where(depth > 0, np.maximum(depth + error, 1e-3), 0.0)
        out.append(
            {
                "name": camera.name,
                "depth": depth.astype(np.float32),
                "K": camera.K,
                "cam2world": camera.cam2world,
                "rgb": np.round(255 * np.clip(colour[geom], 0, 1)).astype(np.uint8),
                "ids": ids.astype(np.uint8),
            }
        )
    source |= {"mujoco": mujoco.__version__, "cameras": {**said, "size": list(size)}}
    if args.noise:
        source["noise"] = {"sd_at_1m": args.noise, "seed": args.noise_seed}
    return views.save(
        args.out,
        out,
        depth_from="simulator",
        ids_from="simulator",
        objects=[o.name for o in shown],
        fixed=[o.fixed for o in shown],
        source=source,
        truth=truth,
    )


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--out", required=True)
    what = ap.add_mutually_exclusive_group(required=True)
    what.add_argument("--scene")
    what.add_argument("--env")
    ap.add_argument("--import", dest="imports", action="append", default=[])
    ap.add_argument("--kwargs")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--views", type=int)
    ap.add_argument("--distance", type=float)
    ap.add_argument("--elevation", type=float)
    ap.add_argument("--fovy", type=float)
    ap.add_argument("--camera", action="append")
    ap.add_argument("--size", default=f"{SIZE[0]}x{SIZE[1]}")
    ap.add_argument("--objects")
    ap.add_argument("--noise", type=float, default=0.0)
    ap.add_argument("--noise-seed", type=int, default=0)
    args = ap.parse_args(argv)
    try:
        run(args)
    except (ValueError, OSError, ImportError) as e:
        print(f"scenes.capture: {e}", file=sys.stderr)
        return 1
    print(args.out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
