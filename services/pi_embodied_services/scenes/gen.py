"""The scene job (``infra/gen_scene``): a spec file validated, compiled to MJCF and audited in MuJoCo.

    python -m pi_embodied_services.scenes.gen --spec spec.json --out <dir> [--settle 2.0] [--penetration 0.001] [--timeout <s>] [--store <dir>]

``--store`` is the asset store (``asset_store.py``) a spec of version 2 names records and mesh files of. The
account of such a scene also has ``files``, the SHA-256 of every one it was made of, and ``robot`` and
``cameras``, their names. A scene with textures has each beside the model as ``<SHA-256>.png``, where MuJoCo looks for
it, and its digest among the ``files``. A scene with rooms has the ``rooms`` in its audit, which is what ``rooms.look``
says of them: a finding there (something in front of a door, a room no door leads to) fails the audit.

``<dir>`` (which must not hold a ``scene.json`` yet) gets ``spec.json`` (the spec's bytes as they
were given), the compiled model, and ``scene.json``, the account: the format, the scene's name,
the spec's and the model's file names with the SHA-256 of their bytes, MuJoCo's version, the
audit's report (``scenes/audit.py``; when things are in each other at the start, ``start.fixes`` says how each
two could be parted, by ``layout.fixes``: a suggestion, and nothing is changed), the number of
articulated ``assets`` when the scene holds any,
and ``passed``, the audit's verdict. The model is
``scene.xml`` when the audit passed and ``rejected.xml`` when it did not, so nothing named
``scene.xml`` is a scene that failed. The last line printed is the path of ``scene.json``.

``--settle`` is 0.002 to 60 seconds (at least one step of the simulation) and ``--penetration`` 0 to 1 m.

Exit 0 when the account was written, whatever the verdict; 4 when the spec was refused, by
validation or because the scene has more contacts than MuJoCo has memory for (nothing is written;
the reason is the last line of stderr); 1 on anything else (an option out of its bounds, no MuJoCo,
a directory that cannot be written). A job that is not done after ``--timeout`` seconds ends itself
by SIGALRM and writes no account.
"""

from __future__ import annotations

import argparse
import contextlib
import hashlib
import json
import signal
import sys
from pathlib import Path

from pi_embodied_services.scenes import audit as auditing
from pi_embodied_services.scenes import layout, picture, rooms
from pi_embodied_services.scenes.asset_store import AssetStore
from pi_embodied_services.scenes.compile import textures_of, to_mjcf
from pi_embodied_services.scenes.spec import SPEC_BYTES, WIDE, SpecError, load

#: The exit status of a spec refused by validation (2 is argparse's own, 3 the RL jobs' isolation refusal).
EXIT_REFUSED = 4


@contextlib.contextmanager
def ending_after(seconds: float | None):
    """End this process when what is inside takes longer than ``seconds`` (None: however long it takes). SIGALRM's own
    action ends it, wherever it is; a handler would wait until the simulator's step returns to Python. A launcher that
    gives a job up kills what it started, and when that is a wrapper around the interpreter, only the wrapper."""
    if seconds is not None:
        if not seconds > 0:
            raise ValueError(f"--timeout must be over 0 seconds, not {seconds:g}")
        signal.signal(signal.SIGALRM, signal.SIG_DFL)
        signal.setitimer(signal.ITIMER_REAL, seconds)
    try:
        yield
    finally:
        if seconds is not None:
            signal.setitimer(signal.ITIMER_REAL, 0)


def run(args) -> dict:
    # The options first: a settling time the audit would refuse is refused before the spec is read.
    auditing.check_options(args.settle, args.penetration)
    out = Path(args.out)
    if (out / "scene.json").exists():
        raise ValueError(
            f"{out / 'scene.json'} already exists: a scene job never overwrites another's"
        )
    source = Path(args.spec)
    if source.stat().st_size > SPEC_BYTES:
        raise SpecError(
            f"the spec is {source.stat().st_size} bytes; at most {SPEC_BYTES} are taken"
        )
    raw = source.read_bytes()
    store = AssetStore(args.store) if args.store else None
    scene = load(raw, store)
    xml = to_mjcf(scene).encode("utf-8")
    report = auditing.audit(xml.decode("utf-8"), args.settle, args.penetration)
    if (report.get("start") or {}).get("count"):
        report["start"]["fixes"] = layout.fixes(scene, args.penetration)
    if report["loads"] and scene.plan:
        report["rooms"] = rooms.look(scene)
        report["reasons"] += report["rooms"]["findings"]
        report["passed"] = not report["reasons"]
    painted = {d: store.get(d, picture.PICTURE_BYTES, "the texture") for d in textures_of(xml.decode("utf-8"))}  # fmt: skip
    out.mkdir(parents=True, exist_ok=True)
    for digest, picture_bytes in painted.items():
        (out / f"{digest}.png").write_bytes(picture_bytes)
    model = "scene.xml" if report["passed"] else "rejected.xml"
    (out / "spec.json").write_bytes(raw)
    (out / model).write_bytes(xml)
    body = {
        "format": scene.spec["version"],
        "name": scene.name,
        "bodies": len(scene.bodies),
        # Only for a scene that holds some, so the account of any other is what it was.
        **({"assets": len(scene.assets)} if scene.assets else {}),
        **(
            {
                "robot": scene.robot["name"] if scene.robot else None,
                "cameras": [c["name"] for c in scene.cameras],
                "files": list(scene.files),
            }
            if scene.spec["version"] == WIDE
            else {}
        ),
        "spec": {"file": "spec.json", "sha256": hashlib.sha256(raw).hexdigest()},
        "xml": {"file": model, "sha256": hashlib.sha256(xml).hexdigest()},
        "mujoco": report["mujoco"],
        "audit": report,
        "passed": report["passed"],
    }
    (out / "scene.json").write_text(json.dumps(body, indent=2) + "\n", encoding="utf-8")
    return body


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--spec", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--settle", type=float, default=auditing.SETTLE_S)
    ap.add_argument("--penetration", type=float, default=auditing.PENETRATION)
    ap.add_argument("--timeout", type=float)
    ap.add_argument("--store")
    args = ap.parse_args(argv)
    try:
        with ending_after(args.timeout):
            run(args)
    except SpecError as e:
        print(f"scenes.gen: {e}", file=sys.stderr)
        return EXIT_REFUSED
    except (ValueError, OSError, ImportError) as e:
        print(f"scenes.gen: {e}", file=sys.stderr)
        return 1
    print(Path(args.out) / "scene.json")
    return 0


if __name__ == "__main__":
    sys.exit(main())
