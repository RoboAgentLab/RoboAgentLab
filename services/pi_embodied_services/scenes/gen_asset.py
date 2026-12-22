"""The asset job (``infra/gen_asset``): an asset spec validated, compiled to MJCF and checked in MuJoCo.

    python -m pi_embodied_services.scenes.gen_asset --spec asset.json --out <dir> [--timeout <s>]

``<dir>`` (which must not hold an ``asset.json`` yet) gets ``spec.json`` (the spec's bytes as they
were given), the compiled model, and ``asset.json``, the account: the format, the asset's name, its
mount and how many links and joints it has, the spec's and the model's file names with the SHA-256
of their bytes, the compiler's and MuJoCo's versions, the report of the checks
(``scenes/asset_check.py``) and ``verdict``, theirs. The model is ``asset.xml`` when the verdict is
``verified`` and ``rejected.xml`` when it is ``partial`` or ``failed``. Before the account is written
the model file is read back and held to what the compiler writes for the spec file beside it. The
last line printed is the path of ``asset.json``.

Exit 0 when the account was written, whatever the verdict; 4 when the spec was refused, by validation
or because the asset has more contacts than the checks have memory for (nothing is written; the reason
is the last line of stderr); 1 on anything else (no MuJoCo, a directory that cannot be written). A job that is not done after ``--timeout`` seconds ends itself by
SIGALRM and writes no account.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

from pi_embodied_services.scenes import asset_check
from pi_embodied_services.scenes.asset_spec import ASSET_BYTES, FORMAT, load
from pi_embodied_services.scenes.compile import (
    ASSET_COMPILER,
    asset_mjcf,
    check_asset_file,
)
from pi_embodied_services.scenes.gen import EXIT_REFUSED, ending_after
from pi_embodied_services.scenes.spec import SpecError


def run(args) -> dict:
    out = Path(args.out)
    if (out / "asset.json").exists():
        raise ValueError(
            f"{out / 'asset.json'} already exists: an asset job never overwrites another's"
        )
    source = Path(args.spec)
    if source.stat().st_size > ASSET_BYTES:
        raise SpecError(
            f"the spec is {source.stat().st_size} bytes; at most {ASSET_BYTES} are taken"
        )
    raw = source.read_bytes()
    asset = load(raw)
    xml = asset_mjcf(asset).encode("utf-8")
    report = asset_check.check(asset)
    out.mkdir(parents=True, exist_ok=True)
    model = "asset.xml" if report["verdict"] == "verified" else "rejected.xml"
    (out / "spec.json").write_bytes(raw)
    (out / model).write_bytes(xml)
    check_asset_file((out / model).read_bytes(), load((out / "spec.json").read_bytes()))
    account = {
        "format": FORMAT,
        "name": asset.name,
        "mount": asset.spec["mount"],
        "links": len(asset.spec["links"]),
        "joints": len(asset.spec["joints"]),
        "spec": {"file": "spec.json", "sha256": hashlib.sha256(raw).hexdigest()},
        "xml": {"file": model, "sha256": hashlib.sha256(xml).hexdigest()},
        "compiler": ASSET_COMPILER,
        "mujoco": report["mujoco"],
        "check": report,
        "verdict": report["verdict"],
    }
    (out / "asset.json").write_text(
        json.dumps(account, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    return account


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--spec", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--timeout", type=float)
    args = ap.parse_args(argv)
    try:
        with ending_after(args.timeout):
            run(args)
    except SpecError as e:
        print(f"scenes.gen_asset: {e}", file=sys.stderr)
        return EXIT_REFUSED
    except (ValueError, OSError, ImportError) as e:
        print(f"scenes.gen_asset: {e}", file=sys.stderr)
        return 1
    print(Path(args.out) / "asset.json")
    return 0


if __name__ == "__main__":
    sys.exit(main())
