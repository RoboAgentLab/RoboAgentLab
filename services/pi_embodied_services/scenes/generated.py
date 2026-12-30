"""A mesh made from a picture or from words by a model the operator runs, taken into the asset store (``infra/gen_asset``).

    python -m pi_embodied_services.scenes.generated --store <dir> --provider <name> [--model <name>]
        (--command '["python", "run.py", "--image", "{image}", "--out", "{out}"]' | --url http://127.0.0.1:8080/generate)
        [--image chair.png] [--mask mask.png] [--text "a wooden chair"] [--seed 0] [--format glb|obj|stl]
        (--scale <k> | --longest <m> | --fit <x> <y> <z>) [--mass <kg> | --density <kg/m^3>] [--friction 0.8]
        [--colliders hull|coacd] [--mount standing|mounted] [--up y|z] [--turn 0] [--licence <text>] [--name <name>]
        [--env <NAME> ...] [--key-env <NAME>] [--timeout 600]

SceneSmith asks a server for Hunyuan3D's or SAM 3D's mesh, and LiteReality starts TRELLIS in its own interpreter for one
picture. Both are the same to this side: something the operator names gets the inputs and gives back one mesh file. There is
no model here, no weights and no download.

**A command** is a JSON list, started without a shell in an empty folder of its own. ``{image}``, ``{mask}``, ``{text}``,
``{seed}`` and ``{out}`` in its words are the inputs' absolute paths, the text, the seed, and the file it must write. It must
use each input it is given. It gets of this process's environment what a program needs to start, and what ``--env`` names,
so that a key is only ever handed on by name.

**A service** gets one POST of JSON: ``text``, ``image`` and ``mask`` (base64), ``seed``, ``model`` and ``format``, each
where it was given. It answers with the file itself, or with JSON whose ``mesh`` is the file in base64. A path or an address in
the answer is not followed, nor is a redirect, and no proxy is used. ``--key-env`` names the variable whose value goes along as a
bearer token: only over https, or to this machine.

What comes back is untrusted: it is read as a mesh of its format up to a size and imported as any other
(``mesh_import.py``), so that its colliders, its mass and the record's own checks are the same. A model has no idea of the true
size, so one of ``--scale``, ``--longest`` and ``--fit`` must say it. The record's ``source.made`` holds the provider, the model
and the SHA-256 of each input; not the text, the address, the command or the key.

Prints ``mesh_import``'s report. Exit 0, 4 when the mesh is refused, 1 on anything else, a provider that fails among it.
"""

from __future__ import annotations

import argparse
import base64
import hashlib
import ipaddress
import json
import os
import shutil
import signal
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

from pi_embodied_services.scenes import asset_spec, glb, mesh, picture
from pi_embodied_services.scenes.asset_store import AssetStore
from pi_embodied_services.scenes.mesh_import import load, plain_text, reader
from pi_embodied_services.scenes.spec import SpecError

TEXT = 4000
SLOTS = ("image", "mask", "text", "seed", "out")
#: What a program needs of the environment to start at all.
ENVIRONMENT = ("PATH", "HOME", "USER", "LANG", "LC_ALL", "TMPDIR", "SYSTEMROOT")
#: The file in base64 with the JSON around it.
ANSWER_BYTES = glb.GLB_BYTES * 4 // 3 + (1 << 16)
#: How much of what a command says about itself is repeated.
SAID = 600


class ProviderError(RuntimeError):
    """The provider did not give a file."""


def _hidden(text: str, secrets) -> str:
    for s in secrets:
        if s:
            text = text.replace(s, "***")
    return text


def filled(command: list, values: dict[str, str]) -> list[str]:
    """The command with its places filled. ValueError when it has one nobody fills, or leaves an input out."""
    if not isinstance(command, list) or not command or any(not isinstance(w, str) for w in command):  # fmt: skip
        raise ValueError("--command must be a JSON list of words")
    used, out = set(), []
    for word in command:
        # In one pass, so that a brace in the text is not a place itself.
        rest, made = word, ""
        while rest:
            at = min((i for i in (rest.find("{" + k + "}") for k in SLOTS) if i >= 0), default=-1)  # fmt: skip
            if at < 0:
                made += rest
                break
            key = rest[at + 1 : rest.index("}", at)]
            if key not in values:
                raise ValueError(f"--command has a place for {{{key}}}, which was not given")  # fmt: skip
            used.add(key)
            made += rest[:at] + values[key]
            rest = rest[at + len(key) + 2 :]
        out.append(made)
    unused = sorted(set(values) - used)
    if unused:
        raise ValueError(f"--command has no place for {', '.join('{' + k + '}' for k in unused)}")  # fmt: skip
    return out


def by_command(command: list, values: dict, suffix: str, passed, timeout: float, folder: Path) -> bytes:  # fmt: skip
    """What a command writes to its ``{out}``, a file in ``folder``."""
    name = f"made{suffix}"
    words = filled(command, {**values, "out": str(folder / name)})
    missing = [k for k in passed if k not in os.environ]
    if missing:
        raise ValueError(f"--env names {', '.join(missing)}, which is not set")
    env = {k: os.environ[k] for k in (*ENVIRONMENT, *passed) if k in os.environ}
    with tempfile.TemporaryFile() as said:
        try:
            # A session of its own, so that what it starts ends with it.
            job = subprocess.Popen(words, cwd=folder, env=env, stdin=subprocess.DEVNULL, stdout=said, stderr=said, start_new_session=True)  # fmt: skip
        except OSError as e:
            raise ProviderError(
                f"the command cannot be started: {e.strerror}"
            ) from None
        try:
            status = job.wait(timeout)
        except subprocess.TimeoutExpired:
            status = None
        finally:
            try:
                os.killpg(job.pid, signal.SIGKILL)
            except (ProcessLookupError, PermissionError):
                pass
            job.wait()
        if status is None:
            raise ProviderError(f"the command did not end in {timeout:g} s")
        if status != 0:
            size = said.seek(0, os.SEEK_END)
            said.seek(max(0, size - 4 * SAID))
            tail = said.read().decode("utf-8", "replace").strip()
            tail = _hidden(tail, (os.environ[k] for k in passed))[-SAID:]
            raise ProviderError(f"the command exited {status}: {tail}")
    from pi_embodied_services.scenes.asset_import import read_below

    if not (folder / name).exists():
        raise ProviderError("the command wrote no file to {out}")
    return read_below(folder, name, glb.GLB_BYTES)


class _Stay(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, *a, **k):
        return None


def _here(host: str) -> bool:
    try:
        return ipaddress.ip_address(host).is_loopback
    except ValueError:
        return host == "localhost"


def by_service(url: str, body: dict, key: str | None, timeout: float) -> bytes:
    """What a service answers."""
    at = urllib.parse.urlsplit(url)
    if at.scheme not in ("http", "https") or not at.hostname or at.username is not None or at.password is not None:  # fmt: skip
        raise ValueError("--url must be an http or https address without a name or a password in it")  # fmt: skip
    if key and at.scheme != "https" and not _here(at.hostname):
        raise ValueError("a key is sent over https only, or to this machine")
    headers = {"Content-Type": "application/json", "Accept": "model/gltf-binary, application/octet-stream, application/json"}  # fmt: skip
    if key:
        headers["Authorization"] = f"Bearer {key}"
    asked = urllib.request.Request(url, json.dumps(body).encode("utf-8"), headers)
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}), _Stay)
    end = time.monotonic() + timeout
    try:
        with opener.open(asked, timeout=timeout) as answer:
            kind = answer.headers.get_content_type()
            got = bytearray()
            while chunk := answer.read1(1 << 20):
                got += chunk
                if len(got) > ANSWER_BYTES:
                    raise ProviderError(f"the service's answer is over {ANSWER_BYTES} bytes")  # fmt: skip
                if time.monotonic() > end:
                    raise ProviderError(f"the service did not end in {timeout:g} s")
    except urllib.error.HTTPError as e:
        raise ProviderError(f"the service answered {e.code}") from None
    except (urllib.error.URLError, OSError) as e:
        why = getattr(e, "reason", e)
        raise ProviderError(f"the service cannot be asked: {type(why).__name__}") from None  # fmt: skip
    raw = bytes(got)
    if kind != "application/json":
        return raw
    try:
        return base64.b64decode(json.loads(raw)["mesh"], validate=True)
    except (RecursionError, ValueError, KeyError, TypeError):
        raise ProviderError("the service's JSON has no mesh in base64") from None


def make(
    store: AssetStore,
    provider: str,
    *,
    model: str | None = None,
    command: list | None = None,
    url: str | None = None,
    image: bytes | None = None,
    mask: bytes | None = None,
    text: str | None = None,
    seed: int | None = None,
    suffix: str = ".glb",
    passed=(),
    key: str | None = None,
    timeout: float = 600.0,
    licence: str | None = None,
    **more,
) -> tuple[str, dict]:
    """The digest of the record made of what the provider gives for these inputs, and ``mesh_import``'s report. ``more`` is
    what :func:`mesh_import.load` takes. ValueError when the call is wrong, ProviderError when there is no file, SpecError when
    the file is refused."""
    if (command is None) == (url is None):
        raise ValueError("a provider is a command or a service: name one")
    if image is None and not (text and text.strip()):
        raise ValueError("a picture or a text is needed")
    if mask is not None and image is None:
        raise ValueError("a mask is of a picture")
    if text is not None and (len(text) > TEXT or "\0" in text):
        raise ValueError(f"the text is over {TEXT} characters, or has a NUL")
    if all(more.get(k) is None for k in ("scale", "longest", "fit")):
        raise ValueError("a made mesh has no true size: say its scale, its longest edge or the box it goes into")  # fmt: skip
    who = plain_text(provider)
    if not who:
        raise ValueError("the provider needs a name")
    given = {"image": image, "mask": mask}
    for what, raw in given.items():
        if raw is not None:
            # Only to know that it is one; what is sent is the file itself.
            picture.make(raw, f"the {what}")
    if text is not None:
        given["text"] = text.encode("utf-8")
    given = {k: v for k, v in given.items() if v is not None}
    inputs = {k: hashlib.sha256(v).hexdigest() for k, v in given.items()}
    folder = Path(tempfile.mkdtemp(prefix="pi_made_")).resolve()
    try:
        if command is not None:
            values = {} if text is None else {"text": text}
            if seed is not None:
                values["seed"] = str(seed)
            for what in ("image", "mask"):
                if what in given:
                    end = ".png" if given[what][:4] == b"\x89PNG" else ".jpg"
                    (folder / (what + end)).write_bytes(given[what])
                    values[what] = str(folder / (what + end))
            raw = by_command(command, values, suffix, passed, timeout, folder)
        else:
            body = {k: v if k == "text" else base64.b64encode(v).decode("ascii") for k, v in given.items()}  # fmt: skip
            body |= {"format": suffix[1:]} | ({} if text is None else {"text": text})
            body |= {k: v for k, v in (("seed", seed), ("model", model)) if v is not None}  # fmt: skip
            raw = by_service(url, body, key, timeout)
        source = {
            "made": {"provider": who, "model": plain_text(model) if model else None, "inputs": inputs},
            **({} if licence is None else {"licence": plain_text(licence)}),
        }  # fmt: skip
        digest, report = load(raw, suffix, store, read=reader(folder, ""), source=source, **more)  # fmt: skip
    finally:
        shutil.rmtree(folder, ignore_errors=True)
    return digest, {**report, "made": source["made"]}


def main(argv=None) -> int:
    from pi_embodied_services.scenes.gen import EXIT_REFUSED

    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    for key in ("store", "provider"):
        ap.add_argument(f"--{key}", required=True)
    for key in ("model", "command", "url", "image", "mask", "text", "licence", "key-env", "name"):  # fmt: skip
        ap.add_argument(f"--{key}")
    ap.add_argument("--seed", type=int)
    ap.add_argument("--format", choices=("glb", "obj", "stl"), default="glb")
    ap.add_argument("--up", choices=("y", "z"))
    for key in ("scale", "longest", "mass", "density", "friction", "turn"):
        ap.add_argument(f"--{key}", type=float)
    ap.add_argument("--fit", type=float, nargs=3)
    ap.add_argument("--colliders", choices=mesh.HOW, default="hull")
    ap.add_argument("--mount", choices=asset_spec.MOUNTS, default="standing")
    ap.add_argument("--env", action="append", default=[])
    ap.add_argument("--timeout", type=float, default=600.0)
    a = ap.parse_args(argv)
    try:
        if not 0 < a.timeout <= 86400:
            raise ValueError("--timeout must be over 0 and at most 86400 seconds")
        key = None
        if a.key_env is not None:
            if a.url is None:
                raise ValueError("--key-env is for --url: a command gets its key by --env")  # fmt: skip
            key = os.environ.get(a.key_env, "").strip()
            if not key:
                raise ValueError(f"--key-env names {a.key_env}, which is not set")
        if a.env and a.command is None:
            raise ValueError("--env is for --command")
        try:
            command = None if a.command is None else json.loads(a.command)
        except ValueError:
            raise ValueError("--command must be a JSON list of words") from None
        files = {}
        for what in ("image", "mask"):
            if getattr(a, what) is not None:
                with open(getattr(a, what), "rb") as f:
                    files[what] = f.read(picture.PICTURE_BYTES + 1)
        _, report = make(
            AssetStore(a.store), a.provider, model=a.model, command=command, url=a.url, **files, text=a.text,
            seed=a.seed, suffix=f".{a.format}", passed=a.env, key=key, timeout=a.timeout, licence=a.licence,
            name=a.name or a.text or a.provider, up=a.up, turn=a.turn, scale=a.scale, longest=a.longest, fit=a.fit, mass=a.mass,
            density=a.density, friction=a.friction, colliders=a.colliders, mount=a.mount,
        )  # fmt: skip
    except SpecError as e:
        print(f"scenes.generated: {e}", file=sys.stderr)
        return EXIT_REFUSED
    except (ProviderError, ValueError, OSError, ImportError) as e:
        print(f"scenes.generated: {e}", file=sys.stderr)
        return 1
    print(json.dumps(report))
    return 0


if __name__ == "__main__":
    sys.exit(main())
