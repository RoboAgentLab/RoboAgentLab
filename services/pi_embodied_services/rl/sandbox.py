"""Running a program someone else wrote (a model's reward, checker or expert) in code mode's sandbox.

A job (``rl.isolated``, ``rl.gen_task``) hands :func:`run_child` an entry point, a setup and the
program files. The child is code mode's sandbox (``utils/code_exec.py``): a fresh interpreter in its
own session with a scrubbed environment (no secret-looking variables, one BLAS thread), stdin on
/dev/null, stdout discarded, stderr to a file the file-size limit caps, a temporary directory as its
working directory and HOME. The entry imports what it needs, then calls :func:`enter`: rlimits
(address space, CPU, file size), on a root Linux server the sandbox uid for good, then no new process
or thread. Only after that does it read the program. At the end, or at the wall-clock timeout, its
session, its descendants and every process of the sandbox uid are killed, and the job reads back what
the child left (:func:`read_file`: regular files only, size-capped) before the directory is removed.

Where no uid of its own can be given (not root, or not Linux), :func:`isolation` refuses unless the
operator opted out for a host isolated another way (``PI_EMBODIED_CODE_ALLOW_UNISOLATED``, the same
switch as code mode's). Like code mode's programs the child can still open sockets: a host that must
keep it off the network runs the job in a container. The parent never loads the program: what the
child writes is data, and a job scores it itself.
"""

from __future__ import annotations

import contextlib
import json
import math
import os
import shutil
import subprocess
import sys
import tempfile
import time
from collections.abc import Iterator
from pathlib import Path

from pi_embodied_services.utils import code_exec

#: The exit status of a job when the host cannot isolate the program and isolation was not waived.
EXIT_NOT_ISOLATED = 3
#: The child's address-space allowance above what it had mapped when it set its limits.
AS_BYTES = 4 << 30
#: Files the child writes (and its stderr) are cut here (RLIMIT_FSIZE).
FSIZE_BYTES = 64 << 20
#: How much of a failed child's last line is kept as its reason.
STDERR_TAIL = 4000
#: The longest program taken.
PROGRAM_BYTES = 64 << 10
#: Imported before the child enters the sandbox: a root server's interpreter (under /root, mode 0700)
#: is unreadable to the sandbox uid, so nothing may be imported afterwards. Code mode's preloads, and
#: what writing and reading the children's arrays imports lazily.
PRELOAD = (
    *code_exec.PRELOAD,
    "zipfile",
    "encodings.cp437",
    "numpy.lib.format",
    "numpy.lib.npyio",
)


class IsolationError(RuntimeError):
    """The host cannot run the program isolated, and isolation was not waived."""


class SandboxError(RuntimeError):
    """The child failed, timed out, or left files that are not what the job asked for."""


def isolation() -> dict:
    """``{"uid": n, "waiver": None}`` with a sandbox uid, ``{"uid": None, "waiver": "NAME=value"}`` when
    isolation was waived; IsolationError otherwise (code mode's refusal, which says what to do)."""
    error = code_exec.code_isolation_error()
    if error is not None:
        raise IsolationError(
            error.replace("run_code refused", "a program from a model is refused", 1)
        )
    uid = code_exec.sandbox_uid()
    return {
        "uid": uid,
        "waiver": None if uid is not None else code_exec.unisolated_allowed(),
    }


def program(path: str | Path, what: str) -> str:
    """A program file's text, refused (ValueError) over :data:`PROGRAM_BYTES` or when it is not UTF-8."""
    raw = Path(path).read_bytes()
    if len(raw) > PROGRAM_BYTES:
        raise ValueError(
            f"the {what} is {len(raw)} bytes; at most {PROGRAM_BYTES} are taken"
        )
    try:
        return raw.decode("utf-8")
    except UnicodeDecodeError:
        raise ValueError(f"the {what} is not UTF-8 text") from None


def enter(setup: dict) -> None:
    """In the child, after its imports: stdin off, the preloads, the rlimits, the sandbox uid, no new
    processes, its directory, and no more imports.

    The import path is emptied on every host, not only where the uid drop makes the interpreter
    unreadable, so a module a job forgot to preload fails the same way on a laptop and in CI as on a
    root server; a program can import what is already loaded (math, numpy and its preloaded parts)."""
    import importlib
    import resource

    for name in PRELOAD:
        importlib.import_module(name)
    with contextlib.suppress(OSError):
        null = os.open(os.devnull, os.O_RDONLY)
        os.dup2(null, 0)
        os.close(null)
    cap = code_exec._mapped_bytes() + setup["as_bytes"]
    code_exec._set_limit(resource.RLIMIT_AS, cap, cap)
    used = resource.getrusage(resource.RUSAGE_SELF)
    cpu = int(math.ceil(used.ru_utime + used.ru_stime)) + setup["cpu_s"]
    code_exec._set_limit(resource.RLIMIT_CPU, cpu, cpu + 5)
    code_exec._set_limit(
        resource.RLIMIT_FSIZE, setup["fsize_bytes"], setup["fsize_bytes"]
    )
    if setup["uid"] is not None:
        code_exec._drop_privileges(setup["uid"])
    # No new processes or threads: every clone counts against NPROC and the uid already has this one.
    code_exec._set_limit(resource.RLIMIT_NPROC, 1, 1)
    os.chdir(setup["work"])
    # (importlib.invalidate_caches would itself import importlib.metadata: emptying the path and the
    # finders' cache is what closes it.)
    sys.path[:] = []
    sys.path_importer_cache.clear()


def setup_of() -> dict:
    """In the child: its setup (the JSON file its command line names)."""
    return json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))


def reason(text: str) -> str:
    """What a failed child says last: its exception's own line (a traceback ends with it), capped."""
    lines = [line.strip() for line in text.strip().splitlines() if line.strip()]
    last = lines[-1] if lines else ""
    return last if len(last) <= STDERR_TAIL else last[:STDERR_TAIL] + "..."


def read_file(path: Path, cap: int, what: str) -> bytes:
    """A file the child left: a regular file (not a link) of at most ``cap`` bytes; SandboxError otherwise."""
    if path.is_symlink() or not path.is_file():
        raise SandboxError(f"the child wrote no {what} (or a link in its place)")
    if path.stat().st_size > cap:
        raise SandboxError(f"the {what} is larger than {cap} bytes")
    return path.read_bytes()


@contextlib.contextmanager
def run_child(
    entry: str,
    setup: dict,
    files: dict[str, str | bytes],
    where: dict,
    timeout: float,
    doing: str,
) -> Iterator[tuple[Path, float]]:
    """Run ``entry`` (``"module:function"``) in the sandbox with ``setup`` (``work``, ``uid`` and the limits
    are added) and ``files`` written into its directory; yields the directory and the seconds it took
    once the child exited 0, and removes the directory afterwards. SandboxError when it failed or ran
    past ``timeout`` (``doing`` names what it was doing: "training", "the expert")."""
    if not timeout > 0:
        raise ValueError(f"the timeout must be > 0, not {timeout}")
    module, function = entry.split(":")
    work = Path(tempfile.mkdtemp(prefix="pi-sandbox-"))
    try:
        for name, data in files.items():
            (work / name).write_bytes(
                data.encode("utf-8") if isinstance(data, str) else data
            )
        full = {
            **setup,
            "work": str(work),
            "uid": where["uid"],
            "as_bytes": AS_BYTES,
            # CPU time cannot pass the wall clock in a one-thread child: the wall-clock timeout ends it first.
            "cpu_s": int(math.ceil(timeout)) + 10,
            "fsize_bytes": FSIZE_BYTES,
        }
        (work / "setup.json").write_text(json.dumps(full), encoding="utf-8")
        if where["uid"] is not None:
            for p in (work, *work.iterdir()):
                os.chown(p, where["uid"], where["uid"])
            os.chmod(work, 0o700)
        with tempfile.TemporaryFile() as stderr:
            child = subprocess.Popen(
                [
                    sys.executable,
                    "-c",
                    f"from {module} import {function}; {function}()",
                    str(work / "setup.json"),
                ],
                cwd=work,
                env=code_exec.child_env(os.environ, str(work)),
                stdin=subprocess.DEVNULL,
                stdout=subprocess.DEVNULL,
                stderr=stderr,
                start_new_session=True,
            )
            started = time.monotonic()
            try:
                child.wait(timeout=timeout)
            except subprocess.TimeoutExpired:
                code_exec.kill_tree(child.pid, where["uid"])
                child.wait()
                raise SandboxError(
                    f"{doing} did not finish within {timeout:g} s"
                ) from None
            finally:
                code_exec.kill_tree(child.pid, where["uid"])
            if child.returncode != 0:
                stderr.seek(max(0, os.fstat(stderr.fileno()).st_size - 4 * STDERR_TAIL))
                why = reason(stderr.read().decode("utf-8", "replace"))
                raise SandboxError(
                    f"{doing} exited {child.returncode}" + (f": {why}" if why else "")
                )
            seconds = time.monotonic() - started
        yield work, seconds
    finally:
        shutil.rmtree(work, ignore_errors=True)
