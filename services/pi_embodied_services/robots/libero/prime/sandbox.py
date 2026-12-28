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

"""What confines the python_exec worker: a uid of its own, then Landlock, seccomp and resource limits.

The Landlock filesystem boundary, the seccomp network denial and the limits are from
github.com/UMass-Embodied-AGI/PRIME @3fe253a9, agent_runtime/worker/sandbox.py (Copyright the PRIME authors, Apache
License, Version 2.0). Modified by pi-embodied: PRIME's one ``restrict`` is three functions with unchanged rules
(:func:`landlock`, :func:`seccomp`, :func:`limits`); :func:`drop` gives the worker the uid the env server found for
its programs (as ``utils/code_exec.py`` does for code mode), and :func:`confine` applies all of them, where PRIME
refused to run without Landlock: on a kernel without Landlock or seccomp the layer is left out and the worker's log
says so. host.py says what each combination keeps the model's code from.
The worker loads this file by path under ``python -I``, so it imports the standard library only.
"""

import ctypes
import errno
import os
import sys


def drop(uid):
    """Become ``uid`` (and gid ``uid``, no supplementary groups) for good; refuse to go on if it did not take."""
    os.setgroups([])
    os.setresgid(uid, uid, uid)
    os.setresuid(uid, uid, uid)
    if os.getresuid() != (uid, uid, uid) or os.getresgid() != (uid, uid, uid):
        raise SystemExit("python_exec: could not drop privileges")
    try:
        os.setuid(0)
    except PermissionError:
        return
    raise SystemExit("python_exec: privileges came back")


def confine(uid, read_paths, write_path):
    """Confine this process for good and return one line a layer for the worker's log. With ``uid`` the drop must
    succeed (an exception ends the worker). Landlock and seccomp are added where the kernel has them."""
    lines = []
    if uid is not None:
        drop(uid)
        lines.append(f"isolation: running as uid {uid}")
    else:
        lines.append(
            "isolation: no uid of its own (the operator allowed an unisolated worker)"
        )
    for name, layer in (
        ("Landlock (file access)", lambda: landlock(read_paths, write_path)),
        ("seccomp (no network, no new processes)", seccomp),
    ):
        try:
            layer()
            lines.append(f"isolation: {name} is on")
        except Exception as error:  # noqa: BLE001 (a kernel without the layer, whatever it answers)
            lines.append(
                f"isolation: {name} is not available here and is left out ({error})"
            )
    limits(processes=uid is not None)
    return lines


def landlock(read_paths, write_path):
    if not sys.platform.startswith("linux"):
        raise RuntimeError("not Linux")
    libc = ctypes.CDLL(None, use_errno=True)
    abi = libc.syscall(444, 0, 0, 1)
    if abi < 1:
        raise RuntimeError("the kernel has no Landlock")
    access = (1 << 13) - 1
    if abi >= 2:
        access |= 1 << 13  # REFER
    if abi >= 3:
        access |= 1 << 14  # TRUNCATE

    class Ruleset(ctypes.Structure):
        _fields_ = [("handled_access_fs", ctypes.c_uint64)]

    class PathRule(ctypes.Structure):
        _pack_ = 1
        _fields_ = [("allowed_access", ctypes.c_uint64), ("parent_fd", ctypes.c_int32)]

    attr = Ruleset(access)
    fd = libc.syscall(444, ctypes.byref(attr), ctypes.sizeof(attr), 0)
    if fd < 0:
        raise OSError(ctypes.get_errno(), "landlock_create_ruleset")
    try:
        for path, allowed in [(p, 1 | 4 | 8) for p in read_paths] + [
            (write_path, access)
        ]:
            # Some conda Python builds omit O_PATH even on Linux; the Linux
            # open(2) value is stable and still opens a path-only descriptor.
            pfd = os.open(path, getattr(os, "O_PATH", 0o10000000) | os.O_CLOEXEC)
            try:
                rule = PathRule(allowed, pfd)
                if libc.syscall(445, fd, 1, ctypes.byref(rule), 0) < 0:
                    raise OSError(ctypes.get_errno(), f"landlock_add_rule: {path}")
            finally:
                os.close(pfd)
        if libc.prctl(38, 1, 0, 0, 0) != 0 or libc.syscall(446, fd, 0) < 0:
            raise OSError(ctypes.get_errno(), "landlock_restrict_self")
    finally:
        os.close(fd)


def seccomp():
    # x86_64 only: deny network sockets including Unix sockets; reject other arches.
    import platform

    if not sys.platform.startswith("linux") or platform.machine() != "x86_64":
        raise RuntimeError("seccomp filter is for Linux on x86_64")
    libc = ctypes.CDLL(None, use_errno=True)
    if (
        libc.prctl(38, 1, 0, 0, 0) != 0
    ):  # no_new_privs: an unprivileged process may then install a filter
        raise OSError(ctypes.get_errno(), "no_new_privs")

    class Filter(ctypes.Structure):
        _fields_ = [
            ("code", ctypes.c_ushort),
            ("jt", ctypes.c_ubyte),
            ("jf", ctypes.c_ubyte),
            ("k", ctypes.c_uint32),
        ]

    class Program(ctypes.Structure):
        _fields_ = [("len", ctypes.c_ushort), ("filter", ctypes.POINTER(Filter))]

    # Check architecture to prevent alternate-ABI syscall bypass.
    ins = [
        Filter(0x20, 0, 0, 4),
        Filter(0x15, 1, 0, 0xC000003E),
        Filter(0x06, 0, 0, 0x80000000),
        Filter(0x20, 0, 0, 0),
    ]
    for syscall in [
        41,
        42,
        43,
        44,
        45,
        46,
        47,
        48,
        49,
        50,
        51,
        52,
        53,
        54,
        55,
        57,
        58,
        62,
        101,
        109,
        112,
        200,
        234,
        310,
        311,
    ]:
        ins += [Filter(0x15, 0, 1, syscall), Filter(0x06, 0, 0, 0x50000 | errno.EPERM)]
    # glibc retries pthread creation with clone only when clone3 is unavailable.
    # Keep clone3 denied, but report ENOSYS so numerical-library threads can use
    # the flag-checked clone path below; process creation remains prohibited.
    ins += [Filter(0x15, 0, 1, 435), Filter(0x06, 0, 0, 0x50000 | errno.ENOSYS)]
    # Ordinary numerical-library threads are allowed, independent processes are not.
    ins += [
        Filter(0x15, 0, 4, 56),
        Filter(0x20, 0, 0, 16),
        Filter(0x45, 1, 0, 0x10000),
        Filter(0x06, 0, 0, 0x50000 | errno.EPERM),
        Filter(0x06, 0, 0, 0x7FFF0000),
    ]
    # Block x32 syscalls.
    ins += [
        Filter(0x45, 0, 1, 0x40000000),
        Filter(0x06, 0, 0, 0x50000 | errno.EPERM),
        Filter(0x06, 0, 0, 0x7FFF0000),
    ]
    array = (Filter * len(ins))(*ins)
    program = Program(len(ins), array)
    if libc.prctl(22, 2, ctypes.byref(program)) != 0:
        raise OSError(ctypes.get_errno(), "seccomp")


def limits(processes=False):
    """4 GiB of address space, 32 MiB a file, 128 open files, no core file; with ``processes`` (the worker has a
    uid of its own) at most 64 processes or threads of that uid. Best effort: not every platform accepts every
    limit."""
    import resource

    for name, value in (
        ("RLIMIT_AS", 4 * 1024**3),
        ("RLIMIT_FSIZE", 32 * 1024**2),
        ("RLIMIT_NOFILE", 128),
        ("RLIMIT_CORE", 0),
        *((("RLIMIT_NPROC", 64),) if processes else ()),
    ):
        try:
            resource.setrlimit(getattr(resource, name), (value, value))
        except (AttributeError, ValueError, OSError):
            pass
