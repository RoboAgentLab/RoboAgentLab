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

"""The clone an adapter runs an external repository from: where it is, and that it is at the pinned commit.

An adapter copies nothing of the repository it drives. The operator clones it under the weights directory at the commit
the adapter was written against, and the adapter refuses anything else before it loads a line of it."""

from __future__ import annotations

import os
import re
from pathlib import Path


class Refusal(RuntimeError):
    """An adapter's own refusal: the clone is absent or at another commit, what is in it is not what the adapter
    assumes, or a run did not do what it is named for. The message says what to do; a command line prints it alone,
    without a traceback."""


def weights_dir() -> Path:
    """``$PI_EMBODIED_WEIGHTS``, else ``~/.cache/pi-embodied`` (services/setup.sh's default)."""
    given = os.environ.get("PI_EMBODIED_WEIGHTS", "").strip()
    return Path(given).expanduser() if given else Path.home() / ".cache" / "pi-embodied"


def head_commit(clone: Path) -> str | None:
    """The commit ``clone`` has checked out, read from its ``.git`` without running git: ``HEAD`` when it holds a
    commit (a detached checkout), else the ref it names, loose or in ``packed-refs``. None when it cannot be read."""
    git = clone / ".git"
    try:
        if git.is_file():
            # A worktree or a submodule: .git is a file that names the directory.
            git = (clone / git.read_text().partition("gitdir:")[2].strip()).resolve()
        head = (git / "HEAD").read_text().strip()
        if head.startswith("ref:"):
            ref = head[4:].strip()
            if (git / ref).is_file():
                head = (git / ref).read_text().strip()
            else:
                packed = (git / "packed-refs").read_text().splitlines()
                head = next(
                    (line.split()[0] for line in packed if line.split()[1:] == [ref]),
                    "",
                )
    except OSError:
        return None
    return head if re.fullmatch(r"[0-9a-f]{40}([0-9a-f]{24})?", head) else None


def locate_clone(
    path: Path, *, name: str, repo: str, commit: str, then: str = ""
) -> Path:
    """``path``, checked: a clone of ``repo`` stands there with a commit checked out that starts with ``commit``. A
    :class:`Refusal` says where to put it, at which commit, what to do ``then``, and how the commit is checked."""
    how = (
        f"the adapter reads the checked-out commit from {path / '.git'} (HEAD, else the ref HEAD names: what "
        f"`git -C {path} rev-parse HEAD` prints) and takes only one that starts with {commit}"
    )
    if not path.is_dir():
        raise Refusal(
            f"{name}'s clone is not at {path}: git clone {repo} {path} && git -C {path} checkout {commit}"
            f"{then}; {how}"
        )
    found = head_commit(path)
    if found is None:
        raise Refusal(
            f"{path} has no commit to read (no .git, or a HEAD that names none): clone {repo} there with git and "
            f"check out {commit}; {how}"
        )
    if not found.startswith(commit):
        raise Refusal(
            f"{path} is at commit {found[:12]}, not {commit}: git -C {path} checkout {commit}; {how}"
        )
    return path
