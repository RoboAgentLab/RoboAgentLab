"""The keyword arguments a job's environment is made with (``--kwargs``), and the files among them.

    --kwargs '{"g": 9.81, "scene": "./scenes/kitchen.xml"}'

``--kwargs`` is one JSON object. Its names are the constructor's keyword names (Python identifiers;
``id`` is ``gymnasium.make``'s own); its values are JSON: null, booleans, numbers, strings, lists and
objects. A whole number past 2^53 - 1 is refused, as is a number that is not finite: a reader of the
job's account keeps neither exactly, and the account would name an argument the environment was not
given.

A file among them is recorded by its content. A kwarg is a file when its value is a string with a
``/`` in it that, read against the job's working directory, names an existing regular file (a link
to one counts). The environment is then given the file's absolute path, and the account names the
kwarg under ``assets`` with that path and the SHA-256 of the file's bytes, instead of among
``kwargs``. Nothing else is a file: a string without a ``/`` (a mode's name that happens to be a
file's too; write ``./name`` for a file beside the job), a path to a directory or to nothing, and a
string inside a list or an object, are passed and recorded as they were given. So a directory is
recorded by the string that named it and by nothing else: its contents are not digested, a relative
one is not made absolute, and the account does not say what was in it. An environment whose files
should be in the record takes each as a kwarg of its own.

The digest is taken once, when the arguments are read, and it is the one every environment of the
job is held to: the file is digested again before and after each ``gymnasium.make``, and a job whose
file changed in between is refused, so the account's digest is of the bytes the environment was
given. This holds for a constructor that reads its files itself; an environment that opens one only
at a later reset reads whatever is there then. A job that runs a program in the sandbox
(``rl.isolated``, ``rl.gen_task``) makes the child's environment, and checks the file, before the
child drops to the sandbox uid, which may not be able to read it.

The sandboxed child's environment has to be this process's: the policy is trained, or the expert
run, in the child, and evaluated and recorded here. The child starts in an empty directory of its
own, where a path that is no file kwarg (a directory, a path inside a list, a name the environment
completes itself) would be read against nothing. So the child makes its environment in the working
directory this process read the kwargs in (:func:`make_as_parent`), and only then goes back to its
own. What is cheap to compare is compared: the first observation of a reset from the job's seed,
taken here and again in the child, in the child's own directory; the child fails, and the job with
it, when they differ. That catches an environment that reads a relative path only at its reset, and
it means a sandboxed job needs an environment whose reset is a function of its seed.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
from dataclasses import dataclass, field
from pathlib import Path

#: The largest whole number a reader of an account keeps exactly: JSON numbers are doubles there.
MAX_INT = 2**53 - 1
NAME = re.compile(r"[A-Za-z_][A-Za-z0-9_]*\Z")
#: ``gymnasium.make``'s own first parameter: a kwarg of this name would collide with the environment's id.
RESERVED = ("id",)


def _constant(name: str):
    raise ValueError(f"--kwargs: {name} is not JSON")


def _check(value, where: str) -> None:
    if value is None or isinstance(value, (bool, str)):
        return
    if isinstance(value, int):
        if abs(value) > MAX_INT:
            raise ValueError(
                f"--kwargs: {where} is {value}, a whole number past {MAX_INT}: a reader of the "
                "record keeps no larger one exactly"
            )
    elif isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError(f"--kwargs: {where} is not a finite number")
    elif isinstance(value, list):
        for i, v in enumerate(value):
            _check(v, f"{where}[{i}]")
    else:
        for k, v in value.items():
            _check(v, f"{where}.{k}")


def parse(text: str | None) -> dict:
    """The object ``--kwargs`` holds (none given: no arguments); ValueError when it is not one."""
    if text is None:
        return {}
    try:
        value = json.loads(text, parse_constant=_constant)
    except ValueError as e:
        if str(e).startswith("--kwargs: "):
            raise
        raise ValueError(f"--kwargs is not JSON: {e}") from None
    if not isinstance(value, dict):
        raise ValueError(
            f"--kwargs must be a JSON object of keyword arguments, not {text.strip()[:80]}"
        )
    for name, v in value.items():
        if not NAME.match(name):
            raise ValueError(
                f"--kwargs: {name!r} is not a keyword argument's name (a Python identifier)"
            )
        if name in RESERVED:
            raise ValueError(
                f"--kwargs: {name} is gymnasium.make's own argument, the environment's id (--env)"
            )
        _check(v, name)
    return value


def sha256_of(path: str | Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def file_of(value, base: Path) -> Path | None:
    """The file a kwarg's value names (the module doc states the rule), or None."""
    if not isinstance(value, str) or "/" not in value:
        return None
    try:
        path = base / value
        return path.resolve() if path.is_file() else None
    except (OSError, ValueError):
        # A string no path can be (a NUL in it, a name too long): not a file.
        return None


@dataclass(frozen=True)
class EnvKwargs:
    #: The arguments that are no files, as given.
    given: dict = field(default_factory=dict)
    #: The arguments that named a file, by name: ``{"file": <absolute path>, "sha256": <of its bytes>}``.
    assets: dict = field(default_factory=dict)
    #: The working directory they were read in: where a sandboxed child makes its environment too.
    cwd: str = field(default_factory=os.getcwd)

    @classmethod
    def read(cls, text: str | None, base: str | Path | None = None) -> EnvKwargs:
        """``--kwargs``'s value with its files digested; paths are read against ``base`` (the working directory)."""
        base = Path.cwd() if base is None else Path(base)
        given, assets = {}, {}
        for name, value in parse(text).items():
            path = file_of(value, base)
            if path is None:
                given[name] = value
                continue
            try:
                assets[name] = {"file": str(path), "sha256": sha256_of(path)}
            except OSError as e:
                raise ValueError(
                    f"--kwargs: {name} names the file {path}, which cannot be read: {e.strerror or e}"
                ) from None
        return cls(given, assets)

    def record(self) -> dict:
        """The two fields a job's account carries: ``kwargs`` and ``assets``."""
        return {"kwargs": dict(self.given), "assets": dict(self.assets)}

    def digests(self) -> dict:
        """The files by kwarg name, as a report's composition compares them (``assets``)."""
        return {name: a["sha256"] for name, a in self.assets.items()}

    def verify(self) -> None:
        """ValueError when a file is no longer the one that was digested."""
        for name, a in self.assets.items():
            try:
                now = sha256_of(a["file"])
            except OSError as e:
                raise ValueError(
                    f"--kwargs: {name}'s file {a['file']} can no longer be read: {e.strerror or e}"
                ) from None
            if now != a["sha256"]:
                raise ValueError(
                    f"--kwargs: {name}'s file {a['file']} changed while the job ran (SHA-256 "
                    f"{a['sha256'][:12]} when the job read it, {now[:12]} now): the record would "
                    "name bytes the environment was not given"
                )

    def make(self, env_id: str):
        """``gymnasium.make(env_id, **kwargs)``, with every file the same before and after."""
        import gymnasium

        self.verify()
        call = {**self.given, **{k: a["file"] for k, a in self.assets.items()}}
        try:
            env = gymnasium.make(env_id, **call)
        except TypeError as e:
            # A constructor that takes no such argument is the operator's to read, not a traceback.
            # Any other TypeError is a fault inside the constructor, and keeps its own traceback.
            if not _unexpected_keyword(e, call):
                raise
            raise ValueError(f"--kwargs: {env_id} does not take them: {e}") from None
        try:
            self.verify()
        except ValueError:
            env.close()
            raise
        return env


def _unexpected_keyword(error: TypeError, call: dict) -> bool:
    """Whether a TypeError out of ``gymnasium.make`` is Python's refusal of one of the kwargs' names
    (it says which keyword was unexpected), and not some other fault that happens to be a TypeError."""
    match = re.search(r"got an unexpected keyword argument '([^']*)'", str(error))
    return match is not None and match.group(1) in call


def first_observation(env, seed: int) -> list[float]:
    """The observation of a reset from ``seed``, as the numbers a setup file carries exactly."""
    import numpy as np

    obs, _ = env.reset(seed=seed)
    return np.asarray(obs, dtype=np.float64).reshape(-1).tolist()


def _checkable_first(kwargs: EnvKwargs, env, seed: int) -> dict | None:
    """The first observation a child's environment must repeat, or None where that says nothing.

    Only a job given kwargs is held to it (without any, the child's environment is made as it
    always was), and only on an environment whose reset repeats itself from one seed here: one
    that draws from the process's own generator, or whose observation is no array of numbers,
    would differ in the child whatever the kwargs."""
    record = kwargs.record()
    if not record["kwargs"] and not record["assets"]:
        return None
    try:
        once, again = first_observation(env, seed), first_observation(env, seed)
    except (TypeError, ValueError):
        return None
    import numpy as np

    if not np.array_equal(once, again, equal_nan=True):
        return None
    return {"seed": seed, "observation": once}


def child_setup(kwargs: EnvKwargs, env_id: str, env, seed: int) -> dict:
    """What a sandboxed child needs to make this process's environment (:func:`make_as_parent`):
    the id, the kwargs with their digests, the working directory they were read in, and, where
    it can be checked (:func:`_checkable_first`), the first observation of ``env`` (one this
    process made) from ``seed``, which the child's must equal."""
    return {
        "env": env_id,
        "env_kwargs": kwargs.record(),
        "env_cwd": kwargs.cwd,
        "env_first": _checkable_first(kwargs, env, seed),
    }


def make_as_parent(setup: dict):
    """In a sandboxed child, before it enters the sandbox: the environment its parent made.

    Made in the parent's working directory, with the files held to the parent's digests. Where the
    parent sent a first observation, it is then reset once in the child's own directory, where it
    will run: ValueError when that observation is not the parent's."""
    import numpy as np

    record = setup["env_kwargs"]
    kwargs = EnvKwargs(dict(record["kwargs"]), dict(record["assets"]), setup["env_cwd"])
    own = os.getcwd()
    os.chdir(kwargs.cwd)
    try:
        env = kwargs.make(setup["env"])
    finally:
        os.chdir(own)
    first = setup["env_first"]
    if first is None:
        return env
    try:
        got = first_observation(env, first["seed"])
    except BaseException:
        env.close()
        raise
    if not np.array_equal(got, first["observation"], equal_nan=True):
        env.close()
        raise ValueError(
            f"--kwargs: the sandboxed child's {setup['env']} is not the job's: reset from seed "
            f"{first['seed']} it observes {got}, and the job's observed {first['observation']} "
            "(an environment that reads a relative path after it is made reads it against the "
            "sandbox's directory there; give it absolute paths)"
        )
    return env
