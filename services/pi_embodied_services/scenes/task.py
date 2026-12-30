"""A task that stands on a scene (``infra/gen_task``), as one file of data.

    {
      "version": 1,
      "name": "cup_in_tray",
      "instruction": "Put the cup into the tray.",
      "scene": "<SHA-256>",
      "agent": {"type": "gripper", "pos": [0, 0, 0.7]},
      "start": {"cabinet/door": [0.0, 0.3], "cabinet/drawer": 0.1},
      "goal": {"all": [{"in": ["cup", "tray"]}, {"not": {"held": "cup"}}]},
      "never": [{"moved": "glass", "by": 0.05}],
      "horizon": 200,
      "program": "def reward(state, action): ..."
    }

- ``scene`` is a scene spec of version 2, or a template of many (``variants.py``): the object itself, or the SHA-256 the
  asset store keeps its text under. Of a template every episode has a scene of its own, drawn by the episode's seed.
- ``agent`` is who acts: ``robot``, the scene's own, each of its joints driven to a place, or ``gripper``, two fingers
  on a hand that goes anywhere and turns about the vertical. Left out it is the robot of a scene that has one. ``pos`` is
  the gripper's, where it begins.
- ``start`` puts joints of the scene's assets somewhere, or anywhere between two values, drawn by the seed.
- ``goal`` is what has to hold (``goals.py``), and ``never`` what ends the episode as failed when it ever holds.
- ``horizon`` is the number of steps an episode has, each of :data:`STEP_S` seconds.
- ``program`` is Python text for what data cannot say. It defines some of ``reward(state, action)``, ``success(state)``,
  ``observe(state)`` and ``reset(state, draws)`` and runs in a process of its own (``functions.py``). ``success`` is asked
  beside the goal, and both must hold; a task has a goal, a ``success``, or both.

:func:`load` returns a checked :class:`Task` or raises SpecError. Whether the names of the goal are in the scene is seen
when ``task_env`` makes the scene. A task that is kept has a directory :data:`FILES` beside its file, an asset store with
what it is made of and no more.
"""

from __future__ import annotations

import ast
import hashlib
import json
import re
from dataclasses import dataclass

from pi_embodied_services.rl.reward import RewardError, check_function
from pi_embodied_services.scenes import spec as base
from pi_embodied_services.scenes.asset_store import DIGEST, AssetStore
from pi_embodied_services.scenes.spec import SPEC_BYTES, WIDE, SpecError

FORMAT = 1
#: The directory beside a task's file that ``task_env`` reads when no other store is named.
FILES = "files"
#: The longest task file, a scene in it whole.
TASK_BYTES = 2 * SPEC_BYTES
#: Seconds of simulation of one step: 25 of the compiler's.
FRAME_SKIP = 25
STEP_S = 0.05
MAX_HORIZON = 5000
MAX_NEVER = 16
PROGRAM_BYTES = 64 << 10
AGENTS = ("gripper", "robot")
#: The functions a program may define, and what each takes.
SIGNATURES = {
    "reward": ("state", "action"),
    "success": ("state",),
    "observe": ("state",),
    "reset": ("state", "draws"),
}
#: One line a person can read, in any language: no control characters.
_LINE = re.compile(r"[^\x00-\x1f\x7f-\x9f\u2028\u2029]{1,500}\Z")
#: A digest anywhere in a file's text.
_NAMED = re.compile(rb'"([0-9a-f]{64})"')


@dataclass(frozen=True)
class Task:
    #: The task as given, its scene by digest or whole.
    spec: dict
    #: The parsed scene, or template of scenes, that nobody has checked yet.
    scene: dict
    #: The functions the program defines.
    functions: tuple[str, ...]

    @property
    def template(self) -> bool:
        return "variants" in self.scene


def check_program(source) -> tuple[str, ...]:
    """The names of the functions a program defines; SpecError when it is none that may be asked."""
    if not isinstance(source, str) or len(source.encode("utf-8", "replace")) > PROGRAM_BYTES:  # fmt: skip
        raise SpecError(f"program must be Python text of at most {PROGRAM_BYTES} bytes")
    try:
        body = ast.parse(source).body
    except (SyntaxError, ValueError, RecursionError, MemoryError) as e:
        line = f": line {e.lineno}: {e.msg}" if isinstance(e, SyntaxError) else ""
        raise SpecError(f"the program does not parse{line}") from None
    names = {n.name for n in body if isinstance(n, ast.FunctionDef)}
    found = tuple(n for n in SIGNATURES if n in names)
    if not found:
        raise SpecError(f"the program defines none of {', '.join(SIGNATURES)}")
    for name in found:
        try:
            check_function(source, name, SIGNATURES[name], "program")
        except RewardError as e:
            raise SpecError(str(e)) from None
    return found


def load(raw: bytes, store: AssetStore | None = None) -> Task:
    value = base.parse(raw, TASK_BYTES)
    base._object(
        value,
        "the task",
        ("version", "name", "instruction", "scene", "horizon"),
        ("agent", "start", "goal", "never", "program"),
    )
    if type(value["version"]) is not int or value["version"] != FORMAT:
        raise SpecError(f"the task's version must be {FORMAT}")
    base._name(value["name"], "name")
    if not isinstance(value["instruction"], str) or not _LINE.match(value["instruction"]) or not value["instruction"].strip():  # fmt: skip
        raise SpecError("instruction must be one line of 1 to 500 characters")
    horizon = value["horizon"]
    if type(horizon) is not int or not 1 <= horizon <= MAX_HORIZON:
        raise SpecError(f"horizon must be a whole number from 1 to {MAX_HORIZON}")
    agent = base._object(value.get("agent", {}), "agent", (), ("type", "pos"))
    if agent.get("type", "gripper") not in AGENTS:
        raise SpecError(f"agent.type must be one of {', '.join(AGENTS)}")
    if "pos" in agent:
        if agent.get("type") != "gripper":
            raise SpecError("agent.pos is the gripper's: agent.type must be gripper")
        base._vector(agent["pos"], "agent.pos", 3, -10.0, 20.0)
    if not isinstance(value.get("start", {}), dict):
        raise SpecError("start must be an object of joints")
    never = value.get("never", [])
    if not isinstance(never, list) or len(never) > MAX_NEVER:
        raise SpecError(f"never must be a list of at most {MAX_NEVER} goals")
    functions = check_program(value["program"]) if "program" in value else ()
    if "goal" not in value and "success" not in functions:
        raise SpecError("the task needs a goal, or a program that defines success")
    scene = value["scene"]
    if isinstance(scene, str):
        if store is None:
            raise SpecError("scene is a file of the asset store, and no store was named")  # fmt: skip
        scene = base.parse(store.get(scene, SPEC_BYTES, "scene"), SPEC_BYTES)
    if not isinstance(scene, dict) or type(scene.get("version")) is not int or scene["version"] != WIDE:  # fmt: skip
        raise SpecError(f"scene must be a scene spec of version {WIDE}")
    return Task(value, scene, functions)


def pack(task: Task, store: AssetStore | None, into: AssetStore) -> bytes:
    """Put everything the task is made of into another store, and return its text with the scene named by digest there:
    what is kept of a task. The two together need nothing else to be made again."""
    scene = task.spec["scene"]
    raw = store.get(scene, SPEC_BYTES, "scene") if isinstance(scene, str) else text_of(scene)  # fmt: skip
    for one in (raw, *(Loaded.of(store, raw).held.values() if store else ())):
        into.put(one)
    return text_of({**task.spec, "scene": sha256(raw)})


def text_of(value: dict) -> bytes:
    return (json.dumps(value, indent=2, allow_nan=False, ensure_ascii=False) + "\n").encode("utf-8")  # fmt: skip


class Loaded(AssetStore):
    """The files of a store a task can come to need, read once and kept in memory: a process that has given up its rights
    (``rl/sandbox.py``) may not be able to open the store any more, and draws scenes of the template all the same."""

    def __init__(self, root, held: dict[str, bytes]):
        super().__init__(root)
        self.held = held

    @classmethod
    def of(cls, store: AssetStore, *texts: bytes) -> Loaded:
        """What these texts name, and what that names in turn."""
        from pi_embodied_services.scenes import mesh

        held, left = {}, list(texts)
        while left:
            for name in _NAMED.findall(left.pop()):
                digest = name.decode()
                if digest in held:
                    continue
                try:
                    held[digest] = raw = store.get(digest, mesh.MESH_BYTES, "a file")
                except SpecError:
                    # No file of the store, or none that can be read: refused where it is asked for, by its place there.
                    continue
                # A record names its meshes. Nothing else of the store names a file of it.
                if raw[:1] == b"{":
                    left.append(raw)
        return cls(store.root, held)

    def for_one_scene(self) -> AssetStore:
        out = Loaded(self.root, self.held)
        out.shapes = {}
        return out

    def get(self, digest: str, limit: int, what: str) -> bytes:
        if not isinstance(digest, str) or not DIGEST.match(digest):
            raise SpecError("a file of the asset store is named by its SHA-256, 64 digits 0-9 a-f")  # fmt: skip
        raw = self.held.get(digest)
        if raw is None:
            raise SpecError(f"{what} {digest} is not in the asset store")
        if len(raw) > limit:
            raise SpecError(f"{what} {digest} is over the {limit} bytes that are taken")
        return raw


def sha256(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()
