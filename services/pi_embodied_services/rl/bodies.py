"""Parametric bodies (``evo/morphology``): a swimmer described by numbers, its MJCF, and the body job.

    {
      "version": 1,
      "family": "swimmer",
      "links": [{"length": 1.0, "radius": 0.1}, {"length": 1.0, "radius": 0.1}, {"length": 1.0, "radius": 0.1}],
      "joints": [{"range": 1.75, "gear": 150}, {"range": 1.75, "gear": 150}]
    }

A body is a planar chain of capsules in a viscous medium, as Gymnasium's Swimmer is: ``links``,
head first, each with the ``length`` of its straight part and its ``radius`` in metres, and one
``joints`` entry per pair of neighbours, a hinge that turns ``range`` radians either way and whose
motor has the ``gear`` (the torque at full command). The example is Swimmer's own body. A proposer
(a model, or a person) gives these numbers and nothing else: there is no name, no free text and no
structure to choose but the number of links.

Validation is strict, because the parameters are the only thing of a proposer's that reaches the
simulator: an unknown key is refused at every level, as are a duplicate JSON key, a number that is
not finite or is outside its bounds (:data:`LINKS`, :data:`LENGTH`, :data:`RADIUS`, :data:`RANGE`,
:data:`GEAR`), a count of joints that is not one less than the links', and links longer in all than
:data:`TOTAL_LENGTH`. :func:`load` reads a file's text and :func:`validate` a parsed object; both
return a :class:`Body`, the normal form (every number a float), or raise :class:`ParamsError` naming
the field.

:func:`to_mjcf` writes the MuJoCo model of a validated body. It writes every element and attribute
itself, from the numbers: the whole model, with no ``include``, mesh, texture or plugin, and nothing
of Gymnasium's asset files. The same parameters give the same bytes (numbers are written as
Python's shortest text that reads back as the same double), and every attribute is escaped as the
scene compiler's are, though no text of a proposer's is ever one. The head carries the three planar
joints (two slides and a hinge) that let the chain move in the plane; contacts are off, since the
links of a chain overlap at their joints and there is nothing else to touch; the medium's density
and viscosity, the timestep and the integrator are Swimmer's.

:func:`read_body` is the other direction, for whoever is handed a ``body.xml`` (the environment):
it reads the parameters back out of the file, compiles them again, and takes the file only when
those bytes are the file's. So a file is accepted exactly when this compiler wrote it, and a
hand-edited one brings in no file, mesh or plugin.

The body job checks, compiles and loads one parameter file:

    python -m pi_embodied_services.rl.bodies --params params.json --out <dir>

``<dir>`` (which must not hold a ``body.json`` yet) gets ``params.json`` (the bytes as given),
``body.xml`` and ``body.json``, the account: the format, the family, the parameters in normal form,
the two files with the SHA-256 of their bytes, the compiler's version, MuJoCo's version, what
MuJoCo loaded (bodies, motors, mass), and the audit below. The last line printed is the path of
``body.json``. Exit 0 when the account was written; 4 when validation or the audit refused the
parameters (nothing is written; the reason is the last line of stderr); 1 on anything else (no
MuJoCo, a directory that cannot be written).

Numbers inside the bounds can still describe a body the simulator cannot integrate: thin links
weigh little, and a strong motor on them gives accelerations the timestep does not resolve, so a
velocity grows by orders of magnitude within a step or two until MuJoCo warns and resets the state.
A policy trained on such a body is rewarded for the blow-up, not for swimming. So the job audits
the compiled body before it writes anything (:func:`audit`; the scene audit, ``scenes/audit.py``,
is not the one run: it settles free bodies on a ground, and a body has neither). From a jittered
pose it simulates :data:`AUDIT_STEPS` steps under each of :data:`STROKES`: no command, then full
commands held, alternated and drawn at random. A body is unstable (:func:`unstable`) once a
coordinate is not finite, moves faster than :data:`MAX_SPEED`, or MuJoCo counted a bad-state
warning; the first stroke that makes it so refuses the parameters, and the account of a body that
passed records the strokes, their length, the bound and the fastest any coordinate moved. The audit
is a screen and no proof: a body may pass it and still go unstable under other commands, which is
why the environment (``rl/swimmer.py``) holds every step to the same test.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from pathlib import Path
from xml.sax.saxutils import quoteattr

#: The parameter format this module reads (``version``), and the one family it knows.
FORMAT = 1
FAMILY = "swimmer"
#: The compiler's version: it changes whenever the same parameters would give other bytes.
COMPILER = 1
#: The longest parameter text taken, and the longest body file read back.
PARAMS_BYTES = 16 << 10
BODY_BYTES = 64 << 10
#: Bounds (inclusive): the number of links, then per link and per joint.
LINKS = (3, 6)
LENGTH = (0.2, 2.0)
RADIUS = (0.02, 0.2)
RANGE = (0.2, 2.5)
GEAR = (10.0, 300.0)
#: The most the links' lengths may add up to, in metres.
TOTAL_LENGTH = 6.0
#: Slack of the total-length test: a sum of doubles that is the bound up to rounding is taken.
TOTAL_TOL = 1e-9

#: The model's constants: Swimmer's medium, timestep, integrator and joint armature.
TIMESTEP = 0.01
MEDIUM_DENSITY = 4000.0
VISCOSITY = 0.1
ARMATURE = 0.1
LINK_DENSITY = 1000.0
MODEL = "pi_swimmer"
FORMAT_KEY = "pi_body_format"
#: The fastest a coordinate of a body may move before the simulation counts as unstable: m/s for the
#: head's two slides, rad/s for its turning and for the joints. The bodies that swim stay below a few
#: hundred under full commands (the fastest joint seen was near 140 rad/s); one that diverges passes
#: ten thousand within a step or two. MuJoCo's own test is 1e10, long after the reward is nonsense.
MAX_SPEED = 1000.0
#: The audit: simulation steps per stroke (8 s, the length of an episode of ``PiSwimmer-v0``), the
#: steps a command is held for (the environment's frame skip), the jitter of the starting pose and
#: the seed of the jitter and of the random stroke.
AUDIT_STEPS = 800
AUDIT_HOLD = 4
AUDIT_NOISE = 0.1
AUDIT_SEED = 0
#: The strokes of the audit, in the order they are run.
STROKES = ("no", "full", "alternating", "random")
#: The exit status of parameters refused by validation (the scene job's for a refused spec).
EXIT_REFUSED = 4


class ParamsError(ValueError):
    """The parameters are refused; the message names the field and what is wrong with it."""


class BodyError(ValueError):
    """A body file is not one this compiler wrote."""


@dataclass(frozen=True)
class Body:
    """Validated parameters in normal form: what :func:`validate` returns and the compiler takes."""

    params: dict

    @property
    def links(self) -> list[dict]:
        return self.params["links"]

    @property
    def joints(self) -> list[dict]:
        return self.params["joints"]


def _object(value, where: str, keys: tuple[str, ...]) -> dict:
    if not isinstance(value, dict):
        raise ParamsError(f"{where} must be an object")
    for key in value:
        if key not in keys:
            raise ParamsError(
                f"{where} has the unknown key {str(key)[:40]!r}; its keys are {', '.join(keys)}"
            )
    for key in keys:
        if key not in value:
            raise ParamsError(f"{where} needs {key}")
    return value


def _number(value, where: str, bounds: tuple[float, float]) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ParamsError(f"{where} must be a number")
    try:
        number = float(value)
    except OverflowError:
        number = math.inf
    if not math.isfinite(number):
        raise ParamsError(f"{where} must be a finite number")
    low, high = bounds
    if not low <= number <= high:
        raise ParamsError(f"{where} must be in [{low:g}, {high:g}], not {number:g}")
    return number


def validate(value) -> Body:
    """The normal form of parsed parameters; ParamsError when they are refused."""
    top = _object(value, "the parameters", ("version", "family", "links", "joints"))
    # A bool is an int to Python: true is not the version 1.
    if isinstance(top["version"], bool) or top["version"] != FORMAT:
        raise ParamsError(f"version must be {FORMAT}: the one format this reader takes")
    if top["family"] != FAMILY:
        raise ParamsError(f"family must be {FAMILY!r}: the one family of bodies there is")  # fmt: skip
    links, joints = top["links"], top["joints"]
    if not isinstance(links, list) or not LINKS[0] <= len(links) <= LINKS[1]:
        raise ParamsError(f"links must be a list of {LINKS[0]} to {LINKS[1]} links")
    if not isinstance(joints, list) or len(joints) != len(links) - 1:
        raise ParamsError(
            f"joints must be a list of {len(links) - 1} joints: one between each two of the {len(links)} links"
        )
    out_links, out_joints = [], []
    for i, link in enumerate(links):
        _object(link, f"links[{i}]", ("length", "radius"))
        out_links.append(
            {
                "length": _number(link["length"], f"links[{i}].length", LENGTH),
                "radius": _number(link["radius"], f"links[{i}].radius", RADIUS),
            }
        )
    for i, joint in enumerate(joints):
        _object(joint, f"joints[{i}]", ("range", "gear"))
        out_joints.append(
            {
                "range": _number(joint["range"], f"joints[{i}].range", RANGE),
                "gear": _number(joint["gear"], f"joints[{i}].gear", GEAR),
            }
        )
    total = math.fsum(link["length"] for link in out_links)
    if total > TOTAL_LENGTH + TOTAL_TOL:
        raise ParamsError(
            f"the links are {total:g} m long in all; at most {TOTAL_LENGTH:g} m is taken"
        )
    return Body(
        {"version": FORMAT, "family": FAMILY, "links": out_links, "joints": out_joints}
    )


def _constant(name: str):
    raise ParamsError(f"the parameters hold {name}, which is not JSON")


def _pairs(pairs):
    seen = {}
    for key, value in pairs:
        if key in seen:
            raise ParamsError(f"the key {str(key)[:40]!r} is there twice")
        seen[key] = value
    return seen


def load(text: str | bytes) -> Body:
    """The normal form of a parameter file's text; ParamsError when it is refused."""
    raw = text.encode("utf-8") if isinstance(text, str) else text
    if len(raw) > PARAMS_BYTES:
        raise ParamsError(
            f"the parameters are {len(raw)} bytes; at most {PARAMS_BYTES} are taken"
        )
    try:
        value = json.loads(
            raw.decode("utf-8"), parse_constant=_constant, object_pairs_hook=_pairs
        )
    except ParamsError:
        raise
    except (ValueError, RecursionError):
        raise ParamsError("the parameters are not JSON") from None
    return validate(value)


# ---------------------------------------------------------------------------
# The compiler


def _num(x: float) -> str:
    return repr(float(x))


def _nums(xs) -> str:
    return " ".join(_num(x) for x in xs)


def _tag(name: str, attrs: dict[str, str], close: bool = True) -> str:
    inner = "".join(f" {key}={quoteattr(value)}" for key, value in attrs.items())
    return f"<{name}{inner}{'/' if close else ''}>"


def _planar(name: str, kind: str, axis: tuple[int, int, int]) -> str:
    return _tag(
        "joint",
        {"name": name, "type": kind, "axis": _nums(axis), "armature": _num(ARMATURE)},
    )


def to_mjcf(body: Body) -> str:
    """The MJCF text of a validated body. TypeError for anything that is not ``validate``'s result."""
    if not isinstance(body, Body):
        raise TypeError("to_mjcf takes validated parameters (bodies.validate or bodies.load)")  # fmt: skip
    lines = [
        _tag("mujoco", {"model": MODEL}, close=False),
        "\t" + _tag("compiler", {"angle": "radian"}),
        "\t"
        + _tag(
            "option",
            {
                "timestep": _num(TIMESTEP),
                "integrator": "RK4",
                "density": _num(MEDIUM_DENSITY),
                "viscosity": _num(VISCOSITY),
                "gravity": _nums((0, 0, 0)),
            },
            close=False,
        ),
        "\t\t" + _tag("flag", {"contact": "disable"}),
        "\t</option>",
        "\t<custom>",
        "\t\t" + _tag("numeric", {"name": FORMAT_KEY, "data": _num(FORMAT)}),
        "\t</custom>",
        "\t<worldbody>",
    ]
    # Each link hangs off the tail of the one before it, so the chain lies along -x from the head at
    # the origin and swims towards +x.
    at = 0.0
    for i, link in enumerate(body.links):
        pad = "\t" * (2 + i)
        lines.append(
            pad
            + _tag("body", {"name": f"link{i}", "pos": _nums((at, 0, 0))}, close=False)
        )
        if i == 0:
            lines.append(pad + "\t" + _planar("root_x", "slide", (1, 0, 0)))
            lines.append(pad + "\t" + _planar("root_y", "slide", (0, 1, 0)))
            lines.append(pad + "\t" + _planar("root_yaw", "hinge", (0, 0, 1)))
        else:
            turn = body.joints[i - 1]["range"]
            lines.append(
                pad
                + "\t"
                + _tag(
                    "joint",
                    {
                        "name": f"joint{i}",
                        "type": "hinge",
                        "axis": _nums((0, 0, 1)),
                        "limited": "true",
                        "range": _nums((-turn, turn)),
                        "armature": _num(ARMATURE),
                    },
                )
            )
        lines.append(
            pad
            + "\t"
            + _tag(
                "geom",
                {
                    "name": f"link{i}",
                    "type": "capsule",
                    "fromto": _nums((0, 0, 0, -link["length"], 0, 0)),
                    "size": _num(link["radius"]),
                    "density": _num(LINK_DENSITY),
                },
            )
        )
        at = -link["length"]
    for i in reversed(range(len(body.links))):
        lines.append("\t" * (2 + i) + "</body>")
    lines += ["\t</worldbody>", "\t<actuator>"]
    for i, joint in enumerate(body.joints, start=1):
        lines.append(
            "\t\t"
            + _tag(
                "motor",
                {
                    "name": f"motor{i}",
                    "joint": f"joint{i}",
                    "gear": _num(joint["gear"]),
                    "ctrllimited": "true",
                    "ctrlrange": _nums((-1, 1)),
                },
            )
        )
    lines += ["\t</actuator>", "</mujoco>", ""]
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Reading a compiled body back


def _params_in(root: ET.Element) -> dict:
    """The parameters a compiled body's elements state: each link's geom and each motor's joint."""
    links, joints = [], []
    body = root.find("worldbody").find("body")
    while body is not None:
        geom = body.find("geom")
        end = [float(v) for v in geom.attrib["fromto"].split(" ")]
        links.append({"length": -end[3], "radius": float(geom.attrib["size"])})
        if links[1:]:
            joint = body.find("joint")
            joints.append({"range": float(joint.attrib["range"].split(" ")[1])})
        body = body.find("body")
    motors = root.find("actuator").findall("motor")
    if len(motors) != len(joints):
        raise BodyError("the body's motors are not one per joint")
    for joint, motor in zip(joints, motors):
        joint["gear"] = float(motor.attrib["gear"])
    return {"version": FORMAT, "family": FAMILY, "links": links, "joints": joints}


def read_body(text: str | bytes) -> Body:
    """The parameters of a compiled body. BodyError when the text is not a body this compiler wrote:
    the parameters read out of it, compiled again, must be the text byte for byte."""
    raw = text.encode("utf-8") if isinstance(text, str) else text
    if len(raw) > BODY_BYTES:
        raise BodyError(f"the body is {len(raw)} bytes; at most {BODY_BYTES} are read")
    # The compiler writes no declaration, doctype, comment or processing instruction: without them a
    # parser is handed no entity to expand and no file to fetch.
    if b"<!" in raw or b"<?" in raw:
        raise BodyError("the body holds a declaration, a doctype or a comment")
    try:
        root = ET.fromstring(raw.decode("utf-8"))
    except (ET.ParseError, UnicodeDecodeError, ValueError):
        raise BodyError("the body is not well-formed XML") from None
    try:
        body = validate(_params_in(root))
    except BodyError:
        raise
    except (ParamsError, AttributeError, KeyError, IndexError, ValueError, TypeError):
        raise BodyError("the body is not made of what the compiler writes") from None
    # The reading above takes what it needs and overlooks the rest; this comparison overlooks nothing.
    if to_mjcf(body).encode("utf-8") != raw:
        raise BodyError(
            "the body is not the compiler's: its parameters compile to other bytes"
        )
    return body


# ---------------------------------------------------------------------------
# The body job


def loaded(xml: str, body: Body) -> dict:
    """What MuJoCo makes of a compiled body: its version, and the model's bodies, motors and mass.
    ValueError when the model is not the chain the parameters describe (a fault of the compiler's)."""
    import mujoco

    model = mujoco.MjModel.from_xml_string(xml)
    n = len(body.links)
    if (model.nbody, model.nu, model.nq) != (n + 1, n - 1, n + 2):
        raise ValueError(
            f"the compiled body loads as {model.nbody - 1} links with {model.nu} motors, not {n} with {n - 1}"
        )
    return {
        "mujoco": mujoco.__version__,
        "bodies": n,
        "motors": int(model.nu),
        "mass": float(model.body_subtreemass[1]),
    }


def unstable(data) -> bool:
    """Whether a simulation's state is one nothing can be read from: a coordinate that is not finite
    or moves faster than :data:`MAX_SPEED`, or a bad-state warning counted since the last reset
    (MuJoCo then put the state back to the model's default, so the numbers look sound again)."""
    import mujoco
    import numpy as np

    # A comparison with NaN is false, so the first test is of the bound and of finiteness at once.
    return bool(
        not np.abs(data.qvel).max() <= MAX_SPEED
        or not np.isfinite(data.qpos).all()
        or any(
            data.warning[w].number
            for w in (
                mujoco.mjtWarning.mjWARN_BADQPOS,
                mujoco.mjtWarning.mjWARN_BADQVEL,
                mujoco.mjtWarning.mjWARN_BADQACC,
            )
        )
    )


def whole(function, model, data) -> bool:
    """Let MuJoCo compute with ``function`` (``mj_step``, ``mj_forward``). False when it had no memory for all the
    contacts: it then goes on without them and without the joints' stops, and nothing it does says anything of the
    model. (It prints a warning and counts it until the next reset.)"""
    import mujoco

    try:
        function(model, data)
    except mujoco.FatalError as e:
        # The contacts had just enough of it, and the solver's own work none.
        if "out of memory" not in str(e):
            raise
        return False
    full = (mujoco.mjtWarning.mjWARN_CONTACTFULL, mujoco.mjtWarning.mjWARN_CNSTRFULL)
    return not any(data.warning[w].number for w in full)


def _strokes(motors: int) -> dict:
    """Each stroke of :data:`STROKES` as the command of its ``k``-th hold."""
    import numpy as np

    rng = np.random.default_rng(AUDIT_SEED)
    signs = np.array([(-1.0) ** j for j in range(motors)])
    return {
        "no": lambda k: np.zeros(motors),
        "full": lambda k: np.ones(motors),
        # Neighbours pull against each other and swap every fifth hold: the fastest a chain is bent.
        "alternating": lambda k: signs if (k // 5) % 2 == 0 else -signs,
        "random": lambda k: rng.choice([-1.0, 1.0], motors),
    }


def audit(xml: str) -> dict:
    """Simulate a compiled body under each stroke and say what was run. ParamsError, naming the
    stroke and the time, when the body goes unstable: the parameters are then refused."""
    import mujoco
    import numpy as np

    model = mujoco.MjModel.from_xml_string(xml)
    peak = 0.0
    for name, command in _strokes(model.nu).items():
        data = mujoco.MjData(model)
        data.qpos[:] = np.random.default_rng(AUDIT_SEED).uniform(
            -AUDIT_NOISE, AUDIT_NOISE, model.nq
        )
        mujoco.mj_forward(model, data)
        for k in range(AUDIT_STEPS):
            if k % AUDIT_HOLD == 0:
                data.ctrl[:] = command(k // AUDIT_HOLD)
            mujoco.mj_step(model, data)
            if unstable(data):
                raise ParamsError(
                    f"the body is unstable in simulation: under {name} commands a coordinate was not finite or "
                    f"moved faster than {MAX_SPEED:g} m/s or rad/s after {(k + 1) * model.opt.timestep:.2f} s "
                    "(links this thin are too light for motors this strong)"
                )
            peak = max(peak, float(np.abs(data.qvel).max()))
    return {
        "strokes": list(STROKES),
        "seconds": AUDIT_STEPS * float(model.opt.timestep),
        "max_speed": MAX_SPEED,
        "peak_speed": peak,
    }


def run(args) -> dict:
    out = Path(args.out)
    if (out / "body.json").exists():
        raise ValueError(
            f"{out / 'body.json'} already exists: a body job never overwrites another's"
        )
    source = Path(args.params)
    if source.stat().st_size > PARAMS_BYTES:
        raise ParamsError(
            f"the parameters are {source.stat().st_size} bytes; at most {PARAMS_BYTES} are taken"
        )
    raw = source.read_bytes()
    body = load(raw)
    xml = to_mjcf(body).encode("utf-8")
    facts = loaded(xml.decode("utf-8"), body)
    audited = audit(xml.decode("utf-8"))
    out.mkdir(parents=True, exist_ok=True)
    (out / "params.json").write_bytes(raw)
    (out / "body.xml").write_bytes(xml)
    account = {
        "format": FORMAT,
        "family": FAMILY,
        "links": len(body.links),
        "params": body.params,
        "source": {"file": "params.json", "sha256": hashlib.sha256(raw).hexdigest()},
        "xml": {"file": "body.xml", "sha256": hashlib.sha256(xml).hexdigest()},
        "compiler": COMPILER,
        "mujoco": facts["mujoco"],
        "loaded": {k: facts[k] for k in ("bodies", "motors", "mass")},
        "audit": audited,
    }
    (out / "body.json").write_text(
        json.dumps(account, indent=2) + "\n", encoding="utf-8"
    )
    return account


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--params", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args(argv)
    try:
        run(args)
    except ParamsError as e:
        print(f"rl.bodies: {e}", file=sys.stderr)
        return EXIT_REFUSED
    except (ValueError, OSError, ImportError) as e:
        print(f"rl.bodies: {e}", file=sys.stderr)
        return 1
    print(Path(args.out) / "body.json")
    return 0


if __name__ == "__main__":
    sys.exit(main())
