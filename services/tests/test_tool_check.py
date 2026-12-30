"""The form of a harness's tools (``utils/tool_check.py``): what is a tool, every refusal, and that nothing
of a tool's text runs while it is checked."""

from __future__ import annotations

import hashlib

import pytest

from pi_embodied_services.utils import code_exec, tool_check
from pi_embodied_services.utils.tool_check import ToolError, check, check_all

GOOD = '''"""A tool."""
import math
import numpy as np
from numpy.linalg import norm

GAIN = -2.5 * 3
AXES = {"x": [1, 0, 0], "tau": 2 * math.pi}


def _unit(v):
    return np.asarray(v) / norm(v)


def aim(v, gain: float = GAIN, *rest, **more) -> list[float]:
    """Unit vector along v, scaled."""
    return (gain * _unit(v)).tolist()
'''


def tool(name: str, source: str) -> dict:
    return {
        "name": name,
        "source": source,
        "sha256": hashlib.sha256(source.encode()).hexdigest(),
    }


def body(name: str, text: str = "", doc: str = "Does it.") -> str:
    return f'{text}\ndef {name}(x):\n    """{doc}"""\n    return x\n'


def test_a_tool_is_described_by_its_signature_docstring_and_digest():
    d = check("aim", GOOD)
    assert d == {
        "name": "aim",
        "signature": "aim(v, gain: float=GAIN, *rest, **more) -> list[float]",
        "doc": "Unit vector along v, scaled.",
        "sha256": hashlib.sha256(GOOD.encode()).hexdigest(),
    }
    assert check_all([tool("b", body("b")), tool("a", body("a"))])[0]["name"] == "a"


@pytest.mark.parametrize(
    ("name", "source", "why"),
    [
        ("Aim", body("Aim"), r"a tool's name is \[a-z\]"),
        ("a-b", body("a_b"), r"a tool's name is"),
        ("print", body("print"), "the name is taken"),
        ("lambda", "x = 1\n", "the name is taken"),
        ("move", body("move"), "the name is taken"),
        ("np", body("np"), "the name is taken"),
        ("normalize_vector", body("normalize_vector"), "the name is taken"),
        ("t", "def t(:\n", r"does not parse: line 1"),
        ("t", "x = 1\x00\n", "does not parse"),
        ("t", "\ufeff" + body("t"), "does not parse"),
        ("t", body("t", "import os"), r"imports 'os' \(line 1\)"),
        ("t", body("t", "import numpy.polynomial"), "imports 'numpy.polynomial'"),
        ("t", body("t", "from . import x"), "imports 'a relative module'"),
        ("t", body("t", "from scipy.spatial import x"), "imports 'scipy.spatial'"),
        (
            "t",
            'def t(x):\n    """D."""\n    import subprocess\n    return x\n',
            "imports 'subprocess'",
        ),
        (
            "t",
            'def t(x):\n    """D."""\n    return open(x)\n',
            r"uses `open` \(line 3\)",
        ),
        ("t", 'def t(x):\n    """D."""\n    return np.eval(x)\n', "uses `eval`"),
        ("t", 'def t(x):\n    """D."""\n    return x.__class__\n', "uses `__class__`"),
        ("t", 'def t(__x__):\n    """D."""\n    return 1\n', "uses `__x__`"),
        ("t", body("t", "import math as __builtins__"), "uses `__builtins__`"),
        ("t", body("t", "from math import sqrt as getattr"), "uses `getattr`"),
        ("t", body("t", "X = max(1, 2)"), "line 1 is no constant"),
        ("t", body("t", "X = [i for i in range(3)]"), "line 1 is no constant"),
        ("t", body("t", "X = (lambda: 1)"), "line 1 is no constant"),
        ("t", body("t", "X = f'{1}'"), "line 1 is no constant"),
        ("t", body("t", "a.b = 1"), "line 1 is no constant"),
        ("t", body("t", "X: max(1, 2) = 1"), "line 1 is no constant"),
        ("t", body("t", "print('loaded')"), "line 1 is a Expr"),
        ("t", body("t", "class C:\n    pass"), "line 1 is a ClassDef"),
        ("t", body("t", "if True:\n    X = 1"), "line 1 is a If"),
        ("t", body("t", "async def _a():\n    pass"), "line 1 is a AsyncFunctionDef"),
        ("t", body("t", "X = 1\nX += 1"), "line 2 is a AugAssign"),
        ("t", '@staticmethod\ndef t(x):\n    """D."""\n', "`t` has a decorator"),
        ("t", body("t", "@print\ndef _h():\n    pass"), "`_h` has a decorator"),
        (
            "t",
            'def t(x=max(1, 2)):\n    """D."""\n',
            "a default value or an annotation that is no constant",
        ),
        (
            "t",
            'def t(x, *, k=[].append(1)):\n    """D."""\n',
            "a default value or an annotation",
        ),
        (
            "t",
            'def t(x: max(1, 2)):\n    """D."""\n',
            "a default value or an annotation",
        ),
        (
            "t",
            'def t(x) -> max(1, 2):\n    """D."""\n',
            "a default value or an annotation",
        ),
        (
            "t",
            "X = 1\n",
            r"one public function, `t`, as its file is named \(found: none\)",
        ),
        ("t", body("u"), r"\(found: u\)"),
        ("t", body("t") + body("u"), r"\(found: t, u\)"),
        ("t", "def t(x):\n    return x\n", "has no docstring"),
        ("t", body("t", doc=" "), "has no docstring"),
        (
            "t",
            body("t", doc="d" * 1001),
            "its docstring is 1001 characters: at most 1000",
        ),
        (
            "t",
            "x = " + "(" * 5000 + "1" + ")" * 5000 + "\n",
            "does not parse|nested too deeply",
        ),
    ],
)
def test_what_is_no_tool_is_refused_with_the_reason(name, source, why):
    reserved = code_exec.reserved_names(["move", "look"])
    with pytest.raises(ToolError, match=why):
        check(name, source, reserved)


def test_a_docstring_of_the_most_characters_and_a_private_helper_pass():
    assert check("t", body("t", doc="d" * 1000))["doc"] == "d" * 1000
    assert check("t", body("t", "def _t(x):\n    return x\n"))["signature"] == "t(x)"
    with pytest.raises(ToolError, match="source is not text"):
        check("t", b"x")  # type: ignore[arg-type]


def test_the_parts_of_numpy_a_tool_may_import_are_loaded_before_the_uid_drop():
    # After the drop a root server's interpreter may be unreadable: only what PRELOAD holds is sure to load.
    for part in tool_check.NUMPY_PARTS:
        assert part in code_exec.PRELOAD, part
        assert check("t", body("t", f"import {part}\nfrom {part} import *"))
    assert "math" in code_exec.PRELOAD


def test_checking_a_tool_runs_nothing_of_it(tmp_path):
    mark = tmp_path / "ran"
    source = f"open({str(mark)!r}, 'w').close()\n" + body("t")
    with pytest.raises(ToolError, match="uses `open`"):
        check("t", source)
    with pytest.raises(ToolError, match="line 1 is a Expr"):
        check("t", f"np.save({str(mark)!r}, [1])\n" + body("t"))
    assert not mark.exists()
    assert list(tmp_path.iterdir()) == []


def test_a_list_of_tools_is_held_to_its_limits_and_digests():
    with pytest.raises(ToolError, match="tools is a list of"):
        check_all({"a": 1})
    with pytest.raises(ToolError, match="tools is a list of"):
        check_all([{"name": "a", "source": body("a")}])
    with pytest.raises(ToolError, match="tools is a list of"):
        check_all([{**tool("a", body("a")), "path": "/x"}])
    with pytest.raises(ToolError, match="tool `a` is given twice"):
        check_all([tool("a", body("a")), tool("a", body("a"))])
    with pytest.raises(ToolError, match="tool `a` is not the text its digest names"):
        check_all([{**tool("a", body("a")), "sha256": "0" * 64}])
    with pytest.raises(ToolError, match="33 tools: at most 32"):
        check_all([tool(f"t{i}", body(f"t{i}")) for i in range(33)])
    assert len(check_all([tool(f"t{i}", body(f"t{i}")) for i in range(32)])) == 32
    pad = "# " + "x" * 40000 + "\n"
    with pytest.raises(
        ToolError, match=r"the tools are \d+ bytes of source together: at most 65536"
    ):
        check_all([tool("a", pad + body("a")), tool("b", pad + body("b"))])
    with pytest.raises(ToolError, match="the name is taken"):
        check_all([tool("grab", body("grab"))], ["grab"])


def test_the_command_prints_the_descriptions_or_the_refusals(tmp_path, capsys):
    tools = tmp_path / "h" / "tools"
    tools.mkdir(parents=True)
    (tools / "aim.py").write_text(GOOD)
    assert tool_check.main([str(tmp_path / "h")]) == 0
    assert '"signature": "aim(' in capsys.readouterr().out
    assert tool_check.main([str(tools)]) == 0
    capsys.readouterr()
    (tools / "bad.py").write_text("import os\n")
    (tools / "raw.py").write_bytes(b"\xff")
    (tools / "normalize_vector.py").write_text(body("normalize_vector"))
    assert tool_check.main([str(tmp_path / "h")]) == 1
    out = capsys.readouterr()
    assert out.out == ""
    assert (
        "tool `bad` imports 'os'" in out.err
        and "tool `raw` is not UTF-8 text" in out.err
    )
    assert "tool `normalize_vector`: the name is taken" in out.err
    assert tool_check.main([str(tmp_path / "none")]) == 1
    assert tool_check.main([]) == 1


# ---- skills: a tool that takes `robot` -----------------------------------------------------------

SKILL = '''"""A skill."""


def _over(robot, p, dz=0.1):
    robot.move_to([p[0], p[1], p[2] + dz])


def stack(robot, a, b, dz: float = 0.05) -> str:
    """Pick at a and place on b."""
    _over(robot, a)
    robot.pick(a)
    return [robot.place(q) for q in [[b[0], b[1], b[2] + dz]]][0]
'''


def test_a_skill_says_which_primitives_it_calls_and_hides_robot_from_the_program():
    d = check("stack", SKILL)
    assert d["uses"] == ["move_to", "pick", "place"]
    assert d["signature"] == "stack(a, b, dz: float=0.05) -> str"
    # The parameter's position is what makes one: a tool may have an argument of that name elsewhere.
    plain = check("t", 'def t(x, robot):\n    """T."""\n    return robot\n')
    assert "uses" not in plain and plain["signature"] == "t(x, robot)"
    alone = 'def go(robot, /):\n    """Go."""\n    robot.home()\n    go(robot)\n'
    assert check("go", alone)["signature"] == "go()"


@pytest.mark.parametrize(
    ("source", "why"),
    [
        ("    r = robot\n    r.home()\n", "line 3 uses `robot` in another way"),
        ("    f = robot.home\n    f()\n", "line 3 uses `robot` in another way"),
        ("    robot.home()\n    robot = 1\n", "line 4 uses `robot` in another way"),
        ("    robot.home()\n    robot.x = 1\n", "line 4 uses `robot` in another way"),
        ("    robot.home()\n    _h(robot)\n", "line 4 uses `robot` in another way"),
        ("    robot.home()\n    _g(1, robot)\n", "line 4 uses `robot` in another way"),
        ("    f = lambda robot: robot.home()\n", "line 3 uses `robot` in another way"),
        ("    return 1\n", "calls no primitive of it"),
    ],
)
def test_a_skill_whose_text_does_not_tell_its_primitives_is_refused(source, why):
    text = f'def s(robot):\n    """S."""\n{source}\n\ndef _h(x):\n    return x\n\n\ndef _g(robot, y):\n    return y\n'
    with pytest.raises(ToolError, match=why):
        check("s", text)


def test_the_robot_of_a_skill_has_no_default():
    for text in (
        'def s(robot=None):\n    """S."""\n    robot.home()\n',
        'def s(robot):\n    """S."""\n    robot.home()\n\n\ndef _h(robot=None, x=1):\n    robot.home()\n',
    ):
        with pytest.raises(ToolError, match="gives `robot` a default value"):
            check("s", text)


# --- skills that call other tools and skills ----------------------------------------------------


def calling(name: str, *others: str) -> dict:
    lines = "".join(f"    robot.{o}()\n" for o in others)
    return tool(name, f'def {name}(robot):\n    """Calls."""\n{lines}')


def test_a_skill_calls_the_other_tools_of_its_list_by_the_same_form():
    grasp = tool("grasp", 'def grasp(x):\n    """Where."""\n    return x\n')
    out = check_all(
        [calling("stack", "lift", "grasp", "place"), calling("lift", "pick"), grasp]
    )
    by = {d["name"]: d for d in out}
    assert by["stack"]["uses"] == ["place"] and by["stack"]["skills"] == [
        "grasp",
        "lift",
    ]
    assert by["lift"]["uses"] == ["pick"] and "skills" not in by["lift"]
    assert "uses" not in by["grasp"]
    order = tool_check.call_order(out)
    assert order.index("lift") < order.index("stack") > order.index("grasp")
    # Alone, a name of no list is a primitive's, as before.
    alone = check_all([calling("stack", "lift")])
    assert alone[0]["uses"] == ["lift"] and "skills" not in alone[0]
    # One that only calls skills is a skill still.
    only = {d["name"]: d for d in check_all([calling("a", "b"), calling("b", "pick")])}
    assert only["a"]["uses"] == [] and only["a"]["skills"] == ["b"]


@pytest.mark.parametrize(
    ("tools", "loop"),
    [
        ([calling("a", "a")], "a calls a"),
        ([calling("a", "b"), calling("b", "a")], "a calls b calls a"),
        (
            [calling("a", "b"), calling("b", "c"), calling("c", "pick", "b")],
            "b calls c calls b",
        ),
    ],
)
def test_a_skill_that_comes_to_call_itself_is_refused(tools, loop):
    with pytest.raises(ToolError, match=f"comes to call itself: {loop}"):
        check_all(tools)


def test_two_skills_may_call_the_same_one():
    diamond = [
        calling("a", "b", "c"),
        calling("b", "d"),
        calling("c", "d"),
        calling("d", "pick"),
    ]
    assert tool_check.call_order(check_all(diamond)) == ["d", "b", "c", "a"]


def test_the_command_tells_a_loop_in_a_folder(tmp_path, capsys):
    for t in (calling("a", "b"), calling("b", "a")):
        (tmp_path / f"{t['name']}.py").write_text(t["source"])
    assert tool_check.main([str(tmp_path)]) == 1
    assert "comes to call itself" in capsys.readouterr().err
    (tmp_path / "b.py").write_text(calling("b", "pick")["source"])
    assert tool_check.main([str(tmp_path)]) == 0
    assert '"skills": [' in capsys.readouterr().out
