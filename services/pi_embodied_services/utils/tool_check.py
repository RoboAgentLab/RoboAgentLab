"""The form of a harness's tools (``evo/tool``): what ``tools/<name>.py`` of a harness folder may hold.

A tool is one Python function that a code-mode program calls by the file's name, beside the robot's
primitives. It computes: it gets no primitive, no helper and no other tool, only ``np`` and ``math``.

A skill (``evo/skill``) is a tool whose public function's first parameter is :data:`ROBOT`
(``def stack(robot, a, b)``). The program calls it without that argument (``stack(a, b)``) and it gets
the primitives it names, as ``robot.<primitive>``: the stubs the program itself calls, with the run's
budget, limits and log. So that its text says which, ``robot`` is used in no other way than
``robot.<name>(...)`` and as the first argument of a function of the file whose first parameter is ``robot``
too (:func:`_robot_uses`).

A skill may also call the other tools and skills it is given with, in the same way: ``robot.<tool>(...)``. In a
list (:func:`check_all`) a skill's ``uses`` are its primitives and ``skills`` the tools and skills it calls; a skill that
would come to call itself is refused (:func:`compose`).

:func:`check` reads a tool's text with ``ast.parse`` and never runs it. What it accepts:

* at the top level a docstring, imports, constants and functions, nothing else, so loading a tool
  defines things and runs nothing: a constant is a literal, a container of them, arithmetic of them or
  a name like ``np.pi``, and never a call; a default value and an annotation are held to the same;
* one public function, named as the file, with a docstring of at most :data:`MAX_DOC` characters and no
  decorator; ``_private`` helpers beside it;
* imports of ``math``, ``numpy`` and the parts of numpy in :data:`NUMPY_PARTS`, which the sandboxed child
  has loaded before it gives up its uid (``code_exec.PRELOAD``): another module may not load after that;
* no name or attribute in :data:`FORBIDDEN`, and none with two leading and two trailing underscores;
* a name that is not reserved: the caller passes Python's builtins, the program's own globals and the
  robot's primitives of every tier (``code_exec.reserved_names``).

This checks form. It is no sandbox: numpy's own file functions (``np.load``, ``np.save``, ``np.memmap``)
get past it, and so would a trick this list does not know. The boundary is the one every program of code
mode runs behind (``utils/code_exec.py``): a process of its own under the sandbox uid, with its limits. A
tool is loaded there, after the uid drop, and nowhere else.

``python -m pi_embodied_services.utils.tool_check <harness or tools folder>`` prints each tool's
description, or why it is refused, and exits 0 or 1. It knows no robot, so a name that is a primitive's
is refused only as a run starts.
"""

from __future__ import annotations

import ast
import builtins
import hashlib
import json
import keyword
import re
import sys
from collections.abc import Iterable, Iterator
from pathlib import Path

#: The modules a tool may import, and the parts of numpy among them.
IMPORTS = ("math", "numpy")
NUMPY_PARTS = ("numpy.linalg", "numpy.random", "numpy.fft")
#: Names (and attributes) no tool may use: what reads a file, runs text or reaches a name by its string.
FORBIDDEN = frozenset(
    "open exec eval compile input breakpoint globals locals vars getattr setattr delattr __import__".split()
)
MAX_DOC = 1000
#: As ``src/infra/harness.ts`` has them.
MAX_TOOLS = 32
MAX_BYTES = 64 * 1024
NAME = re.compile(r"[a-z][a-z0-9_]*")
_DUNDER = re.compile(r"__.*__")
#: The first parameter that makes a tool a skill: the primitives of the robot, by attribute.
ROBOT = "robot"
#: Python's own names, which a tool's would hide from the program that calls it.
PYTHON_NAMES = (
    frozenset(dir(builtins)) | frozenset(keyword.kwlist) | frozenset(keyword.softkwlist)
)


class ToolError(ValueError):
    """Why a tool, or a list of tools, is refused."""


def imported(tree: ast.AST) -> Iterator[tuple[str, int]]:
    """Every module ``tree`` imports, anywhere in it, as ``(dotted name, line)``; a relative import is ``""``.
    ``from a.b import c`` gives ``a.b``: whether ``c`` is a module of it cannot be told from the text."""
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                yield alias.name, node.lineno
        elif isinstance(node, ast.ImportFrom):
            yield (node.module or "") if node.level == 0 else "", node.lineno


def _static(node: ast.AST | None) -> bool:
    """Whether evaluating ``node`` calls nothing: a literal, a container or arithmetic of such, a name, an
    attribute of one (``np.pi``) or a subscript (``list[float]``)."""
    if node is None or isinstance(node, (ast.Constant, ast.Name)):
        return True
    if isinstance(node, (ast.Tuple, ast.List, ast.Set)):
        return all(_static(e) for e in node.elts)
    if isinstance(node, ast.Dict):
        return all(k is not None and _static(k) for k in node.keys) and all(
            _static(v) for v in node.values
        )
    if isinstance(node, ast.UnaryOp):
        return _static(node.operand)
    if isinstance(node, ast.BinOp):
        return _static(node.left) and _static(node.right)
    if isinstance(node, ast.Attribute):
        return _static(node.value)
    if isinstance(node, ast.Subscript):
        return _static(node.value) and _static(node.slice)
    return False


def _def_error(fn: ast.FunctionDef) -> str | None:
    """Why defining ``fn`` would run something, or None: a decorator, a default or an annotation that calls."""
    if fn.decorator_list:
        return f"`{fn.name}` has a decorator (line {fn.lineno}), which would run as the tool loads"
    a = fn.args
    every = [*a.posonlyargs, *a.args, *a.kwonlyargs, *filter(None, (a.vararg, a.kwarg))]
    for value in (
        *a.defaults,
        *a.kw_defaults,
        fn.returns,
        *(arg.annotation for arg in every),
    ):
        if not _static(value):
            return (
                f"`{fn.name}` has a default value or an annotation that is no constant (line {fn.lineno}): "
                "it would run as the tool loads"
            )
    return None


def _takes_robot(fn: ast.FunctionDef) -> bool:
    first = [*fn.args.posonlyargs, *fn.args.args][:1]
    return bool(first) and first[0].arg == ROBOT


def _robot_uses(what: str, tree: ast.Module) -> list[str]:
    """The primitives a skill calls, sorted; a ToolError when its text does not tell them all."""
    takes = {
        f.name: f
        for f in tree.body
        if isinstance(f, ast.FunctionDef) and _takes_robot(f)
    }
    for f in takes.values():
        if len(f.args.defaults) == len(f.args.posonlyargs) + len(f.args.args):
            raise ToolError(
                f"{what}: `{f.name}` gives `{ROBOT}` a default value: the platform passes it"
            )
    firsts = {id([*f.args.posonlyargs, *f.args.args][0]) for f in takes.values()}
    uses: set[str] = set()
    told: set[int] = set()
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        f = node.func
        if (
            isinstance(f, ast.Attribute)
            and isinstance(f.value, ast.Name)
            and f.value.id == ROBOT
        ):
            uses.add(f.attr)
            told.add(id(f.value))
        elif (
            isinstance(f, ast.Name)
            and f.id in takes
            and node.args
            and isinstance(node.args[0], ast.Name)
        ):
            told.add(id(node.args[0]))
    for node in ast.walk(tree):
        if isinstance(node, ast.arg):
            stray = node.arg == ROBOT and id(node) not in firsts
        else:
            stray = (
                isinstance(node, ast.Name) and node.id == ROBOT and id(node) not in told
            )
        if stray:
            raise ToolError(
                f"{what}: line {node.lineno} uses `{ROBOT}` in another way than `{ROBOT}.<primitive>(...)`, or as "
                "the first argument of a function of the file whose first parameter it is: a skill's text says which primitives "
                "it calls"
            )
    if not uses:
        raise ToolError(
            f"{what} takes `{ROBOT}` and calls no primitive of it: leave the parameter out"
        )
    return sorted(uses)


def check(name: str, source: str, reserved: Iterable[str] = ()) -> dict:
    """``{name, signature, doc, sha256}`` of tool ``name`` with text ``source``; a ToolError says why it is none.
    A skill's has ``uses`` too, the primitives it calls, and its signature is what a program calls: no ``robot``.
    ``reserved`` are the names it may not have, besides Python's own. Nothing of ``source`` runs."""
    if not isinstance(name, str) or not NAME.fullmatch(name):
        raise ToolError(f"a tool's name is [a-z][a-z0-9_]*, not {str(name)[:60]!r}")
    what = f"tool `{name}`"
    if not isinstance(source, str):
        raise ToolError(f"{what}: its source is not text")
    if name in PYTHON_NAMES or name in set(reserved):
        raise ToolError(
            f"{what}: the name is taken (Python's own, a global of every program, a helper or a primitive of "
            "this robot): a program that calls it would get the other"
        )
    try:
        tree = ast.parse(source)
    except SyntaxError as e:
        raise ToolError(f"{what} does not parse: line {e.lineno}: {e.msg}") from None
    except (ValueError, RecursionError, MemoryError) as e:
        raise ToolError(f"{what} does not parse ({type(e).__name__})") from None
    try:
        return _checked(name, what, source, tree)
    except RecursionError:
        raise ToolError(f"{what} is nested too deeply to be read") from None


def _checked(name: str, what: str, source: str, tree: ast.Module) -> dict:
    allowed = (*IMPORTS, *NUMPY_PARTS)
    for module, line in imported(tree):
        if module not in allowed:
            raise ToolError(
                f"{what} imports {module or 'a relative module'!r} (line {line}): it may import "
                f"{', '.join(allowed)} only"
            )
    for node in ast.walk(tree):
        if isinstance(node, ast.Name):
            used = node.id
        elif isinstance(node, ast.Attribute):
            used = node.attr
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            used = node.name
        elif isinstance(node, (ast.arg, ast.keyword)):
            used = node.arg
        elif isinstance(node, ast.alias):
            # What it binds: the module's own name is the import rule's.
            used = node.asname
        else:
            used = None
        if used is None:
            continue
        line = getattr(node, "lineno", "?")
        if used in FORBIDDEN:
            raise ToolError(f"{what} uses `{used}` (line {line}), which no tool may")
        if _DUNDER.fullmatch(used):
            raise ToolError(
                f"{what} uses `{used}` (line {line}): no name with two underscores at each end"
            )
    body = list(tree.body)
    if (
        body
        and isinstance(body[0], ast.Expr)
        and isinstance(getattr(body[0], "value", None), ast.Constant)
    ):
        if isinstance(body[0].value.value, str):
            body = body[1:]
    public: list[ast.FunctionDef] = []
    for node in body:
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            continue
        if isinstance(node, ast.FunctionDef):
            why = _def_error(node)
            if why:
                raise ToolError(f"{what}: {why}")
            if not node.name.startswith("_"):
                public.append(node)
            continue
        if isinstance(node, (ast.Assign, ast.AnnAssign)):
            targets = node.targets if isinstance(node, ast.Assign) else [node.target]
            plain = all(isinstance(t, ast.Name) for t in targets)
            annotation = node.annotation if isinstance(node, ast.AnnAssign) else None
            if plain and _static(node.value) and _static(annotation):
                continue
            raise ToolError(
                f"{what}: line {node.lineno} is no constant: at its top level a tool gives a name a literal, a "
                "container or arithmetic of literals, or a name like np.pi, and calls nothing"
            )
        raise ToolError(
            f"{what}: line {node.lineno} is a {type(node).__name__}: the top level of a tool holds a docstring, "
            "imports, constants and functions only"
        )
    if [f.name for f in public] != [name]:
        found = ", ".join(f.name for f in public) or "none"
        raise ToolError(
            f"{what} must define one public function, `{name}`, as its file is named (found: {found}); "
            "a helper's name starts with _"
        )
    fn = public[0]
    doc = ast.get_docstring(fn)
    if not doc or not doc.strip():
        raise ToolError(
            f"{what}: `{name}` has no docstring, which is what the planner reads of it"
        )
    if len(doc) > MAX_DOC:
        raise ToolError(
            f"{what}: its docstring is {len(doc)} characters: at most {MAX_DOC}"
        )
    uses = _robot_uses(what, tree) if _takes_robot(fn) else None
    if uses is not None:
        (fn.args.posonlyargs or fn.args.args).pop(0)
    returns = f" -> {ast.unparse(fn.returns)}" if fn.returns is not None else ""
    return {
        "name": name,
        "signature": f"{name}({ast.unparse(fn.args)}){returns}",
        "doc": doc,
        "sha256": hashlib.sha256(source.encode("utf-8")).hexdigest(),
        **({} if uses is None else {"uses": uses}),
    }


def compose(described: list[dict]) -> list[dict]:
    """``described`` (:func:`check`) with each skill's calls told apart: ``uses`` keeps the names that are none of
    the list, the primitives, and ``skills`` has the others, where it calls any. A ToolError when a skill calls itself,
    directly or through others: every call of one then ends without a limit on its depth."""
    names = {d["name"] for d in described}
    out = []
    for d in described:
        called = [n for n in d.get("uses", ()) if n in names]
        if called:
            d = {
                **d,
                "uses": [n for n in d["uses"] if n not in names],
                "skills": called,
            }
        out.append(d)
    call_order(out)
    return out


def call_order(described: list[dict]) -> list[str]:
    """The names of ``described`` (:func:`compose`), each after the ones it calls; a ToolError names a loop."""
    calls = {d["name"]: d.get("skills", []) for d in described}
    order: list[str] = []
    path: list[str] = []

    def visit(name: str) -> None:
        if name in order:
            return
        if name in path:
            loop = [*path[path.index(name) :], name]
            raise ToolError(
                f"skill `{name}` comes to call itself: {' calls '.join(loop)}"
            )
        path.append(name)
        for other in calls[name]:
            visit(other)
        order.append(path.pop())

    for name in calls:
        visit(name)
    return order


def check_all(tools: object, reserved: Iterable[str] = ()) -> list[dict]:
    """The descriptions of ``tools``, a list of ``{name, source, sha256}`` as a harness gives them, sorted by
    name; a ToolError when it is no such list, holds too many or too much, or one is refused, is not the
    text its digest names or comes to call itself (:func:`compose`)."""
    if not isinstance(tools, list) or not all(isinstance(t, dict) for t in tools):
        raise ToolError("tools is a list of {name, source, sha256}")
    if len(tools) > MAX_TOOLS:
        raise ToolError(f"{len(tools)} tools: at most {MAX_TOOLS}")
    reserved = frozenset(reserved)
    out: list[dict] = []
    size = 0
    for tool in tools:
        if set(tool) != {"name", "source", "sha256"}:
            raise ToolError("tools is a list of {name, source, sha256}")
        described = check(tool["name"], tool["source"], reserved)
        if any(d["name"] == described["name"] for d in out):
            raise ToolError(f"tool `{described['name']}` is given twice")
        if described["sha256"] != tool["sha256"]:
            raise ToolError(
                f"tool `{described['name']}` is not the text its digest names"
            )
        size += len(tool["source"].encode("utf-8"))
        out.append(described)
    if size > MAX_BYTES:
        raise ToolError(
            f"the tools are {size} bytes of source together: at most {MAX_BYTES}"
        )
    return compose(sorted(out, key=lambda d: d["name"]))


def main(argv: list[str] | None = None) -> int:
    args = sys.argv[1:] if argv is None else argv
    if len(args) != 1:
        print(
            "usage: python -m pi_embodied_services.utils.tool_check <harness or tools folder>",
            file=sys.stderr,
        )
        return 1
    folder = Path(args[0])
    folder = folder / "tools" if (folder / "tools").is_dir() else folder
    files = sorted(folder.glob("*.py")) if folder.is_dir() else []
    if not files:
        print(f"{args[0]}: no tools (a harness's are tools/<name>.py)", file=sys.stderr)
        return 1
    # The program's own globals, which code_exec gives every run; a robot's primitives are not known here.
    from pi_embodied_services.utils.code_exec import reserved_names

    reserved = reserved_names(())
    described, refused = [], []
    for file in files:
        try:
            source = file.read_bytes().decode("utf-8")
            described.append(check(file.stem, source, reserved))
        except UnicodeDecodeError:
            refused.append(f"tool `{file.stem}` is not UTF-8 text")
        except ToolError as e:
            refused.append(str(e))
    if not refused:
        try:
            described = compose(described)
        except ToolError as e:
            refused.append(str(e))
    for line in refused:
        print(line, file=sys.stderr)
    if not refused:
        print(json.dumps(described, indent=2))
    return 1 if refused else 0


if __name__ == "__main__":
    sys.exit(main())
