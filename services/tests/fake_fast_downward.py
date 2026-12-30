"""A stand-in for Fast Downward's ``fast-downward.py`` in tests: its command line, plan file, log lines and exit codes, over
this package's breadth-first search. A file ``mode`` beside it says how it is to behave."""

import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(os.environ["HOME"]) / "services"))

from pi_embodied_services.symbolic import pddl  # noqa: E402

HERE = Path(__file__).parent


def main(argv):
    mode = (HERE / "mode").read_text() if (HERE / "mode").exists() else ""
    (HERE / "argv").open("a").write(" ".join(argv) + "\n")
    (HERE / "env").write_text("\n".join(sorted(os.environ)))
    if argv == ["--version"]:
        print("24.06.1")
        return 1 if mode == "mute" else 0
    if mode.startswith("exit "):
        print("Traceback: boom", flush=True)
        return int(mode[5:])
    if mode == "sleep":
        # As its driver does: the search is a program of its own.
        if os.fork() == 0:
            time.sleep(3)
            (HERE / "outlived").write_text("")
            os._exit(0)
        time.sleep(30)
    files = [a for a in argv if a in ("domain.pddl", "problem.pddl")]
    domain = pddl.parse_domain(Path(files[0]).read_text())
    problem = pddl.parse_problem(Path(files[1]).read_text(), domain)
    found = pddl.search(problem, pddl.ground(domain, problem), "bfs")
    print("[t=0.01s, 9000 KB] Expanded 5 state(s).\n[t=0.02s, 9000 KB] Expanded until last jump: 3 state(s).")  # fmt: skip
    if found.status == "unsolvable":
        return 11
    steps = [g.show() for g in found.plan]
    out = Path(argv[argv.index("--plan-file") + 1])
    write = lambda path, s: path.write_text("".join(f"{x}\n" for x in s) + f"; cost = {len(s)} (unit cost)\n")  # noqa: E731  # fmt: skip
    if mode == "short":
        steps = steps[:-1]
    if mode == "wrong":
        steps = steps[1:]
    if mode in ("numbered", "late"):
        # LAMA: ever better plans, numbered; the tenth is after the ninth and not after the first.
        for k in (1, 2, 9):
            write(out.with_name(f"plan.{k}"), ["(nonsense)"])
        write(out.with_name("plan.10"), steps)
        return 3 if mode == "numbered" else 23
    write(out, steps)
    return 0


sys.exit(main(sys.argv[1:]))
