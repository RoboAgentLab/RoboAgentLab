"""One task for many things, side by side (``infra/real2sim``)."""

from __future__ import annotations

from collections.abc import Callable
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context


def each(function: Callable, jobs: list[tuple], workers: int) -> list:
    """What ``function`` makes of each job's arguments, in processes of their own when there may be several."""
    if workers < 2 or len(jobs) < 2:
        return [function(*job) for job in jobs]
    with ProcessPoolExecutor(min(workers, len(jobs)), get_context("spawn")) as pool:
        return list(pool.map(function, *zip(*jobs)))
