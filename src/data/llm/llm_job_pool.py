"""Run paid LLM jobs on a thread pool so one failing job never discards the results of the others."""

import logging
from collections.abc import Callable, Iterator
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Any

from src.data.llm.llm import BudgetExceeded

logger = logging.getLogger(__name__)


def run_jobs(fn: Callable[..., Any], jobs: dict[str, tuple], workers: int) -> Iterator[Any]:
    """Yield fn(*args) per job as it finishes; a failed job is logged and skipped, a budget stop is raised last."""
    budget_stop: BudgetExceeded | None = None
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = {pool.submit(fn, *args): label for label, args in jobs.items()}
        try:
            for future in as_completed(futures):
                if future.cancelled():
                    continue
                try:
                    result = future.result()
                except BudgetExceeded as exc:
                    if budget_stop is None:
                        budget_stop = exc
                        for pending in futures:
                            pending.cancel()
                    continue
                except Exception:
                    logger.exception("%s: job failed", futures[future])
                    continue
                yield result
        finally:
            for pending in futures:
                pending.cancel()
    if budget_stop is not None:
        raise budget_stop
