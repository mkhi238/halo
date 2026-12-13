"""Map jobs over a process pool, skipping a job whose worker dies in native code instead of losing the whole run."""

import logging
from collections.abc import Callable, Iterator
from concurrent.futures import ProcessPoolExecutor, as_completed
from concurrent.futures.process import BrokenProcessPool
from typing import Any

logger = logging.getLogger(__name__)


def map_surviving_crashes(fn: Callable[..., Any], jobs: list[tuple], workers: int) -> Iterator[Any]:
    """Yield fn(*job) as jobs finish. When a worker dies, the jobs that may have been running are retried one at a
    time and a job that kills its own worker is logged and skipped; an exception raised by fn propagates."""
    queue = list(jobs)
    while queue:
        unfinished = []
        pool = ProcessPoolExecutor(workers)
        try:
            futures = {pool.submit(fn, *job): index for index, job in enumerate(queue)}
            for future in as_completed(futures):
                try:
                    result = future.result()
                except BrokenProcessPool:
                    unfinished.append(futures[future])
                    continue
                yield result
        finally:
            pool.shutdown(cancel_futures=True)
        unfinished = [queue[index] for index in sorted(unfinished)]
        suspects, queue = unfinished[: 2 * workers + 1], unfinished[2 * workers + 1 :]
        for job in suspects:
            with ProcessPoolExecutor(1) as alone:
                try:
                    result = alone.submit(fn, *job).result()
                except BrokenProcessPool:
                    logger.warning("job %s killed its worker; skipped", job[:2])
                    continue
            yield result
