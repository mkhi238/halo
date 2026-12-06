import threading

import pytest

from src.data.llm.llm import BudgetExceeded, ProviderError
from src.data.llm.llm_job_pool import run_jobs


def test_a_failed_job_does_not_drop_the_others():
    def job(n):
        if n == 2:
            raise ProviderError("HTTP 400")
        return n

    assert sorted(run_jobs(job, {f"job {n}": (n,) for n in range(5)}, workers=3)) == [0, 1, 3, 4]


def test_budget_stop_yields_started_jobs_then_raises_and_skips_the_rest():
    started = threading.Barrier(3)
    calls = []

    never = threading.Event()

    def job(n):
        calls.append(n)
        if n < 3:
            started.wait(timeout=5)
            if n == 0:
                raise BudgetExceeded("stop")
        else:
            never.wait(timeout=1)
        return n

    results = []
    with pytest.raises(BudgetExceeded):
        for result in run_jobs(job, {f"job {n}": (n,) for n in range(50)}, workers=3):
            results.append(result)
    assert sorted(results)[:2] == [1, 2]
    assert len(calls) < 50


def test_a_consumer_that_stops_cancels_the_queued_jobs():
    calls = []

    def job(n):
        calls.append(n)
        return n

    for _ in run_jobs(job, {f"job {n}": (n,) for n in range(200)}, workers=1):
        break
    assert len(calls) < 200


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
