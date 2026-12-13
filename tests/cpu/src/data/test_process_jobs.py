import os

import pytest

from src.data.process_jobs import map_surviving_crashes


def _square(value):
    if value == 3:
        os.abort()
    if value < 0:
        raise ValueError("negative")
    return value * value


def test_only_the_job_that_kills_its_worker_is_lost():
    results = map_surviving_crashes(_square, [(value,) for value in range(20)], 3)
    assert sorted(results) == [value * value for value in range(20) if value != 3]


def test_an_exception_of_the_job_still_propagates():
    with pytest.raises(ValueError, match="negative"):
        list(map_surviving_crashes(_square, [(-1,)], 2))
