import numpy as np
import pytest

from src.data.generate_numbers.choice_constraints import SHARED_CONSTRAINTS, active_shared, sample_shared
from src.data.paradigms.checker import holds


def test_sampled_constraints_hold_for_the_planted_choices(subtests):
    rng = np.random.default_rng(0)
    for trial in range(50):
        with subtests.test(trial=trial):
            n = int(rng.integers(6, 40))
            planted = {int(i) for i in rng.choice(n, size=int(rng.integers(1, n)), replace=False)}
            shared = sample_shared(rng, SHARED_CONSTRAINTS, n, planted)
            assert set(shared) == set(SHARED_CONSTRAINTS)
            assert holds(shared, planted)


def test_unknown_kind_raises():
    with pytest.raises(ValueError, match="unknown shared constraint"):
        sample_shared(np.random.default_rng(0), ("nope",), 5, {0})


def test_active_shared_keeps_only_spec_constraints():
    data = {"shared": {"budget": {"weight": [1], "limit": 0}, "implies": [[0, 1]]}}
    assert active_shared(data, ("implies",)) == {"implies": [[0, 1]]}
    assert active_shared({}, ("implies",)) == {}


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
