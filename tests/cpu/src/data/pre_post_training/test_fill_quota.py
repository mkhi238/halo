from src.data.pre_post_training.fill_quota import MIN_PASS_RATE, ROUND_PROBLEMS_CAP, VARIANTS, problems_needed


def test_problems_needed_covers_the_shortfall_at_the_pass_rate():
    assert problems_needed(100, 0.5) == 100


def test_problems_needed_floors_the_pass_rate():
    assert problems_needed(40, 0.0) == int(40 / (VARIANTS * MIN_PASS_RATE))


def test_problems_needed_is_capped_per_round():
    assert problems_needed(10**6, 0.9) == ROUND_PROBLEMS_CAP
