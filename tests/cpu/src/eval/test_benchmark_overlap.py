import pytest

from src.eval.benchmark_overlap import DescriptionIndex

ORIGINAL = (
    "A regional hospital must assign five nurses to the weekend shifts across its three wards. Every ward needs "
    "one qualified nurse on each shift, no nurse may work two consecutive shifts, and each nurse has a list of "
    "shifts they cannot take. The hospital pays a different hourly rate for each nurse and wants the cheapest "
    "roster that covers every shift while respecting every availability limit and the rest rule between shifts."
)


def _index():
    index = DescriptionIndex()
    index.add(ORIGINAL, "benchmark")
    return index


def test_a_copy_differing_only_in_case_and_punctuation_matches():
    assert _index().find(ORIGINAL.upper().replace(".", " !!")) == {"benchmark"}


def test_a_one_word_edit_of_a_benchmark_length_description_still_matches():
    assert _index().find(ORIGINAL.replace("five", "six")) == {"benchmark"}


def test_an_unrelated_description_does_not_match():
    assert _index().find("Pack picnic supplies into a small bag without exceeding its weight limit.") == set()


def test_an_empty_description_is_refused():
    with pytest.raises(ValueError, match="empty description"):
        DescriptionIndex().add("  ", "benchmark")
