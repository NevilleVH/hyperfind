"""Label vocabulary handling in swoop_dataset."""

import pytest

from hyperfind.data.swoop_dataset import INT_TO_STR, N_CLASSES, RAW_TO_INT, _normalise_label


@pytest.mark.parametrize(
    "raw, expected",
    [
        ("passed", 0), ("good", 0),
        ("unsure", 1), ("borderline", 1),
        ("failed", 2), ("poor", 2),
    ],
)
def test_known_labels(raw, expected):
    assert _normalise_label(raw) == expected


@pytest.mark.parametrize("raw", ["Passed", "  FAILED ", "Unsure\n"])
def test_case_and_whitespace_insensitive(raw):
    assert _normalise_label(raw) in range(N_CLASSES)


def test_unknown_label_raises():
    with pytest.raises(ValueError, match="Unknown QC label"):
        _normalise_label("excellent")


def test_every_class_index_has_a_name():
    assert set(RAW_TO_INT.values()) == set(range(N_CLASSES))
    assert set(INT_TO_STR) == set(range(N_CLASSES))
