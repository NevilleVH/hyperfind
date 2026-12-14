"""max_scans subsetting and the small-data split fallback."""

import logging

import numpy as np
import pandas as pd
import pytest

from hyperfind.data.swoop_dataset import SwoopDataset, select_subset, timepoint_months


def _make_df(n_good=12, n_unsure=5, n_poor=3, seed=0):
    """Participants with 2-4 timepoints each; every scan of a participant has that participant's label."""
    rng = np.random.default_rng(seed)
    rows, pid = [], 0
    for label, n in [(0, n_good), (1, n_unsure), (2, n_poor)]:
        for _ in range(n):
            pid += 1
            for tp in range(int(rng.integers(2, 5))):
                rows.append({
                    "scan_name": f"191_{pid:06d}_{tp * 3}M",
                    "participant_id": f"{pid:06d}",
                    "label": label,
                })
    return pd.DataFrame(rows)


def test_never_exceeds_budget():
    df = _make_df()
    for budget in (6, 15, 30, 60):
        assert len(select_subset(df, budget)) <= budget


def test_is_deterministic_and_seed_dependent():
    df = _make_df()
    a = select_subset(df, 30, seed=1)
    b = select_subset(df, 30, seed=1)
    c = select_subset(df, 30, seed=2)
    assert a["scan_name"].tolist() == b["scan_name"].tolist()
    assert set(a["scan_name"]) != set(c["scan_name"])


def test_selection_is_participant_level():
    df = _make_df()
    sub = select_subset(df, 30)
    full_counts = df.groupby("participant_id").size()
    sub_counts = sub.groupby("participant_id").size()
    # every selected participant keeps ALL of its timepoints
    assert (sub_counts == full_counts.loc[sub_counts.index]).all()


def test_rare_classes_stay_represented():
    df = _make_df()
    sub = select_subset(df, 25, min_participants_per_class=2)
    counts = sub.drop_duplicates("participant_id")["label"].value_counts()
    assert set(counts.index) == {0, 1, 2}
    assert counts[2] >= 2          # Poor is only 3 of 20 participants but must survive


def test_returns_everything_when_budget_is_large():
    df = _make_df()
    assert len(select_subset(df, 10_000)) == len(df)


def test_invalid_budgets():
    df = _make_df()
    with pytest.raises(ValueError):
        select_subset(df, 0)
    with pytest.raises(ValueError, match="smaller than"):
        select_subset(df, 1)       # every participant has at least 2 scans


def _view(df):
    v = object.__new__(SwoopDataset)
    v.df, v.data_root, v.qc_col = df, None, "QC_all_T2"
    return v


def test_split_falls_back_when_a_class_is_too_small(caplog):
    # Poor has a single participant: stratified splitting is impossible.
    ds = _view(_make_df(n_good=8, n_unsure=4, n_poor=1))
    with caplog.at_level(logging.WARNING):
        train, val, test = ds.split(val_frac=0.2, test_frac=0.2, seed=0)
    assert "falling back" in caplog.text
    parts = [set(d.df["participant_id"]) for d in (train, val, test)]
    assert parts[0].isdisjoint(parts[1]) and parts[0].isdisjoint(parts[2]) and parts[1].isdisjoint(parts[2])
    assert len(train) + len(val) + len(test) == len(ds)


def test_constructor_max_scans_end_to_end(tmp_path):
    """Build a tiny on-disk dataset + Excel labels and load it with max_scans."""
    df = _make_df()
    raw = {0: "passed", 1: "unsure", 2: "failed"}
    wave = tmp_path / "W1_LF"
    for name in df["scan_name"]:
        d = wave / name
        d.mkdir(parents=True)
        for ori in ("AXI", "SAG", "COR"):
            (d / f"{name}_T2_{ori}.nii.gz").touch()       # content is never read here
    labels = pd.DataFrame({"scan_name": df["scan_name"], "QC_all_T2": df["label"].map(raw)})
    xlsx = tmp_path / "labels.xlsx"
    labels.to_excel(xlsx, index=False)

    full = SwoopDataset(tmp_path, [xlsx])
    small = SwoopDataset(tmp_path, [xlsx], max_scans=25, subset_seed=3)
    assert len(full) == len(df)
    assert 0 < len(small) <= 25
    assert set(small.df["label"]) == {0, 1, 2}
    train, val, test = small.split(val_frac=0.2, test_frac=0.2, seed=0)
    assert len(train) + len(val) + len(test) == len(small)


# ── age filter ────────────────────────────────────────────────────────────────

def _age_dataset(tmp_path, names):
    wave1, wave2 = tmp_path / "W1_LF", tmp_path / "W2_LF"
    for name in names:
        d = (wave1 if name.split("_")[2].upper().endswith("M") else wave2) / name
        d.mkdir(parents=True)
        for ori in ("AXI", "SAG", "COR"):
            (d / f"{name}_T2_{ori}.nii.gz").touch()
    xlsx = tmp_path / "labels.xlsx"
    pd.DataFrame({"scan_name": names, "QC_all_T2": "passed"}).to_excel(xlsx, index=False)
    return xlsx


def test_timepoint_months():
    assert timepoint_months("36M") == 36 and timepoint_months("3m") == 3
    assert timepoint_months("T2") is None and timepoint_months("") is None


def test_age_filter_drops_out_of_range_khula_scans_and_keeps_space(tmp_path, caplog):
    names = ["1_10_3M", "1_10_36M", "1_11_54M", "1_12_24M", "2_20_T1", "2_21_T3"]
    xlsx = _age_dataset(tmp_path, names)
    assert len(SwoopDataset(tmp_path, [xlsx])) == 6
    with caplog.at_level(logging.INFO):
        ds = SwoopDataset(tmp_path, [xlsx], age_range_months=[3, 36])
    assert sorted(ds.df["scan_name"]) == sorted(set(names) - {"1_11_54M"})     # limits are inclusive
    assert "54M: 1" in caplog.text and "2 with no age" in caplog.text


def test_age_filter_applies_before_the_subset_budget(tmp_path):
    names = [f"1_{i}_{m}M" for i in range(10) for m in (6, 54)]
    xlsx = _age_dataset(tmp_path, names)
    ds = SwoopDataset(tmp_path, [xlsx], age_range_months=(3, 36), max_scans=10)
    assert len(ds) <= 10 and (ds.df["timepoint"] == "6M").all()


def test_age_filter_rejects_bad_ranges(tmp_path):
    xlsx = _age_dataset(tmp_path, ["1_10_3M", "1_11_6M"])
    with pytest.raises(ValueError, match="min <= max"):
        SwoopDataset(tmp_path, [xlsx], age_range_months=(36, 3))
    with pytest.raises(RuntimeError, match="age filter"):
        SwoopDataset(tmp_path, [xlsx], age_range_months=(40, 50))
