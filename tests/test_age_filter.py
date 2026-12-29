"""data.age_range_months: which scans it drops, that it never changes the split, and the check command."""
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml

from hyperfind.data import check_age_filter as check
from hyperfind.data.age_filter import check_age_range, in_age_range
from hyperfind.data.splits import make_splits
from hyperfind.data.swoop_dataset import SwoopDataset
from hyperfind.data.synthetic import load_synthetic_rows

RANGE = [3, 36]
SPLITS = [(None, None), *((5, f) for f in range(5))]


def _dataset(n_part=150, seed=0):
    """Khula children with some 54-month visits (a few have no other), SPACE children with visits T1 to T5."""
    rng = np.random.default_rng(seed)
    rows = []
    for p in range(n_part):
        khula = p % 3 != 0
        pool = ["3M", "6M", "12M", "24M", "36M"] if khula else ["T1", "T2", "T3", "T4", "T5"]
        visits = list(rng.choice(pool, size=rng.integers(1, 4), replace=False))
        if khula and p % 4 == 0:
            visits = ["54M"] if p % 20 == 0 else [*visits, "54M"]
        for v in visits:
            pid = str(10000 + p)
            rows.append({"scan_name": f"{191 if khula else 582}_{pid}_{v}", "participant_id": pid,
                         "label": int(rng.choice(3, p=[0.55, 0.28, 0.17]))})
    ds = object.__new__(SwoopDataset)
    ds.data_root, ds.qc_col, ds.df = "unused", "QC_all_T2", pd.DataFrame(rows)
    return ds


def _cfg(age_range=RANGE, n_folds=None, fold=None):
    return {"data": {"age_range_months": age_range, "n_folds": n_folds, "fold": fold}, "split_seed": 42}


def _names(ds, *args):
    return [set(v.df["scan_name"]) for v in make_splits(ds, _cfg(*args), 42)[:3]]


def test_range_ends_are_kept_and_both_naming_schemes_are_read():
    names = ["191_1_2M", "191_1_3M", "191_1_36M", "191_1_54M", "582_2_T1", "582_2_T5"]
    assert in_age_range(names, RANGE).tolist() == [False, True, True, False, True, True]
    assert in_age_range(names, None).all()


@pytest.mark.parametrize("name", ["582_2_T6", "191_1", "191_1_54m"])
def test_a_scan_of_unknown_age_is_an_error(name):
    with pytest.raises(ValueError, match="no known age"):
        in_age_range(["191_1_3M", name], RANGE)


@pytest.mark.parametrize("bad", [[36, 3], [3], 36, [-1, 3], ["a", "b"], [3, float("nan")]])
def test_malformed_ranges_are_errors(bad):
    with pytest.raises(ValueError, match="age_range_months"):
        check_age_range(bad)


@pytest.mark.parametrize("n_folds, fold", SPLITS)
def test_filter_only_removes_scans_and_moves_nobody(n_folds, fold):
    ds = _dataset()
    n = len(ds.df)
    before, after = _names(ds, None, n_folds, fold), _names(ds, RANGE, n_folds, fold)
    for b, a in zip(before, after):
        assert a == {s for s in b if not s.endswith("_54M")}
    assert sum(map(len, after)) < sum(map(len, before))
    assert len(ds.df) == n                      # the loaded dataset itself is left alone


def test_filtering_before_the_split_would_move_children():
    """The reason for the order; it also shows that the test above can fail on this data."""
    ds = _dataset()
    after = _names(ds)
    ds.df = ds.df[in_age_range(ds.df["scan_name"], RANGE)].reset_index(drop=True)
    assert _names(ds, None) != after


def test_a_range_that_empties_a_split_is_an_error():
    with pytest.raises(ValueError, match="leaves no scans"):
        make_splits(_dataset(), _cfg([40, 50]), 42)


@pytest.mark.parametrize("name", ["rf", "cnn", "resnet3d", "synthetic"])
def test_every_config_sets_the_protocol_range(name):
    path = Path(__file__).resolve().parents[1] / "configs" / f"{name}.yaml"
    assert yaml.safe_load(path.read_text())["data"]["age_range_months"] == RANGE


# ── synthetic copies ──────────────────────────────────────────────────────────

def _tsv(tmp_path, **drop):
    rows = []
    for tp in ("3M", "54M"):
        f = tmp_path / f"{tp}.nii.gz"
        f.write_bytes(b"x")
        rows.append({"scan_name": f"191_7_{tp}_synth_000", "participant_id": "7", "qc_label": "Poor", "axi_path": str(f),
                     "source_scan": f"191_7_{tp}"})
    path = tmp_path / "s.tsv"
    pd.DataFrame(rows).drop(columns=drop.get("columns", [])).to_csv(path, sep="\t", index=False)
    return path


def test_synthetic_copies_of_removed_scans_are_left_out(tmp_path):
    tsv = _tsv(tmp_path)
    assert load_synthetic_rows(tsv, ["7"], age_range=RANGE)["source_scan"].tolist() == ["191_7_3M"]
    assert len(load_synthetic_rows(tsv, ["7"])) == 2


def test_synthetic_file_without_source_scans_is_refused(tmp_path):
    with pytest.raises(ValueError, match="source_scan"):
        load_synthetic_rows(_tsv(tmp_path, columns=["source_scan"]), ["7"], age_range=RANGE)


# ── the check command ─────────────────────────────────────────────────────────

def _previous_runs(ds, root):
    """val / oof predictions as runs without the filter wrote them (no test file: it must not be needed)."""
    for n_folds, fold in SPLITS:
        d = root / ("run" if fold is None else f"run_f{fold}")
        d.mkdir(parents=True)
        _, val, held, name = make_splits(ds, _cfg(None, n_folds, fold), 42)
        val.df.rename(columns={"scan_name": "scan_id"}).to_csv(d / "predictions_val.csv", index=False)
        if fold is not None:
            held.df.rename(columns={"scan_name": "scan_id"}).to_csv(d / f"predictions_{name}.csv", index=False)
    return {"previous_run": str(root / "run"), "previous_folds": str(root / "run_f{fold}")}


def test_check_passes_and_prints_no_scan_names(tmp_path, capsys):
    ds = _dataset()
    assert check.run_checks(ds, _cfg(), 5, **_previous_runs(ds, tmp_path))
    out = capsys.readouterr().out
    assert "All checks passed" in out and "FAIL" not in out
    assert "191_" not in out and "582_" not in out


def test_check_fails_when_an_earlier_run_used_another_split(tmp_path, capsys):
    ds = _dataset()
    prev = _previous_runs(ds, tmp_path)
    f = tmp_path / "run_f2" / "predictions_oof.csv"
    pd.read_csv(f).iloc[5:].to_csv(f, index=False)
    assert not check.run_checks(ds, _cfg(), 5, **prev)
    assert capsys.readouterr().out.count("FAIL  ") == 1


def test_check_catches_a_filter_applied_before_the_split():
    ds = _dataset()
    early = _dataset()
    early.df = early.df[in_age_range(early.df["scan_name"], RANGE)].reset_index(drop=True)
    assert check.compare_views(check._views(ds, _cfg(), None), check._views(early, _cfg(), RANGE), RANGE)


def test_check_needs_a_range():
    with pytest.raises(ValueError, match="not set"):
        check.run_checks(_dataset(), _cfg(None), 5)
