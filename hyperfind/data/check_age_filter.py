"""
Check that ``data.age_range_months`` removes only out-of-range scans and moves nobody between splits or folds.

    python -m hyperfind.data.check_age_filter --config configs/cnn.yaml configs/local.yaml --n-folds 5 \\
        --previous-folds "R_OLD/cnn_grid/backbone_mobilenet_v3_f{fold}_s1" \\
        --previous-run   "R_OLD/cnn_grid/backbone_mobilenet_v3_s1"

The ordinary split and every fold are built twice from the config, with and without the filter, and compared.  That
shows the filter is harmless in this code.  ``--previous-folds`` and ``--previous-run`` also compare with the scans
that finished runs from before the filter really used, which would catch a changed label file or scikit-learn version.
Give runs of Model B or C: the forest leaves out unusable scans.  Only ``predictions_val.csv`` and
``predictions_oof.csv`` are read, and only their scan names; ``predictions_test.csv`` is never opened.  The
test participants are still checked, because they are the ones that appear in no fold.

Only counts are printed, no scan names.  Exits with status 1 if anything differs.
"""

from __future__ import annotations

import argparse
import copy
import sys
from pathlib import Path

import pandas as pd

from hyperfind.data.age_filter import check_age_range, in_age_range
from hyperfind.data.splits import OOF, TEST, make_splits
from hyperfind.data.swoop_dataset import SwoopDataset
from hyperfind.utils.config import add_config_args, load_config
from hyperfind.utils.seeding import get_split_seed


def _views(ds, cfg: dict, age_range, n_folds=None, fold=None) -> dict:
    """``{view name: DataFrame}`` of one split, with the given age range in place of the config's."""
    c = copy.deepcopy(cfg)
    c["data"].update(age_range_months=age_range, n_folds=n_folds, fold=fold)
    train, val, held, name = make_splits(ds, c, get_split_seed(cfg))
    return {"train": train.df, "val": val.df, name: held.df}


def compare_views(before: dict, after: dict, age_range) -> list:
    """Problems found: every view must hold exactly its earlier scans that are inside the age range."""
    problems = []
    for name, old in before.items():
        want = set(old["scan_name"][in_age_range(old["scan_name"], age_range)])
        have = set(after[name]["scan_name"])
        if want != have:
            problems.append(f"{name}: {len(want - have)} scans missing, {len(have - want)} unexpected")
    where = {}
    for name, df in after.items():
        for p in df["participant_id"].unique():
            where.setdefault(p, set()).add(name)
    shared = sum(len(v) > 1 for v in where.values())
    if shared:
        problems.append(f"{shared} participants are in more than one view")
    return problems


def compare_previous(run_dir, views: dict, age_range) -> list:
    """Problems found comparing the scans in a finished run's val / oof predictions with the filtered views."""
    problems = []
    for name in ("val", OOF):
        if name not in views:
            continue
        path = Path(run_dir) / f"predictions_{name}.csv"
        if not path.is_file():
            problems.append(f"{path} not found")
            continue
        ids = pd.read_csv(path, usecols=["scan_id"], dtype=str)["scan_id"]
        want, have = set(ids[in_age_range(ids, age_range)]), set(views[name]["scan_name"])
        if want != have:
            problems.append(f"{name}: {len(want - have)} scans of the earlier run missing, {len(have - want)} it did not have")
    return problems


def run_checks(ds, cfg: dict, n_folds: int, previous_run=None, previous_folds=None) -> bool:
    """Print one line per check; True if they all pass."""
    age_range = cfg["data"].get("age_range_months")
    if check_age_range(age_range) is None:
        raise ValueError("data.age_range_months is not set in this config, so there is nothing to check")
    ok = True

    def report(what, problems):
        nonlocal ok
        ok = ok and not problems
        print(f"{'FAIL' if problems else 'ok  '}  {what}" + "".join(f"\n        {p}" for p in problems))

    keep = in_age_range(ds.df["scan_name"], age_range)
    print(f"Age range {list(age_range)} months: {len(ds.df)} scans, {int((~keep).sum())} outside, {int(keep.sum())} kept")

    def one_split(title, fold=None, previous=None):
        k = None if fold is None else n_folds
        before, after = _views(ds, cfg, None, k, fold), _views(ds, cfg, age_range, k, fold)
        counts = ", ".join(f"{n} {len(before[n])} -> {len(after[n])}" for n in before)
        report(f"{title}: {counts}", compare_views(before, after, age_range))
        if previous:
            report(f"{title}: same scans as the earlier run", compare_previous(previous, after, age_range))
        return after

    ordinary = one_split("ordinary split", previous=previous_run)
    test = set(ordinary[TEST]["participant_id"])
    held, problems = [], []
    for f in range(n_folds):
        v = one_split(f"fold {f}", f, previous_folds.format(fold=f) if previous_folds else None)
        n = len(test & set(pd.concat(v.values())["participant_id"]))
        if n:
            problems.append(f"fold {f} holds {n} test participants")
        held.append(v[OOF])
    pooled = pd.concat(held)
    everyone = set(ds.df.loc[keep, "participant_id"])
    if pooled["scan_name"].duplicated().any():
        problems.append("some scans are held out in more than one fold")
    if set(pooled["participant_id"]) != everyone - test:
        problems.append("the folds do not cover exactly the participants outside the test split")
    report("folds cover every participant outside the test split once, and no test participant", problems)
    grades = pooled["label"].value_counts()
    print(f"\nCross-validation after the filter: {len(pooled)} scans, {pooled['participant_id'].nunique()} participants "
          f"({grades.get(0, 0)} Good, {grades.get(1, 0)} Unsure, {grades.get(2, 0)} Poor)")
    print("All checks passed." if ok else "SOME CHECKS FAILED: do not start the runs.")
    return ok


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_config_args(ap)
    ap.add_argument("--n-folds", type=int, default=5)
    ap.add_argument("--previous-run", help="directory of an ordinary-split run made before the filter")
    ap.add_argument("--previous-folds", help="the same for fold runs, with {fold} in place of the fold number")
    a = ap.parse_args(argv)
    if a.previous_folds and "{fold}" not in a.previous_folds:
        ap.error("--previous-folds needs {fold} in the path")
    cfg = load_config(a.config, a.overrides)
    data = cfg["data"]
    ds = SwoopDataset(data_root=data["data_root"], label_files=data["label_files"], qc_col=data.get("qc_col", "QC_all_T2"),
                      dataset_filter=data.get("dataset_filter"), max_scans=data.get("max_scans"),
                      subset_seed=get_split_seed(cfg))
    return 0 if run_checks(ds, cfg, a.n_folds, a.previous_run, a.previous_folds) else 1


if __name__ == "__main__":
    sys.exit(main())
