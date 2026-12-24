"""
Evaluate one or more models from predictions files.

    python3 -m hyperfind.evaluation.evaluate rf/test_predictions.csv resnet3d/test_predictions.csv \\
        --strata-col age_group --n-boot 1000 --out eval.json

Each file gives that model's metrics with participant-level 95% intervals (and per stratum if
``--strata-col`` is given).  With two or more files, every pair of models is compared on the scans they
share: exact McNemar test on correct/incorrect, and a paired participant-level bootstrap of the difference in
macro AUC and quadratic kappa; the p-values are Holm-adjusted across all pairs and tests.
"""

from __future__ import annotations

import argparse
import itertools
import json
import logging
from pathlib import Path

import numpy as np

from hyperfind.evaluation.metrics import (evaluate_predictions, holm, mcnemar_exact, paired_bootstrap, point_metrics)
from hyperfind.evaluation.predictions import PROBA_COLUMNS, load_predictions

logger = logging.getLogger(__name__)

DEFAULT_PAIRED = ("macro_auc", "quadratic_kappa")   # unchanged default: every added metric adds Holm tests


def _arrays(df):
    return df["label"].to_numpy(int), df[list(PROBA_COLUMNS)].to_numpy(float)


def run(paths, names=None, strata_col=None, n_boot=1000, seed=0, min_per_class=10, paired_metrics=None) -> dict:
    paired_metrics = tuple(paired_metrics) if paired_metrics else DEFAULT_PAIRED
    names = names or [Path(p).parent.name or Path(p).stem for p in paths]
    if len(set(names)) != len(names):
        raise ValueError(f"model names must be unique, got {names}")
    frames = {n: load_predictions(p) for n, p in zip(names, paths)}

    out = {"models": {}, "comparisons": {}}
    for n, df in frames.items():
        y, proba = _arrays(df)
        strata = df[strata_col].to_numpy() if strata_col else None
        out["models"][n] = evaluate_predictions(y, proba, df["participant_id"].to_numpy(), strata,
                                                n_boot, seed, min_per_class)
        m = out["models"][n]["metrics"]
        logger.info("%s: n=%d  macro AUC %.3f  macro sens %.3f  macro spec %.3f  QWK %.3f", n, len(df),
                    m["macro_auc"]["estimate"], m["macro_sensitivity"]["estimate"],
                    m["macro_specificity"]["estimate"], m["quadratic_kappa"]["estimate"])

    raw = {}
    for a, b in itertools.combinations(names, 2):
        both = frames[a].merge(frames[b], on="scan_id", suffixes=("_a", "_b"))
        if both.empty:
            raise ValueError(f"{a} and {b} share no scan_id")
        y = both["label_a"].to_numpy(int)
        if (y != both["label_b"].to_numpy(int)).any():
            raise ValueError(f"{a} and {b} disagree on the rated grade of some scans")
        pa = both[[f"{c}_a" for c in PROBA_COLUMNS]].to_numpy(float)
        pb = both[[f"{c}_b" for c in PROBA_COLUMNS]].to_numpy(float)
        groups = both["participant_id_a"].to_numpy()
        key = f"{a} vs {b}"
        mc = mcnemar_exact(y, pa, pb)
        pb_res = paired_bootstrap(y, pa, pb, groups, metrics=paired_metrics, n_boot=n_boot, seed=seed)
        out["comparisons"][key] = {"n_shared": int(len(both)), "mcnemar": mc, "paired_bootstrap": pb_res}
        raw[f"{key} | mcnemar"] = mc["p_value"]
        for metric, r in pb_res.items():
            raw[f"{key} | {metric}"] = r["p_value"]
    if raw:
        out["holm_adjusted_p"] = holm(raw)
    return out


def main(argv=None) -> dict:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("predictions", nargs="+", help="predictions CSV(s), one per model")
    ap.add_argument("--names", nargs="+", help="model names (default: the file's folder name)")
    ap.add_argument("--strata-col", help="column to report metrics by (e.g. age_group)")
    ap.add_argument("--n-boot", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--min-per-class", type=int, default=10,
                    help="strata with fewer scans of any grade are reported without intervals")
    ap.add_argument("--paired-metrics", nargs="+", default=None, metavar="METRIC",
                    help="metrics whose paired difference is tested, e.g. macro_auc auc_poor quadratic_kappa "
                         f"(default: {' '.join(DEFAULT_PAIRED)}; each adds tests to the Holm adjustment)")
    ap.add_argument("--out", default="evaluation.json")
    a = ap.parse_args(argv)
    if a.names and len(a.names) != len(a.predictions):
        ap.error("--names needs one name per predictions file")
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    if a.paired_metrics:
        known = point_metrics(np.array([0, 1, 2]), np.eye(3))
        bad = [m for m in a.paired_metrics if m not in known]
        if bad:
            ap.error(f"unknown --paired-metrics {bad}; choose from {sorted(known)}")
    res = run(a.predictions, a.names, a.strata_col, a.n_boot, a.seed, a.min_per_class, a.paired_metrics)
    Path(a.out).write_text(json.dumps(res, indent=2))
    logger.info("Wrote %s", a.out)
    return res


if __name__ == "__main__":
    main()
