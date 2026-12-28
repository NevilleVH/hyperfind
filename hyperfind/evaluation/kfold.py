"""
Pool the out-of-fold predictions of a k-fold run and evaluate them, alone and as ensembles.

    python -m hyperfind.grid launch experiments/resnet3d_grid.yaml --runs-root R --variants lr_lower \\
        --n-folds 5 --seeds 1 2 3 > submit.sh                       # 15 runs: <variant>_f<fold>_s<seed>
    python -m hyperfind.evaluation.kfold --runs-root R --n-folds 5 --seeds 1 2 3 \\
        --model resnet=resnet3d_grid:lr_lower --model rf=rf_mode:per_plane --ensemble both=resnet+rf

``--model NAME=SPEC:VARIANT`` reads ``<R>/<SPEC>/<VARIANT>_f<fold>_s<seed>/predictions_oof.csv`` for every fold
and seed.  Each seed's folds are pooled, so every scan is scored once by a model that never trained on it
(nor on any visit of the same participant).  ``NAME`` is then the mean of the seeds' probabilities (a seed
ensemble) and ``NAME@s<seed>`` the single seed.  ``--ensemble NAME=A+B`` averages the probabilities of
models already listed.

Besides the usual metrics with participant-level intervals, the table gives the Poor-vs-rest operating
point at a threshold chosen without the fold it is applied to: for each fold the threshold is the lowest one
whose specificity on the *other* folds is at least ``--target-spec``; the folds' decisions are then pooled.
The test split is never loaded by a fold run, so nothing here touches it.

The pooled predictions are written to ``--out-dir`` (default ``<R>/kfold/seeds_<seeds>``, e.g. ``seeds_1-2-3``,
so reports over different seed lists cannot overwrite each other); they carry scan IDs, so keep them out of the
repository.  A ``manifest.json`` there records where each name came from, and a report that would give an
existing name a different source (say ``resnet`` = another variant) stops instead of overwriting it.
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from hyperfind.evaluation.metrics import _members, _draw, evaluate_predictions
from hyperfind.evaluation.predictions import PROBA_COLUMNS, load_predictions
from hyperfind.evaluation.strata import age_group, bootstrap_within_group_auc, group_order, stratum

logger = logging.getLogger(__name__)

POOR = 2


def read_oof(run_dir) -> pd.DataFrame:
    path = Path(run_dir) / "predictions_oof.csv"
    if not path.is_file():
        raise FileNotFoundError(f"{path} not found (has the run finished?)")
    return load_predictions(path)


def pool_folds(frames: dict) -> pd.DataFrame:
    """``{fold: predictions}`` -> one frame with a ``fold`` column; every scan must be in exactly one fold."""
    parts = [df.assign(fold=int(k)) for k, df in sorted(frames.items())]
    out = pd.concat(parts, ignore_index=True)
    out["age_group"] = [age_group(s) for s in out["scan_id"]]
    if out["scan_id"].duplicated().any():
        dup = out.loc[out["scan_id"].duplicated(), "scan_id"].head(3).tolist()
        raise ValueError(f"scans in more than one fold, e.g. {dup}")
    leak = out.groupby("participant_id")["fold"].nunique()
    if (leak > 1).any():
        raise ValueError(f"{int((leak > 1).sum())} participants appear in more than one fold")
    return out


def average(frames: dict) -> pd.DataFrame:
    """Mean of the probabilities of several pooled predictions over the scans they share."""
    names = list(frames)
    out = frames[names[0]][["scan_id", "label", "participant_id", "fold", "age_group"]].copy()
    for n in names[1:]:
        out = out.merge(frames[n][["scan_id", "label"]], on="scan_id", suffixes=("", "_other"))
        if (out["label"] != out["label_other"]).any():
            raise ValueError(f"{names[0]} and {n} disagree on the rated grade of some scans")
        out = out.drop(columns="label_other")
    for c in PROBA_COLUMNS:
        cols = [frames[n].set_index("scan_id")[c] for n in names]
        out[c] = pd.concat(cols, axis=1, join="inner").mean(axis=1).reindex(out["scan_id"]).to_numpy()
    return out


def choose_threshold(p_poor: np.ndarray, is_poor: np.ndarray, target_spec: float) -> float:
    """Lowest threshold (predict Poor when p >= it) whose Poor-vs-rest specificity is at least ``target_spec``."""
    neg = np.sort(p_poor[~is_poor])
    if neg.size == 0:
        return 0.5
    k = int(np.ceil(target_spec * neg.size))             # at least k negatives must fall below the threshold
    if k >= neg.size:
        return float(np.nextafter(neg[-1], np.inf))
    return float(np.nextafter(neg[k - 1], np.inf))        # just above the k-th smallest negative score


def poor_decisions(df: pd.DataFrame, target_spec: float) -> np.ndarray:
    """Poor / not-Poor call for every scan, with each fold's threshold chosen on the other folds only."""
    is_poor = (df["label"].to_numpy() == POOR)
    p = df["p_poor"].to_numpy()
    folds = df["fold"].to_numpy()
    call = np.zeros(len(df), bool)
    for f in np.unique(folds):
        held = folds == f
        call[held] = p[held] >= choose_threshold(p[~held], is_poor[~held], target_spec)
    return call


def sens_spec(is_poor: np.ndarray, call: np.ndarray) -> tuple:
    sens = float(call[is_poor].mean()) if is_poor.any() else float("nan")
    spec = float((~call[~is_poor]).mean()) if (~is_poor).any() else float("nan")
    return sens, spec


def poor_operating_point(df: pd.DataFrame, target_spec: float, n_boot: int = 1000, seed: int = 0) -> dict:
    is_poor = (df["label"].to_numpy() == POOR)
    call = poor_decisions(df, target_spec)
    est = sens_spec(is_poor, call)
    members = _members(df["participant_id"].to_numpy(), len(df))
    rng = np.random.default_rng(seed)
    reps = np.array([sens_spec(is_poor[i], call[i]) for i in (_draw(members, rng) for _ in range(n_boot))])
    lo, hi = np.nanpercentile(reps, [2.5, 97.5], axis=0)
    return {"sensitivity": [est[0], float(lo[0]), float(hi[0])], "specificity": [est[1], float(lo[1]), float(hi[1])],
            "target_specificity": target_spec}


def _fmt(m: dict) -> str:
    return f"{m['estimate']:.3f} [{m['ci_low']:.3f}, {m['ci_high']:.3f}]"


def _fmt3(v) -> str:
    return f"{v[0]:.3f} [{v[1]:.3f}, {v[2]:.3f}]"


def summarise(frames: dict, target_spec: float, n_boot: int, seed: int) -> tuple:
    """Table rows and the raw results for every named pooled prediction."""
    rows, raw = [], {}
    for name, df in frames.items():
        ev = evaluate_predictions(df["label"].to_numpy(int), df[list(PROBA_COLUMNS)].to_numpy(float),
                                  df["participant_id"].to_numpy(), None, n_boot, seed)
        op = poor_operating_point(df, target_spec, n_boot, seed)
        m = ev["metrics"]
        within = bootstrap_within_group_auc((df["label"] == POOR).to_numpy(), df["p_poor"].to_numpy(),
                                            np.array([stratum(s) for s in df["scan_id"]]),
                                            df["participant_id"].to_numpy(), n_boot, seed)
        raw[name] = {"evaluation": ev, "poor_operating_point": op, "poor_auc_within_dataset_age": list(within)}
        rows.append([name, str(ev["n"]), str(int((df["label"] == POOR).sum())),
                     _fmt(m["macro_auc"]), _fmt(m["auc_poor"]), _fmt3(within), _fmt(m["quadratic_kappa"]),
                     _fmt3(op["sensitivity"]), _fmt3(op["specificity"])])
    header = ["model", "n", "n Poor", "macro AUC", "Poor-vs-rest AUC", "Poor AUC within dataset+age", "quadratic kappa",
              f"Poor sens @ spec>={target_spec:g}", "Poor spec"]
    return [header, *rows], raw


def by_age_table(frames: dict, target_spec: float, n_boot: int, seed: int, min_poor: int = 8) -> list:
    """Per dataset-and-age group (``Khula 3M``, ``SPACE 3M``, ...) and model: scans by grade, Poor-vs-rest AUC, and
    Poor sensitivity / specificity at the fold-chosen thresholds.  Intervals resample participants within the group; a group with fewer than
    ``min_poor`` Poor scans (or no other scans) is counted but not scored."""
    from sklearn.metrics import roc_auc_score
    rng = np.random.default_rng(seed)
    rows = [["model", "group", "n Good", "n Unsure", "n Poor", "Poor-vs-rest AUC",
             f"Poor sens @ spec>={target_spec:g}", "Poor spec"]]
    for name, df in frames.items():
        y = df["label"].to_numpy()
        is_poor, p, call = (y == POOR), df["p_poor"].to_numpy(), poor_decisions(df, target_spec)
        strata = np.array([stratum(s) for s in df["scan_id"]])
        for g in group_order(strata):
            m = strata == g
            counts = [int((m & (y == k)).sum()) for k in (0, 1, 2)]
            row = [name, g, *[str(c) for c in counts]]
            if counts[2] < min_poor or counts[0] + counts[1] == 0:
                rows.append(row + [f"(<{min_poor} Poor)", "", ""])
                continue
            idx = np.flatnonzero(m)
            members = _members(df["participant_id"].to_numpy()[idx], len(idx))
            est = (roc_auc_score(is_poor[idx], p[idx]), *sens_spec(is_poor[idx], call[idx]))
            reps = []
            for _ in range(n_boot):
                i = idx[_draw(members, rng)]
                reps.append((roc_auc_score(is_poor[i], p[i]) if 0 < is_poor[i].sum() < len(i) else np.nan,
                             *sens_spec(is_poor[i], call[i])))
            lo, hi = np.nanpercentile(np.array(reps, float), [2.5, 97.5], axis=0)
            rows.append(row + [_fmt3((est[k], lo[k], hi[k])) for k in range(3)])
    return rows


def format_table(rows) -> str:
    widths = [max(len(r[i]) for r in rows) for i in range(len(rows[0]))]
    return "\n".join("  ".join(c.ljust(w) for c, w in zip(r, widths)) for r in rows)


MANIFEST = "manifest.json"


def check_manifest(out_dir: Path, sources: dict) -> dict:
    """Merge ``sources`` ({name: where it came from}) into the folder's manifest; refuse a changed source."""
    path = out_dir / MANIFEST
    known = json.loads(path.read_text()) if path.is_file() else {}
    clash = {n: (known[n], src) for n, src in sources.items() if n in known and known[n] != src}
    if clash:
        detail = "; ".join(f"{n!r} was {old!r}, now {new!r}" for n, (old, new) in clash.items())
        raise ValueError(f"{out_dir} already holds different predictions under the same name ({detail}); "
                         f"use another --out-dir or other model names")
    known.update(sources)
    return known


def load_model(runs_root, spec: str, variant: str, n_folds: int, seeds) -> dict:
    """``{seed: pooled predictions}`` of one variant."""
    per_seed = {}
    for s in seeds:
        per_seed[s] = pool_folds({f: read_oof(Path(runs_root) / spec / f"{variant}_f{f}_s{s}") for f in range(n_folds)})
    return per_seed


def main(argv=None) -> dict:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs-root", required=True)
    ap.add_argument("--n-folds", type=int, required=True)
    ap.add_argument("--seeds", type=int, nargs="+", required=True)
    ap.add_argument("--model", action="append", default=[], metavar="NAME=SPEC:VARIANT", required=True)
    ap.add_argument("--ensemble", action="append", default=[], metavar="NAME=A+B")
    ap.add_argument("--target-spec", type=float, default=0.90, help="Poor-vs-rest specificity the thresholds aim for")
    ap.add_argument("--n-boot", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--by-age", action="store_true",
                    help="also print the metrics per dataset and age group (Khula 3M ... Khula 36M+, SPACE 3M ... SPACE 24M)")
    ap.add_argument("--out-dir", default=None, help="default: <runs-root>/kfold/seeds_<seeds>")
    ap.add_argument("--out", default=None, help="write the full results as JSON here")
    a = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(message)s")

    frames, seed_frames, sources = {}, {}, {}
    for item in a.model:
        name, sep, ref = item.partition("=")
        spec, sep2, variant = ref.partition(":")
        if not (sep and sep2 and name and spec and variant):
            ap.error(f"--model expects NAME=SPEC:VARIANT, got {item!r}")
        per_seed = load_model(a.runs_root, spec, variant, a.n_folds, a.seeds)
        sources[name] = f"{spec}:{variant}"
        frames[name] = average(per_seed) if len(per_seed) > 1 else next(iter(per_seed.values()))
        for s, df in per_seed.items():
            seed_frames[f"{name}@s{s}"] = df
            sources[f"{name}@s{s}"] = f"{spec}:{variant}"
    for item in a.ensemble:
        name, sep, members = item.partition("=")
        parts = members.split("+")
        unknown = [p for p in parts if p not in frames]
        if not (sep and name and len(parts) >= 2) or unknown:
            ap.error(f"--ensemble expects NAME=A+B with A and B among the --model names, got {item!r}")
        frames[name] = average({p: frames[p] for p in parts})
        sources[name] = "+".join(parts)

    out_dir = Path(a.out_dir or Path(a.runs_root) / "kfold" / ("seeds_" + "-".join(str(x) for x in a.seeds)))
    out_dir.mkdir(parents=True, exist_ok=True)
    everything = {**frames, **seed_frames} if len(a.seeds) > 1 else frames
    manifest = check_manifest(out_dir, {n: sources[n] for n in everything})
    for name, df in everything.items():
        df.to_csv(out_dir / f"oof_{name.replace('@', '_')}.csv", index=False)
    (out_dir / MANIFEST).write_text(json.dumps(manifest, indent=1))
    rows, raw = summarise(everything, a.target_spec, a.n_boot, a.seed)
    print(format_table(rows))
    if a.by_age:
        print("\nBy dataset and age group (Poor-vs-rest; sensitivity and specificity at the thresholds above):")
        print(format_table(by_age_table(everything, a.target_spec, a.n_boot, a.seed)))
    print(f"\nn_folds={a.n_folds}, seeds={a.seeds}; intervals resample participants; pooled predictions in {out_dir}")
    if a.out:
        Path(a.out).write_text(json.dumps(raw, indent=2))
    return raw


if __name__ == "__main__":
    main()
