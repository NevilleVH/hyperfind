"""
The final test-set evaluation, in two steps: freeze the Poor thresholds, then open the test predictions once.

    python -m hyperfind.evaluation.final_test freeze --runs-root O --kfold-root K --out-dir D
    python -m hyperfind.evaluation.final_test score  --out-dir D

``O`` holds the ordinary-split runs (``<spec>/<variant>_s<seed>``) and ``K`` the k-fold runs already pooled by
``hyperfind.evaluation.kfold``.  The rule was approved on 30 December 2026, before the test predictions of these runs
were opened, so its choices are constants here and not options:

  * models: the three planned ones, each the mean of the probabilities of training seeds 1 to 5, and the primary model
    ``cnn_resnet``, the equal-weight mean of the CNN and the ResNet;
  * primary threshold: the lowest one at which at least 85% of the *validation* scans not rated Poor fall below it.  It
    decides the success criteria;
  * secondary threshold: the same on the pooled out-of-fold predictions; reported, never used for the criteria;
  * criteria: 95% interval lower limit above 0.60 (Poor sensitivity), 0.80 (Poor specificity), 0.80 (Poor-vs-rest AUC);
  * intervals: percentile bootstrap over participants, 5,000 resamples, seed 0, thresholds held fixed.

``freeze`` never reads a test prediction: it only checks that the files exist.  It writes ``D/thresholds.json`` with the
thresholds, the date, the commit and a hash of every file it used, and refuses to replace one.  ``score`` refuses to run
without it, if a validation file has changed since, or if ``D/results.json`` already exists.  The printed output holds
totals only; ``D/test_<model>.csv`` carries scan IDs, so keep ``D`` out of the repository.
"""

from __future__ import annotations

import argparse
import hashlib
import itertools
import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from hyperfind.data.age_filter import in_age_range
from hyperfind.evaluation.kfold import POOR, choose_threshold, format_table, sens_spec
from hyperfind.evaluation.metrics import _draw, _members, evaluate_predictions, holm, mcnemar_exact, paired_bootstrap
from hyperfind.evaluation.predictions import PROBA_COLUMNS, load_predictions

MODELS = {"cnn": "cnn_grid/backbone_mobilenet_v3", "resnet": "resnet3d_grid/lr_lower", "rf": "rf_mode/baseline"}
ENSEMBLES = {"cnn_resnet": ("cnn", "resnet")}
SEEDS = (1, 2, 3, 4, 5)
AGE_RANGE = (3, 36)
TARGET_SPEC = 0.85
N_SCANS = {"val": 236, "oof": 1298, "test": 219}
FLOORS = {"sensitivity": 0.60, "specificity": 0.80, "auc_poor": 0.80}
N_BOOT, BOOT_SEED = 5000, 0
COMPARED = ("macro_auc", "quadratic_kappa")               # with McNemar: the protocol's 9 Holm-corrected tests
CODE = ("final_test.py", "kfold.py", "metrics.py", "predictions.py")


def sha256(path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def git_commit() -> str:
    """The checked-out commit, read from ``.git`` because the container may have no git."""
    git = Path(__file__).resolve().parents[2] / ".git"
    try:
        head = (git / "HEAD").read_text().strip()
        if not head.startswith("ref: "):
            return head
        ref = head[5:]
        if (git / ref).is_file():
            return (git / ref).read_text().strip()
        for line in (git / "packed-refs").read_text().splitlines():
            if line.endswith(" " + ref):
                return line.split()[0]
    except OSError:
        pass
    return "unknown"


def code_version() -> dict:
    here = Path(__file__).resolve().parent
    return {"commit": git_commit(), "files": {n: sha256(here / n) for n in CODE}}


def average(frames: list) -> pd.DataFrame:
    """Mean probabilities of predictions that must hold exactly the same scans and grades."""
    frames = [f.sort_values("scan_id").reset_index(drop=True) for f in frames]
    out = frames[0][["scan_id", "label", "participant_id"]].copy()
    for f in frames[1:]:
        if not (f["scan_id"].equals(out["scan_id"]) and f["label"].equals(out["label"])):
            raise ValueError("the runs do not hold the same scans and grades")
    out[list(PROBA_COLUMNS)] = np.mean([f[list(PROBA_COLUMNS)].to_numpy(float) for f in frames], axis=0)
    return out


def load_models(paths: dict, split: str) -> dict:
    """``{model: averaged predictions}`` from ``{model: [one file per seed]}``, checked and with the ensembles added."""
    frames = {m: average([load_predictions(p) for p in ps]) for m, ps in paths.items()}
    for name, parts in ENSEMBLES.items():
        frames[name] = average([frames[p] for p in parts])
    average(list(frames.values()))                        # raises unless every model holds the same scans and grades
    scans = frames[name]["scan_id"]
    if len(scans) != N_SCANS[split]:
        raise ValueError(f"expected {N_SCANS[split]} {split} scans, found {len(scans)}: wrong folder or changed data")
    if not in_age_range(scans, AGE_RANGE).all():
        raise ValueError(f"some {split} scans are outside {AGE_RANGE[0]} to {AGE_RANGE[1]} months")
    return frames


def run_dirs(runs_root) -> dict:
    return {m: [Path(runs_root).resolve() / f"{ref}_s{s}" for s in SEEDS] for m, ref in MODELS.items()}


def freeze(runs_root, kfold_root, out_dir) -> dict:
    out = Path(out_dir) / "thresholds.json"
    if out.exists():
        raise SystemExit(f"{out} already exists: the thresholds are frozen and are not set again")
    dirs = run_dirs(runs_root)
    needed = ("predictions_val.csv", "predictions_test.csv", "results.json")
    missing = [str(d / f) for ds in dirs.values() for d in ds for f in needed if not (d / f).is_file()]
    if missing:
        raise SystemExit("these files are missing, so not every run has finished:\n  " + "\n  ".join(missing))

    pooled = Path(kfold_root).resolve() / "kfold" / ("seeds_" + "-".join(map(str, SEEDS)))
    manifest = json.loads((pooled / "manifest.json").read_text())
    for m, ref in MODELS.items():
        if any(manifest.get(f"{m}@s{s}") != ref.replace("/", ":") for s in SEEDS):
            raise SystemExit(f"{pooled}: {m} was not pooled from {ref}")
    paths = {"val": {m: [d / "predictions_val.csv" for d in ds] for m, ds in dirs.items()},
             "oof": {m: [pooled / f"oof_{m}_s{s}.csv" for s in SEEDS] for m in MODELS}}
    frames = {split: load_models(p, split) for split, p in paths.items()}
    if not set(frames["val"]["cnn"]["scan_id"]) <= set(frames["oof"]["cnn"]["scan_id"]):
        raise ValueError("some validation scans are not in the cross-validation pool")

    thresholds, rows = {}, [["model", "threshold from", "scans", "not Poor", "threshold", "specificity there"]]
    for m in frames["val"]:
        thresholds[m] = {}
        for role, split in (("primary", "val"), ("secondary", "oof")):
            df = frames[split][m]
            poor, p = (df["label"] == POOR).to_numpy(), df["p_poor"].to_numpy()
            t = thresholds[m][role] = choose_threshold(p, poor, TARGET_SPEC)
            source = "validation (primary)" if split == "val" else "cross-validation (secondary)"
            rows.append([m, source, str(len(df)), str(int((~poor).sum())), f"{t:.6f}", f"{(p[~poor] < t).mean():.4f}"])

    record = {"frozen_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"), "code": code_version(),
              "target_specificity": TARGET_SPEC, "thresholds": thresholds, "runs_root": str(Path(runs_root).resolve()),
              "oof_participants": sorted(set(frames["oof"]["cnn"]["participant_id"])),
              "inputs_sha256": {str(p): sha256(p) for ps in paths.values() for fs in ps.values() for p in fs}}
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "x") as f:
        json.dump(record, f, indent=1)
    print(format_table(rows))
    print(f"\nFrozen at {record['frozen_at_utc']}, commit {record['code']['commit']}\nSaved to {out}; no test prediction was read.")
    return record


def operating_point(df: pd.DataFrame, threshold: float) -> dict:
    """Poor sensitivity and specificity at a fixed threshold, with participant-level intervals."""
    poor, call = (df["label"] == POOR).to_numpy(), df["p_poor"].to_numpy() >= threshold
    members, rng = _members(df["participant_id"].to_numpy(), len(df)), np.random.default_rng(BOOT_SEED)
    reps = np.array([sens_spec(poor[i], call[i]) for i in (_draw(members, rng) for _ in range(N_BOOT))])
    lo, hi = np.nanpercentile(reps, [2.5, 97.5], axis=0)
    est = sens_spec(poor, call)
    out = {k: {"estimate": est[j], "ci_low": float(lo[j]), "ci_high": float(hi[j])}
           for j, k in enumerate(("sensitivity", "specificity"))}
    return {"threshold": threshold, **out, "poor_flagged": int(call[poor].sum()), "not_poor_flagged": int(call[~poor].sum())}


def criteria(primary: dict, auc_poor: dict) -> dict:
    """Which floors the lower limits exceed; ``met`` needs all three."""
    lower = {"sensitivity": primary["sensitivity"]["ci_low"], "specificity": primary["specificity"]["ci_low"],
             "auc_poor": auc_poor["ci_low"]}
    passed = {k: bool(lower[k] > floor) for k, floor in FLOORS.items()}
    return {**passed, "met": all(passed.values())}


def _fmt(m: dict) -> str:
    return f"{m['estimate']:.3f} [{m['ci_low']:.3f}, {m['ci_high']:.3f}]"


def score(out_dir) -> dict:
    out_dir = Path(out_dir)
    frozen, out = out_dir / "thresholds.json", out_dir / "results.json"
    if not frozen.is_file():
        raise SystemExit(f"{frozen} not found: run the freeze step first")
    if out.exists():
        raise SystemExit(f"{out} already exists: the test set is scored once")
    record = json.loads(frozen.read_text())
    changed = [p for p, h in record["inputs_sha256"].items() if not Path(p).is_file() or sha256(p) != h]
    if changed:
        raise SystemExit("these files changed after the thresholds were frozen:\n  " + "\n  ".join(changed))

    paths = {m: [d / "predictions_test.csv" for d in ds] for m, ds in run_dirs(record["runs_root"]).items()}
    frames = load_models(paths, "test")
    base = frames["cnn"]
    if set(base["participant_id"]) & set(record["oof_participants"]):
        raise ValueError("some test participants are also in the training and validation data")

    results = {"scored_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"), "code": code_version(),
               "thresholds_sha256": sha256(frozen), "frozen_at_utc": record["frozen_at_utc"], "models": {}}
    for m, df in frames.items():
        ev = evaluate_predictions(df["label"].to_numpy(int), df[list(PROBA_COLUMNS)].to_numpy(float),
                                  df["participant_id"].to_numpy(), None, N_BOOT, BOOT_SEED)
        ops = {role: operating_point(df, t) for role, t in record["thresholds"][m].items()}
        results["models"][m] = {"evaluation": ev, **ops, "criteria": criteria(ops["primary"], ev["metrics"]["auc_poor"])}

    raw, y, groups = {}, base["label"].to_numpy(int), base["participant_id"].to_numpy()
    results["comparisons"] = {}
    for a, b in itertools.combinations(MODELS, 2):
        pa, pb = (frames[m][list(PROBA_COLUMNS)].to_numpy(float) for m in (a, b))
        key, mc = f"{a} vs {b}", mcnemar_exact(y, pa, pb)
        boot = paired_bootstrap(y, pa, pb, groups, COMPARED, N_BOOT, BOOT_SEED)
        results["comparisons"][key] = {"mcnemar": mc, "paired_bootstrap": boot}
        raw[f"{key} | mcnemar"] = mc["p_value"]
        raw.update({f"{key} | {k}": r["p_value"] for k, r in boot.items()})
    results["holm_adjusted_p"] = holm(raw)

    with open(out, "x") as f:
        json.dump(results, f, indent=1)
    for m, df in frames.items():
        df.to_csv(out_dir / f"test_{m}.csv", index=False)
    print(report(results))
    print(f"\nFull results in {out}")
    return results


def report(results: dict) -> str:
    """Printed tables: totals only, no scan or participant IDs."""
    models = results["models"]
    first = next(iter(models.values()))["evaluation"]
    counts = ", ".join(f"{n} {k}" for k, n in first["class_counts"].items())
    parts = [f"Test set: {first['n']} scans, {first['n_participants']} participants ({counts})\n"
             f"Thresholds frozen {results['frozen_at_utc']}, scored {results['scored_at_utc']}, commit {results['code']['commit']}"]

    rows = [["model", "Poor AUC", "sensitivity", "specificity", "sens > 0.60", "spec > 0.80", "AUC > 0.80", "criteria"]]
    for m, r in models.items():
        c = r["criteria"]
        rows.append([m, _fmt(r["evaluation"]["metrics"]["auc_poor"]), _fmt(r["primary"]["sensitivity"]),
                     _fmt(r["primary"]["specificity"]), *("yes" if c[k] else "no" for k in FLOORS), "MET" if c["met"] else "not met"])
    parts.append("1. Success criteria, at the validation-set threshold (primary; lower limits against the floors)\n" + format_table(rows))

    rows = [["model", "threshold from", "threshold", "sensitivity", "specificity", "Poor flagged", "not Poor flagged"]]
    for m, r in models.items():
        for role, name in (("primary", "validation"), ("secondary", "cross-validation")):
            o = r[role]
            rows.append([m, name, f"{o['threshold']:.6f}", _fmt(o["sensitivity"]), _fmt(o["specificity"]),
                         str(o["poor_flagged"]), str(o["not_poor_flagged"])])
    parts.append("2. Both thresholds (cross-validation is secondary and does not affect the criteria)\n" + format_table(rows))

    keys = ("accuracy", "macro_auc", "quadratic_kappa", "macro_sensitivity", "macro_specificity", "sensitivity_poor", "specificity_poor")
    rows = [["model", *keys]] + [[m, *(_fmt(r["evaluation"]["metrics"][k]) for k in keys)] for m, r in models.items()]
    parts.append("3. Most probable grade, no threshold\n" + format_table(rows))

    rows = [["comparison", "measure", "difference [95% CI]", "p", "Holm p"]]
    adj = results["holm_adjusted_p"]
    for key, c in results["comparisons"].items():
        mc = c["mcnemar"]
        diff = (mc["a_correct_only"] - mc["b_correct_only"]) / first["n"]
        rows.append([key, "accuracy (McNemar)", f"{diff:+.3f} ({mc['a_correct_only']} v {mc['b_correct_only']} scans)",
                     f"{mc['p_value']:.4f}", f"{adj[f'{key} | mcnemar']:.4f}"])
        for k, r in c["paired_bootstrap"].items():
            rows.append([key, k, f"{r['difference']:+.3f} [{r['ci_low']:+.3f}, {r['ci_high']:+.3f}]", f"{r['p_value']:.4f}",
                         f"{adj[f'{key} | {k}']:.4f}"])
    parts.append(f"4. Planned models compared ({len(adj)} tests, Holm-corrected together)\n" + format_table(rows))
    return "\n\n".join(parts)


def main(argv=None) -> dict:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="step", required=True)
    fr = sub.add_parser("freeze", help="set and save the thresholds; reads no test prediction")
    fr.add_argument("--runs-root", required=True, help="folder of the ordinary-split runs")
    fr.add_argument("--kfold-root", required=True, help="folder of the k-fold runs, already pooled over seeds 1 to 5")
    sc = sub.add_parser("score", help="open the test predictions, once")
    for p in (fr, sc):
        p.add_argument("--out-dir", required=True, help="folder for thresholds.json and results.json")
    a = ap.parse_args(argv)
    return freeze(a.runs_root, a.kfold_root, a.out_dir) if a.step == "freeze" else score(a.out_dir)


if __name__ == "__main__":
    main()
