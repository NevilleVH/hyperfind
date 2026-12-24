"""k-fold cross-validation: the fold split, the config switch, the grid's --n-folds and the pooled report."""
import numpy as np
import pandas as pd
import pytest

from hyperfind.data.splits import OOF, TEST, make_splits
from hyperfind.data.swoop_dataset import SwoopDataset
from hyperfind.evaluation import kfold
from hyperfind import grid


def _dataset(n_part=60, visits=(1, 2), seed=0):
    rng = np.random.default_rng(seed)
    rows = []
    for p in range(n_part):
        base = rng.choice([0, 1, 2], p=[0.55, 0.28, 0.17])
        for v in visits:
            rows.append({"scan_name": f"191_{p}_{v}M", "participant_id": f"191_{p}", "label": int(base)})
    ds = object.__new__(SwoopDataset)
    ds.data_root, ds.qc_col, ds.df = "unused", "QC_all_T2", pd.DataFrame(rows)
    return ds


def _participants(view):
    return set(view.df["participant_id"])


# ── the split ─────────────────────────────────────────────────────────────────

def test_fold_split_leaves_the_test_participants_alone():
    ds = _dataset()
    _, _, test = ds.split(seed=7)
    seen = set()
    for f in range(5):
        train, val, held = ds.fold_split(5, f, seed=7)
        assert not (_participants(test) & (_participants(train) | _participants(val) | _participants(held)))
        seen |= _participants(held)
    assert seen == set(ds.df["participant_id"]) - _participants(test)


def test_each_participant_is_held_out_exactly_once_and_views_are_disjoint():
    ds = _dataset()
    held_all = []
    for f in range(4):
        train, val, held = ds.fold_split(4, f, seed=3)
        assert not (_participants(train) & _participants(val))
        assert not (_participants(train) & _participants(held))
        assert not (_participants(val) & _participants(held))
        held_all += sorted(_participants(held))
    assert len(held_all) == len(set(held_all))


def test_folds_are_stratified_on_the_participants_grade():
    ds = _dataset(n_part=200)
    counts = [int((ds.fold_split(5, f, seed=1)[2].df.groupby("participant_id")["label"].first() == 2).sum()) for f in range(5)]
    assert max(counts) - min(counts) <= 1


def test_inner_validation_fraction_and_determinism():
    ds = _dataset(n_part=100)
    a = ds.fold_split(5, 2, inner_val_frac=0.2, seed=5)
    b = ds.fold_split(5, 2, inner_val_frac=0.2, seed=5)
    assert [list(v.df["scan_name"]) for v in a] == [list(v.df["scan_name"]) for v in b]
    n_rest = len(_participants(a[0])) + len(_participants(a[1]))
    assert abs(len(_participants(a[1])) / n_rest - 0.2) < 0.05


@pytest.mark.parametrize("kw", [dict(n_folds=1, fold=0), dict(n_folds=5, fold=5), dict(n_folds=5, fold=-1),
                                dict(n_folds=5, fold=0, inner_val_frac=0.0), dict(n_folds=5, fold=0, inner_val_frac=0.6)])
def test_fold_split_validates_its_arguments(kw):
    with pytest.raises(ValueError):
        _dataset().fold_split(**kw)


# ── config switch ─────────────────────────────────────────────────────────────

def test_make_splits_defaults_to_the_ordinary_split():
    ds = _dataset()
    train, val, ev, name = make_splits(ds, {"data": {"n_folds": None, "fold": None}}, 9)
    t2, v2, e2 = ds.split(seed=9)
    assert name == TEST and list(ev.df["scan_name"]) == list(e2.df["scan_name"])
    assert list(train.df["scan_name"]) == list(t2.df["scan_name"])


def test_make_splits_fold_mode_names_the_evaluation_set_oof():
    ds = _dataset()
    _, _, ev, name = make_splits(ds, {"data": {"n_folds": 5, "fold": 1}}, 9)
    assert name == OOF
    assert list(ev.df["scan_name"]) == list(ds.fold_split(5, 1, seed=9)[2].df["scan_name"])


@pytest.mark.parametrize("data", [{"n_folds": 5, "fold": None}, {"n_folds": None, "fold": 2}, {"n_folds": 5}])
def test_n_folds_and_fold_must_be_set_together(data):
    with pytest.raises(ValueError, match="together"):
        make_splits(_dataset(), {"data": data}, 1)


# ── grid ──────────────────────────────────────────────────────────────────────

def _spec(tmp_path):
    import yaml
    cfg = grid.Path(__file__).resolve().parents[1] / "configs" / "resnet3d.yaml"
    p = tmp_path / "s.yaml"
    p.write_text(yaml.safe_dump({"name": "g", "model": "resnet3d", "selection_metric": "val.bal_acc", "seeds": [1, 2],
                                 "variants": {"a": {"training.lr": 3.0e-5}}}))
    return grid.load_spec(p, repo_root=cfg.parents[1])


def test_expand_folds_names_and_flags(tmp_path):
    spec = _spec(tmp_path)
    runs = grid.expand(spec, n_folds=3)
    assert [r.name for r in runs] == [f"a_f{f}_s{s}" for f in range(3) for s in (1, 2)]
    flags = grid.set_flags(spec, runs[0], tmp_path)
    assert "data.n_folds=3" in flags and "data.fold=0" in flags
    assert "data.fold" not in " ".join(grid.set_flags(spec, grid.expand(spec)[0], tmp_path))


def test_expand_folds_subset_and_errors(tmp_path):
    spec = _spec(tmp_path)
    assert [r.fold for r in grid.expand(spec, seeds=[1], n_folds=5, folds=[0, 3])] == [0, 3]
    for kw in (dict(folds=[0]), dict(n_folds=1), dict(n_folds=3, folds=[3]), dict(n_folds=3, folds=[1, 1])):
        with pytest.raises(grid.SpecError):
            grid.expand(spec, **kw)


def test_a_variant_may_not_set_the_fold(tmp_path):
    import yaml
    p = tmp_path / "bad.yaml"
    p.write_text(yaml.safe_dump({"name": "g", "model": "resnet3d", "selection_metric": "val.bal_acc", "seeds": [1],
                                 "variants": {"a": {"data.fold": 2}}}))
    with pytest.raises(grid.SpecError, match="launcher controls"):
        grid.load_spec(p, repo_root=grid.Path(__file__).resolve().parents[1])


# ── pooled report ─────────────────────────────────────────────────────────────

def _write_runs(root, spec, variant, n_folds, seeds, n_part=40, quality=2.0, rng_seed=0):
    """Fake fold runs: every participant in one fold, probabilities that carry a signal of strength ``quality``."""
    rng = np.random.default_rng(rng_seed)
    labels = rng.choice([0, 1, 2], size=n_part, p=[0.5, 0.3, 0.2])
    fold_of = np.arange(n_part) % n_folds
    for s in seeds:
        r = np.random.default_rng(100 * s + rng_seed)
        for f in range(n_folds):
            idx = np.flatnonzero(fold_of == f)
            logits = r.normal(0, 1, (len(idx), 3)) + quality * np.eye(3)[labels[idx]]
            p = np.exp(logits) / np.exp(logits).sum(1, keepdims=True)
            d = root / spec / f"{variant}_f{f}_s{s}"
            d.mkdir(parents=True)
            pd.DataFrame({"scan_id": [f"191_{i}_1M" for i in idx], "label": labels[idx], "p_good": p[:, 0],
                          "p_unsure": p[:, 1], "p_poor": p[:, 2]}).to_csv(d / "predictions_oof.csv", index=False)


def test_pool_folds_rejects_a_scan_in_two_folds():
    a = pd.DataFrame({"scan_id": ["191_1_1M"], "label": [0], "p_good": [1.0], "p_unsure": [0.0], "p_poor": [0.0],
                      "participant_id": ["191_1"]})
    b = a.copy()
    with pytest.raises(ValueError, match="more than one fold"):
        kfold.pool_folds({0: a, 1: b})


def test_pool_folds_rejects_a_participant_split_across_folds():
    mk = lambda sid: pd.DataFrame({"scan_id": [sid], "label": [0], "p_good": [1.0], "p_unsure": [0.0], "p_poor": [0.0],
                                   "participant_id": ["191_1"]})
    with pytest.raises(ValueError, match="participants appear in more than one fold"):
        kfold.pool_folds({0: mk("191_1_1M"), 1: mk("191_1_2M")})


@pytest.mark.parametrize("target", [0.8, 0.9, 0.95])
def test_threshold_meets_the_target_specificity_and_is_the_lowest_that_does(target):
    rng = np.random.default_rng(0)
    p = rng.uniform(size=400)
    is_poor = rng.uniform(size=400) < 0.2
    t = kfold.choose_threshold(p, is_poor, target)
    neg = p[~is_poor]
    assert (neg < t).mean() >= target
    lower = np.nextafter(neg[neg < t].max(), -np.inf)
    assert (neg < lower).mean() < target or lower >= t


def test_each_fold_threshold_ignores_that_fold():
    rng = np.random.default_rng(1)
    df = pd.DataFrame({"label": rng.choice([0, 2], 300, p=[0.8, 0.2]), "p_poor": rng.uniform(size=300),
                       "fold": np.arange(300) % 3, "participant_id": [f"p{i}" for i in range(300)]})
    a = kfold.poor_decisions(df, 0.9)
    df2 = df.copy()
    held = df2["fold"] == 0
    df2.loc[held, "p_poor"] = 1.0 - df2.loc[held, "p_poor"]          # scramble fold 0 only
    b = kfold.poor_decisions(df2, 0.9)
    # folds 1 and 2 see fold 0's scores in their thresholds, so their calls may change; fold 0's own threshold must not
    f0_thr_a = kfold.choose_threshold(df.loc[~held, "p_poor"].to_numpy(), (df.loc[~held, "label"] == 2).to_numpy(), 0.9)
    f0_thr_b = kfold.choose_threshold(df2.loc[~held, "p_poor"].to_numpy(), (df2.loc[~held, "label"] == 2).to_numpy(), 0.9)
    assert f0_thr_a == f0_thr_b
    assert ((a[held.to_numpy()]) == (df.loc[held, "p_poor"].to_numpy() >= f0_thr_a)).all()
    assert ((b[held.to_numpy()]) == (df2.loc[held, "p_poor"].to_numpy() >= f0_thr_b)).all()


def test_report_end_to_end(tmp_path, capsys):
    _write_runs(tmp_path, "g1", "good", 4, [1, 2], n_part=80, quality=2.5, rng_seed=0)
    _write_runs(tmp_path, "g2", "weak", 4, [1, 2], n_part=80, quality=0.3, rng_seed=0)      # same scans and labels
    raw = kfold.main(["--runs-root", str(tmp_path), "--n-folds", "4", "--seeds", "1", "2",
                      "--model", "good=g1:good", "--model", "weak=g2:weak", "--ensemble", "both=good+weak",
                      "--n-boot", "50"])
    out = capsys.readouterr().out
    assert {"good", "good@s1", "good@s2", "weak", "both"} <= set(raw)
    auc = lambda n: raw[n]["evaluation"]["metrics"]["auc_poor"]["estimate"]
    assert auc("good") > auc("weak") + 0.1
    assert raw["good"]["evaluation"]["n"] == 80
    assert (tmp_path / "kfold" / "seeds_1-2" / "oof_good.csv").is_file() and "Poor-vs-rest AUC" in out


def test_report_names_the_missing_run(tmp_path):
    _write_runs(tmp_path, "g1", "good", 3, [1], n_part=30)
    import shutil
    shutil.rmtree(tmp_path / "g1" / "good_f2_s1")
    with pytest.raises(FileNotFoundError, match="good_f2_s1"):
        kfold.main(["--runs-root", str(tmp_path), "--n-folds", "3", "--seeds", "1", "--model", "m=g1:good"])


def test_reports_with_other_seed_lists_do_not_overwrite_each_other(tmp_path):
    _write_runs(tmp_path, "g1", "good", 3, [1, 2], n_part=45)
    args = ["--runs-root", str(tmp_path), "--n-folds", "3", "--model", "m=g1:good", "--n-boot", "10"]
    kfold.main(args + ["--seeds", "1", "2"])
    kfold.main(args + ["--seeds", "1"])
    two, one = tmp_path / "kfold" / "seeds_1-2", tmp_path / "kfold" / "seeds_1"
    assert (two / "oof_m_s2.csv").is_file() and not (one / "oof_m_s2.csv").is_file()
    avg = pd.read_csv(two / "oof_m.csv")
    single = pd.read_csv(one / "oof_m.csv")
    assert not np.allclose(avg["p_poor"], single["p_poor"])          # the average is not seed 1 alone


def test_a_name_cannot_silently_change_its_source(tmp_path):
    _write_runs(tmp_path, "g1", "a", 3, [1], n_part=45)
    _write_runs(tmp_path, "g1", "b", 3, [1], n_part=45, rng_seed=5)
    base = ["--runs-root", str(tmp_path), "--n-folds", "3", "--seeds", "1", "--n-boot", "10"]
    kfold.main(base + ["--model", "m=g1:a"])
    kfold.main(base + ["--model", "m=g1:a"])                          # same source again: fine
    with pytest.raises(ValueError, match="different predictions under the same name"):
        kfold.main(base + ["--model", "m=g1:b"])
    kfold.main(base + ["--model", "m=g1:b", "--out-dir", str(tmp_path / "elsewhere")])


def test_paired_metrics_option_adds_poor_auc_and_keeps_the_default(tmp_path):
    from hyperfind.evaluation import evaluate
    _write_runs(tmp_path, "g1", "a", 3, [1], n_part=45, quality=2.0)
    _write_runs(tmp_path, "g1", "b", 3, [1], n_part=45, quality=0.5)
    kfold.main(["--runs-root", str(tmp_path), "--n-folds", "3", "--seeds", "1", "--model", "a=g1:a", "--model", "b=g1:b",
                "--n-boot", "10"])
    d = tmp_path / "kfold" / "seeds_1"
    default = evaluate.run([d / "oof_a.csv", d / "oof_b.csv"], ["a", "b"], n_boot=30)
    assert set(default["comparisons"]["a vs b"]["paired_bootstrap"]) == {"macro_auc", "quadratic_kappa"}
    more = evaluate.run([d / "oof_a.csv", d / "oof_b.csv"], ["a", "b"], n_boot=30,
                        paired_metrics=["macro_auc", "auc_poor", "quadratic_kappa"])
    pb = more["comparisons"]["a vs b"]["paired_bootstrap"]
    assert set(pb) == {"macro_auc", "auc_poor", "quadratic_kappa"} and pb["auc_poor"]["difference"] > 0
    assert len(more["holm_adjusted_p"]) == len(default["holm_adjusted_p"]) + 1
