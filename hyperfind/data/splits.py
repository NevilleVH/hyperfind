"""
The (train, val, evaluation) split a training script uses, from the config.

By default this is ``SwoopDataset.split``: train / val / the sealed test split, and the evaluation set is
named ``test``.  With ``data.n_folds`` and ``data.fold`` set it is one fold of a participant-grouped
k-fold cross-validation (``SwoopDataset.fold_split``): the evaluation set is the held-out fold, named
``oof`` (out of fold), and the sealed test split is not loaded at all.  The name is what the training
scripts give the predictions file and the ``results.json`` block, so a fold's predictions can never be
mistaken for test-split predictions.

``data.age_range_months`` drops scans outside an age range from the views, after the participants have been assigned
(see ``hyperfind.data.age_filter``), so the filter never moves a participant to another split or fold.
"""

from __future__ import annotations

import logging

from hyperfind.data.age_filter import check_age_range, in_age_range

logger = logging.getLogger(__name__)

TEST, OOF = "test", "oof"


def kfold_settings(cfg: dict):
    """``(n_folds, fold)`` from ``cfg["data"]``, both ``None`` for an ordinary run; one without the other is an error."""
    data = cfg["data"]
    n_folds, fold = data.get("n_folds"), data.get("fold")
    if (n_folds is None) != (fold is None):
        raise ValueError("data.n_folds and data.fold must be set together (both null for an ordinary run)")
    return n_folds, fold


def _filter_ages(views: dict, age_range) -> None:
    """Drop the scans outside ``age_range`` from each view, in place."""
    if check_age_range(age_range) is None:
        return
    removed = {}
    for name, view in views.items():
        keep = in_age_range(view.df["scan_name"], age_range)
        removed[name] = int((~keep).sum())
        view.df = view.df[keep].reset_index(drop=True)
        if view.df.empty:
            raise ValueError(f"data.age_range_months={list(age_range)} leaves no scans in the {name} split")
    logger.info("Age filter %s months, applied after the split: removed %s scans.", list(age_range),
                "  ".join(f"{k}={v}" for k, v in removed.items()))


def make_splits(full_ds, cfg: dict, seed: int):
    """``(train, val, evaluation, evaluation_name)``; ``seed`` is the split seed."""
    data = cfg["data"]
    n_folds, fold = kfold_settings(cfg)
    if n_folds is None:
        train, val, test = full_ds.split(val_frac=data.get("val_frac", 0.15), test_frac=data.get("test_frac", 0.15), seed=seed)
        _filter_ages({"train": train, "val": val, TEST: test}, data.get("age_range_months"))
        return train, val, test, TEST
    train, val, held = full_ds.fold_split(n_folds, fold, inner_val_frac=data.get("inner_val_frac", 0.10),
                                          test_frac=data.get("test_frac", 0.15), seed=seed)
    _filter_ages({"train": train, "val": val, OOF: held}, data.get("age_range_months"))
    return train, val, held, OOF
