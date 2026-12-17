"""Early stopping: the stopper, and both trainers using a non-default score."""

import json
import math

import pytest

from hyperfind.training.early_stopping import DEFAULT_METRIC, EarlyStopper, from_config


def _run(stopper, values):
    """Feed scores epoch by epoch; returns (epochs that were new bests, epoch it stopped at or None)."""
    bests = []
    for epoch, v in enumerate(values, start=1):
        if stopper.update(v, epoch):
            bests.append(epoch)
        elif stopper.should_stop:
            return bests, epoch
    return bests, None


def test_default_is_the_original_rule():
    """Balanced accuracy, strictly greater, patience 10: the behaviour before this option existed."""
    s = from_config({})
    assert (s.metric, s.patience, s.min_delta) == (DEFAULT_METRIC, 10, 0.0) == ("balanced_accuracy", 10, 0.0)
    # best at epoch 3; epochs 4..13 are ten in a row without a new best
    bests, stopped = _run(s, [0.4, 0.45, 0.5] + [0.5, 0.49, 0.3, 0.5, 0.2, 0.4, 0.1, 0.3, 0.5, 0.45])
    assert bests == [1, 2, 3] and stopped == 13
    assert s.best == 0.5 and s.best_epoch == 3 and s.summary()["stopped_early"]


def test_a_tie_is_not_an_improvement_and_any_gain_is_when_min_delta_is_zero():
    s = EarlyStopper(patience=3)
    assert _run(s, [0.5, 0.5, 0.5000001])[0] == [1, 3]


def test_min_delta_ignores_small_gains_and_measures_against_the_best():
    s = EarlyStopper("macro_auc", patience=3, min_delta=0.01)
    # +0.004 and +0.009 are not enough; relative to the best (0.70), 0.711 is
    bests, stopped = _run(s, [0.70, 0.704, 0.709, 0.711])
    assert bests == [1, 4] and stopped is None
    assert s.best == 0.711


def test_loss_is_minimised():
    s = EarlyStopper("loss", patience=2, min_delta=0.1)
    bests, stopped = _run(s, [1.0, 0.95, 0.8, 0.85, 0.9])
    assert bests == [1, 3] and stopped == 5
    assert s.best == 0.8


def test_first_epoch_always_gives_a_checkpoint_even_if_undefined():
    s = EarlyStopper("auc_poor", patience=2)
    assert s.update(math.nan, 1) is True                 # something to load at the end
    assert s.update(math.nan, 2) is False                # undefined never beats anything
    assert s.update(0.6, 3) is True                      # the first defined score replaces an undefined one
    assert s.update(math.nan, 4) is False
    assert s.best == 0.6 and s.best_epoch == 3


def test_stops_exactly_at_patience():
    s = EarlyStopper(patience=2)
    assert s.update(0.5, 1) and not s.should_stop
    assert not s.update(0.4, 2) and not s.should_stop
    assert not s.update(0.4, 3) and s.should_stop


def test_score_picks_the_chosen_metric_and_complains_if_missing():
    s = EarlyStopper("macro_auc")
    assert s.score({"macro_auc": 0.7, "loss": 3}) == 0.7
    with pytest.raises(KeyError, match="macro_auc"):
        s.score({"loss": 3})


@pytest.mark.parametrize("kwargs", [{"metric": "accuracy"}, {"patience": 0}, {"min_delta": -0.1}])
def test_bad_settings_are_rejected(kwargs):
    with pytest.raises(ValueError):
        EarlyStopper(**kwargs)


def test_summary_is_json_serialisable():
    s = EarlyStopper("macro_auc", patience=2)
    _run(s, [0.6, 0.5, 0.5])
    out = json.loads(json.dumps(s.summary()))
    assert out == {"metric": "macro_auc", "patience": 2, "min_delta": 0.0, "best_score": 0.6,
                   "best_epoch": 1, "epochs_run": 3, "stopped_early": True}
