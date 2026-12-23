"""Model C training: per-plane loss and class weights, worst-of metrics, end-to-end CLI."""

import numpy as np
import pandas as pd
import pytest
import torch

from hyperfind.data.swoop_dataset import IGNORE_LABEL
from hyperfind.models.resnet3d import PLANE_EMBEDDINGS, HyperfindResNet3D
from hyperfind.training.train_resnet3d import compute_class_weights, plane_criteria, run_epoch, worst_of

nib = pytest.importorskip("nibabel")
pytest.importorskip("openpyxl")


# ── helpers ───────────────────────────────────────────────────────────────────

def test_worst_of_ignores_unusable_planes():
    preds = np.array([[0, 2, 1], [2, 0, 0], [1, 1, 1]])
    valid = np.array([[True, True, True], [False, True, True], [False, False, False]])
    assert worst_of(preds, valid).tolist() == [2, 0, 0]


def test_class_weights_skip_ignored_labels():
    w = compute_class_weights(np.array([0, 0, 0, 1, 2, IGNORE_LABEL, IGNORE_LABEL]))
    assert w.sum().item() == pytest.approx(1.0) and w[0] < w[1] == w[2]


def test_each_plane_gets_its_own_class_weights():
    df = pd.DataFrame({
        "label": [0, 2, 2, 2], "label_axi": [0, 0, 0, 0],            # axial: all good
        "label_cor": [0, 2, 2, 2], "label_sag": [0, 0, 0, 2],
    })
    crit = plane_criteria({}, df, torch.device("cpu"))
    w = [c.class_weights for c in crit]
    assert len(w) == 3
    assert not torch.allclose(w[1], w[2])                            # planes differ in how often they are bad
    assert w[1][2] < w[1][0]                                        # frequent class gets the smaller weight


# ── an epoch with a blank plane and unlabelled planes ─────────────────────────

class _Loader:
    def __init__(self, batches):
        self.batches = batches

    def __iter__(self):
        return iter(self.batches)


def _batch(B=4, H=16, W=16, D=4, seed=0):
    g = torch.Generator().manual_seed(seed)
    labels = torch.randint(0, 3, (B, 3), generator=g)
    labels[0, 0] = IGNORE_LABEL
    valid = torch.ones(B, 3, dtype=torch.bool)
    valid[1, 2] = False
    labels[1, 2] = IGNORE_LABEL
    return {
        "volume": torch.rand(B, 3, 1, H, W, D, generator=g), "valid": valid,
        "plane_labels": labels, "label": labels.clamp(min=0).max(1).values,
    }


@pytest.mark.parametrize("mode", PLANE_EMBEDDINGS)
def test_run_epoch_trains_and_reports_per_plane_metrics(mode):
    model = HyperfindResNet3D(base_channels=8, plane_embedding=mode)
    df = pd.DataFrame({"label": [0, 1, 2, 2], "label_axi": [0, 1, 0, 2], "label_cor": [0, 1, 2, 0],
                       "label_sag": [0, 0, 2, 2]})
    crit = plane_criteria({}, df, torch.device("cpu"))
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
    before = [p.detach().clone() for p in model.parameters()]
    m = run_epoch(model, _Loader([_batch(seed=1), _batch(seed=2)]), crit, opt, torch.device("cpu"))
    assert np.isfinite(m["loss"]) and 0 <= m["bal_acc"] <= 1
    assert {"bal_acc_axi", "bal_acc_cor", "bal_acc_sag"} <= set(m)
    assert any(not torch.equal(a, b) for a, b in zip(before, model.parameters()))


def test_blank_plane_gets_no_gradient_and_no_prediction_influence():
    model = HyperfindResNet3D(base_channels=8)
    df = pd.DataFrame({"label": [0, 1, 2, 2], "label_axi": [0, 1, 0, 2], "label_cor": [0, 1, 2, 0],
                       "label_sag": [0, 0, 2, 2]})
    crit = plane_criteria({}, df, torch.device("cpu"))
    batch = _batch(seed=3)
    batch["valid"][:, 2] = False
    batch["plane_labels"][:, 2] = IGNORE_LABEL
    run_epoch(model, _Loader([batch]), crit, torch.optim.AdamW(model.parameters(), lr=1e-3), torch.device("cpu"))
    assert model.fc.weight.grad[2].abs().sum() == 0                  # sagittal head never saw a plane


def test_run_epoch_with_no_labelled_plane_does_not_crash():
    model = HyperfindResNet3D(base_channels=8)
    batch = _batch(seed=4)
    batch["plane_labels"][:] = IGNORE_LABEL
    df = pd.DataFrame({"label": [0, 2], "label_axi": [0, 2], "label_cor": [0, 2], "label_sag": [0, 2]})
    run_epoch(model, _Loader([batch]), plane_criteria({}, df, torch.device("cpu")),
              torch.optim.AdamW(model.parameters(), lr=1e-3), torch.device("cpu"))


# ── end to end ────────────────────────────────────────────────────────────────

def _dataset(tmp_path, n=14):
    rng = np.random.default_rng(0)
    layouts = {"AXI": (20, 20, 8), "SAG": (8, 20, 20), "COR": (20, 8, 20)}
    words = {0: "good", 1: "unsure", 2: "bad"}
    rows = []
    for i in range(n):
        name = f"191_{100000 + i}_3M"
        d = tmp_path / "W1_LF" / name
        d.mkdir(parents=True)
        lab = {k: int(rng.choice(3, p=[0.5, 0.3, 0.2])) for k in layouts}
        for k, shape in layouts.items():
            g = np.indices(shape)
            r = sum(((g[a] - shape[a] / 2) / (shape[a] * 0.35)) ** 2 for a in range(3))
            vol = np.exp(-r) * 100 + rng.normal(0, 2 + 10 * lab[k], shape)
            nib.save(nib.Nifti1Image(np.abs(vol).astype(np.float32), np.eye(4)), str(d / f"{name}_T2_{k}.nii.gz"))
        rows.append({"scan_name": name, "QC_all_T2": {0: "passed", 1: "unsure", 2: "failed"}[max(lab.values())],
                     **{f"quality_{k}_T2": words[v] for k, v in lab.items()}})
    xl = tmp_path / "labels.xlsx"
    pd.DataFrame(rows).to_excel(xl, index=False)
    return tmp_path, xl


def _cfg(tmp_path, mode, root, xl):
    return {
        "data": {"data_root": str(root), "label_files": [str(xl)], "qc_col": "QC_all_T2",
                 "val_frac": 0.2, "test_frac": 0.2, "cache_dir": str(tmp_path / "cache"), "num_workers": 0},
        "model": {"target_shape": [16, 16, 4], "batch_size": 2, "base_channels": 8, "plane_embedding": mode},
        "loss": {}, "pretrain": {},
        "training": {"n_epochs": 2, "patience": 5, "amp": False},
        "output": {"run_dir": str(tmp_path / f"run_{mode}")},
        "seed": 0,
    }


@pytest.mark.parametrize("mode", PLANE_EMBEDDINGS)
def test_train_resnet3d_end_to_end(tmp_path, mode):
    from hyperfind.training.train_resnet3d import main
    root, xl = _dataset(tmp_path)
    main(_cfg(tmp_path, mode, root, xl))
    run = tmp_path / f"run_{mode}"
    assert (run / "best_model.pt").is_file()
    model = HyperfindResNet3D.load(run / "best_model.pt", base_channels=8, plane_embedding=mode)
    assert model.plane_embedding == mode
    assert len(list((tmp_path / "cache").glob("*_16x16x4.npy"))) == 14 * 3     # one per scan and plane


def test_resnet3d_can_discard_its_checkpoint_and_use_a_float16_cache(tmp_path):
    from hyperfind.training.train_resnet3d import main
    root, xl = _dataset(tmp_path)
    cfg = _cfg(tmp_path, "channel", root, xl)
    cfg["output"]["keep_checkpoint"] = False
    cfg["data"]["cache_dtype"] = "float16"
    main(cfg)
    run = tmp_path / "run_channel"
    assert (run / "results.json").is_file() and (run / "predictions_val.csv").is_file()
    assert not (run / "best_model.pt").exists()
    assert len(list((tmp_path / "cache").glob("*_16x16x4_f16.npy"))) == 14 * 3


def test_unknown_plane_embedding_in_config_is_rejected(tmp_path):
    from hyperfind.training.train_resnet3d import main
    root, xl = _dataset(tmp_path, 8)
    with pytest.raises(ValueError, match="plane_embedding"):
        main(_cfg(tmp_path, "film", root, xl))


def test_checkpoint_is_saved_even_if_validation_score_is_zero(tmp_path, monkeypatch):
    """A validation balanced accuracy of exactly 0 (easy on tiny splits) must not skip every checkpoint."""
    import hyperfind.training.train_resnet3d as mod
    real = mod.run_epoch

    def zero_val(model, loader, criteria, optimizer, *a, **k):
        out = real(model, loader, criteria, optimizer, *a, **k)
        if optimizer is None:
            out["bal_acc"] = 0.0
        return out

    monkeypatch.setattr(mod, "run_epoch", zero_val)
    root, xl = _dataset(tmp_path, 8)
    mod.main(_cfg(tmp_path, "none", root, xl))
    assert (tmp_path / "run_none" / "best_model.pt").is_file()


def test_run_epoch_collects_overall_probabilities_with_a_blank_plane():
    model = HyperfindResNet3D(num_classes=3, base_channels=8)
    batches = [{**_batch(seed=s), "scan_id": [f"191_{s}{i}_3M" for i in range(4)]} for s in (1, 2)]
    crit = plane_criteria({}, pd.DataFrame({"label": [0, 1], "label_axi": [0, 1], "label_cor": [0, 1], "label_sag": [0, 1]}),
                          torch.device("cpu"))
    pred = {}
    run_epoch(model, _Loader(batches), crit, None, torch.device("cpu"), predictions=pred)
    assert pred["proba"].shape == (8, 3) and len(pred["scan_ids"]) == 8 and len(pred["y"]) == 8
    assert np.allclose(pred["proba"].sum(axis=1), 1.0) and (pred["proba"] >= 0).all()
