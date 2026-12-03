"""Synthetic Poor scans: generation script, TSV loading and training integration."""

import importlib.util
import json
import logging
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

nib = pytest.importorskip("nibabel")

from hyperfind.data.slice_dataset import SliceBagDataset
from hyperfind.data.swoop_dataset import SwoopDataset
from hyperfind.data.synthetic import attach_native_orientations, load_synthetic_rows
from hyperfind.data.volume_dataset import VolumeDataset

ROOT = Path(__file__).resolve().parents[1]


def _load_script():
    spec = importlib.util.spec_from_file_location("generate_synthetic", ROOT / "scripts" / "generate_synthetic.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _volume(seed, shape=(32, 32, 10)):
    rng = np.random.default_rng(seed)
    g = np.indices(shape)
    c = [s / 2 for s in shape]
    r = sum(((g[i] - c[i]) / (shape[i] * 0.35)) ** 2 for i in range(3))
    return (np.exp(-r) * 100 + rng.normal(0, 3, shape)).astype(np.float32)


# (participant, timepoints, QC label)
PARTICIPANTS = [
    ("100001", ["3M", "6M"], "passed"),
    ("100002", ["3M", "6M"], "passed"),
    ("100003", ["3M", "6M"], "passed"),
    ("100004", ["3M", "6M"], "passed"),
    ("100005", ["3M", "6M"], "failed"),
    ("100006", ["3M", "6M"], "unsure"),
]


@pytest.fixture
def dataset_dir(tmp_path):
    """A tiny on-disk Swoop-style dataset plus an Excel label file."""
    wave = tmp_path / "W1_LF"
    rows = []
    for pid, tps, label in PARTICIPANTS:
        for tp in tps:
            name = f"191_{pid}_{tp}"
            d = wave / name
            d.mkdir(parents=True)
            # identical content for every scan: any difference between synthetic
            # outputs must therefore come from the corruption, not the source
            for ori in ("AXI", "SAG", "COR"):
                nib.save(nib.Nifti1Image(_volume(0), np.eye(4)), str(d / f"{name}_T2_{ori}.nii.gz"))
            rows.append({"scan_name": name, "QC_all_T2": label})
    xlsx = tmp_path / "labels.xlsx"
    pd.DataFrame(rows).to_excel(xlsx, index=False)
    return tmp_path, xlsx


def _cfg(dataset_dir, out_dir, **extra):
    root, xlsx = dataset_dir
    cfg = {
        "data": {"data_root": str(root), "label_files": [str(xlsx)], "qc_col": "QC_all_T2"},
        "corruption": {"corruption_type": "both", "n_synthetic": 2},
        "output": {"synthetic_dir": str(out_dir), "run_dir": str(out_dir / "tb")},
        "validate_iqms": False,
        "seed": 7,
    }
    cfg.update(extra)
    return cfg


# ── generation script ────────────────────────────────────────────────────────

def test_generation_writes_volumes_and_a_loadable_tsv(dataset_dir, tmp_path):
    out = tmp_path / "synth"
    _load_script().main(_cfg(dataset_dir, out))

    tsv = out / "synthetic_labels.tsv"
    df = pd.read_csv(tsv, sep="\t", dtype=str)
    assert len(df) == 8 * 2                                   # 8 Good scans x n_synthetic
    assert df["scan_name"].is_unique
    assert set(df["qc_label"]) == {"Poor"}
    assert df["axi_path"].map(lambda p: Path(p).is_file()).all()
    # sources are Good scans only
    assert set(df["participant_id"]) == {"100001", "100002", "100003", "100004"}
    assert set(df["source_scan"]).issubset({f"191_{p}_{t}" for p in ("100001", "100002", "100003", "100004") for t in ("3M", "6M")})

    rows = load_synthetic_rows(tsv)
    assert len(rows) == 16 and set(rows["label"]) == {2}


def test_each_source_scan_gets_a_different_corruption(dataset_dir, tmp_path):
    """Regression: a shared seed gave every scan identical corruption parameters."""
    out = tmp_path / "synth"
    _load_script().main(_cfg(dataset_dir, out))
    df = pd.read_csv(out / "synthetic_labels.tsv", sep="\t", dtype=str)
    first = df[df["scan_name"].str.endswith("_001")]
    vols = [nib.load(p).get_fdata() for p in first["axi_path"]]
    assert len(vols) == 8
    # the 8 sources are voxel-identical, so any difference comes from the corruption
    diffs = [not np.allclose(vols[0], v) for v in vols[1:]]
    assert all(diffs)


def test_generation_is_reproducible(dataset_dir, tmp_path):
    a, b = tmp_path / "a", tmp_path / "b"
    gs = _load_script()
    gs.main(_cfg(dataset_dir, a))
    gs.main(_cfg(dataset_dir, b))
    for f in sorted(a.glob("*.nii.gz")):
        np.testing.assert_array_equal(nib.load(f).get_fdata(), nib.load(b / f.name).get_fdata())


def test_scan_seed_is_stable_and_scan_specific():
    gs = _load_script()
    assert gs._scan_seed(42, "191_1_3M") == gs._scan_seed(42, "191_1_3M")
    assert gs._scan_seed(42, "191_1_3M") != gs._scan_seed(42, "191_2_3M")
    assert gs._scan_seed(42, "191_1_3M") != gs._scan_seed(43, "191_1_3M")
    assert 0 <= gs._scan_seed(42, "x") < 2**32


def test_iqm_validation_report_is_produced(dataset_dir, tmp_path):
    out = tmp_path / "synth"
    _load_script().main(_cfg(dataset_dir, out, validate_iqms=True))
    report = json.loads((out / "iqm_overlap_report.json").read_text())
    assert "mean_bhattacharyya" in report and report["per_feature"]


def test_max_scans_limits_sources(dataset_dir, tmp_path):
    out = tmp_path / "synth"
    cfg = _cfg(dataset_dir, out)
    cfg["data"]["max_scans"] = 6
    cfg["corruption"]["n_synthetic"] = 1
    _load_script().main(cfg)
    n = len(pd.read_csv(out / "synthetic_labels.tsv", sep="\t"))
    assert 0 < n <= 6


# ── loader ───────────────────────────────────────────────────────────────────

def _write_tsv(tmp_path, rows, name="s.tsv"):
    p = tmp_path / name
    pd.DataFrame(rows).to_csv(p, sep="\t", index=False)
    return p


def _nii(tmp_path, name):
    p = tmp_path / f"{name}.nii.gz"
    nib.save(nib.Nifti1Image(_volume(1), np.eye(4)), str(p))
    return str(p)


def test_loader_keeps_only_training_participants(tmp_path, caplog):
    tsv = _write_tsv(tmp_path, [
        {"scan_name": "a_synth", "participant_id": "100001", "qc_label": "Poor", "axi_path": _nii(tmp_path, "a")},
        {"scan_name": "b_synth", "participant_id": "100002", "qc_label": "Poor", "axi_path": _nii(tmp_path, "b")},
    ])
    with caplog.at_level(logging.INFO):
        rows = load_synthetic_rows(tsv, train_participants=["100001", "999"])
    assert rows["scan_name"].tolist() == ["a_synth"]
    assert "leakage" in caplog.text


def test_loader_keeps_leading_zeros_in_participant_ids(tmp_path):
    tsv = _write_tsv(tmp_path, [
        {"scan_name": "a", "participant_id": "007", "qc_label": "poor", "axi_path": _nii(tmp_path, "a")},
    ])
    assert load_synthetic_rows(tsv, train_participants=["007"]).shape[0] == 1


def test_loader_missing_file_is_an_error(tmp_path):
    with pytest.raises(FileNotFoundError, match="synthetic_label_file"):
        load_synthetic_rows(tmp_path / "nope.tsv")


def test_loader_rejects_old_format(tmp_path):
    tsv = _write_tsv(tmp_path, [{"participant_id": "1", "session_id": "", "qc_label": "Poor", "study": "k"}])
    with pytest.raises(ValueError, match="missing column"):
        load_synthetic_rows(tsv)


def test_loader_rejects_duplicate_scan_names(tmp_path):
    p = _nii(tmp_path, "a")
    tsv = _write_tsv(tmp_path, [
        {"scan_name": "x", "participant_id": "1", "qc_label": "Poor", "axi_path": p},
        {"scan_name": "x", "participant_id": "2", "qc_label": "Poor", "axi_path": p},
    ])
    with pytest.raises(ValueError, match="Duplicate"):
        load_synthetic_rows(tsv)


def test_loader_drops_missing_files_and_unknown_labels(tmp_path, caplog):
    good = _nii(tmp_path, "ok")
    tsv = _write_tsv(tmp_path, [
        {"scan_name": "ok", "participant_id": "1", "qc_label": "Poor", "axi_path": good},
        {"scan_name": "gone", "participant_id": "1", "qc_label": "Poor", "axi_path": str(tmp_path / "gone.nii.gz")},
        {"scan_name": "odd", "participant_id": "1", "qc_label": "Excellent", "axi_path": good},
    ])
    with caplog.at_level(logging.WARNING):
        rows = load_synthetic_rows(tsv)
    assert rows["scan_name"].tolist() == ["ok"]
    assert "missing" in caplog.text and "unrecognised" in caplog.text


def test_loader_accepts_scan_path_alias(tmp_path):
    tsv = _write_tsv(tmp_path, [
        {"scan_name": "a", "participant_id": "1", "qc_label": "Poor", "scan_path": _nii(tmp_path, "a")},
    ])
    assert "axi_path" in load_synthetic_rows(tsv).columns


# ── training integration ─────────────────────────────────────────────────────

def test_synthetic_rows_work_with_both_dataset_classes(dataset_dir, tmp_path):
    """Append synthetic rows to a real training split exactly as train_cnn/train_resnet3d do."""
    root, xlsx = dataset_dir
    out = tmp_path / "synth"
    _load_script().main(_cfg(dataset_dir, out))

    train, _, _ = SwoopDataset(root, [xlsx]).split(val_frac=0.2, test_frac=0.2, seed=0)
    n_real = len(train)
    synth = load_synthetic_rows(out / "synthetic_labels.tsv", train_participants=train.df["participant_id"].unique())
    assert len(synth) > 0
    combined = pd.concat([train.df, synth], ignore_index=True)

    # Model C
    vds = VolumeDataset(combined, target_shape=(8, 8, 4), cache_dir=tmp_path / "vc")
    item = vds[len(combined) - 1]                                    # a synthetic row
    assert item["volume"].shape == (1, 8, 8, 4) and int(item["label"]) == 2

    # Model B: synthetic rows borrow their source scan's real coronal/sagittal files
    synth_b = attach_native_orientations(synth, train.df)
    train.df = pd.concat([train.df, synth_b], ignore_index=True)
    sds = SliceBagDataset(train, img_size=32, cache_dir=tmp_path / "sc")
    last = len(train.df) - 1
    bag = sds[last]
    assert bag["axial"].shape[0] == 10 and int(bag["label"]) == 2     # 10 axial slices
    assert bag["coronal"].shape[0] > 0 and bag["sagittal"].shape[0] > 0
    assert bag["ori_labels"].tolist() == [2, 0, 0]                    # axial Poor, others Good
    assert len(train) == n_real + len(synth)
    assert set(train.labels) >= {2}


def test_attach_native_orientations_borrows_source_planes_and_labels(tmp_path):
    real = pd.DataFrame([
        {"scan_name": "191_1_3M", "label": 0, "label_cor": -1, "label_sag": -1,
         "cor_path": "/r/cor.nii.gz", "sag_path": "/r/sag.nii.gz"},
    ])
    synth = pd.DataFrame([
        {"scan_name": "synth_0", "label": 2, "source_scan": "191_1_3M", "axi_path": "/s/a.nii.gz"},
        {"scan_name": "synth_1", "label": 2, "source_scan": "not_in_train", "axi_path": "/s/b.nii.gz"},
    ])
    out = attach_native_orientations(synth, real)
    assert out["scan_name"].tolist() == ["synth_0"]                  # unknown source dropped
    row = out.iloc[0]
    assert row["cor_path"] == "/r/cor.nii.gz" and row["sag_path"] == "/r/sag.nii.gz"
    assert (row["label_axi"], row["label_cor"], row["label_sag"]) == (2, 0, 0)


def test_attach_native_orientations_needs_a_source(tmp_path):
    synth = pd.DataFrame([{"scan_name": "s", "label": 2, "axi_path": "/s/a.nii.gz"}])
    with pytest.raises(ValueError, match="source_scan"):
        attach_native_orientations(synth, pd.DataFrame())


def test_attach_native_orientations_keeps_explicit_native_columns():
    synth = pd.DataFrame([{"scan_name": "s", "label": 2, "axi_path": "a", "cor_path": "c", "sag_path": "g"}])
    out = attach_native_orientations(synth, pd.DataFrame())
    assert out.iloc[0]["cor_path"] == "c" and out.iloc[0]["label_axi"] == 2
    assert out.iloc[0]["label_cor"] == -1
