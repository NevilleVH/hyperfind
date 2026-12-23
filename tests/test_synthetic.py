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
from hyperfind.data.synthetic import load_synthetic_rows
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
    assert len(df) == 8 * 3 * 2                               # 8 Good scans x 3 orientations x n_synthetic
    assert df["scan_name"].is_unique
    assert set(df["qc_label"]) == {"Poor"}
    for c in ("axi_path", "cor_path", "sag_path"):
        assert df[c].map(lambda p: Path(p).is_file()).all()
    # sources are Good scans only
    assert set(df["participant_id"]) == {"100001", "100002", "100003", "100004"}
    assert set(df["source_scan"]).issubset({f"191_{p}_{t}" for p in ("100001", "100002", "100003", "100004") for t in ("3M", "6M")})
    assert set(df["corrupted_orientation"]) == {"axi", "cor", "sag"}

    rows = load_synthetic_rows(tsv)
    assert len(rows) == 48 and set(rows["label"]) == {2}


def test_exactly_one_plane_is_corrupted_and_labelled(dataset_dir, tmp_path):
    """The planes are separate acquisitions: one corrupted file, two real ones."""
    out = tmp_path / "synth"
    _load_script().main(_cfg(dataset_dir, out))
    rows = load_synthetic_rows(out / "synthetic_labels.tsv")
    for _, r in rows.iterrows():
        ori = r["corrupted_orientation"]
        for o in ("axi", "cor", "sag"):
            is_synth = "synth-poor" in Path(r[f"{o}_path"]).name
            assert is_synth == (o == ori)
            assert r[f"label_{o}"] == (2 if o == ori else 0)
        src = r["source_scan"]
        assert all(src in r[f"{o}_path"] for o in ("axi", "cor", "sag") if o != ori)   # real files of the source
        assert f"-{ori}_" in Path(r[f"{ori}_path"]).name


def test_orientations_setting_limits_corrupted_planes(dataset_dir, tmp_path):
    out = tmp_path / "synth"
    cfg = _cfg(dataset_dir, out)
    cfg["corruption"]["orientations"] = ["cor"]
    _load_script().main(cfg)
    df = pd.read_csv(out / "synthetic_labels.tsv", sep="\t", dtype=str)
    assert set(df["corrupted_orientation"]) == {"cor"} and len(df) == 8 * 2


def test_generation_accepts_a_severity_range_from_the_config(dataset_dir, tmp_path):
    out = tmp_path / "out"
    cfg = _cfg(dataset_dir, out)
    cfg["corruption"]["corruption_fraction"] = [0.1, 0.5]        # a YAML list, as in configs/synthetic.yaml
    cfg["corruption"]["centre_fraction"] = [0.0, 0.04]
    _load_script().main(cfg)
    assert len(pd.read_csv(out / "synthetic_labels.tsv", sep="\t")) == 48


def test_unknown_corruption_setting_is_rejected(dataset_dir, tmp_path):
    cfg = _cfg(dataset_dir, tmp_path / "synth")
    cfg["corruption"]["max_shift_voxels"] = 4          # the old name
    with pytest.raises(ValueError, match="max_shift_voxels"):
        _load_script().main(cfg)


def test_each_source_scan_gets_a_different_corruption(dataset_dir, tmp_path):
    """Regression: a shared seed gave every scan identical corruption parameters."""
    out = tmp_path / "synth"
    _load_script().main(_cfg(dataset_dir, out))
    df = pd.read_csv(out / "synthetic_labels.tsv", sep="\t", dtype=str)
    first = df[(df["corrupted_orientation"] == "axi") & df["scan_name"].str.endswith("_001")]
    vols = [nib.load(p).get_fdata() for p in first["axi_path"]]
    assert len(vols) == 8
    # the 8 sources are voxel-identical, so any difference comes from the corruption
    assert all(not np.allclose(vols[0], v) for v in vols[1:])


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

    # Model C: synthetic rows are ordinary rows; the corrupted plane carries the Poor label
    combined_c = pd.concat([train.df, synth], ignore_index=True)
    vds = VolumeDataset(combined_c, target_shape=(8, 8, 4), cache_dir=tmp_path / "vc")
    for i in range(n_real, len(combined_c)):
        item = vds[i]
        ori = combined_c.loc[i, "corrupted_orientation"]
        assert item["volume"].shape == (3, 1, 8, 8, 4) and int(item["label"]) == 2
        assert item["plane_labels"].tolist() == [2 if o == ori else 0 for o in ("axi", "cor", "sag")]

    # Model B: synthetic rows are ordinary rows, no special handling
    train.df = pd.concat([train.df, synth], ignore_index=True)
    sds = SliceBagDataset(train, img_size=32, cache_dir=tmp_path / "sc")
    for i in range(n_real, len(train.df)):
        bag = sds[i]
        ori = train.df.loc[i, "corrupted_orientation"]
        expected = [2 if o == ori else 0 for o in ("axi", "cor", "sag")]
        assert bag["ori_labels"].tolist() == expected and int(bag["label"]) == 2
        assert all(bag[k].shape[0] > 0 for k in ("axial", "coronal", "sagittal"))
    assert len(train) == n_real + len(synth)
    assert set(train.labels) >= {2}


def test_cache_is_shared_between_a_synthetic_row_and_its_source(dataset_dir, tmp_path):
    root, xlsx = dataset_dir
    out = tmp_path / "synth"
    _load_script().main(_cfg(dataset_dir, out))
    ds = SwoopDataset(root, [xlsx])
    synth = load_synthetic_rows(out / "synthetic_labels.tsv")
    row = synth[synth["corrupted_orientation"] == "axi"].iloc[0]
    src_idx = int(ds.df.index[ds.df["scan_name"] == row["source_scan"]][0])
    ds.df = pd.concat([ds.df, pd.DataFrame([row])], ignore_index=True)
    cache = tmp_path / "sc"
    sds = SliceBagDataset(ds, img_size=16, cache_dir=cache)
    sds[src_idx]
    n_after_source = len(list(cache.iterdir()))                     # 3 planes
    sds[len(ds.df) - 1]                                             # synthetic: only the axial file is new
    assert n_after_source == 3 and len(list(cache.iterdir())) == 4


def _many_rows(tmp_path, n, participants=("100001", "100002", "100003")):
    return _write_tsv(tmp_path, [
        {"scan_name": f"s{i}", "participant_id": participants[i % len(participants)], "qc_label": "Poor",
         "axi_path": _nii(tmp_path, f"v{i}")} for i in range(n)])


def test_max_scans_keeps_a_seeded_subset_of_the_rows_that_pass_the_leakage_filter(tmp_path):
    tsv = _many_rows(tmp_path, 12)
    train = ["100001", "100002"]                                   # 8 of the 12 rows
    a = load_synthetic_rows(tsv, train_participants=train, max_scans=5, seed=3)
    b = load_synthetic_rows(tsv, train_participants=train, max_scans=5, seed=3)
    c = load_synthetic_rows(tsv, train_participants=train, max_scans=5, seed=4)
    assert len(a) == 5 and a["scan_name"].tolist() == b["scan_name"].tolist()
    assert set(a["participant_id"]) <= set(train)                  # never from a validation/test child
    assert a["scan_name"].is_unique
    assert a["scan_name"].tolist() != c["scan_name"].tolist()      # another seed, another draw


def test_max_scans_larger_than_available_keeps_everything_and_none_means_all(tmp_path):
    tsv = _many_rows(tmp_path, 4)
    assert len(load_synthetic_rows(tsv, max_scans=10)) == 4
    assert len(load_synthetic_rows(tsv, max_scans=None)) == 4
    assert len(load_synthetic_rows(tsv, max_scans=0)) == 0


def test_negative_max_scans_is_an_error(tmp_path):
    with pytest.raises(ValueError, match="max_scans"):
        load_synthetic_rows(_many_rows(tmp_path, 2), max_scans=-1)


# ── per-plane copies and the FOV artefact ────────────────────────────────────

def test_orientations_mapping_sets_copies_per_plane(dataset_dir, tmp_path):
    out = tmp_path / "synth"
    cfg = _cfg(dataset_dir, out)
    cfg["corruption"]["orientations"] = {"axi": 0, "cor": 3, "sag": 1}
    _load_script().main(cfg)
    df = pd.read_csv(out / "synthetic_labels.tsv", sep="\t", dtype=str)
    assert df["corrupted_orientation"].value_counts().to_dict() == {"cor": 8 * 3, "sag": 8}
    assert set(df["corruption_kind"]) == {"motion"}


@pytest.mark.parametrize("bad", [{"foot": 1}, {"cor": -1}, ["top"]])
def test_invalid_orientations_are_rejected(dataset_dir, tmp_path, bad):
    cfg = _cfg(dataset_dir, tmp_path / "synth")
    cfg["corruption"]["orientations"] = bad
    with pytest.raises(ValueError, match="orientations"):
        _load_script().main(cfg)


def test_fov_is_off_by_default_and_on_with_a_mapping(dataset_dir, tmp_path):
    out = tmp_path / "synth"
    _load_script().main(_cfg(dataset_dir, out / "a"))
    assert set(pd.read_csv(out / "a" / "synthetic_labels.tsv", sep="\t")["corruption_kind"]) == {"motion"}

    cfg = _cfg(dataset_dir, out / "b", fov={"orientations": {"cor": 2}})
    cfg["corruption"]["orientations"] = {"axi": 1}
    _load_script().main(cfg)
    df = pd.read_csv(out / "b" / "synthetic_labels.tsv", sep="\t", dtype=str)
    assert df.groupby(["corruption_kind", "corrupted_orientation"]).size().to_dict() == {
        ("fov", "cor"): 8 * 2, ("motion", "axi"): 8}
    assert df["scan_name"].is_unique
    fov = df[df["corruption_kind"] == "fov"]
    assert fov["fov_axis"].isin(["LR", "AP", "SI"]).all() and fov["fov_cut_fraction"].astype(float).between(0, 1).all()
    assert fov["scan_name"].str.contains("synth-poor-fov-cor_").all()
    rows = load_synthetic_rows(out / "b" / "synthetic_labels.tsv")             # the trainers' loader accepts them
    assert len(rows) == 24 and set(rows["label"]) == {2}


def test_fov_alone_with_empty_mapping_uses_defaults(dataset_dir, tmp_path):
    out = tmp_path / "synth"
    cfg = _cfg(dataset_dir, out, fov={})
    cfg["corruption"]["orientations"] = []
    _load_script().main(cfg)
    df = pd.read_csv(out / "synthetic_labels.tsv", sep="\t")
    assert set(df["corruption_kind"]) == {"fov"} and len(df) == 8 * 3


def test_unknown_fov_setting_is_rejected(dataset_dir, tmp_path):
    with pytest.raises(ValueError, match="Unknown fov"):
        _load_script().main(_cfg(dataset_dir, tmp_path / "synth", fov={"cut": 0.1}))


# ── synthetic kinds (motion / fov) ────────────────────────────────────────────

def _kind_rows(tmp_path, kinds=None):
    """Six rows over three participants; kinds alternate motion/fov unless None (an older TSV, no column)."""
    rows = []
    for i in range(6):
        row = {"scan_name": f"s{i}", "participant_id": ("100001", "100002", "100003")[i % 3],
               "qc_label": "Poor", "axi_path": _nii(tmp_path, f"k{i}")}
        if kinds is not None:
            row["corruption_kind"] = kinds[i % len(kinds)]
        rows.append(row)
    return _write_tsv(tmp_path, rows)


def test_kinds_filter_keeps_only_those_corruptions(tmp_path):
    tsv = _kind_rows(tmp_path, ["motion", "fov"])
    fov = load_synthetic_rows(tsv, kinds=["fov"])
    assert fov["scan_name"].tolist() == ["s1", "s3", "s5"] and set(fov["corruption_kind"]) == {"fov"}
    assert len(load_synthetic_rows(tsv, kinds=["motion", "fov"])) == 6 == len(load_synthetic_rows(tsv))
    assert len(load_synthetic_rows(tsv, kinds="motion")) == 3             # a bare string is accepted


def test_kinds_filter_applies_after_the_leakage_filter_and_before_the_cap(tmp_path):
    tsv = _kind_rows(tmp_path, ["motion", "fov"])
    out = load_synthetic_rows(tsv, train_participants=["100001", "100002"], kinds=["fov"], max_scans=1, seed=0)
    assert len(out) == 1 and out["corruption_kind"].iloc[0] == "fov" and out["participant_id"].iloc[0] in {"100001", "100002"}
    # 4 rows left after the leakage filter, 2 of them fov: asking for 5 keeps both
    assert len(load_synthetic_rows(tsv, train_participants=["100001", "100002"], kinds=["fov"], max_scans=5)) == 2


def test_tsv_without_a_kind_column_is_all_motion(tmp_path):
    tsv = _kind_rows(tmp_path, None)
    assert len(load_synthetic_rows(tsv, kinds=["motion"])) == 6
    with pytest.raises(ValueError, match="leaves no synthetic scans"):
        load_synthetic_rows(tsv, kinds=["fov"])


def test_a_kind_with_no_rows_is_an_error_not_an_empty_set(tmp_path):
    tsv = _kind_rows(tmp_path, ["motion"])
    with pytest.raises(ValueError, match="fov.*leaves no synthetic scans"):
        load_synthetic_rows(tsv, kinds=["fov"])


@pytest.mark.parametrize("bad", [["noise"], [], ["fov", "banding"]])
def test_unknown_or_empty_kinds_are_rejected(tmp_path, bad):
    with pytest.raises(ValueError, match="kinds"):
        load_synthetic_rows(_kind_rows(tmp_path, ["motion", "fov"]), kinds=bad)


def test_kinds_filter_is_seeded_like_the_cap(tmp_path):
    tsv = _kind_rows(tmp_path, ["fov"])
    a = load_synthetic_rows(tsv, kinds=["fov"], max_scans=3, seed=1)["scan_name"].tolist()
    assert a == load_synthetic_rows(tsv, kinds=["fov"], max_scans=3, seed=1)["scan_name"].tolist()
