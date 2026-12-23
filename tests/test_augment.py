"""Online augmentation: valid levels, labels stay valid (no crop, no new artefacts), and seeded."""

import numpy as np
import pandas as pd
import pytest

torch = pytest.importorskip("torch")
nib = pytest.importorskip("nibabel")

from hyperfind.data import augment
from hyperfind.data.augment import augment_stack, augment_volume, resolve_level
from hyperfind.data.slice_dataset import SliceBagDataset, _fit_slices
from hyperfind.data.volume_dataset import VolumeDataset, make_volume_loader
from hyperfind.utils.seeding import set_seed


def _blob_stack(n=3, size=64):
    """A bright square (half the canvas) on a zero background, 0.2-0.9 gradient inside."""
    x = torch.zeros(n, 1, size, size)
    q = size // 4
    x[:, :, q:size - q, q:size - q] = torch.linspace(0.2, 0.9, size - 2 * q).view(1, 1, 1, -1)
    return x


def test_levels_and_aliases():
    assert resolve_level(None) == resolve_level(False) == resolve_level("none") == "none"
    assert resolve_level(True) == resolve_level("Basic") == "basic"
    assert resolve_level("intensity") == "intensity"
    with pytest.raises(ValueError, match="data.augmentation"):
        resolve_level("strong")


def test_none_changes_nothing():
    x = _blob_stack()
    assert torch.equal(augment_stack(x, "none"), x)
    arr = np.random.default_rng(0).random((8, 9, 4)).astype(np.float32)
    assert np.array_equal(augment_volume(arr, "none"), arr)


@pytest.mark.parametrize("level", ["basic", "intensity"])
def test_stack_keeps_shape_range_and_zero_background(level):
    set_seed(1)
    x = _blob_stack()
    for _ in range(20):
        y = augment_stack(x.clone(), level)
        assert y.shape == x.shape and y.min() >= 0 and y.max() <= 1 and torch.isfinite(y).all()
        assert y[:, :, :2, :2].abs().max() == 0            # corners stay background


def test_intensity_never_crops_the_head():
    """Rotation <= 5 degrees and shrink only: the bright region keeps (nearly) all of its area."""
    set_seed(2)
    x = _blob_stack(n=1, size=64)
    area = (x > 0.05).sum().item()
    for _ in range(50):
        y = augment_stack(x.clone(), "intensity")
        assert (y > 0.02).sum().item() >= 0.75 * area      # 0.9 shrink = 0.81 area, minus edge interpolation
        # nothing is pushed against the canvas border
        assert y[:, :, 0, :].max() == 0 and y[:, :, -1, :].max() == 0
        assert y[:, :, :, 0].max() == 0 and y[:, :, :, -1].max() == 0


def test_intensity_actually_changes_the_image():
    set_seed(3)
    x = _blob_stack()
    assert any(not torch.allclose(augment_stack(x.clone(), "intensity"), x, atol=1e-3) for _ in range(5))


def test_same_seed_same_augmentation_and_different_seed_differs():
    x = _blob_stack()
    arr = np.random.default_rng(0).random((8, 9, 4)).astype(np.float32)

    def draw(seed):
        set_seed(seed)
        return augment_stack(x.clone(), "intensity"), augment_volume(arr, "intensity")

    (a1, v1), (a2, v2), (b1, v3) = draw(5), draw(5), draw(6)
    assert torch.equal(a1, a2) and np.array_equal(v1, v2)
    assert not torch.equal(a1, b1) or not np.array_equal(v1, v3)


def test_volume_basic_matches_the_original_operations():
    """basic is the old Model C augmentation: a flip/rotation of the volume plus a small intensity shift."""
    set_seed(4)
    arr = np.random.default_rng(1).random((8, 8, 3)).astype(np.float32) * 0.8 + 0.1
    out = augment_volume(arr, "basic")
    assert out.shape == arr.shape and out.dtype == np.float32 and out.min() >= 0 and out.max() <= 1
    candidates = [np.rot90(f, k, axes=(0, 1)) for f in (arr, arr[:, ::-1], arr[::-1], arr[::-1, ::-1]) for k in range(4)]
    # the geometry is one of the 16 flip/rotation combinations and the rest is a constant shift of at most 5%
    assert any(np.ptp(out - c) < 1e-6 and abs(float((out - c).mean())) <= 0.05 + 1e-6 for c in candidates)


def test_volume_intensity_keeps_the_layout():
    set_seed(5)
    arr = np.zeros((16, 16, 5), np.float32)
    arr[4:12, 4:12, :] = 0.6
    out = augment_volume(arr, "intensity")
    assert out.shape == arr.shape and out.min() >= 0 and out.max() <= 1


# ── datasets ──────────────────────────────────────────────────────────────────

LAYOUT = {"axi": (12, 14, 6), "cor": (12, 6, 14), "sag": (6, 14, 12)}
AXIS = {"axi": 2, "cor": 1, "sag": 0}


def _volume_row(tmp_path, name="a", label=0):
    arr = np.random.default_rng(0).normal(50, 10, LAYOUT["axi"]).astype(np.float32)
    arr[3:9, 4:10, 2:4] += 100
    row = {"scan_name": name, "label": label}
    for plane in LAYOUT:
        p = tmp_path / f"{name}_{plane}.nii.gz"
        nib.save(nib.Nifti1Image(np.moveaxis(arr, 2, AXIS[plane]), np.eye(4)), str(p))
        row[f"{plane}_path"] = str(p)
    return row


@pytest.mark.parametrize("level", ["none", "basic", "intensity", True, False])
def test_volume_dataset_accepts_every_level(tmp_path, level):
    ds = VolumeDataset(pd.DataFrame([_volume_row(tmp_path)]), target_shape=(8, 8, 4), augment=level)
    v = ds[0]["volume"]
    assert v.shape == (3, 1, 8, 8, 4) and v.min() >= 0 and v.max() <= 1


def test_volume_dataset_rejects_unknown_level(tmp_path):
    with pytest.raises(ValueError, match="data.augmentation"):
        VolumeDataset(pd.DataFrame([_volume_row(tmp_path)]), target_shape=(8, 8, 4), augment="heavy")


def test_volume_dataset_augmentation_is_reproducible_with_the_seed(tmp_path):
    ds = VolumeDataset(pd.DataFrame([_volume_row(tmp_path)]), target_shape=(8, 8, 4), augment="intensity")
    set_seed(7)
    a = ds[0]["volume"]
    set_seed(7)
    b = ds[0]["volume"]
    assert torch.equal(a, b)


def test_training_loader_shuffles_even_without_augmentation(tmp_path):
    df = pd.DataFrame([_volume_row(tmp_path, f"s{i}") for i in range(2)])
    shuffled = make_volume_loader(df, target_shape=(8, 8, 4), augment="none", shuffle=True, num_workers=0)
    assert type(shuffled.sampler).__name__ == "RandomSampler"
    assert type(make_volume_loader(df, target_shape=(8, 8, 4), augment=False, num_workers=0).sampler).__name__ == "SequentialSampler"
    assert type(make_volume_loader(df, target_shape=(8, 8, 4), augment=True, num_workers=0).sampler).__name__ == "RandomSampler"


def test_fit_slices_augments_before_imagenet_normalisation():
    vol = np.zeros((2, 20, 20), np.float32)
    vol[:, 5:15, 5:15] = 0.5
    set_seed(8)
    plain = _fit_slices(vol, (1.0, 1.0), 32)
    set_seed(8)
    aug = _fit_slices(vol, (1.0, 1.0), 32, "intensity")
    assert aug.shape == plain.shape == (2, 3, 32, 32)
    assert not torch.allclose(aug, plain)
    # background is still exactly the normalised zero in every channel
    zero = torch.tensor([(0 - m) / s for m, s in zip([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])])
    assert torch.allclose(aug[:, :, 0, 0], zero.expand(2, 3), atol=1e-6)


def test_slice_bag_dataset_augments_only_when_asked(tmp_path):
    """Model B: the same scan differs between draws with augmentation, and is fixed without it."""
    from tests.test_native_orientation import ROWS, _make
    from hyperfind.data.swoop_dataset import SwoopDataset

    root, xl = _make(tmp_path, ROWS)
    swoop = SwoopDataset(root, [xl], dataset_filter=["khula"])
    plain = SliceBagDataset(swoop, img_size=16)
    aug = SliceBagDataset(swoop, img_size=16, augmentation="intensity")
    assert plain.augmentation == "none" and aug.augmentation == "intensity"
    assert torch.equal(plain[0]["axial"], plain[0]["axial"])
    set_seed(9)
    first = aug[0]["axial"]
    second = aug[0]["axial"]
    assert not torch.equal(first, second) and first.shape == plain[0]["axial"].shape
    set_seed(9)
    assert torch.equal(aug[0]["axial"], first)
