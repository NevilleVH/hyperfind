"""Deleting a finished run's checkpoint."""

from hyperfind.utils.checkpoints import finish_checkpoint


def test_checkpoint_is_kept_by_default(tmp_path):
    f = tmp_path / "best_model.pt"
    f.write_bytes(b"x")
    finish_checkpoint(f)
    assert f.exists()


def test_checkpoint_is_deleted_when_not_kept_and_a_missing_one_is_fine(tmp_path):
    f = tmp_path / "best_model.pt"
    f.write_bytes(b"x")
    finish_checkpoint(f, keep=False)
    assert not f.exists()
    finish_checkpoint(f, keep=False)                          # already gone: no error
