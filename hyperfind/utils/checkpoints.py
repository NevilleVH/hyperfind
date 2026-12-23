"""Housekeeping for a finished run's checkpoint."""

import logging
from pathlib import Path

logger = logging.getLogger(__name__)


def finish_checkpoint(path, keep: bool = True) -> None:
    """
    Call after the run's results and predictions are written.  With ``keep`` false the
    best-model checkpoint is deleted: it is only needed to evaluate, and ~1 GB per run
    adds up quickly in a grid.  A missing file is not an error.
    """
    path = Path(path)
    if keep:
        logger.info("Best checkpoint kept: %s", path)
        return
    try:
        size = path.stat().st_size
        path.unlink()
        logger.info("Best checkpoint deleted to save disk (%.0f MB); set output.keep_checkpoint=true to keep it.",
                    size / 1e6)
    except FileNotFoundError:
        pass
