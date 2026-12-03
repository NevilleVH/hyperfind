"""Device selection shared by the GPU training scripts."""

from __future__ import annotations

import torch


def resolve_device(requested: str | None = "auto") -> torch.device:
    """
    Resolve a ``device`` config value to a torch.device.

    ``auto`` (default) uses CUDA when available, otherwise CPU.  Apple's MPS
    backend is deliberately **not** chosen automatically: some 3D operations
    used by Model C are unsupported or slow there, so it is opt-in
    (``device: mps``).  Asking explicitly for an unavailable device raises
    instead of silently falling back, so a typo can't turn into a slow CPU run.
    """
    req = (requested or "auto").strip().lower()
    if req == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if req == "cpu":
        return torch.device("cpu")
    if req == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("device: cuda requested but CUDA is not available")
        return torch.device("cuda")
    if req == "mps":
        mps = getattr(torch.backends, "mps", None)
        if mps is None or not mps.is_available():
            raise RuntimeError("device: mps requested but MPS is not available")
        return torch.device("mps")
    raise ValueError(f"Unknown device '{requested}'. Use auto, cpu, cuda or mps.")
