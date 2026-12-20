"""
Config loading shared by all training scripts.

* ``--config a.yaml b.yaml``  — several YAML files, deep-merged left to right,
  so a small overlay (e.g. ``configs/local.yaml``) can sit on top of a model config.
* ``--set key.sub=value``     — one-off command-line overrides (repeatable).
  Values are parsed as YAML, so ``--set data.max_scans=40``,
  ``--set data.dataset_filter=[khula]`` and ``--set model.pretrained=false`` work.
* ``${NAME}`` / ``${NAME:-default}`` in any string value is filled from the environment, so a tracked
  config can say ``${HYPERFIND_WORKDIR:-.}/runs/x`` and land on /scratch on the cluster and under the repo
  elsewhere.  A name that is not set and has no default is an error.
* ``output.subdir``           — if set, ``run_dir`` and cache dirs are redirected
  into a sibling sub-directory so local/subset runs never overwrite full runs.
"""

from __future__ import annotations

import argparse
import copy
import logging
import os
import re
from pathlib import Path
from typing import Any, Iterable

import yaml

logger = logging.getLogger(__name__)


def deep_merge(base: dict, override: dict) -> dict:
    """Return ``base`` updated with ``override``; nested dicts are merged, not replaced."""
    out = copy.deepcopy(base)
    for key, val in override.items():
        if isinstance(val, dict) and isinstance(out.get(key), dict):
            out[key] = deep_merge(out[key], val)
        else:
            out[key] = copy.deepcopy(val)
    return out


def _set_by_path(cfg: dict, dotted: str, value: Any) -> bool:
    """Set ``cfg['a']['b'] = value`` for ``dotted='a.b'``.  Returns False if the key was new."""
    keys = dotted.split(".")
    node = cfg
    existed = True
    for k in keys[:-1]:
        if not isinstance(node.get(k), dict):
            node[k] = {}
            existed = False
        node = node[k]
    existed = existed and keys[-1] in node
    node[keys[-1]] = value
    return existed


def apply_overrides(cfg: dict, overrides: Iterable[str] | None) -> dict:
    for item in overrides or []:
        if "=" not in item:
            raise ValueError(f"Override must look like key=value, got {item!r}")
        key, raw = item.split("=", 1)
        key = key.strip()
        if not key:
            raise ValueError(f"Override has an empty key: {item!r}")
        if not _set_by_path(cfg, key, yaml.safe_load(raw)):
            logger.warning("Override '%s' was not in the config; it was added (typo?).", key)
    return cfg


_ENV_REF = re.compile(r"\$\{([A-Za-z_][A-Za-z0-9_]*)(?::-([^}]*))?\}")


def expand_env(value: Any, env: dict | None = None) -> Any:
    """Fill ``${NAME}`` and ``${NAME:-default}`` in every string of a config value from the environment."""
    env = os.environ if env is None else env
    if isinstance(value, str):
        def fill(m):
            name, default = m.group(1), m.group(2)
            if env.get(name):                       # unset and empty both fall back to the default
                return env[name]
            if default is not None:
                return default
            raise ValueError(f"Config uses ${{{name}}} but the environment variable {name} is not set")
        return _ENV_REF.sub(fill, value)
    if isinstance(value, list):
        return [expand_env(v, env) for v in value]
    if isinstance(value, dict):
        return {k: expand_env(v, env) for k, v in value.items()}
    return value


def apply_output_subdir(cfg: dict) -> dict:
    """Redirect output/cache paths into ``<parent>/<subdir>/<name>`` when ``output.subdir`` is set."""
    out = cfg.get("output") or {}
    sub = out.get("subdir")
    if not sub:
        return cfg

    if out.get("run_dir"):
        old = Path(out["run_dir"])
        new = old.parent / sub / old.name
        out["run_dir"] = str(new)
        if out.get("cache_dir"):
            cache = Path(out["cache_dir"])
            try:                                   # cache lives inside run_dir: move with it
                out["cache_dir"] = str(new / cache.relative_to(old))
            except ValueError:
                out["cache_dir"] = str(cache.parent / sub / cache.name)

    if out.get("synthetic_dir"):                   # synthetic scan generation writes here
        synth = Path(out["synthetic_dir"])
        out["synthetic_dir"] = str(synth.parent / sub / synth.name)

    data = cfg.get("data") or {}
    if data.get("cache_dir"):                      # Model C keeps its cache under data:
        cache = Path(data["cache_dir"])
        data["cache_dir"] = str(cache.parent / sub / cache.name)
    return cfg


def load_config(paths: str | Path | Iterable[str | Path], overrides: Iterable[str] | None = None) -> dict:
    """Load and merge one or more YAML files, then apply overrides and the output sub-directory."""
    if isinstance(paths, (str, Path)):
        paths = [paths]
    cfg: dict = {}
    for p in paths:
        with open(p) as f:
            cfg = deep_merge(cfg, yaml.safe_load(f) or {})
    apply_overrides(cfg, overrides)
    cfg = expand_env(cfg)
    apply_output_subdir(cfg)
    return cfg


def add_config_args(parser: argparse.ArgumentParser) -> None:
    """Add the standard ``--config`` / ``--set`` arguments to a training script's parser."""
    parser.add_argument(
        "--config", required=True, nargs="+", metavar="YAML",
        help="one or more YAML configs, merged left to right "
             "(e.g. configs/cnn.yaml configs/local.yaml)",
    )
    parser.add_argument(
        "--set", action="append", default=[], dest="overrides", metavar="KEY=VALUE",
        help="override a config value, e.g. --set data.max_scans=40 (repeatable)",
    )


def save_resolved_config(cfg: dict, run_dir, name: str = "config_resolved.yaml") -> Path | None:
    """Write the config a run actually used (after merging files and ``--set`` overrides) into its directory.

    This is what reproduces a run: the seeds, every overridden value and the data paths.  A config that cannot
    be written (not plain YAML types) is logged and skipped, so it never stops a long run.
    """
    path = Path(run_dir) / name
    try:
        path.write_text(yaml.safe_dump(cfg, sort_keys=False, default_flow_style=False))
    except (yaml.YAMLError, OSError) as e:
        logger.warning("Could not save the resolved config to %s: %s", path, e)
        return None
    return path
