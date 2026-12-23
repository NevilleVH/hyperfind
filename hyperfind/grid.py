"""
Experiment grids: a committed spec, a generated Slurm submission script, and a results table.

A spec (``experiments/*.yaml``) is the written record of a grid: the model, the metric runs are ranked
on, the seeds, and the variants, each a set of ``--set`` style overrides applied to the model's base
config.  Commit it before the runs start; the git history then dates the plan.

    python -m hyperfind.grid launch  experiments/cnn_grid.yaml --runs-root /scratch/<user>/runs > submit.sh
    bash submit.sh                                 # on the cluster, from the repository root
    python -m hyperfind.grid collect experiments/cnn_grid.yaml --runs-root /scratch/<user>/runs

``launch`` only prints one ``sbatch`` line per variant x seed (``--submit`` runs them), so it needs
nothing but Python and PyYAML and can be run on a laptop.  ``collect`` reads each run's ``results.json``
and ranks the variants on the spec's validation metric.  Test metrics are left out unless
``--include-test`` is given, so the test split stays sealed while configs are being chosen.

An override value may contain ``${NAME}``, filled from ``launch --var NAME=VALUE`` (for example the path of a
file that exists only on the cluster).  A name left undefined is an error, and the values used are written into
the generated script.

Run directories are ``<runs-root>/<spec name>/<variant>_s<seed>``.  The launcher sets only ``seed`` and
``output.run_dir``; cache directories come from the base config, so runs share them.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import math
import os
import re
import shlex
import statistics
import subprocess
import sys
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping, Sequence

import yaml

logger = logging.getLogger(__name__)

# model -> (Slurm script, takes the model name as its first argument)
SLURM_SCRIPTS = {
    "rf": ("scripts/slurm_rf.sh", False),
    "cnn": ("scripts/slurm_train.sh", True),
    "resnet3d": ("scripts/slurm_train.sh", True),
}
# Set by the launcher for every run, so a variant may not override them.  ``split_seed`` in particular
# must stay fixed, or runs would no longer be scored on the same val and test scans.
RESERVED_KEYS = ("seed", "split_seed", "output.run_dir", "data.n_folds", "data.fold")
_NAME = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_-]*$")
_TOP_KEYS = {"name", "description", "model", "config", "selection_metric", "report_metrics", "seeds",
             "variants"}
BASELINE = "baseline"


class SpecError(ValueError):
    """The spec file is malformed or disagrees with the model's base config."""


@dataclass(frozen=True)
class Run:
    variant: str
    seed: int
    overrides: Mapping[str, Any]
    fold: int | None = None          # fold of a k-fold run (``launch --n-folds``), None for an ordinary run
    n_folds: int | None = None

    @property
    def name(self) -> str:
        return f"{self.variant}_s{self.seed}" if self.fold is None else f"{self.variant}_f{self.fold}_s{self.seed}"


@dataclass(frozen=True)
class Spec:
    name: str
    model: str
    selection_metric: str
    seeds: tuple
    variants: Mapping[str, Mapping[str, Any]]
    report_metrics: tuple = ()
    description: str = ""
    config: str = ""
    path: Path = field(default=Path("."), compare=False)
    sha256: str = field(default="", compare=False)
    text: str = field(default="", compare=False)


# ── reading and checking a spec ────────────────────────────────────────────────

def _has_path(node: Any, dotted: str) -> bool:
    for key in dotted.split("."):
        if not isinstance(node, dict) or key not in node:
            return False
        node = node[key]
    return True


def _get_path(node: Any, dotted: str) -> Any:
    for key in dotted.split("."):
        if not isinstance(node, dict) or key not in node:
            return None
        node = node[key]
    return node


def load_spec(path, repo_root=".") -> Spec:
    path = Path(path)
    raw_bytes = path.read_bytes()
    raw = yaml.safe_load(raw_bytes)
    if not isinstance(raw, dict):
        raise SpecError(f"{path}: expected a mapping at the top level")
    unknown = set(raw) - _TOP_KEYS
    if unknown:
        raise SpecError(f"{path}: unknown key(s) {sorted(unknown)}; allowed: {sorted(_TOP_KEYS)}")
    for key in ("name", "model", "selection_metric", "seeds", "variants"):
        if key not in raw:
            raise SpecError(f"{path}: missing required key {key!r}")

    name = str(raw["name"])
    if not _NAME.match(name):
        raise SpecError(f"{path}: name {name!r} must be letters, digits, '_' or '-'")
    model = raw["model"]
    if model not in SLURM_SCRIPTS:
        raise SpecError(f"{path}: model must be one of {sorted(SLURM_SCRIPTS)}, got {model!r}")

    seeds = raw["seeds"]
    if (not isinstance(seeds, list) or not seeds or not all(isinstance(s, int) and not isinstance(s, bool)
                                                              for s in seeds)):
        raise SpecError(f"{path}: seeds must be a non-empty list of integers")
    if len(set(seeds)) != len(seeds):
        raise SpecError(f"{path}: seeds contains duplicates")

    metrics = [raw["selection_metric"], *(raw.get("report_metrics") or [])]
    for m in metrics:
        if not isinstance(m, str) or not m.startswith("val."):
            raise SpecError(f"{path}: metric {m!r} must be a validation metric ('val.<...>'); "
                            "test metrics are only shown by `collect --include-test`")

    config = raw.get("config") or f"configs/{model}.yaml"
    config_path = Path(repo_root) / config
    if not config_path.is_file():
        raise SpecError(f"{path}: base config {config_path} not found (run from the repository root, "
                        "or pass --repo-root)")
    base = yaml.safe_load(config_path.read_text())

    variants_raw = raw["variants"]
    if not isinstance(variants_raw, dict) or not variants_raw:
        raise SpecError(f"{path}: variants must be a non-empty mapping")
    variants: dict = {}
    for vname, overrides in variants_raw.items():
        vname = str(vname)
        if not _NAME.match(vname):
            raise SpecError(f"{path}: variant name {vname!r} must be letters, digits, '_' or '-'")
        overrides = dict(overrides or {})
        for key in overrides:
            if not isinstance(key, str):
                raise SpecError(f"{path}: variant {vname!r}: override keys must be strings, got {key!r}")
            if key in RESERVED_KEYS:
                raise SpecError(f"{path}: variant {vname!r} sets {key!r}, which the launcher controls "
                                f"({', '.join(RESERVED_KEYS)})")
            if not _has_path(base, key):
                raise SpecError(f"{path}: variant {vname!r}: {key!r} is not in {config} (typo?)")
        variants[vname] = overrides

    return Spec(name=name, model=model, selection_metric=raw["selection_metric"], seeds=tuple(seeds),
                variants=variants, report_metrics=tuple(raw.get("report_metrics") or ()),
                description=str(raw.get("description") or ""), config=config, path=path,
                sha256=hashlib.sha256(raw_bytes).hexdigest(), text=raw_bytes.decode("utf-8"))


def expand(spec: Spec, seeds: Sequence[int] | None = None, variants: Sequence[str] | None = None,
           n_folds: int | None = None, folds: Sequence[int] | None = None) -> list:
    """
    Every variant x seed, in spec order; ``seeds`` / ``variants`` narrow it down.  With ``n_folds`` each is
    also run once per fold (all of them, or just ``folds``): ``<variant>_f<fold>_s<seed>``.
    """
    if n_folds is None and folds is not None:
        raise SpecError("--folds needs --n-folds")
    if n_folds is not None:
        if n_folds < 2:
            raise SpecError("--n-folds must be at least 2")
        chosen_folds = list(range(n_folds)) if folds is None else list(folds)
        bad = [f for f in chosen_folds if not 0 <= f < n_folds]
        if bad or len(set(chosen_folds)) != len(chosen_folds):
            raise SpecError(f"--folds must be distinct integers in [0, {n_folds - 1}], got {chosen_folds}")
    else:
        chosen_folds = [None]
    chosen = list(spec.variants) if variants is None else list(variants)
    missing = [v for v in chosen if v not in spec.variants]
    if missing:
        raise SpecError(f"variant(s) {missing} not in {spec.path} (have {list(spec.variants)})")
    return [Run(v, int(s), spec.variants[v], f, n_folds) for v in chosen
            for f in chosen_folds for s in (spec.seeds if seeds is None else seeds)]


# ── submission script ──────────────────────────────────────────────────────────

def yaml_scalar(value: Any) -> str:
    """``value`` as the text ``--set key=<text>`` parses back to the same value (YAML)."""
    text = yaml.safe_dump(value, default_flow_style=True, width=10 ** 6).strip()
    return text[:-4] if text.endswith("\n...") else text


def run_dir(runs_root, spec: Spec, run: Run) -> Path:
    return Path(runs_root) / spec.name / run.name


_VAR = re.compile(r"\$\{([A-Za-z_][A-Za-z0-9_]*)\}")


def expand_variables(value: Any, variables: Mapping[str, str] | None) -> Any:
    """Replace ``${NAME}`` in a string (or in the strings inside a list or mapping) with ``variables[NAME]``."""
    if isinstance(value, str):
        def fill(m):
            if variables is None or m.group(1) not in variables:
                raise SpecError(f"${{{m.group(1)}}} is used in the spec but not defined; "
                                f"pass --var {m.group(1)}=<value>")
            return str(variables[m.group(1)])
        return _VAR.sub(fill, value)
    if isinstance(value, list):
        return [expand_variables(v, variables) for v in value]
    if isinstance(value, dict):
        return {k: expand_variables(v, variables) for k, v in value.items()}
    return value


def set_flags(spec: Spec, run: Run, runs_root, variables: Mapping[str, str] | None = None,
              keep_checkpoints: bool = True) -> list:
    """
    The ``--set`` arguments for one run: its variant's overrides, then the seed and run directory.
    With ``keep_checkpoints`` false the run also deletes its ``best_model.pt`` when it has finished
    (a variant can still set ``output.keep_checkpoint`` itself).
    """
    items = {**({} if keep_checkpoints else {"output.keep_checkpoint": False}),
             **expand_variables(dict(run.overrides), variables), "seed": run.seed,
             **({} if run.fold is None else {"data.n_folds": run.n_folds, "data.fold": run.fold}),
             "output.run_dir": str(run_dir(runs_root, spec, run))}
    return [arg for k, v in items.items() for arg in ("--set", f"{k}={yaml_scalar(v)}")]


def sbatch_command(spec: Spec, run: Run, runs_root, sbatch_args: Sequence[str] = (),
                   variables: Mapping[str, str] | None = None, keep_checkpoints: bool = True) -> list:
    script, takes_model = SLURM_SCRIPTS[spec.model]
    extra = list(sbatch_args)
    if not any(a.startswith("--mail-type") for a in extra):
        extra.append("--mail-type=FAIL")           # one mail per failure, not three per run
    return ["sbatch", "--parsable", *extra, f"--job-name={spec.name}_{run.name}", script,
            *([spec.model] if takes_model else []), *set_flags(spec, run, runs_root, variables, keep_checkpoints)]


def _git(repo_root, *args) -> str | None:
    try:
        out = subprocess.run(["git", *args], cwd=repo_root, capture_output=True, text=True, timeout=20)
    except (OSError, subprocess.SubprocessError):
        return None
    return out.stdout.strip() if out.returncode == 0 else None


def provenance(repo_root=".") -> str:
    commit = _git(repo_root, "rev-parse", "HEAD")
    if commit is None:
        return "unknown (not a git checkout)"
    dirty = _git(repo_root, "status", "--porcelain", "--untracked-files=no")
    return commit + (" (uncommitted changes)" if dirty else "")


_HEREDOC_END = "HYPERFIND_SPEC_END"


def _spec_copy(spec: Spec, exp_dir) -> list:
    """Shell lines that write the spec itself next to the runs, so the script needs no copy of the repo."""
    if _HEREDOC_END in spec.text:
        raise SpecError(f"{spec.path} contains the line {_HEREDOC_END!r}")
    dest = shlex.quote(str(Path(exp_dir) / f"spec_{spec.sha256[:8]}.yaml"))
    body = spec.text if spec.text.endswith("\n") else spec.text + "\n"
    return [f"[ -f {dest} ] || cat > {dest} <<'{_HEREDOC_END}'", body + _HEREDOC_END]


def render_script(spec: Spec, runs: Sequence[Run], runs_root, sbatch_args: Sequence[str] = (),
                  skip_existing: bool = False, commit: str = "unknown",
                  variables: Mapping[str, str] | None = None, keep_checkpoints: bool = True) -> str:
    q = shlex.quote
    exp_dir = Path(runs_root) / spec.name
    slurm_script = SLURM_SCRIPTS[spec.model][0]
    lines = [
        "#!/bin/bash",
        "# Generated by `python -m hyperfind.grid launch`; change the spec and regenerate, do not edit.",
        f"# spec:    {spec.path} (sha256 {spec.sha256})",
        f"# commit:  {commit}",
        f"# runs:    {len(runs)} -> {exp_dir}",
        *(f"# var:     {k}={v}" for k, v in (variables or {}).items()),
        "# Run with `bash <this file>` from the repository root.",
        "set -euo pipefail",
        f'[ -f {q(slurm_script)} ] || {{ echo "Run this from the repository root." >&2; exit 1; }}',
        f"mkdir -p logs {q(str(exp_dir))}",
        f'cp -- "$0" {q(str(exp_dir))}/"submit_$(date +%Y%m%d_%H%M%S).sh"   # keep a copy with the runs',
        *_spec_copy(spec, exp_dir),
        f"MANIFEST={q(str(exp_dir / 'manifest.tsv'))}",
        "[ -f \"$MANIFEST\" ] || printf 'run\\tjob_id\\tspec_sha256\\tcommit\\n' > \"$MANIFEST\"",
        "",
    ]
    for run in runs:
        cmd = shlex.join(sbatch_command(spec, run, runs_root, sbatch_args, variables, keep_checkpoints))
        record = (f"""printf '%s\\t%s\\t%s\\t%s\\n' {q(run.name)} "$jid" {q(spec.sha256)} {q(commit)} """
                  f'>> "$MANIFEST"')
        body = [f"jid=$({cmd})", record, f'echo "{run.name} -> job $jid"']
        lines.append(f"# {run.name}")
        if skip_existing:
            done = q(str(run_dir(runs_root, spec, run) / "results.json"))
            lines += [f"if [ -f {done} ]; then", f'  echo "skip {run.name} (results.json exists)"', "else",
                      *("  " + b for b in body), "fi"]
        else:
            lines += body
        lines.append("")
    return "\n".join(lines)


# ── results table ──────────────────────────────────────────────────────────────

def read_metric(results: Mapping, dotted: str) -> float | None:
    value = _get_path(results, dotted)
    return float(value) if isinstance(value, (int, float)) and not isinstance(value, bool) else None


@dataclass
class VariantSummary:
    variant: str
    n_done: int
    n_total: int
    values: dict                    # metric -> per-seed values (finished runs only)

    def mean(self, metric: str) -> float | None:
        v = [x for x in self.values.get(metric, []) if x is not None and not math.isnan(x)]
        return statistics.fmean(v) if v else None

    def sd(self, metric: str) -> float | None:
        v = [x for x in self.values.get(metric, []) if x is not None and not math.isnan(x)]
        return statistics.stdev(v) if len(v) > 1 else None


def collect(spec: Spec, runs_root, seeds=None, variants=None, include_test: bool = False) -> tuple:
    """Per-variant summaries, ranked on the selection metric, and the metrics reported."""
    metrics = [spec.selection_metric, *(m for m in spec.report_metrics if m != spec.selection_metric)]
    if include_test:
        metrics += ["test." + m[len("val."):] for m in metrics]
    summaries = []
    runs = expand(spec, seeds, variants)
    for vname in dict.fromkeys(r.variant for r in runs):
        mine = [r for r in runs if r.variant == vname]
        values = {m: [] for m in metrics}
        done = 0
        for r in mine:
            f = run_dir(runs_root, spec, r) / "results.json"
            if not f.is_file():
                continue
            results = json.loads(f.read_text())
            done += 1
            for m in metrics:
                values[m].append(read_metric(results, m))
        summaries.append(VariantSummary(vname, done, len(mine), values))
    key = spec.selection_metric
    summaries.sort(key=lambda s: (s.mean(key) is None, -(s.mean(key) or 0.0)))
    return summaries, metrics


def _fmt(mean: float | None, sd: float | None) -> str:
    if mean is None:
        return "-"
    return f"{mean:.3f}" + (f" ±{sd:.3f}" if sd is not None else "")


def render_table(spec: Spec, summaries: Sequence[VariantSummary], metrics: Sequence[str]) -> tuple:
    """(rows of cells, notes) for printing; the first row is the header."""
    key = spec.selection_metric
    base = next((s for s in summaries if s.variant == BASELINE), None)
    base_mean = base.mean(key) if base else None
    noise = base.sd(key) if base else None
    header = ["variant", "runs", *(("test:" if m.startswith("test.") else "") + m.split(".")[-1]
                                   for m in metrics)]
    if base_mean is not None:
        header.append("vs baseline")
    rows = [header]
    for s in summaries:
        row = [s.variant, f"{s.n_done}/{s.n_total}", *(_fmt(s.mean(m), s.sd(m)) for m in metrics)]
        if base_mean is not None:
            m = s.mean(key)
            if s.variant == BASELINE or m is None:
                row.append("-")
            else:
                diff = m - base_mean
                tag = "" if noise is None else (" (within baseline seed noise)" if abs(diff) <= noise else "")
                row.append(f"{diff:+.3f}{tag}")
        rows.append(row)
    notes = [f"ranked on {key} (mean ± sd over seeds)"]
    if base is None:
        notes.append(f"no variant named {BASELINE!r}: no comparison with a baseline")
    elif base.n_done < 3:
        notes.append(f"baseline has {base.n_done} finished seed(s); run at least 3 to see the seed noise "
                     "that a difference has to beat")
    return rows, notes


def format_table(rows: Sequence[Sequence[str]]) -> str:
    widths = [max(len(r[i]) for r in rows) for i in range(len(rows[0]))]
    return "\n".join("  ".join(c.ljust(w) for c, w in zip(r, widths)).rstrip() for r in rows)


# ── command line ───────────────────────────────────────────────────────────────

def _default_runs_root() -> str | None:
    workdir = os.environ.get("HYPERFIND_WORKDIR")
    return str(Path(workdir) / "runs") if workdir else None


def _common(ap: argparse.ArgumentParser) -> None:
    ap.add_argument("spec", help="experiment spec, e.g. experiments/cnn_grid.yaml")
    ap.add_argument("--runs-root", default=_default_runs_root(),
                    help="directory holding the runs (default: $HYPERFIND_WORKDIR/runs)")
    ap.add_argument("--seeds", type=int, nargs="+", help="override the spec's seeds")
    ap.add_argument("--variants", nargs="+", help="only these variants")
    ap.add_argument("--n-folds", type=int, help="k-fold cross-validation: run every variant x seed once per fold "
                    "(<variant>_f<fold>_s<seed>); read the results with `python -m hyperfind.evaluation.kfold`")
    ap.add_argument("--folds", type=int, nargs="+", help="with --n-folds: only these folds (default all)")
    ap.add_argument("--repo-root", default=".", help="repository root, for the base configs (default: .)")


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m hyperfind.grid", description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="command", required=True)

    pl = sub.add_parser("launch", help="print (or run) the sbatch commands for a spec")
    _common(pl)
    pl.epilog = "extra sbatch arguments go after a `--`, e.g.  launch SPEC --runs-root R -- --account=biomed --partition=ada"
    pl.add_argument("--skip-existing", action="store_true", help="skip runs that already have a results.json")
    pl.add_argument("--var", action="append", default=[], metavar="NAME=VALUE",
                    help="value for ${NAME} in the spec's overrides (repeatable)")
    pl.add_argument("--keep-checkpoints", action="store_true",
                    help="keep each run's best_model.pt (default: delete it once the run's results and predictions are written)")
    pl.add_argument("--out", help="write the script here instead of stdout")
    pl.add_argument("--submit", action="store_true", help="run the script now (needs sbatch on this machine)")

    pc = sub.add_parser("collect", help="rank a spec's variants on its validation metric")
    _common(pc)
    pc.add_argument("--include-test", action="store_true",
                    help="also show test metrics; only for the final, already chosen configs")
    pc.add_argument("--out", help="also write the table as TSV here")

    # Everything after the first `--` is passed to sbatch.  Split it off here: argparse before Python 3.12
    # rejects a `--` that follows options when a trailing positional list is declared.
    argv = list(sys.argv[1:] if argv is None else argv)
    sbatch_args: list = []
    if "--" in argv:
        i = argv.index("--")
        argv, sbatch_args = argv[:i], argv[i + 1:]
    args = ap.parse_args(argv)
    if sbatch_args and args.command != "launch":
        ap.error("arguments after `--` are only for `launch`")
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    if not args.runs_root:
        ap.error("--runs-root is required (or set HYPERFIND_WORKDIR)")
    try:
        spec = load_spec(args.spec, args.repo_root)
        runs = expand(spec, args.seeds, args.variants, args.n_folds, args.folds)
    except SpecError as e:
        ap.error(str(e))

    if args.command == "launch":
        variables = {}
        for item in args.var:
            name, sep, value = item.partition("=")
            if not sep or not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", name):
                ap.error(f"--var expects NAME=VALUE, got {item!r}")
            variables[name] = value
        try:
            script = render_script(spec, runs, args.runs_root, sbatch_args, args.skip_existing,
                                   provenance(args.repo_root), variables, args.keep_checkpoints)
        except SpecError as e:
            ap.error(str(e))
        if args.submit:
            with tempfile.NamedTemporaryFile("w", suffix=".sh", delete=False) as fh:
                fh.write(script)
            try:
                return subprocess.run(["bash", fh.name], cwd=args.repo_root).returncode
            finally:
                os.unlink(fh.name)
        if args.out:
            Path(args.out).write_text(script)
            logger.info("Wrote %d sbatch commands to %s", len(runs), args.out)
        else:
            sys.stdout.write(script)
        return 0

    if args.n_folds:
        ap.error("collect does not read k-fold runs; use `python -m hyperfind.evaluation.kfold`")
    summaries, metrics = collect(spec, args.runs_root, args.seeds, args.variants, args.include_test)
    rows, notes = render_table(spec, summaries, metrics)
    print(format_table(rows))
    for n in notes:
        print(f"note: {n}")
    if args.include_test:
        print("note: test metrics shown; do not use them to choose a config")
    if args.out:
        Path(args.out).write_text("\n".join("\t".join(r) for r in rows) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
