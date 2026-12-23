"""Experiment grids: spec checks, the generated sbatch script, and the ranked results table."""

import json
import shlex
import subprocess
from pathlib import Path

import pytest
import yaml

from hyperfind import grid
from hyperfind.grid import SpecError

REPO = Path(__file__).resolve().parents[1]
SHIPPED = sorted((REPO / "experiments").glob("*.yaml"))


def _spec_file(tmp_path, **over):
    raw = {"name": "g", "model": "cnn", "selection_metric": "val.protocol_metrics.macro_auc",
           "report_metrics": ["val.protocol_metrics.auc_poor"], "seeds": [1, 2],
           "variants": {"baseline": {}, "low": {"training.lr": 3.0e-5}, "nofuse": {"loss.main_weight": 0}}}
    raw.update(over)
    raw = {k: v for k, v in raw.items() if v is not None}
    f = tmp_path / "spec.yaml"
    f.write_text(yaml.safe_dump(raw))
    return f


def _load(tmp_path, **over):
    return grid.load_spec(_spec_file(tmp_path, **over), REPO)


# ── the shipped specs ─────────────────────────────────────────────────────────

def test_there_is_a_spec_for_each_model():
    assert {grid.load_spec(f, REPO).model for f in SHIPPED} == set(grid.SLURM_SCRIPTS)


@pytest.mark.parametrize("path", SHIPPED, ids=lambda p: p.name)
def test_shipped_specs_match_their_base_config(path):
    spec = grid.load_spec(path, REPO)              # raises if a key is not in the model's config
    assert grid.BASELINE in spec.variants
    assert spec.selection_metric.startswith("val.")
    runs = grid.expand(spec)
    assert len({r.name for r in runs}) == len(runs)


# ── checking a spec ───────────────────────────────────────────────────────────

def test_unknown_override_key_is_an_error(tmp_path):
    with pytest.raises(SpecError, match="typo"):
        _load(tmp_path, variants={"x": {"training.learning_rate": 1e-5}})


@pytest.mark.parametrize("key", ["seed", "split_seed", "output.run_dir"])
def test_reserved_keys_cannot_be_overridden(tmp_path, key):
    with pytest.raises(SpecError, match="launcher controls"):
        _load(tmp_path, variants={"x": {key: 1}})


def test_test_metrics_cannot_be_the_selection_metric(tmp_path):
    with pytest.raises(SpecError, match="validation metric"):
        _load(tmp_path, selection_metric="test.protocol_metrics.macro_auc")
    with pytest.raises(SpecError, match="validation metric"):
        _load(tmp_path, report_metrics=["test.protocol_metrics.auc_poor"])


@pytest.mark.parametrize("over, msg", [
    ({"model": "svm"}, "model must be"),
    ({"seeds": []}, "seeds"),
    ({"seeds": [1, 1]}, "duplicates"),
    ({"seeds": [1.5]}, "seeds"),
    ({"name": "has space"}, "name"),
    ({"variants": {"a b": {}}}, "variant name"),
    ({"variants": {}}, "variants"),
    ({"surprise": 1}, "unknown key"),
])
def test_malformed_specs_are_rejected(tmp_path, over, msg):
    with pytest.raises(SpecError, match=msg):
        _load(tmp_path, **over)


def test_missing_required_key(tmp_path):
    f = tmp_path / "s.yaml"
    f.write_text(yaml.safe_dump({"name": "g", "model": "cnn"}))
    with pytest.raises(SpecError, match="missing required key"):
        grid.load_spec(f, REPO)


# ── expanding and writing the commands ────────────────────────────────────────

def test_expand_is_variants_times_seeds_in_spec_order(tmp_path):
    spec = _load(tmp_path)
    assert [r.name for r in grid.expand(spec)] == ["baseline_s1", "baseline_s2", "low_s1", "low_s2",
                                                  "nofuse_s1", "nofuse_s2"]
    assert [r.name for r in grid.expand(spec, seeds=[7], variants=["low"])] == ["low_s7"]
    with pytest.raises(SpecError, match="not in"):
        grid.expand(spec, variants=["nope"])


@pytest.mark.parametrize("value", [3.0e-5, 0, True, False, None, "text with spaces", [1, 2], "a: b", 1e-4])
def test_yaml_scalar_round_trips_through_set(value):
    assert yaml.safe_load(grid.yaml_scalar(value)) == value


def test_sbatch_command_sets_seed_and_run_dir_and_keeps_split_seed_out(tmp_path):
    spec = _load(tmp_path)
    run = grid.expand(spec, seeds=[5], variants=["low"])[0]
    cmd = grid.sbatch_command(spec, run, "/scratch/u/runs", ["--account=x"])
    assert cmd[:4] == ["sbatch", "--parsable", "--account=x", "--mail-type=FAIL"]
    assert "--job-name=g_low_s5" in cmd
    i = cmd.index("scripts/slurm_train.sh")
    assert cmd[i + 1] == "cnn"                              # slurm_train.sh takes the model first
    sets = [cmd[j + 1] for j, a in enumerate(cmd) if a == "--set"]
    assert sets == ["training.lr=3.0e-05", "seed=5", "output.run_dir=/scratch/u/runs/g/low_s5"]
    assert not any(s.startswith("split_seed") for s in sets)


def test_launch_deletes_checkpoints_unless_asked_to_keep_them(tmp_path):
    spec = _load(tmp_path)
    run = grid.expand(spec, seeds=[5], variants=["low"])[0]
    assert "output.keep_checkpoint=false" in grid.set_flags(spec, run, "/r", keep_checkpoints=False)
    assert not any(a.startswith("output.keep_checkpoint") for a in grid.set_flags(spec, run, "/r"))
    text = grid.render_script(spec, grid.expand(spec), "/r", keep_checkpoints=False)
    assert text.count("output.keep_checkpoint=false") == 6


def test_cli_launch_discards_by_default_and_keeps_with_the_flag(tmp_path, capsys):
    base = ["launch", str(_spec_file(tmp_path)), "--runs-root", str(tmp_path / "runs"), "--repo-root", str(REPO)]
    grid.main(base)
    assert "output.keep_checkpoint=false" in capsys.readouterr().out
    grid.main(base + ["--keep-checkpoints"])
    assert "keep_checkpoint" not in capsys.readouterr().out


def test_rf_uses_its_own_script_without_a_model_argument(tmp_path):
    spec = _load(tmp_path, model="rf", variants={"shared": {"model.mode": "shared"}})
    cmd = grid.sbatch_command(spec, grid.expand(spec)[0], "/r")
    assert "scripts/slurm_rf.sh" in cmd and "rf" not in cmd[cmd.index("scripts/slurm_rf.sh") + 1:][:1]


def test_mail_type_is_left_alone_when_given(tmp_path):
    spec = _load(tmp_path)
    cmd = grid.sbatch_command(spec, grid.expand(spec)[0], "/r", ["--mail-type=ALL"])
    assert cmd.count("--mail-type=ALL") == 1 and "--mail-type=FAIL" not in cmd


def test_rendered_script_is_valid_bash_with_one_submission_per_run(tmp_path):
    spec = _load(tmp_path)
    text = grid.render_script(spec, grid.expand(spec), "/scratch/my runs", ["--account=x"], commit="abc")
    assert text.count("jid=$(sbatch") == 6
    assert spec.sha256 in text and "commit:  abc" in text
    f = tmp_path / "submit.sh"
    f.write_text(text)
    assert subprocess.run(["bash", "-n", str(f)]).returncode == 0
    # every command line parses back into the arguments we meant, even with a space in the path
    for line in text.splitlines():
        if line.startswith("jid=$("):
            args = shlex.split(line[len("jid=$("):-1])
            assert args[0] == "sbatch"
            assert any(a.startswith("output.run_dir=/scratch/my runs/g/") for a in args)


def test_script_refuses_to_run_outside_the_repo_and_skips_finished_runs(tmp_path):
    spec = _load(tmp_path)
    runs_root = tmp_path / "runs"
    (runs_root / "g" / "baseline_s1").mkdir(parents=True)
    (runs_root / "g" / "baseline_s1" / "results.json").write_text("{}")
    text = grid.render_script(spec, grid.expand(spec, seeds=[1], variants=["baseline", "low"]), runs_root,
                              skip_existing=True)
    f = tmp_path / "submit.sh"
    f.write_text(text)
    bad = subprocess.run(["bash", str(f)], cwd=tmp_path, capture_output=True, text=True)
    assert bad.returncode != 0 and "repository root" in bad.stderr

    # in a fake repo with a stub sbatch, the finished run is skipped and the other is recorded
    fake = tmp_path / "repo"
    (fake / "scripts").mkdir(parents=True)
    (fake / "scripts" / "slurm_train.sh").write_text("")
    (fake / "bin").mkdir()
    stub = fake / "bin" / "sbatch"
    stub.write_text("#!/bin/bash\necho 4242\n")
    stub.chmod(0o755)
    out = subprocess.run(["bash", str(f)], cwd=fake, capture_output=True, text=True,
                         env={"PATH": f"{fake / 'bin'}:/usr/bin:/bin"})
    assert out.returncode == 0, out.stderr
    assert "skip baseline_s1" in out.stdout and "low_s1 -> job 4242" in out.stdout
    manifest = (runs_root / "g" / "manifest.tsv").read_text().splitlines()
    assert manifest[0].split("\t") == ["run", "job_id", "spec_sha256", "commit"]
    assert [m.split("\t")[:2] for m in manifest[1:]] == [["low_s1", "4242"]]
    assert list((runs_root / "g").glob("submit_*.sh"))      # the submission is kept with the runs
    # the spec itself is written beside the runs, byte for byte (shell characters are not expanded)
    copy = runs_root / "g" / f"spec_{spec.sha256[:8]}.yaml"
    assert copy.read_bytes() == spec.path.read_bytes()
    assert grid.load_spec(copy, REPO).sha256 == spec.sha256


def test_spec_with_shell_characters_and_no_final_newline_is_copied_exactly(tmp_path):
    f = _spec_file(tmp_path, description="costs $5 and `date` and $(whoami) \\ 'quoted'")
    f.write_text(f.read_text().rstrip("\n"))
    spec = grid.load_spec(f, REPO)
    text = grid.render_script(spec, grid.expand(spec, seeds=[1], variants=["baseline"]), tmp_path / "runs")
    script = tmp_path / "submit.sh"
    script.write_text(text)
    fake = tmp_path / "repo"
    (fake / "scripts").mkdir(parents=True)
    (fake / "scripts" / "slurm_train.sh").write_text("")
    (fake / "bin").mkdir()
    stub = fake / "bin" / "sbatch"
    stub.write_text("#!/bin/bash\necho 1\n")
    stub.chmod(0o755)
    out = subprocess.run(["bash", str(script)], cwd=fake, capture_output=True, text=True,
                         env={"PATH": f"{fake / 'bin'}:/usr/bin:/bin"})
    assert out.returncode == 0, out.stderr
    copy = next((tmp_path / "runs" / "g").glob("spec_*.yaml"))
    assert yaml.safe_load(copy.read_text()) == yaml.safe_load(f.read_text())
    assert "$(whoami)" in copy.read_text()


def test_spec_containing_the_heredoc_terminator_is_refused(tmp_path):
    spec = _load(tmp_path, description="HYPERFIND_SPEC_END")
    with pytest.raises(SpecError, match="HYPERFIND_SPEC_END"):
        grid.render_script(spec, grid.expand(spec), tmp_path)


def test_command_line_prints_the_script(tmp_path, capsys):
    f = _spec_file(tmp_path)
    assert grid.main(["launch", str(f), "--runs-root", "/r", "--repo-root", str(REPO),
                      "--variants", "low", "--", "--account=x"]) == 0
    out = capsys.readouterr().out
    assert out.count("jid=$(sbatch") == 2 and "--account=x" in out


def test_arguments_after_double_dash_go_to_sbatch_wherever_the_options_are(tmp_path, capsys):
    f = _spec_file(tmp_path)
    # an option after the positional spec, then `--` with several arguments (fails in argparse < 3.12 if
    # the `--` is left to argparse)
    assert grid.main(["launch", str(f), "--variants", "low", "--runs-root", "/r", "--repo-root", str(REPO),
                      "--", "--account=x", "--partition=y"]) == 0
    out = capsys.readouterr().out
    assert "--account=x --partition=y" in out
    with pytest.raises(SystemExit):
        grid.main(["collect", str(f), "--runs-root", "/r", "--repo-root", str(REPO), "--", "--account=x"])


# ── collecting results ────────────────────────────────────────────────────────

def _write_result(root, spec, run_name, macro_auc, auc_poor=0.5, test_auc=0.99):
    d = Path(root) / spec.name / run_name
    d.mkdir(parents=True)
    (d / "results.json").write_text(json.dumps({
        "val": {"protocol_metrics": {"macro_auc": macro_auc, "auc_poor": auc_poor}},
        "test": {"protocol_metrics": {"macro_auc": test_auc, "auc_poor": test_auc}}}))


def test_collect_ranks_variants_on_the_selection_metric_and_hides_test(tmp_path):
    spec = _load(tmp_path)
    runs = tmp_path / "runs"
    for name, auc in [("baseline_s1", 0.70), ("baseline_s2", 0.72), ("low_s1", 0.80), ("low_s2", 0.78),
                      ("nofuse_s1", 0.60)]:
        _write_result(runs, spec, name, auc)
    summaries, metrics = grid.collect(spec, runs)
    assert [s.variant for s in summaries] == ["low", "baseline", "nofuse"]
    assert not any(m.startswith("test.") for m in metrics)
    low = summaries[0]
    assert low.mean(spec.selection_metric) == pytest.approx(0.79)
    assert low.sd(spec.selection_metric) == pytest.approx(0.0141421, abs=1e-6)
    assert (low.n_done, low.n_total) == (2, 2)
    assert (summaries[2].n_done, summaries[2].n_total) == (1, 2)         # nofuse_s2 is missing
    assert summaries[2].sd(spec.selection_metric) is None


def test_collect_shows_test_only_when_asked(tmp_path):
    spec = _load(tmp_path)
    _write_result(tmp_path / "runs", spec, "baseline_s1", 0.7, test_auc=0.61)
    summaries, metrics = grid.collect(spec, tmp_path / "runs", variants=["baseline"], include_test=True)
    assert "test.protocol_metrics.macro_auc" in metrics
    assert summaries[0].mean("test.protocol_metrics.macro_auc") == pytest.approx(0.61)


def test_table_flags_differences_inside_the_baseline_seed_noise(tmp_path):
    spec = _load(tmp_path, seeds=[1, 2, 3])
    runs = tmp_path / "runs"
    for s, auc in [(1, 0.70), (2, 0.74), (3, 0.72)]:                  # baseline sd = 0.02
        _write_result(runs, spec, f"baseline_s{s}", auc)
    for s, auc in [(1, 0.73), (2, 0.74), (3, 0.75)]:                  # +0.02 vs baseline mean 0.72
        _write_result(runs, spec, f"low_s{s}", auc)
    for s in (1, 2, 3):
        _write_result(runs, spec, f"nofuse_s{s}", 0.60)
    summaries, metrics = grid.collect(spec, runs)
    rows, notes = grid.render_table(spec, summaries, metrics)
    by_variant = {r[0]: r for r in rows[1:]}
    assert "within baseline seed noise" in by_variant["low"][-1]
    assert "within" not in by_variant["nofuse"][-1] and by_variant["nofuse"][-1].startswith("-0.120")
    assert by_variant["baseline"][-1] == "-"
    assert not any("at least 3" in n for n in notes)
    assert "variant" in grid.format_table(rows).splitlines()[0]


def test_table_warns_when_baseline_has_too_few_seeds(tmp_path):
    spec = _load(tmp_path)
    _write_result(tmp_path / "runs", spec, "baseline_s1", 0.7)
    summaries, metrics = grid.collect(spec, tmp_path / "runs")
    _, notes = grid.render_table(spec, summaries, metrics)
    assert any("at least 3" in n for n in notes)


def test_collect_command_line_writes_a_tsv(tmp_path, capsys):
    f = _spec_file(tmp_path)
    spec = grid.load_spec(f, REPO)
    _write_result(tmp_path / "runs", spec, "baseline_s1", 0.7)
    out = tmp_path / "table.tsv"
    assert grid.main(["collect", str(f), "--runs-root", str(tmp_path / "runs"), "--repo-root", str(REPO),
                      "--out", str(out)]) == 0
    assert "baseline" in capsys.readouterr().out
    assert out.read_text().splitlines()[0].split("\t")[:2] == ["variant", "runs"]


# ── ${NAME} placeholders in override values ───────────────────────────────────

def _synthetic_spec(tmp_path):
    return _load(tmp_path, variants={"baseline": {},
                                     "syn": {"data.synthetic_label_file": "${SYNTHETIC_LABELS}",
                                             "data.synthetic_max_scans": 100}})


def test_expand_variables_fills_strings_lists_and_mappings():
    v = {"A": "/x", "B": "2"}
    assert grid.expand_variables("${A}/f_${B}.tsv", v) == "/x/f_2.tsv"
    assert grid.expand_variables(["${A}", 1, {"k": "${B}"}], v) == ["/x", 1, {"k": "2"}]
    assert grid.expand_variables(3.5, v) == 3.5 and grid.expand_variables("plain", None) == "plain"
    with pytest.raises(SpecError, match=r"\$\{C\}.*--var C="):
        grid.expand_variables("${C}", v)


def test_a_variable_is_only_needed_by_runs_that_use_it(tmp_path):
    spec = _synthetic_spec(tmp_path)
    base, syn = grid.expand(spec, seeds=[1])
    assert "--set" in grid.set_flags(spec, base, "/r")                       # no variable involved
    with pytest.raises(SpecError, match="SYNTHETIC_LABELS"):
        grid.set_flags(spec, syn, "/r")
    sets = grid.set_flags(spec, syn, "/r", {"SYNTHETIC_LABELS": "/scratch/u/syn.tsv"})
    assert "data.synthetic_label_file=/scratch/u/syn.tsv" in sets
    assert "data.synthetic_max_scans=100" in sets


def test_launch_takes_variables_and_records_them(tmp_path, capsys):
    f = _spec_file(tmp_path, variants={"syn": {"data.synthetic_label_file": "${SYNTHETIC_LABELS}"}})
    base = ["launch", str(f), "--runs-root", "/r", "--repo-root", str(REPO)]
    with pytest.raises(SystemExit):                                          # undefined variable
        grid.main(base)
    assert "SYNTHETIC_LABELS" in capsys.readouterr().err
    with pytest.raises(SystemExit):                                          # malformed --var
        grid.main(base + ["--var", "no_equals_sign"])
    assert grid.main(base + ["--var", "SYNTHETIC_LABELS=/s/a=b.tsv"]) == 0
    out = capsys.readouterr().out
    assert "# var:     SYNTHETIC_LABELS=/s/a=b.tsv" in out
    assert "data.synthetic_label_file=/s/a=b.tsv" in out


def test_shipped_cnn_grid_has_synthetic_variants_that_need_the_variable():
    spec = grid.load_spec(REPO / "experiments" / "cnn_grid.yaml", REPO)
    syn = [v for v in spec.variants if v.startswith("synthetic_")]
    assert syn == ["synthetic_100", "synthetic_300"]
    run = grid.expand(spec, seeds=[1], variants=["synthetic_300"])[0]
    assert "data.synthetic_max_scans=300" in grid.set_flags(spec, run, "/r", {"SYNTHETIC_LABELS": "/s.tsv"})


def test_shipped_resnet_grid_has_synthetic_variants_that_differ_from_lr_lower_only_in_the_data():
    spec = grid.load_spec(REPO / "experiments" / "resnet3d_grid.yaml", REPO)
    syn = [v for v in spec.variants if "synthetic" in v and "_fov_" not in v and "_motion_" not in v]
    assert syn == ["lr_lower_synthetic_100", "lr_lower_synthetic_300", "lr_lower_synthetic_600"]
    base = spec.variants["lr_lower"]
    for v in syn:
        extra = {k: val for k, val in spec.variants[v].items() if base.get(k) != val}
        assert set(extra) == {"data.synthetic_label_file", "data.synthetic_max_scans"}
    run = grid.expand(spec, seeds=[1], variants=["lr_lower_synthetic_300"])[0]
    sets = grid.set_flags(spec, run, "/r", {"SYNTHETIC_LABELS": "/s.tsv"})
    assert "data.synthetic_max_scans=300" in sets and "training.lr=3.0e-05" in sets


def test_shipped_grids_have_augmentation_variants_that_differ_only_in_the_augmentation():
    cnn = grid.load_spec(REPO / "experiments" / "cnn_grid.yaml", REPO)
    assert {k: v for k, v in cnn.variants["augment_basic"].items()} == {"data.augmentation": "basic"}
    assert cnn.variants["augment_intensity"] == {"data.augmentation": "intensity"}

    res = grid.load_spec(REPO / "experiments" / "resnet3d_grid.yaml", REPO)
    base = res.variants["lr_lower"]
    for v, level in (("lr_lower_no_augmentation", "none"), ("lr_lower_intensity_augmentation", "intensity")):
        extra = {k: val for k, val in res.variants[v].items() if base.get(k) != val}
        assert extra == {"data.augmentation": level}


def test_shipped_configs_default_to_the_behaviour_before_augmentation_was_an_option():
    import yaml
    assert yaml.safe_load((REPO / "configs" / "cnn.yaml").read_text())["data"]["augmentation"] == "none"
    assert yaml.safe_load((REPO / "configs" / "resnet3d.yaml").read_text())["data"]["augmentation"] == "basic"


def test_shipped_resnet_grid_has_single_kind_synthetic_variants_that_differ_only_in_the_kind():
    spec = grid.load_spec(REPO / "experiments" / "resnet3d_grid.yaml", REPO)
    ref = spec.variants["lr_lower_synthetic_300"]
    for v, kind in (("lr_lower_synthetic_fov_300", ["fov"]), ("lr_lower_synthetic_motion_300", ["motion"])):
        extra = {k: val for k, val in spec.variants[v].items() if ref.get(k) != val}
        assert extra == {"data.synthetic_kinds": kind}
    run = grid.expand(spec, seeds=[1], variants=["lr_lower_synthetic_fov_300"])[0]
    assert "data.synthetic_kinds=[fov]" in grid.set_flags(spec, run, "/r", {"SYNTHETIC_LABELS": "/s.tsv"})
