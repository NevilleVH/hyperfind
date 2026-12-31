# HYPERFIND

Automated quality control (QC) of low-field (64 mT) paediatric brain MRI acquired on the Hyperfine Swoop. HYPERFIND classifies each T2-weighted scan as **Good**, **Unsure** or **Poor**, matching the manual QC labels assigned by trained raters, so that large low-field datasets can be screened without reviewing every scan by eye.

Three models of increasing capacity are provided and trained on the same data and the same participant-level splits, so they can be compared directly:

| Model | Approach | Input |
|---|---|---|
| **A** — Random Forest | Hand-crafted image quality metrics (IQMs): SNR, CNR, sharpness, ghosting, entropy, intensity statistics (20 features) per plane | Axial, coronal and sagittal volumes (`model.mode`: `per_plane`, `shared`, `concat`) |
| **B** — Siamese MobileNetV2 + attention MIL | Shared ImageNet-pretrained backbone over every slice of each orientation's own acquisition; an attention layer per orientation pools slices into one embedding and shows which slices drove it; a fusion head gives the scan-level prediction, and optional per-orientation auxiliary heads are trained on `quality_AXI/COR/SAG_T2` | Native axial, coronal and sagittal slice bags |
| **C** — 3D ResNet-18 | 3D CNN with anisotropic convolutions for the thick-slice low-field geometry; optional MedicalNet pretraining. One trunk is shared by the three planes, each with its own head trained on `quality_AXI/COR/SAG_T2`; the overall prediction is the worst plane. `model.plane_embedding` (`none`, `channel`, `pooled`) tells the trunk which plane it sees | Native axial, coronal and sagittal volumes |

All models are trained with a composable loss (ordinal EMD + focal loss + inverse-frequency class weights) so that confusing Good with Poor is penalised more than confusing Good with Unsure.

## Data

HYPERFIND expects the data in the flat layout below:

```
<data_root>/
├── W1_LF/                      # Khula
│   ├── 191_11173897_3M/        # {study_id}_{participant_id}_{timepoint}
│   │   ├── *AXI*.nii.gz
│   │   ├── *SAG*.nii.gz
│   │   └── *COR*.nii.gz
│   └── ...
├── W2_LF/                      # SPACE
│   ├── 582_10001210_T2/
│   └── ...
└── labels/
    ├── Khula_QC_labels.xlsx
    └── SPACE_QC_labels.xlsx
```

- Orientations are found by matching `AXI`, `SAG` and `COR` in the NIfTI file names. Scans missing an orientation are skipped (logged).
- Timepoints are `<n>M` (months) for Khula and `T<n>` (visit) for SPACE.
- The label files are joined to scan folders on the `scan_name` column. The overall label is read from `QC_all_T2` (`passed` / `unsure` / `failed`). Per-orientation quality (`quality_AXI_T2`, …) and a free-text `artefact_type` column (e.g. `COR_T2: motion (unsure)`) are also present.

| Raw label | Class | Name |
|---|---|---|
| `passed` (also `good`) | 0 | Good |
| `unsure` (also `borderline`) | 1 | Unsure / Borderline |
| `failed` (also `poor`) | 2 | Poor |

**Splits are made at participant level**, stratified by label, so a child's scans from different timepoints always land in the same split (no timepoint leakage between train, validation and test).

**Age range.** `data.age_range_months` (`[3, 36]` in every config, the range the protocol covers; `null` keeps all ages) removes scans outside that range, which are the Khula 54-month visits. It is applied after the participants have been assigned, so the split and the folds are the ones the unfiltered data gives and no child moves between them; filtering first would redraw them. Synthetic scans made from a removed scan are left out too. Ages come from the scan name, with SPACE visits T1-T5 at 3, 6, 12, 18 and 24 months, and a scan with no known age is an error. Caches need no clearing: they are looked up by the name of a scan that is in the split, so files of removed scans are never read. To check the split on the real data, and against the predictions of runs made before the filter:

```bash
python -m hyperfind.data.check_age_filter --config configs/cnn.yaml configs/local.yaml --n-folds 5 \
    --previous-folds "$HYPERFIND_WORKDIR/runs_kfold/cnn_grid/backbone_mobilenet_v3_f{fold}_s1" \
    --previous-run "$HYPERFIND_WORKDIR/runs/cnn_grid/backbone_mobilenet_v3_s1"
```

It never opens a `predictions_test.csv`. Runs from before the filter used all ages, so give new runs their own `--runs-root`: `--skip-existing` would otherwise count the old runs as done.

## Installation

```bash
git clone https://github.com/NevilleVH/hyperfind.git
cd hyperfind
python -m venv venv && source venv/bin/activate
pip install -r requirements.txt
pip install -e .          # optional; tests and `python -m` also work from the repo root
```

Python 3.10 or newer. A CUDA GPU is strongly recommended for Models B and C (Model A runs on CPU).

## Configuration

Every run is driven by a YAML file in `configs/`. Set the paths in the `data:` section for your machine:

```yaml
data:
  data_root: /data
  label_files:
    - /data/labels/Khula_QC_labels.xlsx
    - /data/labels/SPACE_QC_labels.xlsx
  qc_col: QC_all_T2
  dataset_filter: [khula, space]     # restrict to one cohort, or remove to use both
```

## Training

Run all commands from the repository root.

```bash
# Model A — Random Forest on IQMs
python -m hyperfind.training.train_rf --config configs/rf.yaml

# Model B — Siamese MobileNetV2 + attention MIL
python -m hyperfind.training.train_cnn --config configs/cnn.yaml

# Model C — 3D ResNet-18
python -m hyperfind.training.train_resnet3d --config configs/resnet3d.yaml
```

Each run writes to its `run_dir` (e.g. `runs/rf_baseline/`): the best checkpoint, `results.json` (balanced accuracy, quadratic kappa, per-class F1, confusion matrix) and TensorBoard logs.

```bash
tensorboard --logdir runs/
```

Notes:

- Mixed precision (AMP) is on by default on CUDA; set `training.amp: false` in the config to debug NaN losses.
- Models are selected by validation balanced accuracy, with early stopping. Models B and C stop when the val score has not set a new best for `training.patience` epochs, and the best checkpoint is the one used for the predictions. `training.early_stop_metric` chooses the score (`balanced_accuracy`, the default; `macro_auc`, `auc_poor`, `quadratic_kappa`, `macro_sensitivity` or `loss`) and `training.min_delta` how much a new best must beat the old by; `results.json` records the rule, the best epoch and the number of epochs run under `early_stopping`.
- IQMs (Model A) and normalised volumes (Model B) are cached under `cache_dir`, so only the first run pays the extraction cost. Blank or non-finite scans are excluded from Model A and logged; a blank plane is masked rather than dropping the scan (except in `concat` mode).
- Model A computes IQMs on each native plane with the thin axis last. `per_plane` trains one forest per plane on `quality_{AXI,COR,SAG}_T2` and takes the worst plane as the overall prediction (matching how `QC_all_T2` is defined); `shared` trains one forest on stacked planes with a plane indicator; `concat` trains on the 60 concatenated features against the overall label. Set with `model.mode` in `configs/rf.yaml`.

### Evaluating predictions

`hyperfind.evaluation` turns a predictions file (one row per scan: `scan_id, label, p_good, p_unsure, p_poor`, optionally `participant_id` and a column to stratify by such as `age_group`) into the three-class metrics, with 95% intervals from resampling participants:

```bash
python3 -m hyperfind.evaluation.evaluate rf/test_predictions.csv resnet3d/test_predictions.csv \
    --names rf resnet3d --strata-col age_group --n-boot 1000 --out eval.json
```

Per grade (Good, Unsure/Borderline, Poor, each against the other two) it reports sensitivity, specificity and AUC, plus their unweighted means (mean sensitivity is the balanced accuracy), accuracy, quadratic-weighted kappa, the share of errors between neighbouring grades and between Good and Poor, and the fraction of Poor scans predicted Good. With two or more files every pair of models is compared on the shared scans (exact McNemar test, and a paired participant-level bootstrap of the difference in macro AUC and kappa), with Holm-adjusted p-values. Strata with fewer than `--min-per-class` scans of any grade are reported without intervals. Metric definitions are in the docstring of `hyperfind/evaluation/metrics.py`; `worst_of_proba` there derives an overall-grade probability from per-plane probabilities (assuming independent planes).

All three training scripts finish by calling `export_predictions` (in `hyperfind/evaluation/predictions.py`) for their validation and test scans. It writes `predictions_val.csv` and `predictions_test.csv` into the run directory, and each `results.json` has a `protocol_metrics` block: the point estimates above, computed from the probabilities (the predicted grade is the most probable one). The splits are identical across models (same `split_seed` and dataset), so the files can be compared scan by scan. `split_seed` fixes which participants go to train, val and test; `seed` fixes one run's own randomness (initialisation, data order, dropout, the forest's bootstrap). To measure run-to-run noise or compare configs over several seeds, vary `--set seed=1` and leave `split_seed` alone, so every run is scored on the same val and test scans. If `split_seed` is not set it falls back to `seed`. How each model's overall-grade probability is obtained:

| Model | Overall-grade probability |
|---|---|
| A (RF) | `concat`: the single forest. `per_plane` / `shared`: the planes' probabilities combined with `worst_of_proba` |
| B (CNN) | the fused head's softmax; with `loss.main_weight: 0` (no fusion head), the worst of the three orientation heads via `worst_of_proba` |
| C (3D ResNet) | one softmax per plane, combined with `worst_of_proba` |

`worst_of_proba` assumes the planes are independent, which is an approximation. Models B and C evaluate the best-validation checkpoint, so their `val` predictions are from that checkpoint, not the last epoch. For A and C the older `overall` block in `results.json` uses "the worst of the plane predictions", which can differ slightly from `protocol_metrics`; for B the fused head's prediction is the same in both.

### Experiment grids

A grid (which settings to try, which metric to rank them on, which seeds) lives in a spec under `experiments/`, so it is recorded in the source tree. Commit the spec before the runs start: the git history then dates the plan. `experiments/rf_mode.yaml`, `cnn_grid.yaml` and `resnet3d_grid.yaml` change one factor at a time from a `baseline` variant, each variant being a set of `--set` overrides of the model's config. The launcher sets only `seed` and `output.run_dir`; `split_seed` and the cache directories come from the config, so every run is scored on the same val and test scans.

```bash
# generate the Slurm commands (needs only Python + PyYAML, so it can run on a laptop); extra sbatch arguments go after --
python -m hyperfind.grid launch experiments/cnn_grid.yaml --runs-root /scratch/<user>/runs > submit_cnn.sh
python -m hyperfind.grid launch experiments/rf_mode.yaml  --runs-root /scratch/<user>/runs -- --account=biomed --partition=ada > submit_rf.sh

# on the cluster, from the repository root
bash submit_cnn.sh

# rank the variants on the spec's validation metric
python -m hyperfind.grid collect experiments/cnn_grid.yaml --runs-root /scratch/<user>/runs
```

**Disk use.** Grid launches delete each run's `best_model.pt` once its results and predictions are written (about 1 GB per run; nothing in the grid tooling needs it). Add `--keep-checkpoints` to `launch` to keep them, or set `output.keep_checkpoint: true` in a variant. Outside a grid, `output.keep_checkpoint` defaults to `true`. Model C's volume cache is stored as float16 by default (`data.cache_dtype`; volumes are in [0, 1], rounding at most about 2.5e-4), which halves it. The files carry an `_f16` suffix, so an existing float32 cache is not reused: delete it after the new one is built, or set `cache_dtype: float32` to keep using it.

An override value may contain `${NAME}`, filled from `--var NAME=VALUE` at launch (for a path that exists only on the cluster); an undefined name is an error and the values used are recorded in the generated script. `--runs-root` defaults to `$HYPERFIND_WORKDIR/runs`. Runs go to `<runs-root>/<spec name>/<variant>_s<seed>`. The generated script saves a copy of itself, the spec file (`spec_<checksum>.yaml`, written from text embedded in the script, so the cluster needs no copy of it) and a `manifest.tsv` (run, job id, spec checksum, commit) next to the runs, and asks Slurm to mail on failure only. Every training run also writes the config it actually used (files merged, `--set` overrides applied, seeds included) to `config_resolved.yaml` in its run directory. `--skip-existing` leaves out runs that already have a `results.json`; `--variants` and `--seeds` narrow a grid, for example `--variants baseline --seeds 1 2 3 4 5` to measure the seed noise a difference has to beat.

`collect` shows validation metrics only, as mean and standard deviation over seeds, ranked on `selection_metric`, with each variant's difference from the baseline and a note when it is inside the baseline's seed noise. `--include-test` adds the test metrics; use it only for the final configs, never to choose one. A spec cannot override `seed`, `split_seed` or `output.run_dir`, cannot name a key that is not in the base config, and cannot rank on a test metric.

### Running locally on a small subset

For development or a quick check on a laptop, layer `configs/local.example.yaml` on top of any model config:

```bash
cp configs/local.example.yaml configs/local.yaml      # set your data paths; the file is gitignored

python -m hyperfind.training.train_rf       --config configs/rf.yaml       configs/local.yaml
python -m hyperfind.training.train_cnn      --config configs/cnn.yaml      configs/local.yaml
python -m hyperfind.training.train_resnet3d --config configs/resnet3d.yaml configs/local.yaml
```

- `--config` accepts several YAML files, merged left to right (later files win).
- `--set key=value` overrides a single value without editing any file and can be repeated, e.g. `--set data.max_scans=60 --set training.n_epochs=1 --set data.dataset_filter=[khula]`.
- `data.max_scans` keeps about that many scans (never more), chosen **by participant** (all of a child's timepoints stay together) and stratified so rare classes such as Poor remain represented. Remove it to use all data.
- `output.subdir: local` sends results to e.g. `runs/local/rf_baseline`, so local runs never overwrite full runs.
- `device` is `auto` (CUDA if available, otherwise CPU), `cpu`, `cuda` or `mps`. Apple's MPS backend is opt-in only because some 3D operations are unreliable there.
- `loss.main_weight: 0` removes Model B's fusion head so the overall prediction is the worst of the three per-orientation predictions (needs `model.aux_heads: true`); `loss.aux_weight` sets the weight of the per-orientation loss.
- Model B backpropagates through every slice of a scan at once, so memory use is dominated by `model.img_size`; the local overlay uses 112 px instead of 224. Model C runs three volumes per scan, so `model.batch_size` counts scans (default 2); it can be shrunk with `--set model.target_shape=[64,64,16] --set model.batch_size=1`.
- Model C puts each plane's thin axis last before resizing and weights its loss by each plane's own class frequencies, so the class balance is the same in every plane. A blank plane is skipped and its label ignored. Overall validation balanced accuracy (worst of the planes) drives early stopping unless `training.early_stop_metric` says otherwise, and per-plane balanced accuracy is logged. `film` is a planned `plane_embedding` option and is not implemented yet.

### Slice range (Model B)

`data.slice_range: [low, high]` keeps only that fraction of each orientation's slices along its through-plane axis (`[0.2, 0.8]` is the central 60 %); the default keeps all. The crop happens after the volume cache, so cached volumes are shared with full-volume runs, and at least one slice is always kept. `slice_central_60` and `slice_central_80` (`experiments/cnn_grid.yaml`) compare it with the full bag.

### k-fold cross-validation

A single validation split with a few dozen Poor scans gives wide intervals and rewards whichever variant happened to do well on it. `--n-folds K` runs every variant x seed once per fold, on the participants left after the sealed test participants are removed (carved off first, exactly as in the ordinary split, and never loaded):

```
python -m hyperfind.grid launch experiments/resnet3d_grid.yaml --runs-root R --variants lr_lower --n-folds 5 --seeds 1 2 3 > submit.sh
python -m hyperfind.evaluation.kfold --runs-root R --n-folds 5 --seeds 1 2 3 \
    --model resnet=resnet3d_grid:lr_lower --model rf=rf_mode:per_plane --ensemble both=resnet+rf
```

Runs are named `<variant>_f<fold>_s<seed>` and set `data.n_folds` / `data.fold` (both `null` for an ordinary run). Folds are participant-grouped and stratified on each participant's modal grade, from `split_seed`, so every model sees the same folds. A fold run trains on the other folds minus `data.inner_val_frac` (default 0.10) of their participants, which picks the checkpoint and stops training; the held-out fold only produces predictions (`predictions_oof.csv`, `results.json` block `oof`). Choosing the checkpoint on the scored fold would make the pooled results optimistic. `grid collect` does not read fold runs.

`hyperfind.evaluation.kfold` pools each seed's folds (every scan is scored once, by a model that never trained on that participant), averages the seeds' probabilities, and reports macro AUC, Poor-vs-rest AUC and quadratic kappa with participant-level intervals, plus Poor sensitivity and specificity at a threshold chosen without the fold it is applied to (`--target-spec`, default 0.90, on the other folds). `NAME@s<seed>` rows are the single seeds; `--ensemble` averages models. The pooled predictions go to `<R>/kfold/seeds_<seeds>/` (so reports over different seed lists cannot overwrite each other; a `manifest.json` stops a name from silently changing its source) and carry scan IDs: keep them out of the repository. The table also gives `Poor AUC within dataset+age`: Poor against the rest only inside a dataset-and-age group (`Khula 3M`, `SPACE 3M`, ...; the groups of `--by-age`), averaged over the groups with weights by the number of Poor x rest pairs. Younger children are more often Poor, so a model that simply scores younger scans higher scores better on the pooled AUC than it is at telling good from bad scans of the same age; the within-group figure removes that (and any difference in score level between the datasets, which pooling the datasets at one age would let count as detection). `--by-age` adds a per-group table by dataset and age (`Khula 3M`, `SPACE 3M`, ...; scans by grade, Poor-vs-rest AUC, Poor sensitivity and specificity at the fold-chosen thresholds). The age groups come from the scan name and are written to the pooled files as `age_group`. SPACE visits T1-T5 are taken to be at 3, 6, 12, 18 and 24 months (`SPACE_VISIT_MONTHS` in `hyperfind/evaluation/strata.py`; checked against the `age` column of the SPACE label file, whose median age at T1-T5 is 90, 192, 345, 513 and 720 days). `evaluate --strata-col age_group` can also use that column. The forest has `model.age_adjust: true` (the `age_adjust` variant of `experiments/rf_mode.yaml`): each IQM is taken relative to the median Good training scan of the same timepoint, fitted on the training scans only. To test the difference between pooled models, run `python -m hyperfind.evaluation.evaluate` on those files; `--paired-metrics macro_auc auc_poor quadratic_kappa` adds the Poor-vs-rest AUC (the default tests macro AUC and kappa only, so earlier results keep their Holm adjustment).

### Final test-set evaluation

`hyperfind.evaluation.final_test` scores the sealed test split once, in two steps:

```bash
python -m hyperfind.evaluation.final_test freeze --runs-root O --kfold-root K --out-dir D   # reads no test prediction
python -m hyperfind.evaluation.final_test score --out-dir D                                 # opens the test predictions
```

`O` holds the ordinary-split runs (seeds 1 to 5) and `K` the k-fold runs already pooled by `hyperfind.evaluation.kfold`. The rule was fixed on 30 December 2026, so the models, seeds, target specificity (0.85), success floors and scan counts are constants in the module, not options. Each model's primary threshold comes from the validation split and decides the success criteria; a secondary one from the pooled out-of-fold predictions is reported beside it. `freeze` saves the thresholds with the date and commit and never replaces them. `score` stops if a validation or out-of-fold file changed since, or if results already exist. `D` holds predictions with scan IDs: keep it out of the repository.

### Online augmentation

`data.augmentation` (Models B and C, training set only) picks how training images are varied on the fly:

| Level | Model B (2D slices) | Model C (3D volumes, per plane) |
|---|---|---|
| `none` | nothing | nothing |
| `basic` | random left-right flip of each orientation's bag | random flips, a random 90° in-plane rotation, ±5% intensity shift |
| `intensity` | `basic` plus gamma (0.8-1.25), contrast (0.9-1.1), a smooth bias field (±10%) and a rotation of up to 5° with a shrink of up to 10% | the same additions |

Defaults keep earlier results valid: Model B `none`, Model C `basic`. Augmentation never adds noise, blur or ghosting and never translates or crops, because these are the properties raters grade (a head pushed toward the edge is a field-of-view artefact). Randomness comes from torch's generator, so a run with the same `seed` and `num_workers` augments identically. `lr_lower_no_augmentation` and `lr_lower_intensity_augmentation` (`experiments/resnet3d_grid.yaml`) and `augment_basic` and `augment_intensity` (`experiments/cnn_grid.yaml`) compare the levels.

### Pretrained weights

| Model | Weights | How to get them |
|---|---|---|
| A | none | — |
| B | torchvision `MobileNet_V2_Weights.IMAGENET1K_V1` | Downloaded automatically on first run to `~/.cache/torch/hub/checkpoints/`. On clusters without internet on compute nodes, run once on a login node or point `TORCH_HOME` at a pre-populated directory. |
| C | [MedicalNet ResNet-18](https://huggingface.co/TencentMedicalNet/MedicalNet-Resnet18) (`resnet_18_23dataset.pth`, ~100 MB) | Download manually to `pretrained/resnet_18_23dataset.pth`, or change `pretrain.medicalnet_checkpoint` in `configs/resnet3d.yaml`. Leave it blank to train from random initialisation. |

### Synthetic Poor scans

Poor scans are rare. `scripts/generate_synthetic.py` creates extra Poor training examples from Good scans by simulating motion in 3-D k-space on a native volume (lines of k-space taken from rigidly moved copies of the volume → ghosting/banding, after ArtifactID; plus optional intra-scan drift → blurring). The axial, coronal and sagittal scans are separate acquisitions, so each synthetic scan corrupts **one** plane and keeps the source scan's real files for the other two; its labels are Poor for that plane and Good for the others. The phase-encode axis is drawn at random per volume (the Swoop's real direction is unconfirmed; set `corruption.phase_encode_axis`, per orientation if needed, once known). Each source scan and orientation gets its own reproducible random seed. The script also compares IQM distributions of real and synthetic Poor scans per orientation (Bhattacharyya coefficient) as a realism check.

```bash
python -m scripts.generate_synthetic --config configs/synthetic.yaml     # run from the repo root
```

Enable the result in `configs/cnn.yaml` or `configs/resnet3d.yaml` (Models B and C) by setting (or passing `--set data.synthetic_label_file=...`):

```yaml
data:
  synthetic_label_file: data/synthetic_poor/synthetic_labels.tsv
  synthetic_max_scans: null   # or an integer: keep a random (split_seed) subset of that many usable synthetic scans
```

**Matching the real Poor scans.** Raters record why a plane was graded bad (`artefact_type` in the label files). Among the 193 Poor scans, motion is the commonest reason (and is coronal in 63% of cases), then a field of view that cuts off part of the head, then banding. Two settings follow from that:

- `corruption.interpolation` (`linear` default, `cubic`, `fourier`) sets how the moved copies are resampled. Linear interpolation averages neighbouring voxels at fractional positions, which cut the noise of a moved copy to roughly 50-65% for sub-voxel shifts, so the corrupted lines were quieter than the rest of the image and a classifier on the IQMs separated synthetic from real planes almost perfectly even for tiny movements. `fourier` shifts by an exact phase ramp (noise preserved) and rotates in one cubic pass; `cubic` does both in one cubic pass. The default stays `linear` so existing synthetic sets reproduce; use `fourier` together with `restore_zero_mask` for new ones.
- `corruption.corruption_fraction` and `corruption.centre_fraction` also accept a `[low, high]` pair, drawn uniformly per volume (for example `corruption_fraction: [0.2, 0.6]`), so one set spans mild to severe movement instead of every scan getting the same severity. A single number behaves as before, with the same random stream, so existing settings reproduce exactly. The drawn values are not written to the TSV.
- `corruption.restore_zero_mask: true` sets voxels that are exactly 0 in the source back to exactly 0 after the k-space round trip. Real exports have a large share of exactly-zero background (about a third to 40% of background voxels in the training split), and the round trip fills it with small values, which tells synthetic scans from real ones regardless of the artefact. It is off by default so existing synthetic sets stay reproducible.
- `corruption.orientations` can be a mapping to the number of copies per Good scan, e.g. `{axi: 1, cor: 3, sag: 1}`, to weight the planes.
- `fov` (off by default) adds a second artefact: the volume content is shifted along one anatomical direction (left-right, front-back or head-to-foot, read from the NIfTI affine) until 5-25% of the head's extent has left the volume, and the space left is filled with zeros. Switch it on with `--set "fov={}"`, or give `orientations`, `cut_fraction`, `axes` and `n_synthetic`. Each TSV row records `corruption_kind` (`motion` or `fov`), and FOV rows also `fov_axis` and `fov_cut_fraction`.

Synthetic rows are complete scans (axial, coronal and sagittal paths plus per-orientation labels), so Models B and C use them like real ones.

Synthetic scans are added to the **training set only**, and only those whose *source participant* is in the training split are used: a synthetic scan is a corrupted copy of a real one, so using copies of validation or test children would leak. A configured `synthetic_label_file` that does not exist is an error, not a silent skip.

`synthetic_kinds` (`[motion]`, `[fov]` or both; default all) keeps only synthetic scans made by those corruptions, using the TSV's `corruption_kind` column (a TSV from before FOV truncation has none and counts as all motion). It is applied after the leakage filter and before `synthetic_max_scans`, and asking for a kind with no rows is an error. One v2 file can therefore test which corruption helps: `lr_lower_synthetic_fov_300` and `lr_lower_synthetic_motion_300` in `experiments/resnet3d_grid.yaml`.

`synthetic_max_scans` caps how many synthetic scans are used, to test how much synthetic data helps. The subset is drawn with `split_seed` from the rows that pass the leakage filter, so it is the same for every run of a grid. The `synthetic_100` and `synthetic_300` variants of `experiments/cnn_grid.yaml` use it; they take the label file from `--var SYNTHETIC_LABELS=<path>` at launch.

## Running on HPC

### SLURM

`scripts/slurm_train.sh` targets the UCT HPC L40S partition (`--account=l40sfree`, `--partition=l40s`, `--gres=gpu:l40s:1`, 48 h limit). The first argument selects the model:

```bash
mkdir -p logs
sbatch scripts/slurm_train.sh resnet3d      # default
sbatch scripts/slurm_train.sh cnn
```

Model A is CPU-only and has its own script, which requests no GPU and sets the number of forest workers from `--cpus-per-task`:

```bash
sbatch scripts/slurm_rf.sh
sbatch scripts/slurm_rf.sh --set model.mode=concat --set output.run_dir=runs/rf_concat
```

Run `sbatch` from the repository root (the scripts take the repo location from `$SLURM_SUBMIT_DIR`, and `hyperfind.sif` is looked up there) and create `logs/` first, because Slurm opens the log files before the script starts. **Data and outputs on `/scratch`.** Where the home quota is small, put the data and run outputs on scratch and tell the scripts where with one variable. Singularity binds only `$HOME`, `/tmp` and the current directory by default, so the script binds this directory explicitly:

```bash
export HYPERFIND_WORKDIR=/scratch/$USER      # outputs and caches go to $HYPERFIND_WORKDIR/runs/...
cp configs/hpc.example.yaml configs/local.yaml   # once: set data_root and label_files (untracked)
sbatch scripts/slurm_rf.sh
sbatch scripts/slurm_train.sh cnn
sbatch scripts/slurm_train.sh resnet3d
```

The tracked configs write `output.run_dir`, `output.cache_dir` and `data.cache_dir` as `${HYPERFIND_WORKDIR:-.}/runs/...`: any `${NAME}` or `${NAME:-default}` in a config string is filled from the environment (an unset name without a default is an error), so the same file puts outputs on scratch on the cluster and under the repository elsewhere. Machine-specific data paths live in `configs/local.yaml`, which the Slurm scripts layer on top of the model config when it exists, so the tracked configs never need editing on the cluster and `git pull` cannot conflict with them. (`--set` still overrides anything, as before.)

`$HYPERFIND_WORKDIR/data` is then used in place of `<repo>/data`, and extra arguments after the model name are passed to the trainer. Scratch is usually not backed up: copy `predictions_*.csv`, `results.json` and model files you want to keep back to `/home` after a run.

Its default partition (`ada`) and account (`l40sfree`) are unverified guesses; check which CPU partition you are authorised for and override with `--partition` / `--account`.

Update `--mail-user` in the script to your own address before submitting.

### Container

`hyperfind.def` builds an Apptainer/Singularity image (CUDA 12.2, Python 3.11, pinned dependencies). The image contains no data and no project source: bind-mount the data and run from the repository root.

```bash
singularity build hyperfind.sif hyperfind.def        # needs root or --fakeroot

singularity exec --nv \
    --bind /scratch/data:/data \
    --bind /scratch/runs:/runs \
    hyperfind.sif python -m hyperfind.training.train_rf --config configs/rf.yaml
```

## Tests

```bash
pytest
```

Tests run in GitHub Actions on every pull request and push to `main` (Python 3.10 and 3.11, CPU-only PyTorch).

## Project structure

```
hyperfind/
├── configs/                      # one YAML per model / task
│   ├── rf.yaml                   #   Model A
│   ├── cnn.yaml                  #   Model B
│   ├── resnet3d.yaml             #   Model C
│   ├── local.example.yaml        #   overlay for quick runs on a small subset
│   ├── hpc.example.yaml          #   cluster overlay: data and label paths only
│   └── synthetic.yaml            #   synthetic Poor scan generation
├── experiments/                  # grid specs: variants x seeds, ranking metric (see Experiment grids)
├── hyperfind/                    # importable package
│   ├── grid.py                   #   launch / collect experiment grids
│   ├── data/
│   │   ├── swoop_dataset.py      #   scan discovery, label join, participant-level splits
│   │   ├── age_filter.py         #   age range, applied after the split
│   │   ├── check_age_filter.py   #   checks that the age filter leaves the split and folds unchanged
│   │   ├── slice_dataset.py      #   slice bags (3 orientations) for Model B
│   │   ├── volume_dataset.py     #   3 native-plane 3D volumes per scan for Model C
│   │   ├── augment.py            #   online augmentation levels for Models B and C
│   │   ├── plane_labels.py       #   per-plane labels shared by Models A and C
│   │   ├── fov_corruption.py     #   field-of-view truncation for synthetic Poor scans
│   │   └── kspace_corruption.py  #   k-space motion simulation for synthetic Poor scans
│   ├── features/
│   │   └── iqm.py                #   20 image quality metrics for Model A
│   ├── models/
│   │   ├── random_forest.py      #   Model A (single forest)
│   │   ├── rf_planes.py          #   Model A per-plane modes
│   │   ├── siamese_cnn.py        #   Model B: shared MobileNetV2 backbone
│   │   ├── mil_attention.py      #   Model B: attention pooling over slices
│   │   └── resnet3d.py           #   Model C (+ MedicalNet weight loading)
│   ├── training/
│   │   ├── train_rf.py
│   │   ├── train_cnn.py
│   │   ├── train_resnet3d.py
│   │   └── losses.py             #   EMD + focal + class-weighted loss
│   ├── evaluation/
│   │   ├── metrics.py            #   three-class metrics, participant-level intervals, model comparison
│   │   ├── predictions.py        #   predictions file (scan, rated grade, class probabilities)
│   │   ├── evaluate.py           #   command line: evaluate and compare models from predictions files
│   │   └── final_test.py         #   freeze the Poor thresholds, then score the test split once
│   └── utils/
│       ├── config.py             #   multi-file config merge, --set overrides, output subdir
│       ├── device.py             #   auto/cpu/cuda/mps device selection
│       └── seeding.py            #   seed (one run) vs split_seed (train/val/test split)
├── scripts/
│   ├── slurm_train.sh            #   SLURM batch script for Models B and C (L40S GPU)
│   ├── slurm_rf.sh               #   SLURM batch script for Model A (CPU only)
│   └── generate_synthetic.py     #   offline synthetic Poor scan generation
├── tests/                        # pytest suite
├── .github/workflows/tests.yml   # CI: run tests on PRs and pushes to main
├── hyperfind.def                 # Apptainer/Singularity container definition
├── pyproject.toml                # packaging + pytest config
├── requirements.txt
└── LICENSE
```

Runtime outputs (`runs/`, `logs/`, caches, pretrained weights) and your personal `configs/local.yaml` are created locally and are not tracked.

## Contributing

Changes go through pull requests against `main`; the test workflow must pass before merging.

## Acknowledgements

- MedicalNet pretrained weights: Chen et al. (2019), *Med3D: Transfer Learning for 3D Medical Image Analysis*.
- Image backbone: MobileNetV2 (Sandler et al., 2018), ImageNet weights via torchvision.

## License

MIT — see [LICENSE](LICENSE).