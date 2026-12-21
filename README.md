# Stereo Compression Benchmark

Code, results and trained weights for the paper

> Ş. G. Kıvanç, *Beyond In-Domain Accuracy: How Pruning, Quantization, and Distillation Affect
> the Cross-Domain Generalization of Lightweight Stereo Networks* (under review).

The benchmark trains three lightweight stereo networks on KITTI 2015, compresses each with
three families of methods, and measures how compression changes accuracy in domain
(KITTI-val) and zero-shot out of domain (ETH3D, Middlebury 2014; KITTI 2012 as a near domain).

| Network | Parameters | Source |
|---|---|---|
| AnyNet | 34.6K | [mileyan/AnyNet](https://github.com/mileyan/AnyNet) (MIT) |
| StereoNet-X | 399.8K | [meteorshowers/X-StereoLab](https://github.com/meteorshowers/X-StereoLab) (MIT) |
| MobileStereoNet-2D | 2.35M | [cogsys-tuebingen/mobilestereonet](https://github.com/cogsys-tuebingen/mobilestereonet) (Apache-2.0) |

Compression families: L1 structured channel pruning (30/50/70%), INT8 fake quantization
(post-training at several bit-widths and calibrations, and quantization-aware training), and
knowledge distillation into a ~4× smaller student of the same architecture. Recipe controls
(FP32 with the same extra KITTI epochs; distillation without the teacher) match the extra
training of each method. AnyNet and StereoNet-X are run with five
seeds, MobileStereoNet-2D with three.

## Results without retraining

- `experiments/per_scene.csv`: the paper's primary data. One row per (network, configuration,
  seed, dataset, mask, frame) with pixel counts (`n`, `sum_ae`, `bad1/2/3`, `d1`), so any
  aggregate (D1, EPE, bad-τ, all or non-occluded pixels) can be recomputed.
- `experiments/revision_stats.csv`: gap shifts, damage ratios, bootstrap intervals, TOST and
  Levene tests, computed from `per_scene.csv` by `src.analyze_revision`.
- `experiments/revision_prereg.md`: the interpretation rules, fixed before the results (later
  additions are dated, e.g. the calibration-sample study of 2026-12-16).
- `experiments/efficiency.csv`: parameters, MACs and latency (mean of the three sessions in
  `efficiency_session{1,2,3}.csv`).
- `experiments/results.csv`: the first-round evaluation (one row per network, method and
  dataset), kept for reference.

The paper's tables and summary figures are regenerated from these files with

```
python -m src.analyze_revision        # -> experiments/revision_stats.csv
python -m src.make_paper_assets       # -> paper/tables/efficiency.tex
python -m src.make_revision_assets    # -> paper/tables/{main,mechanism,ptq,robust}.tex, paper/figures/*.pdf
python -m src.make_round2_assets      # -> paper/tables/{fullstats,holm,calib}.tex (Supplementary Tables S5-S7)
python -m src.make_kd_sensitivity     # -> paper/tables/kd_sens.tex (Supplementary Table S8)
python -m src.make_method_contrasts   # -> paper/tables/contrasts.tex (Supplementary Table S9)
python -m src.make_protocol_figure    # -> paper/figures/fig_protocol.pdf
```

## Trained weights

All 115 checkpoints used in the paper are archived at Zenodo,
[doi:10.5281/zenodo.25290000](https://doi.org/10.5281/zenodo.25290000):
`stereo-compression-benchmark-weights-v1.0.zip` (149 MiB, 109 checkpoints), with the
final-epoch weights used for the checkpoint-selection analysis in a second archive (94 MiB),
and `stereo-compression-benchmark-weights-v1.1-msnet2d-controls.zip` (114 MiB), the
MobileStereoNet-2D recipe controls FT-40 and FT-150 (seeds 0â€“2, selected and final-epoch
weights) added in v1.1 of the weights. The same files are attached to the
[v1.0](https://github.com/giraykivanc/stereo-compression-benchmark/releases/tag/v1.0) and
[v1.2](https://github.com/giraykivanc/stereo-compression-benchmark/releases/tag/v1.2) GitHub
releases. Unzip all archives at the repository root; files land in `checkpoints/<network>/` with the paths `src.eval_full` expects
(`seeds/` for seeds 1–4, `controls/` for the recipe controls). `weights/SHA256SUMS.txt` lists
the hash of every file. With the weights and datasets in place,

```
python -m src.eval_full --model stereonet          # all configurations of one network
```

reproduces `experiments/per_scene.csv` exactly (delete the file first, or the finished rows
are skipped).

The weights are released under CC BY-NC-SA 3.0 (non-commercial), the licence of KITTI, on
which they were trained (`weights/LICENSE`). The MobileStereoNet-2D models start from the
authors' SceneFlow checkpoint, which is not redistributed; its hash is in `data/README.md`.

## Setup

Tested with Python 3.11 and PyTorch 2.5.1 (CUDA 12.1) on Windows 11 and one RTX 3060 Laptop GPU (6 GB).

```
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121
pip install -r requirements.txt
```

Datasets are not redistributed; see `data/README.md` for downloads and the expected layout.
Run every command from the repository root.

## Reproducing the experiments

`scripts/reproduce.sh` (first round) and `scripts/revision.sh` (seeds, controls, evaluation,
statistics, figures) list every command in order. In short:

1. **Pretraining.** AnyNet and StereoNet-X are pretrained on the FlyingThings3D subset
   (`src.train_sceneflow`, 20 epochs). MobileStereoNet-2D starts from its authors'
   SceneFlow checkpoint (`MSNet2D_SF.ckpt`, see `data/README.md`).
2. **KITTI baselines.** `src.train_kitti` fine-tunes on KITTI 2015 scenes 0–159 for 300
   epochs; scenes 160–199 are the validation split.
3. **Compression.**
   - pruning: `src.compression.prune_finetune --ratio 0.3|0.5|0.7` (150 recovery epochs)
   - INT8 PTQ: built at evaluation time by `src.eval_full` (W8/W6/W4, max or percentile
     calibration on KITTI-train; also on the SceneFlow-only models)
   - INT8 QAT: `src.compression.qat_finetune` (40 epochs)
   - distillation: `src.train_sceneflow --student` (stage 1), then
     `src.compression.distill_kitti` (stage 2, 300 epochs; `--lambda_kd 0` for the control)
4. **Evaluation.** `src.eval_full` evaluates every model on KITTI-val, KITTI 2012, ETH3D and
   Middlebury (quarter and half resolution) and appends per-scene counts to
   `experiments/per_scene.csv`; it resumes where it stopped. `src.measure_efficiency`
   measures MACs and latency.

Every training script saves the checkpoint with the best KITTI-val EPE and also keeps the
final-epoch weights (`<checkpoint>_final.pth`). Training resumes automatically from
`<checkpoint>.last` after an interruption. Seed-0 runs were unseeded, so retraining
reproduces the reported numbers within seed variation rather than exactly; the released
weights reproduce them exactly.

## Notes

- AnyNet runs without its SPN refinement module (a custom CUDA extension), as stated in the paper.
- INT8 is simulated with fake quantization (per-channel weights, per-tensor activations);
  model sizes are computed for 1-byte weights.
- The vendored network code is wrapped by `src/models/adapters.py` (input normalization,
  padding, output selection); unused files (demos, media, prebuilt binaries) were removed. Each keeps its
  original licence in `src/models/<network>/LICENSE`.

## Licence

The code in this repository is released under the MIT licence (`LICENSE`), except
`src/models/`, which keeps the licences of the original projects. The trained weights are
released under CC BY-NC-SA 3.0 (`weights/LICENSE`).

## Citation

If you use this benchmark, please cite the paper (citation details will be added on
publication). The code and results are archived at
[doi:10.5281/zenodo.25289223](https://doi.org/10.5281/zenodo.25289223) and the trained weights
at [doi:10.5281/zenodo.25290000](https://doi.org/10.5281/zenodo.25290000); both DOIs always
resolve to the latest version.
