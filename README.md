# Stereo Compression Benchmark

Code and results for the paper

> Ş. G. Kıvanç, *Compression Mechanism, Not Ratio, Governs Cross-Domain Generalization of
> Lightweight Stereo-Matching Networks* (under review).

The benchmark trains three lightweight stereo networks on KITTI 2015, compresses each with
three families of methods, and measures how compression changes accuracy in domain
(KITTI-val) and zero-shot out of domain (ETH3D, Middlebury 2014).

| Network | Parameters | Source |
|---|---|---|
| AnyNet | 34.6K | [mileyan/AnyNet](https://github.com/mileyan/AnyNet) (MIT) |
| StereoNet-X | 399.8K | [meteorshowers/X-StereoLab](https://github.com/meteorshowers/X-StereoLab) (MIT) |
| MobileStereoNet-2D | 2.35M | [cogsys-tuebingen/mobilestereonet](https://github.com/cogsys-tuebingen/mobilestereonet) (Apache-2.0) |

Compression families: L1 structured channel pruning (30/50/70%), INT8 fake quantization
(post-training and quantization-aware training), and knowledge distillation into a ~4×
smaller student of the same architecture.

## Results without retraining

All numbers in the paper are in two files:

- `experiments/results.csv`: one row per (network, method, dataset) with EPE and D1-all.
  Tags with suffix `_s1`, `_s2` are the repeated seeds (AnyNet and StereoNet-X).
- `experiments/efficiency.csv`: parameters, MACs, model size and GPU/CPU latency.

The paper's tables and summary figures are regenerated from these files with

```
python -m src.make_paper_assets      # -> paper/figures/*.pdf, paper/tables/*.tex
python -m src.make_protocol_figure   # -> paper/figures/fig_protocol.pdf
```

## Setup

Tested with Python 3.11 and PyTorch 2.5.1 (CUDA 12.1) on Windows 11 and one RTX 3060 Laptop GPU (6 GB).

```
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121
pip install -r requirements.txt
```

Datasets are not redistributed; see `data/README.md` for downloads and the expected layout.
Run every command from the repository root.

## Reproducing the experiments

`scripts/reproduce.sh` lists every training and evaluation command in order. In short:

1. **Pretraining.** AnyNet and StereoNet-X are pretrained on the FlyingThings3D subset
   (`src.train_sceneflow`, 20 epochs). MobileStereoNet-2D starts from its authors'
   SceneFlow checkpoint (`MSNet2D_SF.ckpt`, linked in the original repository's README).
2. **KITTI baselines.** `src.train_kitti` fine-tunes on KITTI 2015 scenes 0–159 for 300
   epochs; scenes 160–199 are the validation split.
3. **Compression.**
   - pruning: `src.compression.prune_finetune --ratio 0.3|0.5|0.7` (150 recovery epochs)
   - INT8 PTQ: `src.evaluate --quant int8` (calibration on KITTI-train)
   - INT8 QAT: `src.compression.qat_finetune` (40 epochs)
   - distillation: `src.train_sceneflow --student` (stage 1), then
     `src.compression.distill_kitti` (stage 2, 300 epochs)
4. **Evaluation.** `src.evaluate` appends a row to `experiments/results.csv` per dataset
   (`kitti_val`, `eth3d`, `middlebury`). `src.measure_efficiency` writes
   `experiments/efficiency.csv`.

Every training script saves the best checkpoint by KITTI-val EPE and evaluates that
checkpoint. Training resumes automatically from `<checkpoint>.last` after an interruption.
Repeated runs use `--seed 1` and `--seed 2`. The seed-0 runs were unseeded, so retraining
reproduces the reported numbers within seed variation rather than exactly.

## Notes

- AnyNet runs without its SPN refinement module (a custom CUDA extension), as stated in the paper.
- INT8 is simulated with fake quantization (per-channel weights, per-tensor activations);
  model sizes are computed for 1-byte weights.
- The vendored network code is wrapped by `src/models/adapters.py` (input normalization,
  padding, output selection); unused files (demos, media, prebuilt binaries) were removed. Each keeps its
  original licence in `src/models/<network>/LICENSE`.

## Licence

The code in this repository is released under the MIT licence (`LICENSE`), except
`src/models/`, which keeps the licences of the original projects.

## Citation

If you use this benchmark, please cite the paper (citation details will be added on publication).
