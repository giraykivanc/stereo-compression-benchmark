#!/usr/bin/env bash
# Full experiment pipeline of the paper, in order. Run from the repository root.
# Each step takes hours on a 6 GB GPU; run steps individually rather than the whole file.
# Every training script resumes from <out>.last if interrupted.
set -e
PY=${PY:-python}
DATASETS="kitti_val eth3d middlebury"

evals() {  # model tag ckpt [extra evaluate args...]
  local m=$1 tag=$2 ck=$3; shift 3
  for ds in $DATASETS; do
    $PY -m src.evaluate --model "$m" --ckpt "$ck" --dataset "$ds" --tag "$tag" "$@"
  done
}

# ---------------------------------------------------------------- AnyNet, StereoNet-X
for m in anynet stereonet; do
  D=checkpoints/$m
  # 1. SceneFlow pretraining (baseline and distillation student)
  $PY -m src.train_sceneflow --model $m --epochs 20
  $PY -m src.train_sceneflow --model $m --epochs 20 --student
  # 2. KITTI baseline
  $PY -m src.train_kitti --model $m --out $D/kitti.pth
  evals $m baseline $D/kitti.pth
  # 3a. INT8 post-training quantization
  evals $m int8-ptq $D/kitti.pth --quant int8
  # 3b. L1 structured pruning
  for r in 30 50 70; do
    $PY -m src.compression.prune_finetune --model $m --ratio 0.$r --epochs 150 --lr_decay_epochs 100
    evals $m prune$r $D/prune$r.pth --prune_ratio 0.$r
  done
  # 3c. INT8 quantization-aware training (evaluates itself)
  $PY -m src.compression.qat_finetune --model $m --eval
  # 3d. knowledge distillation, stage 2 (evaluates itself)
  $PY -m src.compression.distill_kitti --model $m --eval

  # repeated seeds (baseline, prune50, QAT, KD)
  for s in 1 2; do
    S=$D/seeds; mkdir -p $S
    $PY -m src.train_kitti --model $m --seed $s --out $S/kitti_s$s.pth
    evals $m baseline_s$s $S/kitti_s$s.pth
    $PY -m src.compression.prune_finetune --model $m --ratio 0.5 --epochs 150 --lr_decay_epochs 100 \
      --seed $s --baseline $S/kitti_s$s.pth --out $S/prune50_s$s.pth
    evals $m prune50_s$s $S/prune50_s$s.pth --prune_ratio 0.5 --prune_base $S/kitti_s$s.pth
    $PY -m src.compression.qat_finetune --model $m --seed $s --baseline $S/kitti_s$s.pth \
      --out $S/int8_qat_s$s.pth --tag int8-qat_s$s --eval
    $PY -m src.compression.distill_kitti --model $m --seed $s --teacher $S/kitti_s$s.pth \
      --out $S/distill_s$s.pth --tag distill_s$s --eval
  done
done

# ---------------------------------------------------------------- MobileStereoNet-2D
# Batch 2 to fit 6 GB. Starts from the authors' SceneFlow-only checkpoint (see data/README.md).
m=mobilestereonet2d; D=checkpoints/$m
$PY -m src.train_sceneflow --model $m --epochs 1 --batch 2 --student
$PY -m src.train_kitti --model $m --batch 2 --init_from checkpoints/mobilestereonet/MSNet2D_SF.ckpt --out $D/kitti.pth
evals $m baseline $D/kitti.pth
evals $m int8-ptq $D/kitti.pth --quant int8
for r in 30 50 70; do
  $PY -m src.compression.prune_finetune --model $m --ratio 0.$r --batch 2 --epochs 150 --lr_decay_epochs 100
  evals $m prune$r $D/prune$r.pth --prune_ratio 0.$r
done
$PY -m src.compression.qat_finetune --model $m --batch 2 --eval
$PY -m src.compression.distill_kitti --model $m --batch 2 --eval

# ---------------------------------------------------------------- efficiency, tables, figures
for m in anynet stereonet mobilestereonet2d; do
  $PY -m src.measure_efficiency --model $m
done
$PY -m src.make_paper_assets
$PY -m src.make_protocol_figure
# qualitative figures (frames: KITTI-val 15, ETH3D 5, Middlebury 14)
$PY -m src.make_qualitative_figure --model stereonet
$PY -m src.make_qualitative_figure --model anynet --name fig_qualitative_anynet --frames 15 5 14
$PY -m src.make_qualitative_figure --model mobilestereonet2d --name fig_qualitative_mobilestereonet2d --frames 15 5 14
