#!/usr/bin/env bash
# Revision experiments (run after scripts/reproduce.sh). Run from the repository root.
# Interpretation rules were fixed before the results in experiments/revision_prereg.md.
#   E1  recipe controls, AnyNet + StereoNet-X, seeds 0-4:
#       ft40  = FP32 baseline + 40 KITTI epochs with the QAT schedule (lr 1e-4, decay 30)
#       ft150 = FP32 baseline + 150 KITTI epochs with the pruning-recovery schedule (lr 2e-4, decay 100)
#       kd-l0 = KD student, same recipe, distillation weight lambda = 0
#   E4  seeds 3, 4: full paired chains (baseline -> prune50 / int8-qat / distill)
#   E4b prune30 / prune70 for seeds 1-4
#   E5  MobileStereoNet-2D seeds 1, 2: baseline, prune30, prune50, int8-qat (batch 2)
#   E6  latency in three independent sessions
#   E7  MobileStereoNet-2D recipe controls ft40 / ft150, seeds 0-2 (batch 2; added 2026-12-17/18)
# then the per-scene evaluation of every model (experiments/per_scene.csv), the statistics
# (experiments/revision_stats.csv) and the paper's tables and figures.
# Every training script resumes from <out>.last and keeps <out>_final.pth (final-epoch weights).
set -e
PY=${PY:-python}

base_of() { [ "$2" -eq 0 ] && echo "checkpoints/$1/kitti.pth" || echo "checkpoints/$1/seeds/kitti_s$2.pth"; }
sfx() { [ "$1" -eq 0 ] && echo "" || echo "_s$1"; }

controls() {  # model seed
  local m=$1 s=$2 b c=checkpoints/$1/controls; b=$(base_of $m $s); mkdir -p $c
  $PY -m src.train_kitti --model $m --seed $s --init_from "$b" \
    --epochs 40 --lr 1e-4 --lr_decay_epochs 30 --out $c/ft40$(sfx $s).pth
  $PY -m src.train_kitti --model $m --seed $s --init_from "$b" \
    --epochs 150 --lr 2e-4 --lr_decay_epochs 100 --out $c/ft150$(sfx $s).pth
  $PY -m src.compression.distill_kitti --model $m --seed $s \
    --teacher "$b" --lambda_kd 0 --out $c/kd_l0$(sfx $s).pth --tag kd-l0$(sfx $s)
}

chain() {  # model seed: baseline -> prune50 / int8-qat / distill
  local m=$1 s=$2 d=checkpoints/$1/seeds; mkdir -p $d
  local b=$d/kitti_s$s.pth
  $PY -m src.train_kitti --model $m --seed $s --out "$b"
  $PY -m src.compression.prune_finetune --model $m --ratio 0.5 \
    --epochs 150 --lr_decay_epochs 100 --seed $s --baseline "$b" --out $d/prune50_s$s.pth
  $PY -m src.compression.qat_finetune --model $m --seed $s \
    --baseline "$b" --out $d/int8_qat_s$s.pth --tag int8-qat_s$s
  $PY -m src.compression.distill_kitti --model $m --seed $s \
    --teacher "$b" --out $d/distill_s$s.pth --tag distill_s$s
}

# E1 + E4
for s in 0 1 2; do for m in anynet stereonet; do controls $m $s; done; done
for s in 3 4; do for m in anynet stereonet; do chain $m $s; controls $m $s; done; done
# E4b
for s in 1 2 3 4; do for m in anynet stereonet; do for r in 30 70; do
  d=checkpoints/$m/seeds
  $PY -m src.compression.prune_finetune --model $m --ratio 0.$r \
    --epochs 150 --lr_decay_epochs 100 --seed $s --baseline $d/kitti_s$s.pth --out $d/prune${r}_s$s.pth
done; done; done
# E5
M=mobilestereonet2d; d=checkpoints/$M/seeds; mkdir -p $d
for s in 1 2; do
  b=$d/kitti_s$s.pth
  $PY -m src.train_kitti --model $M --seed $s --batch 2 \
    --init_from checkpoints/mobilestereonet/MSNet2D_SF.ckpt --out "$b"
  for r in 30 50; do
    $PY -m src.compression.prune_finetune --model $M --ratio 0.$r \
      --batch 2 --epochs 150 --lr_decay_epochs 100 --seed $s --baseline "$b" --out $d/prune${r}_s$s.pth
  done
  $PY -m src.compression.qat_finetune --model $M --seed $s --batch 2 \
    --baseline "$b" --out $d/int8_qat_s$s.pth --tag int8-qat_s$s
done
# E7
c=checkpoints/$M/controls; mkdir -p $c
for s in 0 1 2; do
  [ "$s" -eq 0 ] && b=checkpoints/$M/kitti.pth || b=$d/kitti_s$s.pth
  $PY -m src.train_kitti --model $M --seed $s --batch 2 --init_from "$b" \
    --epochs 40 --lr 1e-4 --lr_decay_epochs 30 --out $c/ft40$(sfx $s).pth
  $PY -m src.train_kitti --model $M --seed $s --batch 2 --init_from "$b" \
    --epochs 150 --lr 2e-4 --lr_decay_epochs 100 --out $c/ft150$(sfx $s).pth
done

# per-scene evaluation of every model, PTQ variant, SceneFlow-only model and the
# calibration-sample study (ptq-cal<crops>-s<draw>, first seed of AnyNet / StereoNet-X); resumable
for m in anynet stereonet mobilestereonet2d; do $PY -m src.eval_full --model $m; done

# E6: three independent timing sessions (GPU otherwise idle), averaged
for i in 1 2 3; do
  rm -f experiments/efficiency.csv
  for m in anynet stereonet mobilestereonet2d; do $PY -m src.measure_efficiency --model $m; done
  mv experiments/efficiency.csv experiments/efficiency_session$i.csv
done
$PY - <<'EOF'
import pandas as pd
s = [pd.read_csv(f"experiments/efficiency_session{i}.csv") for i in (1, 2, 3)]
m = s[0].copy()
m["gpu_ms"] = (sum(x.gpu_ms for x in s) / 3).round(2)
m["cpu_ms"] = (sum(x.cpu_ms for x in s) / 3).round(1)
m.to_csv("experiments/efficiency.csv", index=False)
EOF

# statistics, tables and figures
$PY -m src.analyze_revision
$PY -m src.make_paper_assets        # efficiency table
$PY -m src.make_revision_assets     # main tables/figures and Supplementary Table S1
$PY -m src.make_round2_assets       # Supplementary Tables S5-S7
$PY -m src.make_kd_sensitivity      # Supplementary Table S8
$PY -m src.make_method_contrasts    # Supplementary Table S9
$PY -m src.make_protocol_figure
$PY -m src.make_qualitative_figure --model stereonet
for m in anynet mobilestereonet2d; do
  $PY -m src.make_qualitative_figure --model $m --name fig_qualitative_$m --frames 000175_10 forest_1s Vintage
done
