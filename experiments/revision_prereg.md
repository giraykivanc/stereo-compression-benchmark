# Revision: interpretation rules fixed before the results (written 2026-12-11)

Written after the self-review (D:\Hakemlik\reviews\IVC-SELF-2026-01-review.md) and before any
E1 control run had started. The rules below decide how the paper's story changes; they
are not to be edited after the E1/E2 results are known (additions must be dated and
marked as post hoc).

## Quantities
- Gap shift ΔḠ and damage ratio ρ as in the paper (additive D1), computed within seed
  against the same seed's baseline; n = 5 seeds for AnyNet and StereoNet-X after E4.
- "Widens" = mean ΔḠ > 0 with the 95% CI (t, df = n−1) excluding 0.
- "Preserves" = equivalence: the 90% CI of ΔḠ lies within ±1.0 D1 point (TOST, α = 0.05).
  The ±1.0 margin is fixed now: about one third of the smallest widening reported so far
  (+3.16 / +1.67 for INT8 QAT).
- Scale robustness: a conclusion is stated in the abstract only if its sign holds on
  (a) additive D1, (b) relative D1 (log ratio of compressed to baseline error, out-of-domain
  minus in-domain) and (c) EPE.

## Decision rules
1. Recipe confound (E1).
   - If ft40 widens the gap with a ΔḠ whose CI overlaps INT8 QAT's, the QAT widening is
     attributed to source-domain fine-tuning, not to quantization. Same for ft150 vs
     pruning recovery.
   - If ft40/ft150 preserve the gap (equivalence holds) while QAT/pruning widen it, the
     compression operation is responsible and the mechanism story stands.
   - Intermediate (ft widens but significantly less than the compressed arm): both
     contribute; report the decomposition ΔḠ(compressed) = ΔḠ(ft) + residual.
2. Distillation (E1, kd-l0).
   - If kd-l0 preserves the gap like KD, the preservation is due to retraining the slim
     network with the full recipe, not to the teacher; the paper says so.
   - If kd-l0 widens the gap while KD preserves it, the dense teacher signal is
     responsible (consistent with Zhang et al., CVPR 2024), and the paper says so.
3. PTQ (E2). The INT8 claim in the abstract is stated separately for PTQ and QAT. If PTQ
   is uniform (equivalence) on a network, "INT8 widens the gap on every network" is
   removed.
4. Ratio (E2 bit-width sweep + E4b pruning seeds). "Not ratio" stays in the title only if,
   within each family, ΔḠ varies less across ratios than it differs between families
   (two-way decomposition of ΔḠ variance, family vs ratio, on n ≥ 3 seeds per cell).
   Otherwise the title is changed.
5. Pruning instability. Claimed only if a variance test (Levene, ETH3D D1 across seeds)
   rejects equal variance against the baseline at α = 0.05 on n = 5 seeds.
6. MSNet2D (E5). The prune30 outlier (+9.88) is reported as a method property only if at
   least one of the two new seeds gives ΔḠ > +5; otherwise as a single-run outlier.

## Addition 2026-12-11 (before any E1 result and before inspecting E2/E3 aggregates)
- Primary protocol for the revised paper: D1 on ALL valid pixels for every dataset
  (KITTI-val, ETH3D, Middlebury quarter resolution), mean over images, maxdisp 192.
  This unifies the occlusion convention (the original paper used non-occluded pixels for
  ETH3D only). Robustness checks reported in the supplement: non-occluded masks, the
  literature thresholds (ETH3D bad-1.0, Middlebury half-resolution bad-2.0), EPE, and the
  relative (log-ratio) scale.
- Confidence intervals: hierarchical bootstrap over seeds and scenes (2,000 resamples,
  paired), alongside the t-interval over seeds.
