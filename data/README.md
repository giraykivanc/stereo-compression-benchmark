# Datasets

The datasets are not included. Download them from the official sources (some require
registration) and arrange them as below, under `data/`.

## KITTI 2015 → `data/kitti2015/`

From https://www.cvlibs.net/datasets/kitti/eval_scene_flow.php?benchmark=stereo:

```
data/kitti2015/training/image_2/000000_10.png
data/kitti2015/training/image_3/000000_10.png
data/kitti2015/training/disp_occ_0/000000_10.png
data/kitti2015/training/disp_noc_0/000000_10.png
```

Split: scenes 000–159 for training, 160–199 for validation (KITTI-val).

## ETH3D two-view, low-res training set → `data/ETH3D/two_view_training/`

From https://www.eth3d.net/datasets (two-view training images and ground truth), merged per scene:

```
data/ETH3D/two_view_training/<scene>/{im0.png, im1.png, disp0GT.pfm, mask0nocc.png}
```

Evaluation only (27 scenes).

## Middlebury 2014, quarter resolution → `data/middlebury2014Q/`

From https://vision.middlebury.edu/stereo/data/scenes2014/ (quarter-size training scenes with ground truth):

```
data/middlebury2014Q/<scene>/{im0.png, im1.png, disp0GT.pfm, mask0nocc.png}
```

Evaluation only (15 scenes).

The half-resolution scenes (`data/middlebury2014H/`, same layout) are used only for the
protocol check of Supplementary Table S1; `src.eval_full` skips them if absent.

## KITTI 2012 → `data/kitti2012/`

From https://www.cvlibs.net/datasets/kitti/eval_stereo_flow.php?benchmark=stereo (stereo/flow
training set):

```
data/kitti2012/training/colored_0/000000_10.png
data/kitti2012/training/colored_1/000000_10.png
data/kitti2012/training/disp_occ/000000_10.png
data/kitti2012/training/disp_noc/000000_10.png
```

Evaluation only (194 scenes; near-domain test). `src.eval_full` skips it if absent.

## FlyingThings3D subset (SceneFlow) → `data/FlyingThings3D_subset/`

Used to pretrain AnyNet, StereoNet-X and the distillation students. From
https://lmb.informatik.uni-freiburg.de/resources/datasets/SceneFlowDatasets.en.html
download the FlyingThings3D **subset** clean-pass images and disparity, and extract both
archives into `data/` (they share the top-level folder):

```
data/FlyingThings3D_subset/train/image_clean/{left,right}/*.png
data/FlyingThings3D_subset/train/disparity/{left,right}/*.pfm
data/FlyingThings3D_subset/val/image_clean/{left,right}/*.png
data/FlyingThings3D_subset/val/disparity/{left,right}/*.pfm
```

## MobileStereoNet-2D SceneFlow checkpoint → `checkpoints/mobilestereonet/MSNet2D_SF.ckpt`

Linked from the README of https://github.com/cogsys-tuebingen/mobilestereonet.
Third-party weights, not redistributed here. The file used in the paper has SHA-256
`0c8174aeee1d40b4bc6fd9360311e7ab073d7c78231839dfeb308d33c1e410b8` (28,839,498 bytes).
