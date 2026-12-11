# Vendored network implementations

| Folder | Source | Commit | Model definition | Licence |
|---|---|---|---|---|
| `anynet/` | https://github.com/mileyan/AnyNet | 83badc7 | `models/anynet.py` | MIT |
| `stereonet-x/` | https://github.com/meteorshowers/X-StereoLab | a4010bd | `disparity/models/stereonet_disp.py` | MIT |
| `mobilestereonet/` | https://github.com/cogsys-tuebingen/mobilestereonet | 3c2931a | `models/MSNet2D.py` | Apache-2.0 |

All three are built through `build_model(name)` in `adapters.py` (`anynet`, `stereonet`,
`mobilestereonet2d`), which adds ImageNet normalization, padding to a multiple of 32 and
selection of the final disparity output.

- AnyNet runs with `with_spn=False` (the SPN module is a custom CUDA extension).
- StereoNet-X is a reimplementation without official weights; it is pretrained here on the
  FlyingThings3D subset.
- MobileStereoNet is used in its 2D variant only, starting from the authors' SceneFlow checkpoint.

AnyNet and MobileStereoNet both expose a top-level `models` package, so each network must be
used in its own Python process.
