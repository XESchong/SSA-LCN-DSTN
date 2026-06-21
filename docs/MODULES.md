# Module reference

## Pipeline stages

### `SSA.py` — Slice Shifting Algorithm (motion correction)
Iterative, segmentation-based respiratory-motion correction. For each slice it
estimates the in-plane 2D translation that best aligns the slice with the overlap
of the other slices, starting from the long-axis slice (max 5 iterations,
~3 to converge). Shifts are applied **in place** to the slice files.

CLI: `python SSA.py --data <case_folder> --iters 5`

### `LCN.py` — Label Completion Network (sparse → dense completion)
A 3D U-Net (`UNet3d`) that completes a sparse one-hot label volume into a dense
one, trained with MSE loss. (Previously named LTN.)

CLI (inference): `python LCN.py --model <ckpt.pth> --input_csv <list.csv> --csv_root . --output <dir>`

- `class UNet3d` — encoder/decoder with skip connections; 6-channel in/out.
- `eval_model(model_file, input_csv, csv_root, output_dir)` — inference (device
  auto-selects CUDA if available, else CPU).
- `train_model(...)` — training loop.
- `loss_eval()` — plots saved train/val loss curves.

### `STN.py` — Spatial Transformer Network (atlas registration / topology fix)
Atlas-ISTN-derived registration of a dense atlas onto the input, producing
forward/inverse deformation fields and a topologically valid result. Two variants:
**SSTN** (sparse input) and **DSTN** (dense input, e.g. an LCN prediction).

CLI: `python STN.py --config <config.json> --test <csv> --test_sparse <csv> --atlas_image <nii> --atlas_labelmap <nii> --weights <pt> --out <dir> --model <dir> --mode3d`

- `train(args)` / `pred(args)` — training and inference.
- Atlas image, atlas labelmap and weights are CLI args (`--atlas_image`,
  `--atlas_labelmap`, `--weights`); they default to `assets/pretrained/DSTN/`.
- Imports building blocks from `nets/`, `img/`, `utils/`.

---

## Preprocessing & data generation

### `to_volume.py`
Stacks 2D slices of each case into a `160³` sparse volume. Two modes:
- `dicom` — DICOM slices on an identity grid (use for the toy data).
- `nifti` — NIfTI slices on the landmark-defined cardiac grid (real data); uses
  `landmark_gen` / `getLargestCC`.

CLI: `python to_volume.py --mode {dicom,nifti} --input <cases> --output <dir> [--output_new_affine <dir>]`

### `oh_encoding.py`
Offline one-hot encoding (one channel per label, background included → 6
channels), the input format LCN/STN expect. Optional Gaussian smoothing per
channel.

CLI: `python oh_encoding.py --csv <list.csv> --output <dir> [--sigma 0]`

### `cardiac_coordinate_system.py`
Builds the cardiac coordinate system from a dense CT segmentation: locates
landmarks (apex, mitral/tricuspid valve centres, LV/RV centres, centre of heart)
via `landmark_gen`, then resamples the CT into that space.

CLI: `python cardiac_coordinate_system.py --input <ct_labels> --output_new_affine <dir> --output_id_affine <dir>`

### `syn_dicom_gen.py`
Generates the synthetic CMR DICOM dataset from dense CT: slices the volume along
SAX/LAX planes, injects random slice shifts and simulated respiratory motion, and
writes DICOM files. `gen_dicom(...)` is the main entry point.

---

## `nets/` — network building blocks (imported by `STN.py`)
| File | Contents |
| ---- | -------- |
| `stn.py` | `FullSTN2D` / `FullSTN3D` spatial transformer networks + deformation logic. |
| `convnet.py` | `UNet2D` used inside the registration framework. |
| `gauss_conv.py` | `GaussianSmoothing` 2D/3D layer. |

## `img/` — image & dataset I/O (imported by `STN.py`)
| File | Contents |
| ---- | -------- |
| `processing.py` | normalisation, resampling, one-hot helpers, distance maps. |
| `transforms.py` | `Resampler` / `Normalizer` transform wrappers. |
| `datasets_disk.py` | `ImageSegmentationOneHotDatasetFromDisk` torch Dataset. |

## `utils/` — metrics & visualisation (imported by `STN.py`)
| File | Contents |
| ---- | -------- |
| `metrics.py` | Dice, Hausdorff distance, training `Logger`. |
| `tensorboard_helpers.py` | volume-to-image helpers for TensorBoard. |
| `vis_helpers.py` | grid-image / deformation-field visualisation. |

## `mesh/`
Placeholder for the patient-specific mesh-generation stage (code not yet
uploaded). Consumes the dense DSTN output, produces surface meshes.
