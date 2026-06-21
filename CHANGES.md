# CHANGES

Full report of every change made while renaming the project to **SSA-LCN-DSTN**
and making each script runnable. Grouped by file. Nothing was deleted from the
science; changes are renames, dead-code removal, bug fixes, and turning hardcoded
paths into command-line arguments.

---

## Project-wide rename

- Project / root folder: `STACOM2024` → **`SSA-LCN-DSTN`**.
- The label network is renamed **LTN → LCN** everywhere (file, identifiers in
  paths, comments, docs): *Label Transformer/Transfer Network (LTN)* →
  **Label Completion Network (LCN)**.
- README, `docs/`, and the conda env name updated to the new title and the paper
  *"Reconstructing 3D Whole Heart Anatomy from Cardiovascular Magnetic Resonance
  Imaging: A Modular Approach"*.

---

## `LTN.py` → `LCN.py`  (renamed file)

Safe to rename: no other file imports it (`grep` for `import LTN` / `from LTN`
returns nothing).

- **Added** a module docstring describing the LCN and its CLI.
- **Removed unused / dead imports:** `#from skimage.measure import centroid`
  (commented), a duplicate `import random`, `from PIL import Image` (unused —
  confirmed no `PIL`/`Image(` use), `#from bbk_simu_online import io_gen`
  (commented), and a duplicate `from tqdm import tqdm`.
- **Added** `import argparse`.
- **Renamed** in path strings: `SSA_LTN_…` → `SSA_LCN_…`,
  `Label Transfer Network (LTN)` → `Label Completion Network (LCN)`,
  `LTN_params.pth` → `LCN_params.pth`, `LTN_output` → `LCN_output`,
  `loss_plot_LTN_…` → `loss_plot_LCN_…`.
- **Refactored `eval_model()`** into `eval_model(model_file, input_csv, csv_root,
  output_dir)` and added an `if __name__ == '__main__'` argparse block
  (`--model`, `--input_csv`, `--csv_root`, `--output`). The three "Modify here"
  hardcoded paths are now CLI arguments. Device now auto-selects
  (`cuda` if available, else `cpu`), uses `map_location`, and creates the output
  dir. **Removed** the bare top-level `eval_model()` call (it ran on import).
- **Left as-is:** the `UNet3d` architecture, `train_model` (still GPU-only with
  hardcoded training paths), `loss_eval` plotting logic.

## `SSA.py`

- `__main__` only: replaced the hardcoded `path_data = '/media/yx22/...'` with an
  argparse interface (`--data`, default `data/toy_data`; `--iters`, default 5).
  No change to the algorithm or any function.

## `to_volume.py`  (restructured)

The original ran **two** unguarded top-level blocks back to back (a DICOM→volume
block and a second "real data" NIfTI block), with the second block re-importing
everything. As written, `python to_volume.py` executed both and crashed on the
placeholder paths.

- **Split** the two blocks into functions `build_from_dicom(...)` and
  `build_from_nifti(...)`; kept helpers `getLargestCC` and `landmark_gen`.
- **Removed** the duplicated import block between the two halves.
- **Added** an argparse `__main__` (`--mode {dicom,nifti}`, `--input`,
  `--output`, `--output_new_affine`) that runs exactly one mode.
- **Numerics unchanged** — the resampling/affine math is identical; only the
  surrounding structure changed. Verified on the toy data (see below).

## `oh_encoding.py`  (restructured)

- **Bug fix:** `gaussian_filter` was used but never imported — added
  `from scipy.ndimage import gaussian_filter` (the smoothing path would have
  crashed with `--sigma > 0`).
- **Wrapped** the top-level loop into `encode_csv(csv_path, output_path,
  smoothing_sigma)` plus an argparse `__main__` (`--csv`, `--output`, `--sigma`).
  The hardcoded csv/output paths are now CLI args. `one_hot_labelmap_with_mask`
  is unchanged.

## `cardiac_coordinate_system.py`

- **Bug fix:** broken import `from motion_correction_function import extract_info`
  → `from SSA import extract_info` (the file could not import before).
- **Wrapped** the top-level procedural block into
  `resample_to_cardiac_space(data_path, output_path_new_aff, output_path_id_aff,
  output_size)` plus an argparse `__main__` (`--input`, `--output_new_affine`,
  `--output_id_affine`, `--output_size`). `landmark_gen` is unchanged.

## `STN.py`

- **Default `--config`** changed from `Dense Spatial Transformer Network
  (DSTN)/config.json` to `assets/pretrained/DSTN/config.json` (matches the new
  layout).
- **Added CLI args** `--atlas_image`, `--atlas_labelmap`, `--weights`
  (defaults under `assets/pretrained/DSTN/`).
- **Replaced** the three hardcoded `/media/yx22/...` atlas/weight reads in
  `pred()` with `args.atlas_image` / `args.atlas_labelmap` / `args.weights`.
- **Left as-is:** training-data CSV defaults and the `attrdict` usage.

## `syn_dicom_gen.py`

- **Added a NOTE comment** at the import of `apply_affine_transformation_data`.
  No logic changed. **This script is not runnable as uploaded** — see below.

## `environment.yml`

- `name: env_mri_s2d` → `name: ssa_lcn_dstn`. No package changes.

## New folders / files

- `mesh/README.md` — placeholder for the patient-specific mesh-generation stage
  (code not yet uploaded).
- `paper/` — `README.md` + the conference-paper PDF (predecessor reference).
- `assets/pretrained/LCN/README.md` — where to put the downloaded LCN checkpoint.
- `README.md`, `docs/MODULES.md`, `docs/PIPELINE.md`, `docs/DATA.md` — rewritten
  for the SSA-LCN-DSTN naming, the six module combinations, and the new CLIs.
- `CHANGES.md` — this file.

---

## Runnability verification (requirement 1)

Tested in a CPU sandbox (PyTorch 2.x CPU, pydicom/nibabel/SimpleITK installed)
against `data/toy_data/case_1`.

| Script | How verified | Result |
| ------ | ------------ | ------ |
| `to_volume.py` | ran `--mode dicom` on toy data | ✅ `160³` volume, labels {0,1,2,3,4,5}, ~134k non-zero voxels |
| `oh_encoding.py` | ran on that volume | ✅ 6-channel one-hot, per-voxel channel sum = 1 |
| `SSA.py` | ran `--iters 2` on a copy of toy data | ✅ shifts found in iter 1, collapse toward `(0,0)` in iter 2 → converges |
| `LCN.py` | `--help`; CPU forward pass of `UNet3d(6→6)` on a 32³ tensor | ✅ CLI valid; forward pass shape-correct (full inference needs GPU + weights) |
| `STN.py` | `--help` + import chain (with `attrdict` available) | ✅ CLI valid incl. new args (full inference needs Python 3.8 + GPU + weights) |
| `cardiac_coordinate_system.py` | `--help`, import | ✅ import fixed, CLI valid (running needs CT data) |
| `syn_dicom_gen.py` | import | ❌ blocked — see below |

### Things you still need to supply / know

1. **`syn_dicom_gen.py` is missing a helper.** It calls
   `apply_affine_transformation_data(array, direction)` in 7 places, imported
   from `SSA`, but that function exists nowhere in the upload. It is an in-memory
   array shift — different from `SSA.apply_affine_transformation`, which rewrites a
   DICOM/NIfTI file on disk — and originally lived in
   `motion_correction_function.py`. **It was not reimplemented** (doing so blind
   would risk wrong results). Provide that function to run the script.
2. **`STN.py` needs Python 3.8.** Its `attrdict` dependency uses
   `from collections import Mapping`, removed in Python ≥ 3.10. Use the pinned
   `environment.yml`, or the maintained fork `attrdict3`.
3. **Training paths remain hardcoded** in `LCN.train_model` and the `STN.py`
   training CSV defaults (`/media/yx22/...`). Inference paths are now CLI args;
   training paths are not. Edit them if you retrain.
4. **`mesh/` is an empty placeholder** until the mesh code is added.
