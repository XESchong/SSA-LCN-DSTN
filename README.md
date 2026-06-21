# SSA-LCN-DSTN

Code for the paper **"Reconstructing 3D Whole Heart Anatomy from Cardiovascular
Magnetic Resonance Imaging: A Modular Approach"**.

The project reconstructs a dense, topologically correct 3D whole-heart geometry
from the **sparse 2D slices** that cardiac magnetic resonance (CMR) typically
acquires (a stack of short-axis slices plus a few long-axis views). It is built
from three modules that can be chained together, plus a sparse-input variant of
the spatial transformer:

| Module | Name | Job |
| ------ | ---- | --- |
| **SSA** | Slice Shifting Algorithm | Corrects respiratory motion between slices (in-plane 2D translation). |
| **LCN** | Label Completion Network | A 3D U-Net that completes a sparse label volume into a dense label volume. |
| **DSTN** | Dense Spatial Transformer Network | Registers a dense atlas to a **dense** input; guarantees correct topology. |
| **SSTN** | Sparse Spatial Transformer Network | Same registration idea, but takes a **sparse** input directly. |


The main pipeline is **SSA-LCN-DSTN**. The paper also evaluates the other
combinations shown below: standalone **SSTN**, **SSA-SSTN**, standalone **LCN**,
**SSA-LCN**, **LCN-DSTN**, and the full **SSA-LCN-DSTN**.

```
 (1)  input ───────────SSTN───────────▶
 (2)  input ──SSA──▶ ───────SSTN──────▶
 (3)  input ───────────LCN───────────▶
 (4)  input ──SSA──▶ ───────LCN──────▶
 (5)  input ───────LCN──────▶ ──DSTN──▶
 (6)  input ──SSA──▶ ──LCN──▶ ──DSTN──▶ dense + topologically valid
```

---

## Table of contents

- [Pipeline overview](#pipeline-overview)
- [Repository layout](#repository-layout)
- [Installation](#installation)
- [Pretrained models](#pretrained-models)
- [Data format](#data-format)
- [How to run](#how-to-run)
- [Verified commands](#verified-commands)
- [Known issues / gotchas](#known-issues--gotchas)
- [Citation](#citation)
- [License](#license)

---

## Pipeline overview

The full **SSA → LCN → DSTN** chain (best configuration) runs through these
stages:

```
 Sparse 2D slices (DICOM / NIfTI)
        │  SSA.py           correct inter-slice respiratory motion (shifts 2D slices)
        ▼
 Motion-corrected 2D slices
        │  to_volume.py     stack 2D slices into a 3D sparse volume (160^3)
        ▼
 3D sparse volume
        │  oh_encoding.py   convert the label volume to 6 one-hot channels
        ▼
 One-hot sparse volume
        │  LCN.py           complete sparse → dense label volume (3D U-Net)
        ▼
 Dense volume (may have topology errors)
        │  STN.py (DSTN)    register atlas → fix topology
        ▼
 Dense, topologically valid label volume
        │  mesh/            patient-specific surface mesh  (code not yet uploaded)
        ▼
 Whole-heart surface mesh
```

The five foreground labels used throughout:

| Value | Structure |
| ----- | --------- |
| 1 | Left ventricle myocardium (LVM) |
| 2 | Left ventricle blood pool (LV) |
| 3 | Right ventricle blood pool (RV) |
| 4 | Right atrium (RA) |
| 5 | Left atrium (LA) |

(`0` is background; one-hot volumes therefore have 6 channels.)

---

## Repository layout

```
SSA-LCN-DSTN/
├── README.md                  ← you are here
├── LICENSE                    ← MIT
├── environment.yml            ← conda environment (name: ssa_lcn_dstn, Python 3.8)
│
├── SSA.py                     ← STAGE: motion correction (Slice Shifting Algorithm)
├── LCN.py                     ← STAGE: sparse→dense completion (Label Completion Network)
├── STN.py                     ← STAGE: atlas registration / topology fix (SSTN & DSTN)
│
├── to_volume.py               ← PREP: stack 2D slices into a 3D sparse volume (dicom/nifti modes)
├── oh_encoding.py             ← PREP: one-hot encode a label volume
├── cardiac_coordinate_system.py ← PREP: build the cardiac coordinate system from CT landmarks
├── syn_dicom_gen.py           ← PREP: generate the synthetic CMR DICOM dataset from CT
│
├── nets/                      ← network building blocks (imported by STN.py)
├── img/                       ← image / dataset I/O and processing (imported by STN.py)
├── utils/                     ← metrics & visualisation (imported by STN.py)
│
├── assets/
│   ├── pretrained/
│   │   ├── SSTN/              ← sparse-STN atlas image, atlas labelmap, config.json
│   │   └── DSTN/              ← dense-STN atlas image, atlas labelmap, config.json
│   │   (weights stn_50.pt and the LCN checkpoint are downloaded separately)
│   └── figures/              ← before/after SSA visualisations
│
├── data/
│   └── toy_data/case_1/      ← one synthetic case: 3 LAX (2/3/4-ch) + 9 SAX DICOMs
│
├── mesh/                      ← patient-specific mesh generation (CODE NOT YET UPLOADED)
├── paper/                     ← reference paper PDF
└── docs/                      ← MODULES.md, PIPELINE.md, DATA.md
```

---

## Installation

```bash
conda env create -f environment.yml
conda activate ssa_lcn_dstn
```

The environment pins **Python 3.8** and CUDA 12.1 / PyTorch builds. Python 3.8 is
required because `STN.py` depends on `attrdict`, which is incompatible with
Python ≥ 3.10 (see [Known issues](#known-issues--gotchas)).

---

## Pretrained models

The atlas images, atlas label maps and `config.json` for both STN variants ship
under `assets/pretrained/{SSTN,DSTN}/`. The **trained weights** are hosted
separately:

- **SSTN & DSTN weights** (`stn_50.pt`): https://drive.google.com/drive/folders/1HPrmC5K4nSPUX1n5qDmBEHkNTH4GPXzs?usp=sharing
- **LCN weights**: https://drive.google.com/file/d/10t4xQAuO0I69Czrt89-4ekJrP1POoVJ4/view?usp=drive_link

Place the STN weights next to the matching atlas files, e.g.
`assets/pretrained/DSTN/stn_50.pt`. `STN.py` defaults to that location (override
with `--weights`).

---

## Data format

- **Input slices:** 2D label maps, DICOM (`.dcm`) or NIfTI (`.nii.gz`). A case
  folder holds the SAX stack plus the LAX views; the bundled
  `data/toy_data/case_1/` has three LAX views (2/3/4-chamber) and nine SAX slices.
- The toy DICOM headers reuse a template from the publicly available
  [Sunnybrook Cardiac Data](https://www.cardiacatlas.org/sunnybrook-cardiac-data/).
- **Volumes** consumed by LCN / STN are `160 × 160 × 160` and **one-hot encoded**
  (6 channels). Produce them with `oh_encoding.py`.

See `docs/DATA.md` for details.

---

## How to run

Every script now has a command-line interface (`--help` on any of them). The
preprocessing scripts default to the bundled toy data so they run out of the box.

**Step 1 — Motion correction (SSA)** — shifts the 2D slices *in place*, so run on a copy
```bash
cp -r data/toy_data /tmp/ssa_run
python SSA.py --data /tmp/ssa_run --iters 5
```

**Step 2 — Build a sparse volume from the (motion-corrected) DICOM slices**
```bash
python to_volume.py --mode dicom --input /tmp/ssa_run --output out/sparse_3D
```

**Step 3 — One-hot encode** (point `--csv` at a file listing the volumes, one path per row)
```bash
python oh_encoding.py --csv out/sparse_list.csv --output out/sparse_oh
```

**Step 4 — Label completion (LCN)** — needs a CUDA GPU and the LCN weights
```bash
python LCN.py --model assets/pretrained/LCN/LCN_params.pth \
              --input_csv out/sparse_oh_list.csv \
              --csv_root . \
              --output out/LCN_output
```

**Step 5 — Atlas registration / topology fix (DSTN)** — needs `stn_50.pt`
```bash
python STN.py --config assets/pretrained/DSTN/config.json \
              --test out/dense_oh.csv --test_sparse out/dense_oh.csv \
              --atlas_image assets/pretrained/DSTN/atlas_image_final.nii.gz \
              --atlas_labelmap assets/pretrained/DSTN/atlas_labelmap_final.nii.gz \
              --weights assets/pretrained/DSTN/stn_50.pt \
              --out out/DSTN_output --model out/DSTN_output --mode3d
```
For the **SSTN** variant, point `--config`, `--atlas_image`, `--atlas_labelmap`
and `--weights` at `assets/pretrained/SSTN/` instead.

**Cardiac coordinate system from CT** (synthetic-data prep)
```bash
python cardiac_coordinate_system.py --input ct_labels/ \
       --output_new_affine out/ccs_new --output_id_affine out/ccs_id
```

See `docs/PIPELINE.md` for the end-to-end walkthrough and the other module
combinations.

---

## Citation

```bibtex
@inproceedings{xu2025improved,
  title     = {Improved 3D Whole Heart Geometry from Sparse CMR Slices},
  author    = {Xu, Yiyang and Xu, Hao and Sinclair, Matthew and Puyol-Ant{\'o}n, Esther
               and Niederer, Steven A. and Chiribiri, Amedeo and Williams, Steven E.
               and Williams, Michelle C. and Young, Alistair A.},
  booktitle = {Statistical Atlases and Computational Models of the Heart (STACOM 2024)},
  series    = {LNCS}, volume = {15448}, pages = {43--52}, year = {2025},
  publisher = {Springer}, doi = {10.1007/978-3-031-87756-8_5}
}
```

## License

Released under the [MIT License](LICENSE).
