# Pipeline walkthrough

How the modules chain together, and how to run each module combination from the
paper. Labels throughout: `0` background, `1` LVM, `2` LV, `3` RV, `4` RA, `5` LA
(one-hot volumes therefore have 6 channels).

---

## Full pipeline: SSA → LCN → DSTN

```
2D slices ─▶ SSA ─▶ to_volume ─▶ oh_encoding ─▶ LCN ─▶ DSTN ─▶ (mesh)
            (motion) (3D sparse)  (6-ch one-hot)  (dense)(topology)
```

> **SSA comes first, on the 2D slices.** It shifts each slice's pixels in place,
> so it must run before the slices are stacked. `to_volume.py` then builds the 3D
> sparse volume from the *motion-corrected* slices.

1. **Slice Shifting Algorithm (motion correction)** — operates on the 2D slice
   files, so run on a copy:
   ```bash
   cp -r data/toy_data /tmp/ssa_run
   python SSA.py --data /tmp/ssa_run --iters 5
   ```
   Iteration 1 finds real per-slice shifts; later iterations converge toward
   `(0, 0)`.

2. **Stack slices into a sparse 3D volume** (point `--input` at the corrected slices)
   ```bash
   python to_volume.py --mode dicom --input /tmp/ssa_run --output out/sparse_3D
   ```
   Each 2D slice is resampled into a `160³` grid by its affine matrix and combined
   by elementwise maximum.

3. **One-hot encode**
   ```bash
   # list the volumes (one path per row) into a csv first, then:
   python oh_encoding.py --csv out/sparse_list.csv --output out/sparse_oh
   ```

4. **Label Completion Network (sparse → dense)** — GPU + weights:
   ```bash
   python LCN.py --model assets/pretrained/LCN/LCN_params.pth \
                 --input_csv out/sparse_oh_list.csv --csv_root . \
                 --output out/LCN_output
   ```

5. **Dense Spatial Transformer Network (topology fix)** — GPU + weights:
   ```bash
   python STN.py --config assets/pretrained/DSTN/config.json \
                 --test out/dense_oh.csv --test_sparse out/dense_oh.csv \
                 --atlas_image assets/pretrained/DSTN/atlas_image_final.nii.gz \
                 --atlas_labelmap assets/pretrained/DSTN/atlas_labelmap_final.nii.gz \
                 --weights assets/pretrained/DSTN/stn_50.pt \
                 --out out/DSTN_output --model out/DSTN_output --mode3d
   ```

6. **Mesh** — `mesh/` (code not yet uploaded) turns the dense DSTN output into a
   patient-specific surface mesh.

---

## The other combinations (paper)

The paper evaluates these configurations (see figure (c) in the paper):

| # | Combination | Path |
| - | ----------- | ---- |
| 1 | **SSA-LCN-DSTN** | slices → SSA → LCN → DSTN |
| 2 | **SSTN** (standalone) | sparse input → SSTN |
| 3 | **SSA-SSTN** | slices → SSA → SSTN |
| 4 | **LCN-DSTN** | sparse input → LCN → DSTN |
| 5 | **SSA-LCN** | slices → SSA → LCN |
| 6 | **LCN** (standalone) | sparse input → LCN |

- **SSTN vs DSTN.** `STN.py` runs both: point `--config` / `--atlas_image` /
  `--atlas_labelmap` / `--weights` at `assets/pretrained/SSTN/` for the sparse
  variant, or `assets/pretrained/DSTN/` for the dense variant.
- **With / without SSA.** Drop the SSA step to get the "without SSA" rows.
- **LCN with / without DSTN.** Stop after LCN for the standalone label result; add
  DSTN to enforce topology.

---

## Two evaluation datasets (paper)

1. **Synthetic CMR from SCOT-HEART CT.** CT segmentations are placed in a cardiac
   coordinate system (`cardiac_coordinate_system.py`) and sliced into synthetic
   CMR DICOMs (`syn_dicom_gen.py`), giving dense CT ground truth for dense-prediction
   evaluation. The DSTN meshes are benchmarked against **CDTTK**.
2. **Real CMR from UK Biobank.** Evaluated leave-one-out (no dense ground truth).
   Mesh quality is compared against **CDTTK** and **HybridVNet**.

---

## Synthetic-data preparation chain (CT → synthetic CMR)

```
CT segmentation
   │ cardiac_coordinate_system.py   place CT into cardiac coordinate space
   ▼
CT in cardiac space
   │ syn_dicom_gen.py               slice into SAX/LAX + add simulated motion  (needs the missing helper)
   ▼
Synthetic CMR DICOMs  ──▶ feeds back into the main pipeline above
```
