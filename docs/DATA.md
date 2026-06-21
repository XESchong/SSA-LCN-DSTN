# Data

## Label convention

| Value | Structure |
| ----- | --------- |
| 0 | background |
| 1 | left ventricle myocardium (LVM) |
| 2 | left ventricle blood pool (LV) |
| 3 | right ventricle blood pool (RV) |
| 4 | right atrium (RA) |
| 5 | left atrium (LA) |

One-hot encoded volumes have **6 channels** (background + 5 structures).

## Bundled toy data

```
data/toy_data/case_1/
├── case_1_LAX_2ch.dcm     ← long-axis 2-chamber
├── case_1_LAX_3ch.dcm     ← long-axis 3-chamber
├── case_1_LAX_4ch.dcm     ← long-axis 4-chamber
├── case_1_SAX_2.dcm … case_1_SAX_10.dcm   ← 9 short-axis slices
```

One synthetic case: a stack of 2D **label-map** slices (not greyscale MR), stored
as DICOM. The DICOM headers reuse a template from the publicly available
[Sunnybrook Cardiac Data](https://www.cardiacatlas.org/sunnybrook-cardiac-data/),
so geometry fields (`ImageOrientationPatient`, `ImagePositionPatient`,
`SliceThickness`) are valid and the affine-based resampling in `to_volume.py` and
`SSA.py` works.

This case is enough to exercise the preprocessing chain end to end:

```bash
python to_volume.py --mode dicom --input data/toy_data --output out/sparse_3D
# -> out/sparse_3D/case_1.nii.gz, a 160^3 volume with labels 0..5
```

## Volume format consumed by LCN / STN

- shape `160 × 160 × 160`
- one-hot, 6 channels (use `oh_encoding.py`)
- saved as NIfTI (`.nii.gz`)

## Full datasets (not included)

The paper uses two datasets, neither of which ships here:

1. **Synthetic CMR** generated from the **SCOT-HEART CT** dataset using cardiac
   landmarks (prepared by `cardiac_coordinate_system.py` + `syn_dicom_gen.py`).
2. **Real CMR** from the **UK Biobank**.

Provide your own cases in the same per-case folder layout as `data/toy_data/`.
