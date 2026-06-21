# Data

## `toy_data/case_1/`

One synthetic CMR case for trying the pipeline end to end:

- 3 long-axis views: `case_1_LAX_2ch.dcm`, `case_1_LAX_3ch.dcm`, `case_1_LAX_4ch.dcm`
- 9 short-axis slices: `case_1_SAX_2.dcm` … `case_1_SAX_10.dcm`

The DICOM headers reuse a template from the publicly available
[Sunnybrook Cardiac Data](https://www.cardiacatlas.org/sunnybrook-cardiac-data/).

Point `SSA.py` (motion correction, first) and then `to_volume.py` (volume
building) at this folder to test those steps. See `../docs/DATA.md` for the label
convention and volume format.
