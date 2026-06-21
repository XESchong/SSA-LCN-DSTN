# Pretrained STN assets

Atlas image, atlas label map and `config.json` for each Spatial Transformer
Network variant:

- `SSTN/` — Sparse Spatial Transformer Network (sparse volume input)
- `DSTN/` — Dense Spatial Transformer Network (dense volume input)

The trained weights `stn_50.pt` are **not** stored here (too large). Download
them and drop them into the matching folder:

- SSTN & DSTN weights: https://drive.google.com/drive/folders/1HPrmC5K4nSPUX1n5qDmBEHkNTH4GPXzs?usp=sharing

After downloading you should have e.g. `DSTN/stn_50.pt` alongside the atlas
files. Then point the paths inside `STN.py` (the `pred` function) at these files.
