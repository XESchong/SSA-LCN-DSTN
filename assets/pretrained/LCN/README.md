# LCN pretrained weights

The Label Completion Network checkpoint (`LCN_params.pth`) is **not** stored in
the repo. Download it and place it here:

- LCN weights: https://drive.google.com/file/d/10t4xQAuO0I69Czrt89-4ekJrP1POoVJ4/view?usp=drive_link

Then run inference with:

    python LCN.py --model assets/pretrained/LCN/LCN_params.pth \
                  --input_csv <one-hot sparse list>.csv --csv_root . \
                  --output out/LCN_output
