########################################################################################################################
# one-hot encoding offline
#
# Converts single-channel label volumes into one-hot (multi-channel) volumes, the
# input format expected by LCN and STN.
#
# Command line:
#   python oh_encoding.py --csv path/to/list.csv --output out/oh [--sigma 0]
# where the csv lists one label-volume path per row (first column).
########################################################################################################################
import os
import argparse

import numpy as np
import pandas as pd
import SimpleITK as sitk
from scipy.ndimage import gaussian_filter
from tqdm import tqdm


def one_hot_labelmap_with_mask(labelmap, smoothing_sigma=0, file_name=None, save_path=None):
    """Converts a single channel labelmap to a one-hot labelmap."""

    lab_array = sitk.GetArrayFromImage(labelmap)
    labels = np.unique(lab_array)
    labels.sort()

    labelmap_size = list(labelmap.GetSize()[::-1])
    labelmap_size.append(labels.size)

    lab_array_one_hot = np.zeros(labelmap_size).astype(float)
    for idx, lab in enumerate(labels):
        if smoothing_sigma > 0:
            lab_array_one_hot[..., idx] = gaussian_filter((lab_array == lab).astype(float), sigma=smoothing_sigma, mode='nearest')
        else:
            lab_array_one_hot[..., idx] = lab_array == lab

    labelmap_one_hot = sitk.GetImageFromArray(lab_array_one_hot, isVector=True)
    labelmap_one_hot.CopyInformation(labelmap)
    sitk.WriteImage(labelmap_one_hot, os.path.join(save_path, file_name))

    return labelmap_one_hot


def encode_csv(csv_path, output_path, smoothing_sigma=0):
    """One-hot encode every label volume listed in csv_path (first column)."""
    os.makedirs(output_path, exist_ok=True)
    label_data_path = pd.read_csv(csv_path)

    for i in tqdm(range(len(label_data_path))):
        img_fname = os.path.basename(label_data_path.iloc[i, 0])
        labelmap = sitk.ReadImage(label_data_path.iloc[i, 0], sitk.sitkInt64)
        labelmap.SetDirection((1, 0, 0, 0, 1, 0, 0, 0, 1))
        labelmap_new = sitk.Cast(
            one_hot_labelmap_with_mask(labelmap, smoothing_sigma=smoothing_sigma, file_name=img_fname,
                                       save_path=output_path),
            sitk.sitkVectorFloat32)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Offline one-hot encoding of label volumes')
    parser.add_argument('--csv', required=True, help='csv listing label-volume paths (first column)')
    parser.add_argument('--output', required=True, help='output folder for one-hot volumes')
    parser.add_argument('--sigma', type=float, default=0, help='Gaussian smoothing sigma (0 = none)')
    args = parser.parse_args()
    encode_csv(args.csv, args.output, args.sigma)
