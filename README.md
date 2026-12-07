<div align="center">

# SDS-MSA-Net

### Selective Deeply Supervised Multi-Scale Attention Network for Brain Tumor Segmentation

[![Paper](https://img.shields.io/badge/Paper-Sensors%202023-blue)](https://www.mdpi.com/1424-8220/23/4/2346)
[![DOI](https://img.shields.io/badge/DOI-10.3390%2Fs23042346-green)](https://doi.org/10.3390/s23042346)
[![Dataset](https://img.shields.io/badge/Dataset-BraTS%202020-orange)](https://www.med.upenn.edu/cbica/brats2020/)
[![Framework](https://img.shields.io/badge/TensorFlow-2.x-FF6F00?logo=tensorflow&logoColor=white)](https://www.tensorflow.org/)

**Azka Rehman, Muhammad Usman, Abdullah Shahid, Siddique Latif, Junaid Qadir**

</div>

---

## Overview

Manual segmentation of brain tumors is slow, tedious and prone to error, and accurately delineating the **enhancing** and **core** tumor regions is especially hard because tumors vary so much in texture, shape and structure.

**SDS-MSA-Net** is a fully automatic segmentation method that combines a multi-scale attention network with a new **Selective Deep Supervision (SDS)** training mechanism.

**Key ideas**

- **Multi-scale input**: a 3D stack of five consecutive MRI slices plus the central 2D slice, so the model keeps sequential (inter-slice) context.
- **Dual encoders**: a 3D encoder extracts global features and a 2D encoder extracts local features; bridge units fuse them at every scale.
- **Attention units** down-weight redundant features before they reach the decoder.
- **Selective Deep Supervision**: auxiliary heads upsample intermediate decoder features to predict the *whole*, *whole + enhancing* and *all* tumor regions at progressively deeper stages.

## Architecture

<p align="center">
  <img src="fig/architecture.png" alt="SDS-MSA-Net architecture" width="100%">
</p>

## Results on BraTS 2020

| Metric | Whole Tumor (WT) | Tumor Core (TC) | Enhancing Tumor (ET) |
|:--|:--:|:--:|:--:|
| Dice (%) | 90.24 ± 7.21 | 86.23 ± 10.58 | 80.64 ± 18.46 |
| Hausdorff 95 | 4.27 ± 9.56 | 6.32 ± 9.88 | 5.87 ± 22.13 |

*See the paper for the full comparison with prior methods and the ablation study.*

## Repository Structure

```
SDS-MSA-Net/
├── preprocess.py   # Crop, normalize and CLAHE-enhance BraTS FLAIR scans; build 3-region masks; save slices
├── train.py        # Data generator, SDS-MSA-Net model definition and training loop
└── fig/
    └── architecture.png   # Architecture diagram
```

## Getting Started

### 1. Requirements

```bash
pip install tensorflow nibabel numpy opencv-python scikit-image scikit-learn scipy matplotlib
```

### 2. Data

Download the [BraTS 2020](https://www.med.upenn.edu/cbica/brats2020/) training set and place it so the scans follow this layout:

```
BRATS_2020/
└── BraTS20_Training_XXX/
    ├── BraTS20_Training_XXX_flair.nii.gz
    └── BraTS20_Training_XXX_seg.nii.gz
```

### 3. Preprocessing

```bash
python preprocess.py
```

For each scan this:

1. Crops a 160 × 160 region centred on the brain.
2. Normalizes each slice and applies CLAHE contrast enhancement.
3. Converts BraTS labels into three nested binary masks: **whole tumor**, **tumor core** and **enhancing tumor**.
4. Saves 5-slice input stacks to `Preprocessed/Inps/` and matching masks to `Preprocessed/Outs/`.

> `preprocess.py` processes one example case (`019`) by default. Loop over the case IDs to process the full dataset.

### 4. Training

```bash
python train.py
```

Update the glob path in `train.py` (`/content/Preprocessed/Inps/*`) to point to your preprocessed data. The model takes two inputs, a `(5, 160, 160, 1)` slice stack and a `(160, 160, 1)` centre slice, and produces four outputs: three auxiliary SDS predictions and the final segmentation.

## Citation

If you find this work useful, please cite:

```bibtex
@article{rehman2023sdsmsanet,
  title   = {Selective Deeply Supervised Multi-Scale Attention Network for Brain Tumor Segmentation},
  author  = {Rehman, Azka and Usman, Muhammad and Shahid, Abdullah and Latif, Siddique and Qadir, Junaid},
  journal = {Sensors},
  volume  = {23},
  number  = {4},
  pages   = {2346},
  year    = {2023},
  doi     = {10.3390/s23042346}
}
```
