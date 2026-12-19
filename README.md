# Class Imbalance in Deep Learning-Based Diabetic Retinopathy Grading

Comparative evaluation of unweighted and class-weighted ResNet-50 models for five-class diabetic retinopathy (DR) grading using the APTOS 2019 Blindness Detection dataset.

## Research question

Does class weighting improve the performance and probability reliability of deep-learning models for five-class diabetic retinopathy grading under class imbalance?

## Overview

This project compares two ImageNet-pretrained ResNet-50 models:

- **Unweighted model:** standard multi-class cross-entropy loss.
- **Class-weighted model:** cross-entropy loss with inverse-frequency class weights calculated from the training partition only.

Both models were independently initialised from ImageNet-pretrained weights and trained using the same architecture, image preprocessing, optimiser and training configuration, apart from the loss weighting.

The five grading categories are:

| Label | DR grade |
|---:|---|
| 0 | No DR |
| 1 | Mild |
| 2 | Moderate |
| 3 | Severe |
| 4 | Proliferative DR |

## Dataset and data preparation

The study uses the labelled training images from the [APTOS 2019 Blindness Detection competition](https://www.kaggle.com/competitions/aptos2019-blindness-detection).

The original labelled set contained 3,662 images. An exact-duplicate audit based on SHA-256 hashes identified 123 duplicate groups involving 251 records. Thirty groups contained conflicting labels; all 62 records in those groups were excluded. For the 93 consistently labelled duplicate groups, one representative per image was retained and 96 redundant records were removed.

The resulting analytical dataset contained **3,504 unique, consistently labelled images**:

| DR grade | Images | Percentage |
|---|---:|---:|
| No DR | 1,796 | 51.26% |
| Mild | 338 | 9.65% |
| Moderate | 922 | 26.31% |
| Severe | 177 | 5.05% |
| Proliferative DR | 271 | 7.73% |
| **Total** | **3,504** | **100%** |

The cleaned data were divided using a stratified 70:15:15 split (random state 42):

- Training: 2,452 images
- Validation: 526 images
- Internal test: 526 images

Exact image-hash overlap across the three partitions was checked and none was found. The audit also identified 138 exact image matches between the cleaned labelled training set and the competition's official test directory. These labelled records were retained; the official test set was not used for model selection or internal evaluation.

**The retinal images are not included in this repository.** Obtain the dataset from its original competition source and comply with its terms of use.

## Modelling

- Architecture: ResNet-50, ImageNet pretrained, fully fine-tuned.
- Input size: 224 × 224 pixels.
- Optimiser: AdamW.
- Learning rate: 1e-4.
- Weight decay: 1e-4.
- Batch size: 16.
- Maximum epochs: 15.
- Early stopping patience: 5 epochs.
- Learning-rate scheduler: ReduceLROnPlateau.
- Checkpoint selection: validation macro-F1.
- Loss: standard cross-entropy versus class-weighted cross-entropy.

Training augmentation comprised random horizontal flipping and random rotation (±10 degrees). Validation and test images used deterministic resizing and ImageNet normalisation.

Class weights were computed from the training partition using:

\[
w_c = \frac{N}{K n_c},
\]

where \(N\) is the number of training observations, \(K\) is the number of classes, and \(n_c\) is the training count for class \(c\).

## Main internal test results

The following results are from one held-out internal test partition (n = 526). The model checkpoints were selected using validation macro-F1, not internal test performance.

| Metric | Unweighted | Class-weighted |
|---|---:|---:|
| Accuracy | 0.8422 | 0.8213 |
| Macro-F1 | 0.6969 | 0.6786 |
| Balanced accuracy | 0.6748 | 0.6848 |
| Quadratic weighted kappa | 0.9022 | 0.9044 |
| Macro one-vs-rest ROC-AUC | 0.9478 | 0.9326 |
| Multiclass Brier score | 0.2403 | 0.2818 |

The class-weighted model increased recall for proliferative DR (0.6750 versus 0.5000), while its recall for moderate DR was lower (0.7246 versus 0.8768). The unweighted model had lower Brier scores and lower class-wise expected calibration errors in this evaluation.

These findings indicate a trade-off rather than a consistent improvement from class weighting. They should be interpreted cautiously: each condition was evaluated in a single training run and on one internal split.

## Repository contents

The repository is being organised around the following materials:

- `notebooks/`: data audit, preprocessing, model development and evaluation notebooks.
- `src/`: reusable dataset, model, training and evaluation code.
- `results/`: figures and result tables.
- `docs/`: methodological details and reproducibility notes.
- `reports/`: project report.

Files will be added as the final project artefacts are prepared and checked. The structure above describes the intended organisation; it does not imply that every item is already present.

## Reproducibility and limitations

This is an exploratory model-comparison study, not a clinical validation or deployment study.

Key limitations include:

1. Only one training run per modelling condition and one internal train/validation/test split were used. Training stochasticity was not controlled consistently, so small differences should not be interpreted as definitive effects of class weighting.
2. The dataset does not provide patient identifiers for enforcing patient-level separation.
3. Direct resizing to a square input may alter image aspect ratios.
4. Only one architecture and one class-weighting strategy were evaluated.
5. There was no external validation.
6. Calibration summaries, including expected calibration error, depend on binning choices and should be interpreted descriptively.
7. Grad-CAM outputs are qualitative and do not establish lesion localisation or clinical validity.

See [the methodology notes](docs/methodology.md) for further details.

## Environment

The experiments were run with PyTorch 2.10.0+cu128 and torchvision 0.25.0+cu128 on an NVIDIA GeForce RTX 4050 Laptop GPU. CUDA availability and compatible PyTorch builds depend on the local system.

Install the Python dependencies with:

```bash
pip install -r requirements.txt
```

Install a PyTorch/torchvision build compatible with your CUDA driver and hardware using the [official PyTorch installation selector](https://pytorch.org/get-started/locally/).

## Citation

If you use this repository, please cite the project report once its bibliographic details are finalised. The dataset should be cited and used according to the original APTOS 2019 competition terms.

## Author

**Israel Oluwamayomikun Alabi**

GitHub: [@israel-alabi1](https://github.com/israel-alabi1)
