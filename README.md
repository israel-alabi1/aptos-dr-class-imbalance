# Class Imbalance in Deep Learning-Based Diabetic Retinopathy Grading

Comparative evaluation of unweighted and class-weighted ResNet-50 models for five-class diabetic retinopathy (DR) grading using the APTOS 2019 Blindness Detection dataset.

## Research question

Does class weighting improve the performance and probability reliability of deep-learning models for five-class diabetic retinopathy grading under class imbalance?

## Project overview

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

## Notebooks

The notebooks provide the main workflow, from data inspection to model evaluation:

1. **[Dataset inspection and audit](notebooks/01_dataset_inspection.ipynb)** — inspects the APTOS data, examines class distribution, identifies exact duplicate images using SHA-256 hashes, handles conflicting duplicate labels, and creates stratified training, validation and internal test partitions.
2. **[Preprocessing and visualisation](notebooks/02_preprocessing_and_visualisation.ipynb)** — explores image dimensions and visual characteristics and documents the preprocessing and augmentation pipeline.
3. **[Model development and evaluation](notebooks/03_model_development.ipynb)** — trains the unweighted and class-weighted ResNet-50 models, compares validation and internal test performance, evaluates discrimination and probability scores, and produces qualitative Grad-CAM visualisations.

Run the notebooks in numerical order. Notebook 1 creates the split CSV files used by notebooks 2 and 3. The notebooks look for the dataset and generated split files in the project root or its parent directory.

## Dataset and data preparation

The study uses the labelled training images from the [APTOS 2019 Blindness Detection competition](https://www.kaggle.com/competitions/aptos2019-blindness-detection). Download the data from the competition source and extract the files so that the project directory has this structure:

```text
aptos-dr-class-imbalance/
├── train.csv
├── test.csv
├── train_images/
├── test_images/
├── notebooks/
├── docs/
├── README.md
└── requirements.txt
```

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

**The retinal images and dataset CSV files are not included in this repository.** Obtain the dataset from its original competition source and comply with its terms of use.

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

## Repository structure

```text
.
├── docs/
│   └── methodology.md
├── notebooks/
│   ├── 01_dataset_inspection.ipynb
│   ├── 02_preprocessing_and_visualisation.ipynb
│   └── 03_model_development.ipynb
├── .gitignore
├── LICENSE
├── README.md
└── requirements.txt
```

The notebooks generate local split files, intermediate metric tables and model checkpoints when run. Dataset files, generated split manifests and model checkpoints are excluded from version control. No retinal images or trained model weights are distributed in this repository.

## Reproducing the workflow

The experiments were run with PyTorch 2.10.0+cu128 and torchvision 0.25.0+cu128 on an NVIDIA GeForce RTX 4050 Laptop GPU. CUDA availability and compatible PyTorch builds depend on the local system.

1. Clone the repository and move into the project directory:

   ```bash
   git clone https://github.com/israel-alabi1/aptos-dr-class-imbalance.git
   cd aptos-dr-class-imbalance
   ```

2. Create and activate a Python environment (optional but recommended):

   ```bash
   python -m venv .venv
   source .venv/bin/activate
   ```

3. Install a PyTorch and torchvision build compatible with your hardware and CUDA driver using the [official PyTorch installation selector](https://pytorch.org/get-started/locally/).

4. Install the remaining project dependencies:

   ```bash
   pip install -r requirements.txt
   ```

5. Download and extract the APTOS dataset as described above, then launch Jupyter:

   ```bash
   jupyter lab
   ```

6. Run the notebooks in order, starting with `01_dataset_inspection.ipynb`.

See [the methodology and reproducibility notes](docs/methodology.md) for the data audit, split design, model configuration, evaluation definitions, results interpretation and limitations.

## Limitations and interpretation

This is an exploratory model-comparison study, not a clinical validation or deployment study.

Key limitations include:

1. Only one training run per modelling condition and one internal train/validation/test split were used. Training stochasticity was not controlled consistently, so small differences should not be interpreted as definitive effects of class weighting.
2. The dataset does not provide patient identifiers for enforcing patient-level separation.
3. Direct resizing to a square input may alter image aspect ratios.
4. Only one architecture and one class-weighting strategy were evaluated.
5. There was no external validation.
6. Calibration summaries, including expected calibration error, depend on binning choices and should be interpreted descriptively.
7. Grad-CAM outputs are qualitative and do not establish lesion localisation or clinical validity.

## Citation

If you use this repository, please cite the project report once its bibliographic details are finalised. The dataset should be cited and used according to the original APTOS 2019 competition terms.

## Author

**Israel Oluwamayomikun Alabi**

GitHub: [@israel-alabi1](https://github.com/israel-alabi1)
