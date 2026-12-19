# Methodology and reproducibility notes

## Study design

This project compares an unweighted and a class-weighted ResNet-50 classifier for five-category diabetic retinopathy grading. It is an internal model comparison using the APTOS 2019 labelled training data. It is not an external validation study.

## Data audit and cleaning

The original labelled training data contained 3,662 records. Images were hashed using SHA-256 to identify exact duplicates.

- 123 duplicate groups were identified, involving 251 records.
- 30 groups had conflicting labels and involved 62 records. All records in these groups were excluded rather than selecting a label arbitrarily.
- 93 groups had consistent labels. One representative from each group was retained, removing 96 redundant records.
- The final dataset contained 3,504 unique images with consistent labels.

The cleaned class counts were 1,796 (No DR), 338 (Mild), 922 (Moderate), 177 (Severe), and 271 (Proliferative DR).

An additional audit found 138 exact image matches between the cleaned labelled data and the official competition test directory. These labelled records were retained. The official competition test directory was not used for model selection or internal testing.

## Data partitioning

A stratified 70:15:15 split was used:

| Partition | n |
|---|---:|
| Training | 2,452 |
| Validation | 526 |
| Internal test | 526 |

The split random state was 42. Exact SHA-256 overlap checks across partitions found no duplicated image hashes between training, validation and internal test partitions.

The split is image-level. The dataset does not provide patient identifiers suitable for patient-level partitioning; therefore patient-level independence cannot be established.

## Image preprocessing

All images were resized directly to 224 × 224 pixels. Training augmentation included random horizontal flipping (probability 0.5) and random rotation up to 10 degrees. Evaluation preprocessing used resizing without stochastic augmentation. Both pipelines used tensor conversion and ImageNet channel normalisation.

Direct square resizing may distort original image aspect ratios.

## Models

Both conditions used ImageNet-pretrained ResNet-50 with the final fully connected layer replaced by a five-output linear layer. All model parameters were fine-tuned.

The two models were independently initialised from ImageNet-pretrained weights. The weighted model was not fine-tuned from the unweighted model's checkpoint.

### Unweighted condition

Standard multi-class cross-entropy loss was used.

### Class-weighted condition

Balanced class weights were computed using the training partition only:

\[
w_c = \frac{N}{K n_c}.
\]

| DR grade | Training count | Class weight |
|---|---:|---:|
| No DR | 1,257 | 0.390135 |
| Mild | 236 | 2.077966 |
| Moderate | 645 | 0.760310 |
| Severe | 124 | 3.954839 |
| Proliferative DR | 190 | 2.581053 |

The weights were applied to the cross-entropy loss.

## Training configuration

| Setting | Value |
|---|---|
| Input size | 224 × 224 |
| Batch size | 16 |
| Maximum epochs | 15 |
| Optimiser | AdamW |
| Learning rate | 1e-4 |
| Weight decay | 1e-4 |
| Scheduler | ReduceLROnPlateau |
| Scheduler mode | max |
| Scheduler factor | 0.5 |
| Scheduler patience | 2 |
| Early stopping patience | 5 |
| Minimum improvement | 1e-4 |
| Checkpoint selection | Validation macro-F1 |
| Number of classes | 5 |

Each model was trained as a separate experiment. There was one run per condition. Training stochasticity and random seeds were not controlled consistently across the two runs; the fixed split random state should not be confused with control of model initialisation, data-loader shuffling or augmentation randomness.

## Evaluation

The internal test set contained 526 images. Reported metrics include accuracy, macro-F1, balanced accuracy, quadratic weighted kappa, one-vs-rest ROC-AUC, Brier scores and expected calibration error.

- Macro-F1 gives equal weight to class-wise F1 scores.
- Balanced accuracy is the mean class recall.
- Quadratic weighted kappa accounts for the ordinal distance between grades.
- ROC-AUC is calculated one-vs-rest for each class and summarised by macro-average.
- Multiclass Brier score is the mean across observations of the sum of squared differences between the five-class probability vector and one-hot outcome vector.
- Class-wise Brier scores and ECE values use one-vs-rest binary outcomes.
- ECE used 10 equal-width confidence bins.

Brier score combines aspects of calibration and discrimination. ECE is sensitive to binning and sample size. Neither metric alone proves calibration quality. Reliability diagrams were inspected descriptively.

Grad-CAM was used for qualitative visualisation only. It does not establish lesion localisation or clinical validity.

## Results interpretation

The weighted model had higher validation macro-F1 (0.7052 versus 0.6937), which determined checkpoint selection. On the held-out internal test set, the unweighted model had higher macro-F1 (0.6969 versus 0.6786), accuracy (0.8422 versus 0.8213), macro-AUC (0.9478 versus 0.9326), and lower multiclass Brier score (0.2403 versus 0.2818). The weighted model had slightly higher balanced accuracy (0.6848 versus 0.6748), quadratic weighted kappa (0.9044 versus 0.9022), and proliferative DR recall (0.6750 versus 0.5000).

These results show a trade-off across classes and metrics, not a uniform benefit from class weighting. Because there was one run per condition and one internal split, observed differences cannot be attributed confidently to class weighting alone.

## Limitations

1. Single run per condition and a single internal split.
2. Inconsistent control of training stochasticity between runs.
3. No patient identifiers for patient-level splitting.
4. Potential image distortion from direct resizing to a square input.
5. One architecture and one class-weighting method.
6. No external validation.
7. Calibration estimates are affected by sample size and binning choices.
8. Grad-CAM is qualitative and does not demonstrate clinical interpretability or lesion localisation.
