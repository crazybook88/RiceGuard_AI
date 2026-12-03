# Dataset Notes

1. Dataset Sources

1.1 Mendeley Data
| Field | Value |
|---|---|
| Dataset name | A Rice Leaf Disease Image Dataset for Multi-Class Disease Classification |
| Source URL | https://data.mendeley.com/datasets/n8jpkpfz5p/1 |
| Licence | Creative Commons Attribution 4.0 International (CC BY 4.0) |
| Citation | Hasan, M. M. (2026). A rice leaf disease image dataset for multi-class disease classification. Mendeley Data, 1. https://doi.org/10.17632/n8jpkpfz5p.1 |
| Date downloaded | 2026-11-25 |

1.2 GitHub Dataset
| Field | Value |
|---|---|
| Repository name | Paddy Disease Classification |
| Repository URL | https://github.com/ai-agriculture-circuits-and-systems/paddy_disease_classification |
| Original source identified in README | Paddy Doctor: Paddy Disease Classification (Kaggle) |
| Original source URL | https://www.kaggle.com/competitions/paddy-disease-classification |
| Repository licence notice | Creative Commons Attribution 4.0 International (CC BY 4.0) |
License note: The repository-level CC BY 4.0 notice does not independently confirm that every image in the repository has the same licence. The original dataset terms and image-level permissions should be checked separately.

1.3 Paddy Doctor Research Source
| Field | Value |
|---|---|
| Research title | Paddy Doctor: A Visual Image Dataset for Automated Paddy Disease Classification and Benchmarking |
| DOI | 10.1145/3570991.3570994 |

2. Dataset Inspection Report

2.1 Dataset Selection
Two dataset sources were combined for this project:

- Mendeley Data: A Rice Leaf Disease Image Dataset for Multi-Class Disease Classification.

- GitHub: Paddy Disease Classification.

Four classes were selected from the two sources:
- Healthy
- Bacterial Leaf Blight
- Brown Spot
- Rice Blast

The original folder names were mapped as follows:

| Original Folder Name | Project Class |
|---|---|
| normal | Healthy |
| bacterial_leaf_blight | Bacterial Leaf Blight |
| brown_spot | Brown Spot |
| blast | Rice Blast |

2.2 Image Validation
All images from both dataset sources were checked using Pillow.
| Data Source | Image Checked | Valid Images | Corrupt Files |
|---|---|---|---|
| Mendeley | 2819 | 2819 | 0 |
| GitHub | 4946 | 4946 | 0 |
| Total | 7765 | 7765 | 0 |

- All 7,765 images passed image validation.
- No corrupt files were detected.


2.3 Duplicate Detection

Exact Duplicate Detection
SHA-256 hashing was used to identify exact duplicate images across the combined dataset.

- Original images: 7765
- Unique image contents: 7720
- Exact duplicate groups detected: 44
- Exact duplicate image copies removed: 45

Near-Duplicate Detection
Perceptual Hash (pHash) was used to identify visually similar images.

- Detection method: Perceptual Hash (pHash)
- pHash Hamming distance threshold: 5
- Near-duplicate groups detected: 478
- Images involved in near-duplicate groups: 1319

Near-duplicate images were retained and grouped to prevent data leakage between training, validation and testing datasets.


2.4 Cleaned Dataset
After removing exact duplicate images, the combined dataset contains 7,720 images.

| Class | Image Count |
|---|---|
| Healthy | 2502 |
| Bacterial Leaf Blight | 1256 |
| Brown Spot | 1713 |
| Rice Blast | 2249 |
| Total | 7720 |


2.5 Class Imbalance
The combined dataset has an imbalanced class distribution.

- Largest class: Healthy (2502 images)
- Smallest class: Bacterial Leaf Blight (1256 images)
- Minimum-to-maximum class ratio: approximately 0.50

StratifiedGroupKFold was used to maintain class representation across the training, validation and testing datasets while keeping near-duplicate groups together.


2.6 Leaf IDs and Grouping
No explicit leaf IDs were identified in the image filenames.

Near-duplicate images were grouped using Perceptual Hash (pHash) similarity with a Hamming distance threshold of 5.

- Near-duplicate groups: 478
- Images involved in near-duplicate groups: 1319
- Total groups, including individual images: 6879

Images within the same near-duplicate group were assigned to the same dataset split to reduce potential data leakage.

Images without detected near-duplicates were assigned individual group IDs.


2.7 Dataset Splitting
The cleaned dataset was divided into three subsets using StratifiedGroupKFold.

The splitting configuration was:
| Field | Value |
|---|---|
| Splitting method | StratifiedGroupKFold |
| Number of folds | 20 |
| Random seed | 42 |
| Training ratio | 70% |
| Validation ratio | 15% |
| Testing ratio | 15% |

The 20 folds were assigned as follows:
- Training: 14 folds
- Validation: 3 folds
- Testing: 3 folds

| Split | Image Count | Percentage |
|---|---|---|
| Training | 5404 | 70% |
| Validation | 1158 | 15% |
| Testing | 1158 | 15% |
| Total | 7720 | 100% |

2.8 Class Distribution After Splitting
| Class | Training | Validation | Testing | Total |
|---|---|---|---|---|
| Healthy | 1750 | 375 | 377 | 2502 |
| Bacterial Leaf Blight | 881 | 188 | 187 | 1256 |
| Brown Spot | 1200 | 258 | 255 | 1713 |
| Rice Blast | 1573 | 337 | 339 | 2249 |
| Total | 5404 | 1158 | 1158 | 7720 |

2.9 Leakage Check
Leakage verification was performed after dataset splitting and after copying the images into their respective folders.

| Check | Result |
|---|---|
| Cleaned dataset count | PASS |
| Split manifest matching | PASS |
| Total split image count | PASS |
| Cross-split exact duplicate groups | 0 |
| Near-duplicate groups checked | 478 |
| Near-duplicate groups crossing splits | 0 |
| Overall leakage check | PASS |

All 7720 cleaned images were successfully assigned to the training, validation and testing subsets.

No exact duplicate or detected near-duplicate groups were found across different subsets.

All final dataset verification checks passed.