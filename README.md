# ABC-DROID Framework

**ABC** stands for **Attribute-Biased Classifier** — a machine learning framework for Android malware detection, evaluated on the [Malgenome](http://www.malgenomeproject.org/) and [Tuandromd](https://www.kaggle.com/datasets/subhajournal/android-malware-detection) datasets.

---

## Overview

The ABC-DROID Framework is a three-phase pipeline that combines feature selection, vector quantization, and classification to detect Android malware with high accuracy and efficiency.

```
Raw Features  →  mRMR Feature Selection  →  LBG Vector Quantization  →  ABC Classification
```

---

## Framework Architecture

### Phase 1 — Feature Selection (mRMR)
Implemented in `mRMR.py`.

The **Minimum Redundancy Maximum Relevance (mRMR)** algorithm identifies the most informative feature subset by simultaneously maximising the relevance of each feature to the target class and minimising redundancy between selected features. The [Randomized Dependence Coefficient (rdc)](https://github.com/garydoranjr/rdc) library is used internally to measure statistical dependence between features.

### Phase 2 — Vector Quantization (LBG)
Uses the [LBG algorithm](https://github.com/facebookresearch/faiss) library.

The **Linde–Buzo–Gray (LBG)** algorithm performs vector quantization to build optimised codebooks that compactly represent the feature space. This step reduces intra-class variance and prepares a refined feature representation for classification.

### Phase 3 — Classification (ABC)
Implemented in `ABC.py`.

The **Attribute-Biased Classifier (ABC)** is a custom classifier that leverages the codebook-quantized feature vectors. It introduces an attribute-weighting bias during classification to improve discrimination between malware families and benign applications.

---

## Repository Structure

```
ABC-DROID-Framework/
├── Data-preparation-&-cleaning/   # Preprocessing notebooks and scripts
├── Malgenome/                     # Experiments on the Malgenome dataset
│   ├── mRMR.py                    # mRMR feature selection implementation
│   ├── ABC.py                     # ABC classifier implementation
│   └── *.ipynb                    # Jupyter notebooks for experiments
├── Tuandromd/                     # Experiments on the Tuandromd dataset
│   ├── mRMR.py
│   ├── ABC.py
│   └── *.ipynb
└── README.md
```

---

## Dependencies

```bash
using ABC.py  # ABC classifier implementation
using mRMR.py # mRMR feature selection implementation
```
Install required packages before running the notebooks:

```bash
pip install numpy pandas scikit-learn matplotlib seaborn
pip install rdc          # Randomized Dependence Coefficient
pip install lbg          # Linde–Buzo–Gray vector quantization
```

> Python 3.7+ is recommended.

---

## Usage

### 1. Data Preparation
Run the notebooks inside `Data-preparation-&-cleaning/` to clean and normalise the raw feature matrices extracted from Android APKs.

### 2. Feature Selection
```python
from mRMR import mRMR

selected_features = mRMR(X, y, n_features=50)
X_selected = X[:, selected_features]
```

### 3. Vector Quantization
```python
from lbg import lbg

codebook, _ = lbg(X_selected, n_codewords=64)
X_quantized = quantize(X_selected, codebook)
```

### 4. Classification
```python
from ABC import ABCClassifier

clf = ABCClassifier()
clf.fit(X_train_quantized, y_train)
predictions = clf.predict(X_test_quantized)
```

Full end-to-end experiments are available as Jupyter notebooks in the `Malgenome/` and `Tuandromd/` directories.

---

## Datasets

| Dataset | Description |
|---|---|
| [Malgenome](http://www.malgenomeproject.org/) | 1,260 malware samples across 49 families, collected 2010–2011 |
| [Tuandromd](https://www.kaggle.com/datasets/subhajournal/android-malware-detection) | Balanced benign/malware Android app dataset with static features |

---

## Citation

If you use this framework in your research, please cite:

```bibtex
Ahmed M. Saeed, Sameh A. Salem, Shahira M. Habashy et al. Development of Anti-Malware System for Android Applications, 02 August 2024, PREPRINT (Version 1) available at Research Square [https://doi.org/10.21203/rs.3.rs-4707802/v1]
```

---

## License

This project is open-source. See the repository for license details.
