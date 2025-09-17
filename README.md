# MNIST From-Scratch Image Classifier (SVM + KNN)

Portfolio-ready machine learning project implementing custom Support Vector Machine (SVM) and K-Nearest Neighbors (KNN) classifiers (no high-level ML training APIs) for MNIST digit recognition. Includes full preprocessing pipeline (masking, Gaussian blur), data augmentation, PCA (95% variance), and handcrafted multi-class SVM (One-vs-All + mini-batch gradient descent).

Full detailed documentation lives in `Code/README.md`.

## Highlights
- Custom multi-class SVM (hinge loss + L2 regularization)
- Custom KNN baseline with performance progression history
- PCA dimensionality reduction (automatic component selection)
- Augmentation: rotation, flip, Gaussian noise
- Noise & mask robust preprocessing (threshold + blur)
- 99.8% (noisy test) / 97.9% (masked test) accuracy
- Clean, annotated, type-hinted Python code

## Directory Structure (Relevant)
```
.
├── Code/                 # Main source code & assets
│   ├── system-svm.py     # SVM implementation
│   ├── system-knn.py     # KNN implementation
│   ├── system.py         # (Original system module)
│   ├── utils.py          # Data & persistence utilities
│   ├── train.py          # Training script
│   ├── evaluate.py       # Evaluation script
│   ├── config.py         # Centralized hyperparameters
│   ├── report.txt        # Original analysis & results
│   ├── CHANGELOG.md      # Project evolution
│   ├── LICENSE           # License
│   ├── requirements.txt  # Dependencies
│   └── mnist_subset/     # Dataset subset (csv + images)
├── README.md             # (This file)
└── ... other lab folders (unrelated)
```

## Quick Start
```powershell
# 1. Create & activate environment (recommended)
python -m venv .venv
. .venv/Scripts/Activate.ps1

# 2. Install dependencies
pip install -r Code/requirements.txt

# 3. Train
python Code/train.py

# 4. Evaluate
python Code/evaluate.py
```

## GitHub Deployment Steps
From repository root:
```powershell
git init
git add .
git commit -m "Initial commit: MNIST from-scratch SVM + KNN"

# If using GitHub CLI (recommended)
gh repo create mnist-from-scratch-svm --public --source . --remote origin --push

# If creating repo manually in browser
git remote add origin https://github.com/<your-username>/mnist-from-scratch-svm.git
git push -u origin main

git tag v1.0.0
git push origin v1.0.0
```

## What to Showcase in Portfolio
- Algorithm implementation (no reliance on scikit-learn classifiers for SVM core)
- Clear documentation & type hints
- Performance improvement narrative (`report.txt` + `CHANGELOG.md`)
- Engineering practices: config separation, reproducibility, modularity

## License
MIT (see `Code/LICENSE`).

---
For full deep dive (design, math, feature rationale), open `Code/README.md`.
