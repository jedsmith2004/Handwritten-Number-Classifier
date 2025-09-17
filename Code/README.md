# MNIST Image Classifier with Custom SVM Implementation

A from-scratch implementation of a machine learning pipeline for MNIST digit classification, featuring custom Support Vector Machine (SVM) and K-Nearest Neighbors (KNN) classifiers with advanced data augmentation and dimensionality reduction techniques.

## Project Overview

This project implements a complete machine learning pipeline for classifying handwritten digits from the MNIST dataset. The implementation includes:

- **Custom SVM Classifier**: Multi-class SVM using One-vs-All strategy with mini-batch gradient descent
- **Custom KNN Classifier**: K-Nearest Neighbors with optimized distance calculations
- **Advanced Data Augmentation**: Random rotations, horizontal flipping, and Gaussian noise
- **Dimensionality Reduction**: Principal Component Analysis (PCA) for feature extraction
- **Robust Preprocessing**: Threshold masking and Gaussian blur for noise reduction

## Performance Results

| Test Set | Accuracy |
|----------|----------|
| Noisy Images | **99.8%** |
| Masked Images | **97.9%** |

## Features

### Core Implementations
- **Multi-class SVM**: Custom implementation with One-vs-All strategy
- **K-Nearest Neighbors**: Optimized for high-dimensional image data
- **PCA Feature Extraction**: Retains 95% variance for optimal performance
- **Data Augmentation**: Increases training robustness with synthetic variations

### Advanced Techniques
- **Threshold Masking**: Noise reduction through pixel intensity thresholding
- **Gaussian Blur**: Smooth noise reduction with configurable sigma
- **Mini-batch Gradient Descent**: Efficient training with configurable batch sizes
- **Cross-validation Ready**: Modular design for easy hyperparameter tuning

## Project Structure

```
Code/
├── README.md                 # This file
├── requirements.txt          # Project dependencies
├── train.py                 # Training script
├── evaluate.py              # Model evaluation script
├── utils.py                 # Utility functions and base classes
├── system-svm.py            # SVM classifier implementation
├── system-knn.py            # KNN classifier implementation
├── system.py                # Main system module
├── report.txt               # Detailed performance analysis
├── trained_model.pkl        # Saved trained model
├── pca.pkl                  # Saved PCA transformation
└── mnist_subset/            # Dataset directory
    ├── image_labels.csv     # Image labels and split information
    ├── images/              # Original training images
    ├── noisy_images/        # Test images with noise
    └── masked_images/       # Test images with masks
```

## Installation & Setup

### Prerequisites
- Python 3.7+
- NumPy
- SciPy
- Pandas
- PIL (Pillow)
- scikit-learn
- joblib

### Quick Start

1. **Clone the repository**
   ```bash
   git clone <repository-url>
   cd mnist-classifier
   ```

2. **Install dependencies**
   ```bash
   pip install -r requirements.txt
   ```

3. **Train the model**
   ```bash
   python train.py
   ```

4. **Evaluate performance**
   ```bash
   python evaluate.py
   ```

## Usage Examples

### Training a Custom SVM Model
```python
from utils import get_dataset
import system

# Load training data
train_images, train_labels = get_dataset('train')

# Extract features with PCA
train_features = system.image_to_reduced_feature(train_images, 'train')

# Train SVM classifier
model = system.training_model(train_features, train_labels)
```

### Evaluating on Test Data
```python
from utils import load_model, get_dataset
import system

# Load trained model
model = load_model()

# Test on noisy images
test_images, test_labels = get_dataset('noise_test')
test_features = system.image_to_reduced_feature(test_images)
predictions = model.predict(test_features)
```

## Technical Implementation

### Data Preprocessing Pipeline
1. **Threshold Masking**: Removes pixels below intensity threshold (150)
2. **Gaussian Blur**: Applies smoothing with σ=3 for noise reduction
3. **Normalization**: Scales pixel values to [0,1] range
4. **Data Augmentation**: Generates synthetic training examples

### Feature Extraction
- **PCA Dimensionality Reduction**: Retains components explaining 95% of variance
- **Covariance Matrix Computation**: Efficient eigenvalue decomposition
- **Feature Transformation**: Projects images to reduced feature space

### SVM Implementation Details
- **One-vs-All Strategy**: Binary classifiers for each digit class
- **Mini-batch Gradient Descent**: Configurable batch size (default: 8)
- **Regularization**: L2 regularization with λ=0.001
- **Learning Rate**: Adaptive learning rate (default: 0.005)

### Model Architecture
```
Input Image (28x28) → Preprocessing → PCA → SVM/KNN → Prediction
     ↓                    ↓           ↓       ↓
  784 pixels         Masked/Blurred  Reduced  Classification
                                   Features
```

## Performance Analysis

### Accuracy Progression
1. **Single Nearest Neighbor**: 89% (noisy), 70% (masked)
2. **KNN (k=4)**: 92% (noisy), 79% (masked)
3. **KNN + PCA**: 94% (noisy), 82% (masked)
4. **SVM + PCA**: 97% (noisy), 94% (masked)
5. **Final SVM + Augmentation**: **99.8%** (noisy), **97.9%** (masked)

### Common Misclassifications
- **Noisy Data**: Digits 4 and 9 occasionally confused
- **Masked Data**: Digits 3→5 and 8→0 due to partial occlusion

## Configuration Options

### Hyperparameters (SVM)
- `batch_size`: Mini-batch size for gradient descent (default: 8)
- `epochs`: Training iterations (default: 500)
- `learning_rate`: Step size for gradient updates (default: 0.005)
- `regularization_strength`: L2 regularization parameter (default: 0.001)

### Preprocessing Parameters
- `gaussian_sigma`: Blur intensity (default: 3)
- `threshold_value`: Pixel intensity threshold (default: 150)
- `pca_variance`: Retained variance percentage (default: 0.95)

## Contributing

This project was developed as an educational implementation to demonstrate machine learning concepts from scratch. While not actively maintained, it serves as a comprehensive example of:

- Custom ML algorithm implementation
- Data preprocessing techniques
- Feature engineering strategies
- Model evaluation methodologies

## License

This project is provided as-is for educational purposes. Feel free to use and modify for learning and portfolio purposes.

## References

- Original MNIST Dataset: [Yann LeCun's MNIST Database](http://yann.lecun.com/exdb/mnist/)
- Support Vector Machines: Cortes & Vapnik (1995)
- Principal Component Analysis: Pearson (1901)

---

**Note**: This implementation prioritizes educational value and code clarity over production optimization. The algorithms are implemented from scratch to demonstrate understanding of underlying mathematical principles.
