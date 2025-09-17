"""
Configuration file for MNIST classifier hyperparameters and settings.

This module centralizes all configurable parameters for easy experimentation
and hyperparameter tuning.
"""

# Data preprocessing parameters
PREPROCESSING_CONFIG = {
    'threshold_value': 150,          # Pixel intensity threshold for masking
    'gaussian_sigma': 3,             # Standard deviation for Gaussian blur
    'pca_variance_ratio': 0.95,      # Retained variance for PCA
}

# Data augmentation parameters
AUGMENTATION_CONFIG = {
    'rotation_range': (-15, 15),     # Rotation angle range in degrees
    'flip_probability': 0.5,         # Horizontal flip probability
    'noise_std': 0.02,              # Standard deviation for Gaussian noise
    'clip_range': (0, 1),           # Value clipping range
}

# SVM hyperparameters
SVM_CONFIG = {
    'learning_rate': 0.005,         # Gradient descent learning rate
    'regularization_strength': 0.001,  # L2 regularization parameter
    'batch_size': 8,                # Mini-batch size
    'epochs': 500,                  # Number of training epochs
    'default_prediction': 0,        # Default prediction for edge cases
}

# KNN hyperparameters
KNN_CONFIG = {
    'k_neighbors': 4,               # Number of nearest neighbors
    'distance_metric': 'euclidean', # Distance metric for similarity
    'weights': 'uniform',           # Weighting scheme for neighbors
}

# File paths and model persistence
FILE_CONFIG = {
    'dataset_csv': './mnist_subset/image_labels.csv',
    'train_images_dir': './mnist_subset/images/',
    'noise_test_dir': './mnist_subset/noisy_images/',
    'mask_test_dir': './mnist_subset/masked_images/',
    'model_filename': 'trained_model.pkl',
    'pca_filename': 'pca.pkl',
}

# Training configuration
TRAINING_CONFIG = {
    'random_seed': 42,              # Random seed for reproducibility
    'verbose': True,                # Print training progress
    'save_intermediate': False,     # Save model after each epoch
}

# Evaluation configuration
EVALUATION_CONFIG = {
    'report_precision': 2,          # Decimal places for accuracy reporting
    'save_predictions': False,      # Save prediction results
    'confusion_matrix': False,      # Generate confusion matrix
}
