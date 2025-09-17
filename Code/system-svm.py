"""
Custom Support Vector Machine (SVM) implementation for MNIST digit classification.

This module provides a complete machine learning pipeline including:
- Data augmentation with rotations, flips, and noise
- Feature extraction using PCA
- Multi-class SVM classifier with One-vs-All strategy
- Advanced preprocessing with masking and Gaussian blur

The SVM implementation uses mini-batch gradient descent for efficient training
and achieves high accuracy on both noisy and masked test datasets.
"""

from typing import Tuple, Union, Optional, List
import numpy as np
import random
import scipy
import scipy.linalg
from scipy.ndimage import gaussian_filter, rotate
from sklearn.base import BaseEstimator, ClassifierMixin

from utils import save_model, load_model

def augment_images(images: np.ndarray) -> np.ndarray:
    """
    Augment images with random transformations to increase training data diversity.
    
    Applies the following augmentations to each image:
    - Random rotations between -15 and +15 degrees
    - Random horizontal flipping (50% probability)
    - Gaussian noise addition (σ=0.02)
    - Value clipping to maintain valid pixel range [0,1]

    Args:
        images: Input images as flattened arrays with shape (n_samples, 784).
                Each image represents a 28x28 pixel grayscale image.

    Returns:
        Augmented images with the same shape as input (n_samples, 784).
        Each image has been randomly transformed to create variation in the dataset.
    """
    augmented_images = []
    
    for img in images:
        # Reshape flattened image back to 28x28 for processing
        img_aug = img.reshape(28, 28)

        # Random rotation between -15 and +15 degrees
        angle = random.uniform(-15, 15)
        img_aug = rotate(img_aug, angle, reshape=False, mode='nearest')

        # Random horizontal flip with 50% probability
        if random.random() > 0.5:
            img_aug = np.fliplr(img_aug)

        # Add Gaussian noise for robustness
        noise = np.random.normal(0, 0.02, img_aug.shape)
        img_aug = img_aug + noise

        # Clip values to maintain valid pixel range
        img_aug = np.clip(img_aug, 0, 1)

        # Flatten back to 1D array for consistency
        augmented_images.append(img_aug.flatten())

    return np.array(augmented_images)

def image_to_reduced_feature(images: np.ndarray, labels: Optional[np.ndarray] = None, split: str = 'test') -> np.ndarray:
    """
    Extract reduced-dimension features from images using preprocessing and PCA.
    
    For training data: applies masking, normalization, augmentation, computes PCA transformation,
    and saves the PCA components for later use on test data.
    
    For test data: applies the same preprocessing and uses the saved PCA transformation.

    Args:
        images: Input images as flattened arrays with shape (n_samples, 784).
        labels: Training labels (unused but kept for interface compatibility).
        split: Data split type - 'train' for training data, 'test' for test data.

    Returns:
        Reduced-dimension feature vectors with shape (n_samples, n_components).
        Number of components is determined to retain 95% of variance during training.
    """
    # Apply preprocessing (masking and blur)
    images = mask(images)
    
    if split == 'test':
        # For test data: normalize and apply saved PCA transformation
        normalized_test_images = images / np.max(images)
        pca_components = load_model(filename="pca.pkl")
        reduced_test_features = np.dot(
            (normalized_test_images - np.mean(normalized_test_images, axis=0)), 
            pca_components
        )
        return reduced_test_features

    else:  # Training split
        # Normalize original training images
        normalized_original_images = images / np.max(images)
        
        # Generate augmented images to increase training data
        augmented_images = augment_images(images)
        
        # Combine original and augmented images
        combined_images = np.vstack((normalized_original_images, augmented_images))

        # Compute covariance matrix for PCA
        covariance_matrix = np.cov(combined_images, rowvar=False)
        eigenvalues, eigenvectors = scipy.linalg.eigh(covariance_matrix)
        
        # Sort by eigenvalues in descending order
        sorted_indices = np.argsort(eigenvalues)[::-1]
        eigenvalues = eigenvalues[sorted_indices]
        eigenvectors = eigenvectors[:, sorted_indices]

        # Select components that explain 95% of variance
        cumulative_explained_variance = np.cumsum(eigenvalues) / np.sum(eigenvalues)
        num_components = np.argmax(cumulative_explained_variance >= 0.95) + 1
        selected_eigenvectors = eigenvectors[:, :num_components]

        # Apply PCA transformation to combined training data
        reduced_train_features = np.dot(
            (combined_images - np.mean(combined_images, axis=0)), 
            selected_eigenvectors
        )
        
        # Save PCA transformation for use on test data
        save_model(selected_eigenvectors, filename="pca.pkl")

        return reduced_train_features

def mask(images: np.ndarray) -> np.ndarray:
    """
    Apply preprocessing to reduce noise in images.
    
    Applies two-stage noise reduction:
    1. Threshold masking: sets pixels below intensity 150 to 0
    2. Gaussian blur: smooths the image with σ=3 to reduce remaining noise
    
    Args:
        images: Input images with shape (n_samples, 784) or (n_samples, height, width).
                
    Returns:
        Preprocessed images with the same shape as input.
        Images have reduced noise and smoother edges.
    """
    # Apply threshold mask to remove low-intensity noise
    masked_images = np.copy(images)
    masked_images[images < 150] = 0

    # Apply Gaussian blur for additional smoothing
    blurred_images = gaussian_filter(masked_images, sigma=3)

    return blurred_images

class MultiClassSVM(BaseEstimator, ClassifierMixin):
    """
    Multi-class Support Vector Machine classifier using One-vs-All strategy.
    
    Implements a custom SVM with mini-batch gradient descent training for efficient
    learning on large datasets. Uses the One-vs-All approach where a separate binary
    SVM is trained for each class against all other classes.
    
    The implementation uses the hinge loss function with L2 regularization and
    mini-batch stochastic gradient descent for optimization.
    
    Attributes:
        default_prediction (int): Fallback prediction for edge cases.
        class_models (List[Tuple[np.ndarray, float]]): List of (weights, bias) pairs for each class.
        unique_classes (Optional[np.ndarray]): Array of unique class labels from training.
    """
    
    def __init__(self, default_prediction: int = 0) -> None:
        """
        Initialize the Multi-class SVM classifier.

        Args:
            default_prediction: Default prediction value for unclassified samples.
                              Typically set to the most common class.
        """
        self.default_prediction = default_prediction
        self.class_models: List[Tuple[np.ndarray, float]] = []
        self.unique_classes: Optional[np.ndarray] = None

    def fit(self, X_train: np.ndarray, y_train: np.ndarray, batch_size: int = 8, epochs: int = 500) -> 'MultiClassSVM':
        """
        Train the multi-class SVM model using One-vs-All strategy with mini-batch gradient descent.
        
        For each class, trains a binary SVM classifier that distinguishes that class from all others.
        Uses mini-batch stochastic gradient descent with hinge loss and L2 regularization.

        Args:
            X_train: Training features with shape (n_samples, n_features).
            y_train: Training labels with shape (n_samples,).
            batch_size: Size of mini-batches for gradient descent. Smaller batches provide
                       more frequent updates but may be noisier.
            epochs: Number of complete passes through the training data.

        Returns:
            self: Returns the fitted model instance for method chaining.
        """
        self.unique_classes = np.unique(y_train)
        self.class_models = []

        for current_class in self.unique_classes:
            # Create binary labels: +1 for current class, -1 for all others
            binary_labels = np.where(y_train == current_class, 1, -1)

            # Initialize model parameters for this binary classifier
            model_weights = np.zeros(X_train.shape[1])
            model_bias = 0.0
            learning_rate = 0.005
            regularization_strength = 0.001

            # Train binary SVM for current class vs all others
            for epoch in range(epochs):
                # Shuffle training data for each epoch to improve convergence
                shuffled_indices = np.random.permutation(len(X_train))
                shuffled_X_train = X_train[shuffled_indices]
                shuffled_binary_labels = binary_labels[shuffled_indices]

                # Mini-batch gradient descent
                for start_idx in range(0, len(X_train), batch_size):
                    end_idx = min(start_idx + batch_size, len(X_train))
                    X_batch = shuffled_X_train[start_idx:end_idx]
                    y_batch = shuffled_binary_labels[start_idx:end_idx]

                    # Initialize gradients for this batch
                    weight_gradient = np.zeros_like(model_weights)
                    bias_gradient = 0.0

                    # Compute gradients for each sample in the batch
                    for sample_idx in range(len(X_batch)):
                        # Calculate decision value: y * (w^T * x + b)
                        decision_value = y_batch[sample_idx] * (
                            np.dot(model_weights, X_batch[sample_idx]) + model_bias
                        )
                        
                        # Apply hinge loss gradient
                        if decision_value >= 1:
                            # No loss, only regularization gradient
                            weight_gradient += 2 * regularization_strength * model_weights
                        else:
                            # Hinge loss gradient + regularization
                            weight_gradient += (
                                2 * regularization_strength * model_weights 
                                - y_batch[sample_idx] * X_batch[sample_idx]
                            )
                            bias_gradient += -y_batch[sample_idx]

                    # Update parameters using computed gradients
                    current_batch_size = len(X_batch)
                    model_weights -= learning_rate * weight_gradient / current_batch_size
                    model_bias -= learning_rate * bias_gradient / current_batch_size

            # Store trained model parameters for this class
            self.class_models.append((model_weights, model_bias))
            
        return self

    def predict(self, X_test: np.ndarray) -> np.ndarray:
        """
        Predict class labels for test samples using trained binary classifiers.
        
        For each test sample, computes decision scores from all binary classifiers
        and assigns the class with the highest score (One-vs-All strategy).

        Args:
            X_test: Test features with shape (n_samples, n_features).

        Returns:
            Predicted class labels with shape (n_samples,).
            Each prediction corresponds to the class with highest decision score.
        """
        # Compute decision scores for each class
        class_decision_scores = []
        for model_weights, model_bias in self.class_models:
            # Decision function: w^T * x + b
            scores = np.dot(X_test, model_weights) + model_bias
            class_decision_scores.append(scores)

        # Convert to array and transpose for easier indexing
        # Shape: (n_samples, n_classes)
        class_decision_scores = np.array(class_decision_scores).T
        
        # Predict class with highest decision score for each sample
        predicted_class_indices = np.argmax(class_decision_scores, axis=1)
        
        # Map indices back to original class labels
        return self.unique_classes[predicted_class_indices]

def training_model(training_features: np.ndarray, training_labels: np.ndarray) -> MultiClassSVM:
    """
    Train a multi-class SVM model on the provided features and labels.
    
    Creates and trains a MultiClassSVM instance with default hyperparameters
    optimized for MNIST digit classification.

    Args:
        training_features: Training data features with shape (n_samples, n_features).
                          Should be the output of feature extraction (e.g., PCA-reduced features).
        training_labels: Training data labels with shape (n_samples,).
                        Integer labels representing digit classes (0-9).

    Returns:
        A trained MultiClassSVM model ready for prediction.
    """
    model = MultiClassSVM()
    model.fit(training_features, training_labels)
    return model