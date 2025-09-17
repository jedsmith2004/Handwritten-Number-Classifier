"""
Utility functions and base classes for MNIST digit classification.

This module provides essential utilities for data loading, model persistence,
and a baseline classifier for comparison purposes.
"""

import os
import sys
from typing import Tuple, Union, Any, Optional

import pandas as pd
import numpy as np
import joblib
from PIL import Image
from sklearn.base import BaseEstimator, ClassifierMixin

class NullModel(BaseEstimator, ClassifierMixin):
    """
    A baseline classifier that predicts the most common class from training data.
    
    This serves as a simple baseline for comparison with more sophisticated models.
    Useful for establishing minimum expected performance on classification tasks.
    
    Attributes:
        default_prediction (int): The most common class label from training data.
    """
    
    def __init__(self, default_prediction: int = 0) -> None:
        """
        Initialize the NullModel.
        
        Args:
            default_prediction: Default prediction value if no training data is provided.
        """
        self.default_prediction = default_prediction

    def fit(self, X: np.ndarray, y: Optional[np.ndarray]) -> 'NullModel':
        """
        Fit the model by finding the most common class in training labels.
        
        Args:
            X: Training features (not used by this model).
            y: Training labels used to determine the most common class.
            
        Returns:
            self: Returns the fitted model instance.
        """
        # Sets a default prediction based on the most common label in y
        if y is not None and len(y) > 0:
            self.default_prediction = np.bincount(y).argmax()
        else:
            self.default_prediction = 0
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        """
        Predict class labels for samples in X.
        
        Args:
            X: Input samples with shape (n_samples, n_features).
            
        Returns:
            Array of predictions with shape (n_samples,), all equal to default_prediction.
        """
        # Returns the default prediction for all inputs
        return np.full((X.shape[0],), self.default_prediction)

def get_dataset(split: str) -> Tuple[np.ndarray, np.ndarray]:
    """
    Load and return dataset images and labels for the specified split.
    
    Args:
        split: Dataset split to load. Options are:
            - 'train': Original training images
            - 'noise_test': Test images with added noise
            - 'mask_test': Test images with masks applied
            
    Returns:
        A tuple containing:
            - images: Array of flattened images with shape (n_samples, 784)
            - labels: Array of corresponding labels with shape (n_samples,)
            
    Raises:
        SystemExit: If an invalid split parameter is provided.
    """
    # Load dataset based on split type (train, noise_test, mask_test)
    csv_file_path = "./mnist_subset/image_labels.csv"
    df = pd.read_csv(csv_file_path)
    data_df = df[df['Split'] == split]

    # Select appropriate directory based on split type
    if split == 'train':
        data_images_dir = "./mnist_subset/images/"
    elif split == 'noise_test':
        data_images_dir = "./mnist_subset/noisy_images/"
    elif split == 'mask_test':
        data_images_dir = "./mnist_subset/masked_images/"
    else:
        print('Wrong Split!')
        sys.exit()

    data_images = []
    data_labels = []

    # Load and flatten images, collect labels
    for idx, row in data_df.iterrows():
        image_path = os.path.join(data_images_dir, row['Filename'])
        img = Image.open(image_path)
        data_images.append(np.array(img).flatten())
        data_labels.append(row['Label'])

    return np.array(data_images), np.array(data_labels)

def save_model(model: Any, filename: str = 'trained_model.pkl') -> None:
    """
    Save a trained model to disk using joblib.
    
    Args:
        model: The trained model object to save.
        filename: Path where the model should be saved. Defaults to 'trained_model.pkl'.
    """
    # Save the model to a file
    joblib.dump(model, filename)
    print(f"Model saved to {filename}")


def load_model(filename: str = 'trained_model.pkl') -> Any:
    """
    Load a trained model from disk using joblib.
    
    Args:
        filename: Path to the saved model file. Defaults to 'trained_model.pkl'.
        
    Returns:
        The loaded model object.
        
    Raises:
        SystemExit: If the specified file is not found.
    """
    # Load model from file with error handling if file is missing
    try:
        model = joblib.load(filename)
        print(f"Model loaded from {filename}")
        return model
    except FileNotFoundError:
        print(f"File {filename} not found.")
        sys.exit()