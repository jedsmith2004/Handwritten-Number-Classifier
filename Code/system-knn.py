from utils import *
import numpy as np
import random
import scipy
import scipy.linalg
from scipy.stats import mode
from scipy.ndimage import gaussian_filter
from scipy.ndimage import rotate

def augment_images(images):
    """
    Augment images with random data:
    - Random rotations
    - Horizontal flipping
    - Random Gaussian noise

    Parameters:
    - images: Input images

    Returns:
    - augmented_images: The changed images
    """
    augmented_images = []
    for img in images:
        img_aug = img.reshape(28, 28)

        # Random rotation
        angle = random.uniform(-15, 15)
        img_aug = rotate(img_aug, angle, reshape=False, mode='nearest')

        # Horizontal flip
        if random.random() > 0.5:
            img_aug = np.fliplr(img_aug)

        # Gaussian noise
        noise = np.random.normal(0, 0.02, img_aug.shape)
        img_aug = img_aug + noise

        # Clip values
        img_aug = np.clip(img_aug, 0, 1)

        augmented_images.append(img_aug.flatten())

    return np.array(augmented_images)

def image_to_reduced_feature(images, labels=None, split='test'):
    images = mask(images)
    if split == 'test':
        # Normalize and apply PCA
        normalized_test_images = images / np.max(images)
        pca_components = load_model(filename="pca.pkl")
        reduced_test_features = np.dot((normalized_test_images - np.mean(normalized_test_images, axis=0)), pca_components)
        return reduced_test_features

    else:  # Training
        # Normalize and augment data
        normalized_original_images = images / np.max(images)
        augmented_images = augment_images(images)
        combined_images = np.vstack((normalized_original_images, augmented_images))

        # Compute covariance matrix and perform PCA
        covariance_matrix = np.cov(combined_images, rowvar=False)
        eigenvalues, eigenvectors = scipy.linalg.eigh(covariance_matrix)
        sorted_indices = np.argsort(eigenvalues)[::-1]
        eigenvalues = eigenvalues[sorted_indices]
        eigenvectors = eigenvectors[:, sorted_indices]

        # Select components explaining 95% variance
        cumulative_explained_variance = np.cumsum(eigenvalues) / np.sum(eigenvalues)
        num_components = np.argmax(cumulative_explained_variance >= 0.95) + 1
        selected_eigenvectors = eigenvectors[:, :num_components]

        # Apply PCA and save transformation
        reduced_train_features = np.dot((combined_images - np.mean(combined_images, axis=0)), selected_eigenvectors)
        save_model(selected_eigenvectors, filename="pca.pkl")

        return reduced_train_features

def mask(images):
    # Apply threshold mask
    masked_images = np.copy(images)
    masked_images[images < 150] = 0

    # Apply Gaussian blur
    blurred_images = gaussian_filter(masked_images, sigma=3)

    return blurred_images

class NearestNeighbor(BaseEstimator, ClassifierMixin):
    def __init__(self, default_prediction=0):
        """
        Nearest Neighbor classifier with a default prediction fallback.

        Parameters:
        - default_prediction (int or any): The prediction to use as fallback.
        """
        self.default_prediction = default_prediction
        self.X_train = None
        self.y_train = None

    def fit(self, X_train, y_train):
        """
        Stores the training data.

        Parameters:
        - X_train (numpy.ndarray): Training features (n_samples, n_features).
        - y_train (numpy.ndarray): Training labels (n_samples,).
        """
        self.X_train = X_train
        self.y_train = y_train
        return self


    def predict(self, X_test, k=4, features=None):
        """
        Predicts labels for the test data using k-nearest neighbors with cosine similarity.

        Parameters:
        - X_test (numpy.ndarray): Test features (n_samples, n_features).
        - k (int): Number of nearest neighbors to use.
        - features (list[int], optional): Indices of features to use. If None, use all.

        Returns:
        - predictions (numpy.ndarray): Predicted labels for X_test.
        """
        # Use all features if none are specified
        if features is None:
            features = np.arange(0, self.X_train.shape[1])

        # Select specified features
        X_train = self.X_train[:, features]
        X_test = X_test[:, features]

        # Compute cosine similarity
        dot_products = np.dot(X_test, X_train.T)
        mod_test = np.sqrt(np.sum(X_test**2, axis=1))
        mod_train = np.sqrt(np.sum(X_train**2, axis=1))
        similarity = dot_products / np.outer(mod_test, mod_train)

        # Identify the k nearest neighbors for each test sample
        nearest_indices = np.argsort(similarity, axis=1)[:, -k:]

        # Retrieve corresponding labels of the nearest neighbors
        nearest_labels = self.y_train[nearest_indices]

        # Perform majority voting on the k nearest labels
        prediction = mode(nearest_labels, axis=1)[0].flatten()

        return prediction

def training_model(train_features, train_labels):
    model = NearestNeighbor()  # Create the model
    model.fit(train_features, train_labels)  # Train the model
    return model
