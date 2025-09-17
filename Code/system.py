from utils import *
import numpy as np
import random
import scipy
import scipy.linalg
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

class MultiClassSVM(BaseEstimator, ClassifierMixin):
    def __init__(self, default_prediction=0):
        """
        Multi-class SVM classifier using the One-vs-All strategy.

        Parameters:
        - default_prediction: Fallback prediction for unclassified samples.
        """
        self.default_prediction = default_prediction
        self.class_models = []
        self.unique_classes = None

    def fit(self, X_train, y_train, batch_size=8, epochs=500):
        """
        Train the multi-class SVM model using One-vs-All strategy.

        Parameters:
        - X_train: Training features.
        - y_train: Training labels.
        - batch_size: Size of mini-batches for gradient descent.
        - epochs: Number of training iterations.

        Returns:
        - self: Trained model.
        """
        self.unique_classes = np.unique(y_train)
        self.class_models = []

        for current_class in self.unique_classes:
            # Create binary labels for the current class
            binary_labels = np.where(y_train == current_class, 1, -1)

            # Initialize model parameters
            model_weights = np.zeros(X_train.shape[1])
            model_bias = 0.0
            learning_rate = 0.005
            regularization_strength = 0.001

            for _ in range(epochs):
                # Shuffle training data and labels for each epoch
                shuffled_indices = np.random.permutation(len(X_train))
                shuffled_X_train = X_train[shuffled_indices]
                shuffled_binary_labels = binary_labels[shuffled_indices]

                # Perform mini-batch gradient descent
                for start_idx in range(0, len(X_train), batch_size):
                    X_batch = shuffled_X_train[start_idx:start_idx + batch_size]
                    y_batch = shuffled_binary_labels[start_idx:start_idx + batch_size]

                    # Initialize gradients
                    weight_gradient = np.zeros_like(model_weights)
                    bias_gradient = 0.0

                    for sample_idx in range(len(X_batch)):
                        decision_value = y_batch[sample_idx] * (np.dot(model_weights, X_batch[sample_idx]) + model_bias)
                        if decision_value >= 1:
                            weight_gradient += 2 * regularization_strength * model_weights
                        else:
                            weight_gradient += 2 * regularization_strength * model_weights - y_batch[sample_idx] * X_batch[sample_idx]
                            bias_gradient += -y_batch[sample_idx]

                    # Update weights and bias
                    model_weights -= learning_rate * weight_gradient / batch_size
                    model_bias -= learning_rate * bias_gradient / batch_size

            # Save the model parameters for the current class
            self.class_models.append((model_weights, model_bias))
        return self

    def predict(self, X_test):
        """
        Predict labels for test data using trained models.

        Parameters:
        - X_test: Test features (n_samples, n_features).

        Returns:
        - predictions: Predicted labels for X_test.
        """
        # Collect decision scores for each class
        class_decision_scores = []
        for model_weights, model_bias in self.class_models:
            scores = np.dot(X_test, model_weights) + model_bias
            class_decision_scores.append(scores)

        # Determine the class with the highest score for each sample
        class_decision_scores = np.array(class_decision_scores).T
        predicted_labels = np.argmax(class_decision_scores, axis=1)

        return predicted_labels

def training_model(training_features, training_labels):
    """
    Train a multi-class SVM model.

    Parameters:
    - training_features: Training data features (n_samples, n_features).
    - training_labels: Training data labels (n_samples,).

    Returns:
    - trained_model: The trained multi-class SVM model.
    """
    model = MultiClassSVM()
    model.fit(training_features, training_labels)
    return model