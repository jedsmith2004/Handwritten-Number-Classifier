"""
Evaluation script for MNIST digit classifier.

This script loads a trained model and evaluates its performance on noisy and masked test datasets,
providing accuracy metrics for each test condition.
"""

from sklearn.metrics import accuracy_score
from utils import get_dataset, load_model
import system


def main() -> None:
    """
    Main evaluation pipeline.
    
    Loads the trained model and evaluates performance on both noisy and masked test datasets.
    Reports accuracy scores for each test condition.
    """
    print("Starting evaluation pipeline...")
    
    # Load the trained model
    print("Loading trained model...")
    model = load_model()

    # Evaluate model on noisy test data
    print("Evaluating on noisy test data...")
    noise_test_images, noise_test_labels = get_dataset('noise_test')
    noise_test_feature_vectors = system.image_to_reduced_feature(noise_test_images)
    noise_test_predictions = model.predict(noise_test_feature_vectors)
    noise_test_accuracy = accuracy_score(noise_test_labels, noise_test_predictions)
    print(f"Accuracy on noise_test set: {noise_test_accuracy * 100:.2f}%")

    # Evaluate model on masked test data
    print("Evaluating on masked test data...")
    mask_test_images, mask_test_labels = get_dataset('mask_test')
    mask_test_feature_vectors = system.image_to_reduced_feature(mask_test_images)
    mask_test_predictions = model.predict(mask_test_feature_vectors)
    mask_test_accuracy = accuracy_score(mask_test_labels, mask_test_predictions)
    print(f"Accuracy on mask_test set: {mask_test_accuracy * 100:.2f}%")
    
    print("Evaluation completed successfully!")


if __name__ == "__main__":
    main()
