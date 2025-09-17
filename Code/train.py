"""
Training script for MNIST digit classifier.

This script loads training data, extracts features using PCA, trains a classifier,
and saves the trained model for later evaluation.
"""

from utils import get_dataset, save_model
import system


def main() -> None:
    """
    Main training pipeline.
    
    Loads training data, extracts reduced features, trains the classifier,
    and saves the trained model to disk.
    """
    print("Starting training pipeline...")
    
    # Load training data
    print("Loading training data...")
    train_images, train_labels = get_dataset('train')
    print(f"Loaded {len(train_images)} training samples")

    # Extract dimension-reduced features for training
    print("Extracting features with PCA...")
    train_feature_vectors = system.image_to_reduced_feature(train_images, 'train')
    print(f"Reduced features to {train_feature_vectors.shape[1]} dimensions")

    # Train the classifier
    print("Training classifier...")
    model = system.training_model(train_feature_vectors, train_labels)

    # Save the trained model
    print("Saving trained model...")
    save_model(model)
    
    print("Training completed successfully!")


# Only run main() if this script is executed directly
if __name__ == "__main__":
    main()