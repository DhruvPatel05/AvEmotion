"""
Data Loading and Augmentation
------------------------------
Proper data pipeline with:
- Data augmentation for training
- No augmentation for validation/test
- Configurable parameters
"""

import os
from tensorflow.keras.preprocessing.image import ImageDataGenerator


def create_data_generators(
    train_dir='train',
    test_dir='test',
    img_size=(48, 48),
    batch_size=64,
    color_mode='grayscale',
    augmentation=True
):
    """
    Create train and test data generators.

    Args:
        train_dir: Path to training data directory
        test_dir: Path to test data directory
        img_size: Tuple of (height, width)
        batch_size: Number of images per batch
        color_mode: 'grayscale' or 'rgb'
        augmentation: Whether to use data augmentation on training set

    Returns:
        train_generator, test_generator
    """

    # Training data generator with augmentation
    if augmentation:
        train_datagen = ImageDataGenerator(
            rescale=1./255,

            # Geometric transformations
            rotation_range=20,        # Rotate ±20 degrees
            width_shift_range=0.2,    # Shift horizontally ±20%
            height_shift_range=0.2,   # Shift vertically ±20%
            horizontal_flip=True,     # Mirror images
            zoom_range=0.1,           # Zoom in/out ±10%

            # Fill strategy for empty pixels
            fill_mode='nearest',

            # Optional: brightness/contrast variations
            # brightness_range=[0.8, 1.2],  # Uncomment if using RGB
            # shear_range=0.1,              # Slight shearing
        )
    else:
        # No augmentation (only rescaling)
        train_datagen = ImageDataGenerator(rescale=1./255)

    # Test data generator: ONLY rescaling (no augmentation!)
    test_datagen = ImageDataGenerator(rescale=1./255)

    # Load training data
    train_generator = train_datagen.flow_from_directory(
        train_dir,
        target_size=img_size,
        color_mode=color_mode,
        batch_size=batch_size,
        class_mode='categorical',
        shuffle=True,  # Shuffle for better training
        seed=42        # Reproducibility
    )

    # Load test data
    test_generator = test_datagen.flow_from_directory(
        test_dir,
        target_size=img_size,
        color_mode=color_mode,
        batch_size=batch_size,
        class_mode='categorical',
        shuffle=False,  # DON'T shuffle test data (important for evaluation)
        seed=42
    )

    # Print dataset info
    print("="*60)
    print("Dataset Information:")
    print("="*60)
    print(f"Training samples: {train_generator.samples}")
    print(f"Test samples: {test_generator.samples}")
    print(f"Number of classes: {train_generator.num_classes}")
    print(f"Class labels: {list(train_generator.class_indices.keys())}")
    print(f"Image size: {img_size}")
    print(f"Color mode: {color_mode}")
    print(f"Batch size: {batch_size}")
    print(f"Augmentation: {augmentation}")
    print("="*60)

    # Show class distribution
    print("\nClass distribution:")
    for class_name, class_idx in sorted(train_generator.class_indices.items(), key=lambda x: x[1]):
        count = sum([1 for label in train_generator.labels if label == class_idx])
        print(f"  {class_name:12s}: {count:5d} images")
    print("="*60)

    return train_generator, test_generator


def create_train_val_test_generators(
    data_dir='data',
    train_split=0.7,
    val_split=0.15,
    test_split=0.15,
    img_size=(48, 48),
    batch_size=64,
    color_mode='grayscale'
):
    """
    Create train, validation, and test generators from a single directory.
    This is the CORRECT way to split data (train/val/test, not just train/test).

    Note: This requires organizing data differently.
    For now, using the existing train/test split is okay, but this is better practice.

    Args:
        data_dir: Path to data directory with subdirectories per class
        train_split: Fraction for training (e.g., 0.7 = 70%)
        val_split: Fraction for validation
        test_split: Fraction for test
        img_size: Tuple of (height, width)
        batch_size: Images per batch
        color_mode: 'grayscale' or 'rgb'

    Returns:
        train_gen, val_gen, test_gen
    """

    # TODO: Implement proper 3-way split
    # For now, students should manually split data or use train/val from train_dir
    raise NotImplementedError("This function is a template for proper 3-way splitting")


def visualize_augmentation(data_generator, num_images=9):
    """
    Visualize augmented images to understand what augmentation does.

    Usage:
        from src.data.data_loader import create_data_generators, visualize_augmentation
        train_gen, _ = create_data_generators()
        visualize_augmentation(train_gen)
    """
    import matplotlib.pyplot as plt
    import numpy as np

    # Get a batch
    images, labels = next(data_generator)

    # Plot
    fig, axes = plt.subplots(3, 3, figsize=(10, 10))
    axes = axes.ravel()

    for i in range(min(num_images, len(images))):
        img = images[i]
        label_idx = np.argmax(labels[i])

        # Get emotion name
        class_labels = {v: k for k, v in data_generator.class_indices.items()}
        emotion = class_labels[label_idx]

        axes[i].imshow(img.squeeze(), cmap='gray' if img.shape[-1] == 1 else None)
        axes[i].set_title(f'{emotion}')
        axes[i].axis('off')

    plt.tight_layout()
    plt.savefig('augmentation_samples.png')
    print("Saved augmentation_samples.png")
    plt.show()


if __name__ == "__main__":
    # Test data loading
    print("Testing data generators...")

    train_gen, test_gen = create_data_generators(
        train_dir='train',
        test_dir='test',
        augmentation=True
    )

    # Visualize some samples
    print("\nGenerating augmentation visualization...")
    visualize_augmentation(train_gen)
