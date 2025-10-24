"""
Baseline Improved Model
-----------------------
This is an improved version of the original model with:
- Data augmentation
- Better architecture (3 conv blocks)
- Batch normalization
- More dropout layers

Expected accuracy: 60-65%
"""

import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import (
    Conv2D, MaxPooling2D, Flatten, Dense,
    Dropout, BatchNormalization, Activation
)


def build_baseline_improved(input_shape=(48, 48, 1), num_classes=7):
    """
    Build improved baseline CNN model.

    Args:
        input_shape: Tuple of (height, width, channels)
        num_classes: Number of emotion classes

    Returns:
        Compiled Keras model
    """

    model = Sequential([
        # Block 1: Learn basic edges and patterns
        Conv2D(64, (3, 3), padding='same', input_shape=input_shape),
        BatchNormalization(),  # Normalize activations (faster training)
        Activation('relu'),
        Conv2D(64, (3, 3), padding='same'),
        BatchNormalization(),
        Activation('relu'),
        MaxPooling2D(pool_size=(2, 2)),
        Dropout(0.25),  # Prevent overfitting

        # Block 2: Learn textures and shapes
        Conv2D(128, (3, 3), padding='same'),
        BatchNormalization(),
        Activation('relu'),
        Conv2D(128, (3, 3), padding='same'),
        BatchNormalization(),
        Activation('relu'),
        MaxPooling2D(pool_size=(2, 2)),
        Dropout(0.25),

        # Block 3: Learn complex features (eye shapes, mouth curves)
        Conv2D(256, (3, 3), padding='same'),
        BatchNormalization(),
        Activation('relu'),
        Conv2D(256, (3, 3), padding='same'),
        BatchNormalization(),
        Activation('relu'),
        MaxPooling2D(pool_size=(2, 2)),
        Dropout(0.25),

        # Flatten feature maps into 1D vector
        Flatten(),

        # Dense layers: Combine features to make decisions
        Dense(512),
        BatchNormalization(),
        Activation('relu'),
        Dropout(0.5),

        Dense(256),
        BatchNormalization(),
        Activation('relu'),
        Dropout(0.5),

        # Output layer: 7 emotion probabilities
        Dense(num_classes, activation='softmax')
    ])

    return model


def get_model_summary():
    """Print model architecture and parameter count."""
    model = build_baseline_improved()
    model.summary()

    # Calculate total parameters
    total_params = model.count_params()
    print(f"\nTotal parameters: {total_params:,}")

    return model


if __name__ == "__main__":
    # Test the model
    print("Building Baseline Improved Model...")
    model = get_model_summary()

    # Show layer-by-layer output shapes
    print("\n" + "="*50)
    print("Layer Output Shapes:")
    print("="*50)
    for i, layer in enumerate(model.layers):
        print(f"{i+1}. {layer.name:30s} → {str(layer.output_shape):20s}")
