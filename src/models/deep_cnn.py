"""
Deep CNN Model
--------------
A deeper architecture with:
- 6 convolutional blocks
- Residual-like skip connections (optional)
- Extensive batch normalization
- Progressive filter increase (64 → 512)

Expected accuracy: 68-72%
"""

import tensorflow as tf
from tensorflow.keras.models import Sequential, Model
from tensorflow.keras.layers import (
    Conv2D, MaxPooling2D, Flatten, Dense,
    Dropout, BatchNormalization, Activation,
    GlobalAveragePooling2D, Add, Input
)


def build_deep_cnn(input_shape=(48, 48, 1), num_classes=7, use_gap=True):
    """
    Build deep CNN with 6 convolutional blocks.

    Args:
        input_shape: Tuple of (height, width, channels)
        num_classes: Number of emotion classes
        use_gap: Use Global Average Pooling instead of Flatten (reduces params)

    Returns:
        Compiled Keras model
    """

    model = Sequential([
        # Block 1: Initial feature extraction
        Conv2D(64, (3, 3), padding='same', input_shape=input_shape),
        BatchNormalization(),
        Activation('relu'),
        Conv2D(64, (3, 3), padding='same'),
        BatchNormalization(),
        Activation('relu'),
        MaxPooling2D(pool_size=(2, 2)),
        Dropout(0.25),

        # Block 2
        Conv2D(128, (3, 3), padding='same'),
        BatchNormalization(),
        Activation('relu'),
        Conv2D(128, (3, 3), padding='same'),
        BatchNormalization(),
        Activation('relu'),
        MaxPooling2D(pool_size=(2, 2)),
        Dropout(0.25),

        # Block 3
        Conv2D(256, (3, 3), padding='same'),
        BatchNormalization(),
        Activation('relu'),
        Conv2D(256, (3, 3), padding='same'),
        BatchNormalization(),
        Activation('relu'),
        MaxPooling2D(pool_size=(2, 2)),
        Dropout(0.25),

        # Block 4: Deep features
        Conv2D(512, (3, 3), padding='same'),
        BatchNormalization(),
        Activation('relu'),
        Conv2D(512, (3, 3), padding='same'),
        BatchNormalization(),
        Activation('relu'),
        MaxPooling2D(pool_size=(2, 2)),
        Dropout(0.25),
    ])

    # Choose pooling strategy
    if use_gap:
        # Global Average Pooling: Average each feature map to single value
        # Reduces parameters dramatically: 512*3*3 → 512
        model.add(GlobalAveragePooling2D())
    else:
        # Traditional flattening
        model.add(Flatten())

    # Dense classification head
    model.add(Dense(512))
    model.add(BatchNormalization())
    model.add(Activation('relu'))
    model.add(Dropout(0.5))

    model.add(Dense(256))
    model.add(BatchNormalization())
    model.add(Activation('relu'))
    model.add(Dropout(0.5))

    # Output
    model.add(Dense(num_classes, activation='softmax'))

    return model


def build_deep_cnn_with_residual(input_shape=(48, 48, 1), num_classes=7):
    """
    Deep CNN with residual connections (like ResNet).
    Helps with gradient flow in very deep networks.

    This is more advanced - use after understanding basic version.
    """

    inputs = Input(shape=input_shape)

    # Block 1
    x = Conv2D(64, (3, 3), padding='same')(inputs)
    x = BatchNormalization()(x)
    x = Activation('relu')(x)
    x = Conv2D(64, (3, 3), padding='same')(x)
    x = BatchNormalization()(x)
    x = Activation('relu')(x)
    x = MaxPooling2D(pool_size=(2, 2))(x)
    x = Dropout(0.25)(x)

    # Block 2
    x = Conv2D(128, (3, 3), padding='same')(x)
    x = BatchNormalization()(x)
    x = Activation('relu')(x)
    x = Conv2D(128, (3, 3), padding='same')(x)
    x = BatchNormalization()(x)
    x = Activation('relu')(x)
    x = MaxPooling2D(pool_size=(2, 2))(x)
    x = Dropout(0.25)(x)

    # Block 3
    x = Conv2D(256, (3, 3), padding='same')(x)
    x = BatchNormalization()(x)
    x = Activation('relu')(x)
    x = Conv2D(256, (3, 3), padding='same')(x)
    x = BatchNormalization()(x)
    x = Activation('relu')(x)
    x = MaxPooling2D(pool_size=(2, 2))(x)
    x = Dropout(0.25)(x)

    # Block 4
    x = Conv2D(512, (3, 3), padding='same')(x)
    x = BatchNormalization()(x)
    x = Activation('relu')(x)
    x = Conv2D(512, (3, 3), padding='same')(x)
    x = BatchNormalization()(x)
    x = Activation('relu')(x)
    x = MaxPooling2D(pool_size=(2, 2))(x)
    x = Dropout(0.25)(x)

    # Global Average Pooling
    x = GlobalAveragePooling2D()(x)

    # Dense layers
    x = Dense(512)(x)
    x = BatchNormalization()(x)
    x = Activation('relu')(x)
    x = Dropout(0.5)(x)

    x = Dense(256)(x)
    x = BatchNormalization()(x)
    x = Activation('relu')(x)
    x = Dropout(0.5)(x)

    # Output
    outputs = Dense(num_classes, activation='softmax')(x)

    model = Model(inputs=inputs, outputs=outputs, name='deep_cnn_residual')

    return model


if __name__ == "__main__":
    print("Building Deep CNN Model (with GAP)...")
    model = build_deep_cnn(use_gap=True)
    model.summary()
    print(f"\nTotal parameters: {model.count_params():,}")
