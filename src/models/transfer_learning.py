"""
Transfer Learning Models
------------------------
Uses pre-trained models from ImageNet:
- VGG16: Classic architecture, very deep
- ResNet50: Residual connections, handles gradients well
- MobileNetV2: Lightweight, fast, good for deployment

These models learned general visual features from millions of images.
We freeze their weights and only train the final classification layers.

Expected accuracy: 72-75%
"""

import tensorflow as tf
from tensorflow.keras.applications import VGG16, ResNet50, MobileNetV2
from tensorflow.keras.models import Sequential, Model
from tensorflow.keras.layers import (
    Dense, Dropout, GlobalAveragePooling2D,
    BatchNormalization, Activation, Input
)


def build_transfer_learning_model(
    base_model_name='mobilenet',
    input_shape=(48, 48, 3),  # Note: 3 channels for pre-trained models
    num_classes=7,
    trainable_base=False
):
    """
    Build transfer learning model.

    Args:
        base_model_name: 'vgg16', 'resnet50', or 'mobilenet'
        input_shape: Must be 3 channels (RGB) for ImageNet models
        num_classes: Number of emotion classes
        trainable_base: Whether to fine-tune base model (do this after initial training)

    Returns:
        Keras model
    """

    # Select base model
    if base_model_name.lower() == 'vgg16':
        base_model = VGG16(
            weights='imagenet',
            include_top=False,  # Remove classification head
            input_shape=input_shape
        )
    elif base_model_name.lower() == 'resnet50':
        base_model = ResNet50(
            weights='imagenet',
            include_top=False,
            input_shape=input_shape
        )
    elif base_model_name.lower() == 'mobilenet':
        base_model = MobileNetV2(
            weights='imagenet',
            include_top=False,
            input_shape=input_shape,
            alpha=1.0  # Width multiplier
        )
    else:
        raise ValueError(f"Unknown base model: {base_model_name}")

    # Freeze base model weights initially
    base_model.trainable = trainable_base

    # Build complete model
    model = Sequential([
        base_model,
        GlobalAveragePooling2D(),

        # Custom classification head for emotions
        Dense(512),
        BatchNormalization(),
        Activation('relu'),
        Dropout(0.5),

        Dense(256),
        BatchNormalization(),
        Activation('relu'),
        Dropout(0.5),

        Dense(num_classes, activation='softmax')
    ])

    return model


def build_mobilenet_emotion(input_shape=(48, 48, 3), num_classes=7):
    """
    Optimized MobileNetV2 for emotion detection.
    Recommended for this project: good balance of accuracy and speed.
    """

    base_model = MobileNetV2(
        weights='imagenet',
        include_top=False,
        input_shape=input_shape
    )

    # Freeze all layers initially
    base_model.trainable = False

    # Create new model
    inputs = Input(shape=input_shape)
    x = base_model(inputs, training=False)  # Don't update BatchNorm stats
    x = GlobalAveragePooling2D()(x)

    # Smaller head (MobileNet already has good features)
    x = Dense(256)(x)
    x = BatchNormalization()(x)
    x = Activation('relu')(x)
    x = Dropout(0.5)(x)

    outputs = Dense(num_classes, activation='softmax')(x)

    model = Model(inputs=inputs, outputs=outputs, name='mobilenet_emotion')

    return model


def unfreeze_base_model(model, num_layers_to_unfreeze=20):
    """
    Fine-tune the top layers of the base model.
    Call this after initial training converges.

    Args:
        model: Trained model
        num_layers_to_unfreeze: How many layers from top to make trainable

    Usage:
        # After initial training
        unfreeze_base_model(model, num_layers_to_unfreeze=20)
        model.compile(optimizer=Adam(1e-5), ...)  # Lower learning rate!
        model.fit(...)  # Fine-tune
    """

    # Get the base model (first layer)
    base_model = model.layers[0]

    # Freeze all layers
    base_model.trainable = True

    # Freeze early layers, unfreeze later layers
    for layer in base_model.layers[:-num_layers_to_unfreeze]:
        layer.trainable = False

    print(f"Unfroze top {num_layers_to_unfreeze} layers of base model")
    print(f"Total trainable layers: {len([l for l in base_model.layers if l.trainable])}")


def convert_grayscale_to_rgb(train_generator, test_generator):
    """
    Helper: Pre-trained models need RGB (3 channels).
    If you have grayscale images, you need to convert them.

    In ImageDataGenerator, change:
        color_mode="grayscale"  →  color_mode="rgb"

    Or manually convert:
        gray_image = cv2.cvtColor(gray_image, cv2.COLOR_GRAY2RGB)
    """
    print("NOTE: Change color_mode='rgb' in your ImageDataGenerator!")
    print("Pre-trained models require 3-channel input.")


if __name__ == "__main__":
    print("Building MobileNetV2 Transfer Learning Model...")
    model = build_mobilenet_emotion()
    model.summary()

    # Count parameters
    trainable = sum([tf.keras.backend.count_params(w) for w in model.trainable_weights])
    non_trainable = sum([tf.keras.backend.count_params(w) for w in model.non_trainable_weights])

    print(f"\nTrainable parameters: {trainable:,}")
    print(f"Non-trainable parameters: {non_trainable:,}")
    print(f"Total parameters: {trainable + non_trainable:,}")
    print("\nNote: Most parameters are frozen (pre-trained)!")
