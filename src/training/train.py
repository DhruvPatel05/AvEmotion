"""
Complete Training Pipeline
---------------------------
Production-quality training script with:
- Multiple model architectures
- Callbacks (ModelCheckpoint, EarlyStopping, ReduceLROnPlateau)
- Proper evaluation
- Visualization
- Model saving
"""

import os
import sys
import argparse
from datetime import datetime

import tensorflow as tf
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import (
    ModelCheckpoint,
    EarlyStopping,
    ReduceLROnPlateau,
    TensorBoard,
    CSVLogger
)

# Add parent directory to path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from models.baseline_improved import build_baseline_improved
from models.deep_cnn import build_deep_cnn
from models.transfer_learning import build_mobilenet_emotion
from data.data_loader import create_data_generators


def train_model(
    model_name='baseline',
    train_dir='train',
    test_dir='test',
    epochs=30,
    batch_size=64,
    learning_rate=0.001,
    img_size=48,
    use_augmentation=True,
    save_dir='models/saved'
):
    """
    Train emotion detection model.

    Args:
        model_name: 'baseline', 'deep', or 'mobilenet'
        train_dir: Path to training data
        test_dir: Path to test data
        epochs: Maximum number of epochs
        batch_size: Images per batch
        learning_rate: Initial learning rate
        img_size: Image size (assumes square images)
        use_augmentation: Whether to use data augmentation
        save_dir: Where to save trained model

    Returns:
        Trained model and training history
    """

    print("="*70)
    print("EMOTION DETECTION MODEL TRAINING")
    print("="*70)
    print(f"Model: {model_name}")
    print(f"Epochs: {epochs}")
    print(f"Batch size: {batch_size}")
    print(f"Learning rate: {learning_rate}")
    print(f"Image size: {img_size}x{img_size}")
    print(f"Augmentation: {use_augmentation}")
    print("="*70)

    # Create output directories
    os.makedirs(save_dir, exist_ok=True)
    os.makedirs('logs', exist_ok=True)
    os.makedirs('outputs', exist_ok=True)

    # Determine color mode
    color_mode = 'rgb' if model_name == 'mobilenet' else 'grayscale'
    channels = 3 if color_mode == 'rgb' else 1

    # Load data
    print("\n1. Loading data...")
    train_generator, test_generator = create_data_generators(
        train_dir=train_dir,
        test_dir=test_dir,
        img_size=(img_size, img_size),
        batch_size=batch_size,
        color_mode=color_mode,
        augmentation=use_augmentation
    )

    num_classes = train_generator.num_classes

    # Build model
    print(f"\n2. Building {model_name} model...")
    if model_name == 'baseline':
        model = build_baseline_improved(
            input_shape=(img_size, img_size, channels),
            num_classes=num_classes
        )
    elif model_name == 'deep':
        model = build_deep_cnn(
            input_shape=(img_size, img_size, channels),
            num_classes=num_classes,
            use_gap=True
        )
    elif model_name == 'mobilenet':
        model = build_mobilenet_emotion(
            input_shape=(img_size, img_size, 3),
            num_classes=num_classes
        )
    else:
        raise ValueError(f"Unknown model: {model_name}")

    # Compile model
    print("\n3. Compiling model...")
    model.compile(
        optimizer=Adam(learning_rate=learning_rate),
        loss='categorical_crossentropy',
        metrics=['accuracy']
    )

    # Print model summary
    model.summary()
    print(f"\nTotal parameters: {model.count_params():,}")

    # Setup callbacks
    print("\n4. Setting up callbacks...")

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    model_filename = f"{model_name}_{timestamp}"

    callbacks = [
        # Save best model based on validation accuracy
        ModelCheckpoint(
            filepath=os.path.join(save_dir, f'{model_filename}_best.h5'),
            monitor='val_accuracy',
            save_best_only=True,
            verbose=1,
            mode='max'
        ),

        # Stop training if validation accuracy doesn't improve
        EarlyStopping(
            monitor='val_accuracy',
            patience=10,  # Wait 10 epochs before stopping
            restore_best_weights=True,
            verbose=1,
            mode='max'
        ),

        # Reduce learning rate when validation accuracy plateaus
        ReduceLROnPlateau(
            monitor='val_accuracy',
            factor=0.5,  # Multiply LR by 0.5
            patience=5,   # Wait 5 epochs before reducing
            min_lr=1e-7,
            verbose=1,
            mode='max'
        ),

        # TensorBoard for visualization
        TensorBoard(
            log_dir=os.path.join('logs', model_filename),
            histogram_freq=0,  # Set to 1 to visualize weights
            write_graph=True
        ),

        # CSV logger to save metrics
        CSVLogger(
            filename=os.path.join('outputs', f'{model_filename}_training.csv'),
            separator=',',
            append=False
        )
    ]

    print("Callbacks configured:")
    print("  - ModelCheckpoint: Save best model")
    print("  - EarlyStopping: Stop if no improvement for 10 epochs")
    print("  - ReduceLROnPlateau: Reduce LR if plateau for 5 epochs")
    print("  - TensorBoard: Log metrics for visualization")
    print("  - CSVLogger: Save training history to CSV")

    # Train model
    print("\n5. Starting training...")
    print("="*70)

    history = model.fit(
        train_generator,
        epochs=epochs,
        validation_data=test_generator,
        callbacks=callbacks,
        verbose=1  # Show progress bar
    )

    print("\n" + "="*70)
    print("Training completed!")
    print("="*70)

    # Save final model
    final_model_path = os.path.join(save_dir, f'{model_filename}_final.h5')
    model.save(final_model_path)
    print(f"\nFinal model saved to: {final_model_path}")

    # Print best results
    best_epoch = history.history['val_accuracy'].index(max(history.history['val_accuracy']))
    best_val_acc = max(history.history['val_accuracy'])
    best_train_acc = history.history['accuracy'][best_epoch]

    print(f"\nBest results (Epoch {best_epoch + 1}):")
    print(f"  Training accuracy:   {best_train_acc:.4f}")
    print(f"  Validation accuracy: {best_val_acc:.4f}")
    print(f"  Overfitting gap:     {best_train_acc - best_val_acc:.4f}")

    return model, history


def main():
    """Command-line interface for training."""

    parser = argparse.ArgumentParser(description='Train emotion detection model')

    parser.add_argument('--model', type=str, default='baseline',
                        choices=['baseline', 'deep', 'mobilenet'],
                        help='Model architecture to use')

    parser.add_argument('--train-dir', type=str, default='train',
                        help='Path to training data directory')

    parser.add_argument('--test-dir', type=str, default='test',
                        help='Path to test data directory')

    parser.add_argument('--epochs', type=int, default=30,
                        help='Maximum number of epochs')

    parser.add_argument('--batch-size', type=int, default=64,
                        help='Batch size')

    parser.add_argument('--learning-rate', type=float, default=0.001,
                        help='Initial learning rate')

    parser.add_argument('--img-size', type=int, default=48,
                        help='Image size (height and width)')

    parser.add_argument('--no-augmentation', action='store_true',
                        help='Disable data augmentation')

    parser.add_argument('--save-dir', type=str, default='models/saved',
                        help='Directory to save trained models')

    args = parser.parse_args()

    # Train model
    model, history = train_model(
        model_name=args.model,
        train_dir=args.train_dir,
        test_dir=args.test_dir,
        epochs=args.epochs,
        batch_size=args.batch_size,
        learning_rate=args.learning_rate,
        img_size=args.img_size,
        use_augmentation=not args.no_augmentation,
        save_dir=args.save_dir
    )

    print("\nTraining complete! Next steps:")
    print("1. Visualize results: python src/evaluation/visualize.py")
    print("2. Evaluate model: python src/evaluation/evaluate.py --model <path_to_model>")
    print("3. Run inference: python src/inference/predict.py --model <path_to_model>")


if __name__ == "__main__":
    main()
