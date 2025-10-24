"""
Model Evaluation
----------------
Comprehensive evaluation with:
- Confusion matrix
- Per-class metrics (precision, recall, F1)
- ROC curves
- Misclassification analysis
"""

import os
import sys
import argparse
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

import tensorflow as tf
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    roc_curve,
    auc
)

# Add parent directory to path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from data.data_loader import create_data_generators


def evaluate_model(model_path, test_dir='test', batch_size=64, save_dir='outputs'):
    """
    Comprehensive model evaluation.

    Args:
        model_path: Path to saved model (.h5 file)
        test_dir: Path to test data
        batch_size: Batch size for evaluation
        save_dir: Where to save evaluation results

    Returns:
        Dictionary with evaluation metrics
    """

    print("="*70)
    print("MODEL EVALUATION")
    print("="*70)
    print(f"Model: {model_path}")
    print(f"Test data: {test_dir}")
    print("="*70)

    # Create output directory
    os.makedirs(save_dir, exist_ok=True)

    # Load model
    print("\n1. Loading model...")
    model = tf.keras.models.load_model(model_path)
    model.summary()

    # Determine input shape
    input_shape = model.input_shape
    img_size = (input_shape[1], input_shape[2])
    color_mode = 'rgb' if input_shape[3] == 3 else 'grayscale'

    print(f"\nModel expects: {img_size} {color_mode} images")

    # Load test data
    print("\n2. Loading test data...")
    _, test_generator = create_data_generators(
        train_dir=test_dir,  # Dummy (won't be used)
        test_dir=test_dir,
        img_size=img_size,
        batch_size=batch_size,
        color_mode=color_mode,
        augmentation=False
    )

    # Get class labels
    class_labels = list(test_generator.class_indices.keys())
    num_classes = len(class_labels)

    print(f"Classes: {class_labels}")

    # Make predictions
    print("\n3. Making predictions...")
    test_generator.reset()
    predictions = model.predict(test_generator, verbose=1)
    y_pred = np.argmax(predictions, axis=1)
    y_true = test_generator.classes

    print(f"Predicted {len(y_pred)} samples")

    # Overall accuracy
    print("\n4. Computing metrics...")
    loss, accuracy = model.evaluate(test_generator, verbose=0)
    print(f"\nOverall Test Accuracy: {accuracy:.4f}")
    print(f"Overall Test Loss: {loss:.4f}")

    # Confusion Matrix
    print("\n5. Generating confusion matrix...")
    cm = confusion_matrix(y_true, y_pred)

    plt.figure(figsize=(12, 10))
    sns.heatmap(
        cm,
        annot=True,
        fmt='d',
        cmap='Blues',
        xticklabels=class_labels,
        yticklabels=class_labels,
        cbar_kws={'label': 'Number of samples'}
    )
    plt.title('Confusion Matrix', fontsize=16, fontweight='bold')
    plt.ylabel('True Label', fontsize=12)
    plt.xlabel('Predicted Label', fontsize=12)
    plt.tight_layout()

    cm_path = os.path.join(save_dir, 'confusion_matrix.png')
    plt.savefig(cm_path, dpi=300)
    print(f"Saved confusion matrix to: {cm_path}")
    plt.close()

    # Normalized confusion matrix (percentages)
    cm_normalized = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis]

    plt.figure(figsize=(12, 10))
    sns.heatmap(
        cm_normalized,
        annot=True,
        fmt='.2%',
        cmap='YlOrRd',
        xticklabels=class_labels,
        yticklabels=class_labels,
        cbar_kws={'label': 'Percentage'}
    )
    plt.title('Normalized Confusion Matrix (%)', fontsize=16, fontweight='bold')
    plt.ylabel('True Label', fontsize=12)
    plt.xlabel('Predicted Label', fontsize=12)
    plt.tight_layout()

    cm_norm_path = os.path.join(save_dir, 'confusion_matrix_normalized.png')
    plt.savefig(cm_norm_path, dpi=300)
    print(f"Saved normalized confusion matrix to: {cm_norm_path}")
    plt.close()

    # Classification Report
    print("\n6. Classification Report:")
    print("="*70)
    report = classification_report(
        y_true,
        y_pred,
        target_names=class_labels,
        digits=4
    )
    print(report)

    # Save report to file
    report_path = os.path.join(save_dir, 'classification_report.txt')
    with open(report_path, 'w') as f:
        f.write("CLASSIFICATION REPORT\n")
        f.write("="*70 + "\n")
        f.write(f"Model: {model_path}\n")
        f.write(f"Overall Accuracy: {accuracy:.4f}\n\n")
        f.write(report)
    print(f"Saved report to: {report_path}")

    # Per-class accuracy visualization
    print("\n7. Per-class accuracy...")
    class_accuracies = cm.diagonal() / cm.sum(axis=1)

    plt.figure(figsize=(12, 6))
    bars = plt.bar(class_labels, class_accuracies, color='steelblue', alpha=0.7)

    # Color code bars
    for i, bar in enumerate(bars):
        if class_accuracies[i] < 0.5:
            bar.set_color('red')
        elif class_accuracies[i] < 0.7:
            bar.set_color('orange')
        else:
            bar.set_color('green')

    plt.axhline(y=accuracy, color='black', linestyle='--', label=f'Overall: {accuracy:.2%}')
    plt.ylabel('Accuracy', fontsize=12)
    plt.xlabel('Emotion', fontsize=12)
    plt.title('Per-Class Accuracy', fontsize=16, fontweight='bold')
    plt.ylim(0, 1)
    plt.legend()
    plt.grid(axis='y', alpha=0.3)

    # Add values on top of bars
    for i, (label, acc) in enumerate(zip(class_labels, class_accuracies)):
        plt.text(i, acc + 0.02, f'{acc:.2%}', ha='center', va='bottom', fontweight='bold')

    plt.tight_layout()
    acc_path = os.path.join(save_dir, 'per_class_accuracy.png')
    plt.savefig(acc_path, dpi=300)
    print(f"Saved per-class accuracy to: {acc_path}")
    plt.close()

    # Most confused pairs
    print("\n8. Most confused emotion pairs:")
    print("-" * 50)

    # Get off-diagonal elements (misclassifications)
    confused_pairs = []
    for i in range(num_classes):
        for j in range(num_classes):
            if i != j:  # Not diagonal
                confused_pairs.append((
                    class_labels[i],
                    class_labels[j],
                    cm[i, j]
                ))

    # Sort by count
    confused_pairs.sort(key=lambda x: x[2], reverse=True)

    print(f"{'True':<12} {'Predicted':<12} {'Count':<10}")
    print("-" * 50)
    for true_label, pred_label, count in confused_pairs[:10]:
        print(f"{true_label:<12} {pred_label:<12} {count:<10}")

    # Summary statistics
    print("\n" + "="*70)
    print("SUMMARY")
    print("="*70)
    print(f"Best performing class: {class_labels[np.argmax(class_accuracies)]} ({max(class_accuracies):.2%})")
    print(f"Worst performing class: {class_labels[np.argmin(class_accuracies)]} ({min(class_accuracies):.2%})")
    print(f"Average class accuracy: {np.mean(class_accuracies):.2%}")
    print(f"Overall accuracy: {accuracy:.2%}")
    print("="*70)

    # Return results
    results = {
        'accuracy': accuracy,
        'loss': loss,
        'confusion_matrix': cm,
        'class_accuracies': class_accuracies,
        'predictions': predictions,
        'y_true': y_true,
        'y_pred': y_pred,
        'class_labels': class_labels
    }

    return results


def main():
    """Command-line interface for evaluation."""

    parser = argparse.ArgumentParser(description='Evaluate emotion detection model')

    parser.add_argument('--model', type=str, required=True,
                        help='Path to saved model (.h5 file)')

    parser.add_argument('--test-dir', type=str, default='test',
                        help='Path to test data directory')

    parser.add_argument('--batch-size', type=int, default=64,
                        help='Batch size for evaluation')

    parser.add_argument('--save-dir', type=str, default='outputs/evaluation',
                        help='Directory to save evaluation results')

    args = parser.parse_args()

    # Evaluate
    results = evaluate_model(
        model_path=args.model,
        test_dir=args.test_dir,
        batch_size=args.batch_size,
        save_dir=args.save_dir
    )

    print("\nEvaluation complete!")
    print(f"Results saved to: {args.save_dir}")


if __name__ == "__main__":
    main()
