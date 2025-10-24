"""
Training Visualization
----------------------
Visualize training history from CSV logs or history objects.
"""

import os
import sys
import argparse
import pandas as pd
import matplotlib.pyplot as plt
import numpy as np

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def plot_training_history(csv_path, save_dir='outputs/visualization'):
    """
    Plot training history from CSV file.

    Args:
        csv_path: Path to CSV file with training history
        save_dir: Where to save plots

    Returns:
        None
    """

    print("="*70)
    print("TRAINING HISTORY VISUALIZATION")
    print("="*70)
    print(f"CSV file: {csv_path}")
    print("="*70)

    # Create output directory
    os.makedirs(save_dir, exist_ok=True)

    # Load data
    print("\nLoading training history...")
    df = pd.read_csv(csv_path)

    print(f"Loaded {len(df)} epochs")
    print(f"Columns: {list(df.columns)}")

    # Check for required columns
    required_cols = ['accuracy', 'val_accuracy', 'loss', 'val_loss']
    if not all(col in df.columns for col in required_cols):
        print(f"ERROR: CSV must contain columns: {required_cols}")
        return

    epochs = df['epoch'].values if 'epoch' in df.columns else np.arange(len(df))

    # Create figure with 2 subplots
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6))

    # Plot 1: Accuracy
    ax1.plot(epochs, df['accuracy'], 'o-', label='Training', linewidth=2, markersize=6)
    ax1.plot(epochs, df['val_accuracy'], 's-', label='Validation', linewidth=2, markersize=6)
    ax1.set_xlabel('Epoch', fontsize=12)
    ax1.set_ylabel('Accuracy', fontsize=12)
    ax1.set_title('Model Accuracy', fontsize=14, fontweight='bold')
    ax1.legend(fontsize=11)
    ax1.grid(True, alpha=0.3)

    # Mark best epoch
    best_epoch = df['val_accuracy'].idxmax()
    best_val_acc = df['val_accuracy'].max()
    ax1.axvline(x=best_epoch, color='red', linestyle='--', alpha=0.5)
    ax1.annotate(
        f'Best: {best_val_acc:.4f}\nEpoch {best_epoch}',
        xy=(best_epoch, best_val_acc),
        xytext=(best_epoch + len(df)*0.1, best_val_acc - 0.05),
        arrowprops=dict(arrowstyle='->', color='red'),
        fontsize=10,
        bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5)
    )

    # Plot 2: Loss
    ax2.plot(epochs, df['loss'], 'o-', label='Training', linewidth=2, markersize=6)
    ax2.plot(epochs, df['val_loss'], 's-', label='Validation', linewidth=2, markersize=6)
    ax2.set_xlabel('Epoch', fontsize=12)
    ax2.set_ylabel('Loss', fontsize=12)
    ax2.set_title('Model Loss', fontsize=14, fontweight='bold')
    ax2.legend(fontsize=11)
    ax2.grid(True, alpha=0.3)

    # Mark best epoch (lowest val loss)
    best_loss_epoch = df['val_loss'].idxmin()
    best_val_loss = df['val_loss'].min()
    ax2.axvline(x=best_loss_epoch, color='red', linestyle='--', alpha=0.5)
    ax2.annotate(
        f'Best: {best_val_loss:.4f}\nEpoch {best_loss_epoch}',
        xy=(best_loss_epoch, best_val_loss),
        xytext=(best_loss_epoch + len(df)*0.1, best_val_loss + (df['val_loss'].max() - best_val_loss)*0.2),
        arrowprops=dict(arrowstyle='->', color='red'),
        fontsize=10,
        bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5)
    )

    plt.tight_layout()

    # Save
    output_path = os.path.join(save_dir, 'training_history.png')
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    print(f"\nSaved training history plot to: {output_path}")
    plt.close()

    # Additional plot: Overfitting analysis
    fig, ax = plt.subplots(figsize=(12, 6))

    gap = df['accuracy'] - df['val_accuracy']

    ax.plot(epochs, gap, 'o-', color='purple', linewidth=2, markersize=6)
    ax.axhline(y=0, color='green', linestyle='--', alpha=0.5, label='No overfitting')
    ax.axhline(y=0.1, color='orange', linestyle='--', alpha=0.5, label='Moderate overfitting')
    ax.axhline(y=0.2, color='red', linestyle='--', alpha=0.5, label='Severe overfitting')

    ax.fill_between(epochs, 0, gap, where=(gap > 0), color='red', alpha=0.2)
    ax.set_xlabel('Epoch', fontsize=12)
    ax.set_ylabel('Train Acc - Val Acc', fontsize=12)
    ax.set_title('Overfitting Analysis', fontsize=14, fontweight='bold')
    ax.legend(fontsize=10)
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    overfit_path = os.path.join(save_dir, 'overfitting_analysis.png')
    plt.savefig(overfit_path, dpi=300, bbox_inches='tight')
    print(f"Saved overfitting analysis to: {overfit_path}")
    plt.close()

    # Learning rate plot (if available)
    if 'lr' in df.columns:
        fig, ax = plt.subplots(figsize=(12, 6))
        ax.plot(epochs, df['lr'], 'o-', color='darkblue', linewidth=2, markersize=6)
        ax.set_xlabel('Epoch', fontsize=12)
        ax.set_ylabel('Learning Rate', fontsize=12)
        ax.set_title('Learning Rate Schedule', fontsize=14, fontweight='bold')
        ax.set_yscale('log')
        ax.grid(True, alpha=0.3)

        plt.tight_layout()
        lr_path = os.path.join(save_dir, 'learning_rate.png')
        plt.savefig(lr_path, dpi=300, bbox_inches='tight')
        print(f"Saved learning rate plot to: {lr_path}")
        plt.close()

    # Print summary
    print("\n" + "="*70)
    print("TRAINING SUMMARY")
    print("="*70)
    print(f"Total epochs: {len(df)}")
    print(f"Best validation accuracy: {best_val_acc:.4f} (epoch {best_epoch})")
    print(f"Best validation loss: {best_val_loss:.4f} (epoch {best_loss_epoch})")
    print(f"Final train accuracy: {df['accuracy'].iloc[-1]:.4f}")
    print(f"Final val accuracy: {df['val_accuracy'].iloc[-1]:.4f}")
    print(f"Final overfitting gap: {gap.iloc[-1]:.4f}")

    if gap.iloc[-1] > 0.15:
        print("\nWARNING: High overfitting detected!")
        print("  - Consider stronger data augmentation")
        print("  - Add more dropout")
        print("  - Reduce model complexity")
    elif gap.iloc[-1] < 0:
        print("\nNOTE: Validation accuracy higher than training?")
        print("  - This can happen with dropout/augmentation")
        print("  - Or validation set is easier")

    print("="*70)


def compare_models(csv_paths, labels, save_dir='outputs/comparison'):
    """
    Compare multiple training runs.

    Args:
        csv_paths: List of paths to CSV files
        labels: List of labels for each run
        save_dir: Where to save comparison plots
    """

    os.makedirs(save_dir, exist_ok=True)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6))

    colors = plt.cm.tab10(np.linspace(0, 1, len(csv_paths)))

    for i, (csv_path, label) in enumerate(zip(csv_paths, labels)):
        df = pd.read_csv(csv_path)
        epochs = df['epoch'].values if 'epoch' in df.columns else np.arange(len(df))

        # Plot validation accuracy
        ax1.plot(epochs, df['val_accuracy'], '-', label=label,
                 color=colors[i], linewidth=2)

        # Plot validation loss
        ax2.plot(epochs, df['val_loss'], '-', label=label,
                 color=colors[i], linewidth=2)

    ax1.set_xlabel('Epoch', fontsize=12)
    ax1.set_ylabel('Validation Accuracy', fontsize=12)
    ax1.set_title('Model Comparison - Accuracy', fontsize=14, fontweight='bold')
    ax1.legend(fontsize=10)
    ax1.grid(True, alpha=0.3)

    ax2.set_xlabel('Epoch', fontsize=12)
    ax2.set_ylabel('Validation Loss', fontsize=12)
    ax2.set_title('Model Comparison - Loss', fontsize=14, fontweight='bold')
    ax2.legend(fontsize=10)
    ax2.grid(True, alpha=0.3)

    plt.tight_layout()
    comp_path = os.path.join(save_dir, 'model_comparison.png')
    plt.savefig(comp_path, dpi=300, bbox_inches='tight')
    print(f"Saved model comparison to: {comp_path}")
    plt.close()


def main():
    """Command-line interface."""

    parser = argparse.ArgumentParser(description='Visualize training history')

    parser.add_argument('--csv', type=str, required=True,
                        help='Path to training CSV file')

    parser.add_argument('--save-dir', type=str, default='outputs/visualization',
                        help='Directory to save plots')

    args = parser.parse_args()

    plot_training_history(args.csv, args.save_dir)


if __name__ == "__main__":
    main()
