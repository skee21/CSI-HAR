"""Phase 4: Training Loop for CSI Activity Recognition CNN.

Trains the CSIActivityCNN on Recurrence Plot features generated in Phase 3.
Implements:
    - WeightedRandomSampler for balanced mini-batches
    - Weighted CrossEntropyLoss with Empty bias for false-positive reduction
    - Early stopping on validation loss
    - Per-class metrics: Classification Report + Confusion Matrix

Usage:
    python train.py [--epochs 100] [--batch-size 32] [--lr 1e-3] [--patience 15]
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset, WeightedRandomSampler
from sklearn.metrics import classification_report, confusion_matrix

from model import CSIActivityCNN, count_parameters


# Label names for reporting
LABEL_NAMES = ['empty', 'walking']


def compute_class_weights(y: np.ndarray, num_classes: int) -> torch.Tensor:
    """Compute inverse-frequency class weights for CrossEntropyLoss.

    Parameters
    ----------
    y : ndarray, shape (N,)
        Integer labels.
    num_classes : int

    Returns
    -------
    weights : Tensor, shape (num_classes,)
        Inverse frequency weights, normalized so they sum to num_classes.
    """
    counts = np.bincount(y, minlength=num_classes).astype(np.float64)
    # Avoid division by zero for missing classes
    counts = np.maximum(counts, 1.0)
    inv_freq = 1.0 / counts
    # Normalize so weights sum to num_classes
    weights = inv_freq / inv_freq.sum() * num_classes
    return torch.tensor(weights, dtype=torch.float32)


def compute_sample_weights(y: np.ndarray, num_classes: int) -> torch.Tensor:
    """Compute per-sample weights for WeightedRandomSampler.

    Each sample's weight = 1 / (count of its class), ensuring every class
    is sampled with equal probability per epoch.

    Parameters
    ----------
    y : ndarray, shape (N,)
    num_classes : int

    Returns
    -------
    sample_weights : Tensor, shape (N,)
    """
    counts = np.bincount(y, minlength=num_classes).astype(np.float64)
    counts = np.maximum(counts, 1.0)
    class_weights = 1.0 / counts
    sample_weights = class_weights[y]
    return torch.tensor(sample_weights, dtype=torch.float64)


def evaluate(model: nn.Module, loader: DataLoader,
             criterion: nn.Module, device: torch.device) -> tuple[float, float,
                                                                    np.ndarray,
                                                                    np.ndarray]:
    """Evaluate model on a dataset.

    Returns
    -------
    avg_loss : float
    accuracy : float
    all_preds : ndarray
    all_labels : ndarray
    """
    model.eval()
    total_loss = 0.0
    correct = 0
    total = 0
    all_preds = []
    all_labels = []

    with torch.no_grad():
        for X_batch, y_batch in loader:
            X_batch = X_batch.to(device)
            y_batch = y_batch.to(device)

            logits = model(X_batch)
            loss = criterion(logits, y_batch)

            total_loss += loss.item() * X_batch.size(0)
            preds = logits.argmax(dim=1)
            correct += (preds == y_batch).sum().item()
            total += X_batch.size(0)

            all_preds.append(preds.cpu().numpy())
            all_labels.append(y_batch.cpu().numpy())

    avg_loss = total_loss / total if total > 0 else 0.0
    accuracy = correct / total if total > 0 else 0.0
    all_preds = np.concatenate(all_preds)
    all_labels = np.concatenate(all_labels)
    return avg_loss, accuracy, all_preds, all_labels


def main():
    parser = argparse.ArgumentParser(
        description="Phase 4 - Train CSI Activity Recognition CNN"
    )
    parser.add_argument('--epochs', type=int, default=100,
                        help="Maximum training epochs (default: 100)")
    parser.add_argument('--batch-size', type=int, default=32,
                        help="Mini-batch size (default: 32)")
    parser.add_argument('--lr', type=float, default=1e-3,
                        help="Learning rate (default: 1e-3)")
    parser.add_argument('--patience', type=int, default=15,
                        help="Early stopping patience (default: 15)")
    parser.add_argument('--dropout', type=float, default=0.3,
                        help="Dropout rate (default: 0.3)")
    args = parser.parse_args()

    # Paths
    features_dir = Path(__file__).parent / 'data' / 'features'
    models_dir = Path(__file__).parent / 'models'
    models_dir.mkdir(parents=True, exist_ok=True)

    # Device
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    print("Phase 4: CNN Training")
    print(f"  Device:     {device}")
    print(f"  Epochs:     {args.epochs}")
    print(f"  Batch size: {args.batch_size}")
    print(f"  LR:         {args.lr}")
    print(f"  Patience:   {args.patience}")
    print(f"  Dropout:    {args.dropout}")

    # ------------------------------------------------------------------
    # Load data
    # ------------------------------------------------------------------
    X_train = np.load(features_dir / 'X_train.npy')
    y_train = np.load(features_dir / 'y_train.npy')
    X_test = np.load(features_dir / 'X_test.npy')
    y_test = np.load(features_dir / 'y_test.npy')

    # Filter out Falling class (label 2) -- binary classification only
    train_mask = y_train != 2
    X_train = X_train[train_mask]
    y_train = y_train[train_mask]
    test_mask = y_test != 2
    X_test = X_test[test_mask]
    y_test = y_test[test_mask]

    num_classes = len(LABEL_NAMES)

    print(f"\n  Train: {X_train.shape[0]} samples")
    print(f"  Test:  {X_test.shape[0]} samples")
    print(f"  Classes: {num_classes}")

    # Train class distribution
    print("\n  Train class distribution:")
    for i, name in enumerate(LABEL_NAMES):
        count = (y_train == i).sum()
        print(f"    {name:>10s}: {count:>5d} ({count / len(y_train) * 100:.1f}%)")

    # ------------------------------------------------------------------
    # Class weights + WeightedRandomSampler
    # ------------------------------------------------------------------
    class_weights = compute_class_weights(y_train, num_classes)
    sample_weights = compute_sample_weights(y_train, num_classes)

    print(f"\n  Dynamic class weights (sampler): {class_weights.tolist()}")

    # Convert to tensors
    X_train_t = torch.tensor(X_train, dtype=torch.float32)
    y_train_t = torch.tensor(y_train, dtype=torch.long)
    X_test_t = torch.tensor(X_test, dtype=torch.float32)
    y_test_t = torch.tensor(y_test, dtype=torch.long)

    train_dataset = TensorDataset(X_train_t, y_train_t)
    test_dataset = TensorDataset(X_test_t, y_test_t)

    # WeightedRandomSampler ensures balanced batches
    sampler = WeightedRandomSampler(
        weights=sample_weights,
        num_samples=len(sample_weights),
        replacement=True,
    )

    train_loader = DataLoader(
        train_dataset, batch_size=args.batch_size,
        sampler=sampler, drop_last=False,
    )
    test_loader = DataLoader(
        test_dataset, batch_size=args.batch_size,
        shuffle=False, drop_last=False,
    )

    # ------------------------------------------------------------------
    # Model
    # ------------------------------------------------------------------
    model = CSIActivityCNN(num_classes=num_classes, dropout=args.dropout)
    model = model.to(device)

    total_params = count_parameters(model)
    print(f"\n  Model parameters: {total_params:,}")
    print(f"  Under 500k limit: {'YES' if total_params < 500_000 else 'NO'}")

    # ------------------------------------------------------------------
    # Loss + Optimizer
    # ------------------------------------------------------------------
    # Empty Bias: penalize errors on Empty (label 0) 1.2x more,
    # forcing the model to default to Empty unless highly confident.
    # This MUST match the weights in live_inference.py (GUI retrain,
    # headless retrain, and ContinualLearningThread).
    criterion = nn.CrossEntropyLoss(
        weight=torch.tensor([1.2, 1.0], dtype=torch.float32).to(device)
    )
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode='min', factor=0.5, patience=7,
    )

    # ------------------------------------------------------------------
    # Training loop with early stopping
    # ------------------------------------------------------------------
    best_val_loss = float('inf')
    best_epoch = 0
    patience_counter = 0
    best_model_path = models_dir / 'csi_activity_cnn.pth'

    print(f"\n{'='*70}")
    print(f"{'Epoch':>5s}  {'Train Loss':>10s}  {'Train Acc':>9s}  "
          f"{'Val Loss':>10s}  {'Val Acc':>9s}  {'LR':>10s}  {'Status'}")
    print(f"{'='*70}")

    t0 = time.time()
    epoch_history = []

    for epoch in range(1, args.epochs + 1):
        # --- Train ---
        model.train()
        train_loss = 0.0
        train_correct = 0
        train_total = 0

        for X_batch, y_batch in train_loader:
            X_batch = X_batch.to(device)
            y_batch = y_batch.to(device)

            optimizer.zero_grad()
            logits = model(X_batch)
            loss = criterion(logits, y_batch)
            loss.backward()
            optimizer.step()

            train_loss += loss.item() * X_batch.size(0)
            preds = logits.argmax(dim=1)
            train_correct += (preds == y_batch).sum().item()
            train_total += X_batch.size(0)

        train_loss /= train_total
        train_acc = train_correct / train_total

        # --- Validate ---
        val_loss, val_acc, _, _ = evaluate(model, test_loader, criterion, device)

        # Learning rate schedule
        scheduler.step(val_loss)
        current_lr = optimizer.param_groups[0]['lr']

        # --- Early stopping check ---
        status = ""
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_epoch = epoch
            patience_counter = 0
            torch.save(model.state_dict(), best_model_path)
            status = "* saved"
        else:
            patience_counter += 1
            if patience_counter >= args.patience:
                status = "STOP"

        # Print every 5 epochs or on save/stop
        if epoch % 5 == 0 or epoch == 1 or status:
            print(f"{epoch:>5d}  {train_loss:>10.4f}  {train_acc:>8.1%}  "
                  f"{val_loss:>10.4f}  {val_acc:>8.1%}  {current_lr:>10.6f}  "
                  f"{status}")

        epoch_history.append({
            'epoch': epoch,
            'train_loss': round(train_loss, 6),
            'train_acc': round(train_acc, 6),
            'val_loss': round(val_loss, 6),
            'val_acc': round(val_acc, 6),
            'lr': current_lr,
        })

        if patience_counter >= args.patience:
            print(f"\nEarly stopping at epoch {epoch} "
                  f"(best epoch: {best_epoch}, best val loss: {best_val_loss:.4f})")
            break

    elapsed = time.time() - t0
    print(f"\nTraining completed in {elapsed:.1f}s")

    # Save per-epoch history
    history_path = models_dir / 'training_history.json'
    with open(history_path, 'w') as f:
        json.dump(epoch_history, f, indent=2)
    print(f"  Training history saved to: {history_path}")

    # ------------------------------------------------------------------
    # Final evaluation on best model
    # ------------------------------------------------------------------
    print(f"\n{'='*70}")
    print(f"Final Evaluation (best model from epoch {best_epoch})")
    print(f"{'='*70}")

    model.load_state_dict(torch.load(best_model_path, weights_only=True))
    val_loss, val_acc, preds, labels = evaluate(
        model, test_loader, criterion, device
    )

    print(f"\n  Test Loss:     {val_loss:.4f}")
    print(f"  Test Accuracy: {val_acc:.1%}")

    # Classification Report
    print(f"\n  Classification Report:")
    report = classification_report(
        labels, preds, target_names=LABEL_NAMES, digits=3, zero_division=0
    )
    for line in report.split('\n'):
        print(f"    {line}")

    # Confusion Matrix
    cm = confusion_matrix(labels, preds, labels=list(range(num_classes)))
    print(f"\n  Confusion Matrix:")
    # Header
    header = "  " + " " * 12 + "  ".join(f"{n:>8s}" for n in LABEL_NAMES)
    print(f"    {'Predicted:':>12s}")
    print(f"    {header}")
    for i, name in enumerate(LABEL_NAMES):
        row = "  ".join(f"{cm[i, j]:>8d}" for j in range(num_classes))
        print(f"    {name:>12s}  {row}")

    # Save final model info
    info_path = models_dir / 'training_info.txt'
    with open(info_path, 'w') as f:
        f.write(f"Best epoch: {best_epoch}\n")
        f.write(f"Best val loss: {best_val_loss:.4f}\n")
        f.write(f"Test accuracy: {val_acc:.4f}\n")
        f.write(f"Parameters: {total_params}\n")
        f.write(f"Training time: {elapsed:.1f}s\n")
        f.write(f"\nClassification Report:\n{report}\n")
        f.write(f"\nConfusion Matrix:\n{cm}\n")

    # Save test set probabilities for ROC curves
    # Re-evaluate to get softmax probabilities
    all_probs = []
    all_test_labels = []
    model.eval()
    with torch.no_grad():
        for X_batch, y_batch in test_loader:
            X_batch = X_batch.to(device)
            logits = model(X_batch)
            probs_batch = torch.softmax(logits, dim=1).cpu().numpy()
            all_probs.append(probs_batch)
            all_test_labels.append(y_batch.numpy())
    all_probs = np.concatenate(all_probs)
    all_test_labels = np.concatenate(all_test_labels)

    probs_path = models_dir / 'test_probabilities.npz'
    np.savez(probs_path,
             probabilities=all_probs,
             labels=all_test_labels,
             predictions=preds)
    print(f"  Test probabilities saved to: {probs_path}")

    print(f"\n  Model saved to: {best_model_path}")
    print(f"  Training info:  {info_path}")
    print("\nDone!")


if __name__ == '__main__':
    main()
