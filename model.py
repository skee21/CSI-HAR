"""Phase 4: Lightweight Deep Learning Architecture for CSI Activity Recognition.

A custom, efficient 2D-CNN designed for classifying 64x64 Recurrence Plot
images into three activity classes: Empty (0), Walking (1), Falling (2).

Architecture:
    Input:  (batch, 1, 64, 64) -- single-channel RP image
    Conv blocks: 3 layers (16 -> 32 -> 64 channels) with BatchNorm + ReLU + MaxPool
    Classifier: GlobalAvgPool -> Dropout -> FC(64, 128) -> ReLU -> Dropout -> FC(128, 3)
    Output: (batch, 3) -- raw logits for 3 classes

Target: < 500k total parameters for edge deployment (Raspberry Pi / ESP32-S3).

Usage:
    from model import CSIActivityCNN, count_parameters

    model = CSIActivityCNN(num_classes=3, dropout=0.3)
    print(f"Parameters: {count_parameters(model):,}")
    logits = model(torch.randn(1, 1, 64, 64))
"""
from __future__ import annotations

import torch
import torch.nn as nn


class CSIActivityCNN(nn.Module):
    """Lightweight 2D-CNN for CSI Recurrence Plot classification.

    Parameters
    ----------
    num_classes : int
        Number of output classes (default: 3).
    dropout : float
        Dropout probability for regularization (default: 0.3).
    """

    def __init__(self, num_classes: int = 3, dropout: float = 0.3):
        super().__init__()

        # ----------------------------------------------------------
        # Feature extractor: 3 conv blocks
        # Input: (B, 1, 64, 64)
        # ----------------------------------------------------------

        # Block 1: 1 -> 16 channels, 64x64 -> 32x32
        self.block1 = nn.Sequential(
            nn.Conv2d(1, 16, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(16),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
        )

        # Block 2: 16 -> 32 channels, 32x32 -> 16x16
        self.block2 = nn.Sequential(
            nn.Conv2d(16, 32, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
        )

        # Block 3: 32 -> 64 channels, 16x16 -> 8x8
        self.block3 = nn.Sequential(
            nn.Conv2d(32, 64, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
        )

        # After 3 blocks: (B, 64, 8, 8) = 4096 features

        # ----------------------------------------------------------
        # Classifier: Global Average Pooling reduces (B, 64, 8, 8) -> (B, 64)
        # This eliminates the massive FC layer (64*8*8=4096 -> 128 = 524k params)
        # and keeps total model well under 500k parameters.
        # ----------------------------------------------------------
        self.pool = nn.AdaptiveAvgPool2d(1)  # (B, 64, 8, 8) -> (B, 64, 1, 1)

        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(p=dropout),
            nn.Linear(64, 128),
            nn.ReLU(inplace=True),
            nn.Dropout(p=dropout),
            nn.Linear(128, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass.

        Parameters
        ----------
        x : Tensor, shape (B, 1, 64, 64)

        Returns
        -------
        logits : Tensor, shape (B, num_classes)
        """
        x = self.block1(x)
        x = self.block2(x)
        x = self.block3(x)
        x = self.pool(x)
        x = self.classifier(x)
        return x


def count_parameters(model: nn.Module) -> int:
    """Count the total number of trainable parameters."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


# Quick sanity check when run directly
if __name__ == '__main__':
    model = CSIActivityCNN(num_classes=3, dropout=0.3)
    total = count_parameters(model)
    print(f"CSIActivityCNN")
    print(f"  Total parameters: {total:,}")
    print(f"  Under 500k limit: {'YES' if total < 500_000 else 'NO'}")
    print()

    # Layer-by-layer breakdown
    for name, param in model.named_parameters():
        print(f"  {name:40s} {str(list(param.shape)):20s} = {param.numel():>8,}")

    # Test forward pass
    dummy = torch.randn(2, 1, 64, 64)
    out = model(dummy)
    print(f"\n  Input shape:  {dummy.shape}")
    print(f"  Output shape: {out.shape}")
