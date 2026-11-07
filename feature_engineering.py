"""Phase 3: Spatial-Temporal Feature Engineering -- CSI-to-Image.

This module converts cleaned 1D CSI time-series data (from Phase 2) into
2D Recurrence Plot (RP) images suitable for CNN classification.

Pipeline:
    1. Sliding window: slice (N, 5) stream into (W, 5) windows
    2. Recurrence Plot: compute pairwise Euclidean distance matrix -> (W, W)
    3. Resize: downsample to (H, H) via cv2.INTER_AREA
    4. Normalize: scale to [0, 1] range

Usage:
    from feature_engineering import RecurrencePlotTransformer

    rpt = RecurrencePlotTransformer(window_size=200, stride=25, output_size=64)
    X, indices = rpt.transform(amplitudes)
"""
from __future__ import annotations

import numpy as np
from scipy.spatial.distance import pdist, squareform

try:
    import cv2
    _HAS_CV2 = True
except ImportError:
    _HAS_CV2 = False


# ---------------------------------------------------------------------------
# Sliding window generator
# ---------------------------------------------------------------------------
def sliding_windows(data: np.ndarray, window_size: int,
                    stride: int) -> list[tuple[int, np.ndarray]]:
    """Slice a time-series into overlapping windows.

    Parameters
    ----------
    data : ndarray, shape (N, C)
        Input time-series (N samples, C features/components).
    window_size : int
        Number of samples per window.
    stride : int
        Step size between consecutive windows.

    Returns
    -------
    windows : list of (start_index, ndarray of shape (window_size, C))
    """
    n_samples = data.shape[0]
    windows = []
    for start in range(0, n_samples - window_size + 1, stride):
        windows.append((start, data[start:start + window_size]))
    return windows


# ---------------------------------------------------------------------------
# Recurrence Plot computation
# ---------------------------------------------------------------------------
def recurrence_plot(window: np.ndarray) -> np.ndarray:
    """Compute an unthresholded Recurrence Plot for a single window.

    The RP is the pairwise Euclidean distance matrix between all time
    points in the window.  For a (W, C) input, each row is a C-dimensional
    state vector, and the output is a (W, W) symmetric distance matrix.

    Parameters
    ----------
    window : ndarray, shape (W, C)
        A single time-window of multi-dimensional data.

    Returns
    -------
    rp : ndarray, shape (W, W)
        Pairwise Euclidean distance matrix (float64).
    """
    distances = pdist(window, metric='euclidean')
    rp = squareform(distances)
    return rp


# ---------------------------------------------------------------------------
# Resize + normalize
# ---------------------------------------------------------------------------
def resize_and_normalize(rp: np.ndarray, output_size: int) -> np.ndarray:
    """Downsample an RP matrix and normalize to [0, 1].

    Parameters
    ----------
    rp : ndarray, shape (W, W)
        Raw recurrence plot (distance matrix).
    output_size : int
        Target spatial dimension (output will be output_size x output_size).

    Returns
    -------
    normalized : ndarray, shape (output_size, output_size), dtype float32
        Resized and min-max normalized RP in [0, 1].
    """
    if _HAS_CV2:
        resized = cv2.resize(
            rp.astype(np.float32),
            (output_size, output_size),
            interpolation=cv2.INTER_AREA,
        )
    else:
        # Fallback: simple block averaging via reshape
        # Only works cleanly when W is divisible by output_size
        w = rp.shape[0]
        block = w // output_size
        trimmed = rp[:block * output_size, :block * output_size]
        resized = trimmed.reshape(
            output_size, block, output_size, block
        ).mean(axis=(1, 3)).astype(np.float32)

    # Robust percentile normalization to [0, 1] to prevent transient spikes
    # from crushing the walking checkerboard texture
    rp_min = float(np.percentile(resized, 5))
    rp_max = float(np.percentile(resized, 92))
    if rp_max - rp_min > 1e-8:
        normalized = np.clip((resized - rp_min) / (rp_max - rp_min), 0.0, 1.0)
    else:
        # Degenerate case: constant signal
        normalized = np.zeros_like(resized)

    return normalized.astype(np.float32)


# ---------------------------------------------------------------------------
# High-level transformer class
# ---------------------------------------------------------------------------
class RecurrencePlotTransformer:
    """Convert cleaned CSI time-series into Recurrence Plot image tensors.

    Parameters
    ----------
    window_size : int
        Number of samples per window (default: 200 = 2.0s at 100 Hz).
    stride : int
        Step size between windows (default: 25 = 0.25s at 100 Hz).
    output_size : int
        Spatial dimension of the output RP images (default: 64 -> 64x64).
    """

    def __init__(self, window_size: int = 200, stride: int = 25,
                 output_size: int = 64):
        self.window_size = window_size
        self.stride = stride
        self.output_size = output_size

    def transform(self, amplitudes: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Transform a cleaned time-series into a batch of RP images.

        Parameters
        ----------
        amplitudes : ndarray, shape (N, C)
            Cleaned CSI data (N samples, C PCA components).

        Returns
        -------
        images : ndarray, shape (num_windows, 1, H, H), dtype float32
            Batch of single-channel RP images in PyTorch NCHW format.
        start_indices : ndarray, shape (num_windows,)
            Start sample index of each window (for traceability).
        """
        windows = sliding_windows(amplitudes, self.window_size, self.stride)

        if not windows:
            return (
                np.empty((0, 1, self.output_size, self.output_size),
                         dtype=np.float32),
                np.empty((0,), dtype=np.int64),
            )

        images = np.empty(
            (len(windows), 1, self.output_size, self.output_size),
            dtype=np.float32,
        )
        start_indices = np.empty(len(windows), dtype=np.int64)

        for i, (start_idx, window) in enumerate(windows):
            rp = recurrence_plot(window)
            images[i, 0] = resize_and_normalize(rp, self.output_size)
            start_indices[i] = start_idx

        return images, start_indices

    def __repr__(self) -> str:
        return (f"RecurrencePlotTransformer(window_size={self.window_size}, "
                f"stride={self.stride}, output_size={self.output_size})")
