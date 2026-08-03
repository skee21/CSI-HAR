"""
dsp_pipeline.py - Phase 2: Digital Signal Processing & Cleansing

A reusable CSI denoising pipeline that processes raw amplitude data through
five sequential stages:
  1. Outlier Removal   (Hampel filter)
  2. Time Interpolation (resample to constant 100 Hz)
  3. Frequency Isolation (low-pass Butterworth filter)
  4. Dimensionality Reduction (PCA)
  5. Z-Score Normalization (StandardScaler)

Usage (offline batch):
    pipeline = CSIDenoisePipeline(target_fs=100.0, cutoff_hz=5.0, n_components=5)
    cleaned = pipeline.fit_transform(amplitudes, timestamps)

Usage (live inference - Phase 5):
    pipeline = CSIDenoisePipeline.load("models/dsp_pipeline.pkl")
    cleaned = pipeline.transform(amplitudes, timestamps)
"""

import numpy as np
from scipy.signal import butter, sosfiltfilt
from scipy.interpolate import interp1d
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
import pickle
from pathlib import Path


# ---------------------------------------------------------------------------
# Hampel filter (outlier removal)
# ---------------------------------------------------------------------------
def hampel_filter(data: np.ndarray, window_size: int = 5,
                  n_sigma: float = 3.0) -> np.ndarray:
    """Apply a Hampel filter independently to each column of a 2D array.

    The Hampel filter detects outliers by comparing each value against the
    median of a sliding window.  Values that deviate from the local median
    by more than ``n_sigma`` times the local MAD (median absolute deviation)
    are replaced with the local median.

    This implementation uses a vectorized rolling-median approach for
    performance on large arrays (e.g., 20k x 996).

    Parameters
    ----------
    data : ndarray, shape (N, C)
        Input array where N = time samples, C = channels / subcarriers.
    window_size : int
        Half-width of the sliding window (total width = 2*window_size + 1).
    n_sigma : float
        Number of MAD-scaled standard deviations to use as the outlier
        threshold.

    Returns
    -------
    filtered : ndarray, same shape as *data*
        Copy of *data* with outliers replaced by the local median.
    """
    from scipy.ndimage import median_filter as _median_filter

    # k scales MAD to approximate standard deviation for normal data.
    k = 1.4826
    full_width = 2 * window_size + 1

    # Compute rolling median and MAD using scipy's fast median_filter
    rolling_median = _median_filter(data.astype(np.float64),
                                    size=(full_width, 1), mode='reflect')
    rolling_mad = k * _median_filter(
        np.abs(data.astype(np.float64) - rolling_median),
        size=(full_width, 1), mode='reflect'
    )

    # Identify outliers: deviation exceeds threshold
    deviation = np.abs(data - rolling_median)
    # Avoid division by zero; where MAD is tiny, no outlier detection needed
    outlier_mask = (rolling_mad > 1e-9) & (deviation > n_sigma * rolling_mad)

    filtered = data.copy()
    filtered[outlier_mask] = rolling_median[outlier_mask].astype(data.dtype)

    return filtered


# ---------------------------------------------------------------------------
# CSI Denoise Pipeline
# ---------------------------------------------------------------------------
class CSIDenoisePipeline:
    """Five-stage CSI denoising and feature-preparation pipeline.

    Stages (executed in order):
        1. Outlier removal   - Hampel filter per subcarrier
        2. Time interpolation - resample to a constant sampling rate
        3. Low-pass filter   - Butterworth filter to isolate motion frequencies
        4. PCA               - reduce subcarrier dimensions to k components
        5. Z-score norm      - zero-center + unit-variance scaling

    The pipeline exposes a scikit-learn-like API with ``fit_transform`` and
    ``transform`` methods. After fitting, the PCA and Scaler state can be
    saved/loaded for use in live inference (Phase 5).
    """

    def __init__(self, target_fs: float = 100.0, cutoff_hz: float = 5.0,
                 butter_order: int = 4, n_components: int = 5,
                 hampel_window: int = 5, hampel_sigma: float = 3.0):
        """
        Parameters
        ----------
        target_fs : float
            Target constant sampling rate in Hz for time interpolation.
        cutoff_hz : float
            Low-pass Butterworth cutoff frequency in Hz.
        butter_order : int
            Order of the Butterworth filter.
        n_components : int
            Number of principal components to keep after PCA.
        hampel_window : int
            Half-width of the Hampel filter sliding window.
        hampel_sigma : float
            Outlier threshold for the Hampel filter (in MAD units).
        """
        self.target_fs = target_fs
        self.cutoff_hz = cutoff_hz
        self.butter_order = butter_order
        self.n_components = n_components
        self.hampel_window = hampel_window
        self.hampel_sigma = hampel_sigma

        # Fitted state (populated by fit_transform)
        self.pca: PCA | None = None
        self.scaler: StandardScaler | None = None
        self._fitted = False

    # ------------------------------------------------------------------
    # Stage 1: Outlier removal
    # ------------------------------------------------------------------
    def _remove_outliers(self, amplitudes: np.ndarray) -> np.ndarray:
        """Apply Hampel filter to remove impulse noise."""
        return hampel_filter(
            amplitudes,
            window_size=self.hampel_window,
            n_sigma=self.hampel_sigma,
        )

    # ------------------------------------------------------------------
    # Stage 2: Time interpolation
    # ------------------------------------------------------------------
    def _interpolate(self, amplitudes: np.ndarray,
                     timestamps: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Resample irregularly-sampled data to a constant sampling rate.

        Parameters
        ----------
        amplitudes : ndarray, shape (N, C)
        timestamps : ndarray, shape (N,)
            Epoch timestamps (seconds) for each sample.

        Returns
        -------
        resampled_amps : ndarray, shape (M, C)
        resampled_ts   : ndarray, shape (M,)
            Uniformly-spaced data at ``self.target_fs`` Hz.
        """
        t0 = timestamps[0]
        t1 = timestamps[-1]
        duration = t1 - t0
        if duration <= 0:
            # Degenerate case - return as-is
            return amplitudes, timestamps

        n_out = int(np.ceil(duration * self.target_fs)) + 1
        new_ts = np.linspace(t0, t1, n_out)

        # Build a column-wise linear interpolator
        interp_func = interp1d(
            timestamps, amplitudes, axis=0, kind='linear',
            fill_value='extrapolate',
        )
        resampled = interp_func(new_ts).astype(np.float32)

        # Safety: replace any NaN/Inf introduced by interpolation edge cases
        nan_count = np.isnan(resampled).sum()
        if nan_count > 0:
            print(f"  [DSP] Warning: {nan_count} NaN values after interpolation, "
                  "replacing with 0.0")
            resampled = np.nan_to_num(resampled, nan=0.0, posinf=0.0, neginf=0.0)

        return resampled, new_ts

    # ------------------------------------------------------------------
    # Stage 3: Low-pass Butterworth filter
    # ------------------------------------------------------------------
    def _lowpass_filter(self, amplitudes: np.ndarray) -> np.ndarray:
        """Apply a zero-phase Butterworth low-pass filter.

        The cutoff is clamped to be strictly below the Nyquist frequency
        of the resampled data (target_fs / 2).
        """
        nyquist = self.target_fs / 2.0
        # Ensure cutoff is below Nyquist
        effective_cutoff = min(self.cutoff_hz, nyquist * 0.95)
        wn = effective_cutoff / nyquist

        sos = butter(self.butter_order, wn, btype='low', output='sos')

        # sosfiltfilt requires at least padlen*3 samples; use shorter pad
        # if the signal is short.
        min_padlen = 3 * max(len(sos) * 2, 1)
        if amplitudes.shape[0] <= min_padlen:
            # Signal too short for filtfilt - fall back to no filtering
            return amplitudes

        return sosfiltfilt(sos, amplitudes, axis=0).astype(np.float32)

    # ------------------------------------------------------------------
    # Stage 4: PCA dimensionality reduction
    # ------------------------------------------------------------------
    def _fit_pca(self, amplitudes: np.ndarray) -> np.ndarray:
        """Fit PCA on the data and transform."""
        n_components = min(self.n_components, amplitudes.shape[1],
                           amplitudes.shape[0])
        self.pca = PCA(n_components=n_components)
        return self.pca.fit_transform(amplitudes).astype(np.float32)

    def _apply_pca(self, amplitudes: np.ndarray) -> np.ndarray:
        """Transform using a previously fitted PCA."""
        if self.pca is None:
            raise RuntimeError("PCA has not been fitted. Call fit_transform first.")
        return self.pca.transform(amplitudes).astype(np.float32)

    # ------------------------------------------------------------------
    # Stage 5: Z-score normalization
    # ------------------------------------------------------------------
    def _fit_scaler(self, data: np.ndarray) -> np.ndarray:
        """Fit StandardScaler and transform."""
        self.scaler = StandardScaler()
        return self.scaler.fit_transform(data).astype(np.float32)

    def _apply_scaler(self, data: np.ndarray) -> np.ndarray:
        """Transform using a previously fitted scaler."""
        if self.scaler is None:
            raise RuntimeError(
                "Scaler has not been fitted. Call fit_transform first."
            )
        return self.scaler.transform(data).astype(np.float32)

    # ==================================================================
    # Public API
    # ==================================================================

    def preprocess(self, amplitudes: np.ndarray,
                   timestamps: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Run stages 1-3 on a SINGLE contiguous recording.

        This method MUST be called on each file individually before
        concatenating for PCA/Scaler fitting.  Running it on concatenated
        data with timestamp gaps will produce incorrect results.

        Parameters
        ----------
        amplitudes : ndarray, shape (N, C)
        timestamps : ndarray, shape (N,)

        Returns
        -------
        filtered : ndarray, shape (M, C) - resampled + filtered
        new_ts   : ndarray, shape (M,)   - uniform timestamps
        """
        cleaned = self._remove_outliers(amplitudes)
        resampled, new_ts = self._interpolate(cleaned, timestamps)
        filtered = self._lowpass_filter(resampled)
        return filtered, new_ts

    def fit_reduce(self, amplitudes: np.ndarray) -> np.ndarray:
        """Fit PCA + Scaler (stages 4-5) on combined data, return transformed.

        Call this ONCE on the concatenation of all preprocessed files.

        Parameters
        ----------
        amplitudes : ndarray, shape (N_total, C)

        Returns
        -------
        normalized : ndarray, shape (N_total, k)
        """
        reduced = self._fit_pca(amplitudes)
        normalized = self._fit_scaler(reduced)
        self._fitted = True
        return normalized

    def apply_reduce(self, amplitudes: np.ndarray) -> np.ndarray:
        """Apply previously fitted PCA + Scaler (stages 4-5).

        Parameters
        ----------
        amplitudes : ndarray, shape (N, C)

        Returns
        -------
        normalized : ndarray, shape (N, k)
        """
        if not self._fitted:
            raise RuntimeError("Pipeline not fitted. Call fit_reduce first.")
        reduced = self._apply_pca(amplitudes)
        normalized = self._apply_scaler(reduced)
        return normalized

    def fit_transform(self, amplitudes: np.ndarray,
                      timestamps: np.ndarray) -> dict:
        """Run the full 5-stage pipeline on a SINGLE contiguous recording.

        For processing multiple files, use preprocess() per file, then
        fit_reduce() on the combined result.

        Parameters
        ----------
        amplitudes : ndarray, shape (N, C)
            Raw CSI amplitudes (N packets, C subcarriers).
        timestamps : ndarray, shape (N,)
            Epoch timestamps for each packet.

        Returns
        -------
        result : dict
            'amplitudes'       : cleaned, PCA-reduced, normalized array (M, k)
            'timestamps'       : uniformly-spaced timestamps (M,)
            'pca_explained_var': explained variance ratio per component
        """
        filtered, new_ts = self.preprocess(amplitudes, timestamps)
        normalized = self.fit_reduce(filtered)

        return {
            'amplitudes': normalized,
            'timestamps': new_ts,
            'pca_explained_var': self.pca.explained_variance_ratio_,
        }

    def transform(self, amplitudes: np.ndarray,
                  timestamps: np.ndarray) -> dict:
        """Run the pipeline using previously fitted PCA and Scaler.

        Use this for processing new data (e.g., live inference) after the
        pipeline has been fitted on a training set.

        Parameters
        ----------
        amplitudes : ndarray, shape (N, C)
        timestamps : ndarray, shape (N,)

        Returns
        -------
        result : dict  (same structure as fit_transform)
        """
        if not self._fitted:
            raise RuntimeError(
                "Pipeline has not been fitted. Call fit_transform first."
            )

        filtered, new_ts = self.preprocess(amplitudes, timestamps)
        normalized = self.apply_reduce(filtered)

        return {
            'amplitudes': normalized,
            'timestamps': new_ts,
        }

    # ------------------------------------------------------------------
    # Persistence
    # ------------------------------------------------------------------
    def save(self, path: str | Path) -> None:
        """Save the fitted pipeline state (PCA + Scaler) to disk."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        state = {
            'target_fs': self.target_fs,
            'cutoff_hz': self.cutoff_hz,
            'butter_order': self.butter_order,
            'n_components': self.n_components,
            'hampel_window': self.hampel_window,
            'hampel_sigma': self.hampel_sigma,
            'pca': self.pca,
            'scaler': self.scaler,
        }
        with open(path, 'wb') as f:
            pickle.dump(state, f)
        print(f"[DSP] Pipeline state saved to {path}")

    @classmethod
    def load(cls, path: str | Path) -> 'CSIDenoisePipeline':
        """Load a fitted pipeline from disk."""
        with open(path, 'rb') as f:
            state = pickle.load(f)
        pipe = cls(
            target_fs=state['target_fs'],
            cutoff_hz=state['cutoff_hz'],
            butter_order=state['butter_order'],
            n_components=state['n_components'],
            hampel_window=state['hampel_window'],
            hampel_sigma=state['hampel_sigma'],
        )
        pipe.pca = state['pca']
        pipe.scaler = state['scaler']
        pipe._fitted = pipe.pca is not None and pipe.scaler is not None
        return pipe
