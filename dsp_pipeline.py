"""
dsp_pipeline.py - Phase 2: Digital Signal Processing & Cleansing

A reusable CSI denoising pipeline that processes raw complex CSI data through
three sequential stages:
  1. MTI Complex Clutter Rejection (temporal mean subtraction + 1st-order IIR)
  2. Amplitude Conversion + Time Interpolation (resample to constant 100 Hz)
  3. Dimensionality Reduction (PCA)

Usage (offline batch):
    pipeline = CSIDenoisePipeline(target_fs=100.0, n_components=5)
    cleaned = pipeline.fit_transform(raw_csi, timestamps)

Usage (live inference - Phase 5):
    pipeline = CSIDenoisePipeline.load("models/dsp_pipeline.pkl")
    cleaned = pipeline.transform(raw_csi, timestamps)
"""

import numpy as np
from scipy.signal import lfilter, butter, filtfilt
from scipy.interpolate import interp1d
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
import pickle
from pathlib import Path


# ---------------------------------------------------------------------------
# CSI Denoise Pipeline
# ---------------------------------------------------------------------------
class CSIDenoisePipeline:
    """Three-stage CSI denoising and feature-preparation pipeline.

    Stages (executed in order):
        1. MTI Clutter Rejection - phase-aware 1st-order IIR on raw complex data
        2. Amplitude + Interp    - magnitude conversion and resampling to constant 100 Hz
        3. PCA                   - reduce subcarrier dimensions to k components

    The pipeline exposes a scikit-learn-like API with ``fit_transform`` and
    ``transform`` methods. After fitting, the PCA state can be
    saved/loaded for use in live inference (Phase 5).
    """

    def __init__(self, target_fs: float = 100.0, n_components: int = 5,
                 mti_alpha: float = 0.80, cutoff_hz: float = 10.0, butter_order: int = 4):
        """
        Parameters
        ----------
        target_fs : float
            Target constant sampling rate in Hz for time interpolation.
        n_components : int
            Number of principal components to keep after PCA.
        mti_alpha : float
            IIR high-pass (Moving Target Indicator) feedback coefficient.
            Controls the cutoff of the clutter rejection filter.
            Higher values (closer to 1.0) reject slower-varying clutter.
        """
        self.target_fs = target_fs
        self.n_components = n_components
        self.mti_alpha = mti_alpha
        self.cutoff_hz = cutoff_hz
        self.butter_order = butter_order

        # Fitted state (populated by fit_transform)
        self.pca: PCA | None = None
        self.scaler: StandardScaler | None = None
        self._fitted = False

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

    def _lowpass_filter(self, data: np.ndarray) -> np.ndarray:
        nyq = 0.5 * self.target_fs
        normal_cutoff = self.cutoff_hz / nyq
        b, a = butter(self.butter_order, normal_cutoff, btype='low', analog=False)
        return filtfilt(b, a, data, axis=0).astype(np.float32)

    # ------------------------------------------------------------------
    # Stage 1: Moving Target Indicator (MTI) Clutter Rejection
    # ------------------------------------------------------------------
    def remove_clutter(self, complex_data: np.ndarray) -> np.ndarray:
        """Remove static and slow-periodic clutter via MTI filtering.

        Two-step process applied column-wise (per subcarrier) on COMPLEX data:

        1. **Temporal Mean Subtraction** -- removes the static DC component
           (fixed environment reflections):
             X_dynamic(t, k) = X(t, k) - mean(X(:, k))

        2. **1st-Order IIR High-Pass (MTI)** -- removes slow-varying
           periodic disturbances (e.g., spinning fans) by applying a
           first-order difference filter with exponential feedback:
             Y(t) = X_dyn(t) - X_dyn(t-1) + alpha * Y(t-1)
           Implemented via scipy.signal.lfilter with b=[1, -1], a=[1, -alpha].

        Parameters
        ----------
        complex_data : ndarray, shape (N, C)
            Raw complex CSI data (I + jQ).

        Returns
        -------
        clutter_free : ndarray, shape (N, C)
            Clutter-rejected complex signal retaining only dynamic human-motion
            phase and amplitude changes.
        """
        if complex_data.shape[0] < 3:
            # Too short for meaningful filtering
            return complex_data

        # Step 1: Temporal Mean Subtraction (remove static DC per subcarrier)
        x_dynamic = complex_data - np.mean(complex_data, axis=0, keepdims=True)

        # Step 2: 1st-order IIR high-pass (MTI filter)
        # Transfer function: H(z) = (1 - z^{-1}) / (1 - alpha * z^{-1})
        b = np.array([1.0, -1.0])
        a = np.array([1.0, -self.mti_alpha])
        clutter_free = lfilter(b, a, x_dynamic, axis=0).astype(np.float32)

        return clutter_free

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

    def preprocess(self, raw_data: np.ndarray,
                   timestamps: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Run preprocessing on a SINGLE contiguous recording.

        This method MUST be called on each file individually before
        concatenating for PCA fitting. Running it on concatenated
        data with timestamp gaps will produce incorrect results.

        Parameters
        ----------
        raw_data : ndarray, shape (N, C)
            Complex CSI data (I + jQ).
        timestamps : ndarray, shape (N,)

        Returns
        -------
        resampled : ndarray, shape (M, C) - resampled amplitudes
        new_ts    : ndarray, shape (M,)   - uniform timestamps
        """
        # 1. Amplitude Conversion
        amplitudes = np.abs(raw_data)

        # 1.5 Packet-wise AGC Normalization
        amplitudes = amplitudes / (np.mean(amplitudes, axis=1, keepdims=True) + 1e-8)

        # 2. MTI Clutter Removal
        clutter_free = self.remove_clutter(amplitudes)

        # 3. Interpolation to 100 Hz
        resampled, new_ts = self._interpolate(clutter_free, timestamps)

        # 4. Smoothing
        smoothed = self._lowpass_filter(resampled)

        return smoothed, new_ts

    def fit_reduce(self, amplitudes: np.ndarray) -> np.ndarray:
        """Fit PCA (stage 4) on combined data, return transformed.

        Call this ONCE on the concatenation of all preprocessed files.

        Parameters
        ----------
        amplitudes : ndarray, shape (N_total, C)

        Returns
        -------
        normalized : ndarray, shape (N_total, k)
        """
        reduced = self._fit_pca(amplitudes)
        self._fitted = True
        return reduced

    def apply_reduce(self, amplitudes: np.ndarray) -> np.ndarray:
        """Apply previously fitted PCA (stage 4).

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
        return reduced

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
            'n_components': self.n_components,
            'mti_alpha': self.mti_alpha,
            'cutoff_hz': self.cutoff_hz,
            'butter_order': self.butter_order,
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
            target_fs=state.get('target_fs', 100.0),
            n_components=state.get('n_components', 5),
            mti_alpha=state.get('mti_alpha', 0.80),
            cutoff_hz=state.get('cutoff_hz', 10.0),
            butter_order=state.get('butter_order', 4),
        )
        pipe.pca = state['pca']
        pipe.scaler = state.get('scaler', None)
        pipe._fitted = pipe.pca is not None
        return pipe
