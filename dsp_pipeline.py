"""
dsp_pipeline.py - Phase 2: Digital Signal Processing & Cleansing

A reusable CSI denoising pipeline that processes raw amplitude CSI data through
four sequential stages:
  1. AGC Normalization (temporal rolling mean per-subcarrier)
  2. Interpolation (resample to constant 100 Hz)
  3. MTI Clutter Rejection (1st-order IIR high-pass on uniform data)
  4. Smoothing (Butterworth low-pass) + PCA dimensionality reduction

Usage (offline batch):
    pipeline = CSIDenoisePipeline(target_fs=100.0, n_components=5)
    cleaned = pipeline.fit_transform(raw_csi, timestamps)

Usage (live inference - Phase 5):
    pipeline = CSIDenoisePipeline.load("models/dsp_pipeline.pkl")
    cleaned = pipeline.transform(raw_csi, timestamps)
"""

import numpy as np
from scipy.signal import lfilter, lfilter_zi, butter, filtfilt
from scipy.interpolate import interp1d
from sklearn.decomposition import PCA
import pickle
from pathlib import Path


# ---------------------------------------------------------------------------
# CSI Denoise Pipeline
# ---------------------------------------------------------------------------
class CSIDenoisePipeline:
    """Three-stage CSI denoising and feature-preparation pipeline.

    Stages (executed in order):
        1. AGC Normalization  - temporal rolling mean to suppress ESP32 power jumps
        2. Interpolation      - resample to constant 100 Hz uniform grid
        3. MTI Clutter Reject - 1st-order IIR high-pass (requires uniform sampling)
        4. Butterworth Smooth - low-pass to isolate human motion band
        5. PCA                - reduce subcarrier dimensions to k components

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
        # Ensure strict monotonicity: sort by timestamp and remove duplicates
        sort_idx = np.argsort(timestamps)
        timestamps = timestamps[sort_idx]
        amplitudes = amplitudes[sort_idx]

        # Remove duplicate timestamps (keep last value for each timestamp)
        _, unique_idx = np.unique(timestamps, return_index=True)
        timestamps = timestamps[unique_idx]
        amplitudes = amplitudes[unique_idx]

        if len(timestamps) < 2:
            return amplitudes, timestamps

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
        min_padlen = 16  # minimum samples for filtfilt with butter_order=4
        if data.shape[0] <= min_padlen:
            if data.shape[0] < 3:
                return data  # truly degenerate — can't filter at all
            # Reflect-pad to reach minimum length, filter, then trim
            pad_needed = min_padlen - data.shape[0] + 1
            padded = np.pad(data, ((pad_needed, pad_needed), (0, 0)), mode='reflect')
            nyq = 0.5 * self.target_fs
            normal_cutoff = self.cutoff_hz / nyq
            b, a = butter(self.butter_order, normal_cutoff, btype='low', analog=False)
            filtered = filtfilt(b, a, padded, axis=0).astype(np.float32)
            return filtered[pad_needed:pad_needed + data.shape[0]]

        nyq = 0.5 * self.target_fs
        normal_cutoff = self.cutoff_hz / nyq
        b, a = butter(self.butter_order, normal_cutoff, btype='low', analog=False)
        return filtfilt(b, a, data, axis=0).astype(np.float32)

    # ------------------------------------------------------------------
    # Stage 1: Moving Target Indicator (MTI) Clutter Rejection
    # ------------------------------------------------------------------
    def remove_clutter(self, amplitudes: np.ndarray) -> np.ndarray:
        """Remove static and slow-periodic clutter via MTI IIR high-pass.

        The 1st-order IIR high-pass filter inherently rejects DC and
        slow-varying clutter (fans, HVAC):
          Y(t) = X(t) - X(t-1) + alpha * Y(t-1)
        Implemented via scipy.signal.lfilter with b=[1, -1], a=[1, -alpha].

        No explicit mean subtraction is performed because the IIR
        transfer function H(z) = (1 - z^{-1}) / (1 - alpha*z^{-1})
        has a zero at DC (z=1), making it a natural DC-reject filter.

        Parameters
        ----------
        amplitudes : ndarray, shape (N, C)
            Amplitude CSI data.

        Returns
        -------
        clutter_free : ndarray, shape (N, C)
            Clutter-rejected signal retaining only dynamic human-motion
            amplitude changes.
        """
        if amplitudes.shape[0] < 3:
            # Too short for meaningful filtering
            return amplitudes

        # IIR high-pass (MTI filter) — inherently rejects DC
        b = np.array([1.0, -1.0])
        a = np.array([1.0, -self.mti_alpha])

        # Compute steady-state initial conditions to eliminate startup transient.
        # Scale zi by the median of the first 5 samples to resist noise spikes.
        zi_base = lfilter_zi(b, a)  # shape: (1,)
        init_ref = np.median(amplitudes[:min(5, amplitudes.shape[0]), :], axis=0, keepdims=True)
        zi = zi_base[:, np.newaxis] * init_ref  # shape: (1, C)
        clutter_free, _ = lfilter(b, a, amplitudes, axis=0, zi=zi)
        clutter_free = clutter_free.astype(np.float32)

        # Soft-clamp extreme multipath bursts (>3.5x MAD) while keeping normal waves linear
        med = np.median(clutter_free, axis=0, keepdims=True)
        mad = np.median(np.abs(clutter_free - med), axis=0, keepdims=True) + 1e-5
        scale = 3.5 * 1.4826 * mad
        clutter_free = med + scale * np.tanh((clutter_free - med) / scale)

        return clutter_free.astype(np.float32)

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
# ==================================================================
    # Public API
    # ==================================================================

    def _agc_normalize(self, amplitudes: np.ndarray,
                       window: int = 50) -> np.ndarray:
        """Suppress packet-to-packet power jumps from ESP32 hardware AGC.
        
        Uses a causal temporal rolling mean per-subcarrier (axis=0) so
        that the relative inter-subcarrier amplitude profile is preserved.
        For the first `window` samples, uses an expanding mean.
        
        Parameters
        ----------
        amplitudes : ndarray, shape (N, C)
        window : int
            Lookback window in packets for temporal mean.
            
        Returns
        -------
        normalized : ndarray, shape (N, C)
        """
        N = amplitudes.shape[0]
        if N < 2:
            return amplitudes

        # Compute causal rolling mean per-subcarrier
        cumsum = np.cumsum(amplitudes, axis=0)
        # For index i, rolling mean = cumsum[i] - cumsum[i-window] / window
        rolling_mean = np.empty_like(amplitudes)
        for i in range(N):
            start = max(0, i - window + 1)
            count = i - start + 1
            if start == 0:
                rolling_mean[i] = cumsum[i] / count
            else:
                rolling_mean[i] = (cumsum[i] - cumsum[start - 1]) / count

        # Normalize: divide each packet by its temporal rolling mean
        # Floor rolling_mean at 1.0 and clip output to [0.5, 1.5] to prevent near-zero blowups
        normalized = amplitudes / np.maximum(rolling_mean, 1.0)
        normalized = np.clip(normalized, 0.5, 1.5)
        return normalized.astype(np.float32)

    def preprocess(self, amplitudes: np.ndarray,
                   timestamps: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Run preprocessing on a SINGLE contiguous recording.

        This method MUST be called on each file individually before
        concatenating for PCA fitting. Running it on concatenated
        data with timestamp gaps will produce incorrect results.

        Parameters
        ----------
        amplitudes : ndarray, shape (N, C)
            Amplitude CSI data.
        timestamps : ndarray, shape (N,)

        Returns
        -------
        resampled : ndarray, shape (M, C) - resampled amplitudes
        new_ts    : ndarray, shape (M,)   - uniform timestamps
        """
        # Guard: empty or single-sample arrays cannot be meaningfully processed
        if amplitudes.shape[0] < 2:
            return amplitudes, timestamps

        # 1. Packet-wise AGC Normalization (temporal rolling mean)
        amplitudes = self._agc_normalize(amplitudes)

        # 2. Interpolation to 100 Hz (uniform sampling MUST precede IIR filter)
        resampled, new_ts = self._interpolate(amplitudes, timestamps)

        # 3. MTI Clutter Removal (now on uniformly-sampled data)
        clutter_free = self.remove_clutter(resampled)

        # 4. Smoothing
        smoothed = self._lowpass_filter(clutter_free)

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
        """Run the full pipeline on a SINGLE contiguous recording.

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
        """Run the pipeline using previously fitted PCA.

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
        """Save the fitted pipeline state (PCA + filter parameters) to disk."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        state = {
            'target_fs': self.target_fs,
            'n_components': self.n_components,
            'mti_alpha': self.mti_alpha,
            'cutoff_hz': self.cutoff_hz,
            'butter_order': self.butter_order,
            'pca': self.pca,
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
        pipe._fitted = pipe.pca is not None
        return pipe
