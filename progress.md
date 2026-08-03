# CSI Data Collection & Processing Pipeline - Progress Log

## Phase 1: CSI Data Collection & Labeling (COMPLETED)

### Goal
Implement a robust serial reader to capture real-time Wi-Fi Channel State Information (CSI) from an ESP32 (RX node) and a PyQt5 UI to label the data (Empty, Walking, Falling) and save it to disk.

### Implementation Details
*   **Language & UI:** Python, PyQt5 for the GUI, and Matplotlib for the live heatmap.
*   **Serial Communication:**
    *   **Challenge:** Using standard `ser.readline()` on Linux led to unreliable packet parsing and buffer timeouts when dealing with the high-frequency ESP32 stream.
    *   **Challenge:** The ESP32 (TX and RX nodes) auto-reset whenever a serial port is opened due to Linux kernel-level DTR toggling. This prevented the TX node from connecting to the RX node (SoftAP) and generating CSI data.
    *   **Solution:** We replaced `QThread` with a `QTimer` polling approach in the main thread (running at 100Hz with `timeout=0` non-blocking reads). We implemented a "Sequenced Boot" logic: the RX port opens first (resetting the RX to start the AP), and then the TX port is briefly opened/closed (resetting the TX to connect to the fresh AP). This successfully initialized the CSI stream.
*   **Hardware Details:**
    *   Two ESP32-WROOM-32 boards (CP210x USB-Serial bridges)
    *   RX (Access Point): `/dev/ttyUSB1`, Project: `active-ap`, SSID: `myssid`, Channel 6
    *   TX (Station): `/dev/ttyUSB0`, Project: `active-sta`, connects to `myssid`
    *   CSI collected via ESP-IDF CSI callback, LLTF only, 64 subcarriers
*   **Data Format:**
    *   Serial line format: `CSI_DATA,role,mac,rssi,...,[imag0 real0 imag1 real1 ...]`
    *   Amplitude calculation: $A_k = \sqrt{\text{imag}_k^2 + \text{real}_k^2}$ for each subcarrier $k$
    *   Stored as compressed `.npz` files with keys:
        *   `amplitudes`: `(N, 64)` float32 -- CSI amplitudes per subcarrier
        *   `timestamps`: `(N,)` float64 -- epoch timestamps
        *   `labels`: `(N,)` <U10 strings -- `empty`, `walking`, or `falling`
    *   Chunked saving: 500 packets per chunk to prevent memory issues
*   **Sampling Rate:** Approximately 11 Hz (varies due to serial jitter)

### Collected Data
| Session | Distance | Label    | Packets | Subcarriers | File |
|---------|----------|----------|---------|-------------|------|
| session1 | 10cm    | empty    | 112     | 64          | `data/session1/raw/empty_20260803_082236_chunk000.npz` |
| session1 | 10cm    | walking  | 112     | 64          | `data/session1/raw/walking_20260803_082255_chunk000.npz` |
| session1 | 10cm    | falling  | 112     | 64          | `data/session1/raw/falling_20260803_082312_chunk000.npz` |
| session2 | 100cm   | empty    | 111     | 64          | `data/session2/raw/empty_20260803_083136_chunk000.npz` |
| session2 | 100cm   | walking  | 112     | 64          | `data/session2/raw/walking_20260803_083154_chunk000.npz` |
| session2 | 100cm   | falling  | 113     | 64          | `data/session2/raw/falling_20260803_083212_chunk000.npz` |

### Key Files
*   `collect_data.py` -- Phase 1 data collection GUI
*   `live_csi.py` -- Legacy reference serial reader (pre-existing)

---

## Phase 2: Digital Signal Processing (DSP) & Cleansing (COMPLETED)

### Goal
Sanitize raw CSI data through a 5-stage pipeline to remove noise, normalize timing, reduce dimensionality, and prepare data for the neural network in Phase 4.

### Pipeline Architecture
The `CSIDenoisePipeline` class in `dsp_pipeline.py` executes these stages in order:

1. **Outlier Removal (Hampel Filter)**
   *   Vectorized implementation using `scipy.ndimage.median_filter`
   *   Sliding window (half-width=5), threshold: 3 MAD
   *   Detects and replaces impulse noise spikes from lost/corrupted packets

2. **Time Interpolation (Resampling to 100 Hz)**
   *   Raw ESP32 data arrives at ~11 Hz with jitter (non-uniform intervals)
   *   Uses `scipy.interpolate.interp1d` (linear) to resample to a strict 100 Hz grid
   *   Critical pre-requisite for the Butterworth filter (assumes uniform sampling)
   *   Expands ~112 raw packets into ~9,478 uniformly-spaced samples

3. **Frequency Isolation (Low-Pass Butterworth Filter)**
   *   4th-order Butterworth filter, cutoff 5 Hz
   *   With 100 Hz sampling, Nyquist = 50 Hz (safely above the 5 Hz cutoff)
   *   Isolates human motion frequencies (0.1-5 Hz) and discards high-frequency static noise
   *   Uses `scipy.signal.sosfiltfilt` for zero-phase filtering

4. **Dimensionality Reduction (PCA)**
   *   Reduces 64 subcarriers (ESP32) or 996 subcarriers (IEEE) down to k=5 principal components
   *   This is the key step that unifies data from different hardware sources
   *   ESP32 PCA: PC1 captures 99.14% of variance (highly correlated subcarriers)
   *   IEEE PCA: More distributed -- 46%, 34%, 12%, 6%, 1.5% (richer 80 MHz data)

5. **Z-Score Normalization (StandardScaler)**
   *   Post-PCA, applies zero-centering and unit-variance scaling
   *   Mandatory for CNN convergence in Phase 4

### External IEEE Dataset Integration
*   Source: 4 `.mat` files in `datasets/` (~200MB each)
*   Structure: MATLAB cell arrays -> nested structs -> `(1, 1024)` complex128 CSI vectors
*   4 Rx antennas per packet; we use antenna 0 only
*   996 active subcarriers (out of 1024, excluding guard bands)
*   Label mapping: `ambulatory` and `high_velocity` -> `walking`; `baseline_noise` and `stationary_transition` -> `empty`
*   PCA fitted separately (different subcarrier count), but output shape matches: `(N, 5)`

### Processing Results
| Source | Input (packets, subs) | Duration | Output (samples, components) | NaN | Status |
|--------|----------------------|----------|------------------------------|-----|--------|
| ESP32 session1 empty | (112, 64) | 10.00s | (1001, 5) | 0 | OK |
| ESP32 session1 walking | (112, 64) | 10.00s | (1001, 5) | 0 | OK |
| ESP32 session1 falling | (112, 64) | 9.90s | (992, 5) | 0 | OK |
| ESP32 session2 empty | (111, 64) | 9.90s | (992, 5) | 0 | OK |
| ESP32 session2 walking | (112, 64) | 9.99s | (1000, 5) | 0 | OK |
| ESP32 session2 falling | (113, 64) | 9.99s | (1000, 5) | 0 | OK |
| IEEE ambulatory | (5000, 996) | 49.99s | (5000, 5) | 0 | OK |
| IEEE baseline_noise | (5000, 996) | 49.99s | (5000, 5) | 0 | OK |
| IEEE high_velocity | (5000, 996) | 49.99s | (5000, 5) | 0 | OK |
| IEEE stationary_transition | (5000, 996) | 49.99s | (5000, 5) | 0 | OK |

### Challenges & Solutions
1. **Critical: Interpolation time-stretching bug.** The initial implementation concatenated all files (across sessions) before running interpolation. Because the absolute timestamps between files had gaps (minutes apart), the 100 Hz interpolator filled the gaps with fabricated data, stretching a 10-second recording into ~95 seconds (112 packets -> 9,478 samples). This destroyed all motion variance; the Butterworth filter then flattened the signal. **Fix:** Refactored the pipeline to expose a `preprocess()` method (stages 1-3) that MUST be called on each file individually. Stages 4-5 (PCA + Scaler) are then fitted on the concatenation of all per-file preprocessed data via `fit_reduce()`. After the fix: 112 packets over 10.00s -> 1,001 samples (10s * 100Hz + 1).
2. **Hampel filter performance:** Initial nested-loop implementation took 10+ minutes on 20k x 996 data. Replaced with vectorized `scipy.ndimage.median_filter` -- runs in seconds.
3. **NaN safety:** Added `np.nan_to_num` guard after interpolation as a safety net.

### Key Files
*   `dsp_pipeline.py` -- `CSIDenoisePipeline` class (reusable for Phase 5 live inference)
*   `process_dataset.py` -- CLI batch processor
*   `models/dsp_pipeline.pkl` -- Fitted ESP32 pipeline state (PCA + Scaler)
*   `data/models/dsp_pipeline_ieee.pkl` -- Fitted IEEE pipeline state
*   `data/cleaned/esp32/` -- Cleaned ESP32 data (6 files)
*   `data/cleaned/ieee/` -- Cleaned IEEE data (4 files)

### Dependencies Added
*   `scipy` (Butterworth filter, Hampel filter, interpolation)
*   `scikit-learn` (PCA, StandardScaler)
*   `h5py` (HDF5 .mat file support -- not needed, scipy.io sufficed)

---

## Phase 3: Spatial-Temporal Feature Engineering (NEXT)

*(Not started -- see prompt.md for requirements)*
