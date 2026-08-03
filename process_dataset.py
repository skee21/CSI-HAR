"""
process_dataset.py - Phase 2: Offline Batch Processing

Applies the CSIDenoisePipeline to raw .npz data files (ESP32 sessions) and
external IEEE .mat datasets, producing cleaned/normalized output in
data/cleaned/.

Usage:
    python process_dataset.py                    # process all sources
    python process_dataset.py --source esp32     # ESP32 data only
    python process_dataset.py --source ieee      # IEEE data only

Output structure:
    data/cleaned/
        esp32/
            session1_empty_chunk000.npz
            session1_walking_chunk000.npz
            ...
        ieee/
            ambulatory.npz
            baseline_noise.npz
            high_velocity.npz
            stationary_transition.npz
    models/
        dsp_pipeline.pkl        # fitted PCA + scaler state
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import scipy.io as sio

from dsp_pipeline import CSIDenoisePipeline


# ---------------------------------------------------------------------------
# Label mapping for IEEE dataset classes
# ---------------------------------------------------------------------------
IEEE_LABEL_MAP = {
    'ambulatory': 'walking',
    'high_velocity': 'walking',
    'baseline_noise': 'empty',
    'stationary_transition': 'empty',
}

# ---------------------------------------------------------------------------
# IEEE .mat extractor
# ---------------------------------------------------------------------------
def extract_ieee_mat(mat_path: Path, max_packets: int = 0) -> dict:
    """Extract amplitude data from an IEEE .mat file.

    The structure is:
        mat['cores'] -> (1, N) cell array
        Each cell -> (1, 4) array (4 Rx antennas)
        Each antenna -> nested struct: .nss[0,0][0,0]['data'][0,0] -> (1, 1024) complex128

    We extract amplitude from the first antenna and keep only active
    (non-zero) subcarriers.

    Returns
    -------
    dict with 'amplitudes' (N, C), 'timestamps' (N,), 'labels' (N,)
    """
    print(f"  Loading {mat_path.name}...")
    mat = sio.loadmat(str(mat_path))
    cores = mat['cores']
    n_packets = cores.shape[1]
    if max_packets > 0:
        n_packets = min(n_packets, max_packets)
    print(f"  Packets to extract: {n_packets}")

    all_amps = []
    for i in range(n_packets):
        entry = cores[0, i]
        # First antenna (index 0)
        col = entry[0, 0]
        nss_obj = col['nss'][0, 0]
        data_struct = nss_obj[0, 0]
        csi_complex = data_struct['data'][0, 0].flatten()
        all_amps.append(np.abs(csi_complex))

        if (i + 1) % 5000 == 0:
            print(f"    Extracted {i + 1}/{n_packets}...")

    all_amps = np.array(all_amps, dtype=np.float32)

    # Remove zero-only columns (guard band subcarriers)
    col_sum = all_amps.sum(axis=0)
    active_mask = col_sum > 0
    all_amps = all_amps[:, active_mask]
    print(f"  Active subcarriers: {all_amps.shape[1]} (from 1024)")

    # Generate synthetic timestamps (IEEE data has no timestamps)
    # Assume ~100 Hz sampling for 80 MHz bandwidth captures
    timestamps = np.arange(n_packets, dtype=np.float64) / 100.0

    # Determine label from filename
    stem = mat_path.stem  # e.g. 'class_ambulatory_session_01'
    for key, label in IEEE_LABEL_MAP.items():
        if key in stem:
            break
    else:
        label = 'unknown'

    labels = np.array([label] * n_packets)
    print(f"  Label: '{label}', Shape: {all_amps.shape}")

    return {
        'amplitudes': all_amps,
        'timestamps': timestamps,
        'labels': labels,
    }


# ---------------------------------------------------------------------------
# Processing logic
# ---------------------------------------------------------------------------
def process_esp32_data(pipeline: CSIDenoisePipeline, data_dir: Path,
                       output_dir: Path, fit: bool = True) -> None:
    """Process all ESP32 session .npz files.

    Each file is preprocessed individually (stages 1-3: outlier removal,
    interpolation, filtering).  Then all preprocessed data is concatenated
    for PCA + Scaler fitting (stages 4-5).  This prevents interpolation
    across timestamp gaps between files.
    """
    npz_files = sorted(data_dir.glob('session*/raw/*.npz'))
    if not npz_files:
        print("[ESP32] No .npz files found in data/session*/raw/")
        return

    print(f"\n{'='*60}")
    print(f"[ESP32] Processing {len(npz_files)} files")
    print(f"{'='*60}")

    # Stage 1-3: Preprocess each file individually
    preprocessed = []  # list of (filtered_amps, filtered_ts, label, out_name)

    for npz_path in npz_files:
        data = np.load(npz_path)
        amps = data['amplitudes']
        ts = data['timestamps']
        lbls = data['labels']

        rel = npz_path.relative_to(data_dir)
        session = list(rel.parts)[0] if len(rel.parts) > 1 else 'default'
        out_name = f"{session}_{npz_path.stem}"

        duration = ts[-1] - ts[0]
        print(f"  {rel}: {amps.shape[0]} packets, {amps.shape[1]} subs, "
              f"duration={duration:.2f}s, label={np.unique(lbls)}")

        filtered, new_ts = pipeline.preprocess(amps, ts)
        print(f"    -> {filtered.shape[0]} samples after 100Hz resample "
              f"(duration={new_ts[-1] - new_ts[0]:.2f}s)")

        preprocessed.append((filtered, new_ts, lbls[0], out_name))

    # Stage 4-5: Combine for PCA + Scaler fitting
    combined = np.concatenate([p[0] for p in preprocessed], axis=0)
    print(f"\n  Combined for PCA: {combined.shape[0]} samples, "
          f"{combined.shape[1]} subcarriers")

    if fit:
        all_reduced = pipeline.fit_reduce(combined)
    else:
        all_reduced = pipeline.apply_reduce(combined)

    print(f"  After PCA+Scaler: {all_reduced.shape[0]} samples, "
          f"{all_reduced.shape[1]} components")
    if pipeline.pca is not None:
        print(f"  PCA explained variance: {pipeline.pca.explained_variance_ratio_}")

    # Split back into per-file outputs
    esp_out = output_dir / 'esp32'
    esp_out.mkdir(parents=True, exist_ok=True)

    cursor = 0
    for filtered, new_ts, label, out_name in preprocessed:
        n = filtered.shape[0]
        chunk_amps = all_reduced[cursor:cursor + n]
        chunk_labels = np.array([label] * n)

        out_path = esp_out / f"{out_name}.npz"
        np.savez_compressed(
            out_path,
            amplitudes=chunk_amps,
            timestamps=new_ts,
            labels=chunk_labels,
        )
        print(f"  Saved: {out_path.relative_to(output_dir)} "
              f"({chunk_amps.shape[0]} samples, {chunk_amps.shape[1]} components)")
        cursor += n


def process_ieee_data(pipeline_cfg: dict, datasets_dir: Path,
                      output_dir: Path) -> None:
    """Process IEEE .mat files with a dedicated pipeline.

    Because the IEEE data has a different number of subcarriers (996)
    compared to the ESP32 data (64), PCA must be fitted separately.
    Both still reduce to the same k=n_components output, so the neural
    network receives identically shaped tensors.
    """
    mat_files = sorted(datasets_dir.glob('*.mat'))
    if not mat_files:
        print("[IEEE] No .mat files found in datasets/")
        return

    print(f"\n{'='*60}")
    print(f"[IEEE] Processing {len(mat_files)} files")
    print(f"{'='*60}")

    ieee_out = output_dir / 'ieee'
    ieee_out.mkdir(parents=True, exist_ok=True)

    # Create a fresh pipeline for IEEE data (same hyperparams, separate PCA fit)
    ieee_pipeline = CSIDenoisePipeline(**pipeline_cfg)

    # Stage 1-3: Preprocess each file individually
    preprocessed = []
    for mat_path in mat_files:
        print(f"\n--- {mat_path.name} ---")
        raw = extract_ieee_mat(mat_path, max_packets=5000)

        filtered, new_ts = ieee_pipeline.preprocess(
            raw['amplitudes'], raw['timestamps']
        )
        print(f"  -> {filtered.shape[0]} samples after 100Hz resample")

        # Derive output name
        stem = mat_path.stem
        for key in IEEE_LABEL_MAP:
            if key in stem:
                out_name = key
                break
        else:
            out_name = stem

        preprocessed.append((filtered, new_ts, raw['labels'][0], out_name))

    # Stage 4-5: Combine for PCA + Scaler fitting
    combined = np.concatenate([p[0] for p in preprocessed], axis=0)
    print(f"\n  IEEE combined for PCA: {combined.shape[0]} samples, "
          f"{combined.shape[1]} subcarriers")

    all_reduced = ieee_pipeline.fit_reduce(combined)
    print(f"  After PCA+Scaler: {all_reduced.shape[0]} samples, "
          f"{all_reduced.shape[1]} components")
    if ieee_pipeline.pca is not None:
        print(f"  PCA explained variance: {ieee_pipeline.pca.explained_variance_ratio_}")

    # Split back into per-file outputs
    cursor = 0
    for filtered, new_ts, label, out_name in preprocessed:
        n = filtered.shape[0]
        chunk_amps = all_reduced[cursor:cursor + n]
        chunk_labels = np.array([label] * n)

        out_path = ieee_out / f"{out_name}.npz"
        np.savez_compressed(
            out_path,
            amplitudes=chunk_amps,
            timestamps=new_ts,
            labels=chunk_labels,
        )
        print(f"  Saved: {out_path.relative_to(output_dir)} "
              f"({chunk_amps.shape[0]} samples, {chunk_amps.shape[1]} components)")
        cursor += n

    # Save IEEE-specific pipeline
    ieee_pipeline.save(output_dir.parent / 'models' / 'dsp_pipeline_ieee.pkl')


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser(
        description="Phase 2 - Batch DSP processing of CSI data"
    )
    parser.add_argument(
        '--source', choices=['all', 'esp32', 'ieee'], default='all',
        help="Which data source to process (default: all)"
    )
    parser.add_argument(
        '--n-components', type=int, default=5,
        help="Number of PCA components (default: 5)"
    )
    parser.add_argument(
        '--cutoff', type=float, default=5.0,
        help="Butterworth low-pass cutoff in Hz (default: 5.0)"
    )
    parser.add_argument(
        '--target-fs', type=float, default=100.0,
        help="Target sampling rate for interpolation in Hz (default: 100.0)"
    )
    args = parser.parse_args()

    project_root = Path(__file__).parent
    data_dir = project_root / 'data'
    datasets_dir = project_root / 'datasets'
    output_dir = data_dir / 'cleaned'
    models_dir = project_root / 'models'

    output_dir.mkdir(parents=True, exist_ok=True)

    print("Phase 2: DSP & Cleansing - Batch Processor")
    print(f"  PCA components:  {args.n_components}")
    print(f"  Butterworth cutoff: {args.cutoff} Hz")
    print(f"  Target sample rate: {args.target_fs} Hz")
    print(f"  Output directory:   {output_dir}")
    print()

    pipeline_cfg = {
        'target_fs': args.target_fs,
        'cutoff_hz': args.cutoff,
        'n_components': args.n_components,
    }

    pipeline = CSIDenoisePipeline(**pipeline_cfg)

    if args.source in ('all', 'esp32'):
        process_esp32_data(pipeline, data_dir, output_dir, fit=True)
        # Save ESP32-fitted pipeline for Phase 5 live inference
        pipeline.save(models_dir / 'dsp_pipeline.pkl')

    if args.source in ('all', 'ieee'):
        process_ieee_data(pipeline_cfg, datasets_dir, output_dir)

    print(f"\nDone! Cleaned data saved to {output_dir}")


if __name__ == '__main__':
    main()

