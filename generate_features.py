"""Phase 3: Batch Feature Generation -- Recurrence Plot dataset builder.

Processes all cleaned .npz files from Phase 2, generates Recurrence Plot
image tensors, and saves stratified train/test splits for Phase 4.

Usage:
    python generate_features.py [--window 200] [--stride 25] [--size 64]
                                [--test-ratio 0.2] [--source all|esp32|ieee]
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from sklearn.model_selection import train_test_split

from feature_engineering import RecurrencePlotTransformer


# Label mapping: string -> integer
LABEL_MAP = {
    'empty': 0,
    'walking': 1,
    'falling': 2,
}


def process_cleaned_files(cleaned_dir: Path, source: str,
                          rpt: RecurrencePlotTransformer) -> tuple[
                              np.ndarray, np.ndarray, list[str]]:
    """Process all cleaned .npz files and return RP tensors + labels.

    Parameters
    ----------
    cleaned_dir : Path
        Root of cleaned data (e.g. data/cleaned/).
    source : str
        'all', 'esp32', or 'ieee'.
    rpt : RecurrencePlotTransformer
        Configured transformer instance.

    Returns
    -------
    X : ndarray, shape (total_windows, 1, H, H)
    y : ndarray, shape (total_windows,), integer labels
    sources : list of str, source description per window
    """
    all_X = []
    all_y = []
    all_sources = []

    # Determine which subdirectories to scan
    subdirs = []
    if source in ('all', 'esp32'):
        esp_dir = cleaned_dir / 'esp32'
        if esp_dir.exists():
            subdirs.append(('esp32', esp_dir))
    if source in ('all', 'ieee'):
        ieee_dir = cleaned_dir / 'ieee'
        if ieee_dir.exists():
            subdirs.append(('ieee', ieee_dir))

    for src_name, src_dir in subdirs:
        npz_files = sorted(src_dir.glob('*.npz'))
        if not npz_files:
            print(f"  [{src_name}] No .npz files found in {src_dir}")
            continue

        print(f"\n  [{src_name}] Processing {len(npz_files)} files")

        for npz_path in npz_files:
            data = np.load(npz_path)
            amps = data['amplitudes']
            label_str = str(data['labels'][0])

            if label_str not in LABEL_MAP:
                print(f"    Skipping {npz_path.name}: unknown label '{label_str}'")
                continue

            label_int = LABEL_MAP[label_str]

            # Generate RP images for this file
            images, indices = rpt.transform(amps)
            n_windows = images.shape[0]

            if n_windows == 0:
                print(f"    {npz_path.name}: too short for windowing "
                      f"({amps.shape[0]} samples < {rpt.window_size} window)")
                continue

            labels = np.full(n_windows, label_int, dtype=np.int64)

            all_X.append(images)
            all_y.append(labels)
            all_sources.extend([f"{src_name}/{npz_path.stem}"] * n_windows)

            print(f"    {npz_path.name}: {amps.shape[0]} samples -> "
                  f"{n_windows} windows, label={label_str}({label_int})")

    if not all_X:
        return (
            np.empty((0, 1, rpt.output_size, rpt.output_size), dtype=np.float32),
            np.empty((0,), dtype=np.int64),
            [],
        )

    X = np.concatenate(all_X, axis=0)
    y = np.concatenate(all_y, axis=0)
    return X, y, all_sources


def main():
    parser = argparse.ArgumentParser(
        description="Phase 3 - Recurrence Plot feature generation"
    )
    parser.add_argument(
        '--window', type=int, default=200,
        help="Window size in samples (default: 200 = 2.0s at 100Hz)"
    )
    parser.add_argument(
        '--stride', type=int, default=25,
        help="Stride in samples (default: 25 = 0.25s at 100Hz)"
    )
    parser.add_argument(
        '--size', type=int, default=64,
        help="Output RP image size (default: 64 -> 64x64)"
    )
    parser.add_argument(
        '--test-ratio', type=float, default=0.2,
        help="Fraction of data for test set (default: 0.2)"
    )
    parser.add_argument(
        '--source', choices=['all', 'esp32', 'ieee'], default='all',
        help="Which data source to process (default: all)"
    )
    args = parser.parse_args()

    data_dir = Path(__file__).parent / 'data'
    cleaned_dir = data_dir / 'cleaned'
    features_dir = data_dir / 'features'
    features_dir.mkdir(parents=True, exist_ok=True)

    print("Phase 3: Recurrence Plot Feature Generation")
    print(f"  Window size:  {args.window} samples ({args.window / 100:.1f}s)")
    print(f"  Stride:       {args.stride} samples ({args.stride / 100:.2f}s)")
    print(f"  Output size:  {args.size}x{args.size}")
    print(f"  Test ratio:   {args.test_ratio}")
    print(f"  Source:       {args.source}")
    print(f"  Output dir:   {features_dir}")

    rpt = RecurrencePlotTransformer(
        window_size=args.window,
        stride=args.stride,
        output_size=args.size,
    )

    X, y, sources = process_cleaned_files(cleaned_dir, args.source, rpt)

    if X.shape[0] == 0:
        print("\nNo windows generated. Check your data.")
        return

    print(f"\n{'='*60}")
    print(f"Total windows: {X.shape[0]}")
    print(f"Tensor shape:  {X.shape}  (batch, channels, H, W)")
    print(f"Label dtype:   {y.dtype}")
    print(f"NaN count:     {np.isnan(X).sum()}")
    print(f"Inf count:     {np.isinf(X).sum()}")
    print(f"Value range:   [{X.min():.4f}, {X.max():.4f}]")

    # Class distribution
    label_names = {v: k for k, v in LABEL_MAP.items()}
    print("\nClass distribution:")
    for label_int in sorted(np.unique(y)):
        count = (y == label_int).sum()
        print(f"  {label_names[label_int]:>10s} (label {label_int}): "
              f"{count:>5d} windows ({count / len(y) * 100:.1f}%)")

    # Train/test split (stratified)
    if args.test_ratio > 0:
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=args.test_ratio, random_state=42, stratify=y,
        )
    else:
        X_train, y_train = X, y
        X_test = np.empty((0, *X.shape[1:]), dtype=np.float32)
        y_test = np.empty((0,), dtype=np.int64)

    print(f"\nTrain set: {X_train.shape[0]} windows")
    print(f"Test set:  {X_test.shape[0]} windows")

    # Save
    np.save(features_dir / 'X_train.npy', X_train)
    np.save(features_dir / 'y_train.npy', y_train)
    np.save(features_dir / 'X_test.npy', X_test)
    np.save(features_dir / 'y_test.npy', y_test)

    # Also save the full dataset (useful for cross-validation)
    np.save(features_dir / 'X_all.npy', X)
    np.save(features_dir / 'y_all.npy', y)

    print(f"\nSaved to {features_dir}/")
    for name in ['X_train', 'y_train', 'X_test', 'y_test', 'X_all', 'y_all']:
        arr = np.load(features_dir / f'{name}.npy')
        print(f"  {name}.npy: shape={arr.shape}, dtype={arr.dtype}")

    print("\nDone!")


if __name__ == '__main__':
    main()
