# Evaluation Report: session_20261002_175547.log

**Session Type:** Synthetic Mock Test

- **Total Inference Frames:** 196
- **Debounced State Transitions:** 1

## Metrics (Evaluated on Ground Truth)

### Raw Predictions
**Accuracy:** 96.43% (189/196)

| Class | Precision | Recall | F1 Score | Support |
|-------|-----------|--------|----------|---------|
| EMPTY | 0.933 | 1.000 | 0.966 | 98 |
| WALKING | 1.000 | 0.929 | 0.963 | 98 |

**Confusion Matrix:**
| True \ Pred | EMPTY | WALKING |
|-------------|-------|---------|
| **EMPTY** | 98 | 0 |
| **WALKING** | 7 | 91 |

### Debounced Predictions
**Accuracy:** 98.98% (194/196)

| Class | Precision | Recall | F1 Score | Support |
|-------|-----------|--------|----------|---------|
| EMPTY | 0.980 | 1.000 | 0.990 | 98 |
| WALKING | 1.000 | 0.980 | 0.990 | 98 |

**Confusion Matrix:**
| True \ Pred | EMPTY | WALKING |
|-------------|-------|---------|
| **EMPTY** | 98 | 0 |
| **WALKING** | 2 | 96 |

### Energy Distributions by Ground Truth
- **EMPTY:** Mean = 0.13717, Median = 0.13280, 95th Percentile = 0.18493 (Count: 98)
- **WALKING:** Mean = 12.60843, Median = 0.27345, 95th Percentile = 95.25609 (Count: 98)
