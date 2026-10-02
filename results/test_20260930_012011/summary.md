# Evaluation Report: session_20260930_011939.log

**Session Type:** Synthetic Mock Test

- **Total Inference Frames:** 39
- **Debounced State Transitions:** 0

## Metrics (Evaluated on Ground Truth)

### Raw Predictions
**Accuracy:** 48.72% (19/39)

| Class | Precision | Recall | F1 Score | Support |
|-------|-----------|--------|----------|---------|
| EMPTY | 0.487 | 1.000 | 0.655 | 19 |
| WALKING | 0.000 | 0.000 | 0.000 | 20 |

**Confusion Matrix:**
| True \ Pred | EMPTY | WALKING |
|-------------|-------|---------|
| **EMPTY** | 19 | 0 |
| **WALKING** | 20 | 0 |

### Debounced Predictions
**Accuracy:** 48.72% (19/39)

| Class | Precision | Recall | F1 Score | Support |
|-------|-----------|--------|----------|---------|
| EMPTY | 0.487 | 1.000 | 0.655 | 19 |
| WALKING | 0.000 | 0.000 | 0.000 | 20 |

**Confusion Matrix:**
| True \ Pred | EMPTY | WALKING |
|-------------|-------|---------|
| **EMPTY** | 19 | 0 |
| **WALKING** | 20 | 0 |

### Energy Distributions by Ground Truth
- **EMPTY:** Mean = 0.04878, Median = 0.04880, 95th Percentile = 0.05183 (Count: 19)
- **WALKING:** Mean = 0.05275, Median = 0.05300, 95th Percentile = 0.05675 (Count: 20)
