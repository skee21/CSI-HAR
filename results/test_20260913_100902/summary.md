# Evaluation Report: session_20260913_100829.log

**Session Type:** Synthetic Mock Test

- **Total Inference Frames:** 40
- **Debounced State Transitions:** 0

## Metrics (Evaluated on Ground Truth)

### Raw Predictions
**Accuracy:** 52.50% (21/40)

| Class | Precision | Recall | F1 Score | Support |
|-------|-----------|--------|----------|---------|
| EMPTY | 0.513 | 1.000 | 0.678 | 20 |
| WALKING | 1.000 | 0.050 | 0.095 | 20 |

**Confusion Matrix:**
| True \ Pred | EMPTY | WALKING |
|-------------|-------|---------|
| **EMPTY** | 20 | 0 |
| **WALKING** | 19 | 1 |

### Debounced Predictions
**Accuracy:** 50.00% (20/40)

| Class | Precision | Recall | F1 Score | Support |
|-------|-----------|--------|----------|---------|
| EMPTY | 0.500 | 1.000 | 0.667 | 20 |
| WALKING | 0.000 | 0.000 | 0.000 | 20 |

**Confusion Matrix:**
| True \ Pred | EMPTY | WALKING |
|-------------|-------|---------|
| **EMPTY** | 20 | 0 |
| **WALKING** | 20 | 0 |

### Energy Distributions by Ground Truth
- **EMPTY:** Mean = 0.03897, Median = 0.03925, 95th Percentile = 0.04305 (Count: 20)
- **WALKING:** Mean = 0.02874, Median = 0.02835, 95th Percentile = 0.03484 (Count: 20)
