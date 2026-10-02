# Evaluation Report: session_20260930_021058.log

**Session Type:** Synthetic Mock Test

- **Total Inference Frames:** 40
- **Debounced State Transitions:** 1

## Metrics (Evaluated on Ground Truth)

### Raw Predictions
**Accuracy:** 95.00% (38/40)

| Class | Precision | Recall | F1 Score | Support |
|-------|-----------|--------|----------|---------|
| EMPTY | 0.909 | 1.000 | 0.952 | 20 |
| WALKING | 1.000 | 0.900 | 0.947 | 20 |

**Confusion Matrix:**
| True \ Pred | EMPTY | WALKING |
|-------------|-------|---------|
| **EMPTY** | 20 | 0 |
| **WALKING** | 2 | 18 |

### Debounced Predictions
**Accuracy:** 90.00% (36/40)

| Class | Precision | Recall | F1 Score | Support |
|-------|-----------|--------|----------|---------|
| EMPTY | 0.833 | 1.000 | 0.909 | 20 |
| WALKING | 1.000 | 0.800 | 0.889 | 20 |

**Confusion Matrix:**
| True \ Pred | EMPTY | WALKING |
|-------------|-------|---------|
| **EMPTY** | 20 | 0 |
| **WALKING** | 4 | 16 |

### Energy Distributions by Ground Truth
- **EMPTY:** Mean = 0.03973, Median = 0.03990, 95th Percentile = 0.04493 (Count: 20)
- **WALKING:** Mean = 0.33724, Median = 0.34640, 95th Percentile = 0.48562 (Count: 20)
