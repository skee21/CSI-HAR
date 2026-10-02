# Evaluation Report: session_20260930_022041.log

**Session Type:** Synthetic Mock Test

- **Total Inference Frames:** 40
- **Debounced State Transitions:** 1

## Metrics (Evaluated on Ground Truth)

### Raw Predictions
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
- **EMPTY:** Mean = 0.03606, Median = 0.03580, 95th Percentile = 0.04023 (Count: 20)
- **WALKING:** Mean = 0.32139, Median = 0.32180, 95th Percentile = 0.46122 (Count: 20)
