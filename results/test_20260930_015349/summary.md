# Evaluation Report: session_20260930_015316.log

**Session Type:** Synthetic Mock Test

- **Total Inference Frames:** 40
- **Debounced State Transitions:** 1

## Metrics (Evaluated on Ground Truth)

### Raw Predictions
**Accuracy:** 80.00% (32/40)

| Class | Precision | Recall | F1 Score | Support |
|-------|-----------|--------|----------|---------|
| EMPTY | 0.714 | 1.000 | 0.833 | 20 |
| WALKING | 1.000 | 0.600 | 0.750 | 20 |

**Confusion Matrix:**
| True \ Pred | EMPTY | WALKING |
|-------------|-------|---------|
| **EMPTY** | 20 | 0 |
| **WALKING** | 8 | 12 |

### Debounced Predictions
**Accuracy:** 72.50% (29/40)

| Class | Precision | Recall | F1 Score | Support |
|-------|-----------|--------|----------|---------|
| EMPTY | 0.645 | 1.000 | 0.784 | 20 |
| WALKING | 1.000 | 0.450 | 0.621 | 20 |

**Confusion Matrix:**
| True \ Pred | EMPTY | WALKING |
|-------------|-------|---------|
| **EMPTY** | 20 | 0 |
| **WALKING** | 11 | 9 |

### Energy Distributions by Ground Truth
- **EMPTY:** Mean = 0.03803, Median = 0.03860, 95th Percentile = 0.04125 (Count: 20)
- **WALKING:** Mean = 0.35029, Median = 0.34300, 95th Percentile = 0.54078 (Count: 20)
