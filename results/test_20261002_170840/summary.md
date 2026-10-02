# Evaluation Report: session_20261002_170743.log

**Session Type:** Synthetic Mock Test

- **Total Inference Frames:** 196
- **Debounced State Transitions:** 1

## Metrics (Evaluated on Ground Truth)

### Raw Predictions
**Accuracy:** 90.82% (178/196)

| Class | Precision | Recall | F1 Score | Support |
|-------|-----------|--------|----------|---------|
| EMPTY | 0.845 | 1.000 | 0.916 | 98 |
| WALKING | 1.000 | 0.816 | 0.899 | 98 |

**Confusion Matrix:**
| True \ Pred | EMPTY | WALKING |
|-------------|-------|---------|
| **EMPTY** | 98 | 0 |
| **WALKING** | 18 | 80 |

### Debounced Predictions
**Accuracy:** 90.82% (178/196)

| Class | Precision | Recall | F1 Score | Support |
|-------|-----------|--------|----------|---------|
| EMPTY | 0.845 | 1.000 | 0.916 | 98 |
| WALKING | 1.000 | 0.816 | 0.899 | 98 |

**Confusion Matrix:**
| True \ Pred | EMPTY | WALKING |
|-------------|-------|---------|
| **EMPTY** | 98 | 0 |
| **WALKING** | 18 | 80 |

### Energy Distributions by Ground Truth
- **EMPTY:** Mean = 0.15628, Median = 0.14975, 95th Percentile = 0.24449 (Count: 98)
- **WALKING:** Mean = 4.07401, Median = 0.29335, 95th Percentile = 29.16537 (Count: 98)
