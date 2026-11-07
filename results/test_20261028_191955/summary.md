# Evaluation Report: session_20261028_191900.log

**Session Type:** Synthetic Mock Test

- **Total Inference Frames:** 172
- **Debounced State Transitions:** 2

## Metrics (Evaluated on Ground Truth)

- **Evaluated Ground Truth Frames:** 172
- **EMPTY Ground Truth:** 82 frames (~8.2s)
- **WALKING Ground Truth:** 90 frames (~9.0s)

### Raw Predictions
- **Accuracy:** 88.37% (152/172)
- **Balanced Accuracy:** 88.35%
- **False Alarm Rate (FAR):** 73.17 alarms/min (10 false walking frames / 0.14 min empty)

| Class | Precision | Recall | F1 Score | Support |
|-------|-----------|--------|----------|---------|
| EMPTY | 0.878 | 0.878 | 0.878 | 82 |
| WALKING | 0.889 | 0.889 | 0.889 | 90 |

**Confusion Matrix:**
| True \ Pred | EMPTY | WALKING |
|-------------|-------|---------|
| **EMPTY** | 72 | 10 |
| **WALKING** | 10 | 80 |

### Debounced Predictions
- **Accuracy:** 84.88% (146/172)
- **Balanced Accuracy:** 84.85%
- **False Alarm Rate (FAR):** 95.12 alarms/min (13 false walking frames / 0.14 min empty)

| Class | Precision | Recall | F1 Score | Support |
|-------|-----------|--------|----------|---------|
| EMPTY | 0.841 | 0.841 | 0.841 | 82 |
| WALKING | 0.856 | 0.856 | 0.856 | 90 |

**Confusion Matrix:**
| True \ Pred | EMPTY | WALKING |
|-------------|-------|---------|
| **EMPTY** | 69 | 13 |
| **WALKING** | 13 | 77 |

### Energy Distributions by Ground Truth
- **EMPTY:** Mean = 0.00705, Median = 0.00000, p95 = 0.05780, Min = 0.00000, Max = 0.05780 (Frames: 82)
- **WALKING:** Mean = 0.04604, Median = 0.05740, p95 = 0.05790, Min = 0.00000, Max = 0.05810 (Frames: 90)
