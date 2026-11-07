# Evaluation Report: session_20261028_192659.log

**Session Type:** Unlabeled Live Inference

- **Total Inference Frames:** 2146
- **Debounced State Transitions:** 94

## Metrics (Evaluated on Ground Truth)

- **Evaluated Ground Truth Frames:** 2146
- **EMPTY Ground Truth:** 1229 frames (~122.9s)
- **WALKING Ground Truth:** 917 frames (~91.7s)

### Raw Predictions
- **Accuracy:** 61.09% (1311/2146)
- **Balanced Accuracy:** 62.14%
- **False Alarm Rate (FAR):** 270.46 alarms/min (554 false walking frames / 2.05 min empty)

| Class | Precision | Recall | F1 Score | Support |
|-------|-----------|--------|----------|---------|
| EMPTY | 0.706 | 0.549 | 0.618 | 1229 |
| WALKING | 0.534 | 0.694 | 0.604 | 917 |

**Confusion Matrix:**
| True \ Pred | EMPTY | WALKING |
|-------------|-------|---------|
| **EMPTY** | 675 | 554 |
| **WALKING** | 281 | 636 |

### Debounced Predictions
- **Accuracy:** 62.02% (1331/2146)
- **Balanced Accuracy:** 63.24%
- **False Alarm Rate (FAR):** 270.95 alarms/min (555 false walking frames / 2.05 min empty)

| Class | Precision | Recall | F1 Score | Support |
|-------|-----------|--------|----------|---------|
| EMPTY | 0.722 | 0.548 | 0.623 | 1229 |
| WALKING | 0.542 | 0.716 | 0.617 | 917 |

**Confusion Matrix:**
| True \ Pred | EMPTY | WALKING |
|-------------|-------|---------|
| **EMPTY** | 674 | 555 |
| **WALKING** | 260 | 657 |

### Energy Distributions by Ground Truth
- **EMPTY:** Mean = 0.01058, Median = 0.01030, p95 = 0.01376, Min = 0.00310, Max = 0.10100 (Frames: 1229)
- **WALKING:** Mean = 0.01322, Median = 0.01210, p95 = 0.02132, Min = 0.00420, Max = 0.04020 (Frames: 917)
