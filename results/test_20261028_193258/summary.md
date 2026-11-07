# Evaluation Report: session_20261028_192659.log

**Session Type:** Unlabeled Live Inference

- **Total Inference Frames:** 2096
- **Debounced State Transitions:** 92

## Metrics (Evaluated on Ground Truth)

- **Evaluated Ground Truth Frames:** 2096
- **EMPTY Ground Truth:** 1229 frames (~122.9s)
- **WALKING Ground Truth:** 867 frames (~86.7s)

### Raw Predictions
- **Accuracy:** 60.78% (1274/2096)
- **Balanced Accuracy:** 62.01%
- **False Alarm Rate (FAR):** 270.46 alarms/min (554 false walking frames / 2.05 min empty)

| Class | Precision | Recall | F1 Score | Support |
|-------|-----------|--------|----------|---------|
| EMPTY | 0.716 | 0.549 | 0.622 | 1229 |
| WALKING | 0.520 | 0.691 | 0.593 | 867 |

**Confusion Matrix:**
| True \ Pred | EMPTY | WALKING |
|-------------|-------|---------|
| **EMPTY** | 675 | 554 |
| **WALKING** | 268 | 599 |

### Debounced Predictions
- **Accuracy:** 61.35% (1286/2096)
- **Balanced Accuracy:** 62.71%
- **False Alarm Rate (FAR):** 270.95 alarms/min (555 false walking frames / 2.05 min empty)

| Class | Precision | Recall | F1 Score | Support |
|-------|-----------|--------|----------|---------|
| EMPTY | 0.726 | 0.548 | 0.625 | 1229 |
| WALKING | 0.524 | 0.706 | 0.602 | 867 |

**Confusion Matrix:**
| True \ Pred | EMPTY | WALKING |
|-------------|-------|---------|
| **EMPTY** | 674 | 555 |
| **WALKING** | 255 | 612 |

### Energy Distributions by Ground Truth
- **EMPTY:** Mean = 0.01058, Median = 0.01030, p95 = 0.01376, Min = 0.00310, Max = 0.10100 (Frames: 1229)
- **WALKING:** Mean = 0.01346, Median = 0.01230, p95 = 0.02157, Min = 0.00420, Max = 0.04020 (Frames: 867)
