# Evaluation Report: session_20261031_091914.log

**Session Type:** Unlabeled Live Inference

- **Total Inference Frames:** 692
- **Debounced State Transitions:** 36

## Metrics (Evaluated on Ground Truth)

- **Evaluated Ground Truth Frames:** 692
- **EMPTY Ground Truth:** 161 frames (~16.1s)
- **WALKING Ground Truth:** 531 frames (~53.1s)

### Raw Predictions
- **Accuracy:** 44.36% (307/692)
- **Balanced Accuracy:** 57.69%
- **False Alarm Rate (FAR):** 104.35 alarms/min (28 false walking frames / 0.27 min empty)

| Class | Precision | Recall | F1 Score | Support |
|-------|-----------|--------|----------|---------|
| EMPTY | 0.271 | 0.826 | 0.409 | 161 |
| WALKING | 0.861 | 0.328 | 0.475 | 531 |

**Confusion Matrix:**
| True \ Pred | EMPTY | WALKING |
|-------------|-------|---------|
| **EMPTY** | 133 | 28 |
| **WALKING** | 357 | 174 |

### Debounced Predictions
- **Accuracy:** 45.95% (318/692)
- **Balanced Accuracy:** 61.10%
- **False Alarm Rate (FAR):** 63.35 alarms/min (17 false walking frames / 0.27 min empty)

| Class | Precision | Recall | F1 Score | Support |
|-------|-----------|--------|----------|---------|
| EMPTY | 0.287 | 0.894 | 0.435 | 161 |
| WALKING | 0.911 | 0.328 | 0.482 | 531 |

**Confusion Matrix:**
| True \ Pred | EMPTY | WALKING |
|-------------|-------|---------|
| **EMPTY** | 144 | 17 |
| **WALKING** | 357 | 174 |

### Energy Distributions by Ground Truth
- **EMPTY:** Mean = 0.00693, Median = 0.00690, p95 = 0.00900, Min = 0.00450, Max = 0.01030 (Frames: 161)
- **WALKING:** Mean = 0.00751, Median = 0.00710, p95 = 0.01090, Min = 0.00110, Max = 0.02350 (Frames: 531)
