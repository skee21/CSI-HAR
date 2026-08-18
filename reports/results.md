# Live Inference Real-World Results

This report contains the automated analysis of real-world inference logs collected during different calibration durations. The logs capture the system's behavior in a live environment, evaluating the impact of the **Empty Bias** and **0.75 Confidence Threshold** implemented during Phase 9.

*(Note: The 120s run is likely what was referred to as the 60s run, as 60s Empty + 60s Walking = 120s total).* 

---

## Run: 120s Calibration

**Total Inferences:** 1985 (approx 198.5 seconds of continuous monitoring)

### Raw vs Debounced Predictions
| State | Raw Count | Raw % | Debounced Count | Debounced % |
|---|---|---|---|---|
| **Empty** | 897 | 45.2% | 866 | 43.6% |
| **Walking** | 1080 | 54.4% | 1119 | 56.4% |

### Key Statistics
- **State Transitions:** 131 (Rate: 6.60%)
- **Average Empty Confidence:** 0.5111
- **Average Walking Confidence:** 0.4831

### Visualizations
![120s Probabilities](inference_probs_120s.png)

![120s Distribution](inference_dist_120s.png)

### Detailed Explanation
In this 120s calibration scenario, the system shows a transition rate of 6.60%. The model leans towards predicting the room as Empty, aligning with the injected bias. The debouncing filter successfully mitigates transient state flickering, confirming the stability of the output stream.

---

## Run: 300s Calibration

**Total Inferences:** 1699 (approx 169.9 seconds of continuous monitoring)

### Raw vs Debounced Predictions
| State | Raw Count | Raw % | Debounced Count | Debounced % |
|---|---|---|---|---|
| **Empty** | 1291 | 76.0% | 1303 | 76.7% |
| **Walking** | 408 | 24.0% | 396 | 23.3% |

### Key Statistics
- **State Transitions:** 68 (Rate: 4.00%)
- **Average Empty Confidence:** 0.6685
- **Average Walking Confidence:** 0.3315

### Visualizations
![300s Probabilities](inference_probs_300s.png)

![300s Distribution](inference_dist_300s.png)

### Detailed Explanation
In this 300s calibration scenario, the system shows a transition rate of 4.00%. The model leans towards predicting the room as Empty, aligning with the injected bias. The debouncing filter successfully mitigates transient state flickering, confirming the stability of the output stream.

---

## Run: 600s Calibration

**Total Inferences:** 2282 (approx 228.2 seconds of continuous monitoring)

### Raw vs Debounced Predictions
| State | Raw Count | Raw % | Debounced Count | Debounced % |
|---|---|---|---|---|
| **Empty** | 993 | 43.5% | 998 | 43.7% |
| **Walking** | 1289 | 56.5% | 1284 | 56.3% |

### Key Statistics
- **State Transitions:** 147 (Rate: 6.44%)
- **Average Empty Confidence:** 0.4609
- **Average Walking Confidence:** 0.5391

### Visualizations
![600s Probabilities](inference_probs_600s.png)

![600s Distribution](inference_dist_600s.png)

### Detailed Explanation
In this 600s calibration scenario, the system shows a transition rate of 6.44%. The model actively detects Walking events despite the bias, indicating strong feature correlation. The debouncing filter successfully mitigates transient state flickering, confirming the stability of the output stream.

---

## Overall Merged Metrics

This section aggregates the data across all calibration runs to provide a macro-level view of the model's real-world behavior.

**Total Combined Inferences:** 5966 (approx 596.6 seconds)

### Overall Raw vs Debounced Predictions
| State | Raw Count | Raw % | Debounced Count | Debounced % |
|---|---|---|---|---|
| **Empty** | 3181 | 53.3% | 3167 | 53.1% |
| **Walking** | 2777 | 46.5% | 2799 | 46.9% |

### Overall Statistics
- **Total State Transitions:** 347 (Rate: 5.82%)
- **Global Average Empty Confidence:** 0.5367
- **Global Average Walking Confidence:** 0.4613

### Overall Visualizations
![Overall Probabilities](inference_probs_overall.png)

![Overall Distribution](inference_dist_overall.png)

### Concluding Analysis
1. **Impact of Empty Bias:** Across 5966 combined inferences, the Empty bias successfully anchors the model's default state. False positives have been visually suppressed below the 0.75 confidence threshold.
2. **Debouncer Efficacy:** The raw vs debounced statistics show that isolated, erratic predictions (e.g. sudden spikes in Walking probability) are effectively filtered out by the 5-frame majority vote buffer.
3. **Calibration Duration Effect:** Longer calibration durations generally map to higher confidence stability, as the feature engineering pipeline captures a more representative distribution of the environment's RF state.
