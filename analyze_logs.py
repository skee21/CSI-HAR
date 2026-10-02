import os
import json
import argparse
from pathlib import Path
import numpy as np
from collections import defaultdict

def generate_report_from_log(log_path):
    y_true = []
    y_pred_raw = []
    y_pred_debounced = []
    mti_energy_by_gt = defaultdict(list)
    
    session_type = "unlabeled_live"
    total_inferences = 0
    transitions = 0
    last_debounced = None
    
    with open(log_path, 'r') as f:
        for line in f:
            if "INFERENCE {" in line:
                try:
                    js_str = line.split("INFERENCE ")[1].strip()
                    data = json.loads(js_str)
                    
                    if data.get('session_type'):
                        session_type = data['session_type']
                    
                    total_inferences += 1
                    
                    gt = data.get('ground_truth')
                    raw = data.get('raw')
                    debounced = data.get('debounced')
                    energy = data.get('mti_energy', 0)
                    
                    if last_debounced is not None and debounced != last_debounced:
                        transitions += 1
                    last_debounced = debounced
                    
                    if gt is not None:
                        y_true.append(gt)
                        y_pred_raw.append(raw)
                        y_pred_debounced.append(debounced)
                        mti_energy_by_gt[gt].append(energy)
                        
                except Exception:
                    pass
                    
    md = f"# Evaluation Report: {Path(log_path).name}\n\n"
    
    if session_type == "synthetic_mock":
        md += "**Session Type:** Synthetic Mock Test\n\n"
    elif session_type == "controlled_hardware_test":
        md += "**Session Type:** Controlled Hardware Validation\n\n"
    else:
        md += "**Session Type:** Unlabeled Live Inference\n\n"
        
    md += f"- **Total Inference Frames:** {total_inferences}\n"
    md += f"- **Debounced State Transitions:** {transitions}\n\n"
    
    if len(y_true) > 0:
        md += "## Metrics (Evaluated on Ground Truth)\n\n"
        
        for name, y_pred in [("Raw Predictions", y_pred_raw), ("Debounced Predictions", y_pred_debounced)]:
            correct = sum(1 for t, p in zip(y_true, y_pred) if t == p)
            acc = correct / len(y_true) * 100
            
            md += f"### {name}\n"
            md += f"**Accuracy:** {acc:.2f}% ({correct}/{len(y_true)})\n\n"
            
            md += "| Class | Precision | Recall | F1 Score | Support |\n"
            md += "|-------|-----------|--------|----------|---------|\n"
            
            classes = ["EMPTY", "WALKING"]
            for cls in classes:
                tp = sum(1 for t, p in zip(y_true, y_pred) if t == cls and p == cls)
                fp = sum(1 for t, p in zip(y_true, y_pred) if t != cls and p == cls)
                fn = sum(1 for t, p in zip(y_true, y_pred) if t == cls and p != cls)
                support = sum(1 for t in y_true if t == cls)
                
                precision = tp / (tp + fp) if (tp + fp) > 0 else 0
                recall = tp / (tp + fn) if (tp + fn) > 0 else 0
                f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0
                
                md += f"| {cls} | {precision:.3f} | {recall:.3f} | {f1:.3f} | {support} |\n"
            
            md += "\n**Confusion Matrix:**\n"
            md += "| True \\ Pred | EMPTY | WALKING |\n"
            md += "|-------------|-------|---------|\n"
            for t_cls in classes:
                row = f"| **{t_cls}** |"
                for p_cls in classes:
                    count = sum(1 for t, p in zip(y_true, y_pred) if t == t_cls and p == p_cls)
                    row += f" {count} |"
                md += row + "\n"
            md += "\n"
            
        md += "### Energy Distributions by Ground Truth\n"
        for gt, energies in mti_energy_by_gt.items():
            if len(energies) > 0:
                mean_e = np.mean(energies)
                p50 = np.percentile(energies, 50)
                p95 = np.percentile(energies, 95)
                md += f"- **{gt}:** Mean = {mean_e:.5f}, Median = {p50:.5f}, 95th Percentile = {p95:.5f} (Count: {len(energies)})\n"
                
    else:
        md += "## Live Distribution\n\n"
        md += "*Note: No explicit ground-truth labels found. The following represents the distribution of model predictions, NOT accuracy.*\n\n"
        
        dist_raw = {"EMPTY": 0, "WALKING": 0}
        dist_deb = {"EMPTY": 0, "WALKING": 0}
        
        with open(log_path, 'r') as f:
            for line in f:
                if "INFERENCE {" in line:
                    try:
                        js_str = line.split("INFERENCE ")[1].strip()
                        data = json.loads(js_str)
                        r = data.get('raw')
                        d = data.get('debounced')
                        if r in dist_raw: dist_raw[r] += 1
                        if d in dist_deb: dist_deb[d] += 1
                    except Exception:
                        pass
                        
        md += "**Debounced Prediction Distribution:**\n"
        total = sum(dist_deb.values())
        if total > 0:
            for k, v in dist_deb.items():
                md += f"- {k}: {v} ({v/total*100:.1f}%)\n"
        
    return md, None

def analyze_log(log_path):
    print(f"--- Analyzing {log_path} ---")
    md, _ = generate_report_from_log(log_path)
    print(md)

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument('logs', nargs='+', help='Log files to analyze')
    args = parser.parse_args()
    
    for lp in args.logs:
        analyze_log(lp)
