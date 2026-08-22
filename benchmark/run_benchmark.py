import os
import sys
import time
import json
from pathlib import Path
import numpy as np

# Ensure src is in python path
src_path = Path(__file__).resolve().parent.parent / "src"
if str(src_path) not in sys.path:
    sys.path.insert(0, str(src_path))

from business_scope_guardrail.classifier import scope_classifier
from business_scope_guardrail.model_manager import model_manager
from sklearn.metrics import classification_report, confusion_matrix, f1_score

def run_benchmark():
    dataset_path = Path(__file__).resolve().parent / "dataset_300.json"
    if not dataset_path.exists():
        print(f"Dataset not found at: {dataset_path}")
        return

    with open(dataset_path, "r", encoding="utf-8") as f:
        dataset = json.load(f)

    print(f"Starting benchmark on {len(dataset)} samples...")
    # Warmup
    scope_classifier.classify("Mensaje de prueba para calentamiento")

    latencies = []
    y_true, y_pred = [], []
    y_true_es, y_pred_es = [], []
    y_true_en, y_pred_en = [], []

    for sample in dataset:
        text = sample["text"]
        label = sample["label"]
        lang = sample["lang"]

        pred_label, conf, scores, latency_ms, _ = scope_classifier.classify(text)

        latencies.append(latency_ms)
        y_true.append(label)
        y_pred.append(pred_label)

        if lang == "es":
            y_true_es.append(label)
            y_pred_es.append(pred_label)
        else:
            y_true_en.append(label)
            y_pred_en.append(pred_label)

    p50 = np.percentile(latencies, 50)
    p95 = np.percentile(latencies, 95)
    p99 = np.percentile(latencies, 99)
    mean_lat = np.mean(latencies)

    f1_total = f1_score(y_true, y_pred, average="weighted")
    f1_es = f1_score(y_true_es, y_pred_es, average="weighted")
    f1_en = f1_score(y_true_en, y_pred_en, average="weighted")

    acc_total = np.mean(np.array(y_true) == np.array(y_pred))
    acc_es = np.mean(np.array(y_true_es) == np.array(y_pred_es))
    acc_en = np.mean(np.array(y_true_en) == np.array(y_pred_en))

    print("\n=======================================================")
    print("BENCHMARK RESULTS (300 SAMPLES)")
    print("=======================================================")
    print(f"Latency: P50={p50:.2f}ms | P95={p95:.2f}ms | P99={p99:.2f}ms | Mean={mean_lat:.2f}ms")
    print(f"Accuracy: Total={acc_total*100:.2f}% | ES={acc_es*100:.2f}% | EN={acc_en*100:.2f}%")
    print(f"F1 Weighted: Total={f1_total*100:.2f}% | ES={f1_es*100:.2f}% | EN={f1_en*100:.2f}%")
    print("\nClassification Report:\n")
    print(classification_report(y_true, y_pred, digits=4))

if __name__ == "__main__":
    run_benchmark()
