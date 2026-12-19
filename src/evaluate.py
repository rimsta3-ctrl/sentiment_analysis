"""
evaluate.py

Shared evaluation: metrics, confusion matrix, saved runs and the results table.

Both training scripts call `record_run` once, after model selection is over.
It stores the test metrics and predictions, so the table, the confusion
matrix and the error analysis never need to touch the test set again.

    python src/evaluate.py        # rebuild results/results.md from saved runs
"""

import json
import os
from datetime import datetime, timezone

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, precision_recall_fscore_support

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RESULTS_DIR = os.path.join(ROOT, "results")
MODELS = {"baseline": "TF-IDF + LogReg", "transformer": "DistilBERT"}
DATASETS = {"imdb": "IMDB", "twitter": "Twitter"}


def compute_metrics(y_true, y_pred) -> dict:
    precision, recall, f1, _ = precision_recall_fscore_support(y_true, y_pred, average="binary", zero_division=0)
    return {"accuracy": float(accuracy_score(y_true, y_pred)), "f1": float(f1),
            "precision": float(precision), "recall": float(recall)}


def full_report(y_true, y_pred, labels=("negative", "positive"), out_path=None, title="Confusion Matrix"):
    print(classification_report(y_true, y_pred, labels=[0, 1], target_names=labels, zero_division=0))

    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    fig, ax = plt.subplots(figsize=(4.6, 4))
    im = ax.imshow(cm, cmap="Blues", vmin=0)
    ax.set_xticks(range(len(labels)), labels)
    ax.set_yticks(range(len(labels)), labels)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    ax.set_title(title)
    for i in range(len(labels)):
        for j in range(len(labels)):
            ax.text(j, i, f"{cm[i, j]:,}", ha="center", va="center",
                    color="white" if cm[i, j] > cm.max() / 2 else "black")
    fig.colorbar(im)
    fig.tight_layout()

    if out_path:
        os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
        fig.savefig(out_path, dpi=150)
        print(f"Confusion matrix saved to {out_path}")
    plt.close(fig)

    return cm


def record_run(model: str, dataset: str, texts, y_true, proba_positive, val_metrics: dict,
               config: dict, results_dir: str = RESULTS_DIR) -> dict:
    """Score the test predictions and save metrics, predictions and confusion matrix."""
    y_true = np.asarray(y_true).astype(int)
    proba_positive = np.asarray(proba_positive, dtype=float)
    y_pred = (proba_positive >= 0.5).astype(int)
    os.makedirs(results_dir, exist_ok=True)
    name = f"{model}_{dataset}"

    cm = full_report(y_true, y_pred, out_path=os.path.join(results_dir, f"confusion_{name}.png"),
                     title=f"{MODELS.get(model, model)} on {DATASETS.get(dataset, dataset)}")
    run = {
        "model": model, "dataset": dataset,
        "date_utc": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M"),
        "n_test": int(len(y_true)),
        "validation": val_metrics, "test": compute_metrics(y_true, y_pred),
        "confusion_matrix": cm.tolist(), "config": config,
    }
    with open(os.path.join(results_dir, f"run_{name}.json"), "w", encoding="utf-8") as f:
        json.dump(run, f, indent=2)

    predictions = pd.DataFrame({"text": list(texts), "label": y_true, "pred": y_pred,
                                "confidence": np.maximum(proba_positive, 1 - proba_positive).round(4)})
    wrong = predictions[predictions["label"] != predictions["pred"]].copy()
    wrong["text"] = wrong["text"].str.replace(r"@\w+", "@user", regex=True)  # no account names in result files
    wrong.to_csv(os.path.join(results_dir, f"misclassified_{name}.csv"), index_label="test_row")
    return run


def build_table(results_dir: str = RESULTS_DIR) -> str:
    """Both models on both datasets. A run that has not been done is shown as such."""
    lines = ["| Dataset | Model | Test size | Accuracy | Precision | Recall | F1 |",
             "|---|---|---|---|---|---|---|"]
    for dataset, dataset_name in DATASETS.items():
        for model, model_name in MODELS.items():
            path = os.path.join(results_dir, f"run_{model}_{dataset}.json")
            if not os.path.exists(path):
                lines.append(f"| {dataset_name} | {model_name} | _not run yet_ | | | | |")
                continue
            with open(path, encoding="utf-8") as f:
                run = json.load(f)
            t = run["test"]
            lines.append(f"| {dataset_name} | {model_name} | {run['n_test']:,} | {t['accuracy']:.1%} | "
                         f"{t['precision']:.1%} | {t['recall']:.1%} | {t['f1']:.1%} |")
    table = "\n".join(lines) + "\n"
    os.makedirs(results_dir, exist_ok=True)
    with open(os.path.join(results_dir, "results.md"), "w", encoding="utf-8") as f:
        f.write(table)
    return table


if __name__ == "__main__":
    print(build_table())
