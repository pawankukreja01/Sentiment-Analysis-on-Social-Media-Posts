from pathlib import Path
import json
import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import f1_score, classification_report, confusion_matrix, ConfusionMatrixDisplay

LABEL_MAP = {0: "negative", 1: "neutral", 2: "positive"}

def evaluate_and_save(y_true, y_pred, out_dir: Path, prefix: str):
    out_dir.mkdir(parents=True, exist_ok=True)

    y_true = np.array(y_true)
    y_pred = np.array(y_pred)

    macro_f1 = f1_score(y_true, y_pred, average="macro")
    per_class_f1 = f1_score(y_true, y_pred, average=None, labels=[0,1,2])

    report = classification_report(
        y_true, y_pred, labels=[0,1,2],
        target_names=[LABEL_MAP[i] for i in [0,1,2]],
        output_dict=True, zero_division=0
    )

    metrics = {
        "macro_f1": float(macro_f1),
        "f1_negative": float(per_class_f1[0]),
        "f1_neutral": float(per_class_f1[1]),
        "f1_positive": float(per_class_f1[2]),
        "classification_report": report
    }

    # Save metrics JSON
    metrics_path = out_dir / f"{prefix}_metrics.json"
    with open(metrics_path, "w") as f:
        json.dump(metrics, f, indent=2)

    # Save confusion matrix plot
    cm = confusion_matrix(y_true, y_pred, labels=[0,1,2])
    disp = ConfusionMatrixDisplay(cm, display_labels=[LABEL_MAP[i] for i in [0,1,2]])
    disp.plot(values_format="d")
    plt.title(f"Confusion Matrix - {prefix}")
    fig_path = out_dir / f"{prefix}_confusion_matrix.png"
    plt.savefig(fig_path, dpi=200, bbox_inches="tight")
    plt.close()

    return metrics_path, fig_path
