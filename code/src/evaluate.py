import argparse
import json
from pathlib import Path

import joblib
import pandas as pd
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import train_test_split

from utils import FIGURE_DIR, PROCESSED_DIR, ensure_dir

RANDOM_STATE = 42


def evaluate(
    data_path: Path = PROCESSED_DIR / "processed_comments.csv",
    model_path: Path | None = None,
    output_dir: Path = PROCESSED_DIR,
) -> dict:
    if model_path is None:
        raise ValueError("model_path is required")

    data = pd.read_csv(data_path)
    if "text" not in data.columns or "sentiment_label" not in data.columns:
        raise ValueError("Processed data must contain 'text' and 'sentiment_label' columns")

    _, X_test, _, y_test = train_test_split(
        data["text"].astype(str),
        data["sentiment_label"].astype(int),
        test_size=0.2,
        random_state=RANDOM_STATE,
        stratify=data["sentiment_label"].astype(int),
    )

    pipeline = joblib.load(model_path)

    y_pred = pipeline.predict(X_test)
    proba = pipeline.predict_proba(X_test)[:, 1]

    try:
        auc = roc_auc_score(y_test, proba)
    except ValueError:
        auc = None

    metrics = {
        "accuracy": float(accuracy_score(y_test, y_pred)),
        "f1_macro": float(f1_score(y_test, y_pred, average="macro")),
        "auc": float(auc) if auc is not None else None,
        "class_report": classification_report(y_test, y_pred, output_dict=True),
    }

    ensure_dir(output_dir)
    metrics_file = output_dir / "evaluation_metrics.json"
    with metrics_file.open("w", encoding="utf-8") as f:
        json.dump(metrics, f, ensure_ascii=False, indent=2)

    pred_path = output_dir / "evaluation_predictions.csv"
    pd.DataFrame(
        {
            "text": X_test,
            "true_label": y_test,
            "pred_label": y_pred,
            "positive_prob": proba,
        }
    ).to_csv(pred_path, index=False, encoding="utf-8")

    cm = confusion_matrix(y_test, y_pred)
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=[0, 1])
    disp.plot(cmap="Blues")
    ensure_dir(FIGURE_DIR)
    disp.figure_.savefig(FIGURE_DIR / "confusion_matrix_eval.png", bbox_inches="tight")

    if auc is not None:
        fpr, tpr, _ = roc_curve(y_test, proba)
        disp_fig = disp.figure_  # reuse current figure to keep footprint small
        disp_fig.clf()
        ax = disp_fig.add_subplot(111)
        ax.plot(fpr, tpr, label="ROC")
        ax.plot([0, 1], [0, 1], linestyle="--", color="gray")
        ax.set_xlabel("False Positive Rate")
        ax.set_ylabel("True Positive Rate")
        ax.set_title("ROC Curve")
        ax.legend()
        disp_fig.savefig(FIGURE_DIR / "roc_curve_eval.png", bbox_inches="tight")
        disp_fig.clf()

    return metrics


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate a trained sentiment model")
    parser.add_argument(
        "--data-path",
        type=Path,
        default=PROCESSED_DIR / "processed_comments.csv",
        help="Processed CSV path",
    )
    parser.add_argument(
        "--model-path",
        type=Path,
        required=True,
        help="Path to trained model .pkl",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=PROCESSED_DIR,
        help="Directory to write evaluation outputs",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    results = evaluate(args.data_path, args.model_path, args.output_dir)
    print(json.dumps(results, ensure_ascii=False, indent=2))
