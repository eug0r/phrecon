import numpy as np
import json
from pathlib import Path
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    balanced_accuracy_score,
    roc_auc_score,
    confusion_matrix,
    classification_report
)


def evaluate_classifier(y_true, y_pred, y_prob=None):
    """
    Evaluate a binary classifier.

    Parameters
    ----------
    y_true : array-like
        Actual class labels (0 = GCC, 1 = Clang).

    y_pred : array-like
        Predicted class labels (0 = GCC, 1 = Clang).

    y_prob : array-like, optional
        Predicted probability of class 1 (Clang).
        Used to calculate ROC-AUC.

    Returns
    -------
    dict
        Dictionary containing the evaluation metrics.
    """

    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)

    # Confusion matrix with a fixed class order:
    # [[TN, FP],
    #  [FN, TP]]
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])

    tn, fp, fn, tp = cm.ravel()

    # Basic metrics
    accuracy = accuracy_score(y_true, y_pred)

    # Clang (class 1) is the positive class.
    precision = precision_score(
        y_true, y_pred, pos_label=1, zero_division=0
    )

    recall = recall_score(
        y_true, y_pred, pos_label=1, zero_division=0
    )

    f1 = f1_score(
        y_true, y_pred, pos_label=1, zero_division=0
    )

    # GCC (class 0) is treated as the negative class.
    specificity = tn / (tn + fp) if (tn + fp) > 0 else 0.0

    balanced_acc = balanced_accuracy_score(y_true, y_pred)

    # Additional class-averaged metrics
    macro_precision = precision_score(
        y_true, y_pred, average="macro", zero_division=0
    )

    macro_recall = recall_score(
        y_true, y_pred, average="macro", zero_division=0
    )

    macro_f1 = f1_score(
        y_true, y_pred, average="macro", zero_division=0
    )

    # ROC-AUC requires probabilities, not predicted class labels.
    auc = None
    if y_prob is not None:
        y_prob = np.asarray(y_prob)

        auc = roc_auc_score(y_true, y_prob)

    # Per-class report
    report = classification_report(
        y_true,
        y_pred,
        labels=[0, 1],
        target_names=["GCC", "Clang"],
        output_dict=True,
        zero_division=0
    )

    results = {
        "accuracy": float(accuracy),
        "precision_clang": float(precision),
        "recall_clang": float(recall),
        "f1_clang": float(f1),
        "specificity_gcc": float(specificity),
        "balanced_accuracy": float(balanced_acc),
        "macro_precision": float(macro_precision),
        "macro_recall": float(macro_recall),
        "macro_f1": float(macro_f1),
        "roc_auc": float(auc) if auc is not None else None,
        "confusion_matrix": cm.tolist(),
        "classification_report": report
    }

    return results


def print_evaluation_results(results):
    """Print a readable summary of classifier evaluation results."""

    print("\n========== Performance Evaluation ==========")

    print(f"Accuracy:           {results['accuracy']:.4f}")
    print(f"Precision (Clang):  {results['precision_clang']:.4f}")
    print(f"Recall (Clang):     {results['recall_clang']:.4f}")
    print(f"F1-score (Clang):   {results['f1_clang']:.4f}")
    print(f"Specificity (GCC):  {results['specificity_gcc']:.4f}")
    print(f"Balanced accuracy:  {results['balanced_accuracy']:.4f}")
    print(f"Macro F1-score:     {results['macro_f1']:.4f}")

    if results["roc_auc"] is not None:
        print(f"ROC-AUC:            {results['roc_auc']:.4f}")

    print("\nConfusion Matrix:")
    print("Rows = Actual, Columns = Predicted")
    print("             GCC    Clang")

    cm = results["confusion_matrix"]

    print(f"GCC       {cm[0][0]:6d} {cm[0][1]:8d}")
    print(f"Clang     {cm[1][0]:6d} {cm[1][1]:8d}")

    print("\nClassification Report:")

    for label in ["GCC", "Clang"]:
        metrics = results["classification_report"][label]

        print(
            f"{label:8s} "
            f"Precision: {metrics['precision']:.4f} | "
            f"Recall: {metrics['recall']:.4f} | "
            f"F1: {metrics['f1-score']:.4f} | "
            f"Support: {int(metrics['support'])}"
        )

    print("============================================")



# If model output has shape (number_of_samples, 2):
# Column 0 = GCC probability
# Column 1 = Clang probability


def evaluate_saved_predictions(prediction_file):

    prediction_file = Path(prediction_file)

    # Load saved labels and probabilities
    data = np.load(prediction_file)

    y_true = data["y_true"]
    y_probabilities = data["y_prob"]

    # Convert probabilities into predicted classes
    y_pred = np.argmax(y_probabilities, axis=1)

    # Probability of Clang (class 1)
    y_prob = y_probabilities[:, 1]

    # Calculate metrics
    results = evaluate_classifier(
        y_true=y_true,
        y_pred=y_pred,
        y_prob=y_prob
    )

    print_evaluation_results(results)

    # Save metrics as JSON
    output_file = prediction_file.with_name(
        prediction_file.stem + "_metrics.json"
    )

    with open(output_file, "w") as f:
        json.dump(results, f, indent=4)

    print(f"\nMetrics saved to: {output_file}")

    return results

if __name__ == "__main__":

    results_dir = Path(
        "/stuff/datasets/BinBench/processed_features/mlp_results"
    )

    print("\n========== NumPy MLP ==========")

    evaluate_saved_predictions(
        results_dir / "numpy_test_predictions.npz"
    )

    print("\n========== PyTorch MLP ==========")

    evaluate_saved_predictions(
        results_dir / "pytorch_test_predictions.npz"
    )