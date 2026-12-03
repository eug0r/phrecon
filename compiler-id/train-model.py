#!/usr/bin/env python3
"""
Train two equivalent feed-forward MLP classifiers for BinBench compiler provenance.

Implementations:
  1. PyTorch MLP with autograd.
  2. NumPy MLP with handwritten forward/backpropagation.

Both use:
  - The same group-aware train/validation/test split.
  - The same numerical input features and training-only standardization.
  - The same He/Xavier initialization.
  - The same hidden-layer architecture.
  - Explicit Softmax probabilities and categorical cross-entropy.
  - Mini-batch stochastic gradient descent (SGD).

Expected CSV:
  /stuff/datasets/BinBench/processed_features/compiler_features_full.csv

If that file does not exist, the script falls back to compiler_features_1000.csv.
"""

from __future__ import annotations

import copy
import json
from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.model_selection import GroupShuffleSplit


# ============================================================
# 1. CONFIGURATION
# ============================================================

DATA_DIR = Path("/stuff/datasets/BinBench/processed_features")
FULL_DATA_FILE = DATA_DIR / "compiler_features_full.csv"
SMALL_DATA_FILE = DATA_DIR / "compiler_features_1000.csv"

OUTPUT_DIR = DATA_DIR / "mlp_results"

# Architecture
NUM_HIDDEN_LAYERS = 2
HIDDEN_DIM = 64
NUM_CLASSES = 2

# Training
LEARNING_RATE = 0.01
BATCH_SIZE = 256
EPOCHS = 100
EARLY_STOPPING_PATIENCE = 12
RANDOM_SEED = 42

# Split proportions. Group-aware splitting prevents variants of the
# same (package, origin_file, function_name) from crossing partitions.
TEST_SIZE = 0.15
VALIDATION_SIZE_OF_REMAINDER = 0.17647058823529413  # ~15% overall

# Run either or both implementations.
RUN_NUMPY_MODEL = True
RUN_PYTORCH_MODEL = True

# Numerical stability for explicit probability-based cross-entropy.
EPSILON = 1e-12

# Metadata and target columns must never be model inputs.
NON_FEATURE_COLUMNS = {
    "datapoint_id",
    "compiler",
    "compiler_family",  # Target, not an input feature.
    "opt_level",
    "package",
    "origin_file",
    "function_name",
}

GROUP_COLUMNS = ["package", "origin_file", "function_name"]


# ============================================================
# 2. DATA LOADING AND GROUP-AWARE SPLITTING
# ============================================================

def locate_dataset() -> Path:
    """Prefer the full dataset; fall back to the 1,000-row development set."""
    if FULL_DATA_FILE.exists():
         return FULL_DATA_FILE
    if SMALL_DATA_FILE.exists():
        return SMALL_DATA_FILE
    raise FileNotFoundError(
        "Could not find either dataset:\n"
        f"  {FULL_DATA_FILE}\n"
        f"  {SMALL_DATA_FILE}"
    )


def load_dataset(path: Path):
    df = pd.read_csv(path)

    required = set(GROUP_COLUMNS + ["compiler_family"])
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"CSV is missing required columns: {sorted(missing)}")

    # Labels: GCC=0, Clang=1.
    y = df["compiler_family"].to_numpy(dtype=np.int64)
    if not set(np.unique(y)).issubset({0, 1}):
        raise ValueError(f"Unexpected target labels: {np.unique(y)}")

    # Only numeric feature columns are selected. The target and all metadata
    # are explicitly excluded, preventing target leakage.
    numeric_columns = df.select_dtypes(include=[np.number]).columns.tolist()
    feature_columns = [
        col for col in numeric_columns
        if col not in NON_FEATURE_COLUMNS
    ]

    if not feature_columns:
        raise ValueError("No numerical feature columns found.")

    X = df[feature_columns].to_numpy(dtype=np.float64)

    if not np.isfinite(X).all():
        raise ValueError("Input features contain NaN or infinite values.")

    # Same grouping key used during dataset analysis.
    groups = (
        df[GROUP_COLUMNS]
        .fillna("<MISSING>")
        .astype(str)
        .agg("||".join, axis=1)
        .to_numpy()
    )

    return df, X, y, groups, feature_columns


def make_group_splits(groups):
    """Create approximately 70/15/15 splits without group leakage."""
    indices = np.arange(len(groups))

    first_split = GroupShuffleSplit(
        n_splits=1,
        test_size=TEST_SIZE,
        random_state=RANDOM_SEED,
    )
    train_val_rel, test_idx = next(
        first_split.split(indices, groups=groups)
    )

    remaining_groups = groups[train_val_rel]
    second_split = GroupShuffleSplit(
        n_splits=1,
        test_size=VALIDATION_SIZE_OF_REMAINDER,
        random_state=RANDOM_SEED + 1,
    )
    train_rel, val_rel = next(
        second_split.split(train_val_rel, groups=remaining_groups)
    )

    train_idx = train_val_rel[train_rel]
    val_idx = train_val_rel[val_rel]

    # Explicitly verify that no group appears in more than one partition.
    train_groups = set(groups[train_idx])
    val_groups = set(groups[val_idx])
    test_groups = set(groups[test_idx])

    if train_groups & val_groups:
        raise RuntimeError("Group leakage between train and validation.")
    if train_groups & test_groups:
        raise RuntimeError("Group leakage between train and test.")
    if val_groups & test_groups:
        raise RuntimeError("Group leakage between validation and test.")

    return train_idx, val_idx, test_idx


def print_split_summary(y, train_idx, val_idx, test_idx):
    print("\n--- Dataset split ---")
    for name, idx in [
        ("Train", train_idx),
        ("Validation", val_idx),
        ("Test", test_idx),
    ]:
        labels, counts = np.unique(y[idx], return_counts=True)
        distribution = {
            int(label): int(count)
            for label, count in zip(labels, counts)
        }
        print(
            f"{name:12}: {len(idx):7} rows | "
            f"GCC={distribution.get(0, 0):7} "
            f"Clang={distribution.get(1, 0):7}"
        )


# ============================================================
# 3. SHARED PREPROCESSING
# ============================================================

def prepare_features(X, train_idx, val_idx, test_idx, feature_columns):
    """
    Fit standardization using training data only.

    Constant features are removed using training-set variance only.
    The same resulting matrices are supplied to both model implementations.
    """
    X_train_raw = X[train_idx]
    means = X_train_raw.mean(axis=0)
    stds = X_train_raw.std(axis=0)

    # Remove features that are constant in the training set.
    active_mask = stds > 1e-12
    if not np.any(active_mask):
        raise ValueError("All input features are constant.")

    active_columns = [
        name for name, keep in zip(feature_columns, active_mask) if keep
    ]

    means = means[active_mask]
    stds = stds[active_mask]

    X = X[:, active_mask]
    X = (X - means) / stds

    if not np.isfinite(X).all():
        raise ValueError("Standardized features contain NaN or infinity.")

    print("\n--- Feature preprocessing ---")
    print("Original numerical features:", len(feature_columns))
    print("Features retained:", len(active_columns))
    print("Constant features removed:", len(feature_columns) - len(active_columns))

    return (
        X[train_idx],
        X[val_idx],
        X[test_idx],
        active_columns,
        means,
        stds,
    )


# ============================================================
# 4. SHARED INITIALIZATION
# ============================================================

def initialize_parameters(
    input_dim,
    hidden_dim=HIDDEN_DIM,
    num_hidden_layers=NUM_HIDDEN_LAYERS,
    seed=RANDOM_SEED,
):
    """
    He-normal initialization for ReLU hidden layers.
    Xavier-normal initialization for the final linear output layer.
    All biases are initialized to zero.

    Returns a list of (weight, bias) pairs. Weights use shape
    (input_dimension, output_dimension), convenient for NumPy matrix products.
    """
    rng = np.random.default_rng(seed)

    dimensions = (
        [input_dim]
        + [hidden_dim] * num_hidden_layers
        + [NUM_CLASSES]
    )

    parameters = []

    for layer_index, (fan_in, fan_out) in enumerate(
        zip(dimensions[:-1], dimensions[1:])
    ):
        if layer_index < num_hidden_layers:
            # He/Kaiming normal for layers followed by ReLU.
            weight_std = np.sqrt(2.0 / fan_in)
        else:
            # Xavier/Glorot normal for the output layer.
            weight_std = np.sqrt(2.0 / (fan_in + fan_out))

        weights = rng.normal(
            loc=0.0,
            scale=weight_std,
            size=(fan_in, fan_out),
        )
        biases = np.zeros(fan_out, dtype=np.float64)
        parameters.append((weights, biases))

    return parameters


# ============================================================
# 5. COMMON METRICS
# ============================================================

def softmax(logits):
    """Numerically stable row-wise Softmax."""
    shifted = logits - np.max(logits, axis=1, keepdims=True)
    exp_values = np.exp(shifted)
    return exp_values / np.sum(exp_values, axis=1, keepdims=True)


def categorical_cross_entropy(probabilities, y):
    """Explicit categorical cross-entropy over Softmax probabilities."""
    selected = probabilities[np.arange(len(y)), y]
    return float(-np.mean(np.log(np.maximum(selected, EPSILON))))


def classification_metrics(probabilities, y):
    predictions = np.argmax(probabilities, axis=1)
    accuracy = float(np.mean(predictions == y))

    confusion = np.zeros((NUM_CLASSES, NUM_CLASSES), dtype=np.int64)
    for actual, predicted in zip(y, predictions):
        confusion[int(actual), int(predicted)] += 1

    return {
        "accuracy": accuracy,
        "confusion_matrix": confusion.tolist(),
        "loss": categorical_cross_entropy(probabilities, y),
    }


def print_metrics(name, metrics):
    print(f"\n--- {name} test results ---")
    print(f"Test loss:     {metrics['loss']:.6f}")
    print(f"Test accuracy: {metrics['accuracy']:.4%}")
    print("Confusion matrix (rows=actual, columns=predicted):")
    print(np.asarray(metrics["confusion_matrix"]))


# ============================================================
# 6. NUMPY MLP: HANDWRITTEN FORWARD AND BACKPROPAGATION
# ============================================================

class NumPyMLP:
    def __init__(self, parameters):
        self.parameters = [
            (weights.copy(), biases.copy())
            for weights, biases in parameters
        ]

    def forward(self, X):
        activations = [X]
        pre_activations = []

        current = X

        # Hidden affine transformations followed by ReLU.
        for weights, biases in self.parameters[:-1]:
            z = current @ weights + biases
            current = np.maximum(0.0, z)

            pre_activations.append(z)
            activations.append(current)

        # Output affine transformation; Softmax is applied separately.
        output_weights, output_biases = self.parameters[-1]
        logits = current @ output_weights + output_biases
        probabilities = softmax(logits)

        return probabilities, activations, pre_activations

    def predict_proba(self, X):
        probabilities, _, _ = self.forward(X)
        return probabilities

    def train_batch(self, X, y, learning_rate):
        probabilities, activations, pre_activations = self.forward(X)
        batch_size = len(y)

        # dL/d(logits) for Softmax + categorical cross-entropy.
        one_hot = np.zeros_like(probabilities)
        one_hot[np.arange(batch_size), y] = 1.0
        delta = (probabilities - one_hot) / batch_size

        gradients = [None] * len(self.parameters)

        # Backpropagate from output layer to first hidden layer.
        for layer_index in reversed(range(len(self.parameters))):
            weights, biases = self.parameters[layer_index]

            grad_weights = activations[layer_index].T @ delta
            grad_biases = np.sum(delta, axis=0)

            gradients[layer_index] = (grad_weights, grad_biases)

            if layer_index > 0:
                delta = delta @ weights.T
                delta *= (pre_activations[layer_index - 1] > 0.0)

        # Plain mini-batch SGD update.
        for layer_index, (grad_w, grad_b) in enumerate(gradients):
            weights, biases = self.parameters[layer_index]
            self.parameters[layer_index] = (
                weights - learning_rate * grad_w,
                biases - learning_rate * grad_b,
            )

        return categorical_cross_entropy(probabilities, y)

    def copy_parameters(self):
        return [
            (weights.copy(), biases.copy())
            for weights, biases in self.parameters
        ]

    def restore_parameters(self, parameters):
        self.parameters = [
            (weights.copy(), biases.copy())
            for weights, biases in parameters
        ]


def train_numpy_model(X_train, y_train, X_val, y_val):
    print("\n========== NumPy MLP ==========")

    initial_parameters = initialize_parameters(X_train.shape[1])
    model = NumPyMLP(initial_parameters)

    rng = np.random.default_rng(RANDOM_SEED + 1)

    best_val_loss = float("inf")
    best_parameters = model.copy_parameters()
    epochs_without_improvement = 0
    history = []

    for epoch in range(1, EPOCHS + 1):
        permutation = rng.permutation(len(X_train))

        for start in range(0, len(X_train), BATCH_SIZE):
            batch_indices = permutation[start:start + BATCH_SIZE]
            model.train_batch(
                X_train[batch_indices],
                y_train[batch_indices],
                LEARNING_RATE,
            )

        train_probabilities = model.predict_proba(X_train)
        val_probabilities = model.predict_proba(X_val)

        train_loss = categorical_cross_entropy(
            train_probabilities, y_train
        )
        val_loss = categorical_cross_entropy(
            val_probabilities, y_val
        )
        val_accuracy = float(
            np.mean(np.argmax(val_probabilities, axis=1) == y_val)
        )

        history.append({
            "epoch": epoch,
            "train_loss": train_loss,
            "validation_loss": val_loss,
            "validation_accuracy": val_accuracy,
        })

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_parameters = model.copy_parameters()
            epochs_without_improvement = 0
        else:
            epochs_without_improvement += 1

        if epoch == 1 or epoch % 5 == 0:
            print(
                f"Epoch {epoch:3}/{EPOCHS} | "
                f"train_loss={train_loss:.5f} | "
                f"val_loss={val_loss:.5f} | "
                f"val_acc={val_accuracy:.4%}"
            )

        if epochs_without_improvement >= EARLY_STOPPING_PATIENCE:
            print(f"Early stopping at epoch {epoch}.")
            break

    model.restore_parameters(best_parameters)
    return model, history


# ============================================================
# 7. PYTORCH MLP: AUTOGRAD IMPLEMENTATION
# ============================================================

def train_pytorch_model(X_train, y_train, X_val, y_val):
    import torch
    from torch import nn

    print("\n========== PyTorch MLP ==========")

    torch.manual_seed(RANDOM_SEED)
    torch.set_num_threads(max(1, min(4, torch.get_num_threads())))

    class TorchMLP(nn.Module):
        def __init__(self, input_dim, hidden_dim, num_hidden_layers):
            super().__init__()

            layers = []
            current_dim = input_dim

            for _ in range(num_hidden_layers):
                layers.append(nn.Linear(current_dim, hidden_dim))
                layers.append(nn.ReLU())
                current_dim = hidden_dim

            layers.append(nn.Linear(current_dim, NUM_CLASSES))
            self.network = nn.Sequential(*layers)

        def forward(self, x):
            return self.network(x)  # Returns class scores (logits).

    model = TorchMLP(
        input_dim=X_train.shape[1],
        hidden_dim=HIDDEN_DIM,
        num_hidden_layers=NUM_HIDDEN_LAYERS,
    ).double()

    # Copy exactly the same initial weights used by the NumPy model.
    initial_parameters = initialize_parameters(X_train.shape[1])

    linear_layers = [
        layer for layer in model.modules()
        if isinstance(layer, nn.Linear)
    ]

    with torch.no_grad():
        for layer, (weights, biases) in zip(
            linear_layers, initial_parameters
        ):
            layer.weight.copy_(
                torch.from_numpy(weights.T.copy())
            )
            layer.bias.copy_(
                torch.from_numpy(biases.copy())
            )

    optimizer = torch.optim.SGD(
        model.parameters(),
        lr=LEARNING_RATE,
    )

    X_train_t = torch.as_tensor(X_train, dtype=torch.float64)
    y_train_t = torch.as_tensor(y_train, dtype=torch.long)
    X_val_t = torch.as_tensor(X_val, dtype=torch.float64)
    y_val_t = torch.as_tensor(y_val, dtype=torch.long)

    rng = np.random.default_rng(RANDOM_SEED + 1)

    best_val_loss = float("inf")
    best_state = copy.deepcopy(model.state_dict())
    epochs_without_improvement = 0
    history = []

    for epoch in range(1, EPOCHS + 1):
        model.train()
        permutation = rng.permutation(len(X_train_t))

        for start in range(0, len(X_train_t), BATCH_SIZE):
            batch_indices = permutation[start:start + BATCH_SIZE]
            batch_x = X_train_t[batch_indices]
            batch_y = y_train_t[batch_indices]

            optimizer.zero_grad()

            logits = model(batch_x)
            probabilities = torch.softmax(logits, dim=1)

            one_hot = torch.nn.functional.one_hot(
                batch_y,
                num_classes=NUM_CLASSES,
            ).to(dtype=torch.float64)

            # Explicit Softmax probabilities + categorical cross-entropy.
            loss = -torch.log(
                torch.clamp(probabilities, min=EPSILON)
            )
            loss = torch.sum(one_hot * loss, dim=1).mean()

            loss.backward()
            optimizer.step()

        model.eval()
        with torch.no_grad():
            train_probabilities = torch.softmax(
                model(X_train_t), dim=1
            ).cpu().numpy()

            val_probabilities = torch.softmax(
                model(X_val_t), dim=1
            ).cpu().numpy()

        train_loss = categorical_cross_entropy(
            train_probabilities, y_train
        )
        val_loss = categorical_cross_entropy(
            val_probabilities, y_val
        )
        val_accuracy = float(
            np.mean(np.argmax(val_probabilities, axis=1) == y_val)
        )

        history.append({
            "epoch": epoch,
            "train_loss": train_loss,
            "validation_loss": val_loss,
            "validation_accuracy": val_accuracy,
        })

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_state = copy.deepcopy(model.state_dict())
            epochs_without_improvement = 0
        else:
            epochs_without_improvement += 1

        if epoch == 1 or epoch % 5 == 0:
            print(
                f"Epoch {epoch:3}/{EPOCHS} | "
                f"train_loss={train_loss:.5f} | "
                f"val_loss={val_loss:.5f} | "
                f"val_acc={val_accuracy:.4%}"
            )

        if epochs_without_improvement >= EARLY_STOPPING_PATIENCE:
            print(f"Early stopping at epoch {epoch}.")
            break

    model.load_state_dict(best_state)
    model.eval()

    return model, history, torch


# ============================================================
# 8. SAVE MODELS AND RESULTS
# ============================================================

def save_numpy_model(model, feature_names, means, stds, history, metrics):
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    arrays = {}
    for i, (weights, biases) in enumerate(model.parameters):
        arrays[f"W{i}"] = weights
        arrays[f"b{i}"] = biases

    arrays["feature_names"] = np.asarray(feature_names, dtype=str)
    arrays["training_means"] = means
    arrays["training_stds"] = stds

    np.savez(OUTPUT_DIR / "numpy_mlp_model.npz", **arrays)

    with open(OUTPUT_DIR / "numpy_mlp_results.json", "w") as f:
        json.dump({
            "config": model_config(),
            "metrics": metrics,
            "history": history,
        }, f, indent=2)


def save_torch_model(
    model, torch, feature_names, means, stds, history, metrics
):
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    torch.save(
        {
            "state_dict": model.state_dict(),
            "input_dim": len(feature_names),
            "hidden_dim": HIDDEN_DIM,
            "num_hidden_layers": NUM_HIDDEN_LAYERS,
            "num_classes": NUM_CLASSES,
            "feature_names": feature_names,
            "training_means": means,
            "training_stds": stds,
        },
        OUTPUT_DIR / "pytorch_mlp_model.pt",
    )

    with open(OUTPUT_DIR / "pytorch_mlp_results.json", "w") as f:
        json.dump({
            "config": model_config(),
            "metrics": metrics,
            "history": history,
        }, f, indent=2)


def model_config():
    return {
        "num_hidden_layers": NUM_HIDDEN_LAYERS,
        "hidden_dim": HIDDEN_DIM,
        "num_classes": NUM_CLASSES,
        "learning_rate": LEARNING_RATE,
        "batch_size": BATCH_SIZE,
        "epochs": EPOCHS,
        "early_stopping_patience": EARLY_STOPPING_PATIENCE,
        "optimizer": "SGD",
        "hidden_activation": "ReLU",
        "hidden_initialization": "He/Kaiming normal",
        "output_initialization": "Xavier/Glorot normal",
        "output_activation": "Softmax",
        "loss": "categorical cross-entropy on explicit probabilities",
        "random_seed": RANDOM_SEED,
    }


# ============================================================
# 9. MAIN
# ============================================================

def main():
    dataset_path = locate_dataset()
    print("Dataset:", dataset_path)

    df, X, y, groups, feature_columns = load_dataset(dataset_path)

    print("Rows loaded:", len(df))
    print("Numerical input features before constant removal:", X.shape[1])
    print("Target encoding: GCC=0, Clang=1")
    print("Unique function groups:", len(np.unique(groups)))

    train_idx, val_idx, test_idx = make_group_splits(groups)
    print_split_summary(y, train_idx, val_idx, test_idx)

    (
        X_train,
        X_val,
        X_test,
        active_features,
        means,
        stds,
    ) = prepare_features(
        X, train_idx, val_idx, test_idx, feature_columns
    )

    y_train = y[train_idx]
    y_val = y[val_idx]
    y_test = y[test_idx]

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    # Save split membership for reproducibility and later inspection.
    split_rows = []
    for split_name, indices in [
        ("train", train_idx),
        ("validation", val_idx),
        ("test", test_idx),
    ]:
        for idx in indices:
            split_rows.append({
                "datapoint_id": df.iloc[idx]["datapoint_id"],
                "split": split_name,
                "group": groups[idx],
            })

    pd.DataFrame(split_rows).to_csv(
        OUTPUT_DIR / "data_splits.csv",
        index=False,
    )

    if RUN_NUMPY_MODEL:
        numpy_model, numpy_history = train_numpy_model(
            X_train, y_train, X_val, y_val
        )
        numpy_probabilities = numpy_model.predict_proba(X_test)

        np.savez_compressed(
            OUTPUT_DIR / "numpy_test_predictions.npz",
            y_true=y_test,
            y_prob=numpy_probabilities,
        )

        numpy_metrics = classification_metrics(
            numpy_probabilities, y_test
        )
        print_metrics("NumPy", numpy_metrics)

        save_numpy_model(
            numpy_model,
            active_features,
            means,
            stds,
            numpy_history,
            numpy_metrics,
        )

    if RUN_PYTORCH_MODEL:
        torch_model, torch_history, torch = train_pytorch_model(
            X_train, y_train, X_val, y_val
        )

        X_test_t = torch.as_tensor(X_test, dtype=torch.float64)

        torch_model.eval()
        with torch.no_grad():
            torch_probabilities = torch.softmax(
                torch_model(X_test_t), dim=1
            ).cpu().numpy()

        np.savez_compressed(
            OUTPUT_DIR / "pytorch_test_predictions.npz",
            y_true=y_test,
            y_prob=torch_probabilities,
        )
        
        torch_metrics = classification_metrics(
            torch_probabilities, y_test
        )
        print_metrics("PyTorch", torch_metrics)

        save_torch_model(
            torch_model,
            torch,
            active_features,
            means,
            stds,
            torch_history,
            torch_metrics,
        )

    print("\nSaved model artifacts and split information to:")
    print(OUTPUT_DIR)


if __name__ == "__main__":
    main()