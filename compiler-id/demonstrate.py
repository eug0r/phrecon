import numpy as np
import pandas as pd
from pathlib import Path


# ============================================================
# Configuration
# ============================================================

DATASET_PATH = Path(
    "/stuff/datasets/BinBench/processed_features/compiler_features_full.csv"
)

MODEL_PATH = Path(
    "/stuff/datasets/BinBench/processed_features/mlp_results/numpy_mlp_model.npz"
)


# Metadata columns to display when available
DISPLAY_COLUMNS = [
    "datapoint_id",
    "compiler",
    "package",
    "name",
    "origin_file",
    "opt_level",
]


# Feature names to look for when displaying a short feature summary
SUMMARY_KEYWORDS = [
    "instruction",
    "basic_block",
    "code_bytes",
    "total_bytes",
]


# ============================================================
# Model loading
# ============================================================

def load_model(model_path):

    data = np.load(model_path)

    # Load trained parameters
    parameters = []

    i = 0
    while f"W{i}" in data:
        weights = data[f"W{i}"]
        biases = data[f"b{i}"]

        parameters.append((weights, biases))
        i += 1

    feature_names = data["feature_names"].astype(str)
    means = data["training_means"]
    stds = data["training_stds"]

    return parameters, feature_names, means, stds


# ============================================================
# Prediction
# ============================================================

def predict(parameters, means, stds, x):

    # Apply the exact standardization used during training
    x = (x - means) / stds

    # Forward propagation
    activation = x

    for i, (weights, biases) in enumerate(parameters):

        activation = activation @ weights + biases

        # ReLU for hidden layers
        if i < len(parameters) - 1:
            activation = np.maximum(0, activation)

    # Softmax output
    logits = activation - np.max(activation)
    exp_values = np.exp(logits)

    probabilities = exp_values / np.sum(exp_values)

    predicted_class = int(np.argmax(probabilities))

    return predicted_class, probabilities


# ============================================================
# Datapoint display
# ============================================================

def display_datapoint(row, feature_names):

    print("\n" + "=" * 55)
    print("DATAPOINT INFORMATION")
    print("=" * 55)

    # Display available metadata
    for column in DISPLAY_COLUMNS:

        if column in row.index:
            print(f"{column:20}: {row[column]}")

    # Display a small numerical feature summary
    print("\nFeature summary:")

    displayed = 0

    for feature in feature_names:

        if any(keyword in feature.lower() for keyword in SUMMARY_KEYWORDS):

            print(f"{feature:30}: {row[feature]}")
            displayed += 1

            if displayed >= 8:
                break

    if displayed == 0:
        print("No matching summary features found.")

    print("=" * 55)


# ============================================================
# Main CLI
# ============================================================

def main():

    print("Loading dataset...")

    df = pd.read_csv(DATASET_PATH)

    print("Loading trained NumPy MLP...")

    parameters, feature_names, means, stds = load_model(MODEL_PATH)

    # Verify that all required model features exist in the CSV
    missing_features = [
        feature for feature in feature_names
        if feature not in df.columns
    ]

    if missing_features:
        raise ValueError(
            f"Dataset is missing model features: {missing_features}"
        )

    print("\nModel loaded successfully.")
    print("Datapoints available:", len(df))
    print("Model input features:", len(feature_names))

    print("\nCompiler Provenance Classifier")
    print("Enter a datapoint row index to classify.")
    print("Enter 'q' to quit.")

    while True:

        user_input = input("\nDatapoint index: ").strip()

        if user_input.lower() == "q":
            print("Exiting.")
            break

        try:
            index = int(user_input)

            if index < 0 or index >= len(df):
                print(f"Invalid index. Choose between 0 and {len(df) - 1}.")
                continue

        except ValueError:
            print("Please enter a valid integer index.")
            continue

        # Retrieve datapoint
        row = df.iloc[index]

        # Display datapoint information
        print(f"\nSelected CSV row index: {index}")
        display_datapoint(row, feature_names)

        # Extract model input features
        x = row[feature_names].to_numpy(dtype=np.float64)

        if not np.all(np.isfinite(x)):
            print("Error: datapoint contains invalid numerical features.")
            continue

        # Run inference
        predicted_class, probabilities = predict(
            parameters,
            means,
            stds,
            x,
        )

        # Convert class index to compiler family
        predicted_label = "Clang" if predicted_class == 1 else "GCC"

        # Display results
        print("\n" + "=" * 55)
        print("CLASSIFICATION RESULT")
        print("=" * 55)

        print(f"Predicted compiler family: {predicted_label}")

        print("\nClass probabilities:")
        print(f"GCC:   {probabilities[0] * 100:.2f}%")
        print(f"Clang: {probabilities[1] * 100:.2f}%")

        # Display ground truth for demonstration purposes
        if "compiler" in row.index:

            actual_compiler = str(row["compiler"])
            actual_family = (
                "Clang" if actual_compiler.lower().startswith("clang")
                else "GCC"
            )

            print(f"\nActual compiler: {actual_compiler}")
            print(f"Actual family:   {actual_family}")

            if predicted_label == actual_family:
                print("Result: CORRECT")
            else:
                print("Result: INCORRECT")

        print("=" * 55)


if __name__ == "__main__":
    main()