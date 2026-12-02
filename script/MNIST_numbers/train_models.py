
from pathlib import Path
import time
import warnings

import numpy as np
import pandas as pd

from torchvision.datasets import MNIST
from sklearn.linear_model import LogisticRegression
from sklearn.multiclass import (
    OneVsRestClassifier,
    OneVsOneClassifier
)
from sklearn.exceptions import ConvergenceWarning
from sklearn.metrics import accuracy_score

# ==========================================
# Block 1: Configuration
# ==========================================

SEED = 42
MAX_ITER = 2000

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR.parent / "data"
PROCESSED_DIR = BASE_DIR / "processed_data"
RESULT_DIR = BASE_DIR / "results"

RESULT_DIR.mkdir(parents=True, exist_ok=True)

# ==========================================
# Block 2: Load MNIST
# ==========================================

train_dataset = MNIST(
    root=str(DATA_DIR),
    train=True,
    download=False
)

test_dataset = MNIST(
    root=str(DATA_DIR),
    train=False,
    download=False
)

# Flatten: (N, 28, 28) -> (N, 784)
# Normalize: [0, 255] -> [0, 1]

X_train_all = (
    train_dataset.data.numpy()
    .reshape(-1, 784)
    .astype(np.float64) / 255.0
)

y_train_all = train_dataset.targets.numpy()

X_test = (
    test_dataset.data.numpy()
    .reshape(-1, 784)
    .astype(np.float64) / 255.0
)

y_test = test_dataset.targets.numpy()

print("Training pool:", X_train_all.shape)
print("Test set:", X_test.shape)

# ==========================================
# Block 3: Define Models
# ==========================================

def create_models():

    def binary_lr():
        return LogisticRegression(
            penalty=None,
            solver="lbfgs",
            max_iter=MAX_ITER,
            random_state=SEED
        )

    return {
        "OvR": OneVsRestClassifier(
            binary_lr()
        ),

        "OvO": OneVsOneClassifier(
            binary_lr()
        ),

        "Softmax": LogisticRegression(
            penalty=None,
            solver="lbfgs",
            max_iter=MAX_ITER,
            random_state=SEED
        )
    }

# ==========================================
# Block 4: Training Experiments
# ==========================================

experiments = [
    ("A", 1),
    ("A", 5),
    ("A", 10),
    ("B", 5),
    ("B", 10)
]

records = []

for pattern, ratio in experiments:

    filename = (
        f"pattern_{pattern}_ratio_{ratio}to1.npz"
    )

    indices = np.load(
        PROCESSED_DIR / filename
    )["train_indices"]

    X_train = X_train_all[indices]
    y_train = y_train_all[indices]

    print("\n" + "=" * 55)
    print(f"Pattern {pattern} | Ratio {ratio}:1")
    print(f"Training samples: {len(y_train)}")
    print("=" * 55)

    models = create_models()

    for model_name, model in models.items():

        print(f"\nTraining {model_name}...")

        start_time = time.perf_counter()

        # Capture convergence warnings
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter(
                "always", ConvergenceWarning
            )

            model.fit(X_train, y_train)

        train_time = time.perf_counter() - start_time

        convergence_warnings = [
            str(w.message)
            for w in caught
            if issubclass(
                w.category, ConvergenceWarning
            )
        ]

        # Prediction
        y_pred = model.predict(X_test)

        accuracy = accuracy_score(y_test, y_pred)

        # Save predictions
        output_name = (
            f"{pattern}_{ratio}to1_{model_name}.npz"
        )

        np.savez_compressed(
            RESULT_DIR / output_name,
            y_true=y_test,
            y_pred=y_pred
        )

        records.append({
            "Pattern": pattern,
            "Ratio": f"{ratio}:1",
            "Model": model_name,
            "Train_Samples": len(y_train),
            "Accuracy": accuracy,
            "Training_Time_sec": train_time,
            "Convergence_Warnings": len(
                convergence_warnings
            )
        })

        print(f"Accuracy: {accuracy:.4f}")
        print(f"Training time: {train_time:.2f} sec")
        print(
            "Convergence warnings:",
            len(convergence_warnings)
        )

# ==========================================
# Block 5: Save Summary
# ==========================================

results_df = pd.DataFrame(records)

results_df.to_csv(
    RESULT_DIR / "training_summary.csv",
    index=False,
    encoding="utf-8-sig"
)

print("\nAll experiments completed!")
print(results_df.to_string(index=False))
print("\nResults saved to:", RESULT_DIR)
