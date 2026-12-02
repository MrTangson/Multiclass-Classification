
from pathlib import Path
import numpy as np
import pandas as pd
from torchvision.datasets import MNIST

# ==========================================
# Block 1: Configuration
# ==========================================

SEED = 42
MAJORITY_COUNT = 5000
RATIOS = [1, 5, 10]

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR.parent / "data"
OUTPUT_DIR = BASE_DIR / "processed_data"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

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

y_train = train_dataset.targets.numpy()
y_test = test_dataset.targets.numpy()

print("Original Training Set:", len(y_train))
print("Original Testing Set:", len(y_test))

# ==========================================
# Block 3: Define Imbalance Patterns
# ==========================================

patterns = {
    "A": {
        "majority": [0, 1, 2, 3, 4],
        "minority": [5, 6, 7, 8, 9]
    },
    "B": {
        "majority": [0],
        "minority": [1, 2, 3, 4, 5, 6, 7, 8, 9]
    }
}

# ==========================================
# Block 4: Generate Fixed Class Indices
# ==========================================

rng = np.random.default_rng(SEED)

class_indices = {}

for digit in range(10):

    indices = np.where(y_train == digit)[0]

    # Randomly shuffle indices once
    shuffled_indices = rng.permutation(indices)

    # Keep the same 5000 samples for each class
    class_indices[digit] = shuffled_indices[:MAJORITY_COUNT]

# ==========================================
# Block 5: Generate Imbalanced Datasets
# ==========================================

summary = []

for pattern_name, pattern in patterns.items():

    for ratio in RATIOS:

        minority_count = MAJORITY_COUNT // ratio

        selected_indices = []

        for digit in range(10):

            if digit in pattern["majority"]:
                count = MAJORITY_COUNT
            else:
                count = minority_count

            selected_indices.extend(
                class_indices[digit][:count]
            )

        selected_indices = np.array(
            selected_indices, dtype=np.int64
        )

        # Shuffle the final training sample order
        shuffle_rng = np.random.default_rng(SEED)
        selected_indices = shuffle_rng.permutation(
            selected_indices
        )

        # Save indices (not duplicate images)
        filename = f"pattern_{pattern_name}_ratio_{ratio}to1.npz"

        np.savez_compressed(
            OUTPUT_DIR / filename,
            train_indices=selected_indices
        )

        selected_labels = y_train[selected_indices]

        counts = np.bincount(
            selected_labels, minlength=10
        )

        record = {
            "Pattern": pattern_name,
            "Ratio": f"{ratio}:1",
            "Total": len(selected_indices)
        }

        for digit in range(10):
            record[f"Digit_{digit}"] = int(counts[digit])

        summary.append(record)

        print(
            f"Pattern {pattern_name}, "
            f"Ratio {ratio}:1, "
            f"Total = {len(selected_indices)}"
        )

# ==========================================
# Block 6: Save Summary
# ==========================================

summary_df = pd.DataFrame(summary)

summary_df.to_csv(
    OUTPUT_DIR / "dataset_summary.csv",
    index=False,
    encoding="utf-8-sig"
)

print("\nDataset Summary:")
print(summary_df.to_string(index=False))

print("\nAll datasets prepared successfully!")
print("Output directory:", OUTPUT_DIR)
