"""Analyze saved FashionMNIST predictions and write CSV tables and PNG figures."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import ConfusionMatrixDisplay, confusion_matrix, f1_score


RESULTS = Path(__file__).resolve().parent / "results_fashion"
OUTPUT = RESULTS / "analysis"
CLASS_IDS = np.arange(10)
CLASS_NAMES = ["T-shirt/top", "Trouser", "Pullover", "Dress", "Coat",
               "Sandal", "Shirt", "Sneaker", "Bag", "Ankle boot"]
MAJORITY = {"A": [0, 1, 2, 3, 4], "B": [0]}
MODELS = ("OvR", "OvO", "Softmax")
EXPERIMENTS = (("A", 1), ("A", 5), ("A", 10), ("B", 5), ("B", 10))


def save_comparison(summary):
    metrics = [
        ("Accuracy", "Accuracy"),
        ("Macro_F1", "Macro F1"),
        ("Balanced_Accuracy", "Balanced accuracy"),
        ("Minority_Recall", "Mean minority recall"),
        ("Majority_Recall", "Mean majority recall"),
        ("Training_Time_sec", "Training time (s)"),
    ]
    fig, axes = plt.subplots(2, 3, figsize=(15, 8), constrained_layout=True)
    conditions = [f"{pattern} {ratio}:1" for pattern, ratio in EXPERIMENTS]
    positions = np.arange(len(conditions))
    for ax, (column, label) in zip(axes.flat, metrics):
        for index, model in enumerate(MODELS):
            values = (
                summary.loc[summary["Model"] == model]
                .set_index("Condition")[column]
                .reindex(conditions)
            )
            ax.bar(positions + (index - 1) * 0.25, values, width=0.25, label=model)
        ax.set_title(label)
        ax.set_xticks(positions)
        ax.set_xticklabels(conditions)
        ax.grid(axis="y", alpha=0.25)
        if column != "Training_Time_sec":
            ax.set_ylim(0, 1)
    axes[0, 0].legend()
    fig.savefig(OUTPUT / "model_comparison.png", dpi=180)
    plt.close(fig)


def main():
    training = pd.read_csv(RESULTS / "training_summary.csv").set_index(
        ["Pattern", "Ratio", "Model"], verify_integrity=True
    )
    summary_rows, class_rows, matrices = [], [], {}
    for pattern, ratio in EXPERIMENTS:
        majority = np.isin(CLASS_IDS, MAJORITY[pattern])
        for model in MODELS:
            name = f"{pattern}_{ratio}to1_{model}"
            with np.load(RESULTS / f"{name}.npz") as predictions:
                y_true = predictions["y_true"]
                y_pred = predictions["y_pred"]

            if (
                y_true.ndim != 1
                or y_true.shape != y_pred.shape
                or not np.isin(y_true, CLASS_IDS).all()
                or not np.isin(y_pred, CLASS_IDS).all()
            ):
                raise ValueError(f"{name}: expected matching vectors of class labels.")

            counts = confusion_matrix(y_true, y_pred, labels=CLASS_IDS)
            support = counts.sum(axis=1)
            if (support == 0).any():
                raise ValueError(f"{name}: each class must appear in the test labels.")
            normalized = counts / support[:, None]
            recall = normalized.diagonal()
            matrices[name] = (counts, normalized)
            key = {"Pattern": pattern, "Ratio": f"{ratio}:1", "Model": model}
            training_row = training.loc[(pattern, key["Ratio"], model)]
            summary_rows.append({
                **key,
                "Condition": f"{pattern} {ratio}:1",
                "Train_Samples": training_row["Train_Samples"],
                "Accuracy": counts.trace() / support.sum(),
                "Macro_F1": f1_score(
                    y_true, y_pred, labels=CLASS_IDS, average="macro", zero_division=0
                ),
                "Balanced_Accuracy": recall.mean(),
                "Minority_Recall": recall[~majority].mean() if ratio > 1 else np.nan,
                "Majority_Recall": recall[majority].mean() if ratio > 1 else np.nan,
                "Training_Time_sec": training_row["Training_Time_sec"],
                "Convergence_Warnings": training_row["Convergence_Warnings"],
            })
            for class_id in CLASS_IDS:
                group = "Majority" if majority[class_id] else "Minority"
                class_rows.append({
                    **key,
                    "Class_ID": class_id,
                    "Class_Name": CLASS_NAMES[class_id],
                    "Training_Group": group if ratio > 1 else "Balanced",
                    "Test_Support": support[class_id],
                    "Recall": recall[class_id],
                })

    matrix_dir = OUTPUT / "confusion_matrices"
    matrix_dir.mkdir(parents=True, exist_ok=True)
    summary = pd.DataFrame(summary_rows)
    summary.to_csv(OUTPUT / "analysis_summary.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(class_rows).to_csv(
        OUTPUT / "per_class_recall.csv", index=False, encoding="utf-8-sig"
    )
    for name, (counts, normalized) in matrices.items():
        pd.DataFrame(counts, index=CLASS_NAMES, columns=CLASS_NAMES).to_csv(
            matrix_dir / f"{name}.csv", index_label="True / Predicted"
        )
        fig, ax = plt.subplots(figsize=(11, 9), constrained_layout=True)
        ConfusionMatrixDisplay(normalized, display_labels=CLASS_NAMES).plot(
            ax=ax, cmap="Blues", values_format=".1%", xticks_rotation=45,
            im_kw={"vmin": 0, "vmax": 1},
        )
        ax.set_title(f"{name} (rows normalized by true class)")
        fig.savefig(matrix_dir / f"{name}.png", dpi=160)
        plt.close(fig)
    save_comparison(summary)
    print(summary.drop(columns="Condition").to_string(index=False, na_rep="N/A"))
    print(f"\nAnalysis saved to: {OUTPUT}")


if __name__ == "__main__":
    main()
