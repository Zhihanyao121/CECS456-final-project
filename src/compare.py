
from pathlib import Path

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt


ROOT = Path(__file__).resolve().parent.parent
RESULT_DIR = ROOT / "results"

# Load CSV files
cnn_history = pd.read_csv(
    RESULT_DIR / "training_history.csv"
)
resnet_history = pd.read_csv(
    RESULT_DIR / "resnet18_history.csv"
)
cnn_results = pd.read_csv(
    RESULT_DIR / "robustness_results.csv"
)
resnet_results = pd.read_csv(
    RESULT_DIR / "resnet18_results.csv"
)


# Figure 1: Training and Validation Accuracy
plt.figure(figsize=(9, 5))

plt.plot(
    cnn_history["epoch"],
    cnn_history["train_accuracy"] * 100,
    marker="o",
    label="Custom CNN - Train"
)

plt.plot(
    cnn_history["epoch"],
    cnn_history["val_accuracy"] * 100,
    marker="o",
    linestyle="--",
    label="Custom CNN - Validation"
)

plt.plot(
    resnet_history["epoch"],
    resnet_history["train_accuracy"] * 100,
    marker="s",
    label="ResNet18 - Train"
)

plt.plot(
    resnet_history["epoch"],
    resnet_history["val_accuracy"] * 100,
    marker="s",
    linestyle="--",
    label="ResNet18 - Validation"
)

plt.xlabel("Epoch")
plt.ylabel("Accuracy (%)")
plt.title("Training and Validation Accuracy")
plt.xticks(cnn_history["epoch"])
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()

plt.savefig(
    RESULT_DIR / "training_comparison.png",
    dpi=300
)
plt.close()


# Figure 2: Robustness Comparison
conditions = [
    "Original",
    "Gaussian Blur",
    "JPEG Compression"
]

cnn_accuracy = []
resnet_accuracy = []

for condition in conditions:
    cnn_accuracy.append(
        cnn_results.loc[
            cnn_results["condition"] == condition,
            "accuracy"
        ].iloc[0] * 100
    )

    resnet_accuracy.append(
        resnet_results.loc[
            resnet_results["condition"] == condition,
            "accuracy"
        ].iloc[0] * 100
    )

x = np.arange(len(conditions))
width = 0.35

plt.figure(figsize=(9, 5))

plt.bar(
    x - width / 2,
    cnn_accuracy,
    width,
    label="Custom CNN"
)

plt.bar(
    x + width / 2,
    resnet_accuracy,
    width,
    label="ResNet18"
)

plt.xticks(x, conditions)
plt.ylabel("Accuracy (%)")
plt.title("Model Robustness Comparison")
plt.ylim(0, 105)
plt.legend()

for i in range(len(conditions)):
    plt.text(
        x[i] - width / 2,
        cnn_accuracy[i] + 1,
        f"{cnn_accuracy[i]:.2f}%",
        ha="center",
        fontsize=9
    )

    plt.text(
        x[i] + width / 2,
        resnet_accuracy[i] + 1,
        f"{resnet_accuracy[i]:.2f}%",
        ha="center",
        fontsize=9
    )

plt.tight_layout()
plt.savefig(
    RESULT_DIR / "robustness_comparison.png",
    dpi=300
)
plt.close()


print("Comparison charts saved:")
print("results/training_comparison.png")
print("results/robustness_comparison.png")
