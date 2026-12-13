
from pathlib import Path

import matplotlib.pyplot as plt
import torch

from dataset import test_loader
from model import SimpleCNN


# Paths
ROOT = Path(__file__).resolve().parent.parent
MODEL_PATH = ROOT / "models" / "simple_cnn.pth"
RESULT_DIR = ROOT / "results"

RESULT_DIR.mkdir(exist_ok=True)

# Settings
DEVICE = torch.device(
    "mps" if torch.backends.mps.is_available() else "cpu"
)

CLASS_NAMES = ["FAKE", "REAL"]
NUM_EXAMPLES = 4

# Load trained model
model = SimpleCNN().to(DEVICE)
model.load_state_dict(
    torch.load(
        MODEL_PATH,
        map_location=DEVICE,
        weights_only=True
    )
)
model.eval()
examples = {
    "correct_fake": [],
    "correct_real": [],
    "incorrect_fake": [],
    "incorrect_real": []
}

with torch.no_grad():
    for images, labels in test_loader:
        outputs = model(images.to(DEVICE))
        probabilities = torch.softmax(outputs, dim=1)

        confidences, predictions = probabilities.max(dim=1)

        predictions = predictions.cpu()
        confidences = confidences.cpu()

        for i in range(len(labels)):
            true_label = labels[i].item()
            prediction = predictions[i].item()

            if prediction == true_label:
                key = "correct_fake" if true_label == 0 else "correct_real"
            else:
                key = "incorrect_fake" if true_label == 0 else "incorrect_real"

            if len(examples[key]) < 2:
                examples[key].append((
                    images[i].cpu(),
                    true_label,
                    prediction,
                    confidences[i].item()
                ))

        if all(len(group) >= 2 for group in examples.values()):
            break

correct_examples = (
    examples["correct_fake"] +
    examples["correct_real"]
)

incorrect_examples = (
    examples["incorrect_fake"] +
    examples["incorrect_real"]
)

# Collect examples from test set
with torch.no_grad():
    for images, labels in test_loader:
        outputs = model(images.to(DEVICE))
        probabilities = torch.softmax(outputs, dim=1)

        confidences, predictions = probabilities.max(dim=1)

        predictions = predictions.cpu()
        confidences = confidences.cpu()

        for i in range(len(labels)):
            example = (
                images[i].cpu(),
                labels[i].item(),
                predictions[i].item(),
                confidences[i].item()
            )

            if predictions[i] == labels[i]:
                if len(correct_examples) < NUM_EXAMPLES:
                    correct_examples.append(example)
            else:
                if len(incorrect_examples) < NUM_EXAMPLES:
                    incorrect_examples.append(example)

        if (
            len(correct_examples) >= NUM_EXAMPLES
            and len(incorrect_examples) >= NUM_EXAMPLES
        ):
            break


# Display examples
fig, axes = plt.subplots(2, 4, figsize=(14, 7))

groups = [
    (correct_examples, "Correct"),
    (incorrect_examples, "Incorrect")
]

for row, (examples, title) in enumerate(groups):
    for col, (image, true_label, prediction, confidence) in enumerate(examples):
        # Undo normalization
        image = image * 0.5 + 0.5
        image = image.permute(1, 2, 0).numpy()

        axes[row, col].imshow(image)
        axes[row, col].set_title(
            f"{title}\n"
            f"True: {CLASS_NAMES[true_label]}\n"
            f"Pred: {CLASS_NAMES[prediction]}\n"
            f"Confidence: {confidence:.2%}",
            fontsize=10
        )
        axes[row, col].axis("off")

plt.tight_layout()

OUTPUT_PATH = RESULT_DIR / "prediction_examples.png"
plt.savefig(OUTPUT_PATH, dpi=300, bbox_inches="tight")
plt.close()

print("Correct examples:", len(correct_examples))
print("Incorrect examples:", len(incorrect_examples))
print("Saved to:", OUTPUT_PATH)
