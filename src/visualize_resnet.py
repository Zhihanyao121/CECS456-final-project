
from pathlib import Path

import matplotlib.pyplot as plt
import torch
import torch.nn as nn
from torchvision import datasets, models, transforms
from torch.utils.data import DataLoader


ROOT = Path(__file__).resolve().parent.parent
TEST_DIR = ROOT / "archive" / "test"
MODEL_PATH = ROOT / "models" / "resnet18.pth"
RESULT_DIR = ROOT / "results"

RESULT_DIR.mkdir(exist_ok=True)

DEVICE = torch.device(
    "mps" if torch.backends.mps.is_available() else "cpu"
)

CLASS_NAMES = ["FAKE", "REAL"]

# Same preprocessing used during ResNet18 training
transform = transforms.Compose([
    transforms.Resize((128, 128)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])

test_dataset = datasets.ImageFolder(
    TEST_DIR,
    transform=transform
)

test_loader = DataLoader(
    test_dataset,
    batch_size=32,
    shuffle=False
)

# Load trained ResNet18
model = models.resnet18(weights=None)
model.fc = nn.Linear(model.fc.in_features, 2)

model.load_state_dict(
    torch.load(
        MODEL_PATH,
        map_location=DEVICE,
        weights_only=True
    )
)

model = model.to(DEVICE)
model.eval()

# Collect 2 examples from each category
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
                key = (
                    "correct_fake"
                    if true_label == 0
                    else "correct_real"
                )
            else:
                key = (
                    "incorrect_fake"
                    if true_label == 0
                    else "incorrect_real"
                )

            if len(examples[key]) < 2:
                examples[key].append((
                    images[i].cpu(),
                    true_label,
                    prediction,
                    confidences[i].item()
                ))

        if all(len(group) >= 2 for group in examples.values()):
            break

# Arrange examples
correct_examples = (
    examples["correct_fake"] +
    examples["correct_real"]
)

incorrect_examples = (
    examples["incorrect_fake"] +
    examples["incorrect_real"]
)

# Plot images
fig, axes = plt.subplots(2, 4, figsize=(14, 7))

groups = [
    (correct_examples, "Correct"),
    (incorrect_examples, "Incorrect")
]

mean = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
std = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)

for row, (group, title) in enumerate(groups):
    for col, (image, true_label, prediction, confidence) in enumerate(group):
        # Undo ImageNet normalization
        image = (image * std + mean).clamp(0, 1)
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

output_path = RESULT_DIR / "resnet18_prediction_examples.png"
plt.savefig(output_path, dpi=300, bbox_inches="tight")
plt.close()

print("Correct examples:", len(correct_examples))
print("Incorrect examples:", len(incorrect_examples))
print("Saved to:", output_path)
