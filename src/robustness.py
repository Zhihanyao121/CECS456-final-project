
import csv
import io
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageFilter
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
from torchvision import datasets, transforms
from torch.utils.data import DataLoader

from model import SimpleCNN


ROOT = Path(__file__).resolve().parent.parent
TEST_DIR = ROOT / "archive" / "test"
RESULT_DIR = ROOT / "results"
MODEL_PATH = ROOT / "models" / "simple_cnn.pth"

BATCH_SIZE = 64

device = torch.device(
    "mps" if torch.backends.mps.is_available() else "cpu"
)

normalize = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize((0.5,) * 3, (0.5,) * 3)
])


class JPEGCompression:
    def __init__(self, quality=30):
        self.quality = quality

    def __call__(self, image):
        buffer = io.BytesIO()
        image.save(buffer, format="JPEG", quality=self.quality)
        buffer.seek(0)

        with Image.open(buffer) as compressed:
            return compressed.convert("RGB")


conditions = {
    "Original": transforms.Compose([
        normalize
    ]),
    "Gaussian Blur": transforms.Compose([
        transforms.Lambda(
            lambda image: image.filter(
                ImageFilter.GaussianBlur(radius=1.5)
            )
        ),
        normalize
    ]),
    "JPEG Compression": transforms.Compose([
        JPEGCompression(quality=30),
        normalize
    ])
}

model = SimpleCNN().to(device)
model.load_state_dict(
    torch.load(MODEL_PATH, map_location=device, weights_only=True)
)
model.eval()

results = []

for condition, transform in conditions.items():
    dataset = datasets.ImageFolder(TEST_DIR, transform=transform)
    loader = DataLoader(
        dataset,
        batch_size=BATCH_SIZE,
        shuffle=False
    )

    labels_all = []
    predictions_all = []
    probabilities_all = []

    with torch.no_grad():
        for images, labels in loader:
            images = images.to(device)

            outputs = model(images)
            probabilities = torch.softmax(outputs, dim=1)
            predictions = probabilities.argmax(dim=1)

            labels_all.extend(labels.numpy())
            predictions_all.extend(predictions.cpu().numpy())
            probabilities_all.extend(
                probabilities[:, 1].cpu().numpy()
            )

    accuracy = accuracy_score(labels_all, predictions_all)
    f1 = f1_score(labels_all, predictions_all)
    auc = roc_auc_score(labels_all, probabilities_all)

    results.append({
        "condition": condition,
        "accuracy": accuracy,
        "f1": f1,
        "roc_auc": auc
    })

    print(
        f"{condition} | Accuracy: {accuracy:.4f} | "
        f"F1: {f1:.4f} | ROC-AUC: {auc:.4f}",
        flush=True
    )

RESULT_DIR.mkdir(exist_ok=True)

with open(
    RESULT_DIR / "robustness_results.csv",
    "w",
    newline=""
) as file:
    writer = csv.DictWriter(
        file,
        fieldnames=["condition", "accuracy", "f1", "roc_auc"]
    )
    writer.writeheader()
    writer.writerows(results)

print("\nResults saved to results/robustness_results.csv")
