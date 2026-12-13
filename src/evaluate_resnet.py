
import csv
import io
from pathlib import Path

import torch
import torch.nn as nn
from PIL import Image, ImageFilter
from torchvision import datasets, models, transforms
from torch.utils.data import DataLoader
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
    ConfusionMatrixDisplay
)
import matplotlib.pyplot as plt


ROOT = Path(__file__).resolve().parent.parent
TEST_DIR = ROOT / "archive" / "test"
MODEL_PATH = ROOT / "models" / "resnet18.pth"
RESULT_DIR = ROOT / "results"

RESULT_DIR.mkdir(exist_ok=True)

BATCH_SIZE = 32

device = torch.device(
    "mps" if torch.backends.mps.is_available() else "cpu"
)


# Recreate the model architecture
model = models.resnet18(weights=None)
model.fc = nn.Linear(model.fc.in_features, 2)

model.load_state_dict(
    torch.load(
        MODEL_PATH,
        map_location=device,
        weights_only=True
    )
)

model = model.to(device)
model.eval()


class JPEGCompression:
    def __init__(self, quality=30):
        self.quality = quality

    def __call__(self, image):
        buffer = io.BytesIO()
        image.save(buffer, format="JPEG", quality=self.quality)
        buffer.seek(0)

        with Image.open(buffer) as compressed:
            return compressed.convert("RGB")


normalize = transforms.Compose([
    transforms.Resize((128, 128)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])


conditions = {
    "Original": normalize,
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


results = []

for condition, transform in conditions.items():
    dataset = datasets.ImageFolder(
        TEST_DIR,
        transform=transform
    )

    loader = DataLoader(
        dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=0
    )

    all_labels = []
    all_predictions = []
    all_probabilities = []

    with torch.no_grad():
        for images, labels in loader:
            images = images.to(device)

            outputs = model(images)
            probabilities = torch.softmax(outputs, dim=1)
            predictions = probabilities.argmax(dim=1)

            all_labels.extend(labels.numpy())
            all_predictions.extend(predictions.cpu().numpy())
            all_probabilities.extend(
                probabilities[:, 1].cpu().numpy()
            )

    accuracy = accuracy_score(
        all_labels, all_predictions
    )
    precision = precision_score(
        all_labels, all_predictions
    )
    recall = recall_score(
        all_labels, all_predictions
    )
    f1 = f1_score(
        all_labels, all_predictions
    )
    auc = roc_auc_score(
        all_labels, all_probabilities
    )

    results.append({
        "condition": condition,
        "accuracy": accuracy,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "roc_auc": auc
    })

    print(
        f"{condition} | "
        f"Accuracy: {accuracy:.4f} | "
        f"F1: {f1:.4f} | "
        f"ROC-AUC: {auc:.4f}",
        flush=True
    )

    # Save confusion matrix for clean test images
    if condition == "Original":
        cm = confusion_matrix(
            all_labels, all_predictions
        )

        display = ConfusionMatrixDisplay(
            confusion_matrix=cm,
            display_labels=dataset.classes
        )
        display.plot(cmap="Blues", values_format="d")
        plt.title("ResNet18 - Confusion Matrix")
        plt.savefig(
            RESULT_DIR / "resnet18_confusion_matrix.png",
            dpi=300,
            bbox_inches="tight"
        )
        plt.close()


# Save metrics
with open(
    RESULT_DIR / "resnet18_results.csv",
    "w",
    newline=""
) as file:
    writer = csv.DictWriter(
        file,
        fieldnames=results[0].keys()
    )
    writer.writeheader()
    writer.writerows(results)

print("\nSaved to results/resnet18_results.csv")
