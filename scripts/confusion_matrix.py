import numpy as np
import matplotlib.pyplot as plt
import torch
import config

from src.models.resnet import create_model
from src.datasets.dataset import create_dataloader

from sklearn.metrics import confusion_matrix
from sklearn.metrics import classification_report


# =========================
# 1. Device
# =========================

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

print("Using device:", device)
print("Experiment:", config.EXPERIMENT_NAME)
print("Image Size:", config.IMAGE_SIZE)


# =========================
# 2. Load model
# =========================

model = create_model().to(device)

model_path = (
    f"checkpoints/lr_{config.EXPERIMENT_NAME}_best.pth"
)

model.load_state_dict(
    torch.load(
        model_path,
        map_location=device
    )
)

model.eval()

print("Loaded model:", config.EXPERIMENT_NAME)


# =========================
# 3. Load validation data
# =========================

train_loader, val_loader = create_dataloader()

all_labels = []
all_predictions = []


# =========================
# 4. Prediction
# =========================

with torch.no_grad():

    for images, labels in val_loader:

        images = images.to(device)
        labels = labels.to(device)

        outputs = model(images)

        _, predicted = torch.max(
            outputs,
            dim=1
        )

        all_labels.extend(
            labels.cpu().numpy()
        )

        all_predictions.extend(
            predicted.cpu().numpy()
        )


# =========================
# 5. Confusion Matrix
# =========================

cm = confusion_matrix(
    all_labels,
    all_predictions
)

class_names = val_loader.dataset.dataset.classes


# =========================
# 6. Plot Confusion Matrix
# =========================

plt.figure(figsize=(8, 6))

plt.imshow(cm)

for i in range(len(class_names)):

    for j in range(len(class_names)):

        plt.text(
            j,
            i,
            cm[i, j],
            ha="center",
            va="center"
        )

plt.xticks(
    range(len(class_names)),
    class_names,
    rotation=45
)

plt.yticks(
    range(len(class_names)),
    class_names
)

plt.xlabel("Predicted")
plt.ylabel("True")

plt.title(
    f"Confusion Matrix - {config.EXPERIMENT_NAME}"
)

plt.tight_layout()


# =========================
# 7. Save Figure
# =========================

figure_path = (
    f"outputs/figures/"
    f"confusion_matrix_{config.EXPERIMENT_NAME}.png"
)

plt.savefig(
    figure_path,
    dpi=300,
    bbox_inches="tight"
)

plt.close()


# =========================
# 8. Classification Report
# =========================

print("\nClassification Report:\n")

print(
    classification_report(
        all_labels,
        all_predictions,
        target_names=class_names,
        digits=4
    )
)


# =========================
# 9. Print Confusion Matrix
# =========================

print("\nConfusion Matrix:\n")

print(cm)

print("\nConfusion matrix saved to:")
print(figure_path)