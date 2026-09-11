import torch
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
from sklearn.metrics import classification_report, confusion_matrix
import matplotlib.pyplot as plt
import os

import config
from src.models.resnet import create_model

#1.Device
device = torch.device("cuda" if torch.cuda.is_available else "cpu")

print("Using device:",device)
print("Experiment:",config.EXPERIMENT_NAME)
print("Image Size:", config.IMAGE_SIZE)

#2.Test Dataset
transform = transforms.Compose([
    transforms.Resize((config.IMAGE_SIZE,config.IMAGE_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    ),
])


test_dataset = datasets.ImageFolder(
    root = config.TEST_DIR,
    transform = transform,
)

test_loader = DataLoader(
    test_dataset,
    batch_size = config.BATCH_SIZE,
    shuffle = False
)

print("Test samples:", len(test_dataset))
print("Classes:", test_dataset.classes)

#3.Create Model
model = create_model().to(device)

#4.Load Best Model
model_path = (
    f"checkpoints/lr_{config.EXPERIMENT_NAME}_best.pth"
)

model.load_state_dict(
    torch.load(model_path,map_location=device)
)

model.eval()

print("Loaded model:", model_path)

#5.Test
all_labels = []
all_predictions = []

with torch.no_grad():
    for images,labels in test_loader:
        images = images.to(device)
        labels = labels.to(device)

        outputs = model(images)
        _,predicted = torch.max(outputs,dim = 1)

        all_labels.extend(
            labels.cpu().numpy()
        )
        all_predictions.extend(
            predicted.cpu().numpy()
        )

#6.Accuracy
correct = sum(p == y for p,y in zip(all_predictions,all_labels))

total = len(all_labels)

test_accuracy = correct / total


print("\n=========================")
print("Final Test Result")
print("=========================")

print(
    f"Test Accuracy: {test_accuracy * 100:.2f}%"
)

# 7. Classification Report
report = classification_report(
    all_labels,
    all_predictions,
    target_names=test_dataset.classes,
    digits=4
)

print(report)

# 8.Confusion Matrix
cm = confusion_matrix(
    all_labels,
    all_predictions,
)

print("\nConfusion Matrix:\n")
print(cm)

# 9. Save Confusion Matrix
os.makedirs(
    "outputs/figures",
    exist_ok=True
)

plt.figure(figsize=(8, 6))

plt.imshow(cm)

for i in range(len(test_dataset.classes)):
    for j in range(len(test_dataset.classes)):
        plt.text(
            j,
            i,
            cm[i, j],
            ha="center",
            va="center"
        )

plt.xticks(
    range(len(test_dataset.classes)),
    test_dataset.classes,
    rotation=45
)

plt.yticks(
    range(len(test_dataset.classes)),
    test_dataset.classes
)

plt.xlabel("Predicted")
plt.ylabel("True")

plt.title(
    "Test Confusion Matrix - TL-09"
)

plt.tight_layout()

figure_path = (
    "outputs/figures/"
    "test_confusion_matrix_tl09.png"
)

plt.savefig(
    figure_path,
    dpi=300,
    bbox_inches="tight"
)

plt.close()

print(
    "\nConfusion matrix saved to:"
)

print(figure_path)