import numpy as np
import matplotlib.pyplot as plt
import torch
from src.models.resnet import create_model
from src.datasets.dataset import create_dataloader
from sklearn.metrics import confusion_matrix
from sklearn.metrics import classification_report

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = create_model().to(device)
model.load_state_dict(torch.load("checkpoints/lr_tl_resnet18_lr1e-4_best.pth",map_location=device))
model.eval()

print("Loaded model: TL-03")
print("Best Validation Accuracy: 93.09%")

all_labels = []
all_predictions = []
train_loader,val_loader = create_dataloader()
with torch.no_grad():
    for images,labels in val_loader:
        images = images.to(device)
        labels = labels.to(device)
        outputs = model(images)
        _,predicted = torch.max(outputs,dim = 1)
        all_labels.extend(labels.cpu().numpy())
        all_predictions.extend(predicted.cpu().numpy())
        
cm = confusion_matrix(all_labels,all_predictions)
class_names = val_loader.dataset.dataset.classes

plt.imshow(cm)

for i in range(len(class_names)):
    for j in range(len(class_names)):
        plt.text(
            j,
            i,
            cm[i,j],
            ha = "center",
            va = "center"
        )

plt.xticks(range(len(class_names)),class_names,rotation=45)
plt.yticks(range(len(class_names)),class_names)
plt.xlabel("Predicted")
plt.ylabel("True")
plt.title("Confusion Matrix")
plt.savefig(
    "outputs/figures/confusion_matrix_tl03.png",
    dpi = 300,
    bbox_inches = "tight"
)
plt.close()

# =========================
# 7. Classification Report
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
# 8. Print Confusion Matrix
# =========================

print("\nConfusion Matrix:\n")

print(cm)