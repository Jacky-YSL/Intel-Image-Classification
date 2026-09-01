import os
import torch
import matplotlib.pyplot as plt

from src.models.resnet import create_model
from src.datasets.dataset import create_dataloader


# =========================
# 1. 基本设置
# =========================

device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

print(f"Using {device} device")


# =========================
# 2. 创建 DataLoader
# =========================

train_loader, val_loader = create_dataloader()

class_names = val_loader.dataset.dataset.classes


# =========================
# 3. 创建并加载模型
# =========================

model = create_model().to(device)

model.load_state_dict(
    torch.load(
        "checkpoints/lr_0.0005_best.pth",
        map_location=device
    )
)

model.eval()


# =========================
# 4. 找出预测错误的图片
# =========================

errors = []

with torch.no_grad():

    for images, labels in val_loader:

        images = images.to(device)
        labels = labels.to(device)

        outputs = model(images)

        _, predictions = torch.max(outputs, dim=1)

        for i in range(len(labels)):

            if predictions[i] != labels[i]:

                errors.append({
                    "image": images[i].cpu(),
                    "true": labels[i].item(),
                    "pred": predictions[i].item()
                })


print(f"Total errors: {len(errors)}")


# =========================
# 5. 统计错误类型
# =========================

error_counts = {}

for error in errors:

    true_class = class_names[error["true"]]
    pred_class = class_names[error["pred"]]

    key = f"{true_class} -> {pred_class}"

    if key not in error_counts:
        error_counts[key] = 0

    error_counts[key] += 1


print("\nError types:")

for key, count in sorted(
    error_counts.items(),
    key=lambda x: x[1],
    reverse=True
):

    print(f"{key}: {count}")


# =========================
# 6. 创建错误样本保存目录
# =========================

os.makedirs(
    "outputs/error_analysis",
    exist_ok=True
)


# =========================
# 7. 可视化错误最多的几类
# =========================

top_errors = sorted(
    error_counts.items(),
    key=lambda x: x[1],
    reverse=True
)[:5]


for error_type, count in top_errors:

    true_class, pred_class = error_type.split(" -> ")

    selected_errors = [
        error
        for error in errors
        if class_names[error["true"]] == true_class
        and class_names[error["pred"]] == pred_class
    ]

    selected_errors = selected_errors[:9]

    fig, axes = plt.subplots(
        3,
        3,
        figsize=(10, 10)
    )

    axes = axes.flatten()

    for i, error in enumerate(selected_errors):

        image = error["image"]

        # CHW -> HWC
        image = image.permute(1, 2, 0)

        axes[i].imshow(image)

        axes[i].set_title(
            f"True: {true_class}\nPred: {pred_class}"
        )

        axes[i].axis("off")

    # 如果不足9张，把剩余位置关闭
    for i in range(len(selected_errors), 9):
        axes[i].axis("off")

    plt.suptitle(
        f"{true_class} -> {pred_class} ({count} errors)"
    )

    plt.tight_layout()

    filename = (
        f"{true_class}_to_{pred_class}.png"
    )

    plt.savefig(
        f"outputs/error_analysis/{filename}",
        dpi=200,
        bbox_inches="tight"
    )

    plt.close()


print("\nError analysis completed.")