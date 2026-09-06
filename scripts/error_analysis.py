import os
import csv
import torch
import config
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
print(f"Experiment: {config.EXPERIMENT_NAME}")
print(f"Image Size: {config.IMAGE_SIZE}")


# =========================
# 2. 创建 DataLoader
# =========================

train_loader, val_loader = create_dataloader()

class_names = val_loader.dataset.dataset.classes


# =========================
# 3. 创建并加载模型
# =========================

model = create_model().to(device)

model_path = (
    f"checkpoints/"
    f"lr_{config.EXPERIMENT_NAME}_best.pth"
)

model.load_state_dict(
    torch.load(
        model_path,
        map_location=device
    )
)

model.eval()

print(f"Loaded model: {config.EXPERIMENT_NAME}")
print(f"Checkpoint: {model_path}")


# =========================
# 4. 获取验证集原始图片路径
# =========================

val_subset = val_loader.dataset
original_dataset = val_subset.dataset
val_indices = val_subset.indices

image_paths = [
    original_dataset.samples[index][0]
    for index in val_indices
]


# =========================
# 5. 找出预测错误的图片
# =========================

errors = []

current_index = 0

with torch.no_grad():

    for images, labels in val_loader:

        images = images.to(device)
        labels = labels.to(device)

        outputs = model(images)

        # Softmax 概率
        probabilities = torch.softmax(
            outputs,
            dim=1
        )

        # Top-2 概率
        top2_probs, top2_indices = torch.topk(
            probabilities,
            k=2,
            dim=1
        )

        # Top-1 预测
        _, predictions = torch.max(
            outputs,
            dim=1
        )

        for i in range(len(labels)):

            dataset_index = current_index + i

            true_label = labels[i].item()
            pred_label = predictions[i].item()

            # 只保存错误样本
            if pred_label != true_label:

                pred_confidence = (
                    probabilities[i][pred_label].item()
                )

                true_confidence = (
                    probabilities[i][true_label].item()
                )

                top1_label = top2_indices[i][0].item()
                top1_prob = top2_probs[i][0].item()

                top2_label = top2_indices[i][1].item()
                top2_prob = top2_probs[i][1].item()

                errors.append({

                    "image": images[i].cpu(),

                    "true": true_label,

                    "pred": pred_label,

                    "pred_confidence":
                        pred_confidence,

                    "true_confidence":
                        true_confidence,

                    "top1_class":
                        top1_label,

                    "top1_confidence":
                        top1_prob,

                    "top2_class":
                        top2_label,

                    "top2_confidence":
                        top2_prob,

                    "path":
                        image_paths[dataset_index]
                })

        current_index += len(labels)


print(f"Total errors: {len(errors)}")


# =========================
# 6. 统计错误类型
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
# 7. 置信度统计函数
# =========================

def analyze_confidence(
    errors,
    class_names,
    true_class,
    pred_class
):

    selected_errors = [

        error

        for error in errors

        if class_names[error["true"]] == true_class

        and class_names[error["pred"]] == pred_class
    ]

    if len(selected_errors) == 0:

        print(
            f"\nNo errors found: "
            f"{true_class} -> {pred_class}"
        )

        return

    pred_confidences = [
        error["pred_confidence"]
        for error in selected_errors
    ]

    true_confidences = [
        error["true_confidence"]
        for error in selected_errors
    ]

    print(
        f"\n===== {true_class} -> {pred_class} ====="
    )

    print(
        f"Number of errors: "
        f"{len(selected_errors)}"
    )

    print(
        f"Average predicted confidence: "
        f"{sum(pred_confidences) / len(pred_confidences):.4f}"
    )

    print(
        f"Average true-class confidence: "
        f"{sum(true_confidences) / len(true_confidences):.4f}"
    )

    print(
        f"Max predicted confidence: "
        f"{max(pred_confidences):.4f}"
    )

    print(
        f"Min predicted confidence: "
        f"{min(pred_confidences):.4f}"
    )


# =========================
# 8. 分析 Glacier -> Mountain
# =========================

analyze_confidence(
    errors,
    class_names,
    "glacier",
    "mountain"
)


# =========================
# 9. 分析 Mountain -> Glacier
# =========================

analyze_confidence(
    errors,
    class_names,
    "mountain",
    "glacier"
)


# =========================
# 10. 创建输出目录
# =========================

output_dir = (
    f"outputs/error_analysis/"
    f"{config.EXPERIMENT_NAME}"
)

os.makedirs(
    output_dir,
    exist_ok=True
)


# =========================
# 11. 保存所有错误样本 CSV
# =========================

csv_path = (
    f"{output_dir}/error_samples_confidence.csv"
)

with open(
    csv_path,
    "w",
    newline="",
    encoding="utf-8-sig"
) as f:

    writer = csv.writer(f)

    writer.writerow([
        "true_class",
        "predicted_class",
        "predicted_confidence",
        "true_class_confidence",
        "top1_class",
        "top1_confidence",
        "top2_class",
        "top2_confidence",
        "image_path"
    ])

    for error in errors:

        writer.writerow([

            class_names[error["true"]],

            class_names[error["pred"]],

            f"{error['pred_confidence']:.6f}",

            f"{error['true_confidence']:.6f}",

            class_names[error["top1_class"]],

            f"{error['top1_confidence']:.6f}",

            class_names[error["top2_class"]],

            f"{error['top2_confidence']:.6f}",

            error["path"]
        ])


# =========================
# 12. 反归一化函数
# =========================

def denormalize(image):

    mean = torch.tensor(
        [0.485, 0.456, 0.406]
    ).view(3, 1, 1)

    std = torch.tensor(
        [0.229, 0.224, 0.225]
    ).view(3, 1, 1)

    image = image * std + mean

    image = torch.clamp(
        image,
        0,
        1
    )

    return image


# =========================
# 13. 普通 Top-5 错误可视化
# =========================

top_errors = sorted(
    error_counts.items(),
    key=lambda x: x[1],
    reverse=True
)[:5]


for error_type, count in top_errors:

    true_class, pred_class = error_type.split(
        " -> "
    )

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

        image = denormalize(
            error["image"]
        )

        image = image.permute(
            1,
            2,
            0
        )

        axes[i].imshow(image)

        axes[i].set_title(
            f"True: {true_class}\n"
            f"Pred: {pred_class}\n"
            f"Conf: "
            f"{error['pred_confidence']:.2f}"
        )

        axes[i].axis("off")

    for i in range(
        len(selected_errors),
        9
    ):

        axes[i].axis("off")

    plt.suptitle(
        f"{true_class} -> {pred_class} "
        f"({count} errors)"
    )

    plt.tight_layout()

    filename = (
        f"{true_class}_to_{pred_class}.png"
    )

    plt.savefig(
        f"{output_dir}/{filename}",
        dpi=200,
        bbox_inches="tight"
    )

    plt.close()


# =========================
# 14. 提取 Glacier -> Mountain
# =========================

glacier_mountain_errors = [

    error

    for error in errors

    if class_names[error["true"]] == "glacier"

    and class_names[error["pred"]] == "mountain"
]


print(
    "\nGlacier -> Mountain samples:",
    len(glacier_mountain_errors)
)


# =========================
# 15. 高置信度错误
# =========================

high_confidence_errors = sorted(
    glacier_mountain_errors,
    key=lambda x: x["pred_confidence"],
    reverse=True
)[:9]


# =========================
# 16. 低置信度错误
# =========================

low_confidence_errors = sorted(
    glacier_mountain_errors,
    key=lambda x: x["pred_confidence"]
)[:9]


# =========================
# 17. 可视化函数
# =========================

def visualize_confidence_errors(
    selected_errors,
    filename,
    title
):

    fig, axes = plt.subplots(
        3,
        3,
        figsize=(10, 10)
    )

    axes = axes.flatten()

    for i, error in enumerate(selected_errors):

        image = denormalize(
            error["image"]
        )

        image = image.permute(
            1,
            2,
            0
        )

        axes[i].imshow(image)

        axes[i].set_title(
            f"Pred: Mountain "
            f"{error['pred_confidence']:.2f}\n"
            f"True: Glacier "
            f"{error['true_confidence']:.2f}"
        )

        axes[i].axis("off")

    for i in range(
        len(selected_errors),
        9
    ):

        axes[i].axis("off")

    plt.suptitle(title)

    plt.tight_layout()

    plt.savefig(
        f"{output_dir}/{filename}",
        dpi=200,
        bbox_inches="tight"
    )

    plt.close()


# =========================
# 18. 生成高/低置信度图片
# =========================

visualize_confidence_errors(
    high_confidence_errors,
    "glacier_to_mountain_high_confidence.png",
    "Glacier -> Mountain: High Confidence Errors"
)


visualize_confidence_errors(
    low_confidence_errors,
    "glacier_to_mountain_low_confidence.png",
    "Glacier -> Mountain: Low Confidence Errors"
)


# =========================
# 19. 保存高/低置信度样本路径
# =========================

confidence_csv = (
    f"{output_dir}/glacier_mountain_confidence.csv"
)

with open(
    confidence_csv,
    "w",
    newline="",
    encoding="utf-8-sig"
) as f:

    writer = csv.writer(f)

    writer.writerow([
        "rank",
        "confidence_type",
        "mountain_confidence",
        "glacier_confidence",
        "image_path"
    ])

    for rank, error in enumerate(
        high_confidence_errors,
        start=1
    ):

        writer.writerow([
            rank,
            "high",
            f"{error['pred_confidence']:.6f}",
            f"{error['true_confidence']:.6f}",
            error["path"]
        ])

    for rank, error in enumerate(
        low_confidence_errors,
        start=1
    ):

        writer.writerow([
            rank,
            "low",
            f"{error['pred_confidence']:.6f}",
            f"{error['true_confidence']:.6f}",
            error["path"]
        ])


# =========================
# 20. 完成
# =========================

print("\nError analysis completed.")

print(
    f"Confidence CSV saved to: "
    f"{csv_path}"
)

print(
    f"Glacier/Mountain confidence CSV saved to: "
    f"{confidence_csv}"
)