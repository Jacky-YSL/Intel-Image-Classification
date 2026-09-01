import torch
from sklearn.metrics import confusion_matrix
from torch.utils import checkpoint

from src.models.resnet import create_model
from src.datasets.dataset import create_dataloader
import config

#主要作用
##每个类别错误率

##按错误数量排序

##找出最严重的类别
def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Using",device,"device")

    train_loader,val_loader = create_dataloader()
    
    model = create_model()
    model = model.to(device)

    model.load_state_dict(torch.load("checkpoints/lr_0.0005_best.pth",map_location = device))
    model.eval()

    all_preds = []
    all_labels = []

    with torch.no_grad():
        for images,labels in val_loader:
            images = images.to(device)
            outputs = model(images)
            preds = torch.argmax(outputs,dim = 1)

            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.numpy())

        class_names = val_loader.dataset.dataset.classes
        print("\nClasses:")
        print(class_names)

    # =========================
    # 7. 计算混淆矩阵
    # =========================
    cm = confusion_matrix(
        all_labels,
        all_preds
    )


    # =========================
    # 8. 计算每一类错误率
    # =========================
    print("\n===== Class Error Analysis =====")

    for i, class_name in enumerate(class_names):

        total = cm[i].sum()

        correct = cm[i, i]

        errors = total - correct

        error_rate = errors / total

        print(
            f"{class_name}: "
            f"total={total}, "
            f"correct={correct}, "
            f"errors={errors}, "
            f"error_rate={error_rate:.2%}"
        )


    # =========================
    # 9. 找出 Top 混淆类别
    # =========================
    error_types = []

    for i in range(len(class_names)):

        for j in range(len(class_names)):

            if i != j:

                error_types.append(
                    (
                        cm[i, j],
                        class_names[i],
                        class_names[j]
                    )
                )


    error_types.sort(
        reverse=True
    )


    print("\n===== Top 10 Error Types =====")

    for count, true_class, pred_class in error_types[:10]:

        print(
            f"{true_class} -> {pred_class}: "
            f"{count}"
        )


if __name__ == "__main__":
    main()