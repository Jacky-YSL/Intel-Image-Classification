import matplotlib.pyplot as plt
from src.datasets.dataset import create_dataloader

train_loader,val_loader = create_dataloader()

images,labels = next(iter(train_loader))

plt.figure(figsize = (12,8))

for i in range(9):
    plt.subplot(3,3,i+1)

    image = images[i].permute(1,2,0)

    plt.imshow(image)
    plt.title(f"Label:{labels[i].item()}")
    plt.axis("off")

plt.tight_layout

plt.savefig(
    "outputs/figures/augmentation_check.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close()

print("Augmentation check completed.")
