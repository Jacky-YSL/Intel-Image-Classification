import torch
from torchvision import datasets, transforms
from torch.utils.data import DataLoader, Subset
import config


transform = transforms.Compose([
    transforms.Resize((config.IMAGE_SIZE, config.IMAGE_SIZE)),
    transforms.ToTensor()
])

dataset = datasets.ImageFolder(
    root=config.TRAIN_DIR,
    transform=transform
)

# 使用和 dataset.py 完全相同的随机划分
torch.manual_seed(config.RANDOM_SEED)

indices = torch.randperm(len(dataset))

train_size = int(0.8 * len(dataset))
train_indices = indices[:train_size]

train_dataset = Subset(dataset, train_indices)

train_loader = DataLoader(
    train_dataset,
    batch_size=config.BATCH_SIZE,
    shuffle=False
)


channel_sum = torch.zeros(3)
channel_sum_squared = torch.zeros(3)
num_pixels = 0


for images, _ in train_loader:

    channel_sum += images.sum(dim=[0, 2, 3])

    channel_sum_squared += (
        images ** 2
    ).sum(dim=[0, 2, 3])

    num_pixels += (
        images.size(0)
        * images.size(2)
        * images.size(3)
    )


mean = channel_sum / num_pixels

variance = (
    channel_sum_squared / num_pixels
    - mean ** 2
)

std = torch.sqrt(variance)


print("Number of training images:", len(train_dataset))
print("Mean:", mean)
print("Std:", std)