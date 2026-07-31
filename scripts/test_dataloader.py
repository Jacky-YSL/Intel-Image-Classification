from torchvision.datasets import ImageFolder
from torchvision import transforms
from torch.utils.data import DataLoader

transform = transforms.Compose([transforms.ToTensor()])

dataset = ImageFolder(root = r"D:\AI_Projects\datasets\Intel\seg_train\seg_train",
transform = transform)

dataloader = DataLoader(dataset, batch_size = 32, shuffle = True)

for image,label in dataloader:
    print(image.shape)
    print(label.shape)
    print(len(dataset))
    print(len(dataloader))
    break