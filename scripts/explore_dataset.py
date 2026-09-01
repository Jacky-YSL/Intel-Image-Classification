from torchvision.datasets import ImageFolder
from torchvision import transforms
transform = transforms.Compose([])

dataset = ImageFolder(root = r"D:\AI_Projects\datasets\Intel\seg_train\seg_train")

image, label = dataset[50]

print(type(image))
#print(image.shape)
print(label)
#print(image.dtype)
#print(image.max())
#print(image.min())