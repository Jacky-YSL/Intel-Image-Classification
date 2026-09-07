from torchvision import datasets, transforms
from torch.utils.data import DataLoader, Subset
import torch
import config

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]


def create_dataloader():
    #定义训练集transform

    train_transform = transforms.Compose([
        transforms.Resize((config.IMAGE_SIZE,config.IMAGE_SIZE)),
        #transforms.ColorJitter(
            #brightness = 0.2,
            #contrast = 0.2,
            #saturation = 0.2
        #),
        #transforms.RandomResizedCrop(
            #config.IMAGE_SIZE,
            #scale = (0.8,1.0)
        #),
        #transforms.RandomAffine(
            #degrees = 10,
            #translate = (0.05,0.05),
            #scale = (0.95,1.05),
        #),
        #transforms.RandomHorizontalFlip(p=0.5),
        transforms.ToTensor(),
        transforms.Normalize(
        mean=IMAGENET_MEAN,
        std=IMAGENET_STD
        ),
    ])
    #定义验证集transform

    val_transform = transforms.Compose([
        transforms.Resize((config.IMAGE_SIZE,config.IMAGE_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize(
        mean=IMAGENET_MEAN,
        std=IMAGENET_STD
        )
    ])

    #创建两个ImageFolder

    train_dataset = datasets.ImageFolder(
        root = config.TRAIN_DIR,
        transform = train_transform
    )
    val_dataset = datasets.ImageFolder(
        root = config.TRAIN_DIR,
        transform = val_transform
    )

    #固定随机种子

    torch.manual_seed(config.RANDOM_SEED)
    torch.cuda.manual_seed_all(config.RANDOM_SEED)

    #生成随机索引
    
    indices = torch.randperm(len(train_dataset))

    #划分训练集大小

    train_size = int(0.8 * len(train_dataset))

    #划分索引
    train_indices = indices[:train_size]
    val_indices = indices[train_size:]
    
    #使用Subset

    train_dataset = Subset(
        train_dataset,
        train_indices
    )
    
    val_dataset = Subset(
        val_dataset,
        val_indices
    )

    #DataLoader

    train_dataloader = DataLoader(train_dataset,config.BATCH_SIZE,shuffle = True)

    val_dataloader = DataLoader(val_dataset,config.BATCH_SIZE)

    return train_dataloader,val_dataloader 

