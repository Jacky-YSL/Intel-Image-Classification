import argparse
from msilib import Directory
import os

import torch
import pandas as pd
from PIL import Image
from torch.utils.data import Dataset,DataLoader
from torchvision import transforms

import config
from src.models.resnet import create_model

# 定义图片数据集

class InferenceDataset(Dataset):
    def __init__(self,image_dir,transform = None):
        # ========== 初始化函数：只在创建数据集实例时执行一次 ==========
        # image_dir：图片文件夹路径（不是单文件！是文件夹）

        self.image_dir = image_dir
        self.transform = transform
        # 保存所有图片完整路径的列表
        self.image_paths = []

        valid_extensions =(
            ".jpg",
            ".png",
            ".jpeg"
        )

        # os.listdir(image_dir)：列出image_dir文件夹里面**所有文件/文件夹名**（只是文件名，不是完整路径）
        for filename in sorted(os.listdir(image_dir)):
            if filename.lower().endswith(valid_extensions):
                self.image_paths.append(os.path.join(image_dir,filename))


    def __len__(self):
        return len(self.image_paths)

    def __getitem__(self,index):
        image_path = self.image_paths[index]
            
        image = Image.open(image_path).convert("RGB")

        if self.transform is not None:
            image = self.transform(image)

        return image,image_path

# 1. Device

device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

print("Using device:", device)


# 2. Transform

transform = transforms.Compose([
    transforms.Resize(
        (config.IMAGE_SIZE, config.IMAGE_SIZE)
    ),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    ),
])


# 3. Class Names

class_names = [
    "buildings",
    "forest",
    "glacier",
    "mountain",
    "sea",
    "street",
]


# 4. Create Model

model = create_model().to(device)


# 5. Load Best Model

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

print(
    "Experiment:",
    config.EXPERIMENT_NAME
)

print(
    "Loaded model:",
    model_path
)

# 6. Command Line Arguments

parser = argparse.ArgumentParser()

parser.add_argument(
    "--input",
    type = str,
    required= True,
    help = "Directory containing images"
)

args = parser.parse_args()

# 7. Dataset
dataset = InferenceDataset(
    image_dir = args.input,
    transform = transform
)

dataloader = DataLoader(
    dataset,
    batch_size = config.BATCH_SIZE,
    shuffle = False
)

print(
    "Input images:",
    len(dataset)
)

# 8. Batch Inference

results = []

with torch.no_grad():
    for images,image_paths in dataloader:
        
        images = images.to(device)
        
        outputs = model(images)

        probabilities = torch.softmax(
            outputs,
            dim = 1
        )

        confidences,predictions = torch.max(
            probabilities,
            dim = 1
        )

        for image_path,confidence,prediction in zip(
            image_paths,
            confidences.cpu().numpy(),
            predictions.cpu().numpy()):
            
            results.append({
                "image":os.path.basename(image_path),
                "predicted_class":class_names[prediction],
                "confidence":float(confidence)
            })

# 9. Create DataFrame

df = pd.DataFrame(results)

# 10. Save Predictions

output_dir = "outputs/predictions"

os.makedirs(
    output_dir,
    exist_ok = True
)

output_path = (
    f"{output_dir}/predictions.csv"
)

df.to_csv(
    output_path,
    index = False
)

print(
    "\nPredictions saved to:"
)

print(output_path)
