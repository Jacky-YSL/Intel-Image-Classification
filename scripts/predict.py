# 负责单张图片预测

import argparse
import torch
from PIL import Image
from torchvision import transforms

import config
from src.models.resnet import create_model

#1.Device

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Using device:",device)

#2.Image Transform

transform = transforms.Compose([
    transforms.Resize((config.IMAGE_SIZE,config.IMAGE_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225])
])

#3.Class Names

class_names = [
    "buildings",
    "forest",
    "glacier",
    "mountain",
    "sea",
    "street"
]

#4.Creat Model

model = create_model().to(device)

#Load Best Model

model_path = (
    f"checkpoints/"
    f"lr_{config.EXPERIMENT_NAME}_best.pth"
)

model.load_state_dict(
    torch.load(
        model_path,
        map_location=device)
)

model.eval()

print("Experiment:", config.EXPERIMENT_NAME)
print("Loaded model:", model_path)

# 6.Command Line Arguments读取命令行参数

parser = argparse.ArgumentParser()

parser.add_argument(
    "--image",
    type = str,
    required = True,
    help = "Path to the image"
)

args = parser.parse_args()

#7.Load Image

image = Image.open(args.image).convert("RGB")

# 8. Transform Image

image_tensor = transform(image)

#unsqueeze(dim)，作用是增加一个维度，在指定维度 dim 插入大小为 1 的新维度。
image_tensor = image_tensor.unsqueeze(0)

image_tensor = image_tensor.to(device)

#9.Inference

with torch.no_grad():
    outputs = model(image_tensor)
    probabilities = torch.softmax(
        outputs,
        dim = 1
    )

#10.Prediction

predicted_index = torch.argmax(
    probabilities,
    dim = 1
).item()

predicted_class = class_names[predicted_index]

confidence = probabilities[
    0,
    predicted_index
].item()

# 11. Print Result

print("\n=========================")
print("Image Prediction")
print("=========================")

print(
    "Image:",
    args.image
)

print(
    f"Predicted class: "
    f"{predicted_class}"
)

print(
    f"Confidence: "
    f"{confidence * 100:.2f}%"
)

print("\nClass probabilities:")

for i, class_name in enumerate(class_names):

    probability = probabilities[
        0,
        i
    ].item()

    print(
        f"{class_name:<10}: "
        f"{probability * 100:.2f}%"
    )
