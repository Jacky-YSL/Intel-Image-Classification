Intel Image Classification

基于 PyTorch + ResNet18 的自然场景图像分类项目。

本项目使用 Intel Image Classification 数据集，对以下 6 类自然场景图像进行分类：

buildings
forest
glacier
mountain
sea
street

项目从 ResNet18 从零训练开始，通过迁移学习、学习率、输入尺寸、数据增强、Label Smoothing、Weight Decay 等实验逐步优化模型，并通过混淆矩阵、错误样本分析和独立 Test Set 对模型进行评估。

Final Test Accuracy: 94.27% | Macro F1: 0.9435

1. 项目简介
1.1 任务

给定一张自然场景图像，将其分类为以下 6 个类别之一：

Class	Description
buildings	建筑物
forest	森林
glacier	冰川
mountain	山地
sea	海洋
street	街道
1.2 数据集

项目使用 Intel Image Classification 数据集。

训练数据采用固定随机种子 RANDOM_SEED = 42 划分：

Training Set：11,227 张
Validation Set：2,807 张
Independent Test Set：3,000 张

固定数据划分和随机种子用于保证不同实验之间具有较好的可比性。

2. 项目特点

本项目不仅完成基本的图像分类训练，还进行了较完整的实验和模型分析：

ResNet18 图像分类
ImageNet 预训练迁移学习
Full Fine-Tuning 与 Frozen Backbone 对比
不同 Learning Rate 对比
不同输入图像尺寸对比
数据增强实验
StepLR 学习率调度实验
Label Smoothing 实验
Weight Decay 实验
Training Loss / Accuracy 曲线
Confusion Matrix
Classification Report
错误样本分析
预测置信度分析
独立 Test Set 评估
单张图片预测
批量图片推理

实验过程中尽量遵循一次只改变一个主要变量的原则，以提高实验结果的可比性。

3. Environment

推荐运行环境：

- Python 3.9
- PyTorch 2.8
- torchvision 0.23
- NumPy 1.23.5
- pandas 2.0.3
- scikit-learn 1.6.1
- Matplotlib 3.7.2
- Pillow 11.3.0
- CUDA 12.8
- NVIDIA GPU

安装 Python 依赖：

```bash
pip install -r requirements.txt
```
如果需要使用 GPU，请根据本机 CUDA 环境安装对应的 PyTorch 版本。

4. Dataset

本项目使用 Intel Image Classification 数据集，共包含 6 个类别：

- buildings
- forest
- glacier
- mountain
- sea
- street

数据集目录结构如下：

```text
datasets/
└── Intel/
    ├── seg_train/
    │   └── seg_train/
    │       ├── buildings/
    │       ├── forest/
    │       ├── glacier/
    │       ├── mountain/
    │       ├── sea/
    │       └── street/
    │
    └── seg_test/
        └── seg_test/
            ├── buildings/
            ├── forest/
            ├── glacier/
            ├── mountain/
            ├── sea/
            └── street/

训练数据共 14,034 张图像，使用固定随机种子 RANDOM_SEED = 42 划分为：

Training Set：11,227 张
Validation Set：2,807 张

此外，使用独立的 Test Set 进行最终模型评估：

Test Set：3,000 张

数据集路径在 config.py 中进行配置：

TRAIN_DIR = r"D:\AI_Projects\datasets\Intel\seg_train\seg_train"
TEST_DIR = r"D:\AI_Projects\datasets\Intel\seg_test\seg_test"

5. 技术栈
Software
Python
PyTorch
torchvision
NumPy
pandas
scikit-learn
Matplotlib
Hardware
NVIDIA RTX 3060 Laptop GPU
CUDA
Model
ResNet18
ImageNet Pretrained Weights

6. 项目结构
Intel-Image-Classification/
│
├── docs/
│   ├── data_analysis.md
│   └── learning_log.md
│
├── experiments/
│   └── experiment_log.csv
│
├── outputs/
│   ├── error_analysis/
│   ├── figures/
│   ├── logs/
│   └── predictions/
│
├── scripts/
│   ├── __init__.py
│   ├── calculate_mean_std.py
│   ├── check_augmentation.py
│   ├── class_error_analysis.py
│   ├── confusion_matrix.py
│   ├── error_analysis.py
│   ├── infer.py
│   ├── predict.py
│   └── test.py
│
├── src/
│   ├── datasets/
│   |   ├── __init__.py
│   |   └── dataset.py
│   │
│   ├── engine/
│   |   ├── __init__.py
│   │   ├── evaluator.py
│   │   └── trainer.py
│   │
│   └── models/
│       ├── __init__.py
│       └── resnet.py
│
├── requirements.txt
├── .gitignore
├── config.py
├── README.md
└── train.py

7. 模型与方法
7.1 ResNet18

项目最终使用 ImageNet 预训练的 ResNet18。

首先加载 ImageNet 预训练权重，然后将最后的全连接层修改为 6 分类：

model = models.resnet18(
    weights=models.ResNet18_Weights.DEFAULT
)

model.fc = nn.Linear(
    model.fc.in_features,
    config.NUM_CLASSES
)

最终采用 Full Fine-Tuning，即整个网络的参数都参与训练。

8. 数据预处理

最终模型使用以下预处理：

Resize      : 224 × 224
ToTensor
Normalize   : ImageNet Normalization

ImageNet Normalize 参数：

mean = [0.485, 0.456, 0.406]
std  = [0.229, 0.224, 0.225]

最终模型没有继续叠加复杂的数据增强，而是采用实验中表现更加稳定的基础预处理方案。

9. 实验过程

项目采用逐步实验的方式进行模型优化。

9.1 实验结果总览
Experiment	Main Change	Best Val Accuracy
Scratch Baseline	ResNet18 from scratch	86.75%
TL-02	Frozen Backbone	89.99%
TL-03	ImageNet Pretrained + 150×150	93.20%
TL-04	ImageNet Pretrained + 224×224	93.84%
TL-05	RandomHorizontalFlip	93.44%
TL-06	RandomResizedCrop	93.48%
TL-07	RandomAffine	93.30%
TL-08	StepLR	93.44%
TL-09	Label Smoothing	94.12%
TL-10	Weight Decay	93.41%

完整实验参数、训练过程和实验分析见：

docs/learning_log.md

正式实验数据见：

experiments/experiment_log.csv
9.2 Scratch Baseline

首先使用 ResNet18 从零开始训练。

最佳 Validation Accuracy：

86.75%

该结果作为后续迁移学习实验的基准。

9.3 Transfer Learning

使用 ImageNet 预训练 ResNet18，并比较：

Frozen Backbone
Full Fine-Tuning

Frozen Backbone：

Best Val Accuracy = 89.99%

Full Fine-Tuning 能够进一步提高模型性能，因此后续实验主要采用 Full Fine-Tuning。

9.4 Learning Rate

对不同学习率进行了实验：

2e-3
1e-3
5e-4
1e-4

在从零训练实验中：

LR = 5e-4

取得最佳结果。

迁移学习阶段进一步实验后：

LR = 1e-4

取得更好的表现。

9.5 Input Image Size

比较：

150 × 150
224 × 224

实验结果：

Experiment	Image Size	Best Val Accuracy
TL-03	150×150	93.20%
TL-04	224×224	93.84%

因此后续实验统一采用：

224 × 224

9.6 Data Augmentation

分别测试：

RandomHorizontalFlip
RandomResizedCrop
RandomAffine

在当前实验设置下，这些方法均没有超过 TL-04 的 93.84%。

因此没有继续叠加复杂的数据增强。

9.7 Learning Rate Scheduler

使用 StepLR 进行实验。

结果：

Best Val Accuracy = 93.44%

没有超过 TL-04，因此最终模型没有采用 StepLR。

9.8 Label Smoothing

在 TL-04 的基础上加入：

criterion = nn.CrossEntropyLoss(
    label_smoothing=0.1
)

结果：

Best Val Accuracy = 94.12%
Macro F1 = 0.9413

相比 TL-04：

93.84% → 94.12%

因此 Label Smoothing 成为最终模型的一部分。

9.9 Weight Decay

最后测试：

weight_decay = 1e-4

结果：

Best Val Accuracy = 93.41%

低于 TL-09 的 94.12%，因此最终没有采用 Weight Decay。

10. 最终模型

最终选择 TL-09。

Model:
ResNet18 + ImageNet Pretrained Weights

Fine-Tuning:
Full Fine-Tuning

Input Size:
224 × 224

Optimizer:
Adam

Learning Rate:
1e-4

Batch Size:
32

Loss:
CrossEntropyLoss

Label Smoothing:
0.1

Epochs:
10

Best Epoch:
7

11. Validation Results

最终模型在 Validation Set 上取得：

Accuracy = 94.12%
Macro F1 = 0.9413

Classification Report：

| Class | Precision | Recall | F1 |
|---|---:|---:|---:|
| buildings | 0.9458 | 0.9412 | 0.9435 |
| forest | 0.9934 | 0.9934 | 0.9934 |
| glacier | 0.8781 | 0.9043 | 0.8910 |
| mountain | 0.9032 | 0.8879 | 0.8955 |
| sea | 0.9832 | 0.9570 | 0.9699 |
| street | 0.9466 | 0.9631 | 0.9548 |

12. Independent Test Results

最终模型使用独立 Test Set 进行最终评估。

Test Set：

3000 images

最终结果：

Test Accuracy = 94.27%

Macro Precision = 0.9436
Macro Recall    = 0.9436
Macro F1        = 0.9435

Weighted F1     = 0.9425
Classification Report:

| Class | Precision | Recall | F1 |
|---|---:|---:|---:|
| buildings | 0.9481 | 0.9199 | 0.9338 |
| forest | 0.9854 | 1.0000 | 0.9927 |
| glacier | 0.9106 | 0.9024 | 0.9064 |
| mountain | 0.9168 | 0.9029 | 0.9098 |
| sea | 0.9653 | 0.9804 | 0.9728 |
| street | 0.9355 | 0.9561 | 0.9457 |

12.1 Test Confusion Matrix

![Test Confusion Matrix](outputs/figures/test_confusion_matrix_tl09.png)

12.2 Validation Confusion Matrix

![Validation Confusion Matrix](outputs/figures/confusion_matrix_tl_resnet18_lr1e-4_img224_labelsmooth.png)

13. Error Analysis

模型的主要错误集中在两个类别组合。

13.1 Glacier ↔ Mountain

Test Set 中：

Glacier → Mountain : 38
Mountain → Glacier : 45

双向错误共：

83

这是测试集中的主要混淆类型。

Glacier 和 Mountain 在部分图像中具有较高的视觉相似性，因此模型较容易产生混淆。

13.2 Buildings ↔ Street

Test Set 中：

Buildings → Street : 32
Street → Buildings : 18

双向错误共：

50

这也是模型比较明显的错误类型。

14. Label Smoothing 与错误置信度

Label Smoothing 除了提高整体准确率之外，也降低了部分错误预测的置信度。

例如 Glacier → Mountain：

TL-04 Average Confidence:
0.8842

TL-09 Average Confidence:
0.7125

Mountain → Glacier：

TL-04 Average Confidence:
0.8519

TL-09 Average Confidence:
0.7115

这说明 Label Smoothing 在一定程度上减少了模型对错误预测的过度自信。

不过 Glacier / Mountain 的双向混淆仍然存在，因此仍然是后续可以重点改进的方向。

15. Results Visualization

项目生成了训练过程、混淆矩阵和错误分析相关的可视化结果，主要保存在：

outputs/figures/

最终 Test Set 混淆矩阵：

outputs/figures/test_confusion_matrix_tl09.png

错误分析结果保存在：

outputs/error_analysis/

训练日志保存在：

outputs/logs/

15.1 Training Curves

Accuracy:

![Training Accuracy](outputs/figures/tl_resnet18_lr1e-4_img224_labelsmooth_acc.png)

Loss:

![Training Loss](outputs/figures/tl_resnet18_lr1e-4_img224_labelsmooth_loss.png)

16. Single Image Prediction

项目支持对单张图片进行预测。

运行：

python -m scripts.predict --image "D:\test\mountain.jpg"

输出示例：

=========================
Image Prediction
=========================

Predicted class: mountain
Confidence: 64.92%

Class probabilities:
buildings : 3.73%
forest    : 1.36%
glacier   : 24.46%
mountain  : 64.92%
sea       : 2.98%
street    : 2.55%

其中 Confidence 表示当前图片 Softmax 输出中预测类别的概率，并不等同于整个模型的准确率。

17. Batch Inference

项目支持对文件夹中的多张图片进行批量推理。

运行：

python -m scripts.infer --input "D:\test\infer_test"

预测结果保存到：

outputs/predictions/predictions.csv

CSV 文件包含：

image
predicted_class
confidence

18. Training & Evaluation
Train

由于 train.py 位于项目根目录：

python train.py

主要实验参数位于：

config.py

例如：

IMAGE_SIZE = 224
BATCH_SIZE = 32
LEARNING_RATE = 1e-4
NUM_EPOCHS = 10
RANDOM_SEED = 42
Test

运行最终 Test Set 评估：

python -m scripts.test
Confusion Matrix

运行：

python -m scripts.confusion_matrix
Error Analysis

运行：

python -m scripts.error_analysis

19. Project Conclusions

通过一系列控制变量实验，可以得到以下结论：

ImageNet 预训练能够显著提升模型性能。
Full Fine-Tuning 比仅训练最后分类层取得了更好的结果。
在当前任务中，224×224 输入尺寸优于 150×150。
当前测试的数据增强方法没有超过基础方案。
Label Smoothing 在当前实验设置下取得了最佳 Validation Accuracy。
Weight Decay 没有带来进一步提升。
最终模型在独立 Test Set 上取得 94.27% Accuracy。
Glacier / Mountain 是最主要的混淆类别，其次是 Buildings / Street。

20. Limitations

当前项目仍存在一些局限：

Glacier 和 Mountain 类别之间存在明显视觉混淆。
部分图像可能存在类别边界模糊的问题。
当前模型主要基于单张 RGB 图像进行分类。
尚未进一步研究更强的模型架构。
尚未进行系统的数据清洗和标签质量研究。
当前项目主要关注分类性能，尚未进一步进行模型部署和推理速度优化。

21. Future Work

后续可以从以下方向继续改进：

进一步检查和清洗存在争议的训练样本
针对 Glacier / Mountain 进行更有针对性的特征学习
尝试更强的 CNN 或 Transformer 模型
研究更系统的数据增强方法
进行模型参数量和推理速度分析
尝试模型部署
构建简单的 Web Demo

22. Documentation

项目中的详细实验与分析文档：

Learning Log
docs/learning_log.md

记录：

学习过程
实验动机
实验过程
实验分析
阶段性结论
Data Analysis
docs/data_analysis.md

记录数据集相关分析。

Experiment Log
experiments/experiment_log.csv

记录正式实验的：

实验名称
模型设置
学习率
Batch Size
Epoch
Validation Accuracy
Macro F1
实验结论

23. Final Result

| Item | Configuration |
|---|---|
| Model | ResNet18 |
| Pretrained Weights | ImageNet |
| Fine-Tuning | Full Fine-Tuning |
| Input Size | 224 × 224 |
| Optimizer | Adam |
| Learning Rate | 1e-4 |
| Batch Size | 32 |
| Label Smoothing | 0.1 |
| Epochs | 10 |
| Best Epoch | 7 |
| Test Accuracy | **94.27%** |
| Test Macro F1 | **0.9435** |

最终模型完成了：

**Scratch → Transfer Learning → Controlled Experiments → Error Analysis → Independent Test → Single Image Prediction → Batch Inference**

的完整深度学习图像分类流程。