# Intel Image Classification

项目简介
## Project Overview

本项目基于深度学习完成自然场景图像分类任务。

数据集：
Intel Image Classification Dataset

任务：
输入一张RGB图像，模型预测其属于6个类别中的哪一类：

- building
- forest
- glacier
- mountain
- sea
- street

模型：
ResNet18

框架：
PyTorch

## Day1

今天完成：

- 创建项目
- Git初始化
- 下载数据集
- 查看六个类别

遇到问题：

对于项目整体运作流程不熟悉，不清楚具体项目文件有什么作用。刚接触vscode，还不是很熟悉操作界面，相较于pycharm还是有点不一样

今天最大的收获：

开始了解一个完整的项目大致流程，明白项目整体的目录层次。

项目目录结构
Intel-Image-Classification/
│
├── configs/         # 超参数配置
├── data/            # 本项目的数据软链接或说明（真正的数据仍放 D:\AI_Projects\datasets）
├── scripts/         # 脚本（放用临时测试代码）
├── src/             # 源代码
│   ├── datasets/    # 数据读取（intel_dataset.py、transforms.py等）
│   ├── models/      # ResNet等模型
│   ├── engine/      # 训练与验证
│   └── utils/       # 工具函数
├── outputs/
│   ├── figures/     # 曲线、混淆矩阵
│   └── logs/        # TensorBoard日志
├── checkpoints/     # 模型权重，存放训练好的模型权重
├── notebooks/       # 学习记录、实验Notebook
├── README.md
├── requirements.txt # 环境（别人只要：pip install -r requirements.    txt，所有依赖都会安装）
└── .gitignore       # 告诉Git哪些不要上传（模型、数据集、缓存、日志等）

了解了git的使用：
git add .:将当前目录下所有新建（untracked 未追踪）、修改的文件加入 Git暂存区（stage），准备后续git commit提交到本地仓库。(.代表当前整个文件夹)
git reset .：全部取消暂存（文件变回工作区状态）
git status:查看 Git 工作区、暂存区所有文件状态，看清：哪些修改了、哪些放进暂存、哪些是新文件、哪些被删除、哪些被忽略。日常配合 git add 高频使用。
git commit -m "备注"：把暂存区（git add 存入的文件）打包提交到本地 Git 仓库，生成一条新版本记录；-m = message，双引号内填写本次修改说明，必填，方便后续回溯改动。
git push：将本地仓库所有新的 commit 记录，推送到远程仓库（GitHub/Gitee/GitLab），实现云端同步，其他人能拉到你的代码。
流程：
# 1.查看改了哪些文件
git status
# 2.选中需要提交的文件入暂存
git add .
# 3.提交到本地仓库，打上日志
git commit -m "新增用户列表功能"
# 4.上传到远程云端
git push


## Day 2 DataLoader

学习内容：

使用 DataLoader 实现批量读取数据。


batch_size = 32


一个batch输出：

image:
(32,3,150,150)

label:
(32,)


其中：

32:
一次读取的图片数量

3:
RGB三个通道

150×150:
图片尺寸


理解：

shuffle=True:

训练阶段随机打乱数据，
避免模型学习样本顺序，提高泛化能力。


validation阶段:

shuffle=False

因为验证只需要评估模型性能。


## Day 3 Project Refactoring

为了提高代码可维护性，
将项目重构为模块化结构。


项目结构：

src/

├── datasets
│
├── models
│
├── engine
│
└── utils


实现：

1. create_model()

负责模型创建。


2. create_dataloader()

负责数据加载。


3. train_one_epoch()

负责单轮训练。


4. validate()

负责模型验证。


理解：

将训练逻辑和模型定义分离，
方便后续替换不同模型。


## Day 4 First Training Result

模型：

ResNet18


训练参数：

Epoch:
10

Optimizer:
Adam

Loss:
CrossEntropyLoss


最终结果：

Train Accuracy:

86.47%


Validation Accuracy:

85.71%


分析：

训练集和验证集准确率差距：

约0.7%


说明：
当前训练集和验证集准确率差距较小，
暂未观察到明显的过拟合现象。
模型具有较好的初步泛化表现。

下一步优化方向：

1. 数据增强

2. 学习率调整

3. 混淆矩阵分析

4. 错误样本可视化


## Day 5 Confusion Matrix and Error Analysis

完成内容：

1. 绘制混淆矩阵

2. 计算 Precision、Recall 和 F1-score

3. 分析错误分类样本

4. 固定随机种子，提高实验可复现性


模型：

ResNet18


Validation Accuracy:

约87%


Classification Report：

buildings:
Precision 0.84
Recall 0.92
F1-score 0.88

forest:
Precision 0.95
Recall 0.97
F1-score 0.96

glacier:
Precision 0.74
Recall 0.89
F1-score 0.81

mountain:
Precision 0.81
Recall 0.87
F1-score 0.84

sea:
Precision 0.96
Recall 0.77
F1-score 0.86

street:
Precision 0.97
Recall 0.80
F1-score 0.88


主要错误：

1. sea -> glacier

2. street -> buildings

3. mountain -> glacier

4. glacier -> mountain

5. sea -> mountain


分析：

模型在 forest 类别上的分类效果较好。

glacier 和 mountain 之间存在较明显的类别混淆，
说明两个类别在视觉特征上具有较高的相似性。

sea 的 Precision 较高，但 Recall 相对较低，
说明模型预测为 sea 时通常比较准确，
但部分真实 sea 图片被错误分类为其他类别。

street 的 Precision 较高，但 Recall 相对较低，
主要错误之一是 street 被预测为 buildings。


进一步分析：

通过错误样本可视化发现，
部分图片本身存在较大的视觉相似性，
例如 glacier 和 mountain，
以及 street 和 buildings。

因此模型的错误并不完全来自训练不足，
也可能与数据集中的类别相似性和标签质量有关。


下一步：

1. 尝试数据增强

2. 比较不同数据增强方法

3. 继续分析模型泛化能力


## Day 6 Data Augmentation Experiment

实验目的：

研究不同数据增强方法对模型泛化能力的影响。


实验方法：

采用控制变量法。

以 Baseline 为基准，
保持模型结构、数据集划分、Batch Size、
Learning Rate 和 Epoch 数量等条件不变，
每次只改变一种数据增强方法。


Baseline：

Transform：

Resize
+
ToTensor


结果：

Best Validation Accuracy:

85.71%


Experiment 1：

Transform：

Resize
+
RandomHorizontalFlip
+
ToTensor


结果：

Best Validation Accuracy:

85.36%


分析：

加入 RandomHorizontalFlip 后，
Training Accuracy 从 86.47% 提高到 88.31%，
但是 Validation Accuracy 从 85.71% 降低到 85.36%。

同时 Validation Loss 从 0.4055 增加到 0.4232。

因此 RandomHorizontalFlip
在当前实验设置下没有提高模型的泛化性能。


Experiment 2：

Transform：

RandomResizedCrop
+
ToTensor


结果：

Best Validation Accuracy:

85.57%


最后一轮：

Train Accuracy:

87.35%


Validation Accuracy:

82.19%


分析：

RandomResizedCrop 的最佳 Validation Accuracy 为 85.57%，
仍然低于 Baseline 的 85.71%。

在最后一个 Epoch 中，
Training Accuracy 继续提高，
但 Validation Accuracy 从 85.57% 降低到 82.19%，
同时 Validation Loss 上升到 0.4841。

这说明最后一个 Epoch 的模型并不是最优模型，
因此训练过程中需要保存 Validation Performance 最好的模型。


实验结论：

目前测试的两种数据增强方法
都没有超过 Baseline。

因此暂时不加入这两种数据增强。


学习到：

数据增强并不一定能够提高模型性能。

不同数据增强方法需要根据具体数据集和任务进行实验验证，
不能认为加入数据增强后模型一定会得到提升。


下一步：

学习率实验。


## Day 7 Learning Rate Experiment - 1e-3

实验目的：

研究 Learning Rate 对模型训练过程和验证集性能的影响。


实验参数：

Model:
ResNet18

Optimizer:
Adam

Batch Size:
32

Learning Rate:
1e-3

Epoch:
10

Random Seed:
42


实验结果：

Best Validation Accuracy:

85.43%

Best Validation Loss:

0.4025

Best Epoch:

7


训练过程分析：

Training Loss 从 0.9159 逐渐下降到 0.2759，
Training Accuracy 从 64.83% 提升到 89.99%，
说明模型在训练集上的学习过程比较稳定。

但是 Validation Loss 和 Validation Accuracy
存在明显波动。

例如：

Epoch 7:
Validation Loss = 0.4025
Validation Accuracy = 85.43%

Epoch 9:
Validation Loss = 2.1847
Validation Accuracy = 48.02%

Epoch 10:
Validation Loss = 0.4432
Validation Accuracy = 84.50%


分析：

训练集指标持续改善，
但验证集指标出现较明显的波动。

目前不能仅根据该实验判断 Learning Rate = 1e-3 过大，
需要进一步与其他 Learning Rate 进行对照实验。


结论：

Learning Rate = 1e-3 下模型能够正常训练，
并在第7个 Epoch 达到最佳 Validation Accuracy。

但是验证集性能存在一定程度的波动，
因此需要继续测试其他 Learning Rate。


下一步：

测试 Learning Rate = 5e-4。


## Day 9 Learning Rate Experiment - 2e-3

实验参数：

Learning Rate:
2e-3


实验结果：

Best Validation Accuracy:

85.64%


Best Epoch:

7


最终 Training Accuracy:

88.04%


最终 Validation Accuracy:

72.39%


分析：

相比 Learning Rate = 5e-4，
2e-3 的 Best Validation Accuracy
从 86.75% 降低到 85.64%。

训练过程中 Validation Loss 和 Validation Accuracy
出现了比较明显的波动。

例如：

Epoch 2:
Val Loss = 2.2012
Val Acc = 44.07%

Epoch 6:
Val Loss = 1.6181
Val Acc = 57.50%

Epoch 7:
Val Loss = 0.4225
Val Acc = 85.64%

Epoch 10:
Val Loss = 0.9688
Val Acc = 72.39%


分析：

较大的 Learning Rate 会增大模型参数每次更新的幅度。
在当前实验设置下，Learning Rate = 2e-3
导致验证集性能出现较明显的波动。

因此较大的学习率并不一定能够提高模型的泛化能力。


最终学习率实验结果：

LR = 1e-4:
Best Val Acc = 83.26%

LR = 5e-4:
Best Val Acc = 86.75%

LR = 1e-3:
Best Val Acc = 85.43%

LR = 2e-3:
Best Val Acc = 85.64%


实验结论：

在本次实验测试的学习率范围内，
Learning Rate = 5e-4 获得了最高的 Validation Accuracy。

因此后续实验暂时采用：

Learning Rate = 5e-4


下一步：

基于当前最佳配置继续优化模型。


## Day 10 Error Analysis

分析方法：

Confusion Matrix
+
错误样本可视化


总体结果：

Validation Accuracy:
约 87%


主要错误类型：

1. glacier → mountain: 82
2. buildings → street: 50
3. street → buildings: 40
4. mountain → glacier: 35
5. sea → mountain: 21


主要发现：

模型的错误并不是均匀分布在六个类别之间。

其中 glacier / mountain 和 buildings / street
存在明显的双向混淆。


进一步观察错误样本发现：

部分 glacier 和 mountain 图片在视觉特征上非常相似，
例如雪山、冰雪覆盖的山体等。

同时，部分 buildings 和 street 图片同时包含
大量建筑物和街道，因此类别边界比较模糊。


此外，部分错误样本从人工视觉判断来看，
模型预测结果可能比数据集标签更加合理，
说明数据集可能存在一定程度的标签噪声。


结论：

当前模型的性能瓶颈可能不仅来自模型本身，
还与数据集中的类别相似性和潜在标签噪声有关。


下一步：

1. 继续分析主要错误类别
2. 尝试 ColorJitter 等数据增强
3. 比较增强前后的验证集表现
4. 最终确定较优的数据增强方案


## Day 11 Class Error Analysis

实验目的：

进一步分析模型在不同类别上的分类错误情况，
并统计主要的类别混淆关系。


验证集：

Validation Samples:
2807

Total Errors:
372

Overall Error Rate:
13.25%

Overall Accuracy:
86.75%


### 各类别错误率

| Class | Total | Correct | Errors | Error Rate |
|------|------:|--------:|-------:|-----------:|
| buildings | 408 | 336 | 72 | 17.65% |
| forest | 453 | 434 | 19 | 4.19% |
| glacier | 470 | 357 | 113 | 24.04% |
| mountain | 473 | 415 | 58 | 12.26% |
| sea | 488 | 434 | 54 | 11.07% |
| street | 515 | 459 | 56 | 10.87% |


### Top 10 Error Types

1. glacier -> mountain: 82
2. buildings -> street: 50
3. street -> buildings: 40
4. mountain -> glacier: 35
5. sea -> mountain: 21
6. glacier -> sea: 20
7. mountain -> sea: 17
8. sea -> glacier: 16
9. buildings -> mountain: 11
10. forest -> street: 10


### 分析

不同类别之间的分类性能存在明显差异。

其中 glacier 类别的错误率最高，
达到 24.04%，是当前模型最难识别的类别。

进一步分析发现，glacier 与 mountain
之间存在明显的双向混淆：

glacier -> mountain: 82
mountain -> glacier: 35

两者合计产生 117 个错误，
约占全部分类错误的 31.5%。

此外，buildings 与 street 之间也存在明显的混淆：

buildings -> street: 50
street -> buildings: 40

两者合计产生 90 个错误，
约占全部分类错误的 24.2%。

因此，glacier/mountain 和 buildings/street
两组类别的混淆占据了当前模型主要错误来源。


### 结论

当前模型的主要性能瓶颈并非所有类别都存在，
而是集中在少数视觉特征相似的类别之间。

forest 类别错误率仅为 4.19%，
说明该类别具有较明显的视觉特征。

而 glacier、mountain、buildings 和 street
之间存在更明显的视觉相似性和类别边界模糊问题。

结合之前的错误样本可视化，
部分样本还可能存在标签噪声或标注歧义。


### 下一步

进行 ColorJitter 数据增强实验。

实验将保持 Learning Rate = 5e-4，
并仅增加 ColorJitter，
其他训练参数保持不变，
以遵循单变量实验原则。

## Day 12 ColorJitter Experiment

实验目的：

在当前最佳学习率 LR=5e-4 的基础上，
仅增加 ColorJitter 数据增强，
研究颜色扰动是否能够提升模型的泛化能力。

采用单变量实验原则，
除 ColorJitter 外，其余训练参数保持不变。


### 实验设置

模型：

ResNet18

Optimizer：

Adam

Loss：

CrossEntropyLoss

Learning Rate：

5e-4

Batch Size：

32

Epoch：

10

Image Size：

150 × 150

Random Seed：

42

数据增强：

ColorJitter(
    brightness=0.2,
    contrast=0.2,
    saturation=0.2
)


### 实验结果

Best Validation Accuracy：

83.18%

Best Epoch：

6

Best Validation Loss：

0.4729

Final Training Accuracy：

90.45%

Final Validation Accuracy：

82.86%


### 与 Baseline 对比

Baseline Best Validation Accuracy：

86.75%

ColorJitter Best Validation Accuracy：

83.18%

性能变化：

83.18% - 86.75% = -3.57%

因此，在当前实验条件下，
ColorJitter 未能提升模型的验证集准确率。


### 训练过程分析

训练过程中 Training Accuracy 持续提高，
从 65.02% 提升至 90.45%。

然而 Validation Accuracy 存在较明显波动。

其中 Epoch 7 的 Validation Loss 达到 4.6599，
Validation Accuracy 降至 28.14%，
随后 Validation Accuracy 又恢复至较高水平。

这说明当前模型训练过程仍存在一定的不稳定性。


### 实验结论

在当前数据集和训练条件下，
brightness=0.2、contrast=0.2、saturation=0.2
的 ColorJitter 没有带来性能提升。

与 Baseline 相比，
最佳验证准确率下降约 3.57 个百分点。

因此当前阶段不采用 ColorJitter
作为最终数据增强方案。


### 当前实验总结

目前完成的主要实验结果：

| Experiment | Best Val Acc |
|---|---:|
| Baseline | 86.75% |
| RandomHorizontalFlip | 85.36% |
| RandomResizedCrop | 85.57% |
| ColorJitter | 83.18% |

当前最佳方案仍然是 Baseline。

后续将重点分析模型训练稳定性，
并进一步研究学习率、模型泛化能力以及数据集标签质量等问题。


## Day 13 Normalize Experiment

实验目的：

在当前最佳学习率 LR=5e-4 的基础上，
仅增加 Normalize 输入标准化，
研究输入数据标准化是否能够提升模型的泛化能力。

采用单变量实验原则，
除 Normalize 外，其余训练参数保持不变。


### 实验设置

模型：

ResNet18

Optimizer：

Adam

Loss：

CrossEntropyLoss

Learning Rate：

5e-4

Batch Size：

32

Epoch：

10

Image Size：

150 × 150

Random Seed：

42

数据预处理：

Resize + ToTensor + Normalize

Normalize 参数：

mean = [0.4308, 0.4577, 0.4541]

std = [0.2691, 0.2676, 0.2980]

其中 Mean 和 Std 仅使用训练集 11227 张图像计算，
避免使用验证集数据造成数据泄漏。


### 实验结果

Best Validation Accuracy：

86.00%

Best Epoch：

10

Best Validation Loss：

0.3887

Final Training Accuracy：

91.32%

Final Validation Accuracy：

86.00%


### 与 Baseline 对比

Baseline Best Validation Accuracy：

86.75%

Normalize Best Validation Accuracy：

86.00%

性能变化：

86.00% - 86.75% = -0.75%

因此，在当前实验条件下，
Normalize 未能提升模型的验证集准确率。


### 训练过程分析

训练过程中 Training Accuracy 持续提高，
从 67.96% 提升至 91.32%。

然而 Validation Accuracy 存在较明显波动。

其中 Epoch 3 的 Validation Loss 达到 1.1612，
Validation Accuracy 降至 64.16%，
随后 Validation Accuracy 又逐渐恢复。

Epoch 9 的 Validation Accuracy 再次下降至 79.55%，
Epoch 10 最终恢复至 86.00%。

这说明加入 Normalize 后，
模型的训练集性能持续提升，
但验证集表现仍存在一定的不稳定性。

同时 Training Accuracy 与 Validation Accuracy
之间逐渐出现一定差距，
说明模型存在一定的过拟合趋势。


### 实验结论

在当前数据集和训练条件下，
使用训练集统计得到的 Normalize 参数：

mean = [0.4308, 0.4577, 0.4541]

std = [0.2691, 0.2676, 0.2980]

没有带来性能提升。

与 Baseline 相比，
最佳验证准确率下降约 0.75 个百分点。

因此当前阶段不采用 Normalize
作为最终输入预处理方案。


### 当前实验总结

目前完成的主要实验结果：

| Experiment | Best Val Acc |
|---|---:|
| Baseline | 86.75% |
| RandomHorizontalFlip | 85.36% |
| RandomResizedCrop | 85.57% |
| ColorJitter | 83.18% |
| Normalize | 86.00% |

当前最佳方案仍然是 Baseline。

目前的实验结果表明，
简单的数据增强和输入标准化
均没有超过当前最佳 Baseline。

后续将结合前面的混淆矩阵和错误样本分析，
重点研究模型泛化能力、
类别混淆以及数据集标签质量等问题。


## Day 14 Transfer Learning Experiment

实验目的：

在当前最佳的 ResNet18 Baseline 基础上，
引入 ImageNet 预训练权重，
研究迁移学习是否能够提升模型的验证集性能。

本实验采用 ImageNet 预训练 ResNet18，
并对整个网络进行微调。


### 实验设置

模型：

ResNet18

Pretrained Weights：

ImageNet

Optimizer：

Adam

Loss：

CrossEntropyLoss

Learning Rate：

5e-4

Batch Size：

32

Epoch：

10

Image Size：

150 × 150

Random Seed：

42

数据预处理：

Resize + ToTensor + ImageNet Normalize

Normalize 参数：

mean = [0.485, 0.456, 0.406]

std = [0.229, 0.224, 0.225]

训练策略：

全网络微调，不冻结 Backbone。


### 实验结果

Best Validation Accuracy：

92.20%

Best Epoch：

7

Best Validation Loss：

0.2627

Best Validation Loss Epoch：

3

Final Training Accuracy：

97.84%

Final Validation Accuracy：

88.99%


### 与从零训练 Baseline 对比

Baseline：

ResNet18，weights=None

Best Validation Accuracy：

86.75%

Transfer Learning：

ImageNet Pretrained ResNet18

Best Validation Accuracy：

92.20%


性能提升：

92.20% - 86.75% = 5.45%

因此，迁移学习使验证集准确率提升了约
5.45 个百分点。


### 训练过程分析

迁移学习模型在训练初期便取得了较高的验证集准确率。

Epoch 1 的 Validation Accuracy 达到 90.06%，
Epoch 3 达到 91.45%，
Epoch 7 达到最高的 92.20%。

相比从零训练的 ResNet18，
模型收敛速度明显提高。

这说明 ImageNet 预训练权重已经学习到了较为通用的视觉特征，
能够帮助模型快速适应当前场景分类任务。


### 过拟合分析

Epoch 7 达到最佳验证准确率 92.20% 后，
Training Accuracy 继续提升，
但 Validation Accuracy 开始下降。

Epoch 10：

Training Accuracy = 97.84%

Validation Accuracy = 88.99%

说明模型在训练后期出现了一定程度的过拟合。

因此，本实验最终应采用 Epoch 7 保存的 Best Model，
而不是最后一个 Epoch 的模型。


### 实验结论

ImageNet 预训练的 ResNet18
明显优于从零训练的 ResNet18。

Best Validation Accuracy
由 86.75% 提升至 92.20%，
提升约 5.45 个百分点。

同时模型收敛速度明显加快。

因此，迁移学习是目前本项目中最有效的模型改进方法。


### 当前实验总结

| Experiment | Best Val Acc |
|---|---:|
| Baseline | 86.75% |
| RandomHorizontalFlip | 85.36% |
| RandomResizedCrop | 85.57% |
| LR = 2e-3 | 85.64% |
| LR = 1e-3 | 85.43% |
| LR = 5e-4 | 86.75% |
| LR = 1e-4 | 83.26% |
| ColorJitter | 83.18% |
| Normalize | 86.00% |
| Transfer Learning | 92.20% |

目前最佳模型：

ImageNet Pretrained ResNet18

Best Validation Accuracy：

92.20%