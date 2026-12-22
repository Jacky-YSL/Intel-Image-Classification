ntel Image Classification

项目简介

Project Overview

本项目基于深度学习完成自然场景图像分类任务。

数据集：
Intel Image Classification Dataset

任务：
输入一张RGB图像，模型预测其属于6个类别中的哪一类：

building

forest

glacier

mountain

sea

street

模型：
ResNet18

框架：
PyTorch

Day1

今天完成：

创建项目

Git初始化

下载数据集

查看六个类别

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

1.查看改了哪些文件

git status

2.选中需要提交的文件入暂存

git add .

3.提交到本地仓库，打上日志

git commit -m "新增用户列表功能"

4.上传到远程云端

git push

Day 2 DataLoader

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

Day 3 Project Refactoring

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

create_model()

负责模型创建。

create_dataloader()

负责数据加载。

train_one_epoch()

负责单轮训练。

validate()

负责模型验证。

理解：

将训练逻辑和模型定义分离，
方便后续替换不同模型。

Day 4 First Training Result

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

数据增强

学习率调整

混淆矩阵分析

错误样本可视化

Day 5 Confusion Matrix and Error Analysis

完成内容：

绘制混淆矩阵

计算 Precision、Recall 和 F1-score

分析错误分类样本

固定随机种子，提高实验可复现性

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

sea -> glacier

street -> buildings

mountain -> glacier

glacier -> mountain

sea -> mountain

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

尝试数据增强

比较不同数据增强方法

继续分析模型泛化能力

Day 6 Data Augmentation Experiment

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

Day 7 Learning Rate Experiment - 1e-3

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

Day 9 Learning Rate Experiment - 2e-3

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

Day 10 Error Analysis

分析方法：

Confusion Matrix
+
错误样本可视化

总体结果：

Validation Accuracy:
约 87%

主要错误类型：

glacier → mountain: 82

buildings → street: 50

street → buildings: 40

mountain → glacier: 35

sea → mountain: 21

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

继续分析主要错误类别

尝试 ColorJitter 等数据增强

比较增强前后的验证集表现

最终确定较优的数据增强方案

Day 11 Class Error Analysis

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

各类别错误率

Class

Total

Correct

Errors

Error Rate

buildings

408

336

72

17.65%

forest

453

434

19

4.19%

glacier

470

357

113

24.04%

mountain

473

415

58

12.26%

sea

488

434

54

11.07%

street

515

459

56

10.87%

Top 10 Error Types

glacier -> mountain: 82

buildings -> street: 50

street -> buildings: 40

mountain -> glacier: 35

sea -> mountain: 21

glacier -> sea: 20

mountain -> sea: 17

sea -> glacier: 16

buildings -> mountain: 11

forest -> street: 10

分析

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

结论

当前模型的主要性能瓶颈并非所有类别都存在，
而是集中在少数视觉特征相似的类别之间。

forest 类别错误率仅为 4.19%，
说明该类别具有较明显的视觉特征。

而 glacier、mountain、buildings 和 street
之间存在更明显的视觉相似性和类别边界模糊问题。

结合之前的错误样本可视化，
部分样本还可能存在标签噪声或标注歧义。

下一步

进行 ColorJitter 数据增强实验。

实验将保持 Learning Rate = 5e-4，
并仅增加 ColorJitter，
其他训练参数保持不变，
以遵循单变量实验原则。

Day 12 ColorJitter Experiment

实验目的：

在当前最佳学习率 LR=5e-4 的基础上，
仅增加 ColorJitter 数据增强，
研究颜色扰动是否能够提升模型的泛化能力。

采用单变量实验原则，
除 ColorJitter 外，其余训练参数保持不变。

实验设置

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

实验结果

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

与 Baseline 对比

Baseline Best Validation Accuracy：

86.75%

ColorJitter Best Validation Accuracy：

83.18%

性能变化：

83.18% - 86.75% = -3.57%

因此，在当前实验条件下，
ColorJitter 未能提升模型的验证集准确率。

训练过程分析

训练过程中 Training Accuracy 持续提高，
从 65.02% 提升至 90.45%。

然而 Validation Accuracy 存在较明显波动。

其中 Epoch 7 的 Validation Loss 达到 4.6599，
Validation Accuracy 降至 28.14%，
随后 Validation Accuracy 又恢复至较高水平。

这说明当前模型训练过程仍存在一定的不稳定性。

实验结论

在当前数据集和训练条件下，
brightness=0.2、contrast=0.2、saturation=0.2
的 ColorJitter 没有带来性能提升。

与 Baseline 相比，
最佳验证准确率下降约 3.57 个百分点。

因此当前阶段不采用 ColorJitter
作为最终数据增强方案。

当前实验总结

目前完成的主要实验结果：

Experiment

Best Val Acc

Baseline

86.75%

RandomHorizontalFlip

85.36%

RandomResizedCrop

85.57%

ColorJitter

83.18%

当前最佳方案仍然是 Baseline。

后续将重点分析模型训练稳定性，
并进一步研究学习率、模型泛化能力以及数据集标签质量等问题。

Day 13 Normalize Experiment

实验目的：

在当前最佳学习率 LR=5e-4 的基础上，
仅增加 Normalize 输入标准化，
研究输入数据标准化是否能够提升模型的泛化能力。

采用单变量实验原则，
除 Normalize 外，其余训练参数保持不变。

实验设置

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

实验结果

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

与 Baseline 对比

Baseline Best Validation Accuracy：

86.75%

Normalize Best Validation Accuracy：

86.00%

性能变化：

86.00% - 86.75% = -0.75%

因此，在当前实验条件下，
Normalize 未能提升模型的验证集准确率。

训练过程分析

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

实验结论

在当前数据集和训练条件下，
使用训练集统计得到的 Normalize 参数：

mean = [0.4308, 0.4577, 0.4541]

std = [0.2691, 0.2676, 0.2980]

没有带来性能提升。

与 Baseline 相比，
最佳验证准确率下降约 0.75 个百分点。

因此当前阶段不采用 Normalize
作为最终输入预处理方案。

当前实验总结

目前完成的主要实验结果：

Experiment

Best Val Acc

Baseline

86.75%

RandomHorizontalFlip

85.36%

RandomResizedCrop

85.57%

ColorJitter

83.18%

Normalize

86.00%

当前最佳方案仍然是 Baseline。

目前的实验结果表明，
简单的数据增强和输入标准化
均没有超过当前最佳 Baseline。

后续将结合前面的混淆矩阵和错误样本分析，
重点研究模型泛化能力、
类别混淆以及数据集标签质量等问题。

Day 14 Transfer Learning Experiment

实验目的：

在当前最佳的 ResNet18 Baseline 基础上，
引入 ImageNet 预训练权重，
研究迁移学习是否能够提升模型的验证集性能。

本实验采用 ImageNet 预训练 ResNet18，
并对整个网络进行微调。

实验设置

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

实验结果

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

与从零训练 Baseline 对比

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

训练过程分析

迁移学习模型在训练初期便取得了较高的验证集准确率。

Epoch 1 的 Validation Accuracy 达到 90.06%，
Epoch 3 达到 91.45%，
Epoch 7 达到最高的 92.20%。

相比从零训练的 ResNet18，
模型收敛速度明显提高。

这说明 ImageNet 预训练权重已经学习到了较为通用的视觉特征，
能够帮助模型快速适应当前场景分类任务。

过拟合分析

Epoch 7 达到最佳验证准确率 92.20% 后，
Training Accuracy 继续提升，
但 Validation Accuracy 开始下降。

Epoch 10：

Training Accuracy = 97.84%

Validation Accuracy = 88.99%

说明模型在训练后期出现了一定程度的过拟合。

因此，本实验最终应采用 Epoch 7 保存的 Best Model，
而不是最后一个 Epoch 的模型。

实验结论

ImageNet 预训练的 ResNet18
明显优于从零训练的 ResNet18。

Best Validation Accuracy
由 86.75% 提升至 92.20%，
提升约 5.45 个百分点。

同时模型收敛速度明显加快。

因此，迁移学习是目前本项目中最有效的模型改进方法。

当前实验总结

Experiment

Best Val Acc

Baseline

86.75%

RandomHorizontalFlip

85.36%

RandomResizedCrop

85.57%

LR = 2e-3

85.64%

LR = 1e-3

85.43%

LR = 5e-4

86.75%

LR = 1e-4

83.26%

ColorJitter

83.18%

Normalize

86.00%

Transfer Learning

92.20%

目前最佳模型：

ImageNet Pretrained ResNet18

Best Validation Accuracy：

92.20%

Day 15 Frozen Backbone Experiment

实验目的：

在上一轮 ImageNet 预训练 ResNet18 全量微调实验的基础上，
冻结 ResNet18 的 Backbone，
仅训练最后的全连接分类层，
研究冻结预训练特征后模型的分类性能。

本实验与 TL-01 保持相同的训练参数，
仅改变 Backbone 是否参与训练。

实验设置

模型：

ResNet18

Pretrained Weights：

ImageNet

Backbone：

冻结

Classifier：

重新初始化，仅训练最后的全连接层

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

参数量分析

Total Parameters：

11,179,590

Trainable Parameters：

3,078

冻结 Backbone 后，
模型只有最后的全连接分类层参与训练。

分类层结构：

512 → 6

可训练参数量：

512 × 6 + 6 = 3,078

实验结果

Best Validation Accuracy：

89.99%

Best Epoch：

7

Best Validation Loss：

0.2885

Best Validation Loss Epoch：

8

Final Training Accuracy：

89.30%

Final Validation Accuracy：

88.71%

与 TL-01 对比

TL-01：

ImageNet 预训练 ResNet18 + 全量微调

Best Validation Accuracy：

92.20%

TL-02：

ImageNet 预训练 ResNet18 + 冻结 Backbone

Best Validation Accuracy：

89.99%

性能差异：

89.99% - 92.20% = -2.21%

因此，冻结 Backbone 后，
验证集准确率比全量微调下降约 2.21 个百分点。

与从零训练 Baseline 对比

Scratch Baseline：

ResNet18，weights=None

Best Validation Accuracy：

86.75%

Frozen Backbone：

ImageNet 预训练 ResNet18

Best Validation Accuracy：

89.99%

性能提升：

89.99% - 86.75% = 3.24%

说明即使只训练最后的分类层，
ImageNet 预训练特征仍然能够明显提升模型性能。

训练过程分析

模型在训练初期便取得了较高的验证集准确率。

Epoch 1：

Validation Accuracy = 87.57%

Epoch 3：

Validation Accuracy = 89.42%

Epoch 4：

Validation Accuracy = 89.49%

Epoch 7：

Validation Accuracy = 89.99%

之后验证集准确率开始出现一定下降。

Epoch 10：

Validation Accuracy = 88.71%

与 TL-01 相比，
冻结 Backbone 后 Training Accuracy 较低，
但 Training Accuracy 与 Validation Accuracy 之间的差距较小。

这说明冻结 Backbone 降低了模型的可训练参数量和模型自由度，
因此在一定程度上减轻了过拟合现象。

迁移学习分析

与从零训练的 ResNet18 相比，
冻结 Backbone 后模型的验证集准确率由 86.75%
提升至 89.99%。

这说明 ImageNet 预训练得到的视觉特征具有较好的迁移能力。

即使不对 Backbone 进行进一步调整，
预训练模型提取的边缘、纹理、形状以及高级视觉特征
仍然能够有效用于当前场景分类任务。

但是，与全量微调的 TL-01 相比，
冻结 Backbone 后准确率下降了 2.21 个百分点。

这说明当前 Intel Image Classification 数据集
与 ImageNet 的数据分布和分类任务存在一定差异。

仅依赖 ImageNet 的固定特征无法达到最优性能，
模型仍然需要通过微调 Backbone
学习更加适合当前数据集的特征表示。

实验结论

冻结 ImageNet 预训练 ResNet18 的 Backbone
能够取得 89.99% 的最佳验证集准确率，
相比从零训练的 Baseline 提升 3.24 个百分点。

但是相比全量微调的 TL-01，
准确率下降了 2.21 个百分点。

因此，在当前数据集和实验条件下：

ImageNet 预训练特征具有明显的迁移价值，
但仅冻结 Backbone 不能充分发挥预训练模型的性能。

综合实验结果，
目前仍然采用 ImageNet 预训练 ResNet18
进行全量微调作为最佳模型方案。

当前实验总结

Experiment

Best Val Acc

Baseline

86.75%

RandomHorizontalFlip

85.36%

RandomResizedCrop

85.57%

LR = 2e-3

85.64%

LR = 1e-3

85.43%

LR = 5e-4

86.75%

LR = 1e-4

83.26%

ColorJitter

83.18%

Normalize

86.00%

Transfer Learning - Frozen Backbone

89.99%

Transfer Learning - Full Fine-tuning

92.20%

目前最佳模型：

ImageNet Pretrained ResNet18 + Full Fine-tuning

Best Validation Accuracy：

92.20%

下一步将进一步研究迁移学习中的学习率设置，
分析较小学习率是否能够减少全量微调后期的过拟合，
并进一步提升模型的验证集性能。

Day 16 Transfer Learning Learning Rate Experiment

实验目的：

在 ImageNet 预训练 ResNet18 全量微调的基础上，
进一步研究 Learning Rate 对迁移学习效果的影响。

上一轮全量微调实验使用 Learning Rate = 5e-4，
本实验将 Learning Rate 降低至 1e-4。

除 Learning Rate 外，
其他实验条件保持不变，
采用唯一变量原则进行实验。

实验设置

模型：

ResNet18

Pretrained Weights：

ImageNet

Backbone：

全量微调

Optimizer：

Adam

Loss：

CrossEntropyLoss

Learning Rate：

1e-4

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

参数量分析

Total Parameters：

11,179,590

Trainable Parameters：

11,179,590

说明本实验为全量微调，
ResNet18 的 Backbone 和分类层均参与训练。

实验结果

Best Validation Accuracy：

93.09%

Best Epoch：

8

Best Validation Loss：

0.2067

Best Validation Loss Epoch：

1

Final Training Accuracy：

99.17%

Final Validation Accuracy：

92.41%

与 TL-01 对比

TL-01：

ImageNet Pretrained ResNet18 + Full Fine-tuning

Learning Rate：

5e-4

Best Validation Accuracy：

92.20%

TL-03：

ImageNet Pretrained ResNet18 + Full Fine-tuning

Learning Rate：

1e-4

Best Validation Accuracy：

93.09%

性能提升：

93.09% - 92.20% = 0.89%

降低 Learning Rate 后，
最佳验证集准确率提升了 0.89 个百分点。

与从零训练 Baseline 对比

Scratch Baseline：

ResNet18，weights=None

Best Validation Accuracy：

86.75%

TL-03：

ImageNet Pretrained ResNet18 + Full Fine-tuning

Best Validation Accuracy：

93.09%

性能提升：

93.09% - 86.75% = 6.34%

说明 ImageNet 预训练结合合适的微调学习率，
能够显著提升模型性能。

训练过程分析

模型在训练初期便取得了较高的验证集准确率。

Epoch 1：

Train Accuracy = 88.99%

Validation Accuracy = 92.55%

Epoch 3：

Train Accuracy = 98.03%

Validation Accuracy = 92.91%

Epoch 8：

Train Accuracy = 99.06%

Validation Accuracy = 93.09%

Epoch 8 达到最高验证集准确率 93.09%。

之后：

Epoch 9：

Validation Accuracy = 91.09%

Epoch 10：

Validation Accuracy = 92.41%

说明模型在训练后期出现一定程度的验证集波动。

过拟合分析

随着训练进行，
Training Accuracy 快速提升至接近 100%，
而 Validation Accuracy 提升相对有限。

例如 Epoch 8：

Training Accuracy：

99.06%

Validation Accuracy：

93.09%

训练集与验证集之间存在约 5.97 个百分点的差距。

因此模型仍然存在一定程度的过拟合。

但是相比 TL-01，
降低 Learning Rate 后模型取得了更高的最佳验证集准确率。

因此可以认为较小的 Learning Rate
在当前实验设置下更加适合 ImageNet 预训练模型的全量微调。

Validation Loss 与 Validation Accuracy

本实验中，
Best Validation Loss 与 Best Validation Accuracy
并未出现在同一个 Epoch。

Best Validation Loss：

0.2067

对应 Epoch：

1

Best Validation Accuracy：

93.09%

对应 Epoch：

8

这说明 CrossEntropyLoss 与 Accuracy 衡量的是不同方面。

Validation Loss 不仅考虑预测类别是否正确，
还与模型预测概率的置信程度有关。

因此最低 Validation Loss
并不一定对应最高 Validation Accuracy。

实验结论

在 ImageNet 预训练 ResNet18 全量微调的条件下，
将 Learning Rate 从 5e-4 降低至 1e-4 后，
最佳验证集准确率由 92.20% 提升至 93.09%。

性能提升：

0.89 个百分点。

说明在当前数据集和训练条件下，
较小的 Learning Rate 更适合对 ImageNet 预训练模型进行全量微调。

但是模型训练后期仍存在明显的过拟合和验证集波动，
因此后续还需要进一步进行错误分析，
研究模型主要在哪些类别上出现预测错误。

当前实验总结

Experiment

Best Val Acc

Baseline

86.75%

RandomHorizontalFlip

85.36%

RandomResizedCrop

85.57%

LR = 2e-3

85.64%

LR = 1e-3

85.43%

LR = 5e-4

86.75%

LR = 1e-4

83.26%

ColorJitter

83.18%

Normalize

86.00%

TL-02 Frozen Backbone

89.99%

TL-01 Full Fine-tuning, LR=5e-4

92.20%

TL-03 Full Fine-tuning, LR=1e-4

93.09%

目前最佳模型：

ImageNet Pretrained ResNet18 + Full Fine-tuning

Learning Rate：

1e-4

Best Validation Accuracy：

93.09%

Best Epoch：

8

下一步：

基于当前最佳模型进行 Confusion Matrix、
Classification Report 和错误样本分析，
进一步确定模型性能瓶颈。

Day17 Error Analysis：TL-03 错误样本与置信度分析

分析目的

对当前最佳模型 TL-03（ImageNet 预训练 ResNet18，Full Fine-tuning，
学习率 1e-4）的验证集错误样本进行进一步分析，重点研究
Glacier 与 Mountain 之间的分类混淆问题。

混淆矩阵结果

Glacier → Mountain：61
Mountain → Glacier：27

其中 Glacier → Mountain 是当前最主要的错误类型。

置信度分析

Glacier → Mountain：

错误数量：61

平均预测 Mountain 置信度：91.39%

平均真实 Glacier 置信度：7.50%

最大预测 Mountain 置信度：100%

最低预测 Mountain 置信度：60.78%

Mountain → Glacier：

错误数量：27

平均预测 Glacier 置信度：86.02%

平均真实 Mountain 置信度：9.80%

最大预测 Glacier 置信度：100%

最低预测 Glacier 置信度：51.78%

错误样本观察

对 Glacier → Mountain 错误样本进行可视化后发现：

部分 Glacier 样本具有明显的 Mountain 外观特征，例如山体、
山谷、湖泊和少量积雪，类别边界较为模糊。

部分样本具有明显的冰川特征，但模型仍然以较高置信度预测为 Mountain，
说明模型对 Glacier 特征的学习仍然不足。

Glacier → Mountain 的错误具有明显的不对称性，
说明模型存在一定的 Mountain 偏向。

数据集中 Glacier 类内部存在较大的视觉差异，同时与 Mountain
类存在较强的视觉重叠。

分析结论

当前模型的主要性能瓶颈集中在 Glacier 与 Mountain 的区分。

结合错误样本观察，推测较低输入分辨率可能导致部分冰川纹理、
雪冰结构以及局部空间信息损失。

因此下一阶段设计 TL-04 实验，尝试将输入图像尺寸从 150×150
提高到 224×224，其余训练条件保持不变，以验证更高输入分辨率
是否能够改善 Glacier 与 Mountain 的分类性能。

Day18 TL-03 vs TL-04：输入图像尺寸实验

1. 实验目的

在前面的迁移学习实验中，已经确定：

使用 ImageNet 预训练 ResNet18

对整个网络进行 Fine-tuning

学习率设置为 1e-4

在此基础上，本轮实验进一步研究输入图像尺寸对模型性能的影响。

本实验比较：

TL-03：150×150

TL-04：224×224

除输入图像尺寸外，其余主要实验条件保持一致，因此采用控制变量法分析输入分辨率的影响。

2. 实验设置

参数

TL-03

TL-04

Model

ResNet18

ResNet18

Pretrained

ImageNet

ImageNet

Fine-tuning

Full Fine-tuning

Full Fine-tuning

Image Size

150×150

224×224

Optimizer

Adam

Adam

Learning Rate

1e-4

1e-4

Batch Size

32

32

Epochs

10

10

Loss

CrossEntropyLoss

CrossEntropyLoss

Random Seed

42

42

本实验唯一改变的主要变量为输入图像尺寸。

3. 实验结果

TL-03：150×150

Best Validation Accuracy：93.20%

Best Validation Loss：0.2083

Final Train Accuracy：99.53%

Final Validation Accuracy：92.06%

Best Accuracy 出现在 Epoch 3

TL-04：224×224

Best Validation Accuracy：93.84%

Best Validation Loss：0.2071

Final Train Accuracy：99.27%

Final Validation Accuracy：92.98%

Best Accuracy 出现在 Epoch 7

4. 总体结果对比

指标

TL-03

TL-04

变化

Best Val Acc

93.20%

93.84%

+0.64 pp

Best Val Loss

0.2083

0.2071

-0.0012

Final Train Acc

99.53%

99.27%

-0.26 pp

Final Val Acc

92.06%

92.98%

+0.92 pp

错误样本数

191

173

-18

输入尺寸从 150×150 提高到 224×224 后，最佳验证集准确率提高了 0.64 个百分点。

验证集错误样本由 191 个下降至 173 个，减少 18 个。

5. 错误分析

为了进一步分析输入尺寸变化带来的影响，对两个模型的验证集预测错误进行了分析。

Glacier → Mountain

指标

TL-03

TL-04

错误数量

49

44

平均预测置信度

0.8383

0.8842

平均真实类别置信度

0.1439

0.1131

Glacier → Mountain 错误由 49 个下降至 44 个。

Mountain → Glacier

指标

TL-03

TL-04

错误数量

49

40

平均预测置信度

0.8364

0.8519

平均真实类别置信度

0.1350

0.1339

Mountain → Glacier 错误由 49 个下降至 40 个。

因此 Glacier 与 Mountain 两个类别之间的双向错误：

TL-03：49 + 49 = 98
TL-04：44 + 40 = 84
总共减少 14 个错误，相对减少约 14.3%。

其他类别错误分析

输入尺寸变化并没有使所有类别的错误都下降。

例如：

Buildings → Street：22 → 26
Street → Buildings：24 → 16

两者双向错误总数：

46 → 42

总体略有下降，但错误方向发生了重新分布。

另外：

Sea → Mountain：8 → 12

该错误反而有所增加。

这说明提高输入分辨率并不能解决所有类别之间的语义混淆。

对置信度结果的理解

一个值得注意的现象是，虽然 Glacier → Mountain 的错误数量从 49 降到了 44，但剩余错误样本的平均预测置信度却从 0.8383 提高到了 0.8842。

这说明 224×224 输入能够帮助模型纠正一部分错误，但对于仍然难以判断的样本，模型依然可能非常自信地做出错误预测。

因此，该问题并不仅仅是输入分辨率不足，还可能与以下因素有关：

Glacier 与 Mountain 类别本身具有较高的视觉相似性；
部分图像存在类别边界模糊的问题；
数据集中可能存在一定程度的标签噪声；
模型对某些视觉特征形成了系统性的类别偏差。

因此，不能简单认为继续提高分辨率就可以彻底解决该问题。

实验结论

本实验采用控制变量法研究输入图像尺寸对迁移学习 ResNet18 性能的影响。

将输入尺寸从 150×150 提高至 224×224 后：

Best Validation Accuracy 从 93.20% 提升至 93.84%；
验证集错误数量从 191 降至 173；
Glacier → Mountain 错误从 49 降至 44；
Mountain → Glacier 错误从 49 降至 40；
Glacier ↔ Mountain 双向错误从 98 降至 84。

实验表明，提高输入图像分辨率能够在一定程度上提升模型性能，并减少部分细粒度类别之间的混淆。

但是提升幅度有限，且部分类别的错误数量出现重新分布，同时错误样本仍然存在较高的预测置信度。因此，目前模型性能的主要瓶颈可能已经从单纯的输入分辨率问题，逐渐转向类别间视觉相似性、数据质量以及模型判别特征不足等问题。

当前最佳模型为：

TL-04
ResNet18 + ImageNet Pretrained
Full Fine-tuning
Learning Rate = 1e-4
Image Size = 224×224
Best Validation Accuracy = 93.84%
9. 当前阶段总结

目前实验路线：

Baseline
→ Learning Rate
→ Data Augmentation
→ Normalization
→ Transfer Learning
→ Frozen Backbone
→ Full Fine-tuning
→ Transfer Learning Learning Rate
→ Error Analysis
→ Input Resolution

当前最佳验证集准确率：

93.84%

当前最主要的错误类型：

Glacier ↔ Mountain

下一阶段应针对当前主要错误来源进行进一步实验，而不是继续无目的地调整输入尺寸或学习率。

Day 19：数据增强与学习率调度实验

1. 实验目的

在 TL-04 的基础上进一步研究模型的泛化能力。

TL-04 使用 ImageNet 预训练 ResNet18，在 224×224 输入尺寸、学习率 1e-4、Full Fine-tuning 的条件下取得了当前最佳验证集准确率 93.84%。

由于模型训练集准确率已经接近 99%，而验证集准确率仍存在一定波动，因此推测模型存在一定程度的过拟合或泛化能力不足。

本阶段分别尝试三种数据增强方法以及一种学习率调度方法，并采用控制变量原则，每次只改变一个因素。

2. 实验基准

基准模型：

模型：ImageNet 预训练 ResNet18

微调方式：Full Fine-tuning

输入尺寸：224×224

Batch Size：32

Learning Rate：1e-4

Optimizer：Adam

Loss：CrossEntropyLoss

Epochs：10

Random Seed：42

数据预处理：Resize + ToTensor + ImageNet Normalize

Best Val Acc：93.84%

3. TL-05：RandomHorizontalFlip

实验设置

在 TL-04 基础上，仅加入：

transforms.RandomHorizontalFlip(p=0.5)

其他训练参数保持不变。

实验结果
Best Val Acc：93.44%
Best Val Loss：0.2049
Best Val Acc 出现在 Epoch 6

与 TL-04 相比：

93.84% → 93.44%

下降 0.40 个百分点。

分析

RandomHorizontalFlip 没有提升模型在验证集上的分类性能。

虽然水平翻转通常不会改变自然场景的类别，但对于建筑、街道以及山地等场景，翻转可能会改变部分空间结构和视觉上下文。

本实验结果表明，在当前模型和数据集设置下，RandomHorizontalFlip 并没有带来明显的泛化收益。

结论

RandomHorizontalFlip 未能超过 TL-04，因此不作为当前最佳模型的增强策略。

4. TL-06：RandomResizedCrop
实验设置

在 TL-04 基础上，仅将训练集预处理修改为 RandomResizedCrop：

transforms.RandomResizedCrop(
    config.IMAGE_SIZE,
    scale=(0.8, 1.0)
)

其他训练参数保持不变。

实验结果
Best Val Acc：93.48%
Best Val Loss：0.2012
Best Val Acc 出现在 Epoch 9
Best Val Loss 出现在 Epoch 2

与 TL-04 相比：

93.84% → 93.48%

下降 0.36 个百分点。

分析

RandomResizedCrop 的 Best Val Loss 达到 0.2012，低于 TL-04 的 0.2071，但验证集准确率仍然低于 TL-04。

这说明损失函数下降并不一定意味着分类准确率同步提升。

从整体结果来看，RandomResizedCrop 没有改善当前模型的最终分类性能。

结论

RandomResizedCrop 未能超过 TL-04，因此暂不采用该增强策略。

5. TL-07：RandomAffine
实验设置

在 TL-04 基础上，仅加入轻度 RandomAffine：

transforms.RandomAffine(
    degrees=10,
    translate=(0.05, 0.05),
    scale=(0.95, 1.05)
)

其他训练参数保持不变。

实验结果
Best Val Acc：93.30%
Best Val Loss：0.2000
Best Val Acc 出现在 Epoch 4 和 Epoch 9
Best Val Loss 出现在 Epoch 3

与 TL-04 相比：

93.84% → 93.30%

下降 0.54 个百分点。

分析

RandomAffine 对图像进行了旋转、平移和尺度变化，但在当前数据集和模型设置下没有带来更好的验证集性能。

虽然 Best Val Loss 达到 0.2000，但准确率仍低于无增强模型，说明增加几何扰动并没有改善分类性能。

结论

RandomAffine 未能超过 TL-04，暂不采用。

6. TL-08：StepLR 学习率调度
实验目的

前面的训练结果显示，模型训练集准确率持续提高，但验证集准确率在后期出现明显波动。

因此尝试使用 StepLR，在训练过程中降低学习率，以观察是否能够改善后期泛化性能。

实验设置

仅增加：

scheduler = torch.optim.lr_scheduler.StepLR(
    optimizer,
    step_size=5,
    gamma=0.1
)

学习率变化：

Epoch 1～5：1e-4
Epoch 6～10：1e-5

其他参数与 TL-04 保持一致。

实验结果
Best Val Acc：93.44%
Best Val Loss：0.2130
Best Val Acc 出现在 Epoch 3

与 TL-04 相比：

93.84% → 93.44%

下降 0.40 个百分点。

分析

StepLR 没有提升验证集性能。

值得注意的是，模型在 Epoch 3 已经取得 93.44%的最高验证准确率，而降低学习率后验证集性能没有进一步提升，后期甚至出现明显下降。

因此，当前实验结果不支持“降低后期学习率可以改善模型泛化性能”的假设。

结论

StepLR 未能超过固定学习率的 TL-04，因此当前阶段继续使用固定学习率 1e-4。

7. 实验结果对比
实验	主要变化	Best Val Acc	Best Val Loss	相比 TL-04
TL-04	无增强，固定 LR	93.84%	0.2071	—
TL-05	RandomHorizontalFlip	93.44%	0.2049	-0.40 pp
TL-06	RandomResizedCrop	93.48%	0.2012	-0.36 pp
TL-07	RandomAffine	93.30%	0.2000	-0.54 pp
TL-08	StepLR	93.44%	0.2130	-0.40 pp
8. 阶段性结论

本阶段分别尝试了 RandomHorizontalFlip、RandomResizedCrop、RandomAffine 和 StepLR。

四种策略均未超过 TL-04 的 93.84% 验证集准确率。

其中 RandomResizedCrop 和 RandomAffine 虽然取得了较低的 Best Val Loss，但验证集准确率仍低于 TL-04，说明单独观察 Loss 并不能判断模型分类性能是否得到提升。

综合实验结果，目前最优模型仍然是：

ImageNet 预训练 ResNet18 + Full Fine-tuning + 224×224 + Adam + LR=1e-4

Best Val Acc：

93.84%

因此，当前阶段不再继续无目的地堆叠常规数据增强，而是将重点转向模型错误分析、泛化问题以及针对主要错误类别的进一步优化


## TL-09：Label Smoothing 实验

### 实验动机

前面的实验表明，TL-04 已经取得 93.84% 的最佳验证集准确率，但训练过程中模型训练集准确率不断提高，后期达到接近 99%，而验证集准确率出现一定波动。

因此推测模型存在一定程度的过拟合问题。

前面尝试的 RandomHorizontalFlip、RandomResizedCrop、RandomAffine 和 StepLR 均没有超过 TL-04，因此本实验尝试使用 Label Smoothing 作为正则化方法，降低模型对训练标签的过度自信，从而改善模型的泛化能力。

---

### 实验设置

在 TL-04 的基础上，仅修改损失函数：

```python
criterion = nn.CrossEntropyLoss(label_smoothing=0.1)

其他实验条件保持不变：

Model：ImageNet 预训练 ResNet18
Fine-tuning：Full Fine-tuning
Input Size：224×224
Optimizer：Adam
Learning Rate：1e-4
Batch Size：32
Epochs：10
Random Seed：42
Data Augmentation：无
Normalization：ImageNet Normalize
Label Smoothing：0.1

本实验仅改变 Label Smoothing，遵循控制变量原则。

实验结果
Epoch	Train Loss	Train Acc	Val Loss	Val Acc
1	0.6638	89.93%	0.5959	92.45%
2	0.5273	96.58%	0.6045	92.27%
3	0.4765	99.01%	0.5885	93.48%
4	0.4549	99.71%	0.5716	94.01%
5	0.4448	99.80%	0.5680	93.77%
6	0.4436	99.83%	0.5671	94.05%
7	0.4377	99.90%	0.5624	94.12%
8	0.4355	99.90%	0.5663	93.91%
9	0.4358	99.88%	0.5856	93.20%
10	0.4422	99.66%	0.5893	93.12%

最佳验证集准确率：

94.12%，Epoch 7

与 TL-04 对比
指标	TL-04	TL-09
Label Smoothing	0	0.1
Best Val Acc	93.84%	94.12%
Macro Precision	0.9390	0.9417
Macro Recall	0.9381	0.9411
Macro F1	0.9384	0.9413
Total Errors	173	165

验证集准确率：

93.84% → 94.12%

提升：

+0.28 个百分点

验证集错误数量：

173 → 165

减少：

8 个错误

因此，Label Smoothing 是目前所有优化实验中第一个超过 TL-04 的方法。

训练过程分析

加入 Label Smoothing 后，训练准确率仍然快速提升，并在 Epoch 7 达到 99.90%。

但是验证集准确率没有随着训练准确率持续提高，而是在 Epoch 7 达到最高的 94.12% 后开始下降：

Epoch 7：94.12%
Epoch 8：93.91%
Epoch 9：93.20%
Epoch 10：93.12%

说明模型后期仍然存在一定的过拟合现象。

不过，与 TL-04 相比，Label Smoothing 使模型取得了更高的最佳验证集准确率，因此对模型泛化能力产生了一定的改善。

错误分析

对 TL-09 的最佳模型进行混淆矩阵和错误分析。

总错误数：

165

主要错误类型：

Mountain → Glacier：51
Glacier → Mountain：35
Buildings → Street：24
Street → Buildings：17
Sea → Mountain：8
Sea → Glacier：7

其中 Glacier 与 Mountain 仍然是最主要的混淆类别：

Glacier → Mountain：35

Mountain → Glacier：51

双向混淆共：

86

与 TL-04 的 84 次相比，Glacier/Mountain 双向混淆并没有减少。

因此，Label Smoothing 提高了整体分类性能，但没有解决 Glacier 与 Mountain 之间的主要类别边界问题。

置信度分析

TL-04 中：

Glacier → Mountain 平均预测置信度：0.8842
Mountain → Glacier 平均预测置信度：0.8519

TL-09 中：

Glacier → Mountain 平均预测置信度：0.7125
Mountain → Glacier 平均预测置信度：0.7115

可以看到，加入 Label Smoothing 后，模型在这些错误样本上的预测置信度明显降低。

这说明 Label Smoothing 在一定程度上降低了模型对错误预测的过度自信，使模型的预测分布更加平滑。

但是，由于 Glacier/Mountain 的错误数量没有明显减少，因此 Label Smoothing 主要改善的是模型的预测置信度和整体泛化性能，而不是直接解决这两个类别的视觉区分问题。

结论

Label Smoothing = 0.1 在当前实验设置下取得了 94.12% 的最佳验证集准确率，相比 TL-04 的 93.84% 提升 0.28 个百分点，同时 Macro F1 从 0.9384 提升至 0.9413。

因此，Label Smoothing 是目前最有效的优化策略，并将 TL-09 作为当前最佳模型。

但错误分析表明，Glacier 与 Mountain 之间的混淆仍然是模型的主要错误来源，说明当前性能瓶颈不仅来自模型过拟合，还与类别之间较高的视觉相似性以及数据集本身的类别边界有关。

## 最终模型选择

TL-10 的 Weight Decay 实验取得 93.41%的最佳验证集准确率，未超过 TL-09 的 94.12%。

因此停止继续进行常规超参数搜索，并将 TL-09 作为当前最终候选模型。

最终模型配置：

- Model：ImageNet 预训练 ResNet18
- Fine-tuning：Full Fine-tuning
- Input Size：224×224
- Optimizer：Adam
- Learning Rate：1e-4
- Batch Size：32
- Label Smoothing：0.1
- Epochs：10
- Best Epoch：7
- Best Validation Accuracy：94.12%
- Macro F1：0.9413

与最佳 Scratch 模型 86.75% 相比，最终验证集准确率提升了 7.37 个百分点。

错误分析表明，当前模型的主要错误仍集中在 Glacier 与 Mountain 类别之间。Label Smoothing 能够降低错误预测的平均置信度，但没有减少这两个类别之间的双向混淆，因此该问题可能与类别视觉相似性和数据集本身的类别边界有关。

至此，本项目的模型训练与优化实验阶段结束，后续不再进行无目的的超参数搜索，转入独立测试集评估和项目最终整理阶段。


## Day 20：独立 Test Set 最终评估

### 1. 评估目的

前面的模型优化均基于训练集和验证集完成。

为了获得更加客观的最终性能，本阶段使用独立的 Test Set
对最终候选模型 TL-09 进行一次最终评估。

Test Set 不参与模型训练、超参数选择和模型选择，
因此仅用于评价最终模型的泛化能力。

本阶段不再进行模型参数调整。

### 2. 最终模型

最终选择：

- Model：ImageNet 预训练 ResNet18
- Fine-tuning：Full Fine-tuning
- Input Size：224×224
- Optimizer：Adam
- Learning Rate：1e-4
- Batch Size：32
- Label Smoothing：0.1
- Epochs：10
- Best Epoch：7
- Random Seed：42

模型权重：

```text
checkpoints/lr_tl_resnet18_lr1e-4_img224_labelsmooth_best.pth

3. Test Set

Test Set：

3000 张图像。

类别：

buildings

forest

glacier

mountain

sea

street

测试过程中使用与最终模型一致的 224×224 输入尺寸和
ImageNet Normalize。

Test DataLoader 使用：

shuffle = False

测试过程中不进行数据增强。

4. 最终 Test Set 结果

Test Accuracy：

94.27%

Macro Precision：

0.9436

Macro Recall：

0.9436

Macro F1：

0.9435

Weighted F1：

0.9425

总测试样本：

3000

5. 各类别测试结果

Class

Precision

Recall

F1-score

Support

buildings

0.9481

0.9199

0.9338

437

forest

0.9854

1.0000

0.9927

474

glacier

0.9106

0.9024

0.9064

553

mountain

0.9168

0.9029

0.9098

525

sea

0.9653

0.9804

0.9728

510

street

0.9355

0.9561

0.9457

501

其中 Forest 类别表现最好：

F1-score：

99.27%

Recall：

100.00%

说明 Test Set 中 474 张 Forest 图像全部被正确识别。

Glacier 和 Mountain 的 F1-score 相对较低，
分别为 90.64% 和 90.98%，
仍然是当前模型较难区分的类别。

6. Test Set 混淆矩阵

[[402   1   0   0   2  32]
 [  0 474   0   0   0   0]
 [  1   4 499  38  11   0]
 [  1   1  45 474   3   1]
 [  2   1   4   3 500   0]
 [ 18   0   0   2   2 479]]

主要错误：

Glacier → Mountain：38

Mountain → Glacier：45

Buildings → Street：32

Street → Buildings：18

其中 Glacier 与 Mountain 的双向混淆：

38 + 45 = 83

仍然是 Test Set 中最主要的错误来源。

Buildings 与 Street 的双向混淆：

32 + 18 = 50

是第二个比较明显的错误来源。

7. Validation 与 Test 对比

指标

Validation

Test

Samples

2807

3000

Accuracy

94.12%

94.27%

Macro Precision

0.9417

0.9436

Macro Recall

0.9411

0.9436

Macro F1

0.9413

0.9435

Weighted F1

0.9413

0.9425

Test Accuracy 与 Validation Accuracy 的差异：

94.27% - 94.12% = 0.15 个百分点

两者非常接近。

这说明最终模型在独立 Test Set 上没有出现明显的性能下降，
具有较稳定的泛化能力。

需要注意的是，Test Set 略高于 Validation Set
并不意味着模型在测试集上“变得更好”，
这种小幅差异可以来自不同数据子集的样本分布差异。

8. 与 Scratch Baseline 对比

最佳 Scratch ResNet18：

Best Validation Accuracy：

86.75%

最终 TL-09：

Test Accuracy：

94.27%

差异：

94.27% - 86.75% = 7.52 个百分点

说明 ImageNet 预训练、Full Fine-tuning、
224×224 输入以及 Label Smoothing 等最终方案
相较于从零训练的 Baseline 获得了明显的性能提升。

严格来说，这里比较的是 Scratch 的最佳 Validation Accuracy
和最终模型的独立 Test Accuracy，因此该差值用于展示整体性能提升，
不能视为完全同条件的独立 Test 对比。

9. 最终错误分析

Test Set 的错误模式与之前 Validation Set 的分析基本一致。

主要错误集中在：

Glacier ↔ Mountain

Buildings ↔ Street

Glacier 与 Mountain 的双向错误共 83 个，
说明这两个类别仍然具有较高的视觉相似性。

结合前面的错误样本分析，
当前模型的主要性能瓶颈可能来自：

类别之间较高的视觉相似性；

部分图像类别边界较为模糊；

数据集中可能存在一定程度的标签噪声；

模型对细粒度视觉特征的区分能力仍有限。

因此，当前阶段继续进行简单的学习率或常规数据增强调整，
预计难以解决这一核心问题。

10. 最终结论

最终模型 TL-09 在独立 Test Set 上取得：

Test Accuracy = 94.27%

Macro F1 = 0.9435

Validation Accuracy：

94.12%

Test Accuracy：

94.27%

两者仅相差 0.15 个百分点，
说明模型具有较稳定的泛化能力。

综合前面的实验结果：

Scratch ResNet18：86.75% Best Val Acc

ImageNet Pretrained Full Fine-tuning：92.20%

降低 Learning Rate：93.20%

输入尺寸提高至 224×224：93.84%

Label Smoothing：94.12%

Final Test：94.27%

其中 Label Smoothing 是最终验证集表现最好的优化策略。

至此，本项目的模型训练、超参数实验和独立测试均已完成。

后续不再进行常规模型调参，
进入项目最终整理阶段，包括实验记录、README、
结果图片、代码结构和 Git 版本管理。

Day 20 阶段总结

最终模型：

ImageNet Pretrained ResNet18 + Full Fine-tuning + 224×224 + Adam + LR=1e-4 + Label Smoothing=0.1

最终 Test Accuracy：

94.27%

最终 Test Macro F1：

0.9435

当前主要错误：

Glacier ↔ Mountain

项目核心实验阶段至此结束。

## 困难样本挖掘与加权采样（实施记录）

### 实验目的

TL-09 在 2,807 张验证图像上错分 165 张，其中 glacier 与 mountain 双向混淆 86 张，buildings 与 street 双向混淆 41 张。两组共占 76.97%。本阶段检查提高困难样本的相对采样概率能否减少这些错误，同时观察整体准确率和 Macro F1。

### 实现方法

沿用项目的训练与验证划分。只对训练集分三折，用训练子集的索引把折内位置映射回 ImageFolder。每折重新加载 ImageNet ResNet18，替换六分类层，全量微调 3 轮，再预测本折留出样本。每张训练图像只获得一次折外预测。原验证集只用于后续训练评估，不使用测试集调参。

固定 224×224、ImageNet 标准化、Adam、学习率 1e-4、批量 32、标签平滑 0.1。记录真实类别概率、前两名概率差及普通负对数似然 NLL。NLL 用来排序，与训练时的平滑交叉熵分开记录。

两组目标类别中，双向误判或预测正确但第二名为对应易混类别且概率差不超过 0.15 的样本进入复核表。0.15 是初始筛选阈值。仅人工确认标签可靠的困难样本提高权重。疑似错标和边界不清的样本保留普通权重。

### 运行步骤

在项目根目录激活 DL 环境后依次执行。

```powershell
python -m scripts.mine_hard_samples check
python -m scripts.mine_hard_samples mine
```

先确认覆盖 11227 张且排除 2807 张验证图像。输出位于 outputs/hard_examples/oof01/。对照 TRAIN_DIR 下的相对路径查看原图，在 review.csv 的 decision 列填 approve 或 skip，空白按普通权重处理。请保留表头和路径，保存为 UTF-8 CSV。没有通过复核的样本时停止加权实验。

```powershell
python -m scripts.mine_hard_samples train --weight 1
python -m scripts.mine_hard_samples train --weight 2
```

两组使用相同复核表，均有放回采样，每轮抽取与训练集等量的样本，训练 10 轮。权重 2 表示相对抽取概率为普通样本的两倍。1 倍组用于控制采样方式变化，与原 TL-09 的无放回打乱存在差别。可选 3 倍组。每组单独保存 sampling.csv、history.csv、best.json、best.pth，按最高验证准确率选模型。重复实验请在 mine 和 train 命令后使用相同的新参数 --run oof02，避免覆盖。

### 实验状态

已编写流程。真实数据训练、人工复核与效果评估待完成。比较各组最佳轮次的验证准确率、Macro F1 和四个方向的混淆数，再更新 experiments/experiment_log.csv。暂不宣称性能提升。


## Hard Example Mining — OOF Prediction

### 实验目的

针对 TL-09 模型中较为明显的 Glacier/Mountain
和 Buildings/Street 分类混淆问题，使用 OOF
折外预测挖掘训练集中的困难样本。

### 实验设置

- Model：ImageNet Pretrained ResNet18
- Input Size：224 × 224
- Optimizer：Adam
- Learning Rate：1e-4
- Batch Size：32
- Label Smoothing：0.1
- Stratified K-Fold：3
- Epochs per Fold：3
- Margin Threshold：0.15

### OOF 实验结果

| Fold | Samples | Accuracy |
|---|---:|---:|
| Fold 1 | 3743 | 93.64% |
| Fold 2 | 3742 | 93.59% |
| Fold 3 | 3742 | 93.40% |
| Overall | 11227 | 93.54% |

### 困难样本挖掘结果

| Class | Pair Error | Small Margin | Total |
|---|---:|---:|---:|
| glacier | 194 | 39 | 233 |
| mountain | 152 | 36 | 188 |
| buildings | 96 | 29 | 125 |
| street | 89 | 20 | 109 |
| Total | 531 | 124 | 655 |

共筛选出655张困难样本候选，
占训练集的5.83%。

其中53张样本的预测置信度达到或超过90%。

### 实验分析

OOF共发现725张预测错误的图片。

Glacier/Mountain与Buildings/Street
两组类别的双向混淆共531张，
占全部预测错误的73.24%。

这一结果与TL-09验证集和测试集中的
主要错误分布基本一致。

### 下一步

1. 开发困难样本人工复核工具。
2. 检查疑似错误标签。
3. 筛选标注正确的困难样本。
4. 使用WeightedRandomSampler开展加权采样实验。
5. 对比验证集Accuracy、Macro F1及类别混淆数量。


### 困难样本人工复核（oof01）

共 655 张候选。待复核 0   确认加权 391   跳过 111   疑似错标 153。

逐张对照训练原图判断标签是否可靠。仅确认的困难样本进入加权集合，疑似错标单独记录，维持普通采样权重。复核数量不能说明模型性能提升。

### 各类别困难样本复核分析

| Class | Total | Approve | Skip | Suspect |
|---|---:|---:|---:|---:|
| buildings | 125 | 104 | 18 | 3 |
| glacier | 233 | 95 | 30 | 108 |
| mountain | 188 | 160 | 19 | 9 |
| street | 109 | 32 | 44 | 33 |
| Total | 655 | 391 | 111 | 153 |

### 分析结论

最终确认391张困难样本，占训练集的3.48%。

其中Mountain类别确认加权样本最多，共160张。

Glacier类别的233张候选样本中，
有108张被标记为疑似错误标签，占46.35%。

该比例仅反映困难候选样本中的标签质量情况，
不能直接代表整个类别的错误标注率。

### 后续实验设计

保持TL-09主要训练参数不变。

HE-01：等权有放回采样。
HE-02：困难样本采样权重设置为2。
HE-03：困难样本采样权重设置为3。

疑似错误标注样本暂时保持普通采样权重，
避免同时引入数据清洗和困难样本加权两个变量。


## HE-01 WeightedRandomSampler Baseline

### 实验目的

在 TL-09 的基础上引入 WeightedRandomSampler，
将所有训练样本的采样权重设置为1。

研究有放回采样对模型性能的影响，
并为后续困难样本加权实验建立对照组。

### 实验设置

- Model：ImageNet Pretrained ResNet18
- Fine-Tuning：Full Fine-Tuning
- Image Size：224 × 224
- Optimizer：Adam
- Learning Rate：1e-4
- Batch Size：32
- Epochs：10
- Label Smoothing：0.1
- Random Seed：42
- Sampler：WeightedRandomSampler
- Replacement：True
- Hard Sample Weight：1

### 实验结果

- Best Validation Accuracy：94.41%
- Best Epoch：9
- Macro F1：0.9440
- Validation NLL：0.2584
- Final Training Accuracy：99.92%
- Final Validation Accuracy：94.16%

### 与 TL-09 对比

| Metric | TL-09 | HE-01 |
|---|---:|---:|
| Best Val Accuracy | 94.12% | 94.41% |
| Macro F1 | 0.9413 | 0.9440 |
| Glacier → Mountain | 35 | 41 |
| Mountain → Glacier | 51 | 39 |
| Buildings → Street | 24 | 17 |
| Street → Buildings | 17 | 23 |
| Target Errors | 127 | 120 |

### 实验分析

HE-01 相比 TL-09 验证准确率提高约0.29个百分点，
目标类别混淆数量减少7张。

等权有放回采样允许部分样本重复出现，
同时部分训练样本在单个Epoch内可能不会被抽取。

理论上，每轮训练中不同样本的覆盖率约为63.21%。

采样方式的变化会改变训练数据的实际组成，
进而影响模型参数更新过程。

当前结果仅来自单次训练，
尚不能确定性能提升是否具有稳定性。

### 实验结论

后续使用 HE-01 作为困难样本加权实验的主要对照组，
分别研究2倍和3倍采样权重对模型性能的影响。

重点关注整体准确率、Macro F1及目标类别混淆数量。


## HE-02 Hard Example Weighted Sampling (Weight=2)

### 实验目的

在 HE-01 等权有放回采样的基础上，
提高人工确认的困难样本在训练过程中的采样概率。

研究困难样本加权是否能够改善模型泛化能力，
以及是否能够减少特定类别之间的分类混淆。

### 实验设置

- Model：ImageNet Pretrained ResNet18
- Fine-Tuning：Full Fine-Tuning
- Image Size：224 × 224
- Optimizer：Adam
- Learning Rate：1e-4
- Batch Size：32
- Epochs：10
- Label Smoothing：0.1
- Random Seed：42
- Sampler：WeightedRandomSampler
- Replacement：True

### 样本权重设置

| Sample Type | Number | Weight |
|---|---:|---:|
| Hard Samples | 391 | 2 |
| Ambiguous Samples | 111 | 1 |
| Suspected Label Errors | 153 | 1 |
| Other Samples | 10572 | 1 |

困难样本的预期采样占比由3.48%提高至6.73%。

### 实验结果

- Best Validation Accuracy：94.58%
- Best Epoch：5
- Macro F1：0.9457
- Validation NLL：0.2491
- Training Accuracy at Best Epoch：99.74%
- Training Loss at Best Epoch：0.4496

### 与 HE-01 对比

| Metric | HE-01 | HE-02 |
|---|---:|---:|
| Best Val Accuracy | 94.41% | 94.58% |
| Macro F1 | 0.9440 | 0.9457 |
| Validation NLL | 0.2584 | 0.2491 |
| Total Errors | 157 | 152 |
| Target Errors | 120 | 114 |

### 重点类别混淆分析

| Error Type | HE-01 | HE-02 |
|---|---:|---:|
| Glacier → Mountain | 41 | 35 |
| Mountain → Glacier | 39 | 38 |
| Buildings → Street | 17 | 20 |
| Street → Buildings | 23 | 21 |

Glacier 与 Mountain 的双向错误数量
由80张下降至73张，减少8.75%。

Buildings 与 Street 的双向错误数量
由40张增加至41张，未观察到明显改善。

### 实验结论

在当前实验条件下，2倍困难样本加权取得了
更好的验证准确率、Macro F1和Validation NLL。

实验结果表明，适当提高困难样本的采样概率
可能有助于改善部分易混淆类别的分类能力。

由于当前仅进行了单次训练，
仍需考虑模型训练随机性对实验结果的影响。

### 下一步

开展HE-03实验，将困难样本权重提高至3，
研究进一步提高采样权重是否能够继续提升模型性能，
以及是否会产生过拟合或类别偏向问题。


## HE-03 Hard Example Weighted Sampling (Weight=3)

### 实验目的

在HE-02的基础上，将困难样本的采样权重
由2提高至3，研究进一步增加困难样本采样频率
是否能够继续改善模型的分类性能。

### 实验设置

- Model：ImageNet Pretrained ResNet18
- Fine-Tuning：Full Fine-Tuning
- Image Size：224 × 224
- Optimizer：Adam
- Learning Rate：1e-4
- Batch Size：32
- Epochs：10
- Label Smoothing：0.1
- Random Seed：42
- Sampler：WeightedRandomSampler
- Replacement：True
- Hard Sample Weight：3

### 样本权重设置

| Sample Type | Number | Weight |
|---|---:|---:|
| Hard Samples | 391 | 3 |
| Ambiguous Samples | 111 | 1 |
| Suspected Label Errors | 153 | 1 |
| Other Samples | 10572 | 1 |

困难样本的预期采样占比由HE-02的6.73%
提高至9.77%。

### 实验结果

- Best Validation Accuracy：94.05%
- Best Epoch：7
- Macro F1：0.9405
- Validation NLL：0.2639
- Training Accuracy at Best Epoch：99.85%
- Training Loss at Best Epoch：0.4395

### 与HE-02对比

| Metric | HE-02 | HE-03 |
|---|---:|---:|
| Best Val Accuracy | 94.58% | 94.05% |
| Macro F1 | 0.9457 | 0.9405 |
| Validation NLL | 0.2491 | 0.2639 |
| Total Errors | 152 | 167 |
| Target Errors | 114 | 125 |

### 重点类别混淆分析

| Error Type | HE-02 | HE-03 |
|---|---:|---:|
| Glacier → Mountain | 35 | 33 |
| Mountain → Glacier | 38 | 51 |
| Buildings → Street | 20 | 24 |
| Street → Buildings | 21 | 17 |

Glacier与Mountain之间的双向错误数量
由73张增加至84张。

Buildings与Street之间的双向错误数量
保持为41张。

### 实验分析

增加困难样本权重后，训练过程中困难样本
被重复采样的频率进一步提高。

过高的采样权重可能导致模型过度关注
少量困难样本，同时改变类别采样分布，
减少普通样本的训练机会。

与HE-02相比，HE-03的验证准确率下降
约0.53个百分点，Macro F1也出现下降。

### 实验结论

在当前实验条件下，将困难样本权重提高至3
未能进一步改善模型性能。

因此暂时选择权重为2的HE-02作为
困难样本优化阶段的最佳候选模型。


---

## Hard Example Mining 阶段总结

### 研究背景

原始TL-09模型的主要分类错误集中于
Glacier/Mountain和Buildings/Street。

为了改善模型对易混淆类别的区分能力，
本阶段采用困难样本挖掘与加权采样方法，
从训练数据质量和采样策略两个方面进行优化。

### 实验流程

1. 使用Stratified 3-Fold进行OOF预测。
2. 对11227张训练图片生成折外预测结果。
3. 根据预测错误类型和Prediction Margin筛选候选样本。
4. 对655张候选样本进行复核。
5. 最终确认391张困难样本。
6. 使用WeightedRandomSampler进行不同权重的对照实验。
7. 对比整体性能和易混淆类别的分类结果。

### 实验结果汇总

| Experiment | Weight | Val Acc | Macro F1 | Target Errors |
|---|---:|---:|---:|---:|
| TL-09 | 1 | 94.12% | 0.9413 | 127 |
| HE-01 | 1 | 94.41% | 0.9440 | 120 |
| HE-02 | 2 | 94.58% | 0.9457 | 114 |
| HE-03 | 3 | 94.05% | 0.9405 | 125 |

### 阶段性结论

1. OOF预测能够帮助发现训练集中的困难样本。

2. 人工复核能够帮助区分困难样本、
   类别模糊样本和疑似错误标注样本。

3. 在当前实验中，2倍困难样本加权
   取得了最佳验证集表现。

4. HE-02相比HE-01，Glacier与Mountain
   的双向混淆数量减少8.75%。

5. Buildings与Street之间的混淆
   未通过当前采样策略得到明显改善。

6. 进一步提高困难样本权重可能带来
   数据分布偏移和过拟合风险。

### 实验局限性

当前每组实验仅进行了一次训练，
尚未通过多个随机种子验证结果的稳定性。

疑似错误标签仍保留原始标签，
尚未开展独立的数据清洗实验。

HE-02目前的性能来自验证集，
尚未进行独立的泛化性能验证。