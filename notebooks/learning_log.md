# Intel Image Classification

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
├── scripts/         # 脚本（train.py、predict.py等）
├── src/             # 源代码
│   ├── datasets/    # 数据读取（intel_dataset.py、transforms.py等）
│   ├── models/      # ResNet等模型
│   ├── engine/      # 训练与验证
│   └── utils/       # 工具函数
├── outputs/
│   ├── figures/     # 曲线、混淆矩阵
│   └── logs/        # TensorBoard日志
├── checkpoints/     # 模型权重
├── notebooks/       # 学习记录、实验Notebook
├── README.md
├── requirements.txt # 环境（别人只要：pip install -r requirements.    txt，所有依赖都会安装）
└── .gitignore       # 告诉Git哪些不要上传（模型、数据集、缓存、日志等）

