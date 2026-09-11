# 数据
TRAIN_DIR = r"D:\AI_Projects\datasets\Intel\seg_train\seg_train"
TEST_DIR = r"D:\AI_Projects\datasets\Intel\seg_test\seg_test"

# 图像
IMAGE_SIZE = 224

# 模型
NUM_CLASSES = 6
RANDOM_SEED = 42

# 训练
BATCH_SIZE = 32
LEARNING_RATE = 1e-4
NUM_EPOCHS = 10
EXPERIMENT_NAME = "tl_resnet18_lr1e-4_img224_labelsmooth"
# 保存
CHECKPOINT_DIR = "checkpoints"
