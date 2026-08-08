"""项目的集中配置文件：日常使用只需要修改这里。"""

from pathlib import Path  # Path 用来拼接跨平台可用的文件路径。


# ==================== 项目路径 ====================
PROJECT_DIR = Path(__file__).resolve().parent  # 自动找到 mnist_from_scratch 项目根目录。
DATA_DIR = PROJECT_DIR / "data"  # MNIST 数据下载和读取目录。
MODEL_PATH = PROJECT_DIR / "artifacts" / "mnist_model.pt"  # 训练后模型的保存位置。


# ==================== 模型结构 ====================
HIDDEN_SIZE = 128  # 隐藏层神经元数量；越大容量越强，但计算量也越大。


# ==================== 训练参数 ====================
EPOCHS = 5  # 完整学习全部训练图片的次数。
BATCH_SIZE = 8  # 每次同时送入模型 8 张图片。
LEARNING_RATE = 0.1  # SGD 每次更新参数的步幅。
RANDOM_SEED = 42  # 固定随机种子，让模型初始化和训练结果尽量可以复现。
USE_FAKE_DATA = False  # True 只做快速流程检查；正式训练必须设为 False。
TRAIN_SAMPLE_COUNT = 64  # 训练集只使用连续 64 张图片；配合 BATCH_SIZE=8，每轮共 8 批。
TRAIN_IMAGE_INDEX = 0  # 从训练集中的第几张图片开始选取。


# ==================== 运行设备 ====================
FORCE_CPU = False  # True 强制使用 CPU；False 表示有 CUDA 时自动使用 GPU。


# ==================== 推理参数 ====================
IMAGE_PATH = None  # 例如 PROJECT_DIR / "my_digit.png"；None 表示使用 MNIST 测试图片。
INVERT_IMAGE = False  # 自定义图片为白底黑字时设为 True，黑底白字时保持 False。
TEST_INDEX = 0  # IMAGE_PATH 为 None 时，选择 MNIST 测试集中的第几张图片。
