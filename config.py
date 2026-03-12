# config.py
"""项目配置文件，包含所有可调整的超参数。"""

import torch

# 数据集路径（Kaggle 环境自动检测）
import os
import glob
INPUT_DIR = '/kaggle/input/'
data_root = glob.glob(os.path.join(INPUT_DIR, '**', 'tfrecords-jpeg-512x512'), recursive=True)[0]

# 图像尺寸与类别数
IMG_SIZE = 384          # EfficientNet-B5 常用尺寸
NUM_CLASSES = 104

# 训练参数
BATCH_SIZE = 32         # 根据显存调整
EPOCHS = 20
LEARNING_RATE = 1e-4
WEIGHT_DECAY = 1e-4
LABEL_SMOOTHING = 0.1

# 数据增强（训练集）
TRAIN_TRANSFORMS = {
    'random_horizontal_flip': True,
    'random_vertical_flip': True,
    'random_rotation': 30,
    'color_jitter': {'brightness': 0.2, 'contrast': 0.2, 'saturation': 0.2, 'hue': 0.1},
    'random_resized_crop': {'scale': (0.7, 1.0)}
}

# 设备
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
