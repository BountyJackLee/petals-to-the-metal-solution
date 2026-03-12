# data_loader.py
"""数据加载模块：解析 TFRecord，构建 Dataset 和 DataLoader。"""

import os
import glob
import numpy as np
from PIL import Image
import io
import tensorflow as tf
import torch
from torch.utils.data import Dataset, DataLoader
import torchvision.transforms as transforms
import config

# 禁用 TensorFlow GPU 避免冲突
tf.config.set_visible_devices([], 'GPU')

# TFRecord 特征描述
FEATURE_DESCRIPTION = {
    'image': tf.io.FixedLenFeature([], tf.string),
    'class': tf.io.FixedLenFeature([], tf.int64),
    'id':    tf.io.FixedLenFeature([], tf.string),
}
FEATURE_DESCRIPTION_TEST = {
    'image': tf.io.FixedLenFeature([], tf.string),
    'id':    tf.io.FixedLenFeature([], tf.string),
}

def parse_tfrecord(example_proto, has_labels=True):
    """解析单条 TFRecord，返回图像字节、标签（若有）和 ID"""
    feature_desc = FEATURE_DESCRIPTION if has_labels else FEATURE_DESCRIPTION_TEST
    parsed = tf.io.parse_single_example(example_proto, feature_desc)
    image_bytes = parsed['image'].numpy()
    img_id = parsed['id'].numpy().decode('utf-8')
    if has_labels:
        label = int(parsed['class'].numpy())
        return image_bytes, label, img_id
    else:
        return image_bytes, img_id

def load_tfrec_files(file_list, has_labels=True):
    """将 TFRecord 文件列表中的所有图像加载到内存"""
    images, labels, ids = [], [], []
    for filepath in file_list:
        dataset = tf.data.TFRecordDataset(filepath)
        for raw in dataset:
            if has_labels:
                img_bytes, lbl, img_id = parse_tfrecord(raw, has_labels=True)
                images.append(img_bytes)
                labels.append(lbl)
                ids.append(img_id)
            else:
                img_bytes, img_id = parse_tfrecord(raw, has_labels=False)
                images.append(img_bytes)
                ids.append(img_id)
    if has_labels:
        return images, labels, ids
    else:
        return images, ids

# 数据预处理
train_transforms = transforms.Compose([
    transforms.RandomHorizontalFlip(),
    transforms.RandomVerticalFlip(),
    transforms.RandomRotation(config.TRAIN_TRANSFORMS['random_rotation']),
    transforms.ColorJitter(**config.TRAIN_TRANSFORMS['color_jitter']),
    transforms.RandomResizedCrop(config.IMG_SIZE, **config.TRAIN_TRANSFORMS['random_resized_crop']),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406],
                         std=[0.229, 0.224, 0.225]),
])

val_transforms = transforms.Compose([
    transforms.Resize((config.IMG_SIZE, config.IMG_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406],
                         std=[0.229, 0.224, 0.225]),
])

class FlowerDataset(Dataset):
    def __init__(self, images, labels=None, ids=None, transform=None):
        self.images = images
        self.labels = labels
        self.ids = ids
        self.transform = transform
    def __len__(self):
        return len(self.images)
    def __getitem__(self, idx):
        img = Image.open(io.BytesIO(self.images[idx])).convert("RGB")
        if self.transform:
            img = self.transform(img)
        if self.labels is not None:
            return img, self.labels[idx]
        return img, self.ids[idx]

def get_data_loaders(train_files, val_files, test_files):
    """返回 train_loader, val_loader, test_loader"""
    # 加载数据
    train_images, train_labels, _ = load_tfrec_files(train_files, has_labels=True)
    val_images, val_labels, _ = load_tfrec_files(val_files, has_labels=True)
    test_images, test_ids = load_tfrec_files(test_files, has_labels=False)

    # 创建 Dataset
    train_dataset = FlowerDataset(train_images, train_labels, transform=train_transforms)
    val_dataset = FlowerDataset(val_images, val_labels, transform=val_transforms)
    test_dataset = FlowerDataset(test_images, ids=test_ids, transform=val_transforms)

    # 加权采样器处理类别不平衡
    from collections import Counter
    counter = Counter(train_labels)
    class_weights = {cls: 1.0 / count for cls, count in counter.items()}
    sample_weights = [class_weights[l] for l in train_labels]
    sampler = torch.utils.data.WeightedRandomSampler(
        weights=sample_weights,
        num_samples=len(sample_weights),
        replacement=True
    )

    train_loader = DataLoader(train_dataset, batch_size=config.BATCH_SIZE, sampler=sampler,
                              num_workers=2, pin_memory=True)
    val_loader = DataLoader(val_dataset, batch_size=config.BATCH_SIZE, shuffle=False,
                            num_workers=2, pin_memory=True)
    test_loader = DataLoader(test_dataset, batch_size=config.BATCH_SIZE, shuffle=False,
                             num_workers=2, pin_memory=True)
    return train_loader, val_loader, test_loader, len(train_labels), len(val_labels)
