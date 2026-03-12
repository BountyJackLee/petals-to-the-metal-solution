# train.py
"""训练单个 EfficientNet-B5 模型，支持指定随机种子。"""

import os
import sys
import argparse
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.cuda.amp import autocast, GradScaler
from sklearn.metrics import f1_score
import timm
from tqdm import tqdm
import gc
import config
import data_loader

def set_seed(seed):
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

def get_scheduler(optimizer, num_warmup_steps, num_training_steps):
    def lr_lambda(current_step):
        if current_step < num_warmup_steps:
            return float(current_step) / float(max(1, num_warmup_steps))
        progress = float(current_step - num_warmup_steps) / float(max(1, num_training_steps - num_warmup_steps))
        return max(0.0, 0.5 * (1.0 + np.cos(np.pi * progress)))
    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)

def train_epoch(model, loader, criterion, optimizer, scheduler, scaler):
    model.train()
    running_loss = 0.0
    all_preds, all_labels = [], []
    for imgs, labels in tqdm(loader, desc="Training", leave=False):
        imgs = imgs.to(config.device)
        labels = labels.to(config.device)
        optimizer.zero_grad()
        with autocast():
            outputs = model(imgs)
            loss = criterion(outputs, labels)
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        scaler.step(optimizer)
        scaler.update()
        scheduler.step()
        running_loss += loss.item()
        preds = outputs.argmax(dim=1).cpu().numpy()
        all_preds.extend(preds)
        all_labels.extend(labels.cpu().numpy())
    avg_loss = running_loss / len(loader)
    f1 = f1_score(all_labels, all_preds, average='macro', zero_division=0)
    return avg_loss, f1

def val_epoch(model, loader, criterion):
    model.eval()
    running_loss = 0.0
    all_preds, all_labels = [], []
    with torch.no_grad():
        for imgs, labels in tqdm(loader, desc="Validating", leave=False):
            imgs = imgs.to(config.device)
            labels = labels.to(config.device)
            with autocast():
                outputs = model(imgs)
                loss = criterion(outputs, labels)
            running_loss += loss.item()
            preds = outputs.argmax(dim=1).cpu().numpy()
            all_preds.extend(preds)
            all_labels.extend(labels.cpu().numpy())
    avg_loss = running_loss / len(loader)
    f1 = f1_score(all_labels, all_preds, average='macro', zero_division=0)
    return avg_loss, f1

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--seed', type=int, required=True, help='Random seed for this run')
    parser.add_argument('--epochs', type=int, default=config.EPOCHS)
    parser.add_argument('--batch_size', type=int, default=config.BATCH_SIZE)
    args = parser.parse_args()

    set_seed(args.seed)
    print(f"Training with seed: {args.seed}")

    # 加载数据
    # 注意：实际使用时需要传入文件列表，这里简化：假设文件路径已知
    # 但在独立脚本中，需要动态获取文件列表。这里我们直接从 config 路径构建
    import glob
    base_path = config.data_root
    train_files = sorted(glob.glob(os.path.join(base_path, 'train', '*.tfrec')))
    val_files = sorted(glob.glob(os.path.join(base_path, 'val', '*.tfrec')))
    test_files = sorted(glob.glob(os.path.join(base_path, 'test', '*.tfrec')))

    train_loader, val_loader, _, num_train, num_val = data_loader.get_data_loaders(
        train_files, val_files, test_files
    )

    # 模型
    model = timm.create_model('efficientnet_b5', pretrained=True, num_classes=config.NUM_CLASSES)
    model = model.to(config.device)

    # 损失、优化器、调度器
    criterion = nn.CrossEntropyLoss(label_smoothing=config.LABEL_SMOOTHING)
    optimizer = optim.AdamW(model.parameters(), lr=args.learning_rate, weight_decay=config.WEIGHT_DECAY)
    total_steps = args.epochs * len(train_loader)
    warmup_steps = 1 * len(train_loader)
    scheduler = get_scheduler(optimizer, warmup_steps, total_steps)
    scaler = GradScaler()

    # 训练循环
    best_val_f1 = 0.0
    best_model_path = f"best_model_seed{args.seed}.pth"
    for epoch in range(args.epochs):
        train_loss, train_f1 = train_epoch(model, train_loader, criterion, optimizer, scheduler, scaler)
        val_loss, val_f1 = val_epoch(model, val_loader, criterion)
        print(f"Epoch {epoch+1:02d}/{args.epochs} | Train Loss: {train_loss:.4f} | Train F1: {train_f1:.4f} | Val Loss: {val_loss:.4f} | Val F1: {val_f1:.4f} | LR: {scheduler.get_last_lr()[0]:.6f}")
        if val_f1 > best_val_f1:
            best_val_f1 = val_f1
            torch.save(model.state_dict(), best_model_path)
            print(f"  -> Best model saved (F1={best_val_f1:.4f})")
    print(f"Training completed. Best Val F1: {best_val_f1:.4f}")

if __name__ == '__main__':
    # 为了在Kaggle notebook中直接调用，我们手动添加参数
    # 实际使用时可以通过命令行传参
    # 这里我们硬编码种子，或者通过循环调用
    pass
