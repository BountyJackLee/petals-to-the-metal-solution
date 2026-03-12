# Petals to the Metal - Flower Classification on TPU

## 项目简介
Kaggle 竞赛 [Petals to the Metal](https://www.kaggle.com/c/petals-to-the-metal) 解决方案，使用 EfficientNet-B5 多模型集成，最终公共榜得分 0.96484，排名前 15%。

## 环境配置
- Python 3.10
- PyTorch 2.0+
- torchvision
- timm 0.9.0
- TensorFlow（仅用于 TFRecord 解析）
- 其他依赖见 `requirements.txt`

## 数据准备
数据集为 `tpu-getting-started`，包含 512x512 的 TFRecord 文件。代码自动检测路径并加载。

## 模型训练
我们训练了四个不同随机种子的 EfficientNet-B5 模型（seed42, 200, 300, 400），每个模型训练 20 epoch，使用：
- 优化器：AdamW (lr=1e-4, weight_decay=1e-4)
- 损失函数：CrossEntropyLoss (label_smoothing=0.1)
- 学习率调度：余弦退火 + 1 epoch warmup
- 数据增强：随机水平/垂直翻转、随机旋转、色彩抖动、随机裁剪
- 混合精度训练
- 早停 (patience=8) 和模型保存

训练脚本 `train.py` 接受 `--seed` 参数，可分别运行四个种子。

## 模型集成
四个模型进行加权平均集成（等权重），预测时使用水平翻转 TTA。集成脚本 `ensemble.py` 加载四个权重并生成提交文件。

## 结果
- 最佳单模型验证 F1: 0.9707 (seed300)
- 集成公共榜得分：0.96484
- 排名：前 15%

## 如何使用
1. 安装依赖：`pip install -r requirements.txt`
2. 下载数据集并解压到相应位置，或使用 Kaggle API。
3. 训练模型：`python train.py --seed 42` （对 42,200,300,400 分别执行）
4. 集成预测：修改 `ensemble.py` 中的模型路径，运行 `python ensemble.py` 生成 `submission.csv`。

## 文件结构
- `config.py` - 配置文件
- `data_loader.py` - 数据加载模块
- `train.py` - 训练脚本
- `ensemble.py` - 集成预测脚本
- `requirements.txt` - 依赖列表
- `README.md` - 项目说明

## LICENSE
MIT
