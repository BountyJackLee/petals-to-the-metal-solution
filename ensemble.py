# ensemble.py
"""四模型加权平均集成预测（含 TTA）。"""

import numpy as np
import pandas as pd
import torch
import timm
from tqdm import tqdm
import config
import data_loader

def load_model(weights_path):
    model = timm.create_model('efficientnet_b5', pretrained=False, num_classes=config.NUM_CLASSES)
    model.load_state_dict(torch.load(weights_path, map_location='cpu'))
    model = model.to(config.device)
    model.eval()
    return model

def ensemble_predict(model_paths, weights, test_loader, use_tta=True):
    num_samples = len(test_loader.dataset)
    num_classes = config.NUM_CLASSES
    ensemble_probs = np.zeros((num_samples, num_classes), dtype=np.float32)

    for i, path in enumerate(model_paths):
        print(f"Loading model {i+1}/{len(model_paths)}: {path}")
        model = load_model(path)
        all_probs = []
        with torch.no_grad():
            for imgs, _ in tqdm(test_loader, desc=f"Predicting model {i+1}"):
                imgs = imgs.to(config.device)
                outputs = model(imgs)
                probs = torch.softmax(outputs, dim=1).cpu().numpy()
                if use_tta:
                    imgs_flip = torch.flip(imgs, dims=[3])
                    outputs_flip = model(imgs_flip)
                    probs_flip = torch.softmax(outputs_flip, dim=1).cpu().numpy()
                    probs = (probs + probs_flip) / 2
                all_probs.append(probs)
        probs_model = np.concatenate(all_probs, axis=0)
        ensemble_probs += weights[i] * probs_model
        del model
        torch.cuda.empty_cache()

    final_preds = np.argmax(ensemble_probs, axis=1)
    return final_preds

if __name__ == '__main__':
    # 需要事先准备好 model_paths 和 weights
    # 这里给出示例
    import glob
    base_path = config.data_root
    test_files = sorted(glob.glob(os.path.join(base_path, 'test', '*.tfrec')))
    _, _, test_loader, _, _ = data_loader.get_data_loaders([], [], test_files)

    # 四个模型的权重路径（请根据实际修改）
    model_paths = [
        '/kaggle/input/best-model-seed42/best_model_seed42.pth',
        '/kaggle/input/best-model-seed200/best_model_seed200.pth',
        '/kaggle/input/best-model-seed300/best_model.pth',
        '/kaggle/input/best-model-seed400/best_model_seed400.pth'
    ]
    weights = [0.25, 0.25, 0.25, 0.25]  # 等权重

    preds = ensemble_predict(model_paths, weights, test_loader, use_tta=True)
    submission = pd.DataFrame({'id': test_loader.dataset.ids, 'label': preds})
    submission.to_csv('submission.csv', index=False)
    print("Submission saved.")
