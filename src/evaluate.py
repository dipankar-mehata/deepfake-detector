import os
import torch
from torch.utils.data import DataLoader
from pathlib import Path
import numpy as np
from tqdm import tqdm
from sklearn.metrics import accuracy_score, roc_auc_score, f1_score
import argparse

from src.dataset import DeepFakeDataset
from src.model import DeepFakeDetector

def get_device():
    if torch.cuda.is_available():
        return torch.device('cuda')
    elif torch.backends.mps.is_available():
        return torch.device('mps')
    return torch.device('cpu')

DEVICE = get_device()

def evaluate_model(model_path, data_root, fps=1, sample_rate=16000, batch_size=4, max_frames=10):
    test_set = DeepFakeDataset(root_dir=data_root, fps=fps, sample_rate=sample_rate, max_frames=max_frames)
    if len(test_set) == 0:
        print(f"No test samples found in {data_root}.")
        return

    test_loader = DataLoader(test_set, batch_size=batch_size, shuffle=False, num_workers=0)
    model = DeepFakeDetector(pretrained=False).to(DEVICE)
    checkpoint = torch.load(model_path, map_location=DEVICE)
    model.load_state_dict(checkpoint['model_state_dict'])
    model.eval()

    all_preds = []
    all_probs = []
    all_labels = []

    with torch.no_grad():
        for frames, audio, labels in tqdm(test_loader, desc='Test'):
            frames = frames.to(DEVICE)
            audio = audio.to(DEVICE)
            outputs = model(frames, audio)
            probs = outputs.cpu().numpy()
            preds = (outputs > 0.5).float().cpu().numpy()
            all_probs.extend(np.atleast_1d(probs))
            all_preds.extend(np.atleast_1d(preds))
            all_labels.extend(np.atleast_1d(labels.cpu().numpy()))

    acc = accuracy_score(all_labels, all_preds)
    try:
        auc = roc_auc_score(all_labels, all_probs)
    except Exception:
        auc = 0.5
    f1 = f1_score(all_labels, all_preds, zero_division=0)

    print("\n--- Evaluation Results ---")
    print(f'Test Accuracy : {acc:.4f}')
    print(f'Test AUC      : {auc:.4f}')
    print(f'Test F1-Score : {f1:.4f}')

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluate DeepFake Detector")
    parser.add_argument('model_path', help='Path to saved checkpoint')
    parser.add_argument('data_root', help='Root directory of test data (containing real/ and fake/)')
    parser.add_argument('--fps', type=int, default=1)
    parser.add_argument('--max_frames', type=int, default=10)
    args = parser.parse_args()
    evaluate_model(args.model_path, args.data_root, fps=args.fps, max_frames=args.max_frames)
