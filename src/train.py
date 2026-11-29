import os
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from pathlib import Path
from tqdm import tqdm
import numpy as np
from sklearn.metrics import accuracy_score, roc_auc_score, f1_score

from src.dataset import DeepFakeDataset
from src.model import DeepFakeDetector

# Hyper-parameters
BATCH_SIZE = 4
NUM_EPOCHS = 10
LEARNING_RATE = 1e-4
FPS = 1
SAMPLE_RATE = 16000
MAX_FRAMES = 10

def get_device():
    if torch.cuda.is_available():
        return torch.device('cuda')
    elif torch.backends.mps.is_available():
        return torch.device('mps')
    return torch.device('cpu')

DEVICE = get_device()

def train_one_epoch(model, loader, criterion, optimizer):
    model.train()
    epoch_loss = 0.0
    all_preds = []
    all_labels = []
    for frames, audio, labels in tqdm(loader, desc='Training', leave=False):
        # frames: (B, N, C, H, W), audio: (B, 1, n_mels, T), labels: (B,)
        frames = frames.to(DEVICE)
        audio = audio.to(DEVICE)
        labels = labels.to(DEVICE)

        optimizer.zero_grad()
        outputs = model(frames, audio)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()

        epoch_loss += loss.item() * frames.size(0)
        preds = (outputs > 0.5).float()
        all_preds.extend(preds.detach().cpu().numpy())
        all_labels.extend(labels.detach().cpu().numpy())

    epoch_loss /= len(loader.dataset)
    acc = accuracy_score(all_labels, all_preds) if len(all_labels) > 0 else 0.0
    return epoch_loss, acc

def evaluate(model, loader, criterion):
    model.eval()
    epoch_loss = 0.0
    all_preds = []
    all_probs = []
    all_labels = []
    with torch.no_grad():
        for frames, audio, labels in tqdm(loader, desc='Eval', leave=False):
            frames = frames.to(DEVICE)
            audio = audio.to(DEVICE)
            labels = labels.to(DEVICE)
            outputs = model(frames, audio)
            loss = criterion(outputs, labels)
            epoch_loss += loss.item() * frames.size(0)
            probs = outputs.cpu().numpy()
            preds = (outputs > 0.5).float().cpu().numpy()
            all_probs.extend(np.atleast_1d(probs))
            all_preds.extend(np.atleast_1d(preds))
            all_labels.extend(np.atleast_1d(labels.cpu().numpy()))

    epoch_loss /= len(loader.dataset)
    acc = accuracy_score(all_labels, all_preds) if len(all_labels) > 0 else 0.0
    try:
        auc = roc_auc_score(all_labels, all_probs)
    except Exception:
        auc = 0.5
    f1 = f1_score(all_labels, all_preds, zero_division=0)
    return epoch_loss, acc, auc, f1

def main():
    train_root = Path('data/train')
    val_root = Path('data/val')

    if not train_root.exists() or len(list(train_root.glob('*/*.mp4'))) == 0:
        print("Dataset not found in data/train. Please ensure data is placed in data/train/real and data/train/fake.")
        return

    train_set = DeepFakeDataset(root_dir=train_root, fps=FPS, sample_rate=SAMPLE_RATE, max_frames=MAX_FRAMES)
    val_set = DeepFakeDataset(root_dir=val_root, fps=FPS, sample_rate=SAMPLE_RATE, max_frames=MAX_FRAMES)
    train_loader = DataLoader(train_set, batch_size=BATCH_SIZE, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_set, batch_size=BATCH_SIZE, shuffle=False, num_workers=0) if len(val_set) > 0 else train_loader

    print(f"Using device: {DEVICE}")
    print(f"Loaded {len(train_set)} training samples, {len(val_set)} validation samples.")

    model = DeepFakeDetector().to(DEVICE)
    criterion = nn.BCELoss()
    optimizer = optim.AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=1e-4)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=NUM_EPOCHS)

    os.makedirs('checkpoints', exist_ok=True)
    best_auc = 0.0

    for epoch in range(1, NUM_EPOCHS + 1):
        train_loss, train_acc = train_one_epoch(model, train_loader, criterion, optimizer)
        val_loss, val_acc, val_auc, val_f1 = evaluate(model, val_loader, criterion)
        scheduler.step()
        print(f"Epoch {epoch:02d}/{NUM_EPOCHS:02d} | Train Loss: {train_loss:.4f}, Acc: {train_acc:.4f} | Val Loss: {val_loss:.4f}, Acc: {val_acc:.4f}, AUC: {val_auc:.4f}, F1: {val_f1:.4f}")

        if val_auc >= best_auc:
            best_auc = val_auc
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'val_auc': val_auc,
            }, 'checkpoints/best_model.pt')
            print('  -> Saved checkpoint to checkpoints/best_model.pt')

if __name__ == '__main__':
    main()
