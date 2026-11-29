import os
import torch
from torch.utils.data import Dataset, DataLoader
from pathlib import Path
import numpy as np
import cv2
import torchaudio.transforms as T
from src.data_loader import load_video

def compute_log_mel_spectrogram(audio_np, sample_rate=16000, n_mels=64, n_fft=400, hop_length=160, max_duration=4.0):
    """
    Converts 1D audio waveform numpy array into a normalized log-mel spectrogram tensor.
    Returns tensor of shape (1, n_mels, time_steps).
    """
    target_samples = int(sample_rate * max_duration)
    if len(audio_np) == 0:
        waveform = torch.zeros(1, target_samples)
    else:
        waveform = torch.from_numpy(audio_np).float().unsqueeze(0)  # (1, T)
        if waveform.shape[1] > target_samples:
            waveform = waveform[:, :target_samples]
        else:
            pad = target_samples - waveform.shape[1]
            waveform = torch.nn.functional.pad(waveform, (0, pad))

    mel_transform = T.MelSpectrogram(sample_rate=sample_rate, n_fft=n_fft, hop_length=hop_length, n_mels=n_mels)
    amp_to_db = T.AmplitudeToDB()
    spec = amp_to_db(mel_transform(waveform))  # (1, n_mels, time_steps)
    return spec

class DeepFakeDataset(Dataset):
    """Dataset for deepfake detection loading video frames and extracting log-mel audio spectrograms.
    Expected directory layout:
        root_dir/
            real/
                *.mp4
            fake/
                *.mp4
    """
    def __init__(self, root_dir, fps=1, sample_rate=16000, max_frames=10, transform=None):
        self.root = Path(root_dir)
        self.fps = fps
        self.sample_rate = sample_rate
        self.max_frames = max_frames
        self.transform = transform
        self.samples = []
        for label, subdir in enumerate(["real", "fake"]):
            category_dir = self.root / subdir
            if category_dir.exists():
                for video_path in category_dir.glob("*.mp4"):
                    self.samples.append((video_path, label))

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        video_path, label = self.samples[idx]
        frames, audio = load_video(video_path, fps=self.fps, sample_rate=self.sample_rate)

        # Convert frames list to tensor (N, C, H, W)
        frame_tensors = []
        for f in frames:
            img = cv2.resize(f, (224, 224))
            img = torch.from_numpy(img).permute(2, 0, 1).float() / 255.0
            frame_tensors.append(img)

        if len(frame_tensors) == 0:
            frame_tensors = [torch.zeros(3, 224, 224)]

        # Enforce consistent frame length across batches
        if len(frame_tensors) > self.max_frames:
            frame_tensors = frame_tensors[:self.max_frames]
        elif len(frame_tensors) < self.max_frames:
            last_frame = frame_tensors[-1]
            while len(frame_tensors) < self.max_frames:
                frame_tensors.append(last_frame.clone())

        frames_tensor = torch.stack(frame_tensors)  # (N, C, H, W)
        audio_spec = compute_log_mel_spectrogram(audio, sample_rate=self.sample_rate)  # (1, n_mels, T)

        if self.transform:
            frames_tensor = self.transform(frames_tensor)

        return frames_tensor, audio_spec, torch.tensor(label, dtype=torch.float32)

if __name__ == "__main__":
    ds = DeepFakeDataset(root_dir="data", fps=1)
    if len(ds) > 0:
        dl = DataLoader(ds, batch_size=2, shuffle=True, num_workers=0)
        for frames, audio, label in dl:
            print("Frames:", frames.shape, "Audio Spec:", audio.shape, "Labels:", label)
            break
    else:
        print("No videos found in data/real or data/fake")
