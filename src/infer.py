import argparse
from pathlib import Path
import cv2
import torch

from src.data_loader import load_video
from src.dataset import compute_log_mel_spectrogram
from src.detector import DeepFakeVideoDetector
from src.model import DeepFakeDetector


def get_device():
    if torch.cuda.is_available():
        return torch.device("cuda")
    elif torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


DEVICE = get_device()


def preprocess_video(video_path, fps=1, sample_rate=16000, max_frames=10):
    frames, audio = load_video(video_path, fps=fps, sample_rate=sample_rate)
    frame_tensors = []
    for f in frames:
        img = cv2.resize(f, (224, 224))
        img = torch.from_numpy(img).permute(2, 0, 1).float() / 255.0
        frame_tensors.append(img)

    if len(frame_tensors) == 0:
        frame_tensors = [torch.zeros(3, 224, 224)]

    if len(frame_tensors) > max_frames:
        frame_tensors = frame_tensors[:max_frames]
    elif len(frame_tensors) < max_frames:
        last_frame = frame_tensors[-1]
        while len(frame_tensors) < max_frames:
            frame_tensors.append(last_frame.clone())

    frames_tensor = torch.stack(frame_tensors).unsqueeze(0)
    audio_spec = compute_log_mel_spectrogram(audio, sample_rate=sample_rate).unsqueeze(0)
    return frames_tensor, audio_spec


def infer(model_path, video_path, fps=1, sample_rate=16000, max_frames=10):
    model = DeepFakeDetector(pretrained=False).to(DEVICE)
    checkpoint = torch.load(model_path, map_location=DEVICE)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    frames, audio_spec = preprocess_video(video_path, fps=fps, sample_rate=sample_rate, max_frames=max_frames)
    with torch.no_grad():
        prob = model(frames.to(DEVICE), audio_spec.to(DEVICE)).item()
    return prob


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="DeepFake detection inference")
    parser.add_argument("video_path", help="Path to video or image file to evaluate")
    parser.add_argument("--checkpoint", default=None, help="Optional custom .pt checkpoint path")
    parser.add_argument("--max_frames", type=int, default=16, help="Max sampled frames")
    args = parser.parse_args()

    if args.checkpoint:
        prob = infer(args.checkpoint, args.video_path, max_frames=args.max_frames)
        label = "DEEPFAKE" if prob >= 0.5 else "REAL"
        print(f"File: {Path(args.video_path).name}\nVerdict: {label} (fake prob: {prob:.4f})")
    else:
        detector = DeepFakeVideoDetector(max_frames=args.max_frames)
        result = detector.analyze_file(args.video_path)
        print(
            f"File: {Path(args.video_path).name}\n"
            f"Verdict: {result['verdict']} ({result['confidence']*100:.1f}% confidence)\n"
            f"{result['summary']}"
        )
