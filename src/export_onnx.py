import os
import torch
import argparse
from pathlib import Path

from src.model import DeepFakeDetector

def export_onnx(model_path, output_path="checkpoints/model.onnx", max_frames=10, n_mels=64, time_steps=401):
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    device = torch.device('cpu')
    model = DeepFakeDetector(pretrained=False).to(device)
    checkpoint = torch.load(model_path, map_location=device)
    model.load_state_dict(checkpoint['model_state_dict'])
    model.eval()

    dummy_frames = torch.randn(1, max_frames, 3, 224, 224, device=device)
    dummy_audio = torch.randn(1, 1, n_mels, time_steps, device=device)

    print(f"Exporting model to ONNX: {output_path}...")
    torch.onnx.export(
        model,
        (dummy_frames, dummy_audio),
        output_path,
        export_params=True,
        opset_version=14,
        do_constant_folding=True,
        input_names=['frames', 'audio_spec'],
        output_names=['prob'],
        dynamic_axes={
            'frames': {0: 'batch_size', 1: 'num_frames'},
            'audio_spec': {0: 'batch_size', 3: 'time_steps'},
            'prob': {0: 'batch_size'}
        }
    )
    print("ONNX export successful!")

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="Export DeepFakeDetector to ONNX")
    parser.add_argument('--checkpoint', default='checkpoints/best_model.pt', help='Path to PyTorch checkpoint')
    parser.add_argument('--output', default='checkpoints/model.onnx', help='Path for output ONNX model')
    args = parser.parse_args()
    export_onnx(args.checkpoint, args.output)
