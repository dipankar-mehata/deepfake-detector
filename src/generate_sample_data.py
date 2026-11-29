import os
import cv2
import numpy as np
import subprocess
from pathlib import Path

def create_sample_video(output_path, duration=3, fps=10, width=224, height=224, freq=440, color=(0, 255, 0)):
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    temp_video = str(output_path) + ".temp.mp4"
    temp_audio = str(output_path) + ".temp.wav"

    # 1. Generate video frames
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter(temp_video, fourcc, fps, (width, height))
    total_frames = duration * fps
    for i in range(total_frames):
        frame = np.zeros((height, width, 3), dtype=np.uint8)
        # draw a moving circle
        center_x = int(width / 2 + (width / 4) * np.sin(2 * np.pi * i / fps))
        center_y = int(height / 2)
        cv2.circle(frame, (center_x, center_y), 30, color, -1)
        out.write(frame)
    out.release()

    # 2. Generate audio wav using ffmpeg tone
    subprocess.run([
        'ffmpeg', '-y', '-f', 'lavfi', '-i', f'sine=frequency={freq}:duration={duration}',
        '-ar', '16000', '-ac', '1', temp_audio
    ], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True)

    # 3. Combine video and audio
    subprocess.run([
        'ffmpeg', '-y', '-i', temp_video, '-i', temp_audio,
        '-c:v', 'libx264', '-c:a', 'aac', '-shortest', str(output_path)
    ], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True)

    if os.path.exists(temp_video):
        os.remove(temp_video)
    if os.path.exists(temp_audio):
        os.remove(temp_audio)

def generate_sample_dataset():
    print("Generating demo dataset (train/val/test)...")
    # Train
    create_sample_video('data/train/real/sample_real_1.mp4', color=(0, 200, 0), freq=440)
    create_sample_video('data/train/real/sample_real_2.mp4', color=(0, 220, 50), freq=480)
    create_sample_video('data/train/fake/sample_fake_1.mp4', color=(0, 0, 220), freq=880)
    create_sample_video('data/train/fake/sample_fake_2.mp4', color=(50, 0, 200), freq=920)

    # Val
    create_sample_video('data/val/real/val_real.mp4', color=(0, 210, 0), freq=450)
    create_sample_video('data/val/fake/val_fake.mp4', color=(0, 0, 210), freq=850)

    # Test
    create_sample_video('data/test/real/test_real.mp4', color=(0, 230, 0), freq=460)
    create_sample_video('data/test/fake/test_fake.mp4', color=(0, 0, 230), freq=860)
    print("Dataset generation complete!")

if __name__ == '__main__':
    generate_sample_dataset()
