import os
import cv2
import numpy as np
import ffmpeg
from pathlib import Path


def extract_frames(video_path, fps=1):
    """Extract frames from video at given fps.
    Returns a list of RGB frames as numpy arrays.
    """
    vidcap = cv2.VideoCapture(str(video_path))
    frames = []
    video_fps = vidcap.get(cv2.CAP_PROP_FPS)
    frame_interval = max(1, int(video_fps / fps)) if (fps > 0 and video_fps > 0) else 1
    count = 0
    while True:
        success, image = vidcap.read()
        if not success:
            break
        if count % frame_interval == 0:
            frames.append(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
        count += 1
    vidcap.release()
    return frames


def extract_audio(video_path, sample_rate=16000):
    """Extract audio waveform using ffmpeg.
    Returns a 1-D numpy array (falls back to silence if video has no audio stream).
    """
    try:
        out, _ = (
            ffmpeg.input(str(video_path))
            .output('pipe:', format='wav', acodec='pcm_s16le', ac=1, ar=sample_rate)
            .run(capture_stdout=True, capture_stderr=True)
        )
        audio = np.frombuffer(out, np.int16).astype(np.float32) / 32768.0
        if len(audio) == 0:
            return np.zeros(sample_rate, dtype=np.float32)
        return audio
    except Exception:
        return np.zeros(sample_rate, dtype=np.float32)


def load_video(video_path, fps=1, sample_rate=16000):
    frames = extract_frames(video_path, fps)
    audio = extract_audio(video_path, sample_rate)
    return frames, audio

# Example usage
if __name__ == '__main__':
    video = Path('sample.mp4')
    frames, audio = load_video(video)
    print(f'Extracted {len(frames)} frames and audio length {len(audio)/sample_rate:.2f}s')
