# 🕵️ DeepFake Detector

[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](https://www.python.org/)
[![Model: yermandy/deepfake-detection](https://img.shields.io/badge/Model-yermandy%2Fdeepfake--detection-orange)](https://huggingface.co/yermandy/deepfake-detection)
[![Zero API Keys](https://img.shields.io/badge/API%20Keys-None%20Required-brightgreen.svg)]()

> **100% open-source · zero cost · no API keys required**  
> Detect deepfake videos and images using CLIP ViT-L/14 + OpenCV YuNet face detection.

---

## ✨ Features

- 🎥 **Video & image support** — drag-and-drop any `.mp4`, `.mov`, `.avi`, `.jpg`, `.png`, `.webp`
- 🤖 **State-of-the-art model** — CLIP ViT-L/14 fine-tuned on FaceForensics++, Celeb-DF-v2, DFDC, FFIW
- 🔍 **Face-aware analysis** — detects and focuses on facial regions using YuNet ONNX
- 📊 **Frame-level breakdown** — see per-frame confidence scores on a visual timeline
- ⚡ **No sign-up, no API keys** — models auto-download from HuggingFace (~700MB, one-time)
- 🐳 **Docker ready** — one command to run anywhere

---

## 🚀 Quick Start

### Option 1: Run Locally (Recommended)

**Prerequisites:** Python 3.10+, FFmpeg

```bash
# 1. Clone the repo
git clone https://github.com/dipankar-mehata/deepfake-detector.git
cd deepfake-detector

# 2. Create virtualenv & install
python -m venv venv
source venv/bin/activate          # Windows: venv\Scripts\activate
pip install -r requirements.txt

# 3. Start the server  (models auto-download ~700 MB on first run)
uvicorn app:app --host 0.0.0.0 --port 8000

# 4. Open in browser
open http://localhost:8000
```

### Option 2: Docker

```bash
docker build -t deepfake-detector .
docker run -p 8000:7860 deepfake-detector
# Open http://localhost:8000
```

---

## 🧠 How It Works

```
Video / Image Input
       │
       ▼
  Frame Sampling (OpenCV)
       │
       ▼
  Face Detection (YuNet ONNX 233 KB)
       │            │
   Face found   No face found
       │            └──► Full frame used
       ▼
  CLIP ViT-L/14 TorchScript
  (yermandy/deepfake-detection)
       │
       ▼
  Softmax → [P_real, P_fake]
       │
       ▼
  Aggregation (70% mean + 30% top-quartile)
       │
       ▼
  Verdict: REAL ✅ or DEEPFAKE 🚨
```

**Models used:**
| Model | Source | License | Size |
|---|---|---|---|
| `yermandy/deepfake-detection` | HuggingFace | MIT | ~607 MB |
| `opencv/face_detection_yunet` | HuggingFace | Apache-2.0 | 233 KB |

**Benchmark performance (yermandy model):**
| Dataset | AUROC |
|---|---|
| Celeb-DF-v2 | 96.62% |
| DFDC | 87.15% |
| FFIW | 91.52% |

---

## 📁 Project Structure

```
deepfake-detector/
├── app.py                  # FastAPI backend
├── src/
│   ├── detector.py         # Core DeepFakeVideoDetector class
│   ├── infer.py            # CLI inference script
│   ├── model.py            # Training model architecture
│   ├── train.py            # Training script
│   ├── evaluate.py         # Evaluation script
│   └── data_loader.py      # Data loading utilities
├── static/
│   └── index.html          # Minimalist web UI
├── docs/
│   └── index.html          # GitHub Pages landing page
├── Dockerfile
├── requirements.txt
└── README.md
```

---

## 🖥️ CLI Usage

```bash
# Analyze a video
PYTHONPATH=. python src/infer.py path/to/video.mp4

# Analyze an image
PYTHONPATH=. python src/infer.py path/to/image.jpg

# Example output:
# [INFO] Analyzing: video.mp4
# [INFO] Frames analyzed: 16
# [INFO] Face detected in 14/16 frames
# Result: DEEPFAKE (confidence: 87.3%)
```

---

## 🌐 API

```bash
# Health check
curl http://localhost:8000/health

# Analyze a file
curl -X POST http://localhost:8000/api/predict \
  -F "file=@/path/to/video.mp4"
```

**Response:**
```json
{
  "verdict": "DEEPFAKE",
  "confidence": 0.873,
  "label": "deepfake",
  "frames_analyzed": 16,
  "faces_detected": 14,
  "frame_scores": [0.91, 0.85, 0.88, ...],
  "model": "yermandy/deepfake-detection"
}
```

---

## 🔧 Requirements

- Python 3.10+
- FFmpeg (for video decoding)
- ~700 MB disk space for model cache (auto-downloaded on first run)
- 4 GB RAM minimum (8 GB recommended)

---

## 📄 License

MIT License — see [LICENSE](LICENSE)

Models:
- `yermandy/deepfake-detection` — MIT
- `opencv/face_detection_yunet` — Apache-2.0

---

## 🙏 Credits

- [yermandy/deepfake-detection](https://huggingface.co/yermandy/deepfake-detection) — CLIP-based deepfake detection model
- [OpenCV YuNet](https://github.com/opencv/opencv_zoo/tree/main/models/face_detection_yunet) — Lightweight face detection
- [FaceForensics++](https://github.com/ondyari/FaceForensics) — Training dataset
