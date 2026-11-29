---
title: DeepFake Detector
emoji: 🔍
colorFrom: indigo
colorTo: purple
sdk: docker
app_port: 7860
pinned: false
license: mit
short_description: 3-model ensemble deepfake & AI-image detector — zero API keys
---

# 🔍 DeepFake Detector

Multi-model ensemble deepfake & AI-image detector. Detects AI-generated images, face-swap deepfakes, and morphed media. **Zero API keys — 100% open source.**

## Models Used
- `buildborderless/CommunityForensics-DeepfakeDet-ViT` — CVPR 2025, 4,803 generators
- `Wvolf/ViT_Deepfake_Detection` — Face-swap specialist, 98.7% accuracy
- `Ateeqq/ai-vs-human-image-detector` — AI vs human SigLIP, 99.2% accuracy

## Running Locally
```bash
git clone https://github.com/dipankar-mehata/deepfake-detector
cd deepfake-detector
pip install -r requirements.txt
uvicorn app:app --host 0.0.0.0 --port 8000
```
