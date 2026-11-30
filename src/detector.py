"""
DeepFake & AI-Image Detector — multi-model ensemble, zero API keys.

Three complementary open-source models covering all fake-media categories:

  1. CommunityForensics ViT  (buildborderless/CommunityForensics-DeepfakeDet-ViT)
     • CVPR 2025, trained on 2.7 M samples from 4,803 generators
     • Best for: AI-generated / diffusion / GAN images
     • Output: sigmoid single-logit  → fake_prob

  2. Wvolf ViT  (Wvolf/ViT_Deepfake_Detection)
     • 98.7 % accuracy, face-swap deepfake specialist
     • Best for: face-swap / neural face-reenactment deepfakes
     • Output: softmax [Real, Fake]  → fake_prob = probs[1]

  3. Ateeqq SigLIP  (Ateeqq/ai-vs-human-image-detector)
     • 99.2 % accuracy, trained on 60 K AI + 60 K human images
     • Best for: AI-generated vs real photos (portraits, scenes)
     • Output: softmax [ai, hum]  → fake_prob = probs[0]

Ensemble: weighted average of the three fake-probabilities.
  • If ANY single model is very confident (>0.80), that signal is amplified.
  • Threshold 0.40 — errs on the side of caution.
"""

import ctypes
import os
import warnings
from pathlib import Path
from typing import Dict, List, Optional, Tuple

_CPP_LIB = None
_SO_PATH = Path(__file__).resolve().parent / "libfastprep.so"
if _SO_PATH.exists():
    try:
        _CPP_LIB = ctypes.CDLL(str(_SO_PATH))
        _CPP_LIB.compute_frame_score.argtypes = [ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_int]
        _CPP_LIB.compute_frame_score.restype = ctypes.c_double
        _CPP_LIB.aggregate_temporal_scores.argtypes = [ctypes.POINTER(ctypes.c_double), ctypes.c_int]
        _CPP_LIB.aggregate_temporal_scores.restype = ctypes.c_double
    except Exception:
        _CPP_LIB = None

import cv2
import numpy as np
import torch
from huggingface_hub import hf_hub_download
from PIL import Image
from transformers import (
    AutoImageProcessor,
    AutoModelForImageClassification,
    ViTForImageClassification,
    ViTImageProcessor,
    SiglipForImageClassification,
)

warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", message=".*bos_token_id.*")
warnings.filterwarnings("ignore", message=".*eos_token_id.*")


# ---------------------------------------------------------------------------
# Individual model helpers
# ---------------------------------------------------------------------------

class _CommunityForensicsModel:
    """
    buildborderless/CommunityForensics-DeepfakeDet-ViT
    Sigmoid single-logit output: fake_prob = sigmoid(logit[0])
    """
    REPO = "buildborderless/CommunityForensics-DeepfakeDet-ViT"

    def __init__(self, device: str):
        self.device = device
        self._proc = None
        self._model = None

    def load(self):
        if self._model is not None:
            return
        self._proc = ViTImageProcessor.from_pretrained(self.REPO)
        self._model = ViTForImageClassification.from_pretrained(self.REPO)
        self._model.to(self.device).eval()

    def score_batch(self, pil_images: List[Image.Image]) -> List[float]:
        """Return fake probability [0,1] for each image."""
        self.load()
        inputs = self._proc(images=pil_images, return_tensors="pt").to(self.device)
        with torch.no_grad():
            logits = self._model(**inputs).logits.float()
        # shape: (N, 1) for single-class sigmoid model
        if logits.shape[-1] == 1:
            probs = torch.sigmoid(logits[:, 0])
        else:
            # fallback if multi-label
            probs = torch.softmax(logits, dim=-1)[:, 1]
        return probs.cpu().tolist()


class _WvolfModel:
    """
    Wvolf/ViT_Deepfake_Detection
    Softmax [Real, Fake]: fake_prob = probs[1]
    """
    REPO = "Wvolf/ViT_Deepfake_Detection"

    def __init__(self, device: str):
        self.device = device
        self._proc = None
        self._model = None

    def load(self):
        if self._model is not None:
            return
        self._proc = AutoImageProcessor.from_pretrained(self.REPO)
        self._model = AutoModelForImageClassification.from_pretrained(self.REPO)
        self._model.to(self.device).eval()

    def score_batch(self, pil_images: List[Image.Image]) -> List[float]:
        self.load()
        inputs = self._proc(images=pil_images, return_tensors="pt").to(self.device)
        with torch.no_grad():
            logits = self._model(**inputs).logits.float()
        probs = torch.softmax(logits, dim=-1)
        # id2label: {0: 'Real', 1: 'Fake'}
        fake_idx = 1
        return probs[:, fake_idx].cpu().tolist()


class _AteeqqModel:
    """
    Ateeqq/ai-vs-human-image-detector  (SigLIP)
    Softmax [ai, hum]: fake_prob = probs[0]  (label 0 = "ai" = fake)
    """
    REPO = "Ateeqq/ai-vs-human-image-detector"

    def __init__(self, device: str):
        self.device = device
        self._proc = None
        self._model = None

    def load(self):
        if self._model is not None:
            return
        self._proc = AutoImageProcessor.from_pretrained(self.REPO)
        self._model = SiglipForImageClassification.from_pretrained(self.REPO)
        self._model.to(self.device).eval()

    def score_batch(self, pil_images: List[Image.Image]) -> List[float]:
        self.load()
        inputs = self._proc(images=pil_images, return_tensors="pt").to(self.device)
        with torch.no_grad():
            logits = self._model(**inputs).logits.float()
        probs = torch.softmax(logits, dim=-1)
        # id2label: {0: 'ai', 1: 'hum'}  → label 0 = fake
        fake_idx = 0
        return probs[:, fake_idx].cpu().tolist()


# ---------------------------------------------------------------------------
# Main detector
# ---------------------------------------------------------------------------

YUNET_REPO = "opencv/face_detection_yunet"
YUNET_FILE = "face_detection_yunet_2023mar.onnx"

# Ensemble weights for each model
# CommunityForensics: highest weight — trained on 4803 generators, most general
# Wvolf: strong for face-swap deepfakes
# Ateeqq: strong for AI-generated vs real
_WEIGHTS = {
    "community_forensics": 0.40,
    "wvolf": 0.30,
    "ateeqq": 0.30,
}

# Decision threshold (standard calibrated 0.50)
_THRESHOLD = 0.50


class DeepFakeVideoDetector:
    """
    Multi-model ensemble deepfake / AI-image detector.

    Detects:
      • AI-generated images (diffusion, GAN, SDXL, Midjourney, etc.)
      • Face-swap deepfake videos
      • Neural face-reenactment / morphed faces
      • Mixed real+fake video content

    Zero external API keys. All models auto-download from HuggingFace on first run.
    """

    def __init__(self, device: Optional[str] = None, max_frames: int = 16):
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.max_frames = max_frames
        self._cf_model = _CommunityForensicsModel(self.device)
        self._wvolf_model = _WvolfModel(self.device)
        self._ateeqq_model = _AteeqqModel(self.device)
        self._yunet_path: Optional[str] = None
        self._loaded = False

    def load(self) -> None:
        """Load all models (cached, no API key needed)."""
        if self._loaded:
            return
        self._cf_model.load()
        self._wvolf_model.load()
        self._ateeqq_model.load()
        try:
            self._yunet_path = hf_hub_download(repo_id=YUNET_REPO, filename=YUNET_FILE)
        except Exception:
            self._yunet_path = None
        self._loaded = True

    # ------------------------------------------------------------------
    # Face detection / cropping
    # ------------------------------------------------------------------

    def _detect_and_crop_face(self, bgr: np.ndarray) -> Tuple[Image.Image, bool]:
        """Crop to largest detected face with 30 % margin; fall back to full frame."""
        h, w = bgr.shape[:2]
        face_found = False
        crop = bgr

        if self._yunet_path and h >= 32 and w >= 32:
            try:
                det = cv2.FaceDetectorYN.create(
                    self._yunet_path, "", (w, h),
                    score_threshold=0.50, nms_threshold=0.30, top_k=5000
                )
                _, faces = det.detect(bgr)
                if faces is not None and len(faces) > 0:
                    face = max(faces, key=lambda f: f[2] * f[3])
                    fx, fy, fw, fh = face[:4]
                    if fw > 16 and fh > 16:
                        face_found = True
                        if (fw * fh) / float(w * h) < 0.70:
                            size = max(fw, fh) * 1.30
                            cx, cy = fx + fw / 2.0, fy + fh / 2.0
                            x1 = max(0, int(cx - size / 2))
                            y1 = max(0, int(cy - size / 2))
                            x2 = min(w, int(cx + size / 2))
                            y2 = min(h, int(cy + size / 2))
                            if x2 > x1 and y2 > y1:
                                crop = bgr[y1:y2, x1:x2]
            except Exception:
                pass

        return Image.fromarray(cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)), face_found

    # ------------------------------------------------------------------
    # Video frame sampling
    # ------------------------------------------------------------------

    def _sample_frames(self, video_path: str) -> List[Tuple[int, float, np.ndarray]]:
        cap = cv2.VideoCapture(str(video_path))
        if not cap.isOpened():
            raise ValueError("Cannot open video file — it may be corrupted or unsupported.")

        fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        if fps <= 0:
            fps = 30.0
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)

        result: List[Tuple[int, float, np.ndarray]] = []
        if total > 0:
            count = min(self.max_frames, total)
            indices = np.linspace(0, total - 1, count, dtype=int)
            seen: set = set()
            for idx in indices:
                idx = int(idx)
                if idx in seen:
                    continue
                seen.add(idx)
                cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
                ok, frame = cap.read()
                if ok and frame is not None:
                    result.append((idx, round(idx / fps, 2), frame))
        else:
            idx = 0
            while len(result) < self.max_frames:
                ok, frame = cap.read()
                if not ok or frame is None:
                    break
                if idx % 15 == 0:
                    result.append((idx, round(idx / fps, 2), frame))
                idx += 1

        cap.release()
        if not result:
            raise ValueError("No readable frames found in video.")
        return result

    # ------------------------------------------------------------------
    # Core prediction
    # ------------------------------------------------------------------

    def predict_frames(self, frame_records: List[Tuple[int, float, np.ndarray]]) -> Dict:
        """Run ensemble detection across a list of BGR frames and return full results."""
        self.load()

        # Crop faces / prepare PIL images
        pil_images: List[Image.Image] = []
        face_flags: List[bool] = []
        for _, _, bgr in frame_records:
            img, has_face = self._detect_and_crop_face(bgr)
            pil_images.append(img)
            face_flags.append(has_face)

        n = len(pil_images)

        # Score with all three models
        cf_scores  = self._cf_model.score_batch(pil_images)    # AI-gen specialist
        w_scores   = self._wvolf_model.score_batch(pil_images)  # Face-swap specialist
        at_scores  = self._ateeqq_model.score_batch(pil_images) # AI vs human

        # Per-frame ensemble score:
        # Use CommunityForensics + Ateeqq for general AI/morph detection;
        # include Wvolf (face-swap specialist) only when a face is detected.
        ensemble_scores: List[float] = []
        for cf, w, at, has_face in zip(cf_scores, w_scores, at_scores, face_flags):
            if _CPP_LIB is not None:
                score = _CPP_LIB.compute_frame_score(float(cf), float(w), float(at), int(has_face))
            elif has_face:
                score = 0.45 * cf + 0.35 * at + 0.20 * w
            else:
                score = 0.55 * cf + 0.45 * at
            ensemble_scores.append(float(np.clip(score, 0.0, 1.0)))

        mean_score = float(np.mean(ensemble_scores))
        peak_score = float(np.max(ensemble_scores))
        top_k = max(1, n // 4)
        top_q  = float(np.mean(sorted(ensemble_scores, reverse=True)[:top_k]))

        # Final combined score: mean + boost from suspicious peak frames (C++ accelerated)
        if _CPP_LIB is not None:
            arr_type = ctypes.c_double * len(ensemble_scores)
            final_score = float(_CPP_LIB.aggregate_temporal_scores(arr_type(*ensemble_scores), len(ensemble_scores)))
        else:
            final_score = float(np.clip(0.65 * mean_score + 0.35 * top_q, 0.0, 1.0))

        is_fake = final_score >= _THRESHOLD
        verdict = "DEEPFAKE" if is_fake else "REAL"
        confidence = final_score if is_fake else (1.0 - final_score)
        suspicious = sum(1 for s in ensemble_scores if s >= _THRESHOLD)
        faces_det  = sum(1 for f in face_flags if f)

        # Build per-model average for transparency
        model_breakdown = {
            "community_forensics": {
                "mean": round(float(np.mean(cf_scores)), 4),
                "peak": round(float(np.max(cf_scores)), 4),
                "description": "AI-generated image detector (4,803 generators, CVPR 2025)",
            },
            "face_swap_detector": {
                "mean": round(float(np.mean(w_scores)), 4),
                "peak": round(float(np.max(w_scores)), 4),
                "description": "Face-swap / deepfake video detector (98.7% accuracy)",
            },
            "ai_vs_human": {
                "mean": round(float(np.mean(at_scores)), 4),
                "peak": round(float(np.max(at_scores)), 4),
                "description": "AI vs human image classifier (99.2% accuracy, SigLIP)",
            },
        }

        if is_fake:
            # Determine which category triggered it
            avg_cf  = float(np.mean(cf_scores))
            avg_w   = float(np.mean(w_scores))
            avg_at  = float(np.mean(at_scores))
            dominant = max(
                [("AI-generated/Synthetic", avg_cf), ("Face-Swap Deepfake", avg_w), ("AI vs Human", avg_at)],
                key=lambda x: x[1]
            )[0]
            summary = (
                f"⚠️ Deepfake/AI manipulation detected ({final_score*100:.1f}% fake score). "
                f"Analyzed {n} frame{'s' if n != 1 else ''}, "
                f"{suspicious}/{n} suspicious frame{'s' if suspicious != 1 else ''}. "
                f"Primary signal: {dominant}."
            )
        else:
            summary = (
                f"✅ No significant manipulation found ({final_score*100:.1f}% fake score). "
                f"Analyzed {n} frame{'s' if n != 1 else ''}, "
                f"{faces_det} face{'s' if faces_det != 1 else ''} detected."
            )

        frame_scores = [
            {
                "frame_index": rec[0],
                "timestamp_sec": rec[1],
                "probability_fake": round(ens, 4),
                "face_detected": hf,
                "model_scores": {
                    "community_forensics": round(cf, 4),
                    "face_swap": round(w, 4),
                    "ai_vs_human": round(at, 4),
                },
            }
            for rec, ens, hf, cf, w, at
            in zip(frame_records, ensemble_scores, face_flags, cf_scores, w_scores, at_scores)
        ]

        return {
            "verdict": verdict,
            "label": "FAKE" if is_fake else "REAL",
            "is_deepfake": is_fake,
            "probability_fake": round(final_score, 4),
            "probability_real": round(1.0 - final_score, 4),
            "confidence": round(confidence, 4),
            "threshold_used": _THRESHOLD,
            "frames_analyzed": n,
            "faces_detected": faces_det,
            "suspicious_frames": suspicious,
            "summary": summary,
            "model_breakdown": model_breakdown,
            "frame_scores": frame_scores,
            "device": str(self.device),
            "models_used": [
                "buildborderless/CommunityForensics-DeepfakeDet-ViT",
                "Wvolf/ViT_Deepfake_Detection",
                "Ateeqq/ai-vs-human-image-detector",
            ],
        }

    # ------------------------------------------------------------------
    # Public entry point
    # ------------------------------------------------------------------

    def analyze_file(self, file_path: str) -> Dict:
        """Analyze a video or image file for deepfake / AI manipulation."""
        ext = Path(file_path).suffix.lower()
        image_exts = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".gif", ".tiff"}
        if ext in image_exts:
            bgr = cv2.imread(str(file_path))
            if bgr is None:
                # Try PIL fallback for unusual formats
                try:
                    pil = Image.open(str(file_path)).convert("RGB")
                    bgr = cv2.cvtColor(np.array(pil), cv2.COLOR_RGB2BGR)
                except Exception:
                    raise ValueError("Unable to decode image file.")
            return self.predict_frames([(0, 0.0, bgr)])

        # Video
        frames = self._sample_frames(file_path)
        return self.predict_frames(frames)
