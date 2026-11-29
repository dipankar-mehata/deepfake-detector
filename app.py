import os
import shutil
import tempfile
import traceback
from pathlib import Path
from typing import Optional

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import FileResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles

from src.detector import DeepFakeVideoDetector

APP_DIR = Path(__file__).resolve().parent
STATIC_DIR = APP_DIR / "static"

ALLOWED_VIDEO_EXTS = {".mp4", ".mov", ".avi", ".mkv", ".webm", ".m4v"}
ALLOWED_IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".gif", ".tiff"}
ALLOWED_EXTS = ALLOWED_VIDEO_EXTS | ALLOWED_IMAGE_EXTS

app = FastAPI(
    title="DeepFake Detector",
    description="Multi-model ensemble deepfake & AI-image detector. Zero API keys.",
    version="3.0.0",
)

_detector: Optional[DeepFakeVideoDetector] = None


def get_detector() -> DeepFakeVideoDetector:
    global _detector
    if _detector is None:
        d = DeepFakeVideoDetector(max_frames=16)
        d.load()
        _detector = d
    return _detector


@app.on_event("startup")
def startup_event():
    get_detector()


@app.get("/health")
def health():
    det = _detector
    return {
        "status": "ok",
        "models": [
            "buildborderless/CommunityForensics-DeepfakeDet-ViT",
            "Wvolf/ViT_Deepfake_Detection",
            "Ateeqq/ai-vs-human-image-detector",
        ],
        "device": det.device if det else "unloaded",
        "model_loaded": det is not None,
    }


@app.post("/api/predict")
async def predict(file: UploadFile = File(...)):
    if not file.filename:
        raise HTTPException(status_code=400, detail="No file uploaded.")

    suffix = Path(file.filename).suffix.lower() or ".mp4"
    if suffix not in ALLOWED_EXTS:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported file type '{suffix}'. Supported: {', '.join(sorted(ALLOWED_EXTS))}",
        )

    tmp_path = None
    try:
        with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
            shutil.copyfileobj(file.file, tmp)
            tmp_path = tmp.name

        result = get_detector().analyze_file(tmp_path)
        result["filename"] = file.filename
        return JSONResponse(result)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    except Exception as exc:
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=f"Analysis failed: {exc}")
    finally:
        if tmp_path and os.path.exists(tmp_path):
            os.remove(tmp_path)


if STATIC_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


@app.get("/favicon.ico", include_in_schema=False)
def favicon():
    return Response(status_code=204)


@app.get("/")
def index():
    index_file = STATIC_DIR / "index.html"
    if not index_file.exists():
        return JSONResponse({"message": "DeepFake Detector API v3 — upload to /api/predict"})
    return FileResponse(str(index_file))
