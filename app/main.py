"""Hindi speech recognition API.

Run locally:  uvicorn app.main:app --reload
Then open http://localhost:8000
"""
import os
import time
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import FileResponse

from src.audio import SR, AudioError, chunks, decode

ROOT = Path(__file__).resolve().parents[1]
STATIC = Path(__file__).parent / "static"
MAX_SECONDS = int(os.getenv("MAX_SECONDS", "300"))
MAX_BYTES = 20 * 1024 * 1024


def load_model():
    from src.transcriber import CT2Transcriber

    model_dir = os.getenv("MODEL_DIR", str(ROOT / "models" / "whisper-small-hi-ct2-int8"))
    processor_dir = os.getenv("PROCESSOR_DIR", str(ROOT / "models" / "whisper-small-hi"))
    return CT2Transcriber(model_dir=model_dir, hf_dir=processor_dir, compute_type="int8")


def create_app(transcriber=None):
    # tests pass a fake transcriber; otherwise the real model is loaded once at startup
    @asynccontextmanager
    async def lifespan(app):
        app.state.transcriber = transcriber or load_model()
        yield

    app = FastAPI(title="Hindi speech recognition", lifespan=lifespan)

    @app.get("/")
    def index():
        return FileResponse(STATIC / "index.html")

    @app.get("/health")
    def health():
        return {"status": "ok"}

    # a plain "def" (not async) so FastAPI runs the model in a worker thread
    # and the server keeps answering other requests meanwhile
    @app.post("/transcribe")
    def transcribe(file: UploadFile = File(...)):
        data = file.file.read(MAX_BYTES + 1)
        if len(data) > MAX_BYTES:
            raise HTTPException(413, "file too large (max 20 MB)")
        try:
            wav = decode(data)
        except AudioError as e:
            raise HTTPException(400, str(e))

        seconds = len(wav) / SR
        if seconds < 0.1:
            raise HTTPException(400, "audio is too short")
        if seconds > MAX_SECONDS:
            raise HTTPException(413, f"audio is longer than {MAX_SECONDS} seconds")

        t0 = time.perf_counter()
        parts = app.state.transcriber.transcribe(chunks(wav))
        took = time.perf_counter() - t0
        return {
            "text": " ".join(p for p in parts if p).strip(),
            "duration_s": round(seconds, 2),
            "processing_s": round(took, 2),
            "x_realtime": round(seconds / took, 2) if took > 0 else None,
        }

    return app


app = create_app()
