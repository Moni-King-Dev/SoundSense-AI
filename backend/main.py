import os
import tempfile
from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.middleware.cors import CORSMiddleware

from audio_processor import load_audio, audio_to_chunks
from model_loader import get_model, GENRES

MAX_MB = int(os.getenv("MAX_MB", "20"))   # change here, or set MAX_MB on Render
ALLOWED = {".wav", ".mp3"}

app = FastAPI(title="SoundSense AI")

origins = os.getenv("ALLOWED_ORIGINS", "http://localhost:5173").split(",")
app.add_middleware(CORSMiddleware, allow_origins=origins,
                   allow_methods=["*"], allow_headers=["*"])

model = get_model()   # loaded once at startup, never retrained


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/predict")
async def predict(file: UploadFile = File(...)):
    ext = os.path.splitext(file.filename or "")[1].lower()
    if ext not in ALLOWED:
        raise HTTPException(400, "Upload a .wav or .mp3 file.")

    # Stream to disk 1 MB at a time instead of holding the whole file in RAM
    size = 0
    with tempfile.NamedTemporaryFile(suffix=ext, delete=False) as tmp:
        path = tmp.name
        while chunk := await file.read(1024 * 1024):
            size += len(chunk)
            if size > MAX_MB * 1024 * 1024:
                tmp.close()
                os.remove(path)
                raise HTTPException(413, f"File too large (max {MAX_MB} MB).")
            tmp.write(chunk)

    try:
        X = audio_to_chunks(load_audio(path))
    except ValueError as e:
        raise HTTPException(400, str(e))
    except Exception:
        raise HTTPException(400, "Could not read this audio file.")
    finally:
        os.remove(path)

    probs = model.predict(X, verbose=0).mean(axis=0)   # average the chunk votes
    best = int(probs.argmax())
    return {
        "genre": GENRES[best],
        "confidence": round(float(probs[best]), 4),
        "probabilities": {g: round(float(p), 4) for g, p in
                          sorted(zip(GENRES, probs), key=lambda x: -x[1])},
        "chunks_used": int(len(X)),
    }