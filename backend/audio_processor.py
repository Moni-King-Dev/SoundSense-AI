import json
from pathlib import Path
import numpy as np
import librosa

CONFIG = json.load(open(Path(__file__).resolve().parent.parent / "model" / "config.json"))
SR = CONFIG["sr"]
N_FFT = CONFIG["n_fft"]
HOP = CONFIG["hop"]
N_MELS = CONFIG["n_mels"]
CHUNK_LEN = SR * CONFIG["chunk_sec"]
MAX_SECONDS = 30   # the model was trained on 30 s clips


def load_audio(path):
    """Load 30 s from the middle of the song (intros are often quiet)."""
    total = librosa.get_duration(path=path)
    start = max(0.0, total / 2 - MAX_SECONDS / 2)
    y, _ = librosa.load(path, sr=SR, offset=start, duration=MAX_SECONDS)
    return y


def audio_to_chunks(y):
    n = len(y) // CHUNK_LEN
    if n == 0:
        raise ValueError("Audio must be at least 3 seconds long.")
    chunks = []
    for i in range(n):
        seg = y[i * CHUNK_LEN:(i + 1) * CHUNK_LEN]
        m = librosa.feature.melspectrogram(y=seg, sr=SR, n_fft=N_FFT,
                                           hop_length=HOP, n_mels=N_MELS)
        m_db = librosa.power_to_db(m, ref=np.max)   # range -80..0
        chunks.append((m_db + 80.0) / 80.0)          # scale to 0..1, same as training
    return np.array(chunks, dtype="float32")[..., np.newaxis]