# SoundSense AI: Music Genre Classifier

Upload a song and a CNN tells you the genre. It turns audio into Mel spectrograms, classifies 3-second chunks, and averages the votes into one prediction for the whole track.

**Live demo:** https://sound-sense-ai.vercel.app
**API docs:** https://YOUR-RENDER-URL.onrender.com/docs
**Source:** https://github.com/Moni-King-Dev/SoundSense-AI

> The backend runs on a free tier that sleeps after about 15 minutes idle. The first request after a pause can take 30 to 60 seconds while the server wakes up and loads the model.


## Features
- Upload WAV or MP3 (up to 20 MB), with in-browser playback
- Predicted genre, confidence, and probabilities for all 10 genres
- FastAPI backend with input validation, file-size limits and CORS
- Persona-inspired React UI

## How it works
1. Take 30 seconds from the middle of the track and resample to 22,050 Hz.
2. Split into ten 3-second chunks.
3. Convert each chunk to a Mel spectrogram (128 bands, FFT 2048, hop 512), in dB, scaled to 0 to 1.
4. A CNN classifies each chunk.
5. Average the chunk probabilities to get the track prediction.

Training and inference share identical preprocessing, with settings stored in `model/config.json`.

## Genres
Blues, Classical, Country, Disco, Hip-hop, Jazz, Metal, Pop, Reggae, Rock

## Model
- 3 conv blocks (Conv2D, BatchNorm, MaxPool), global average pooling, dropout, dense softmax output
- About 100k parameters; the `.keras` file is 1.3 MB
- Trained on Google Colab (T4 GPU) with Adam, learning-rate scheduling and early stopping
- SpecAugment-style time and frequency masking to reduce overfitting

## Dataset and split
[GTZAN](https://www.kaggle.com/datasets/andradaolteanu/gtzan-dataset-music-genre-classification): 1,000 tracks, 30 s each, 10 genres. One corrupt file (`jazz.00054.wav`) was excluded.

**Split by track first, then chunked**, 80/10/10 (799 / 100 / 100 tracks), stratified by genre. Chunking before splitting would put pieces of the same song in both train and test and inflate accuracy.

## Results

| Model | Val chunk acc. | Val track acc. |
|---|---|---|
| Baseline CNN | 69.1% | 74.0% |
| + augmentation, lower LR, more dropout | 80.6% | 86.0% |

**Held-out test set (scored once):** TODO chunk accuracy, TODO track accuracy

<!-- TODO: paste per-genre precision/recall/F1 and add docs/figures/confusion_matrix.png -->

![Confusion matrix](docs/figures/confusion_matrix.png)

## Limitations
- The validation set is only 100 tracks, so the numbers carry several points of noise.
- GTZAN has known issues: duplicate tracks, some mislabels, and no artist labels, so songs by the same artist may appear in both train and test. Real-world accuracy is likely lower than reported.
- GTZAN is roughly 2000-era audio. Modern, heavily compressed productions and YouTube rips can be misclassified or give low confidence.
- Ten fixed genres force a choice even for hybrid songs.
- The free hosting tier sleeps when idle, so the first request can be slow.
- Dataset licence is "other": this project is for learning and portfolio use, not commercial use.

## Run locally

**Backend**
```bash
python -m venv .venv
.venv\Scripts\activate        # Windows
pip install -r backend/requirements.txt
cd backend
uvicorn main:app --reload
```
Docs at `http://127.0.0.1:8000/docs`.

**Frontend**
```bash
cd frontend
npm install
echo VITE_API_URL=http://127.0.0.1:8000 > .env
npm run dev
```
Open `http://localhost:5173`.

## API

`POST /predict` (multipart form, field `file`)
```json
{
  "genre": "classical",
  "confidence": 0.953,
  "probabilities": { "classical": 0.953, "jazz": 0.021 },
  "chunks_used": 10
}
```
`GET /health` returns `{"status": "ok"}`.

## Project structure
```
SoundSense-AI/
├── model/          trained model + preprocessing config
├── backend/        FastAPI app
├── frontend/       React + Vite UI
├── notebooks/      training notebook (Colab)
└── docs/figures/   plots used in this README
```

## Tech stack
Python, TensorFlow/Keras, Librosa, scikit-learn, FastAPI, React, Vite

## Deployment
- **Frontend:** [Vercel](https://sound-sense-ai.vercel.app) (root directory `frontend`, env var `VITE_API_URL` points to the backend)
- **Backend:** [Render](https://YOUR-RENDER-URL.onrender.com) free web service (`tensorflow-cpu`, start command `cd backend && uvicorn main:app --host 0.0.0.0 --port $PORT`)
- **Config:** `ALLOWED_ORIGINS` (CORS) and `MAX_MB` (upload limit) are set as environment variables on the backend

## Future work
- Cross-dataset test on FMA to measure generalisation
- Artist-aware splitting
- Mel spectrogram view in the UI
- Convert to TFLite for lighter hosting
- "Waking up the server" message in the UI during cold starts