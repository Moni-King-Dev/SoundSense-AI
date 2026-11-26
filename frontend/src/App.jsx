import { useState, useRef } from "react";
import "./App.css";

const API = import.meta.env.VITE_API_URL || "http://127.0.0.1:8000";
const MAX_MB = 20;   // keep in sync with the backend

export default function App() {
  const [file, setFile] = useState(null);
  const [audioUrl, setAudioUrl] = useState(null);
  const [result, setResult] = useState(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState("");
  const [drag, setDrag] = useState(false);
  const inputRef = useRef();

  function pick(f) {
    if (!f) return;
    if (!/\.(wav|mp3)$/i.test(f.name)) return setError("WAV or MP3 only.");
    if (f.size > MAX_MB * 1024 * 1024) return setError(`Max ${MAX_MB} MB.`);
    setError(""); setResult(null); setFile(f);
    setAudioUrl(URL.createObjectURL(f));
  }

  async function analyze() {
    setLoading(true); setError(""); setResult(null);
    const body = new FormData();
    body.append("file", file);
    try {
      const res = await fetch(`${API}/predict`, { method: "POST", body });
      const data = await res.json();
      if (!res.ok) throw new Error(data.detail || "Request failed.");
      setResult(data);
    } catch (e) {
      setError(e.message === "Failed to fetch"
        ? "Server unreachable. It may be waking up, so try again in a minute."
        : e.message);
    } finally {
      setLoading(false);
    }
  }

  return (
    <div className="stage">
      <header className="top">
        <h1><span>SOUND</span>SENSE</h1>
        <p>AI GENRE DETECTION</p>
      </header>

      <main>
        <section
          className={`drop ${drag ? "hot" : ""}`}
          onClick={() => inputRef.current.click()}
          onDragOver={(e) => { e.preventDefault(); setDrag(true); }}
          onDragLeave={() => setDrag(false)}
          onDrop={(e) => { e.preventDefault(); setDrag(false); pick(e.dataTransfer.files[0]); }}
        >
          <input ref={inputRef} type="file" accept=".wav,.mp3" hidden
                 onChange={(e) => pick(e.target.files[0])} />
          <div className="drop-inner">
            <h2>{file ? file.name : "DROP YOUR TRACK"}</h2>
            <p>{file ? "Click to swap" : `WAV / MP3 · max ${MAX_MB} MB`}</p>
          </div>
        </section>

        {audioUrl && <audio className="player" controls src={audioUrl} />}

        <button className="go" disabled={!file || loading} onClick={analyze}>
          <span>{loading ? "ANALYZING..." : "TAKE THE GENRE"}</span>
        </button>

        {error && <div className="error">{error}</div>}

        {result && (
          <section className="result" key={result.genre + result.confidence}>
            <div className="verdict">
              <small>GENRE</small>
              <h2>{result.genre.toUpperCase()}</h2>
              <b>{(result.confidence * 100).toFixed(1)}%</b>
            </div>
            <ul className="bars">
              {Object.entries(result.probabilities).map(([g, p], i) => (
                <li key={g} style={{ "--d": `${i * 60}ms` }}>
                  <span>{g}</span>
                  <div><i style={{ width: `${p * 100}%` }} /></div>
                  <em>{(p * 100).toFixed(0)}%</em>
                </li>
              ))}
            </ul>
          </section>
        )}
      </main>
    </div>
  );
}