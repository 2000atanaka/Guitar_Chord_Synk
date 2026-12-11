import json
import shutil
import subprocess
import tempfile
from pathlib import Path

import librosa
import numpy as np
import uvicorn
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import HTMLResponse

app = FastAPI(title="Guitar Chord Sync MVP")

# 基本コード（メジャー・マイナー 24種類）のクロマテンプレート作成
PITCH_CLASSES = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]


def build_chord_templates() -> dict[str, np.ndarray]:
    templates: dict[str, np.ndarray] = {}
    for root_idx, root_name in enumerate(PITCH_CLASSES):
        # メジャー三和音: ルート(0), 長3度(4), 完全5度(7)
        maj = np.zeros(12, dtype=float)
        maj[root_idx] = 1.0
        maj[(root_idx + 4) % 12] = 0.8
        maj[(root_idx + 7) % 12] = 0.9
        templates[root_name] = maj / np.linalg.norm(maj)

        # マイナー三和音: ルート(0), 短3度(3), 完全5度(7)
        min_vec = np.zeros(12, dtype=float)
        min_vec[root_idx] = 1.0
        min_vec[(root_idx + 3) % 12] = 0.8
        min_vec[(root_idx + 7) % 12] = 0.9
        templates[f"{root_name}m"] = min_vec / np.linalg.norm(min_vec)
    return templates


CHORD_TEMPLATES = build_chord_templates()


def extract_audio_to_wav(input_path: Path, wav_path: Path) -> None:
    """ffmpegを使ってMP3/MP4などからモノラル22050HzのWAVを抽出"""
    cmd = [
        "ffmpeg",
        "-y",
        "-i",
        str(input_path),
        "-vn",  # 映像を除外
        "-ac",
        "1",  # モノラル
        "-ar",
        "22050",  # サンプリングレート
        str(wav_path),
    ]
    result = subprocess.run(cmd, capture_output=True, text=True)
    if result.returncode != 0:
        raise RuntimeError(f"ffmpegエラー: {result.stderr}")


def estimate_chords(wav_path: Path) -> tuple[float, list[dict]]:
    """ビート単位でクロマ特徴量からギターコードを推定"""
    y, sr = librosa.load(str(wav_path), sr=22050, mono=True)
    duration = float(librosa.get_duration(y=y, sr=sr))

    # 調波成分（メロディ・伴奏の和音成分）を分離して精度向上
    y_harmonic, _ = librosa.effects.hpss(y)

    # ビート（拍）検出とクロマ特徴量抽出
    tempo, beat_frames = librosa.beat.beat_track(y=y_harmonic, sr=sr)
    chroma = librosa.feature.chroma_cqt(y=y_harmonic, sr=sr)

    # ビートが取れなかった場合は1秒刻みにフォールバック
    if len(beat_frames) < 2:
        step_sec = 1.0
        times = np.arange(0.0, duration, step_sec)
        beat_frames = librosa.time_to_frames(times, sr=sr)

    # 2拍（ハーフ小節）ごとにまとめてコードを安定化
    grouped_frames = beat_frames[::2]
    beat_times = librosa.frames_to_time(grouped_frames, sr=sr)

    # フレーム範囲ごとのクロマ平均を計算
    sync_chroma = librosa.util.sync(chroma, grouped_frames, aggregate=np.median)

    segments: list[dict] = []
    num_segments = min(sync_chroma.shape[1], len(beat_times))

    for i in range(num_segments):
        start_t = float(beat_times[i])
        end_t = float(beat_times[i + 1]) if i + 1 < len(beat_times) else duration
        if end_t <= start_t:
            continue

        vec = sync_chroma[:, i]
        norm = np.linalg.norm(vec)
        if norm < 1e-6:
            chord_name = "N.C."
        else:
            vec_norm = vec / norm
            best_chord = "N.C."
            best_score = -1.0
            for name, tmpl in CHORD_TEMPLATES.items():
                score = float(np.dot(vec_norm, tmpl))
                if score > best_score:
                    best_score = score
                    best_chord = name
            chord_name = best_chord

        # 連続する同じコードは結合
        if segments and segments[-1]["chord"] == chord_name:
            segments[-1]["end"] = round(end_t, 3)
        else:
            segments.append(
                {
                    "start": round(start_t, 3),
                    "end": round(end_t, 3),
                    "chord": chord_name,
                }
            )

    estimated_bpm = float(np.atleast_1d(tempo)[0]) if tempo is not None else 0.0
    return round(estimated_bpm, 1), segments


HTML_PAGE = """<!DOCTYPE html>
<html lang="ja">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>Guitar Chord Sync MVP</title>
  <style>
    body {
      font-family: "Segoe UI", "Yu Gothic UI", sans-serif;
      background: #12151c;
      color: #f0f4f8;
      max-width: 900px;
      margin: 0 auto;
      padding: 24px;
    }
    h1 { font-size: 1.5rem; margin-bottom: 16px; }
    .card {
      background: #1c222d;
      border: 1px solid #2d3748;
      border-radius: 12px;
      padding: 20px;
      margin-bottom: 20px;
    }
    .controls { display: flex; gap: 12px; align-items: center; flex-wrap: wrap; }
    button {
      background: #3b82f6;
      color: white;
      border: none;
      padding: 10px 18px;
      border-radius: 8px;
      font-weight: bold;
      cursor: pointer;
    }
    button:disabled { background: #475569; cursor: not-allowed; }
    #status { color: #93c5fd; font-size: 0.95rem; }
    video {
      width: 100%;
      max-height: 300px;
      background: #000;
      border-radius: 8px;
      margin-top: 12px;
    }
    .chord-display {
      display: grid;
      grid-template-columns: 1fr 220px 1fr;
      gap: 16px;
      align-items: center;
      text-align: center;
    }
    .now-chord {
      font-size: 4rem;
      font-weight: 800;
      color: #38bdf8;
      line-height: 1.1;
    }
    .next-chord {
      font-size: 2rem;
      font-weight: 700;
      color: #94a3b8;
    }
    .label { font-size: 0.85rem; color: #94a3b8; margin-bottom: 6px; }
    .timeline {
      display: flex;
      flex-wrap: wrap;
      gap: 8px;
      max-height: 180px;
      overflow-y: auto;
      margin-top: 12px;
    }
    .chip {
      padding: 6px 10px;
      border-radius: 6px;
      background: #283141;
      font-size: 0.9rem;
      cursor: pointer;
      border: 1px solid transparent;
    }
    .chip.active {
      background: #0284c7;
      border-color: #7dd3fc;
      font-weight: bold;
    }
  </style>
</head>
<body>
  <h1>🎸 ギターコード同期表示 MVP (Python 3.12)</h1>

  <div class="card">
    <div class="controls">
      <input type="file" id="fileInput" accept=".mp3,.wav,.m4a,.mp4,.mov,.mkv,audio/*,video/*" />
      <button id="analyzeBtn">解析して読み込み</button>
      <span id="status">MP3 または MP4 ファイルを選択してください</span>
    </div>
    <video id="player" controls></video>
  </div>

  <div class="card chord-display">
    <div>
      <div class="label">現在のコード</div>
      <div class="now-chord" id="nowChord">-</div>
      <div class="label" id="bpmInfo">BPM: -</div>
    </div>

    <div>
      <div class="label">ギター押さえ方</div>
      <div id="diagramBox"></div>
    </div>

    <div>
      <div class="label">次のコード</div>
      <div class="next-chord" id="nextChord">-</div>
    </div>
  </div>

  <div class="card">
    <div class="label">コード進行タイムライン（クリックでその位置へジャンプ）</div>
    <div class="timeline" id="timeline"></div>
  </div>

  <script>
    // 主要24コードの指板データ [6弦, 5弦, 4弦, 3弦, 2弦, 1弦] (-1: ミュート, 0: 開放, 1~: フレット)
    const CHORD_SHAPES = {
      "C":  [-1, 3, 2, 0, 1, 0],
      "Cm": [-1, 3, 5, 5, 4, 3],
      "C#": [-1, 4, 6, 6, 6, 4],
      "C#m":[-1, 4, 6, 6, 5, 4],
      "D":  [-1, -1, 0, 2, 3, 2],
      "Dm": [-1, -1, 0, 2, 3, 1],
      "D#": [-1, 6, 8, 8, 8, 6],
      "D#m":[-1, 6, 8, 8, 7, 6],
      "E":  [0, 2, 2, 1, 0, 0],
      "Em": [0, 2, 2, 0, 0, 0],
      "F":  [1, 3, 3, 2, 1, 1],
      "Fm": [1, 3, 3, 1, 1, 1],
      "F#": [2, 4, 4, 3, 2, 2],
      "F#m":[2, 4, 4, 2, 2, 2],
      "G":  [3, 2, 0, 0, 0, 3],
      "Gm": [3, 5, 5, 3, 3, 3],
      "G#": [4, 6, 6, 5, 4, 4],
      "G#m":[4, 6, 6, 4, 4, 4],
      "A":  [-1, 0, 2, 2, 2, 0],
      "Am": [-1, 0, 2, 2, 1, 0],
      "A#": [-1, 1, 3, 3, 3, 1],
      "A#m":[-1, 1, 3, 3, 2, 1],
      "B":  [-1, 2, 4, 4, 4, 2],
      "Bm": [-1, 2, 4, 4, 3, 2]
    };

    function renderDiagramSVG(chordName) {
      const frets = CHORD_SHAPES[chordName];
      if (!frets) {
        return `<svg width="160" height="170"><text x="80" y="90" fill="#94a3b8" text-anchor="middle" font-size="14">No Diagram</text></svg>`;
      }
      const positiveFrets = frets.filter(f => f > 0);
      const minFret = positiveFrets.length ? Math.min(...positiveFrets) : 1;
      const maxFret = positiveFrets.length ? Math.max(...positiveFrets) : 4;
      const baseFret = maxFret > 4 ? minFret : 1;

      const left = 30, top = 28, w = 100, h = 120;
      const stringGap = w / 5;
      const fretGap = h / 4;
      let svg = `<svg width="160" height="170" viewBox="0 0 160 170">`;

      // ベースフレット表示
      if (baseFret > 1) {
        svg += `<text x="12" y="${top + fretGap * 0.7}" fill="#cbd5e1" font-size="12">${baseFret}fr</text>`;
      } else {
        svg += `<line x1="${left}" y1="${top}" x2="${left + w}" y2="${top}" stroke="#f8fafc" stroke-width="4"/>`;
      }

      // フレット線（横）
      for (let f = 0; f <= 4; f++) {
        const y = top + f * fretGap;
        svg += `<line x1="${left}" y1="${y}" x2="${left + w}" y2="${y}" stroke="#64748b" stroke-width="1.5"/>`;
      }
      // 弦（縦）
      for (let s = 0; s < 6; s++) {
        const x = left + s * stringGap;
        svg += `<line x1="${x}" y1="${top}" x2="${x}" y2="${top + h}" stroke="#94a3b8" stroke-width="1.5"/>`;
      }

      // 押弦・開放・ミュート描画
      frets.forEach((fret, s) => {
        const x = left + s * stringGap;
        if (fret === -1) {
          svg += `<text x="${x}" y="${top - 8}" fill="#f87171" text-anchor="middle" font-size="13">×</text>`;
        } else if (fret === 0) {
          svg += `<circle cx="${x}" cy="${top - 11}" r="5" fill="none" stroke="#38bdf8" stroke-width="1.8"/>`;
        } else {
          const relFret = fret - baseFret + 1;
          if (relFret >= 1 && relFret <= 4) {
            const y = top + (relFret - 0.5) * fretGap;
            svg += `<circle cx="${x}" cy="${y}" r="7.5" fill="#38bdf8"/>`;
          }
        }
      });

      svg += `</svg>`;
      return svg;
    }

    const fileInput = document.getElementById("fileInput");
    const analyzeBtn = document.getElementById("analyzeBtn");
    const statusEl = document.getElementById("status");
    const player = document.getElementById("player");
    const nowChordEl = document.getElementById("nowChord");
    const nextChordEl = document.getElementById("nextChord");
    const bpmInfoEl = document.getElementById("bpmInfo");
    const diagramBox = document.getElementById("diagramBox");
    const timelineEl = document.getElementById("timeline");

    let chordSegments = [];
    let currentIndex = -1;

    analyzeBtn.addEventListener("click", async () => {
      const file = fileInput.files[0];
      if (!file) {
        statusEl.textContent = "先にファイルを選択してください。";
        return;
      }

      // ブラウザ側でローカルファイルを即時再生可能にする
      player.src = URL.createObjectURL(file);

      analyzeBtn.disabled = true;
      statusEl.textContent = "音声を抽出してコードを解析中...";

      const formData = new FormData();
      formData.append("file", file);

      try {
        const res = await fetch("/api/analyze", { method: "POST", body: formData });
        const data = await res.json();
        if (!res.ok) throw new Error(data.detail || "解析に失敗しました");

        chordSegments = data.segments;
        bpmInfoEl.textContent = `推定BPM: ${data.bpm}`;
        renderTimeline();
        updateChordDisplay(0);
        statusEl.textContent = `解析完了（${chordSegments.length}区間）！再生してください。`;
      } catch (err) {
        statusEl.textContent = `エラー: ${err.message}`;
      } finally {
        analyzeBtn.disabled = false;
      }
    });

    function renderTimeline() {
      timelineEl.innerHTML = "";
      chordSegments.forEach((seg, idx) => {
        const chip = document.createElement("div");
        chip.className = "chip";
        chip.id = `chip-${idx}`;
        chip.textContent = `${seg.start.toFixed(1)}s ${seg.chord}`;
        chip.onclick = () => {
          player.currentTime = seg.start;
          player.play();
        };
        timelineEl.appendChild(chip);
      });
    }

    function updateChordDisplay(sec) {
      if (!chordSegments.length) return;
      const idx = chordSegments.findIndex(s => sec >= s.start && sec < s.end);
      if (idx === -1 || idx === currentIndex) return;

      currentIndex = idx;
      const current = chordSegments[idx];
      const next = chordSegments[idx + 1];

      nowChordEl.textContent = current.chord;
      nextChordEl.textContent = next ? next.chord : "END";
      diagramBox.innerHTML = renderDiagramSVG(current.chord);

      document.querySelectorAll(".chip").forEach(el => el.classList.remove("active"));
      const activeChip = document.getElementById(`chip-${idx}`);
      if (activeChip) {
        activeChip.classList.add("active");
        activeChip.scrollIntoView({ behavior: "smooth", block: "nearest" });
      }
    }

    // 再生中に高頻度で時間同期
    function syncLoop() {
      if (!player.paused) {
        updateChordDisplay(player.currentTime);
      }
      requestAnimationFrame(syncLoop);
    }
    player.addEventListener("seeked", () => updateChordDisplay(player.currentTime));
    requestAnimationFrame(syncLoop);
  </script>
</body>
</html>
"""


@app.get("/", response_class=HTMLResponse)
async def index():
    return HTML_PAGE


@app.post("/api/analyze")
async def analyze_media(file: UploadFile = File(...)):
    if not file.filename:
        raise HTTPException(status_code=400, detail="ファイル名が空です")

    suffix = Path(file.filename).suffix or ".bin"
    with tempfile.TemporaryDirectory() as tmpdir:
        tmp_dir_path = Path(tmpdir)
        input_path = tmp_dir_path / f"input{suffix}"
        wav_path = tmp_dir_path / "audio.wav"

        with input_path.open("wb") as f:
            shutil.copyfileobj(file.file, f)

        try:
            extract_audio_to_wav(input_path, wav_path)
            bpm, segments = estimate_chords(wav_path)
        except Exception as e:
            raise HTTPException(status_code=500, detail=str(e))

    return {"bpm": bpm, "segments": segments}


if __name__ == "__main__":
    uvicorn.run("app:app", host="127.0.0.1", port=8000, reload=True)
