# DeepCheck — AI Image & Video Forensics

A Flask web app that analyzes uploaded **images** and **YouTube videos** using the
Anthropic Claude Vision API to classify them as **AI-Generated**, **Real**,
**Screenshot**, or **Edited**.

It runs a structured forensic workflow — inspecting structural artifacts, texture
and surface patterns, lighting/shadow consistency, sensor noise, UI/screenshot
indicators, and editing traces — and returns a probability distribution plus the
specific technical flags it detected.

## Features

- **Image forensics** — drag-and-drop an image; get a classification with confidence
  and a forensic-flag breakdown.
- **Video forensics** — paste a YouTube URL; the app downloads the video, extracts
  evenly-spaced frames, and analyzes them for AI-generation artifacts and temporal
  consistency.
- **JSON API** — `POST /api/analyze` (image) and `POST /api/analyze-video` (YouTube)
  return the strict forensic JSON format for programmatic use.

## Tech stack

- **Flask** — web server and routing
- **Anthropic Claude Vision** (`claude-sonnet-4-6` by default) — the forensic analysis engine
- **Pillow** — image handling
- **yt-dlp** + **ffmpeg** — YouTube download and frame extraction (video mode)

## Setup

### 1. Clone and create a virtual environment

```bash
git clone https://github.com/MithunbalaR/<repo-name>.git
cd <repo-name>
python -m venv .venv
# Windows
.venv\Scripts\activate
# macOS / Linux
source .venv/bin/activate
```

### 2. Install dependencies

```bash
pip install -r requirements.txt
```

For **video analysis**, also install [ffmpeg](https://ffmpeg.org/download.html) and
make sure it's on your `PATH`. Image analysis works without it.

### 3. Configure your API key

```bash
cp .env.example .env
```

Then edit `.env` and set `ANTHROPIC_API_KEY` to your key from
[console.anthropic.com](https://console.anthropic.com/). You can also change the
model via `AI_MODEL_NAME` (e.g. `claude-opus-4-8` for higher accuracy).

### 4. Run

```bash
python app.py
```

Open http://127.0.0.1:5000 in your browser.

## API usage

**Analyze an image:**

```bash
curl -X POST -F "file=@photo.jpg" http://127.0.0.1:5000/api/analyze
```

**Analyze a YouTube video:**

```bash
curl -X POST -H "Content-Type: application/json" \
  -d '{"youtube_url": "https://www.youtube.com/watch?v=..."}' \
  http://127.0.0.1:5000/api/analyze-video
```

## Configuration

| Variable            | Default              | Description                                  |
| ------------------- | -------------------- | -------------------------------------------- |
| `ANTHROPIC_API_KEY` | _(required)_         | Your Anthropic API key                       |
| `AI_MODEL_NAME`     | `claude-sonnet-4-6`  | Claude model used for analysis               |
| `AI_PROVIDER`       | `anthropic`          | AI provider                                  |
| `MAX_TOKENS`        | `1000`               | Max tokens per analysis response             |

## Notes

- Max upload size: **10 MB**. Allowed image types: `jpg`, `jpeg`, `png`, `webp`.
- Uploaded files are deleted after analysis.
- This is a development server — do not use `app.run(debug=True)` in production.
  Put it behind a production WSGI server (e.g. gunicorn/waitress) instead.

## Disclaimer

Forensic classifications are **probabilistic AI assessments**, not definitive proof.
Treat results as one signal among many, not as ground truth.
