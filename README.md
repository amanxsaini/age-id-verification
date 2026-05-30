# Age ID Verification System

Applied AI / computer vision project that verifies a user's age from an **Aadhaar card** and confirms they are a **live person** (not a static photo) via a short webcam recording.

Modular Flask app: HTTP layer (`app.py`), verification pipeline (`core/pipeline/`), optional metrics logging (`core/storage/`), Bootstrap UI (`web/templates/`).

**Documentation:** this README is the only project guide (setup, deploy, screenshots, and API).

---

## Table of contents

- [Features](#features)
- [Tech stack](#tech-stack)
- [Setup](#setup)
- [Project structure](#project-structure)
- [Testing](#testing)
- [Configuration](#configuration)
- [Deployment](#deployment)
- [Screenshots](#screenshots)
- [Known limitations](#known-limitations)
- [Future improvements](#future-improvements)

---

## Features

- **ID upload** — JPG, PNG, or PDF Aadhaar card
- **Live verification** — browser records a short clip; user blinks during capture
- **Quality gates** — OpenCV blur/brightness with **Good / Needs Improvement** labels
- **Blink liveness** — MediaPipe Face Mesh + Eye Aspect Ratio (runs before OCR)
- **Face match** — ID portrait vs best live video frame (normalized landmarks)
- **OCR + age gate** — EasyOCR with EXIF fix, rotation probe, and deskew
- **Structured JSON API** — per-stage results (`idQuality`, `liveness`, `faceMatch`, `ocr`)
- **Privacy-minded** — temp files deleted per request; SQLite log stores metrics only (no ID images or DOB)

**Pipeline order:** ID quality → liveness → face match → OCR → video frame quality → age check (18+ default).

---

## Tech stack

| Layer | Technology |
|-------|------------|
| Backend | Python 3.11, Flask |
| Vision | OpenCV, MediaPipe 0.10.9, EasyOCR |
| Frontend | HTML, Bootstrap, `MediaRecorder` |
| Config / tests | `python-dotenv`, pytest, GitHub Actions |
| Production | Gunicorn (`Procfile`) |

OCR uses **EasyOCR** (not PyTesseract). Pin **mediapipe==0.10.9** on macOS (newer versions break legacy Face Mesh).

---

## Setup

**Prerequisites:** Python 3.11, webcam, [Poppler](https://github.com/oschwartz10612/poppler-windows/releases) only for PDF uploads.

```bash
git clone https://github.com/amanxsaini/age-id-verification
cd age-id-verification
bash scripts/setup_venv.sh    # venv + deps + .env from .env.example
source venv/bin/activate
python app.py                 # or: bash scripts/run.sh
```

Open [http://127.0.0.1:5000](http://127.0.0.1:5000) — upload ID, **Start Live Verification** (blink while recording), **Verify Age**.

EasyOCR downloads ~100 MB of weights on the first verification. Restart the server after editing `.env`.

| Endpoint | Purpose |
|----------|---------|
| `GET /health` | Smoke check |
| `POST /verify` | Multipart: `id_card`, `liveness_video` |

---

## Project structure

```
age-id-verification/
├── app.py
├── config.py
├── core/
│   ├── pipeline/          # verify, quality, liveness, face_match, ocr, preprocess
│   └── storage/           # optional SQLite metrics log
├── web/
│   └── templates/
│       └── index.html
├── tests/
├── scripts/               # setup_venv.sh, run.sh, evaluate_ocr.py
└── docs/
    └── screenshots/       # portfolio images (optional)
```

| Location | Role |
|----------|------|
| Repo root | `requirements.txt`, `.env.example`, `Procfile`, `pytest.ini`, `.github/workflows/ci.yml` |
| Gitignored | `venv/`, `temp/`, `uploads/`, `data/` |

---

## Testing

```bash
pytest
pytest --cov=core.pipeline --cov=core.storage --cov-report=term-missing   # matches CI
```

Covers OCR parsing, preprocessing, quality, liveness, face match, mocked `/verify`, and storage logging.

---

## Configuration

Copy `.env.example` to `.env`. Common tunables:

| Variable | Default | Purpose |
|----------|---------|---------|
| `MIN_AGE` | 18 | Minimum age to pass |
| `MIN_BLUR_SCORE` | 80 | Sharpness threshold |
| `MIN_BRIGHTNESS` / `MAX_BRIGHTNESS` | 40 / 220 | Lighting bounds |
| `MIN_BLINKS_REQUIRED` | 1 | Liveness blinks required |
| `MAX_FACE_MATCH_DISTANCE` | 0.42 | Face match strictness (lower = stricter)|
| `EASYOCR_LANGUAGES` | en,hi | OCR languages |
| `ENABLE_VERIFICATION_LOG` | true | SQLite metrics log |

Full list: `.env.example`.

---

## Deployment

### Gunicorn start command

Used by `Procfile` and cloud hosts:

```bash
gunicorn -w 1 --threads 2 -b 0.0.0.0:$PORT --timeout 180 app:app
```

On Render/Railway, `$PORT` is set automatically. Use `--timeout 180` for EasyOCR and MediaPipe on cold requests.

### Environment variables

Set in the host dashboard (copy from `.env.example`):

| Variable | Production |
|----------|------------|
| `FLASK_DEBUG` | `false` |
| `SECRET_KEY` | Strong random secret |
| `EASYOCR_GPU` | `false` on free CPU tiers |
| `ENABLE_VERIFICATION_LOG` | `true` or `false` |

Use the same threshold variables as local dev when needed (`MIN_AGE`, blur/brightness, EAR, face-match, liveness timing).

EasyOCR downloads ~100 MB on the first verify. Free tiers may sleep; cold starts are slow.

### Render

1. Push the repo to GitHub.
2. [Render](https://render.com) → **New Web Service** → connect the repo.
3. **Runtime:** Python 3.11
4. **Build:** `pip install -r requirements.txt`
5. **Start:** Gunicorn command above
6. Environment variables from `.env.example`
7. Confirm `GET /health` → `{"status":"ok",...}`

### Railway

Same build and start command as Render. Python 3.11 via service settings or `runtime.txt`.

### Local production test

```bash
source venv/bin/activate
gunicorn -w 1 -b 127.0.0.1:5000 --timeout 180 app:app
curl http://127.0.0.1:5000/health
```

---

## Screenshots

**Upload & live verification** (`docs/screenshots/upload-ui.png`)

![Upload UI](docs/screenshots/upload-ui.png)

**Successful verification** (`docs/screenshots/verification-result.png`) — redacted DOB/age placeholders for the portfolio

![Verification result](docs/screenshots/verification-result.png)

---

## Known limitations

- Demo / portfolio scope — not production KYC or legal compliance
- Face match uses landmark geometry, not deep face recognition
- Liveness is blink-based only (no replay/deepfake detection)
- OCR quality depends on card image; first EasyOCR run is slow
- WebM recording may decode differently across OS/codecs
- PDF uploads need Poppler on the server
- No EasyOCR reader cache between requests yet

---

## Future improvements

- Stronger anti-spoofing (pose challenge, dedicated liveness models)
- Cache EasyOCR reader across requests
- Faster OCR when DOB is found at 0° without rotation probes
- MP4 fallback when WebM fails on OpenCV
- Live demo URL on Render/Railway
