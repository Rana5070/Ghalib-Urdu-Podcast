# Ghalib-Urdu-Podcast

Deep Learning course project, Phase 2 - emotion, genre and emotion-trend analysis
of Urdu podcasts, plus the Streamlit demo app.

Rana Hamad (23F0662), M Talha (23F0661)

## Contents

| Path | What it is |
|---|---|
| `ghalib-phase-2.ipynb` | the whole pipeline: data audit, Task 1-4 experiments, exported weights |
| `streamlit_app/` | Task 5 demo: `app.py`, `requirements.txt`, `weights/` (encoder config, MLP state dict, label order) |
| `report/` | `report.docx` (Word), `report.html` (print to PDF), `report.tex` (IEEEtran), figures, `build_docx.py` |
| `run_app.bat` | Windows one-click launcher: builds `.venv`, installs requirements, opens the app |

## Run the app

Windows: double-click `run_app.bat`.

Any OS:

```bash
cd streamlit_app
pip install -r requirements.txt
streamlit run app.py
```

The first run downloads the `intfloat/multilingual-e5-base` encoder (~1.1 GB);
later runs reuse the Hugging Face cache.

## Model

`multilingual-e5-base` (CLS pooling, L2-normalised) + MLP 768-256-128-12, seed 42,
best epoch 37. Held-out test: macro-F1 0.127, UAR 0.123, Cohen's kappa 0.092 over
6,211 scored clips - the report discusses why twelve overlapping emotions from a
transcript alone are hard, and how much of the signal is recoverable from context
(genre, episode-level aggregation) rather than the clips.

Data, audio and annotation CSVs are not in this repository: only code, the trained
weights and the report.
