# Ghalib — Urdu podcast emotion app

Streamlit demo for the Phase 2 model: a 12-class emotion classifier on top of
`intfloat/multilingual-e5-base` (CLS pooling, L2-normalised vectors).

**Deep Learning course project, Phase 2**
Rana Hamad (23F0662), M Talha (23F0661)

## What the app does

- Accepts a CSV of one transcribed episode with at least `start_s` and `transcript`.
  If `human_transcript` is present it is used instead, because that is the text the
  exported model was trained on.
- Checks the columns and shows an explicit error when one is missing, plus a warning
  for rows it had to drop.
- Predicts one of the 12 emotions for every clip, with a confidence, and offers the
  whole table as a CSV download (including all 12 class probabilities).
- Draws the emotion trend over the episode (share of each emotion in every 5-minute
  bin) and a per-clip timeline.

The encoder and classifier are loaded once per session (`st.cache_resource`); an
episode of about 150 clips takes a few seconds on a free CPU. No data, audio or
labels are stored in this repository — only code and the trained weights.

## Run locally

### Windows, one click

Double-click `run_app.bat` in the project folder (the one that contains
`streamlit_app\`). It finds a Python 3.11-3.13, creates `.venv` beside itself,
installs this requirements file once, then opens http://127.0.0.1:8501.
The first double-click takes a few minutes (torch, then the encoder download);
later ones start in seconds. Deleting `.venv` is always safe - the next run
rebuilds it.

### Any OS, by hand

```bash
pip install -r requirements.txt
streamlit run app.py
```

Then open http://localhost:8501. The first run downloads the e5 encoder (~1.1 GB)
into the Hugging Face cache; later runs reuse it.

`transformers` is pinned to 4.46.3 in `requirements.txt`. Versions in the 4.5x line
abort on this model with `additional_chat_templates does not exist on "main"` while
they load the tokenizer; 4.46.3 was verified locally with the exported weights.

## Verified locally

- Weights load with `strict=True` (8 tensors) and the predicted labels match the
  notebook's exported `error_analysis.csv` on 25/25 clips.
- A 50-clip CSV is validated, embedded and scored in about 25 s on a laptop CPU.
- A CSV without `transcript` is rejected with the explicit missing-column message.

## Deploy on Streamlit Community Cloud

1. Push this folder (`app.py`, `requirements.txt`, `weights/`) to a public repository.
   Do not add data, audio or annotation CSVs.
2. On share.streamlit.io choose **New app**, pick the repository and `app.py`.
3. Select Python 3.11 (the pinned `torch==2.5.1+cpu` needs 3.12 or older; with 3.13 the
   unpinned fallback line is used).
4. Deploy and copy the public URL into the report and the submission form.

## Files

| File | Purpose |
|---|---|
| `app.py` | the whole app: encoder, head, validation, charts |
| `weights/ghalib_classifier.pt` | state dict of the exported MLP (seed 42, best epoch 37) |
| `weights/config.json` | encoder name, prefix, pooling, max length, metric card |
| `weights/label_encoder.json` | the 12 class names in output order |

## Model card

Held-out test episodes (40 episodes, 6,211 scored clips, human labels):
macro-F1 0.127, UAR 0.123, Cohen's kappa 0.092. `neutral` carries F1 0.735; the rare
emotions (disgust, surprise, contempt, sarcastic, excited) are almost never predicted.
That is the honest result the report discusses — the app packages the best
*validation* model, it does not claim the classifier is production-ready.

`weights/config.json` records the pooling and normalisation; changing either silently
changes the predictions, so the app follows the file rather than hard-coding them.
