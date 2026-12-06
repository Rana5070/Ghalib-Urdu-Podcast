"""Ghalib - Urdu podcast emotion app (Deep Learning course project, Phase 2).

Loads the 12-class emotion MLP trained in ghalib-phase-2.ipynb on top of
intfloat/multilingual-e5-base (CLS pooling, L2-normalised) and applies it to a
CSV of transcribed clips that has at least the columns `start_s` and `transcript`.

Only code and trained weights live in this repository - no project data.
"""

from __future__ import annotations

import io
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModel, AutoTokenizer

# --------------------------------------------------------------------------- #
# Constants
# --------------------------------------------------------------------------- #
HERE = Path(__file__).resolve().parent
WEIGHTS_DIR = HERE / "weights"
BIN_SECONDS = 300.0  # 5-minute bins, as in Task 4 of the project
BATCH_SIZE = 32
REQUIRED_COLUMNS = ("start_s", "transcript")

EMOTION_COLOURS = {
    "sad": "#4C72B0",
    "happy": "#DD8452",
    "disgust": "#55A868",
    "surprise": "#C44E52",
    "fear": "#8172B3",
    "anger": "#937860",
    "contempt": "#DA8BC3",
    "sarcastic": "#8C8C8C",
    "neutral": "#CCB974",
    "excited": "#64B5CD",
    "sympathetic": "#B07AA1",
    "hopeful": "#59A14F",
}

# --------------------------------------------------------------------------- #
# Model
# --------------------------------------------------------------------------- #
class EmotionHead(nn.Module):
    """The 768 -> 256 -> 128 -> 12 head trained in the notebook.

    Layer order matters: the saved state_dict has keys net.0 (Linear),
    net.1 (LayerNorm), net.4 (Linear) and net.7 (Linear), with no running
    statistics anywhere, so the container must be built in exactly this
    sequence and loaded with strict=True.
    """

    def __init__(self, in_dim=768, hidden=(256, 128), dropout=(0.3, 0.2), n_classes=12):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden[0]),
            nn.LayerNorm(hidden[0]),
            nn.ReLU(),
            nn.Dropout(dropout[0]),
            nn.Linear(hidden[0], hidden[1]),
            nn.ReLU(),
            nn.Dropout(dropout[1]),
            nn.Linear(hidden[1], n_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def _read_json(name: str) -> dict:
    return json.loads((WEIGHTS_DIR / name).read_text(encoding="utf-8"))


@st.cache_resource(show_spinner=False)
def load_pipeline():
    """Load tokenizer, encoder and classifier once per Streamlit session."""
    if not (WEIGHTS_DIR / "ghalib_classifier.pt").exists():
        raise FileNotFoundError(
            f"Model weights not found in {WEIGHTS_DIR}. "
            "Copy ghalib_classifier.pt, config.json and label_encoder.json from the notebook."
        )

    config = _read_json("config.json")
    label_encoder = _read_json("label_encoder.json")

    tokenizer = AutoTokenizer.from_pretrained(config["encoder"])
    encoder = AutoModel.from_pretrained(config["encoder"]).eval()
    for parameter in encoder.parameters():
        parameter.requires_grad_(False)

    head = EmotionHead(
        in_dim=config["in_dim"],
        hidden=tuple(config["hidden"]),
        dropout=tuple(config["dropout"]),
        n_classes=len(label_encoder["classes"]),
    )
    state = torch.load(WEIGHTS_DIR / "ghalib_classifier.pt", map_location="cpu")
    if not isinstance(state, dict):
        raise ValueError("Unexpected checkpoint format: expected a state_dict.")
    head.load_state_dict(state)  # strict: a silent mismatch would corrupt predictions
    head.eval()

    return config, label_encoder, tokenizer, encoder, head


@torch.inference_mode()
def embed_texts(texts, config, tokenizer, encoder, on_progress=None) -> np.ndarray:
    """Encode texts exactly as during training: prefix, CLS/mean pooling, L2 norm."""
    vectors = []
    total = len(texts)
    for start in range(0, total, BATCH_SIZE):
        chunk = [config["prefix"] + str(text) for text in texts[start : start + BATCH_SIZE]]
        encoded = tokenizer(
            chunk,
            padding=True,
            truncation=True,
            max_length=int(config["max_length"]),
            return_tensors="pt",
        )
        hidden = encoder(**encoded).last_hidden_state
        if config["pooling"] == "cls":
            pooled = hidden[:, 0]
        else:
            mask = encoded["attention_mask"].unsqueeze(-1)
            pooled = (hidden * mask).sum(1) / mask.sum(1).clamp(min=1)
        if config["normalise"]:
            pooled = F.normalize(pooled, p=2, dim=1)
        vectors.append(pooled.float().numpy())
        if on_progress is not None:
            on_progress(min(1.0, (start + len(chunk)) / total), start + len(chunk), total)
    return np.vstack(vectors)


@torch.inference_mode()
def predict(embeddings: np.ndarray, head: EmotionHead, classes) -> tuple[np.ndarray, np.ndarray]:
    logits = head(torch.from_numpy(embeddings.astype(np.float32)))
    probabilities = F.softmax(logits, dim=1).numpy()
    return probabilities, probabilities.argmax(axis=1)


# --------------------------------------------------------------------------- #
# Data handling
# --------------------------------------------------------------------------- #
@st.cache_data(show_spinner=False)
def read_csv(raw: bytes) -> pd.DataFrame:
    for encoding in ("utf-8-sig", "utf-8", "utf-16", "cp1256"):
        try:
            return pd.read_csv(io.BytesIO(raw), encoding=encoding)
        except (UnicodeDecodeError, pd.errors.ParserError):
            continue
    raise ValueError("Could not decode the CSV. Save it as UTF-8 and try again.")


def prepare_frame(frame: pd.DataFrame) -> tuple[pd.DataFrame | None, list[str]]:
    """Validate the upload and return (usable frame, list of problems)."""
    problems: list[str] = []
    missing = [column for column in REQUIRED_COLUMNS if column not in frame.columns]
    if missing:
        problems.append(
            "Missing required column(s): "
            + ", ".join(f"`{name}`" for name in missing)
            + ". The app needs at least `start_s` and `transcript`."
        )
        return None, problems

    work = frame.copy()
    # Prefer the human-corrected transcript when the CSV carries both, because
    # that is the text the exported model was trained on.
    text_column = "human_transcript" if "human_transcript" in work.columns else "transcript"
    work["_text"] = work[text_column].fillna("").astype(str).str.strip()

    work["_start_s"] = pd.to_numeric(work["start_s"], errors="coerce")
    if work["_start_s"].isna().all():
        problems.append("Column `start_s` has no numeric values; expected seconds as numbers.")
        return None, problems

    if "end_s" in work.columns:
        work["_end_s"] = pd.to_numeric(work["end_s"], errors="coerce")
    elif "duration_s" in work.columns:
        work["_end_s"] = work["_start_s"] + pd.to_numeric(work["duration_s"], errors="coerce")
    else:
        work["_end_s"] = np.nan

    unusable = work["_text"].eq("") | work["_start_s"].isna()
    if unusable.any():
        problems.append(
            f"Dropped {int(unusable.sum())} row(s) with an empty transcript or a non-numeric `start_s`."
        )
        work = work.loc[~unusable].reset_index(drop=True)

    if work.empty:
        problems.append("No usable clips left after validation.")
        return None, problems

    work.attrs["text_column"] = text_column
    return work, problems


# --------------------------------------------------------------------------- #
# Charts
# --------------------------------------------------------------------------- #
def trend_figure(predictions: pd.DataFrame, bin_minutes: float) -> go.Figure:
    """Share of each emotion inside every 5-minute bin."""
    grouped = (
        predictions.groupby(["bin_minute", "emotion"], observed=True)
        .size()
        .rename("clips")
        .reset_index()
    )
    totals = grouped.groupby("bin_minute")["clips"].transform("sum")
    grouped["share"] = grouped["clips"] / totals

    figure = px.line(
        grouped,
        x="bin_minute",
        y="share",
        color="emotion",
        markers=True,
        color_discrete_map=EMOTION_COLOURS,
        category_orders={"emotion": list(EMOTION_COLOURS)},
        labels={"bin_minute": f"minutes from episode start ({bin_minutes:g}-min bins)", "share": "share of clips"},
        title="Emotion trend over the episode",
    )
    figure.update_traces(line={"width": 2}, marker={"size": 5})
    figure.update_layout(
        height=430,
        yaxis={"range": [0, 1], "tickformat": ".0%"},
        legend={"orientation": "v", "x": 1.01, "y": 1},
        margin={"l": 10, "r": 10, "t": 50, "b": 10},
        hovermode="closest",
    )
    return figure


def timeline_figure(predictions: pd.DataFrame) -> go.Figure:
    """One marker per clip: when it plays and what was predicted."""
    present = [emotion for emotion in EMOTION_COLOURS if emotion in set(predictions["emotion"])]
    figure = px.scatter(
        predictions,
        x="start_minute",
        y="emotion",
        color="emotion",
        color_discrete_map=EMOTION_COLOURS,
        category_orders={"emotion": present or list(EMOTION_COLOURS)},
        hover_data={"start_minute": ":.2f", "confidence": ":.3f", "preview": True},
        labels={"start_minute": "minutes from episode start", "emotion": ""},
        title="Per-clip emotion timeline",
    )
    figure.update_traces(marker={"size": 9, "line": {"width": 0.5, "color": "white"}})
    figure.update_layout(
        height=420,
        showlegend=False,
        margin={"l": 10, "r": 10, "t": 50, "b": 10},
    )
    return figure


# --------------------------------------------------------------------------- #
# Page
# --------------------------------------------------------------------------- #
def sidebar(config: dict) -> None:
    with st.sidebar:
        st.header("Ghalib")
        st.caption("Urdu podcast emotion, 12 classes")
        st.markdown(
            "**Deep Learning course project, Phase 2**  \n"
            "Rana Hamad (23F0662)  \n"
            "M Talha (23F0661)"
        )
        st.subheader("Packaged model")
        st.markdown(
            f"- encoder `{config['encoder']}`\n"
            f"- pooling `{config['pooling']}`, L2 normalised\n"
            f"- MLP {config['in_dim']} → {config['hidden'][0]} → {config['hidden'][1]} → 12\n"
            f"- trained on `{config['text_column']}`, seed {config['seed']}\n"
            f"- held-out macro-F1 **{config['metrics']['macro_f1']:.3f}**, "
            f"UAR **{config['metrics']['uar']:.3f}**, "
            f"kappa **{config['metrics']['kappa']:.3f}**"
        )
        st.warning(
            "Macro-F1 is low by design of the data: 12 overlapping emotions, "
            "about 60% neutral clips, and clips that are 24 s long. The app is a "
            "packaging demo of the best validation model, not a production classifier."
        )
        st.subheader("Expected CSV")
        st.code(
            "start_s,transcript\n"
            "0.0,آج ہم بات کریں گے\n"
            "24.5,اس معاملے میں دو رائے ہیں",
            language="text",
        )
        st.caption(
            "`end_s`/`duration_s`, `segment_id`, `episode` and `human_transcript` "
            "are used when present."
        )


def main() -> None:
    st.set_page_config(
        page_title="Ghalib - Urdu podcast emotion",
        page_icon="🎙️",
        layout="wide",
    )
    config, label_encoder, tokenizer, encoder, head = load_pipeline()
    classes = label_encoder["classes"]
    sidebar(config)

    st.title("Ghalib — Urdu podcast emotion")
    st.caption(
        "Upload a CSV of one transcribed episode (at least `start_s` and `transcript`). "
        "Every clip gets an emotion, and the episode gets a 5-minute emotion trend."
    )

    upload = st.file_uploader("Episode CSV", type=["csv"])
    if upload is None:
        st.info("No file yet. Drop in a CSV with `start_s` and `transcript` columns to start.")
        return

    try:
        raw_frame = read_csv(upload.getvalue())
    except ValueError as error:
        st.error(str(error))
        return

    frame, problems = prepare_frame(raw_frame)
    for message in problems:
        if frame is None:
            st.error(message)
    if frame is None:
        st.stop()

    for message in problems:
        st.warning(message)

    text_column = frame.attrs.get("text_column", "transcript")
    st.success(
        f"{len(frame)} clips read from `{upload.name}` "
        f"(text column: `{text_column}`)."
    )

    run = st.button("Predict emotions", type="primary")
    if not run:
        st.dataframe(frame[["start_s", text_column]].head(10))
        return

    progress = st.progress(0.0, text="Loading text encoder…")
    started = time.time()

    def on_progress(fraction, done, total):
        progress.progress(fraction, text=f"Embedding clips {done}/{total}")

    embeddings = embed_texts(frame["_text"].tolist(), config, tokenizer, encoder, on_progress)
    progress.progress(1.0, text="Classifying clips…")
    probabilities, indices = predict(embeddings, head, classes)
    elapsed = time.time() - started
    progress.empty()

    predictions = pd.DataFrame(
        {
            "start_s": frame["_start_s"].round(2),
            "end_s": frame["_end_s"].round(2),
            "emotion": [classes[index] for index in indices],
            "confidence": probabilities.max(axis=1).round(4),
        }
    )
    if "segment_id" in frame.columns:
        predictions.insert(0, "segment_id", frame["segment_id"])
    predictions["start_minute"] = (predictions["start_s"] / 60.0).round(3)
    predictions["bin_minute"] = (
        np.floor(predictions["start_s"] / BIN_SECONDS) * BIN_SECONDS / 60.0
    ).astype(int)
    predictions["preview"] = frame["_text"].str.slice(0, 90)

    counts = predictions["emotion"].value_counts()
    top = counts.index[0]
    duration = float(np.nanmax(predictions["start_s"])) / 60.0

    first, second, third, fourth = st.columns(4)
    first.metric("Clips", f"{len(predictions)}")
    second.metric("Episode length", f"{duration:.0f} min")
    third.metric("Dominant emotion", f"{top} ({counts.iloc[0] / len(predictions):.0%})")
    fourth.metric("Processing time", f"{elapsed:.1f} s")

    st.subheader("Predicted emotions")
    table = predictions[["start_s", "end_s", "emotion", "confidence", "preview"]]
    st.dataframe(table, height=340)

    download = predictions.drop(columns=["start_minute", "bin_minute"]).copy()
    for position, emotion in enumerate(classes):
        download[f"p_{emotion}"] = probabilities[:, position].round(4)
    st.download_button(
        "Download predictions as CSV",
        data=download.to_csv(index=False).encode("utf-8-sig"),
        file_name=f"{Path(upload.name).stem}_emotions.csv",
        mime="text/csv",
        type="primary",
    )

    st.subheader("Emotion trends")
    st.plotly_chart(trend_figure(predictions, BIN_SECONDS / 60.0))
    st.caption(
        "Share of clips of each emotion in every 5-minute bin of the episode. "
        "Bins without clips are absent, not zero."
    )

    st.subheader("Per-clip timeline")
    st.plotly_chart(timeline_figure(predictions))

    with st.expander("What the model is and is not"):
        st.markdown(
            f"- Text: `{config['encoder']}` with CLS pooling and L2 normalisation, "
            "prefixed with `passage:` exactly as in training.\n"
            f"- Classifier: MLP {config['in_dim']}→{config['hidden'][0]}→{config['hidden'][1]}→12 "
            f"with LayerNorm and dropout, best epoch {config.get('best_epoch', '—')}.\n"
            f"- Validation macro-F1 {config.get('val_macro_f1', float('nan')):.3f}; "
            f"held-out test macro-F1 {config['metrics']['macro_f1']:.3f}, "
            f"UAR {config['metrics']['uar']:.3f} on {config['metrics']['n_scored']} clips.\n"
            "- Rare emotions (disgust, surprise, contempt, sarcastic, excited) are rarely "
            "predicted: the model leans to `neutral`, as the confusion matrix in the report shows.\n"
            "- Predictions are text-only. The audio features available in the project data "
            "are deliberately not used, because an uploaded CSV may not carry them."
        )


if __name__ == "__main__":
    main()
