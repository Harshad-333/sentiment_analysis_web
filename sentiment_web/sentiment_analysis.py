"""Core sentiment-analysis logic (VADER) used by the web app."""
import base64, io, os
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer

BASE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(BASE, "output")
CATS = ["positive", "negative", "neutral"]
COLORS = ["#2e9e5b", "#d64545", "#e0a800"]
_an = SentimentIntensityAnalyzer()


def classify(text):
    """compound >= 0.05 positive, <= -0.05 negative, else neutral"""
    s = _an.polarity_scores(str(text))["compound"]
    label = "positive" if s >= 0.05 else "negative" if s <= -0.05 else "neutral"
    return label, round(s, 3)


def analyze(df):
    """df needs a 'text' column; optional 'label' column (manual labels)."""
    df = df.copy()
    res = df["text"].apply(classify)
    df["predicted"] = [r[0] for r in res]
    df["score"] = [r[1] for r in res]
    df.insert(0, "id", range(1, len(df) + 1))
    return df


def summary(df):
    counts = df["predicted"].value_counts().reindex(CATS, fill_value=0)
    return {c: int(counts[c]) for c in CATS}


def chart_png(counts, path=None):
    """Bar + pie chart. Saves to path (if given) and returns base64 string."""
    fig, ax = plt.subplots(1, 2, figsize=(10, 4))
    vals = [counts[c] for c in CATS]
    bars = ax[0].bar([c.capitalize() for c in CATS], vals, color=COLORS)
    ax[0].set_title("Statements per Category")
    ax[0].set_ylabel("Number of statements")
    for b in bars:
        ax[0].text(b.get_x() + b.get_width() / 2, b.get_height() + 0.05,
                   int(b.get_height()), ha="center")
    if sum(vals):
        ax[1].pie(vals, labels=[c.capitalize() for c in CATS], colors=COLORS,
                  autopct="%1.1f%%")
    ax[1].set_title("Sentiment Distribution")
    plt.tight_layout()
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=110)
    if path:
        fig.savefig(path, dpi=150)
    plt.close(fig)
    return base64.b64encode(buf.getvalue()).decode()


def save_outputs(df, tests):
    os.makedirs(OUT, exist_ok=True)
    df.to_csv(os.path.join(OUT, "classification_results.csv"), index=False)
    if tests:
        pd.DataFrame(tests).to_csv(os.path.join(OUT, "test_results.csv"), index=False)
