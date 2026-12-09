"""Web app: give reviews -> get classified table, counts, chart and test results."""
import io, os
import pandas as pd
from flask import Flask, render_template, request
import sentiment_analysis as sa

app = Flask(__name__)
SAMPLE = os.path.join(sa.BASE, "data", "reviews.csv")


def read_reviews(req):
    """Returns (DataFrame, error). Priority: uploaded CSV > pasted text > sample."""
    f = req.files.get("csv_file")
    if f and f.filename:
        try:
            raw = pd.read_csv(io.BytesIO(f.read()))
        except Exception:
            return None, "Could not read that CSV file."
        cols = {c.lower().strip(): c for c in raw.columns}
        tcol = cols.get("text") or cols.get("review") or raw.columns[0]
        df = pd.DataFrame({"text": raw[tcol].astype(str)})
        if "label" in cols:
            df["label"] = raw[cols["label"]].astype(str).str.lower().str.strip()
        return df.dropna(), None
    pasted = req.form.get("pasted", "").strip()
    if pasted:
        lines = [l.strip() for l in pasted.splitlines() if l.strip()]
        return pd.DataFrame({"text": lines}), None
    raw = pd.read_csv(SAMPLE)
    return raw[["text", "label"]], None


@app.route("/", methods=["GET", "POST"])
def index():
    if request.method == "GET":
        return render_template("index.html", result=None)
    df, err = read_reviews(request)
    if err or df is None or df.empty:
        return render_template("index.html", result=None, error=err or "No reviews found.")
    df = sa.analyze(df)
    counts = sa.summary(df)
    chart = sa.chart_png(counts, os.path.join(sa.OUT, "sentiment_chart.png"))

    accuracy = None
    if "label" in df.columns:
        accuracy = round((df["label"] == df["predicted"]).mean() * 100, 1)

    tests = []
    for i in (1, 2, 3):
        t = request.form.get(f"test{i}", "").strip()
        if t:
            exp = request.form.get(f"exp{i}", "")
            pred, score = sa.classify(t)
            tests.append({"statement": t, "expected": exp, "predicted": pred,
                          "score": score, "correct": (exp == pred) if exp else None})
    sa.save_outputs(df, tests)
    result = {
        "rows": df.to_dict("records"), "counts": counts, "total": len(df),
        "chart": chart, "accuracy": accuracy, "tests": tests,
        "has_label": "label" in df.columns,
    }
    return render_template("index.html", result=result)


if __name__ == "__main__":
    app.run(debug=True)
