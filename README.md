# AI-Powered Sentiment Analysis (Web App)

Give reviews -> the system classifies them (positive / negative / neutral) with VADER
and shows the table, counts, chart and new-statement test on a web page.

## Run
    pip install -r requirements.txt
    python app.py
Open http://127.0.0.1:5000 in your browser.

## Use
- Paste reviews (one per line), or upload a CSV (column `text`, optional `label`), or leave empty to use data/reviews.csv (30 samples).
- Optionally type up to 3 new statements (+ expected label) to test.
- Click Analyze. Output files are also saved in `output/`.
