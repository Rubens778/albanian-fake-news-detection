"""
Generates a comprehensive self-contained HTML evaluation report.

Usage:
    python -m modeling.evaluation_report
    python -m modeling.evaluation_report --metrics reports/metrics.json --output reports/report.html
"""
import argparse
import base64
import json
import logging
from datetime import datetime
from io import BytesIO
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

REPORTS_DIR = Path(__file__).parent.parent / "reports"

MODEL_DISPLAY = {
    "lr":           "Logistic Regression",
    "lgbm":         "LightGBM",
    "xgb":          "XGBoost",
    "catboost":     "CatBoost",
    "roberta":      "XLM-RoBERTa-base (local)",
    "roberta_base": "XLM-RoBERTa-base (Kaggle)",
    "roberta_large":"XLM-RoBERTa-large (Kaggle)",
    "soft_voting":  "Soft Voting Ensemble",
    "stacking":     "Stacking Ensemble",
}

HTML_TEMPLATE = """<!DOCTYPE html>
<html lang="sq">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>Albanian Fake News Detection – Evaluation Report</title>
<style>
  body {{ font-family: 'Segoe UI', Arial, sans-serif; margin: 0; background: #f4f6fa; color: #222; }}
  header {{ background: linear-gradient(135deg, #1a2a4a, #2c5282); color: white; padding: 40px 60px; }}
  header h1 {{ margin: 0 0 8px; font-size: 2.2em; }}
  header p  {{ margin: 0; opacity: 0.8; font-size: 1.05em; }}
  main {{ max-width: 1200px; margin: 30px auto; padding: 0 30px 60px; }}
  section {{ background: white; border-radius: 10px; padding: 30px 35px; margin-bottom: 28px;
             box-shadow: 0 2px 8px rgba(0,0,0,0.07); }}
  h2 {{ color: #1a2a4a; border-bottom: 3px solid #2c5282; padding-bottom: 8px; margin-top: 0; }}
  h3 {{ color: #2c5282; }}
  table {{ border-collapse: collapse; width: 100%; font-size: 0.93em; }}
  th {{ background: #2c5282; color: white; padding: 10px 14px; text-align: left; }}
  td {{ padding: 9px 14px; border-bottom: 1px solid #e2e8f0; }}
  tr:hover td {{ background: #ebf4ff; }}
  .best {{ background: #d4edda !important; font-weight: bold; }}
  .metric-grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(170px, 1fr)); gap: 16px; }}
  .metric-card {{ background: #f0f4ff; border-left: 5px solid #2c5282; border-radius: 6px;
                  padding: 16px 20px; }}
  .metric-card .value {{ font-size: 2em; font-weight: bold; color: #1a2a4a; }}
  .metric-card .label {{ font-size: 0.85em; color: #666; margin-top: 4px; }}
  img {{ max-width: 100%; border-radius: 6px; margin-top: 10px; }}
  .badge {{ display: inline-block; padding: 3px 10px; border-radius: 12px;
             font-size: 0.8em; font-weight: bold; }}
  .badge-real {{ background: #d4edda; color: #155724; }}
  .badge-fake {{ background: #f8d7da; color: #721c24; }}
  footer {{ text-align: center; color: #888; font-size: 0.85em; padding: 30px; }}
</style>
</head>
<body>
<header>
  <h1>Albanian Fake News Detection</h1>
  <p>Evaluation Report &nbsp;·&nbsp; Generated {date}</p>
</header>
<main>

<section>
  <h2>Executive Summary</h2>
  <p>
    This report presents the performance of six classifiers trained to distinguish
    <span class="badge badge-real">Real</span> from
    <span class="badge badge-fake">Fake</span>
    Albanian-language news articles. The pipeline includes web scraping from
    {n_sources} Albanian news outlets, text cleaning and preprocessing,
    TF-IDF feature engineering, and the following model families:
  </p>
  <ul>
    <li><strong>Logistic Regression</strong> – TF-IDF word + char n-gram features</li>
    <li><strong>LightGBM</strong> – gradient boosting on TF-IDF + statistical features</li>
    <li><strong>XGBoost</strong> – gradient boosting on TF-IDF + statistical features</li>
    <li><strong>CatBoost</strong> – gradient boosting on TF-IDF + statistical features</li>
    <li><strong>XLM-RoBERTa</strong> – fine-tuned multilingual transformer (xlm-roberta-base / large)</li>
    <li><strong>Soft Voting Ensemble</strong> – weighted probability averaging across all models</li>
    <li><strong>Stacking Ensemble</strong> – LR + MLP meta-learner on OOF base model probs</li>
  </ul>
</section>

<section>
  <h2>Best Model Highlights</h2>
  <div class="metric-grid">
    {best_cards}
  </div>
</section>

<section>
  <h2>Full Metrics Comparison</h2>
  {metrics_table}
</section>

<section>
  <h2>Per-Class Performance</h2>
  {per_class_table}
</section>

<section>
  <h2>ROC Curves</h2>
  {roc_img}
</section>

<section>
  <h2>Precision–Recall Curves</h2>
  {pr_img}
</section>

<section>
  <h2>Confusion Matrices</h2>
  {cm_img}
</section>

<section>
  <h2>Model Comparison Bar Chart</h2>
  {comparison_img}
</section>

</main>
<footer>Albanian Fake News Detection Project &nbsp;·&nbsp; {date}</footer>
</body>
</html>
"""


def _img_to_b64(fig) -> str:
    buf = BytesIO()
    fig.savefig(buf, format="png", dpi=130, bbox_inches="tight")
    buf.seek(0)
    encoded = base64.b64encode(buf.read()).decode("utf-8")
    plt.close(fig)
    return f'<img src="data:image/png;base64,{encoded}" />'


def _embed_or_file(path: Path) -> str:
    if path.exists():
        with open(path, "rb") as f:
            encoded = base64.b64encode(f.read()).decode("utf-8")
        return f'<img src="data:image/png;base64,{encoded}" />'
    return "<p><em>Image not available – run evaluate.py first.</em></p>"


def _metrics_table(metrics: dict) -> str:
    cols = ["accuracy", "f1_weighted", "f1_macro", "f1_fake", "roc_auc", "mcc"]
    header_labels = ["Model", "Accuracy", "F1 (Weighted)", "F1 (Macro)", "F1 (Fake)", "ROC-AUC", "MCC"]

    # find best model by F1-weighted
    best_name = max(metrics, key=lambda k: metrics[k].get("f1_weighted", 0))

    rows = ""
    for name, m in metrics.items():
        cls = ' class="best"' if name == best_name else ""
        disp = MODEL_DISPLAY.get(name, name)
        cells = "".join(f'<td{cls}>{m.get(c, 0):.4f}</td>' for c in cols)
        rows += f"<tr><td{cls}><strong>{disp}</strong></td>{cells}</tr>"

    header = "".join(f"<th>{h}</th>" for h in header_labels)
    return f"<table><thead><tr>{header}</tr></thead><tbody>{rows}</tbody></table>"


def _per_class_table(metrics: dict) -> str:
    header_labels = ["Model", "Prec (Real)", "Rec (Real)", "F1 (Real)",
                     "Prec (Fake)", "Rec (Fake)", "F1 (Fake)"]
    rows = ""
    for name, m in metrics.items():
        disp = MODEL_DISPLAY.get(name, name)
        cells = (
            f'<td>{m.get("precision_real", 0):.4f}</td>'
            f'<td>{m.get("recall_real", 0):.4f}</td>'
            f'<td>{m.get("f1_real", 0):.4f}</td>'
            f'<td>{m.get("precision_fake", 0):.4f}</td>'
            f'<td>{m.get("recall_fake", 0):.4f}</td>'
            f'<td>{m.get("f1_fake", 0):.4f}</td>'
        )
        rows += f"<tr><td><strong>{disp}</strong></td>{cells}</tr>"
    header = "".join(f"<th>{h}</th>" for h in header_labels)
    return f"<table><thead><tr>{header}</tr></thead><tbody>{rows}</tbody></table>"


def _best_cards(metrics: dict) -> str:
    best = max(metrics, key=lambda k: metrics[k].get("f1_weighted", 0))
    m = metrics[best]
    disp = MODEL_DISPLAY.get(best, best)
    cards = [
        ("Best Model", disp, ""),
        ("Accuracy", f"{m['accuracy']:.4f}", "on test set"),
        ("F1 Weighted", f"{m['f1_weighted']:.4f}", "weighted average"),
        ("ROC-AUC", f"{m['roc_auc']:.4f}", "area under curve"),
        ("MCC", f"{m['mcc']:.4f}", "Matthews Correlation"),
    ]
    html = ""
    for label, value, sub in cards:
        html += f"""
        <div class="metric-card">
          <div class="value">{value}</div>
          <div class="label"><strong>{label}</strong><br>{sub}</div>
        </div>"""
    return html


def generate_report(
    metrics: dict,
    output_path: str = "reports/evaluation_report.html",
    n_sources: int = 32,
) -> None:
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    html = HTML_TEMPLATE.format(
        date=datetime.utcnow().strftime("%Y-%m-%d %H:%M UTC"),
        n_sources=n_sources,
        best_cards=_best_cards(metrics),
        metrics_table=_metrics_table(metrics),
        per_class_table=_per_class_table(metrics),
        roc_img=_embed_or_file(REPORTS_DIR / "roc_curves.png"),
        pr_img=_embed_or_file(REPORTS_DIR / "pr_curves.png"),
        cm_img=_embed_or_file(REPORTS_DIR / "confusion_matrices.png"),
        comparison_img=_embed_or_file(REPORTS_DIR / "model_comparison.png"),
    )

    with open(out, "w", encoding="utf-8") as f:
        f.write(html)
    logger.info("HTML report saved → %s", out)
    print(f"Report saved to: {out}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--metrics", default=str(REPORTS_DIR / "metrics.json"))
    parser.add_argument("--output", default=str(REPORTS_DIR / "evaluation_report.html"))
    args = parser.parse_args()

    metrics_path = Path(args.metrics)
    if not metrics_path.exists():
        print(f"Metrics file not found: {metrics_path}")
        print("Run: python -m modeling.evaluate  first.")
        return

    with open(metrics_path) as f:
        metrics = json.load(f)

    generate_report(metrics, output_path=args.output)


if __name__ == "__main__":
    main()
