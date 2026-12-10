# Albanian Fake News Detection

Article-level fake news detection for Albanian-language news, built from scratch:
web scraping → data pipeline → multi-model training → HTML evaluation report.

---

## Project Structure

```
.
├── scraping/          # Web scrapers for Albanian news outlets
├── pipeline/          # Cleaning, preprocessing, EDA, feature engineering
├── modeling/          # Model training, evaluation, HTML report
├── reports/           # Auto-generated plots and evaluation_report.html
└── requirements.txt
```

---

## Quick Start

### 1. Install dependencies

```bash
pip install -r requirements.txt
```

### 2. Scrape data

```bash
# All sources (takes several hours, up to ~20 000 articles)
python -m scraping.main

# Specific sources, limited articles
python -m scraping.main --sources balkanweb panorama imediat syri --limit 500
```

Output: `scraping/data/raw/dataset_raw_latest.csv`

### 3. Run the data pipeline

```bash
python -m pipeline.main --input scraping/data/raw/dataset_raw_latest.csv
```

Produces:
- `pipeline/data/processed/dataset_processed.csv` – cleaned + preprocessed text
- `pipeline/data/processed/statistical_features.csv` – handcrafted features
- `reports/eda/` – EDA plots

### 4. Train all models

```bash
# Full pipeline including XLM-RoBERTa (requires GPU for reasonable speed)
python -m modeling.train --data pipeline/data/processed/dataset_processed.csv

# Skip the transformer if no GPU
python -m modeling.train --data pipeline/data/processed/dataset_processed.csv --skip-roberta
```

### 5. Evaluate

```bash
python -m modeling.evaluate
```

### 6. Generate HTML report

```bash
python -m modeling.evaluation_report
# → reports/evaluation_report.html
```

---

## Data Sources

| Source | Label | Type |
|---|---|---|
| balkanweb.com | Real (0) | National broadcaster |
| top-channel.tv | Real (0) | National TV |
| panorama.com.al | Real (0) | Established daily |
| gazetashqip.com.al | Real (0) | Established daily |
| shqiptarja.com | Real (0) | Online newspaper |
| abcnews.al | Real (0) | News portal |
| tvklan.al | Real (0) | National TV |
| imediat.com | Fake (1) | Tabloid / clickbait |
| politike.al | Fake (1) | Partisan / low-quality |
| noa.al | Fake (1) | Tabloid |
| syri.net | Fake (1) | Partisan |
| dritare.net | Fake (1) | Low-quality portal |

---

## Models

| Model | Features |
|---|---|
| Logistic Regression | TF-IDF word (1-2g) + char (2-4g) + stats |
| LightGBM | Same feature matrix |
| XGBoost | Same feature matrix |
| XLM-RoBERTa | Raw text, fine-tuned (xlm-roberta-base) |
| Soft Voting Ensemble | Average probs of all base models |
| Stacking Ensemble | LR meta-learner on base model probs |

---

## Evaluation Metrics

Accuracy · F1 (weighted / macro / per-class) · ROC-AUC · Average Precision · MCC

All metrics, confusion matrices, ROC and PR curves are embedded in `reports/evaluation_report.html`.
