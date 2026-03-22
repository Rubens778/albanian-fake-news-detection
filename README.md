# 🇦🇱 Albanian Fake News Detection with Multilingual Transformers

[![Python 3.10+](https://img.shields.io/badge/Python-3.10+-blue)](https://python.org)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.1+-orange)](https://pytorch.org)
[![HuggingFace](https://img.shields.io/badge/HuggingFace-Transformers-yellow)](https://huggingface.co)

> **Publicly available dataset and benchmark for fake news detection in the Albanian language.**
> Fine-tuned XLM-RoBERTa combined with TF-IDF ensemble achieves **90.0% Macro-F1** on a novel 2,284-article Albanian news corpus, outperforming all baselines by +3.9% F1.

---

## 📌 Motivation

Albanian is spoken by approximately 7.5 million people across Albania, Kosovo, and the diaspora, yet it remains a low-resource language in NLP. While limited datasets and studies exist, there is no widely adopted benchmark or standardized framework for misinformation detection, motivating the need for dedicated data collection and evaluation

This project addresses that gap by:

1. **Building a publicly available Albanian fake news dataset** — 2,284 labeled articles from 27 verified news outlets
2. **Establishing strong baselines** with classical ML methods (TF-IDF + LR, SVM, Naive Bayes)
3. **Fine-tuning XLM-RoBERTa** with layer-wise learning rate decay, weighted loss, and threshold optimization
4. **Developing a complementary ensemble** that combines lexical and semantic representations to achieve state-of-the-art results
5. **Providing a reusable, production-grade pipeline** for future Albanian NLP research

---

## 📊 Results

| Model | Accuracy | Macro-F1 | ROC-AUC |
|---|---|---|---|
| Logistic Regression (TF-IDF) | 0.8576 | 0.8534 | 0.9522 |
| LinearSVC (TF-IDF, calibrated) | 0.8642 | 0.8614 | 0.9499 |
| Complement Naive Bayes | 0.8377 | 0.8318 | 0.9275 |
| XLM-RoBERTa (fine-tuned, t=0.5) | 0.7748 | 0.7569 | 0.8667 |
| XLM-RoBERTa (tuned threshold) | 0.7616 | 0.7531 | 0.8667 |
| **Ensemble (XLM-RoBERTa + LinearSVC)** | **0.9007** | **0.9000** | **0.9553** |

The ensemble model outperforms the best individual baseline (LinearSVC) by **+3.9% Macro-F1**, confirming that lexical patterns (TF-IDF) and contextual representations (XLM-RoBERTa) capture complementary signals in Albanian news text.

---

## 🗂️ Dataset

### Statistics

| Split | REAL (0) | FAKE (1) | Total |
|---|---|---|---|
| Train | 826 | 578 | 1,404 |
| Val | 303 | 178 | 301 |
| Test | 168 | 134 | 302 |
| **Total** | **1,344** | **940** | **2,284** |

### Sources

**Reliable sources (label = 0):** Panorama, Balkan Web, Shekulli, ABC News Albania, Monitor, Mapo, Top Channel, TV Klan, Exit News, Reporter, Shqiptarja, Tirana Post, Euronews Albania, Argumentum, Respublica

**Low-credibility sources (label = 1):** Syri, Lapsi, Albeu, Fjala Jone, NOA, Zemra, Revista Shenja, Politiko, Ora News, Shqip, Shqiperia, Shqiptaret

### Labeling Methodology

Labels are assigned at **source level** based on established media credibility assessments — consistent with methodology used in FakeNewsNet (Shu et al., 2018) and the LIAR dataset (Wang, 2017). Reliable sources are long-established outlets with editorial standards, cited by international newswires (Reuters, AP), or members of the Albanian Media Council. Low-credibility sources are identified by Faktoje (Albania's primary fact-checking organisation) and BIRN Albania as outlets with no editorial process, anonymous ownership, or documented histories of publishing unverified claims.

**Limitation:** Source-level labeling introduces noise; a reliable outlet may occasionally publish an inaccurate article, and vice versa. Per-article fact-checking would further improve label quality and is left for future work.

---

## 🏗️ Project Structure

```
albanian-fake-news-detection/
├── src/
│   ├── scraper.py           ← production-grade pagination scraper 
│   ├── preprocessing.py     ← text cleaning, near-dedup, stratified splits
│   ├── baseline.py          ← TF-IDF + LR / SVM / Naive Bayes baselines
│   ├── transformer.py       ← XLM-RoBERTa fine-tuning + threshold opt. + ensemble
│   └── evaluate.py          ← full evaluation, ROC curves, per-source analysis
├── notebooks/
│   ├── 01_EDA.ipynb         ← exploratory data analysis
│   ├── 02_baselines.ipynb   ← baseline experiments
│   └── 03_transformer.ipynb ← transformer training walkthrough
├── reports/
│   ├── full_comparison.png
│   ├── roc_curves_all.png
│   ├── per_source_accuracy.png
│   ├── transformer_training_curves.png
│   └── ...
├── data/
│   ├── processed/
│   │     ├──class_weights.json
│   │     ├──dataset.csv
│   │     ├──test.csv
│   │     │──train.csv
│   │     ├──val.csv
│   ├── raw    
│        ├──articles.csv
├── .gitignore
├── README.md
└── requirements.txt
```

---

## 🚀 Quickstart

### 1. Install dependencies

```bash
git clone https://github.com/Rubens778/albanian-fake-news-detection
cd albanian-fake-news-detection
pip install -r requirements.txt
```

### 2. Collect data

```bash
# Full run (~2-3 hours, internet required)
python src/scraper.py

# Debug mode — tests all sources in ~5 minutes
python src/scraper.py --debug

# Specific sources only
python src/scraper.py --sources Panorama Syri
```

### 3. Preprocess

```bash
python src/preprocessing.py
```

### 4. Train baselines

```bash
python src/baseline.py
```

### 5. Fine-tune XLM-RoBERTa + ensemble

```bash
# GPU strongly recommended (Tesla T4 on Kaggle free tier works)
python src/transformer.py
```

### 6. Full evaluation

```bash
python src/evaluate.py
```

> ⚠️ GPU is required for transformer training. All scripts were developed and tested on Kaggle (Tesla T4). Expected training time: ~15 minutes per run.

---

## 🔬 Methodology

### Data Collection

Articles were scraped via a production-grade pagination-based scraper (`scraper.py`) targeting 27 Albanian news outlets. The scraper implements:
- Redirect validation and domain normalization (www vs non-www)
- Three independent link extraction strategies: CSS selectors, URL heuristics, date-pattern regex
- Intelligent pagination with consecutive-empty-page stopping
- Per-site configuration overrides for non-standard layouts
- Automatic merging with existing datasets across runs

### Preprocessing

- HTML tag removal, URL/email stripping
- Albanian boilerplate footer phrase removal
- Preservation of Albanian-specific characters (`ë`, `ç`)
- Near-duplicate detection via text fingerprinting
- Title repeated 2× before body (improves transformer attention on headlines)
- Minimum 60-word filter after cleaning
- Stratified 70/15/15 train/validation/test split
- Class weight computation for imbalance handling (REAL: 0.899, FAKE: 1.127)

### Modelling

**Baselines:** TF-IDF (bigrams, 60k features, sublinear TF, preserved Albanian characters) with Logistic Regression, calibrated LinearSVC, and Complement Naive Bayes, all using computed class weights.

**Transformer:** `xlm-roberta-base` fine-tuned for up to 15 epochs with:
- Layer-wise learning rate decay (embeddings: 1.25e-6, layers 0–5: 2.5e-6, layers 6–11: 5e-6)
- Weighted CrossEntropy loss with class weights
- Cosine annealing LR schedule
- Gradient accumulation (effective batch size 32)
- Early stopping on validation Macro-F1 (patience=4)

**Threshold optimization:** Decision threshold searched in [0.30, 0.70] on validation set to maximise Macro-F1 (optimal: t=0.40).

**Ensemble:** Weighted average of XLM-RoBERTa and LinearSVC probability outputs; optimal weight (α=0.30 for XLM-R, 0.70 for SVM) identified via validation set search.

### Key Finding

> *On low-resource Albanian text with 1,404 training samples, lexical features (TF-IDF) capture source-specific vocabulary patterns while contextual embeddings (XLM-RoBERTa) capture semantic meaning. Neither alone achieves peak performance. Their complementarity, formalised as a probability-weighted ensemble, yields the strongest results. This finding is consistent with results reported for other low-resource languages in the multilingual NLP literature.*

---

## 📚 Related Work

- Conneau et al. (2019) — *Unsupervised Cross-lingual Representation Learning at Scale* (XLM-RoBERTa)
- Shu et al. (2018) — *FakeNewsNet: A Data Repository with News Content, Social Context and Spatiotemporal Information*
- Wang (2017) — *"Liar, Liar Pants on Fire": A New Benchmark Dataset for Fake News Detection*
- Howard & Ruder (2018) — *Universal Language Model Fine-tuning for Text Classification* (layer-wise LR decay)
- BIRN Albania & Faktoje — Albanian media credibility assessments used for source labeling

---

## ⚠️ Ethical Considerations

This dataset and model are released for research purposes only. Automated fake news detection should not be used as a sole arbiter of content credibility. Source-level labels introduce known noise. The model reflects patterns in the training sources and may not generalise to all Albanian-language contexts. Misuse for censorship or content suppression is explicitly discouraged.

---

## 👤 Author

**Rubens Qosja**
BSc Computer Science, University of New York Tirana 

[GitHub](https://github.com/Rubens778) · [Email](mailto:rqosja04@gmail.com)

---


If you use this dataset or code in your research, please cite this repository:

```bibtex

  author = {Rubens Qosja},
  title  = {Albanian Fake News Detection: Public Albanian NLP Benchmark},
  year   = {2026},
  url    = {https://github.com/Rubens776/albanian-fake-news-detection}

```
