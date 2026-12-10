"""
XLM-RoBERTa-large  —  LOSO (Leave-One-Source-Out) evaluation
=============================================================

WHAT THIS DOES
--------------
1. Load the full dataset (all sources).
2. Extract frozen CLS embeddings for all articles in one GPU pass, then free the encoder.
3. For each source fold (held-out source = test):
     a. Compute per-source centroids from the training fold.
     b. Centre train embeddings (subtract per-source mean).
     c. Centre test embeddings (subtract global mean — source is unseen).
     d. Train a small MLP (1024 → 256 → 2) with 10% of the train fold held out
        for early stopping.
     e. Collect out-of-fold (OOF) probabilities.
4. Repeat for N_SEEDS seeds and average OOF probs.
5. Compute pooled AUC, per-source accuracy/F1.
6. Save loso_summary.json and loso_oof_probs.npy.

WHY THIS IS VALID
-----------------
The encoder is fully frozen — embeddings are extracted once for the whole dataset.
The MLP only sees training-fold articles during each fold, so there is no leakage.
Source-mean centring uses only the training fold centroids, same as the cross-source run.

INPUT FILES (upload to /workspace/data/)
-----------------------------------------
Option A — single file:  all_articles.csv   (title, content, label, source)
Option B — three files:  train.csv + val.csv + test.csv  (same columns)
            → script concatenates them automatically

HOW TO USE
----------
1. On RunPod: mkdir -p /workspace/data /workspace/outputs
2. Upload your CSV(s) → /workspace/data/
3. Paste this file into a Jupyter cell and run (or: python roberta_runpod_loso.py).
4. Download from /workspace/outputs/:
     loso_summary.json
     loso_oof_probs.npy
5. STOP pod → verify download → terminate.
6. Copy loso_summary.json → modeling/xlm_roberta_outputs/loso_summary.json
7. Run: python reports/generate_final_figures.py   (will auto-include LOSO figure)

ESTIMATED RUNTIME (H100)
-------------------------
  Embedding extraction: ~5 min  (one pass over ~12K articles)
  LOSO MLP folds:       ~10 min  (~29 sources × 3 seeds, MLP is tiny)
  Total:                ~15 min
"""

# ── TOP-LEVEL CONFIG ──────────────────────────────────────────────────────────
DATASET_PATH   = "/workspace/data"
OUTPUT_DIR     = "/workspace/outputs"
MODEL_SIZE     = "large"
N_SEEDS        = 3
MIN_TEST_SIZE  = 20     # skip sources with fewer than this many articles
VAL_FRACTION   = 0.10   # fraction of each train fold used for early stopping
# ─────────────────────────────────────────────────────────────────────────────

import csv, os, json, logging, random, sys
os.environ["TOKENIZERS_PARALLELISM"] = "false"
os.environ["PYTORCH_ALLOC_CONF"]     = "expandable_segments:True"
from functools import partial
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset
from sklearn.metrics import (
    f1_score, roc_auc_score, accuracy_score, balanced_accuracy_score,
)
from sklearn.model_selection import train_test_split
from sklearn.utils.class_weight import compute_class_weight
from transformers import AutoModel, AutoTokenizer

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[logging.StreamHandler(sys.stdout)],
)
logging.getLogger("transformers.tokenization_utils_base").setLevel(logging.ERROR)
logger = logging.getLogger(__name__)

# ── Startup diagnostics ───────────────────────────────────────────────────────
print("=" * 60)
print("Script loaded  —  XLM-RoBERTa LOSO")
print(f"Python:  {sys.version}")
print(f"PyTorch: {torch.__version__}")
print(f"CUDA:    {torch.cuda.is_available()} | device: "
      f"{torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'}")
_dp = Path(DATASET_PATH)
print(f"\nLooking for CSVs in DATASET_PATH = {DATASET_PATH}")
if _dp.exists():
    print(f"  ✓ Files: {[f.name for f in _dp.iterdir()]}")
else:
    print(f"  ✗ Path NOT found.")
print("=" * 60)

Path(OUTPUT_DIR).mkdir(parents=True, exist_ok=True)

# ── Hyperparameters ───────────────────────────────────────────────────────────
MODEL_NAME      = f"xlm-roberta-{MODEL_SIZE}"
MAX_LEN         = 512
EMBED_BATCH     = 64
MLP_BATCH       = 512
MLP_LR          = 1e-3
MLP_WEIGHT_DECAY= 1e-3
MLP_EPOCHS      = 300
MLP_PATIENCE    = 40
MLP_HIDDEN      = 256
MLP_DROPOUT     = 0.3
TITLE_MAX_TOKS  = 32
BODY_MAX_TOKS   = 380

DEVICE    = torch.device("cuda" if torch.cuda.is_available() else "cpu")
USE_AMP   = DEVICE.type == "cuda"
AMP_DTYPE = torch.bfloat16 if (USE_AMP and torch.cuda.is_bf16_supported()) else torch.float16

logger.info("Device: %s | AMP: %s | Model: %s | Seeds: %d", DEVICE, USE_AMP, MODEL_NAME, N_SEEDS)


# ── Helpers ───────────────────────────────────────────────────────────────────

def clean_content(text: str) -> str:
    if not text:
        return text
    for marker in ["©", "Copyright", "Të drejtat", "Te drejtat"]:
        pos = text.find(marker)
        if pos > 150:
            return text[:pos].strip()
    return text.strip()


def load_csv(path: str) -> pd.DataFrame:
    for kwargs in [
        dict(encoding="utf-8-sig"),
        dict(encoding="utf-8-sig", quoting=csv.QUOTE_ALL),
        dict(encoding="utf-8-sig", engine="python"),
    ]:
        try:
            df = pd.read_csv(path, **kwargs)
            if len(df) >= 100:
                return df
        except Exception:
            pass
    return pd.read_csv(path, encoding="utf-8-sig", quoting=csv.QUOTE_NONE,
                       escapechar="\\", on_bad_lines="skip")


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark     = False


# ── Dataset / Embedding extraction ───────────────────────────────────────────

class NewsDataset(Dataset):
    def __init__(self, titles, texts, labels, tokenizer):
        self.titles = titles; self.texts = texts
        self.labels = labels; self.tokenizer = tokenizer

    def __len__(self): return len(self.texts)

    def __getitem__(self, idx):
        tok       = self.tokenizer
        title_ids = tok(self.titles[idx], add_special_tokens=False)["input_ids"][:TITLE_MAX_TOKS]
        body_ids  = tok(self.texts[idx],  add_special_tokens=False)["input_ids"]
        budget    = MAX_LEN - 4 - len(title_ids)
        body_ids  = body_ids[:min(budget, BODY_MAX_TOKS)]
        ids = ([tok.cls_token_id] + title_ids
               + [tok.sep_token_id, tok.sep_token_id]
               + body_ids + [tok.sep_token_id])
        return {
            "input_ids":      torch.tensor(ids, dtype=torch.long),
            "attention_mask": torch.ones(len(ids), dtype=torch.long),
            "label":          torch.tensor(self.labels[idx], dtype=torch.long),
        }


def collate_fn(batch, pad_id):
    max_len = max(b["input_ids"].size(0) for b in batch)
    input_ids = torch.stack([
        torch.cat([b["input_ids"],
                   torch.full((max_len - b["input_ids"].size(0),), pad_id, dtype=torch.long)])
        for b in batch
    ])
    attention_mask = torch.stack([
        torch.cat([b["attention_mask"],
                   torch.zeros(max_len - b["attention_mask"].size(0), dtype=torch.long)])
        for b in batch
    ])
    return {
        "input_ids": input_ids,
        "attention_mask": attention_mask,
        "label": torch.stack([b["label"] for b in batch]),
    }


def extract_embeddings(encoder, titles, texts, labels, tokenizer) -> np.ndarray:
    ds  = NewsDataset(titles, texts, labels, tokenizer)
    cfn = partial(collate_fn, pad_id=tokenizer.pad_token_id)
    loader = DataLoader(ds, batch_size=EMBED_BATCH, shuffle=False,
                        num_workers=0, pin_memory=(DEVICE.type == "cuda"), collate_fn=cfn)
    encoder.eval()
    all_embs = []
    n_batches = len(loader)
    with torch.no_grad():
        for i, batch in enumerate(loader):
            ids  = batch["input_ids"].to(DEVICE)
            mask = batch["attention_mask"].to(DEVICE)
            with torch.amp.autocast(device_type=DEVICE.type, dtype=AMP_DTYPE, enabled=USE_AMP):
                out = encoder(input_ids=ids, attention_mask=mask)
            all_embs.append(out.last_hidden_state[:, 0, :].float().cpu().numpy())
            if (i + 1) % 20 == 0 or (i + 1) == n_batches:
                logger.info("  Embedding: %d/%d batches", i + 1, n_batches)
    return np.vstack(all_embs)


# ── Source-Mean Centring ──────────────────────────────────────────────────────

def centre_fold(embs: np.ndarray, sources_all: np.ndarray,
                train_idx: np.ndarray, test_idx: np.ndarray):
    """Centre using per-source means from the training fold only."""
    train_embs  = embs[train_idx]
    train_srcs  = sources_all[train_idx]
    global_mean = train_embs.mean(axis=0)

    centroids = {}
    for src in np.unique(train_srcs):
        mask = train_srcs == src
        centroids[src] = train_embs[mask].mean(axis=0)

    def _centre(idx_set):
        out = embs[idx_set].copy()
        for i, src in enumerate(sources_all[idx_set]):
            out[i] -= centroids.get(src, global_mean)
        return out

    return _centre(train_idx), _centre(test_idx)


# ── MLP ───────────────────────────────────────────────────────────────────────

class MLP(nn.Module):
    def __init__(self, in_dim, hidden, n_classes, dropout):
        super().__init__()
        self.net = nn.Sequential(
            nn.LayerNorm(in_dim),
            nn.Linear(in_dim, hidden), nn.GELU(), nn.Dropout(dropout),
            nn.Linear(hidden, n_classes),
        )
        for layer in [self.net[1], self.net[4]]:
            nn.init.normal_(layer.weight, std=0.02)
            nn.init.zeros_(layer.bias)

    def forward(self, x): return self.net(x)


class EmbDataset(Dataset):
    def __init__(self, embs, labels):
        self.embs   = torch.tensor(embs, dtype=torch.float)
        self.labels = torch.tensor(list(labels), dtype=torch.long)

    def __len__(self): return len(self.labels)
    def __getitem__(self, i): return self.embs[i], self.labels[i]


def _eval_mlp(mlp, embs, labels, loss_fn):
    mlp.eval()
    loader = DataLoader(EmbDataset(embs, labels), batch_size=MLP_BATCH, shuffle=False)
    total_loss, probs_list, labels_list = 0.0, [], []
    with torch.no_grad():
        for x, y in loader:
            logits = mlp(x.to(DEVICE))
            total_loss += loss_fn(logits, y.to(DEVICE)).item()
            probs_list.extend(torch.softmax(logits, -1)[:, 1].cpu().tolist())
            labels_list.extend(y.tolist())
    probs = np.array(probs_list)
    try:
        auc = roc_auc_score(labels_list, probs)
    except ValueError:
        auc = 0.5
    return total_loss / len(loader), auc


def train_mlp_fold(tr_embs, tr_labels, val_embs, val_labels, seed):
    """Train MLP for one LOSO fold. Returns trained MLP and best eff_AUC."""
    set_seed(seed)
    cw  = compute_class_weight("balanced", classes=np.unique(tr_labels), y=tr_labels)
    mlp = MLP(tr_embs.shape[1], MLP_HIDDEN, 2, MLP_DROPOUT).to(DEVICE)
    w   = torch.tensor(cw, dtype=torch.float).to(DEVICE)
    loss_fn = nn.CrossEntropyLoss(weight=w)
    optim   = torch.optim.AdamW(mlp.parameters(), lr=MLP_LR, weight_decay=MLP_WEIGHT_DECAY)
    sched   = torch.optim.lr_scheduler.CosineAnnealingLR(optim, T_max=MLP_EPOCHS, eta_min=1e-5)
    tr_loader = DataLoader(EmbDataset(tr_embs, tr_labels), batch_size=MLP_BATCH, shuffle=True)

    best_eff_auc, no_improv, best_state = 0.0, 0, None
    for epoch in range(1, MLP_EPOCHS + 1):
        mlp.train()
        for x, y in tr_loader:
            logits = mlp(x.to(DEVICE))
            loss   = loss_fn(logits, y.to(DEVICE))
            optim.zero_grad(); loss.backward(); optim.step()
        sched.step()

        _, val_auc = _eval_mlp(mlp, val_embs, val_labels, loss_fn)
        eff_auc = max(val_auc, 1.0 - val_auc)
        if eff_auc > best_eff_auc:
            best_eff_auc = eff_auc
            no_improv    = 0
            best_state   = {k: v.clone() for k, v in mlp.state_dict().items()}
        else:
            no_improv += 1
            if no_improv >= MLP_PATIENCE:
                break

    mlp.load_state_dict(best_state)
    return mlp, best_eff_auc


def predict_proba(mlp, embs):
    mlp.eval()
    loader = DataLoader(EmbDataset(embs, [0] * len(embs)), batch_size=MLP_BATCH, shuffle=False)
    probs_list = []
    with torch.no_grad():
        for x, _ in loader:
            probs_list.append(torch.softmax(mlp(x.to(DEVICE)), -1).cpu().numpy())
    return np.vstack(probs_list)


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    # ── Load full dataset ─────────────────────────────────────────────────────
    data_path = Path(DATASET_PATH)
    all_file  = data_path / "all_articles.csv"

    if all_file.exists():
        logger.info("Loading all_articles.csv...")
        df = load_csv(str(all_file))
    else:
        logger.info("all_articles.csv not found — concatenating train/val/test splits...")
        parts = []
        for split in ("train", "val", "test"):
            p = data_path / f"{split}.csv"
            if p.exists():
                parts.append(load_csv(str(p)))
            else:
                logger.warning("  %s not found — skipping", p)
        assert parts, "No CSV files found in DATASET_PATH."
        df = pd.concat(parts, ignore_index=True).drop_duplicates(subset=["title", "content"])
        logger.info("Concatenated %d splits → %d articles", len(parts), len(df))

    for col in ("title", "content"):
        df[col] = df[col].fillna("").astype(str)
    df["content"] = df["content"].apply(clean_content)
    df["label"]   = pd.to_numeric(df["label"], errors="coerce")
    df.dropna(subset=["label"], inplace=True)
    df["label"]   = df["label"].astype(int)
    df.reset_index(drop=True, inplace=True)

    assert "source" in df.columns, "Column 'source' not found in dataset."
    logger.info("Full dataset: %d articles | %d sources", len(df), df["source"].nunique())
    logger.info("Label distribution: %s", dict(df["label"].value_counts()))

    # Drop sources too small for LOSO
    src_sizes    = df.groupby("source").size()
    small        = set(src_sizes[src_sizes < MIN_TEST_SIZE].index)
    if small:
        logger.info("Dropping %d tiny sources (n < %d): %s", len(small), MIN_TEST_SIZE, sorted(small))
        df = df[~df["source"].isin(small)].reset_index(drop=True)

    titles  = df["title"].tolist()
    texts   = df["content"].tolist()
    labels  = df["label"].values
    sources = df["source"].values
    all_sources = sorted(df["source"].unique())
    N = len(df)
    logger.info("After filtering: %d articles | %d sources", N, len(all_sources))

    # ── Load encoder (frozen) ─────────────────────────────────────────────────
    logger.info("Loading %s encoder (frozen)...", MODEL_NAME)
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    tokenizer.add_special_tokens({"additional_special_tokens": ["[MEDIA]"]})
    encoder   = AutoModel.from_pretrained(MODEL_NAME).to(DEVICE)
    encoder.resize_token_embeddings(len(tokenizer))
    for p in encoder.parameters():
        p.requires_grad = False
    logger.info("Encoder loaded. Params: %.1fM (all frozen)", sum(p.numel() for p in encoder.parameters()) / 1e6)

    # ── Extract embeddings for ALL articles (single GPU pass) ─────────────────
    logger.info("Extracting embeddings for all %d articles...", N)
    all_embs = extract_embeddings(encoder, titles, texts, labels.tolist(), tokenizer)
    logger.info("Embeddings: %s", all_embs.shape)

    np.save(os.path.join(OUTPUT_DIR, "all_embeddings.npy"), all_embs)
    logger.info("Embeddings saved (for reference).")

    del encoder
    torch.cuda.empty_cache()
    logger.info("Encoder freed from GPU.")

    # ── LOSO loop ─────────────────────────────────────────────────────────────
    SEEDS     = list(range(42, 42 + N_SEEDS))
    oof_probs = np.zeros((N_SEEDS, N, 2), dtype=np.float32)

    per_source_results = {}
    total_folds = len(all_sources)

    for fold_idx, held_out_src in enumerate(all_sources, 1):
        test_idx  = np.where(sources == held_out_src)[0]
        train_idx = np.where(sources != held_out_src)[0]

        y_te   = labels[test_idx]
        y_tr   = labels[train_idx]
        n_test = len(test_idx)

        unique_test_labels = np.unique(y_te)
        if n_test < MIN_TEST_SIZE or len(unique_test_labels) < 2:
            label_str = "Fake" if (len(unique_test_labels) == 1 and unique_test_labels[0] == 1) else "Real"
            logger.info("[%d/%d] %-28s n=%-4d  SKIP (%s)",
                        fold_idx, total_folds, held_out_src, n_test,
                        "single class: " + label_str if len(unique_test_labels) < 2 else "too small")
            continue

        logger.info("[%d/%d] %-28s n_test=%-4d  n_train=%d",
                    fold_idx, total_folds, held_out_src, n_test, len(train_idx))

        # Centre embeddings using training fold centroids
        tr_embs_c, te_embs_c = centre_fold(all_embs, sources, train_idx, test_idx)

        seed_fold_probs = []
        for seed_idx, seed in enumerate(SEEDS):
            # Hold out a small val fraction from training fold for early stopping
            tr_sub_idx, val_sub_idx = train_test_split(
                np.arange(len(train_idx)), test_size=VAL_FRACTION,
                stratify=y_tr, random_state=seed,
            )
            tr_sub_embs  = tr_embs_c[tr_sub_idx]
            val_sub_embs = tr_embs_c[val_sub_idx]
            tr_sub_lbs   = y_tr[tr_sub_idx]
            val_sub_lbs  = y_tr[val_sub_idx]

            mlp, best_eff = train_mlp_fold(tr_sub_embs, tr_sub_lbs,
                                           val_sub_embs, val_sub_lbs, seed)

            test_probs_s = predict_proba(mlp, te_embs_c)

            # Per-seed flip if AUC < 0.5 on val sub-fold
            val_probs_s = predict_proba(mlp, val_sub_embs)
            val_auc_raw = roc_auc_score(val_sub_lbs, val_probs_s[:, 1])
            if val_auc_raw < 0.5:
                test_probs_s = test_probs_s[:, ::-1].copy()

            seed_fold_probs.append(test_probs_s)
            oof_probs[seed_idx, test_idx] = test_probs_s
            del mlp

        avg_test_probs = np.mean(seed_fold_probs, axis=0)
        avg_test_scores = avg_test_probs[:, 1]
        preds = (avg_test_scores >= 0.5).astype(int)

        try:
            fold_auc = float(roc_auc_score(y_te, avg_test_scores))
        except ValueError:
            fold_auc = float("nan")

        fold_acc  = float(accuracy_score(y_te, preds))
        fold_f1   = float(f1_score(y_te, preds, pos_label=1, zero_division=0))
        true_label = int(y_te[0])

        logger.info("  → AUC=%.4f  Acc=%.4f  F1-fake=%.4f  (true_label=%s)",
                    fold_auc if not np.isnan(fold_auc) else -1,
                    fold_acc, fold_f1,
                    "Fake" if true_label == 1 else "Real")

        per_source_results[held_out_src] = {
            "n":           n_test,
            "true_label":  true_label,
            "auc":         fold_auc,
            "accuracy":    fold_acc,
            "f1_fake":     fold_f1,
        }

    # ── Pooled OOF metrics ────────────────────────────────────────────────────
    # Average across seeds for articles that were held out
    mean_oof = oof_probs.mean(axis=0)  # (N, 2)
    pooled_scores = mean_oof[:, 1]

    # Only use articles that were actually held out (sources that weren't skipped)
    tested_sources = set(per_source_results.keys())
    valid_mask = np.array([sources[i] in tested_sources for i in range(N)])

    pooled_auc  = float(roc_auc_score(labels[valid_mask], pooled_scores[valid_mask]))
    pooled_preds = (pooled_scores[valid_mask] >= 0.5).astype(int)
    pooled_f1    = float(f1_score(labels[valid_mask], pooled_preds, pos_label=1, zero_division=0))
    pooled_acc   = float(accuracy_score(labels[valid_mask], pooled_preds))
    pooled_bal   = float(balanced_accuracy_score(labels[valid_mask], pooled_preds))

    logger.info("\n" + "=" * 65)
    logger.info("LOSO POOLED RESULTS  (n=%d, %d sources)", valid_mask.sum(), len(per_source_results))
    logger.info("  Pooled AUC:      %.4f", pooled_auc)
    logger.info("  Pooled F1-fake:  %.4f", pooled_f1)
    logger.info("  Pooled Accuracy: %.4f", pooled_acc)
    logger.info("  Balanced Acc:    %.4f", pooled_bal)
    logger.info("=" * 65)

    # ── Per-source summary ────────────────────────────────────────────────────
    fake_sources = {s: r for s, r in per_source_results.items() if r["true_label"] == 1}
    real_sources = {s: r for s, r in per_source_results.items() if r["true_label"] == 0}
    print("\nFake sources:")
    for src, r in sorted(fake_sources.items(), key=lambda x: -x[1]["accuracy"]):
        print(f"  {src:<30} n={r['n']:>4}  acc={r['accuracy']:.3f}  f1={r['f1_fake']:.3f}")
    print("\nReal sources:")
    for src, r in sorted(real_sources.items(), key=lambda x: -x[1]["accuracy"]):
        print(f"  {src:<30} n={r['n']:>4}  acc={r['accuracy']:.3f}  f1={r['f1_fake']:.3f}")

    # ── Save outputs ──────────────────────────────────────────────────────────
    np.save(os.path.join(OUTPUT_DIR, "loso_oof_probs.npy"), mean_oof)

    summary = {
        "model":        MODEL_NAME,
        "version":      "loso-source-mean-centred-probe",
        "n_seeds":      N_SEEDS,
        "seeds":        SEEDS,
        "min_test_size": MIN_TEST_SIZE,
        "val_fraction": VAL_FRACTION,
        "n_articles":   int(valid_mask.sum()),
        "n_sources":    len(per_source_results),
        "pooled": {
            "auc":              pooled_auc,
            "eff_auc":          max(pooled_auc, 1.0 - pooled_auc),
            "f1_fake":          pooled_f1,
            "accuracy":         pooled_acc,
            "balanced_accuracy": pooled_bal,
        },
        "per_source": per_source_results,
    }
    out_path = os.path.join(OUTPUT_DIR, "loso_summary.json")
    with open(out_path, "w") as f:
        json.dump(summary, f, indent=2)
    logger.info("Saved: %s", out_path)

    sep = "=" * 65
    print(f"\n{sep}")
    print(f"DONE — XLM-RoBERTa LOSO | {N_SEEDS} seeds | {len(per_source_results)} sources")
    print(sep)
    print(f"  Pooled AUC:      {pooled_auc:.4f}")
    print(f"  Pooled F1-fake:  {pooled_f1:.4f}")
    print(f"  Pooled Accuracy: {pooled_acc:.4f}")
    print(f"\nOutputs saved to: {OUTPUT_DIR}")
    print(f"  loso_summary.json   (full detail)")
    print(f"  loso_oof_probs.npy  (averaged OOF probabilities, shape={mean_oof.shape})")
    print(f"  all_embeddings.npy  (frozen CLS embeddings for all articles)")
    print(sep)


main()
