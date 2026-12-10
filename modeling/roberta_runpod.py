"""
XLM-RoBERTa-large  —  Albanian fake-news detection  v5
=======================================================

WHY ALL PREVIOUS VERSIONS FAILED
----------------------------------
v1/v2: Fine-tuned encoder → memorised 19-source style shortcuts → AUC inverted on unseen sources.
v3:    128-token body + 12 frozen layers → still inverted (roberta_base_kaggle.py).
v4a:   Fully frozen linear probe → eff_AUC=0.71 but checkpoint was saving most-inverted model.
v4b:   Correct eff_AUC checkpoint + per-seed flip → val AUC recovered but test AUC unreliable:
       flip direction from 5 val sources does not generalise to 7 DIFFERENT test sources —
       different sources can invert in different directions → catastrophic failure on test.

ROOT CAUSE (all versions)
--------------------------
XLM-RoBERTa's embedding space clusters Albanian news BY SOURCE IDENTITY even with frozen weights.
A linear probe finds source-identity hyperplanes that invert on unseen sources.
The per-seed flip is a band-aid: works when all val/test sources invert together, fails when
different sources invert differently.

THIS VERSION (v5)  —  Source-Mean-Centred Linear Probe
-------------------------------------------------------
Key insight: the same SourceMeanCenterer that fixes the RF/LGBM pipeline works in embedding space.

1. Extract frozen CLS embeddings for all train/val/test (one pass, no gradient).
2. Compute per-source centroid on training set.
3. Subtract per-source centroid from TRAIN embeddings (removes source-identity axis).
4. Subtract global centroid from VAL/TEST embeddings (best proxy for unseen sources).
5. Train a small MLP (1024 → 256 → 2) on the centred embeddings.

After centring the classifier sees WITHIN-SOURCE fake/real variation, not BETWEEN-SOURCE
source identity.  The inversion is eliminated structurally — no flip needed.

EXPECTED RESULT
---------------
• val/test AUC: 0.60-0.75   (within-source real/fake signal should transfer)
• ~15 min on H100 (embedding extraction once, MLP training is seconds)
• Per-seed flip kept as safety net, but should not trigger

HOW TO USE
----------
1. On RunPod:  mkdir -p /workspace/data /workspace/outputs
2. Upload transformer_{train,val,test}.csv  →  /workspace/data/
3. Paste this file into a Jupyter cell and run.
4. Download from /workspace/outputs/:
     val_probs.npy   test_probs.npy   summary.json
     val_probs_seed*.npy   test_probs_seed*.npy   history_seed*.json
     val_probs_unweighted.npy   test_probs_unweighted.npy
5. STOP pod → verify downloads → terminate.
6. Copy val_probs.npy + test_probs.npy  →  modeling/kaggle_outputs/xlm_roberta_large/
7. Run: python -m modeling.train --data-dir data/datasets_v5
"""

# ── TOP-LEVEL CONFIG ──────────────────────────────────────────────────────────
DATASET_PATH = "/workspace/data"
OUTPUT_DIR   = "/workspace/outputs"
MODEL_SIZE   = "large"
N_SEEDS      = 5
# ─────────────────────────────────────────────────────────────────────────────

import csv, os, json, logging, random, sys
os.environ["TOKENIZERS_PARALLELISM"] = "false"
os.environ["PYTORCH_ALLOC_CONF"]     = "expandable_segments:True"
from functools import partial, reduce
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset
from sklearn.metrics import (
    accuracy_score, average_precision_score, balanced_accuracy_score,
    brier_score_loss, classification_report, confusion_matrix,
    f1_score, matthews_corrcoef, precision_score, recall_score, roc_auc_score,
)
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
print("Script loaded  —  v5 SOURCE-MEAN-CENTRED PROBE")
print(f"Python:  {sys.version}")
print(f"PyTorch: {torch.__version__}")
print(f"CUDA:    {torch.cuda.is_available()} | device: "
      f"{torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'}")
_dp = Path(DATASET_PATH)
print(f"\nLooking for CSVs in DATASET_PATH = {DATASET_PATH}")
if _dp.exists():
    print(f"  ✓ Path exists. Files: {[f.name for f in _dp.iterdir()]}")
else:
    print(f"  ✗ Path NOT found.")
print("=" * 60)

Path(OUTPUT_DIR).mkdir(parents=True, exist_ok=True)

# ── Hyperparameters ───────────────────────────────────────────────────────────
MODEL_NAME      = f"xlm-roberta-{MODEL_SIZE}"
MAX_LEN         = 512
EMBED_BATCH     = 64       # no grad → large batch OK
MLP_BATCH       = 512      # fast — operating on 1024-d vectors, not tokens
MLP_LR          = 1e-3
MLP_WEIGHT_DECAY= 1e-3
MLP_EPOCHS      = 300
MLP_PATIENCE    = 40
MLP_HIDDEN      = 256
MLP_DROPOUT     = 0.3
TITLE_MAX_TOKS  = 32
BODY_MAX_TOKS   = 380      # frozen encoder → more body = more signal, no overfitting risk

DEVICE    = torch.device("cuda" if torch.cuda.is_available() else "cpu")
USE_AMP   = DEVICE.type == "cuda"
AMP_DTYPE = torch.bfloat16 if (USE_AMP and torch.cuda.is_bf16_supported()) else torch.float16

logger.info(
    "Device: %s | AMP: %s (%s) | Model: %s | EmbedBatch: %d | Seeds: %d",
    DEVICE, USE_AMP, AMP_DTYPE, MODEL_NAME, EMBED_BATCH, N_SEEDS,
)
logger.info("Mode: SOURCE-MEAN-CENTRED PROBE (v5)")


# ── Content cleaning ──────────────────────────────────────────────────────────

def clean_content(text: str) -> str:
    if not text:
        return text
    for marker in ["©", "Copyright", "Të drejtat", "Te drejtat"]:
        pos = text.find(marker)
        if pos > 150:
            return text[:pos].strip()
    return text.strip()


# ── CSV loading ───────────────────────────────────────────────────────────────

def load_csv(path: str) -> pd.DataFrame:
    for kwargs in [
        dict(encoding="utf-8-sig"),
        dict(encoding="utf-8-sig", quoting=csv.QUOTE_ALL),
        dict(encoding="utf-8-sig", engine="python"),
    ]:
        try:
            df = pd.read_csv(path, **kwargs)
            if len(df) >= 500:
                return df
        except Exception:
            pass
    return pd.read_csv(path, encoding="utf-8-sig", quoting=csv.QUOTE_NONE,
                       escapechar="\\", on_bad_lines="skip")


# ── Reproducibility ───────────────────────────────────────────────────────────

def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark     = False


# ── Dataset for embedding extraction ─────────────────────────────────────────

class NewsDataset(Dataset):
    def __init__(self, titles, texts, labels, tokenizer):
        self.titles    = titles
        self.texts     = texts
        self.labels    = labels
        self.tokenizer = tokenizer

    def __len__(self):
        return len(self.texts)

    def __getitem__(self, idx):
        tok         = self.tokenizer
        title_ids   = tok(self.titles[idx], add_special_tokens=False)["input_ids"][:TITLE_MAX_TOKS]
        body_ids    = tok(self.texts[idx],  add_special_tokens=False)["input_ids"]
        body_budget = MAX_LEN - 4 - len(title_ids)
        body_ids    = body_ids[:min(body_budget, BODY_MAX_TOKS)]
        ids = ([tok.cls_token_id]
               + title_ids
               + [tok.sep_token_id, tok.sep_token_id]
               + body_ids
               + [tok.sep_token_id])
        return {
            "input_ids":      torch.tensor(ids, dtype=torch.long),
            "attention_mask": torch.ones(len(ids), dtype=torch.long),
            "label":          torch.tensor(self.labels[idx], dtype=torch.long),
        }


def collate_fn(batch, pad_id):
    max_len        = max(b["input_ids"].size(0) for b in batch)
    input_ids      = torch.stack([
        torch.cat([b["input_ids"],
                   torch.full((max_len - b["input_ids"].size(0),), pad_id, dtype=torch.long)])
        for b in batch
    ])
    attention_mask = torch.stack([
        torch.cat([b["attention_mask"],
                   torch.zeros(max_len - b["attention_mask"].size(0), dtype=torch.long)])
        for b in batch
    ])
    labels = torch.stack([b["label"] for b in batch])
    return {"input_ids": input_ids, "attention_mask": attention_mask, "label": labels}


def make_embed_loader(titles, texts, labels, tokenizer) -> DataLoader:
    ds  = NewsDataset(titles, texts, labels, tokenizer)
    cfn = partial(collate_fn, pad_id=tokenizer.pad_token_id)
    return DataLoader(ds, batch_size=EMBED_BATCH, shuffle=False,
                      num_workers=0, pin_memory=(DEVICE.type == "cuda"),
                      collate_fn=cfn)


# ── Embedding extraction ──────────────────────────────────────────────────────

def extract_embeddings(encoder, loader) -> np.ndarray:
    """Extract [CLS] embeddings from frozen encoder. Returns (N, hidden_size)."""
    encoder.eval()
    all_embs = []
    n_batches = len(loader)
    with torch.no_grad():
        for i, batch in enumerate(loader):
            ids  = batch["input_ids"].to(DEVICE)
            mask = batch["attention_mask"].to(DEVICE)
            with torch.amp.autocast(device_type=DEVICE.type, dtype=AMP_DTYPE, enabled=USE_AMP):
                out = encoder(input_ids=ids, attention_mask=mask)
            cls_emb = out.last_hidden_state[:, 0, :].float().cpu().numpy()
            all_embs.append(cls_emb)
            if (i + 1) % 20 == 0 or (i + 1) == n_batches:
                logger.info("  Embedding extraction: %d/%d batches", i + 1, n_batches)
    return np.vstack(all_embs)


# ── Source-Mean Centring ──────────────────────────────────────────────────────

def compute_source_centroids(embs: np.ndarray, sources: list) -> dict:
    """Compute per-source mean embedding on training set."""
    centroids = {}
    src_arr   = np.array(sources)
    for src in np.unique(src_arr):
        mask          = src_arr == src
        centroids[src] = embs[mask].mean(axis=0)
    return centroids


def centre_embeddings(embs: np.ndarray, sources: list,
                      centroids: dict, global_centroid: np.ndarray) -> np.ndarray:
    """Subtract per-source centroid (known sources) or global centroid (unseen sources)."""
    out     = embs.copy()
    src_arr = np.array(sources)
    for i, src in enumerate(src_arr):
        out[i] -= centroids.get(src, global_centroid)
    return out


# ── MLP classifier ────────────────────────────────────────────────────────────

class MLP(nn.Module):
    def __init__(self, in_dim: int, hidden: int, n_classes: int, dropout: float):
        super().__init__()
        self.net = nn.Sequential(
            nn.LayerNorm(in_dim),
            nn.Linear(in_dim, hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, n_classes),
        )
        for layer in [self.net[1], self.net[4]]:
            nn.init.normal_(layer.weight, std=0.02)
            nn.init.zeros_(layer.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class EmbeddingDataset(Dataset):
    def __init__(self, embs: np.ndarray, labels):
        self.embs   = torch.tensor(embs,               dtype=torch.float)
        self.labels = torch.tensor(list(labels),       dtype=torch.long)

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, i):
        return self.embs[i], self.labels[i]


def eval_mlp(mlp, embs: np.ndarray, labels: list, loss_fn) -> tuple:
    mlp.eval()
    loader = DataLoader(EmbeddingDataset(embs, labels), batch_size=MLP_BATCH, shuffle=False)
    total_loss, all_probs, all_labels = 0.0, [], []
    with torch.no_grad():
        for x, y in loader:
            logits = mlp(x.to(DEVICE))
            total_loss += loss_fn(logits, y.to(DEVICE)).item()
            all_probs.extend(torch.softmax(logits, dim=-1)[:, 1].cpu().tolist())
            all_labels.extend(y.tolist())
    probs = np.array(all_probs)
    try:
        auc = roc_auc_score(all_labels, probs)
    except ValueError:
        auc = 0.5
    f1 = f1_score(all_labels, (probs >= 0.5).astype(int), pos_label=1, zero_division=0)
    return total_loss / len(loader), auc, f1


def train_mlp(train_embs, train_labels, val_embs, val_labels,
              class_weights, seed) -> tuple:
    set_seed(seed)
    mlp     = MLP(train_embs.shape[1], MLP_HIDDEN, 2, MLP_DROPOUT).to(DEVICE)
    w       = torch.tensor(class_weights, dtype=torch.float).to(DEVICE)
    loss_fn = nn.CrossEntropyLoss(weight=w)
    optim   = torch.optim.AdamW(mlp.parameters(), lr=MLP_LR, weight_decay=MLP_WEIGHT_DECAY)
    sched   = torch.optim.lr_scheduler.CosineAnnealingLR(optim, T_max=MLP_EPOCHS, eta_min=1e-5)

    train_loader = DataLoader(EmbeddingDataset(train_embs, train_labels),
                              batch_size=MLP_BATCH, shuffle=True)

    best_eff_auc = 0.0
    no_improv    = 0
    best_state   = None
    history      = []

    for epoch in range(1, MLP_EPOCHS + 1):
        mlp.train()
        total_ce = 0.0
        for x, y in train_loader:
            logits = mlp(x.to(DEVICE))
            loss   = loss_fn(logits, y.to(DEVICE))
            optim.zero_grad()
            loss.backward()
            optim.step()
            total_ce += loss.item()
        sched.step()

        val_loss, val_auc, val_f1 = eval_mlp(mlp, val_embs, val_labels, loss_fn)
        eff_auc = max(val_auc, 1.0 - val_auc)

        history.append({
            "epoch": epoch,
            "train_ce": total_ce / len(train_loader),
            "val_loss": val_loss,
            "val_auc": val_auc,
            "eff_auc": eff_auc,
            "val_f1_fake": val_f1,
        })

        if epoch % 30 == 0 or epoch == 1:
            logger.info("  MLP ep %d/%d | val_loss=%.4f | AUC=%.4f | eff_AUC=%.4f | F1=%.4f",
                        epoch, MLP_EPOCHS, val_loss, val_auc, eff_auc, val_f1)

        if eff_auc > best_eff_auc:
            best_eff_auc = eff_auc
            no_improv    = 0
            best_state   = {k: v.clone() for k, v in mlp.state_dict().items()}
        else:
            no_improv += 1
            if no_improv >= MLP_PATIENCE:
                logger.info("  Early stop at ep %d (best eff_AUC=%.4f)", epoch, best_eff_auc)
                break

    mlp.load_state_dict(best_state)
    logger.info("  Best MLP eff_AUC=%.4f  (seed=%d)", best_eff_auc, seed)
    return mlp, history, best_eff_auc


def predict_mlp(mlp, embs: np.ndarray) -> np.ndarray:
    mlp.eval()
    loader = DataLoader(EmbeddingDataset(embs, [0] * len(embs)),
                        batch_size=MLP_BATCH, shuffle=False)
    probs_list = []
    with torch.no_grad():
        for x, _ in loader:
            logits = mlp(x.to(DEVICE))
            probs_list.append(torch.softmax(logits, dim=-1).cpu().numpy())
    return np.vstack(probs_list)


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    logger.info("Loading CSVs...")
    train_df = load_csv(os.path.join(DATASET_PATH, "train.csv"))
    val_df   = load_csv(os.path.join(DATASET_PATH, "val.csv"))
    test_df  = load_csv(os.path.join(DATASET_PATH, "test.csv"))

    for df in (train_df, val_df, test_df):
        df["title"]   = df["title"].fillna("").astype(str)
        df["content"] = df["content"].fillna("").astype(str)
        df["content"] = df["content"].apply(clean_content)
        df["label"]   = pd.to_numeric(df["label"], errors="coerce")
        df.dropna(subset=["label"], inplace=True)
        df["label"]   = df["label"].astype(int)
        df.reset_index(drop=True, inplace=True)

    assert len(train_df) >= 4000, f"CRITICAL: train has only {len(train_df)} rows."
    assert len(val_df)   >= 500,  f"CRITICAL: val has only {len(val_df)} rows."
    assert len(test_df)  >= 500,  f"CRITICAL: test has only {len(test_df)} rows."

    train_titles  = train_df["title"].tolist()
    train_texts   = train_df["content"].tolist()
    train_labels  = train_df["label"].tolist()
    train_sources = train_df["source"].tolist()
    val_titles    = val_df["title"].tolist()
    val_texts     = val_df["content"].tolist()
    val_labels    = val_df["label"].tolist()
    val_sources   = val_df["source"].tolist()
    test_titles   = test_df["title"].tolist()
    test_texts    = test_df["content"].tolist()
    test_labels   = test_df["label"].tolist()
    test_sources  = test_df["source"].tolist()

    logger.info("Train=%d  Val=%d  Test=%d", len(train_labels), len(val_labels), len(test_labels))

    class_weights = compute_class_weight(
        "balanced", classes=np.unique(train_labels), y=train_labels
    ).tolist()
    logger.info("Class weights: %s", dict(enumerate(class_weights)))

    # ── Load encoder (fully frozen) ───────────────────────────────────────────
    logger.info("Loading %s encoder (frozen)...", MODEL_NAME)
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    tokenizer.add_special_tokens({"additional_special_tokens": ["[MEDIA]"]})
    encoder   = AutoModel.from_pretrained(MODEL_NAME).to(DEVICE)
    encoder.resize_token_embeddings(len(tokenizer))
    for param in encoder.parameters():
        param.requires_grad = False
    n_params = sum(p.numel() for p in encoder.parameters())
    logger.info("Encoder loaded. Params (all frozen): %d  (%.1fM)", n_params, n_params / 1e6)

    # ── Extract embeddings (one pass, ~5 min on H100) ─────────────────────────
    logger.info("Extracting TRAIN embeddings...")
    train_embs = extract_embeddings(
        encoder, make_embed_loader(train_titles, train_texts, train_labels, tokenizer)
    )
    logger.info("  Train: %s", train_embs.shape)

    logger.info("Extracting VAL embeddings...")
    val_embs = extract_embeddings(
        encoder, make_embed_loader(val_titles, val_texts, val_labels, tokenizer)
    )
    logger.info("  Val: %s", val_embs.shape)

    logger.info("Extracting TEST embeddings...")
    test_embs = extract_embeddings(
        encoder, make_embed_loader(test_titles, test_texts, test_labels, tokenizer)
    )
    logger.info("  Test: %s", test_embs.shape)

    # Free GPU memory — encoder no longer needed
    del encoder
    torch.cuda.empty_cache()
    logger.info("Encoder freed from GPU.")

    # ── Source-Mean Centring ──────────────────────────────────────────────────
    logger.info("Computing source centroids and centring embeddings...")
    centroids       = compute_source_centroids(train_embs, train_sources)
    global_centroid = train_embs.mean(axis=0)

    logger.info("  %d source centroids computed", len(centroids))

    train_embs_c = centre_embeddings(train_embs, train_sources, centroids, global_centroid)
    val_embs_c   = centre_embeddings(val_embs,   val_sources,   centroids, global_centroid)
    test_embs_c  = centre_embeddings(test_embs,  test_sources,  centroids, global_centroid)

    logger.info(
        "  Norms after centring — Train: %.4f (was %.4f) | Val: %.4f (was %.4f) | Test: %.4f (was %.4f)",
        np.linalg.norm(train_embs_c, axis=1).mean(), np.linalg.norm(train_embs, axis=1).mean(),
        np.linalg.norm(val_embs_c,   axis=1).mean(), np.linalg.norm(val_embs,   axis=1).mean(),
        np.linalg.norm(test_embs_c,  axis=1).mean(), np.linalg.norm(test_embs,  axis=1).mean(),
    )


    # ── Multi-seed MLP training ───────────────────────────────────────────────
    SEEDS          = list(range(42, 42 + N_SEEDS))
    all_val_probs  = []
    all_test_probs = []
    seed_results   = []
    seed_weights   = []

    for seed_idx, seed in enumerate(SEEDS, 1):
        logger.info("\n%s\nSeed %d/%d  (seed=%d)\n%s",
                    "=" * 60, seed_idx, N_SEEDS, seed, "=" * 60)

        mlp, history, best_eff_auc = train_mlp(
            train_embs_c, train_labels, val_embs_c, val_labels, class_weights, seed
        )

        val_probs_s  = predict_mlp(mlp, val_embs_c)
        test_probs_s = predict_mlp(mlp, test_embs_c)

        # Per-seed flip — safety net; centring should make this unnecessary
        val_auc_raw = roc_auc_score(val_labels, val_probs_s[:, 1])
        if val_auc_raw < 0.5:
            logger.info("  val_AUC=%.4f < 0.5 → flipping (centring didn't fully remove inversion)",
                        val_auc_raw)
            val_probs_s  = val_probs_s[:,  ::-1].copy()
            test_probs_s = test_probs_s[:, ::-1].copy()
            flipped = True
        else:
            flipped = False

        val_auc_s  = roc_auc_score(val_labels,  val_probs_s[:, 1])
        test_auc_s = roc_auc_score(test_labels, test_probs_s[:, 1])
        val_f1_s   = f1_score(val_labels,  val_probs_s.argmax(1),  pos_label=1, zero_division=0)
        test_f1_s  = f1_score(test_labels, test_probs_s.argmax(1), pos_label=1, zero_division=0)

        logger.info(
            "Seed %d | flipped=%s | eff_AUC_ckpt=%.4f | val AUC=%.4f F1=%.4f | test AUC=%.4f F1=%.4f",
            seed, flipped, best_eff_auc, val_auc_s, val_f1_s, test_auc_s, test_f1_s,
        )

        np.save(os.path.join(OUTPUT_DIR, f"val_probs_seed{seed}.npy"),  val_probs_s)
        np.save(os.path.join(OUTPUT_DIR, f"test_probs_seed{seed}.npy"), test_probs_s)
        with open(os.path.join(OUTPUT_DIR, f"history_seed{seed}.json"), "w") as f:
            json.dump(history, f, indent=2)

        # Weight by how much above chance this seed is (higher val_AUC → higher weight)
        seed_weight = max(0.01, val_auc_s - 0.5)
        seed_weights.append(seed_weight)
        all_val_probs.append(val_probs_s * seed_weight)
        all_test_probs.append(test_probs_s * seed_weight)

        seed_results.append({
            "seed": seed, "best_eff_auc": float(best_eff_auc), "flipped": flipped,
            "val_auc": float(val_auc_s), "val_f1_fake": float(val_f1_s),
            "test_auc": float(test_auc_s), "test_f1_fake": float(test_f1_s),
            "ensemble_weight": float(seed_weight),
        })
        del mlp

    # ── Weighted ensemble ─────────────────────────────────────────────────────
    total_weight   = sum(seed_weights)
    logger.info("Seed weights: %s  (total=%.4f)",
                [round(w, 4) for w in seed_weights], total_weight)

    # Weighted average (better seeds contribute more)
    val_probs_avg  = reduce(lambda a, b: a + b, all_val_probs)  / total_weight
    test_probs_avg = reduce(lambda a, b: a + b, all_test_probs) / total_weight
    np.save(os.path.join(OUTPUT_DIR, "val_probs.npy"),  val_probs_avg)
    np.save(os.path.join(OUTPUT_DIR, "test_probs.npy"), test_probs_avg)

    # Equal-weight ensemble saved for comparison
    val_probs_eq  = np.mean([p / w for p, w in zip(all_val_probs,  seed_weights)], axis=0)
    test_probs_eq = np.mean([p / w for p, w in zip(all_test_probs, seed_weights)], axis=0)
    np.save(os.path.join(OUTPUT_DIR, "val_probs_unweighted.npy"),  val_probs_eq)
    np.save(os.path.join(OUTPUT_DIR, "test_probs_unweighted.npy"), test_probs_eq)

    # ── Threshold optimisation on val (maximise F1-fake, same as baselines) ────
    val_labels_arr  = np.array(val_labels)
    test_labels_arr = np.array(test_labels)
    val_scores      = val_probs_avg[:, 1]
    test_scores     = test_probs_avg[:, 1]

    thresholds     = np.arange(0.05, 0.96, 0.01)
    val_f1s        = [f1_score(val_labels_arr, (val_scores >= t).astype(int),
                               pos_label=1, zero_division=0) for t in thresholds]
    best_threshold  = float(thresholds[int(np.argmax(val_f1s))])
    opt_f1_fake_val = float(max(val_f1s))
    logger.info("Optimal threshold: %.2f  val F1-fake=%.4f", best_threshold, opt_f1_fake_val)

    # ── Val metrics ───────────────────────────────────────────────────────────
    avg_val_auc = float(roc_auc_score(val_labels_arr, val_scores))
    val_preds   = (val_scores >= best_threshold).astype(int)
    avg_val_f1  = float(f1_score(val_labels_arr, val_preds, pos_label=1, zero_division=0))

    # ── Test metrics (matching baseline metrics.json schema exactly) ──────────
    test_preds          = (test_scores >= best_threshold).astype(int)
    test_acc            = float(accuracy_score(test_labels_arr, test_preds))
    test_bal_acc        = float(balanced_accuracy_score(test_labels_arr, test_preds))
    test_f1_fake        = float(f1_score(test_labels_arr, test_preds, pos_label=1, zero_division=0))
    test_f1_real        = float(f1_score(test_labels_arr, test_preds, pos_label=0, zero_division=0))
    test_f1_macro       = float(f1_score(test_labels_arr, test_preds, average="macro",    zero_division=0))
    test_f1_wtd         = float(f1_score(test_labels_arr, test_preds, average="weighted", zero_division=0))
    test_prec_fake      = float(precision_score(test_labels_arr, test_preds, pos_label=1, zero_division=0))
    test_rec_fake       = float(recall_score(   test_labels_arr, test_preds, pos_label=1, zero_division=0))
    test_prec_real      = float(precision_score(test_labels_arr, test_preds, pos_label=0, zero_division=0))
    test_rec_real       = float(recall_score(   test_labels_arr, test_preds, pos_label=0, zero_division=0))
    test_auc            = float(roc_auc_score(test_labels_arr, test_scores))
    test_avg_prec       = float(average_precision_score(test_labels_arr, test_scores))
    test_mcc            = float(matthews_corrcoef(test_labels_arr, test_preds))
    test_brier          = float(brier_score_loss(test_labels_arr, test_scores))
    test_report         = classification_report(
        test_labels_arr, test_preds, target_names=["Real", "Fake"],
        digits=4, output_dict=True, zero_division=0,
    )
    cm                  = confusion_matrix(test_labels_arr, test_preds)
    tn, fp, fn, tp_val  = cm.ravel()

    # ECE — 10 equal-width bins (same method as baseline evaluator)
    def _ece(labels, probs, n_bins=10):
        bins   = np.linspace(0.0, 1.0, n_bins + 1)
        total  = len(labels)
        ece    = 0.0
        for lo, hi in zip(bins[:-1], bins[1:]):
            mask = (probs >= lo) & (probs < hi)
            if mask.sum() == 0:
                continue
            acc  = labels[mask].mean()
            conf = probs[mask].mean()
            ece += mask.sum() / total * abs(acc - conf)
        return float(ece)

    test_ece = _ece(test_labels_arr, test_scores)

    logger.info("Test metrics @ threshold=%.2f", best_threshold)
    logger.info("  AUC=%.4f | Acc=%.4f | BalAcc=%.4f | MCC=%.4f | Brier=%.4f | ECE=%.4f",
                test_auc, test_acc, test_bal_acc, test_mcc, test_brier, test_ece)
    logger.info("  Macro-F1=%.4f | Weighted-F1=%.4f | AvgPrec=%.4f",
                test_f1_macro, test_f1_wtd, test_avg_prec)
    logger.info("  Fake → P=%.4f R=%.4f F1=%.4f", test_prec_fake, test_rec_fake, test_f1_fake)
    logger.info("  Real → P=%.4f R=%.4f F1=%.4f", test_prec_real, test_rec_real, test_f1_real)
    logger.info("  CM: TP=%d TN=%d FP=%d FN=%d", tp_val, tn, fp, fn)

    # ── Per-source test breakdown (saved to summary.json, not logged) ────────
    per_source_test = {}
    for src in sorted(test_df["source"].unique()):
        mask       = test_df["source"].values == src
        src_labels = test_labels_arr[mask]
        src_scores = test_scores[mask]
        src_preds  = (src_scores >= best_threshold).astype(int)
        src_n      = int(mask.sum())
        try:
            src_auc = float(roc_auc_score(src_labels, src_scores))
        except ValueError:
            src_auc = float("nan")
        src_acc = float(accuracy_score(src_labels, src_preds))
        src_f1  = float(f1_score(src_labels, src_preds, pos_label=1, zero_division=0))
        per_source_test[src] = {"n": src_n, "auc": src_auc, "accuracy": src_acc, "f1_fake": src_f1}

    # ── Save summary.json (full detail) ───────────────────────────────────────
    summary = {
        "model": MODEL_NAME, "n_seeds": N_SEEDS, "seeds": SEEDS,
        "version": "v6-source-aware-split-source-mean-centred-probe",
        "hyperparams": {
            "mlp_lr": MLP_LR, "mlp_wd": MLP_WEIGHT_DECAY,
            "mlp_epochs": MLP_EPOCHS, "mlp_patience": MLP_PATIENCE,
            "mlp_hidden": MLP_HIDDEN, "mlp_dropout": MLP_DROPOUT,
            "embed_batch": EMBED_BATCH, "mlp_batch": MLP_BATCH,
            "title_max_toks": TITLE_MAX_TOKS, "body_max_toks": BODY_MAX_TOKS,
            "checkpoint": "eff_AUC", "flip": "per_seed_if_val_auc<0.5",
            "centring": "per-source on train; global for val/test",
            "ensemble": "weighted by (val_AUC - 0.5)",
        },
        "seed_results": seed_results,
        "seed_weights": seed_weights,
        "avg_val_auc":     float(avg_val_auc),
        "avg_val_f1_fake": float(avg_val_f1),
        "best_threshold":  best_threshold,
        "test_metrics": {
            "auc": test_auc, "avg_precision": test_avg_prec,
            "accuracy": test_acc, "balanced_accuracy": test_bal_acc,
            "f1_macro": test_f1_macro, "f1_weighted": test_f1_wtd,
            "f1_fake": test_f1_fake, "f1_real": test_f1_real,
            "precision_fake": test_prec_fake, "recall_fake": test_rec_fake,
            "precision_real": test_prec_real, "recall_real": test_rec_real,
            "mcc": test_mcc, "brier_score": test_brier, "ece": test_ece,
            "confusion_matrix": {"tp": int(tp_val), "tn": int(tn), "fp": int(fp), "fn": int(fn)},
            "classification_report": test_report,
        },
        "per_source_test": per_source_test,
    }
    with open(os.path.join(OUTPUT_DIR, "summary.json"), "w") as f:
        json.dump(summary, f, indent=2)

    # ── Save metrics.json — same schema as baseline reports/metrics.json ──────
    # Key "xlm_roberta" can be merged directly into the baselines metrics.json.
    baseline_fmt = {
        "accuracy":           test_acc,
        "balanced_accuracy":  test_bal_acc,
        "f1_weighted":        test_f1_wtd,
        "f1_macro":           test_f1_macro,
        "f1_fake":            test_f1_fake,
        "f1_real":            test_f1_real,
        "precision_fake":     test_prec_fake,
        "recall_fake":        test_rec_fake,
        "precision_real":     test_prec_real,
        "recall_real":        test_rec_real,
        "roc_auc":            test_auc,
        "avg_precision":      test_avg_prec,
        "mcc":                test_mcc,
        "brier_score":        test_brier,
        "ece":                test_ece,
        "confusion_matrix":   cm.tolist(),
        "classification_report": test_report,
        "opt_threshold":      best_threshold,
        "opt_f1_fake":        opt_f1_fake_val,
    }
    with open(os.path.join(OUTPUT_DIR, "metrics.json"), "w") as f:
        json.dump({"xlm_roberta": baseline_fmt}, f, indent=2)
    logger.info("Baseline-compatible metrics → %s/metrics.json", OUTPUT_DIR)

    report_str = classification_report(
        test_labels_arr, test_preds, target_names=["Real", "Fake"], digits=4, zero_division=0
    )

    sep = "=" * 65
    print(f"\n{sep}")
    print(f"DONE — {MODEL_NAME} v6 SOURCE-AWARE SPLIT | SOURCE-MEAN-CENTRED PROBE | {N_SEEDS} seeds")
    print(sep)
    print(f"  Per-seed flip applied : {[r['flipped']                  for r in seed_results]}")
    print(f"  Per-seed weights      : {[round(r['ensemble_weight'], 4) for r in seed_results]}")
    print(f"  Per-seed val  AUC     : {[round(r['val_auc'],  4)        for r in seed_results]}")
    print(f"  Per-seed test AUC     : {[round(r['test_auc'], 4)        for r in seed_results]}")
    print(f"  Averaged val  AUC : {avg_val_auc:.4f}  |  F1-fake @ thr={best_threshold:.2f}: {avg_val_f1:.4f}")
    print(f"  Averaged test AUC : {test_auc:.4f}  |  MCC: {test_mcc:.4f}  |  Acc: {test_acc:.4f}")
    print(f"  Macro-F1: {test_f1_macro:.4f}  |  Weighted-F1: {test_f1_wtd:.4f}")
    print(f"  Brier: {test_brier:.4f}  |  ECE: {test_ece:.4f}  |  AvgPrec: {test_avg_prec:.4f}")
    print(f"\nClassification report (threshold={best_threshold:.2f}):")
    print(report_str)
    print(f"\nOutputs saved to: {OUTPUT_DIR}")
    print(f"  summary.json       (full detail)")
    print(f"  metrics.json       (baseline-compatible schema, key='xlm_roberta')")
    print(f"  val_probs.npy      shape={val_probs_avg.shape}  (weighted ensemble)")
    print(f"  test_probs.npy     shape={test_probs_avg.shape}  (weighted ensemble)")
    print(sep)


main()
