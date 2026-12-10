"""
XLM-RoBERTa fine-tuned classifier for Albanian fake-news detection.

Changes vs v1:
  - [MEDIA] registered as special token + embedding matrix resized
  - Body truncation changed from 50/50 to 70/30 head/tail (Sun et al. 2019)
  - Title cap reduced 64 → 32 tokens (Albanian headlines ~10-20 subwords)
  - Gradient accumulation flush after last partial batch (was silently discarded)
  - Dynamic padding per batch (faster than static MAX_LEN padding)
  - Gradient checkpointing enabled (~40% less activation memory)
  - Separate clean loss function for eval (smoothed loss is misleading to monitor)
  - Early stopping on eff_AUC = max(AUC, 1-AUC) instead of F1-fake
    (threshold-independent; handles source-aware val where direction can invert)
  - AUC-ROC added to eval loop
  - Hyperparameters aligned with Kaggle script
  - num_workers=0 (avoids silent hangs on Kaggle/Colab)
  - named_parameters() cached once in _build_optimizer
  - math.ceil for n_steps (matches actual optimizer step count)
  - Layer-wise LR decay (LLRD) preserved
  - FP16/BF16 mixed precision preserved
"""
import logging
import math
import os
import random
from functools import partial
from pathlib import Path
from typing import Optional

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import f1_score, roc_auc_score
from sklearn.utils.class_weight import compute_class_weight
from torch.utils.data import DataLoader, Dataset
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    get_cosine_schedule_with_warmup,
)

logger = logging.getLogger(__name__)

_LOG_EVERY = 100   # log training progress every N batches

# ── Hyperparameters (aligned with roberta_base_kaggle.py) ────────────────────
MODEL_NAME      = "xlm-roberta-base"
MAX_LEN         = 256        # 512→256: Albanian morphology ~15-20% more tokens than English
TITLE_MAX_TOKS  = 32         # 64→32: Albanian headlines fit in ~10-20 subwords
HEAD_RATIO      = 0.70       # fraction of body budget taken from article head (Sun et al. 2019)
BATCH_SIZE      = 8          # 16→8: safe on T4 with gradient checkpointing
ACCUM_STEPS     = 8          # effective batch = 64
LEARNING_RATE   = 2e-5
WARMUP_RATIO    = 0.06
WEIGHT_DECAY    = 0.01
MAX_EPOCHS      = 12
PATIENCE        = 3
GRAD_CLIP       = 1.0
LABEL_SMOOTHING = 0.08       # 0.1→0.08: reduced but non-zero for distant supervision noise
LLRD_FACTOR     = 0.85       # bottom layer gets LR * 0.85^12 ≈ 4.3e-6


class AlbanianNewsDataset(Dataset):
    def __init__(
        self,
        texts: list[str],
        labels: list[int],
        tokenizer,
        max_len: int = MAX_LEN,
        titles: Optional[list[str]] = None,
    ):
        self.texts     = texts
        self.labels    = labels
        self.tokenizer = tokenizer
        self.max_len   = max_len
        self.titles    = titles

    def __len__(self):
        return len(self.texts)

    def __getitem__(self, idx):
        tok  = self.tokenizer
        text = self.texts[idx]

        if self.titles is not None:
            # <s> title </s></s> body </s>
            title_ids   = tok(self.titles[idx], add_special_tokens=False)["input_ids"][:TITLE_MAX_TOKS]
            body_ids    = tok(text, add_special_tokens=False)["input_ids"]
            body_budget = self.max_len - 4 - len(title_ids)   # 4 special tokens
            if len(body_ids) > body_budget:
                head_end = int(body_budget * HEAD_RATIO)
                body_ids = body_ids[:head_end] + body_ids[-(body_budget - head_end):]
            ids = ([tok.cls_token_id]
                   + title_ids
                   + [tok.sep_token_id, tok.sep_token_id]
                   + body_ids
                   + [tok.sep_token_id])
        else:
            # <s> body </s>
            body_ids    = tok(text, add_special_tokens=False)["input_ids"]
            body_budget = self.max_len - 2
            if len(body_ids) > body_budget:
                head_end = int(body_budget * HEAD_RATIO)
                body_ids = body_ids[:head_end] + body_ids[-(body_budget - head_end):]
            ids = [tok.cls_token_id] + body_ids + [tok.sep_token_id]

        return {
            "input_ids":      torch.tensor(ids, dtype=torch.long),
            "attention_mask": torch.ones(len(ids), dtype=torch.long),
            "label":          torch.tensor(self.labels[idx], dtype=torch.long),
        }


def _collate_fn(batch, pad_id: int):
    """Dynamic padding: pad each batch to its own longest sequence (faster than static MAX_LEN)."""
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
    labels = torch.stack([b["label"] for b in batch])
    return {"input_ids": input_ids, "attention_mask": attention_mask, "label": labels}


class XLMRobertaClassifier:
    def __init__(
        self,
        model_name: str = MODEL_NAME,
        num_labels: int = 2,
        device: Optional[str] = None,
        save_dir: Optional[str] = None,
        seed: int = 42,
        max_len: int = MAX_LEN,
    ):
        # Seed before anything else so weight init and data shuffling are reproducible
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
        self.seed    = seed
        self.max_len = max_len

        self.model_name = model_name
        self.num_labels = num_labels
        self.device     = torch.device(
            device or (
                "cuda" if torch.cuda.is_available() else
                "mps"  if torch.backends.mps.is_available() else "cpu"
            )
        )
        self.save_dir = Path(save_dir) if save_dir else Path("modeling/checkpoints/xlm_roberta")
        self.save_dir.mkdir(parents=True, exist_ok=True)

        self.use_amp   = self.device.type == "cuda"
        amp_dtype      = (torch.bfloat16
                          if (self.use_amp and torch.cuda.is_bf16_supported())
                          else torch.float16)
        self._amp_dtype = amp_dtype
        self.scaler     = torch.amp.GradScaler("cuda", enabled=(self.use_amp and amp_dtype == torch.float16))

        # Register [MEDIA] as a special token so it gets its own embedding
        # rather than being fragmented by SentencePiece into ▁[, MED, IA, ]
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        special = {"additional_special_tokens": ["[MEDIA]"]}
        self.tokenizer.add_special_tokens(special)

        self.model: Optional[nn.Module] = None

    # ── public interface ──────────────────────────────────────────────────────

    def fit(
        self,
        train_texts:  list[str],
        train_labels: list[int],
        val_texts:    list[str],
        val_labels:   list[int],
        epochs:       int = MAX_EPOCHS,
        batch_size:   int = BATCH_SIZE,
        class_weights: Optional[list[float]] = None,
        train_titles: Optional[list[str]] = None,
        val_titles:   Optional[list[str]] = None,
    ) -> dict:
        # Auto-compute balanced class weights if not provided
        if class_weights is None:
            cw = compute_class_weight("balanced", classes=np.unique(train_labels), y=train_labels)
            class_weights = cw.tolist()
            logger.info("Auto class weights: %s", dict(enumerate(class_weights)))

        self._init_model(class_weights)
        train_loader = self._make_loader(train_texts, train_labels, batch_size, shuffle=True,  titles=train_titles)
        val_loader   = self._make_loader(val_texts,   val_labels,   batch_size, shuffle=False, titles=val_titles)

        optimizer = self._build_optimizer()
        # math.ceil so partial final accumulation window is counted in the schedule
        n_steps   = math.ceil(len(train_loader) / ACCUM_STEPS) * epochs
        warmup    = int(n_steps * WARMUP_RATIO)
        scheduler = get_cosine_schedule_with_warmup(optimizer, warmup, n_steps)

        n_layers   = self.model.config.num_hidden_layers
        bottom_lr  = LEARNING_RATE * (LLRD_FACTOR ** n_layers)
        logger.info(
            "Training config | steps=%d warmup=%d eff_batch=%d "
            "lr_head=%.2e lr_bottom=%.2e max_len=%d seed=%d",
            n_steps, warmup, batch_size * ACCUM_STEPS,
            LEARNING_RATE, bottom_lr, self.max_len, self.seed,
        )

        best_eff_auc = -1.0
        best_epoch   = -1
        no_improve   = 0
        history      = {"train_loss": [], "val_loss": [], "val_auc": [], "val_f1_fake": []}

        for epoch in range(1, epochs + 1):
            train_loss = self._train_epoch(train_loader, optimizer, scheduler)
            val_loss, val_auc, val_f1 = self._eval_epoch(val_loader)

            # eff_AUC handles source-aware val sets where the model may learn
            # the inverted direction (AUC < 0.5 still means high discriminative power)
            eff_auc = max(val_auc, 1.0 - val_auc)

            history["train_loss"].append(train_loss)
            history["val_loss"].append(val_loss)
            history["val_auc"].append(val_auc)
            history["val_f1_fake"].append(val_f1)

            logger.info(
                "Epoch %d/%d | train_loss=%.4f | val_loss=%.4f | AUC=%.4f (eff=%.4f) | F1-fake=%.4f",
                epoch, epochs, train_loss, val_loss, val_auc, eff_auc, val_f1,
            )

            if eff_auc > best_eff_auc:
                best_eff_auc = eff_auc
                best_epoch   = epoch
                no_improve   = 0
                self._save_checkpoint("best")
                logger.info("  → checkpoint saved (eff_AUC=%.4f, raw AUC=%.4f)", eff_auc, val_auc)
            else:
                no_improve += 1
                logger.info("  → no improvement (%d/%d patience)", no_improve, PATIENCE)
                if no_improve >= PATIENCE:
                    logger.info("Early stopping triggered at epoch %d", epoch)
                    break

        self._load_checkpoint("best")
        history["best_epoch"] = best_epoch

        # ── End-of-training summary ───────────────────────────────────────────
        sep = "=" * 65
        print(f"\n{sep}")
        print(f"Training complete — {self.model_name} | seed={self.seed}")
        print(f"{sep}")
        print(f"{'Ep':>3}  {'train_loss':>10}  {'val_loss':>9}  {'val_AUC':>8}  {'val_F1-fk':>9}")
        print("-" * 65)
        for i, (tl, vl, va, vf) in enumerate(zip(
            history["train_loss"], history["val_loss"],
            history["val_auc"],    history["val_f1_fake"],
        ), 1):
            marker = " ◄ best" if i == best_epoch else ""
            print(f"{i:>3}  {tl:>10.4f}  {vl:>9.4f}  {va:>8.4f}  {vf:>9.4f}{marker}")
        print(sep)
        print(f"Best epoch: {best_epoch}  eff_AUC: {best_eff_auc:.4f}")
        print(f"Checkpoint: {self.save_dir / 'checkpoint_best'}")
        print(sep)

        # Save history to disk alongside the checkpoint
        import json
        hist_path = self.save_dir / "training_history.json"
        with open(hist_path, "w") as f:
            json.dump(history, f, indent=2)
        logger.info("Training history saved → %s", hist_path)

        return history

    def predict_proba(
        self,
        texts:      list[str],
        batch_size: int = BATCH_SIZE,
        titles:     Optional[list[str]] = None,
    ) -> np.ndarray:
        loader = self._make_loader(texts, [0] * len(texts), batch_size, shuffle=False, titles=titles)
        self.model.eval()
        probs_list = []
        with torch.no_grad():
            for batch in loader:
                ids  = batch["input_ids"].to(self.device)
                mask = batch["attention_mask"].to(self.device)
                with torch.amp.autocast(device_type=self.device.type, dtype=self._amp_dtype, enabled=self.use_amp):
                    logits = self.model(input_ids=ids, attention_mask=mask).logits
                probs_list.append(torch.softmax(logits, dim=-1).cpu().numpy())
        return np.vstack(probs_list)

    def predict(
        self,
        texts:      list[str],
        batch_size: int = BATCH_SIZE,
        titles:     Optional[list[str]] = None,
    ) -> np.ndarray:
        return self.predict_proba(texts, batch_size, titles).argmax(axis=1)

    def save(self, path: Optional[str] = None) -> None:
        out = Path(path) if path else self.save_dir / "final"
        out.mkdir(parents=True, exist_ok=True)
        self.model.save_pretrained(str(out))
        self.tokenizer.save_pretrained(str(out))
        logger.info("Model saved → %s", out)

    def load(self, path: str) -> None:
        self.tokenizer = AutoTokenizer.from_pretrained(path)
        self.model = AutoModelForSequenceClassification.from_pretrained(
            path, num_labels=self.num_labels
        ).to(self.device)
        logger.info("Model loaded from %s", path)

    # ── internals ─────────────────────────────────────────────────────────────

    def _init_model(self, class_weights: Optional[list[float]]) -> None:
        self.model = AutoModelForSequenceClassification.from_pretrained(
            self.model_name, num_labels=self.num_labels
        ).to(self.device)

        # Resize to account for the [MEDIA] special token added in __init__
        self.model.resize_token_embeddings(len(self.tokenizer))

        # Gradient checkpointing: ~40% less activation memory, ~20% slower — needed on T4
        self.model.gradient_checkpointing_enable()

        w = torch.tensor(class_weights, dtype=torch.float).to(self.device) if class_weights else None
        self._loss_fn      = nn.CrossEntropyLoss(weight=w, label_smoothing=LABEL_SMOOTHING)
        self._eval_loss_fn = nn.CrossEntropyLoss(weight=w)   # no smoothing — cleaner val_loss signal

    def _build_optimizer(self):
        """Layer-wise LR decay: classifier head gets full LR, lower layers get exponentially less."""
        no_decay        = {"bias", "LayerNorm.weight"}
        all_named_params = list(self.model.named_parameters())   # cache once
        param_groups    = []

        # Classifier head — full LR
        head = [(n, p) for n, p in all_named_params if "classifier" in n or "pooler" in n]
        param_groups += [
            {"params": [p for n, p in head if not any(nd in n for nd in no_decay)],
             "lr": LEARNING_RATE, "weight_decay": WEIGHT_DECAY},
            {"params": [p for n, p in head if     any(nd in n for nd in no_decay)],
             "lr": LEARNING_RATE, "weight_decay": 0.0},
        ]

        # Encoder layers — LLRD
        n_layers = self.model.config.num_hidden_layers
        for layer_idx in range(n_layers - 1, -1, -1):
            depth  = (n_layers - 1) - layer_idx
            lr_l   = LEARNING_RATE * (LLRD_FACTOR ** depth)
            layer  = [(n, p) for n, p in all_named_params if f"encoder.layer.{layer_idx}." in n]
            param_groups += [
                {"params": [p for n, p in layer if not any(nd in n for nd in no_decay)],
                 "lr": lr_l, "weight_decay": WEIGHT_DECAY},
                {"params": [p for n, p in layer if     any(nd in n for nd in no_decay)],
                 "lr": lr_l, "weight_decay": 0.0},
            ]

        # Embeddings — smallest LR
        emb_lr = LEARNING_RATE * (LLRD_FACTOR ** n_layers)
        emb    = [(n, p) for n, p in all_named_params if "embeddings" in n]
        param_groups += [
            {"params": [p for n, p in emb if not any(nd in n for nd in no_decay)],
             "lr": emb_lr, "weight_decay": WEIGHT_DECAY},
            {"params": [p for n, p in emb if     any(nd in n for nd in no_decay)],
             "lr": emb_lr, "weight_decay": 0.0},
        ]

        return torch.optim.AdamW(param_groups)

    def _make_loader(self, texts, labels, batch_size, shuffle, titles=None) -> DataLoader:
        ds  = AlbanianNewsDataset(texts, labels, self.tokenizer, max_len=self.max_len, titles=titles)
        cfn = partial(_collate_fn, pad_id=self.tokenizer.pad_token_id)
        return DataLoader(
            ds, batch_size=batch_size, shuffle=shuffle,
            num_workers=0,                          # 0: avoids silent hangs on Kaggle/Colab
            pin_memory=(self.device.type == "cuda"),
            collate_fn=cfn,
        )

    def _train_epoch(self, loader: DataLoader, optimizer, scheduler) -> float:
        self.model.train()
        total_loss   = 0.0
        running_loss = 0.0
        optimizer.zero_grad()
        n_batches = len(loader)

        for step, batch in enumerate(loader):
            ids    = batch["input_ids"].to(self.device)
            mask   = batch["attention_mask"].to(self.device)
            labels = batch["label"].to(self.device)

            with torch.amp.autocast(device_type=self.device.type, dtype=self._amp_dtype, enabled=self.use_amp):
                logits = self.model(input_ids=ids, attention_mask=mask).logits
                loss   = self._loss_fn(logits, labels) / ACCUM_STEPS
            self.scaler.scale(loss).backward()

            if (step + 1) % ACCUM_STEPS == 0:
                self.scaler.unscale_(optimizer)
                nn.utils.clip_grad_norm_(self.model.parameters(), GRAD_CLIP)
                self.scaler.step(optimizer)
                self.scaler.update()
                scheduler.step()
                optimizer.zero_grad()

            batch_loss    = loss.item() * ACCUM_STEPS
            total_loss   += batch_loss
            running_loss += batch_loss

            if (step + 1) % _LOG_EVERY == 0 or (step + 1) == n_batches:
                avg_running = running_loss / min(_LOG_EVERY, (step + 1) % _LOG_EVERY or _LOG_EVERY)
                current_lr  = optimizer.param_groups[0]["lr"]
                logger.info(
                    "  [train] step %d/%d | loss=%.4f | lr=%.2e",
                    step + 1, n_batches, avg_running, current_lr,
                )
                running_loss = 0.0

        # Flush remaining gradients from the last partial accumulation window
        if n_batches % ACCUM_STEPS != 0:
            self.scaler.unscale_(optimizer)
            nn.utils.clip_grad_norm_(self.model.parameters(), GRAD_CLIP)
            self.scaler.step(optimizer)
            self.scaler.update()
            scheduler.step()
            optimizer.zero_grad()

        return total_loss / n_batches

    def _eval_epoch(self, loader: DataLoader) -> tuple[float, float, float]:
        self.model.eval()
        total_loss  = 0.0
        all_probs, all_labels = [], []

        with torch.no_grad():
            for batch in loader:
                ids    = batch["input_ids"].to(self.device)
                mask   = batch["attention_mask"].to(self.device)
                labels = batch["label"].to(self.device)

                with torch.amp.autocast(device_type=self.device.type, dtype=self._amp_dtype, enabled=self.use_amp):
                    logits = self.model(input_ids=ids, attention_mask=mask).logits
                    loss   = self._eval_loss_fn(logits, labels)   # clean loss, no smoothing

                total_loss += loss.item()
                all_probs.extend(torch.softmax(logits, dim=-1)[:, 1].cpu().tolist())
                all_labels.extend(labels.cpu().tolist())

        probs = np.array(all_probs)
        preds = (probs >= 0.5).astype(int)
        try:
            val_auc = roc_auc_score(all_labels, probs)
        except ValueError:
            val_auc = 0.5
        val_f1 = f1_score(all_labels, preds, pos_label=1, zero_division=0)
        return total_loss / len(loader), val_auc, val_f1

    def _save_checkpoint(self, tag: str) -> None:
        path = self.save_dir / f"checkpoint_{tag}"
        path.mkdir(parents=True, exist_ok=True)
        self.model.save_pretrained(str(path))
        self.tokenizer.save_pretrained(str(path))

    def _load_checkpoint(self, tag: str) -> None:
        path = self.save_dir / f"checkpoint_{tag}"
        if path.exists():
            self.model = AutoModelForSequenceClassification.from_pretrained(
                str(path), num_labels=self.num_labels
            ).to(self.device)
