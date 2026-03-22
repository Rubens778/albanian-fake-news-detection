import json
import logging
import os

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import torch
import torch.nn as nn
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR
from torch.utils.data import DataLoader, Dataset
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    get_linear_schedule_with_warmup,
)
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    roc_auc_score,
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s",
)
logger = logging.getLogger(__name__)


#config
MODEL_NAME    = "xlm-roberta-base"
MAX_LENGTH    = 256
BATCH_SIZE    = 16
GRAD_ACCUM    = 2            
NUM_EPOCHS    = 15          
LEARNING_RATE = 5e-6        
LR_DECAY      = 0.5          
WEIGHT_DECAY  = 0.01
SEED          = 42
PATIENCE      = 4           
OUTPUT_DIR    = "models/xlm-roberta-finetuned"
DEVICE        = "cuda" if torch.cuda.is_available() else "cpu"


def set_seed(seed: int):
    torch.manual_seed(seed)
    np.random.seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


#layer-wise LR decay optimizer
def get_optimizer_grouped_params(model, base_lr: float, decay: float = 0.5):
  
    no_decay = ["bias", "LayerNorm.weight", "layer_norm.weight"]

    # Group params
    embed_params      = list(model.roberta.embeddings.named_parameters())
    low_layer_params  = [(n, p) for i in range(6)  for n, p in model.roberta.encoder.layer[i].named_parameters()]
    high_layer_params = [(n, p) for i in range(6, 12) for n, p in model.roberta.encoder.layer[i].named_parameters()]
    pooler_params     = list(model.roberta.pooler.named_parameters()) if model.roberta.pooler is not None else []
    head_params       = pooler_params + list(model.classifier.named_parameters())

    def split_decay(named_params, lr):
        wd   = [p for n, p in named_params if not any(nd in n for nd in no_decay) and p.requires_grad]
        nowd = [p for n, p in named_params if     any(nd in n for nd in no_decay) and p.requires_grad]
        groups = []
        if wd:   groups.append({"params": wd,   "lr": lr, "weight_decay": WEIGHT_DECAY})
        if nowd: groups.append({"params": nowd, "lr": lr, "weight_decay": 0.0})
        return groups

    param_groups = (
        split_decay(embed_params,      base_lr * decay * decay) +
        split_decay(low_layer_params,  base_lr * decay)         +
        split_decay(high_layer_params, base_lr)                 +
        split_decay(head_params,       base_lr)
    )

    trainable = sum(p.numel() for g in param_groups for p in g["params"])
    total     = sum(p.numel() for p in model.parameters())
    logger.info(f"Layer-wise LR decay: embed={base_lr*decay*decay:.2e}  "
                f"low={base_lr*decay:.2e}  high+head={base_lr:.2e}")
    logger.info(f"Trainable: {trainable:,}/{total:,} params ({100*trainable/total:.1f}%)")
    return param_groups


#dataset and dataloader
class AlbanianNewsDataset(Dataset):
    def __init__(self, texts: list, labels: list, tokenizer, max_length: int):
        self.encodings = tokenizer(
            texts,
            max_length=max_length,
            padding="max_length",
            truncation=True,
            return_tensors="pt",
        )
        self.labels = torch.tensor(labels, dtype=torch.long)

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        return {
            "input_ids":      self.encodings["input_ids"][idx],
            "attention_mask": self.encodings["attention_mask"][idx],
            "labels":         self.labels[idx],
        }


#training and evaluation functions
def train_epoch(model, loader, optimizer, scheduler, criterion, device, grad_accum):
    model.train()
    total_loss = correct = total = 0
    optimizer.zero_grad()

    for step, batch in enumerate(loader):
        input_ids      = batch["input_ids"].to(device)
        attention_mask = batch["attention_mask"].to(device)
        labels         = batch["labels"].to(device)

        outputs = model(input_ids=input_ids, attention_mask=attention_mask)
        loss    = criterion(outputs.logits, labels) / grad_accum
        loss.backward()

        if (step + 1) % grad_accum == 0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            optimizer.zero_grad()

        total_loss += loss.item() * grad_accum
        preds       = outputs.logits.argmax(dim=-1)
        correct    += (preds == labels).sum().item()
        total      += labels.size(0)

    # Step scheduler once per epoch (CosineAnnealingLR)
    scheduler.step()
    return total_loss / len(loader), correct / total


@torch.no_grad()
def predict_proba(model, loader, device) -> tuple:
    """Returns (predictions, probabilities_of_class_1, true_labels)."""
    model.eval()
    all_preds, all_labels, all_probs = [], [], []

    for batch in loader:
        input_ids      = batch["input_ids"].to(device)
        attention_mask = batch["attention_mask"].to(device)
        labels         = batch["labels"].to(device)

        outputs = model(input_ids=input_ids, attention_mask=attention_mask)
        probs   = torch.softmax(outputs.logits, dim=-1)[:, 1].cpu().numpy()
        preds   = outputs.logits.argmax(dim=-1).cpu().numpy()

        all_preds.extend(preds)
        all_labels.extend(labels.cpu().numpy())
        all_probs.extend(probs)

    return np.array(all_preds), np.array(all_labels), np.array(all_probs)


def evaluate_with_criterion(model, loader, criterion, device) -> tuple:
    model.eval()
    total_loss = 0.0
    preds, labels, probs = predict_proba(model, loader, device)

    with torch.no_grad():
        for batch in loader:
            out     = model(
                input_ids=batch["input_ids"].to(device),
                attention_mask=batch["attention_mask"].to(device),
            )
            loss    = criterion(out.logits, batch["labels"].to(device))
            total_loss += loss.item()

    acc      = accuracy_score(labels, preds)
    macro_f1 = f1_score(labels, preds, average="macro")
    return total_loss / len(loader), acc, macro_f1, preds, labels, probs


#treshold optimization
def find_optimal_threshold(y_true: np.ndarray, y_probs: np.ndarray) -> tuple:
    """
    Search decision threshold in [0.3, 0.7] to maximise macro-F1 on val set.

    Why 0.5 is suboptimal:
    - The model may have systematic calibration bias
    - Class imbalance shifts the optimal threshold away from 0.5
    - For FAKE detection specifically, we may want to lower threshold
      (accept slightly more false positives to catch more FAKE articles)
    """
    best_threshold = 0.5
    best_f1        = 0.0
    results        = []

    for threshold in np.arange(0.30, 0.71, 0.02):
        preds = (y_probs >= threshold).astype(int)
        f1    = f1_score(y_true, preds, average="macro", zero_division=0)
        results.append((threshold, f1))
        if f1 > best_f1:
            best_f1        = f1
            best_threshold = threshold

    logger.info(f"Threshold search: best={best_threshold:.2f}  val_macro_f1={best_f1:.4f}")
    return best_threshold, best_f1, results


#ensemble weight optimization
def find_optimal_ensemble_weight(
    y_true:         np.ndarray,
    transformer_probs: np.ndarray,
    baseline_probs:    np.ndarray,
    threshold:         float = 0.5,
) -> tuple:
    """
    Search ensemble weight alpha in [0.3, 0.7]:
        ensemble = alpha * transformer + (1-alpha) * baseline

    Why ensembles work:
    - TF-IDF captures lexical/vocabulary patterns (what words are used)
    - XLM-RoBERTa captures semantic/contextual patterns (how they're used)
    - They make different errors — averaging reduces total error
    """
    best_alpha = 0.5
    best_f1    = 0.0

    for alpha in np.arange(0.30, 0.71, 0.05):
        ensemble_probs = alpha * transformer_probs + (1 - alpha) * baseline_probs
        preds          = (ensemble_probs >= threshold).astype(int)
        f1             = f1_score(y_true, preds, average="macro", zero_division=0)
        if f1 > best_f1:
            best_f1    = f1
            best_alpha = alpha

    logger.info(f"Ensemble search: best_alpha={best_alpha:.2f}  val_macro_f1={best_f1:.4f}")
    return best_alpha, best_f1


#plots
def plot_training_curves(history, out_path):
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))

    axes[0].plot(history["train_loss"], marker="o", label="Train")
    axes[0].plot(history["val_loss"],   marker="o", label="Val")
    axes[0].set_title("Loss"); axes[0].set_xlabel("Epoch")
    axes[0].legend(); axes[0].grid(True)

    axes[1].plot(history["train_acc"], marker="o", label="Train")
    axes[1].plot(history["val_acc"],   marker="o", label="Val")
    axes[1].set_title("Accuracy"); axes[1].set_xlabel("Epoch")
    axes[1].legend(); axes[1].grid(True)

    axes[2].plot(history["val_f1"], marker="o", color="green", label="Val Macro-F1")
    best_epoch = int(np.argmax(history["val_f1"]))
    axes[2].axvline(best_epoch, color="red", linestyle="--", alpha=0.5, label=f"Best epoch {best_epoch+1}")
    axes[2].set_title("Val Macro-F1"); axes[2].set_xlabel("Epoch")
    axes[2].legend(); axes[2].grid(True)

    plt.suptitle("XLM-RoBERTa v4 — Layer-wise LR decay + Cosine schedule", fontsize=11)
    plt.tight_layout()
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    plt.savefig(out_path, dpi=150)
    logger.info(f"Training curves → {out_path}")
    plt.close()


def plot_confusion_matrix(y_true, y_pred, out_path, acc, f1, title="XLM-RoBERTa v4"):
    cm = confusion_matrix(y_true, y_pred)
    plt.figure(figsize=(6, 5))
    sns.heatmap(
        cm, annot=True, fmt="d", cmap="Blues",
        xticklabels=["REAL", "FAKE"], yticklabels=["REAL", "FAKE"],
    )
    plt.title(f"{title}  |  Acc={acc:.3f}  Macro-F1={f1:.3f}")
    plt.ylabel("True"); plt.xlabel("Predicted")
    plt.tight_layout()
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    plt.savefig(out_path, dpi=150)
    logger.info(f"Confusion matrix → {out_path}")
    plt.close()


def save_result(path, title, report, acc, f1, auc, config_str=""):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w") as f:
        f.write(f"{title}\n{'='*60}\n")
        if config_str:
            f.write(f"{config_str}\n\n")
        f.write(report)
        f.write(f"\nAccuracy : {acc:.4f}\n")
        f.write(f"Macro-F1 : {f1:.4f}\n")
        f.write(f"ROC-AUC  : {auc:.4f}\n")
    logger.info(f"Results → {path}")


#entry point
if __name__ == "__main__":
    set_seed(SEED)
    logger.info(f"Device: {DEVICE}")
    if DEVICE == "cuda":
        logger.info(f"GPU: {torch.cuda.get_device_name(0)}")

    #Load data 
    train_df = pd.read_csv("data/processed/train.csv")
    val_df   = pd.read_csv("data/processed/val.csv")
    test_df  = pd.read_csv("data/processed/test.csv")

    X_train = train_df["text"].fillna("").tolist()
    y_train = train_df["label"].tolist()
    X_val   = val_df["text"].fillna("").tolist()
    y_val   = val_df["label"].tolist()
    X_test  = test_df["text"].fillna("").tolist()
    y_test  = test_df["label"].tolist()

    logger.info(f"Train: {len(X_train)} | Val: {len(X_val)} | Test: {len(X_test)}")

    #  Load class weights 
    cw_path = "data/processed/class_weights.json"
    if os.path.exists(cw_path):
        with open(cw_path) as f:
            cw = json.load(f)
        weight_tensor = torch.tensor(
            [cw.get("0", 1.0), cw.get("1", 1.0)], dtype=torch.float
        ).to(DEVICE)
        logger.info(f"Class weights: REAL={weight_tensor[0]:.4f}, FAKE={weight_tensor[1]:.4f}")
    else:
        weight_tensor = None

    criterion = nn.CrossEntropyLoss(weight=weight_tensor)
    logger.info("Loss: weighted CrossEntropy (no focal loss, no label smoothing)")

    #  Tokenizer & Datasets 
    logger.info(f"Loading tokenizer: {MODEL_NAME} ...")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

    train_dataset = AlbanianNewsDataset(X_train, y_train, tokenizer, MAX_LENGTH)
    val_dataset   = AlbanianNewsDataset(X_val,   y_val,   tokenizer, MAX_LENGTH)
    test_dataset  = AlbanianNewsDataset(X_test,  y_test,  tokenizer, MAX_LENGTH)

    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True,  num_workers=2, pin_memory=True)
    val_loader   = DataLoader(val_dataset,   batch_size=BATCH_SIZE, shuffle=False, num_workers=2, pin_memory=True)
    test_loader  = DataLoader(test_dataset,  batch_size=BATCH_SIZE, shuffle=False, num_workers=2, pin_memory=True)

    #  Model 
    logger.info(f"Loading model: {MODEL_NAME} ...")
    model = AutoModelForSequenceClassification.from_pretrained(
        MODEL_NAME,
        num_labels=2,
        ignore_mismatched_sizes=True,
    ).to(DEVICE)

    param_groups = get_optimizer_grouped_params(model, LEARNING_RATE, LR_DECAY)
    optimizer    = AdamW(param_groups)

    scheduler = CosineAnnealingLR(optimizer, T_max=NUM_EPOCHS, eta_min=LEARNING_RATE * 0.1)

    total_steps = len(train_loader) // GRAD_ACCUM * NUM_EPOCHS
    logger.info(f"Total optimizer steps: {total_steps}")
    logger.info(f"LR: {LEARNING_RATE:.2e} → cosine decay to {LEARNING_RATE*0.1:.2e}")

    #  Training loop 
    history = {
        "train_loss": [], "train_acc": [],
        "val_loss":   [], "val_acc":   [], "val_f1": [],
    }
    best_val_f1  = 0.0
    patience_cnt = 0
    best_path    = os.path.join(OUTPUT_DIR, "best")
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    for epoch in range(1, NUM_EPOCHS + 1):
        train_loss, train_acc = train_epoch(
            model, train_loader, optimizer, scheduler, criterion, DEVICE, GRAD_ACCUM
        )
        val_loss, val_acc, val_f1, val_preds, val_labels, val_probs = evaluate_with_criterion(
            model, val_loader, criterion, DEVICE
        )

        history["train_loss"].append(train_loss)
        history["train_acc"].append(train_acc)
        history["val_loss"].append(val_loss)
        history["val_acc"].append(val_acc)
        history["val_f1"].append(val_f1)

        val_report = classification_report(
            val_labels, val_preds,
            target_names=["REAL", "FAKE"],
            output_dict=True, zero_division=0,
        )
        real_f1 = val_report["REAL"]["f1-score"]
        fake_f1 = val_report["FAKE"]["f1-score"]
        lr_now  = optimizer.param_groups[-1]["lr"]

        logger.info(
            f"Epoch {epoch:>2}/{NUM_EPOCHS}  "
            f"train_loss={train_loss:.4f}  train_acc={train_acc:.4f}  "
            f"val_loss={val_loss:.4f}  val_acc={val_acc:.4f}  "
            f"val_macro_f1={val_f1:.4f}  "
            f"[REAL_f1={real_f1:.3f}  FAKE_f1={fake_f1:.3f}]  "
            f"lr={lr_now:.2e}"
        )

        if val_f1 > best_val_f1:
            best_val_f1  = val_f1
            patience_cnt = 0
            model.save_pretrained(best_path)
            tokenizer.save_pretrained(best_path)
            # Save val probabilities for threshold/ensemble search
            np.save(os.path.join(OUTPUT_DIR, "val_probs.npy"), val_probs)
            np.save(os.path.join(OUTPUT_DIR, "val_labels.npy"), val_labels)
            logger.info(f"  ✅ Best model saved (val_macro_f1={best_val_f1:.4f})")
        else:
            patience_cnt += 1
            logger.info(f"  No improvement. Patience: {patience_cnt}/{PATIENCE}")
            if patience_cnt >= PATIENCE:
                logger.info(f"  Early stopping at epoch {epoch}.")
                break

    logger.info("Loading best model for evaluation ...")
    best_model = AutoModelForSequenceClassification.from_pretrained(
        best_path, ignore_mismatched_sizes=True
    ).to(DEVICE)

    test_preds_raw, test_labels_arr, test_probs = predict_proba(
        best_model, test_loader, DEVICE
    )
    val_probs_best  = np.load(os.path.join(OUTPUT_DIR, "val_probs.npy"))
    val_labels_best = np.load(os.path.join(OUTPUT_DIR, "val_labels.npy"))

    #  Baseline transformer results (threshold=0.5) 
    test_f1_raw  = f1_score(test_labels_arr, test_preds_raw, average="macro")
    test_acc_raw = accuracy_score(test_labels_arr, test_preds_raw)
    test_auc_raw = roc_auc_score(test_labels_arr, test_probs)
    report_raw   = classification_report(test_labels_arr, test_preds_raw, target_names=["REAL", "FAKE"], digits=4)

    logger.info(f"\n{'='*60}\nTRANSFORMER RESULTS (threshold=0.5)\n{'='*60}")
    logger.info(f"\n{report_raw}")
    logger.info(f"Accuracy : {test_acc_raw:.4f}")
    logger.info(f"Macro-F1 : {test_f1_raw:.4f}")
    logger.info(f"ROC-AUC  : {test_auc_raw:.4f}")

    logger.info("\n--- Threshold optimization ---")
    best_threshold, _, threshold_results = find_optimal_threshold(val_labels_best, val_probs_best)

    test_preds_tuned = (test_probs >= best_threshold).astype(int)
    test_f1_tuned    = f1_score(test_labels_arr, test_preds_tuned, average="macro")
    test_acc_tuned   = accuracy_score(test_labels_arr, test_preds_tuned)
    test_auc_tuned   = roc_auc_score(test_labels_arr, test_probs)
    report_tuned     = classification_report(test_labels_arr, test_preds_tuned, target_names=["REAL", "FAKE"], digits=4)

    logger.info(f"\n{'='*60}\nTRANSFORMER + THRESHOLD (t={best_threshold:.2f})\n{'='*60}")
    logger.info(f"\n{report_tuned}")
    logger.info(f"Accuracy : {test_acc_tuned:.4f}")
    logger.info(f"Macro-F1 : {test_f1_tuned:.4f}")
    logger.info(f"ROC-AUC  : {test_auc_tuned:.4f}")

    svm_path = "models/LinearSVC_Calibrated.joblib"
    if os.path.exists(svm_path):
        logger.info("\n--- Ensemble with LinearSVC ---")
        svm_pipeline = joblib.load(svm_path)

        # Get SVM probabilities on val and test
        svm_val_probs  = svm_pipeline.predict_proba(X_val)[:, 1]
        svm_test_probs = svm_pipeline.predict_proba(X_test)[:, 1]

        best_alpha, _, = find_optimal_ensemble_weight(
            val_labels_best, val_probs_best, svm_val_probs, threshold=best_threshold
        )[:2]

        # Apply to test set
        ensemble_probs = best_alpha * test_probs + (1 - best_alpha) * svm_test_probs
        ensemble_preds = (ensemble_probs >= best_threshold).astype(int)

        ens_f1    = f1_score(test_labels_arr, ensemble_preds, average="macro")
        ens_acc   = accuracy_score(test_labels_arr, ensemble_preds)
        ens_auc   = roc_auc_score(test_labels_arr, ensemble_probs)
        ens_report = classification_report(
            test_labels_arr, ensemble_preds, target_names=["REAL", "FAKE"], digits=4
        )

        logger.info(f"\n{'='*60}\nENSEMBLE (alpha={best_alpha:.2f} × XLM-R + {1-best_alpha:.2f} × SVM)\n{'='*60}")
        logger.info(f"\n{ens_report}")
        logger.info(f"Accuracy : {ens_acc:.4f}")
        logger.info(f"Macro-F1 : {ens_f1:.4f}")
        logger.info(f"ROC-AUC  : {ens_auc:.4f}")

        save_result(
            "reports/ensemble_results.txt",
            f"Ensemble XLM-RoBERTa (α={best_alpha:.2f}) + LinearSVC ({1-best_alpha:.2f})",
            ens_report, ens_acc, ens_f1, ens_auc,
            f"threshold={best_threshold:.2f}  alpha={best_alpha:.2f}"
        )
        plot_confusion_matrix(
            test_labels_arr, ensemble_preds,
            "reports/ensemble_confusion_matrix.png",
            ens_acc, ens_f1, title="Ensemble (XLM-R + LinearSVC)"
        )
    else:
        logger.warning(f"LinearSVC model not found at {svm_path} — skipping ensemble")
        ens_f1 = ens_acc = ens_auc = None

#save all outputs
    os.makedirs("reports", exist_ok=True)

    save_result(
        "reports/transformer_results.txt",
        "XLM-RoBERTa v4 (threshold=0.5)",
        report_raw, test_acc_raw, test_f1_raw, test_auc_raw,
        f"lr={LEARNING_RATE:.2e}  layer_decay={LR_DECAY}  epochs={NUM_EPOCHS}"
    )
    save_result(
        "reports/transformer_tuned_results.txt",
        f"XLM-RoBERTa v4 + threshold={best_threshold:.2f}",
        report_tuned, test_acc_tuned, test_f1_tuned, test_auc_tuned,
    )

    with open("reports/transformer_history.json", "w") as f:
        json.dump(history, f, indent=2)

    plot_training_curves(history, "reports/transformer_training_curves.png")
    plot_confusion_matrix(
        test_labels_arr, test_preds_raw,
        "reports/transformer_confusion_matrix.png",
        test_acc_raw, test_f1_raw,
    )

    #  Final comparison table 
    logger.info("\n" + "="*65)
    logger.info("FINAL COMPARISON")
    logger.info("="*65)
    logger.info(f"{'Model':<40} {'Acc':>8} {'F1':>8} {'AUC':>8}")
    logger.info("-"*65)
    logger.info(f"{'Logistic Regression (baseline)':<40} {'0.8576':>8} {'0.8534':>8} {'0.9522':>8}")
    logger.info(f"{'LinearSVC (best baseline)':<40} {'0.8642':>8} {'0.8614':>8} {'0.9499':>8}")
    logger.info(f"{'XLM-RoBERTa v4 (t=0.5)':<40} {test_acc_raw:>8.4f} {test_f1_raw:>8.4f} {test_auc_raw:>8.4f}")
    logger.info(f"{'XLM-RoBERTa v4 (tuned threshold)':<40} {test_acc_tuned:>8.4f} {test_f1_tuned:>8.4f} {test_auc_tuned:>8.4f}")
    if ens_f1:
        logger.info(f"{'Ensemble (XLM-R + LinearSVC)':<40} {ens_acc:>8.4f} {ens_f1:>8.4f} {ens_auc:>8.4f}")
    logger.info("="*65)

    print(f"\n{'='*65}")
    print("FINAL COMPARISON")
    print(f"{'='*65}")
    print(f"{'Model':<40} {'Acc':>8} {'F1':>8} {'AUC':>8}")
    print("-"*65)
    print(f"{'Logistic Regression':<40} {'0.8576':>8} {'0.8534':>8} {'0.9522':>8}")
    print(f"{'LinearSVC (best baseline)':<40} {'0.8642':>8} {'0.8614':>8} {'0.9499':>8}")
    print(f"{'XLM-RoBERTa v4 (t=0.5)':<40} {test_acc_raw:>8.4f} {test_f1_raw:>8.4f} {test_auc_raw:>8.4f}")
    print(f"{'XLM-RoBERTa v4 + threshold':<40} {test_acc_tuned:>8.4f} {test_f1_tuned:>8.4f} {test_auc_tuned:>8.4f}")
    if ens_f1:
        print(f"{'Ensemble (XLM-R + LinearSVC)':<40} {ens_acc:>8.4f} {ens_f1:>8.4f} {ens_auc:>8.4f}")
        improvement = ens_f1 - 0.8614
        print(f"\n  Ensemble improvement over best baseline: {improvement:+.4f}")
    print(f"{'='*65}")
    logger.info("Training complete.")
