"""
Generate final comparison figures: baselines vs XLM-RoBERTa-large.
Outputs saved to reports/.
"""

import json
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.gridspec import GridSpec

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
REPORTS = os.path.join(ROOT, "reports")
TRANSFORMER_DIR = os.path.join(ROOT, "modeling", "xlm_roberta_outputs")

# ── Load data ──────────────────────────────────────────────────────────────

with open(os.path.join(REPORTS, "metrics.json")) as f:
    baseline_metrics = json.load(f)

with open(os.path.join(TRANSFORMER_DIR, "metrics.json")) as f:
    transformer_metrics = json.load(f)["xlm_roberta"]

with open(os.path.join(TRANSFORMER_DIR, "summary.json")) as f:
    summary = json.load(f)

# Seed histories
histories = {}
for seed in summary["seeds"]:
    with open(os.path.join(TRANSFORMER_DIR, f"history_seed{seed}.json")) as f:
        histories[seed] = json.load(f)

# ── Model definitions (exclude ensembles) ─────────────────────────────────

BASELINES = {
    "LR":          "lr",
    "LinearSVC":   "svc",
    "LR + Poly":   "lr_poly",
    "LightGBM":    "lgbm",
    "Random Forest": "rf",
}
MODEL_ORDER = list(BASELINES.keys()) + ["XLM-RoBERTa-large"]

COLORS = {
    "LR":               "#7BAFD4",
    "LinearSVC":        "#5A9DC0",
    "LR + Poly":        "#3D8BAF",
    "LightGBM":         "#2679A0",
    "Random Forest":    "#1A6890",
    "XLM-RoBERTa-large": "#E84545",
}

def get_metric(name, metric):
    if name == "XLM-RoBERTa-large":
        return transformer_metrics.get(metric, float("nan"))
    key = BASELINES[name]
    return baseline_metrics[key].get(metric, float("nan"))

# ─────────────────────────────────────────────────────────────────────────
# Figure 1 — Main Model Comparison
# ─────────────────────────────────────────────────────────────────────────

metrics_cfg = [
    ("roc_auc",           "ROC-AUC",           (0.0, 1.0)),
    ("f1_macro",          "F1-Macro",           (0.0, 1.0)),
    ("balanced_accuracy", "Balanced Accuracy",  (0.0, 1.0)),
    ("mcc",               "MCC",               (-0.5, 0.6)),
]

fig, axes = plt.subplots(2, 2, figsize=(14, 10))
fig.suptitle(
    "Model Comparison on Test Set\n(Albanian Fake-News Detection — Source-Aware Split, n=2,805)",
    fontsize=14, fontweight="bold", y=1.01
)

for ax, (metric, label, ylim) in zip(axes.flat, metrics_cfg):
    vals  = [get_metric(m, metric) for m in MODEL_ORDER]
    cols  = [COLORS[m] for m in MODEL_ORDER]
    bars  = ax.bar(range(len(MODEL_ORDER)), vals, color=cols, edgecolor="white", linewidth=0.8)

    # Value labels
    for bar, v in zip(bars, vals):
        va = "bottom" if v >= 0 else "top"
        offset = 0.008 if v >= 0 else -0.008
        ax.text(bar.get_x() + bar.get_width() / 2, v + offset,
                f"{v:.3f}", ha="center", va=va, fontsize=8.5, fontweight="bold")

    ax.set_xticks(range(len(MODEL_ORDER)))
    ax.set_xticklabels(MODEL_ORDER, rotation=30, ha="right", fontsize=9)
    ax.set_ylim(ylim)
    ax.set_ylabel(label, fontsize=10)
    ax.set_title(label, fontsize=11, fontweight="bold")
    ax.yaxis.grid(True, linestyle="--", alpha=0.5)
    ax.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False)

    # Highlight transformer bar
    bars[-1].set_edgecolor("#222")
    bars[-1].set_linewidth(2.0)

plt.tight_layout()
out = os.path.join(REPORTS, "final_model_comparison.png")
plt.savefig(out, dpi=150, bbox_inches="tight")
plt.close()
print(f"Saved: {out}")

# ─────────────────────────────────────────────────────────────────────────
# Figure 2 — Summary Table as Figure
# ─────────────────────────────────────────────────────────────────────────

table_metrics = [
    ("roc_auc",           "AUC"),
    ("avg_precision",     "Avg. Precision"),
    ("f1_macro",          "F1-Macro"),
    ("f1_fake",           "F1-Fake"),
    ("f1_real",           "F1-Real"),
    ("balanced_accuracy", "Bal. Accuracy"),
    ("accuracy",          "Accuracy"),
    ("mcc",               "MCC"),
    ("brier_score",       "Brier Score"),
]

col_labels = ["Metric"] + MODEL_ORDER
rows = []
for metric_key, metric_label in table_metrics:
    row = [metric_label]
    for name in MODEL_ORDER:
        v = get_metric(name, metric_key)
        row.append(f"{v:.4f}" if not np.isnan(v) else "—")
    rows.append(row)

fig, ax = plt.subplots(figsize=(18, 5))
ax.axis("off")

tbl = ax.table(
    cellText=rows,
    colLabels=col_labels,
    loc="center",
    cellLoc="center",
)
tbl.auto_set_font_size(False)
tbl.set_fontsize(9.5)
tbl.scale(1, 1.7)

# Style header
for j in range(len(col_labels)):
    cell = tbl[0, j]
    cell.set_facecolor("#1A3A5C")
    cell.set_text_props(color="white", fontweight="bold")

# Style transformer column (last)
xlm_col = len(MODEL_ORDER)
for i in range(1, len(rows) + 1):
    tbl[i, xlm_col].set_facecolor("#FFE8E8")
    tbl[i, xlm_col].set_text_props(fontweight="bold", color="#C0392B")

# Alternate row shading
for i in range(1, len(rows) + 1):
    for j in range(len(col_labels) - 1):
        if i % 2 == 0:
            tbl[i, j].set_facecolor("#F0F4F8")

ax.set_title(
    "Test-Set Metrics — All Models (Source-Aware Split, No Ensembles)",
    fontsize=12, fontweight="bold", pad=20
)

plt.tight_layout()
out = os.path.join(REPORTS, "final_metrics_table.png")
plt.savefig(out, dpi=150, bbox_inches="tight")
plt.close()
print(f"Saved: {out}")

# Print also as text table
print("\n" + "=" * 90)
print(f"{'Metric':<18} " + "  ".join(f"{n:<16}" for n in MODEL_ORDER))
print("=" * 90)
for metric_key, metric_label in table_metrics:
    vals = []
    for name in MODEL_ORDER:
        v = get_metric(name, metric_key)
        vals.append(f"{v:.4f}" if not np.isnan(v) else "—")
    print(f"{metric_label:<18} " + "  ".join(f"{v:<16}" for v in vals))
print("=" * 90)

# ─────────────────────────────────────────────────────────────────────────
# Figure 3 — XLM-RoBERTa Training History (all seeds)
# ─────────────────────────────────────────────────────────────────────────

SEED_COLORS = plt.cm.tab10(np.linspace(0, 0.5, len(summary["seeds"])))

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
fig.suptitle("XLM-RoBERTa-large  ·  Training History (5 Seeds)", fontsize=13, fontweight="bold")

for idx, seed in enumerate(summary["seeds"]):
    hist = histories[seed]
    epochs     = [e["epoch"] for e in hist]
    train_ce   = [e["train_ce"] for e in hist]
    val_loss   = [e["val_loss"] for e in hist]
    val_auc    = [e["val_auc"] for e in hist]
    best_auc   = max(val_auc)
    best_ep    = epochs[val_auc.index(best_auc)]
    color      = SEED_COLORS[idx]

    ax1.plot(epochs, train_ce, color=color, lw=1.5, label=f"Seed {seed}")
    ax1.plot(epochs, val_loss, color=color, lw=1.5, linestyle="--")

    ax2.plot(epochs, val_auc, color=color, lw=1.5, label=f"Seed {seed} (best={best_auc:.4f})")
    ax2.axvline(best_ep, color=color, linestyle=":", alpha=0.6, lw=1.0)

ax1.set_xlabel("Epoch"); ax1.set_ylabel("Loss")
ax1.set_title("Train CE (solid) vs Val Loss (dashed)")
ax1.legend(fontsize=8); ax1.grid(True, alpha=0.3)
ax1.spines[["top", "right"]].set_visible(False)

ax2.set_xlabel("Epoch"); ax2.set_ylabel("Val AUC")
ax2.set_title("Validation AUC per Epoch")
ax2.legend(fontsize=8); ax2.grid(True, alpha=0.3)
ax2.spines[["top", "right"]].set_visible(False)

plt.tight_layout()
out = os.path.join(REPORTS, "transformer_training_history.png")
plt.savefig(out, dpi=150, bbox_inches="tight")
plt.close()
print(f"Saved: {out}")

# ─────────────────────────────────────────────────────────────────────────
# Figure 4 — Per-Seed Val vs Test AUC
# ─────────────────────────────────────────────────────────────────────────

seed_results = summary["seed_results"]
seeds    = [r["seed"] for r in seed_results]
val_aucs = [r["val_auc"] for r in seed_results]
test_aucs= [r["test_auc"] for r in seed_results]
val_f1s  = [r["val_f1_fake"] for r in seed_results]
test_f1s = [r["test_f1_fake"] for r in seed_results]

x = np.arange(len(seeds))
w = 0.35

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))
fig.suptitle("XLM-RoBERTa-large  ·  Per-Seed Results", fontsize=13, fontweight="bold")

# AUC
b1 = ax1.bar(x - w/2, val_aucs,  w, label="Val AUC",  color="#5A9DC0", edgecolor="white")
b2 = ax1.bar(x + w/2, test_aucs, w, label="Test AUC", color="#E84545", edgecolor="white")
for bar, v in list(zip(b1, val_aucs)) + list(zip(b2, test_aucs)):
    ax1.text(bar.get_x() + bar.get_width()/2, v + 0.003, f"{v:.4f}",
             ha="center", va="bottom", fontsize=7.5, fontweight="bold")
ax1.set_xticks(x); ax1.set_xticklabels([f"Seed {s}" for s in seeds])
ax1.set_ylim(0.75, 0.88)
ax1.set_ylabel("AUC"); ax1.set_title("Val vs Test AUC per Seed")
ax1.legend(); ax1.grid(True, axis="y", alpha=0.3)
ax1.axhline(summary["avg_val_auc"], color="#5A9DC0", linestyle="--", alpha=0.5, label=f"Avg val={summary['avg_val_auc']:.4f}")
ax1.spines[["top", "right"]].set_visible(False)

# Mean ± std annotation
mean_test = np.mean(test_aucs); std_test = np.std(test_aucs)
ax1.text(0.98, 0.04, f"Ensemble test AUC = {transformer_metrics['roc_auc']:.4f}\nMean seed test AUC = {mean_test:.4f} ± {std_test:.4f}",
         transform=ax1.transAxes, ha="right", va="bottom", fontsize=8.5,
         bbox=dict(boxstyle="round,pad=0.4", facecolor="lightyellow", alpha=0.9))

# F1-fake
b3 = ax2.bar(x - w/2, val_f1s,  w, label="Val F1-Fake",  color="#5A9DC0", edgecolor="white")
b4 = ax2.bar(x + w/2, test_f1s, w, label="Test F1-Fake", color="#E84545", edgecolor="white")
for bar, v in list(zip(b3, val_f1s)) + list(zip(b4, test_f1s)):
    ax2.text(bar.get_x() + bar.get_width()/2, v + 0.003, f"{v:.4f}",
             ha="center", va="bottom", fontsize=7.5, fontweight="bold")
ax2.set_xticks(x); ax2.set_xticklabels([f"Seed {s}" for s in seeds])
ax2.set_ylim(0.65, 0.82)
ax2.set_ylabel("F1-Fake"); ax2.set_title("Val vs Test F1-Fake per Seed")
ax2.legend(); ax2.grid(True, axis="y", alpha=0.3)
ax2.spines[["top", "right"]].set_visible(False)

plt.tight_layout()
out = os.path.join(REPORTS, "transformer_per_seed.png")
plt.savefig(out, dpi=150, bbox_inches="tight")
plt.close()
print(f"Saved: {out}")

# ─────────────────────────────────────────────────────────────────────────
# Figure 5 — Per-Source Test Performance (XLM-RoBERTa)
# ─────────────────────────────────────────────────────────────────────────

per_source = summary["per_source_test"]
# Filter sources with n >= 10
sources = [(src, info) for src, info in per_source.items() if info["n"] >= 10]
sources.sort(key=lambda x: x[1]["accuracy"])

src_names = [s[0] for s in sources]
src_acc   = [s[1]["accuracy"] for s in sources]
src_f1    = [s[1]["f1_fake"] for s in sources]
src_n     = [s[1]["n"] for s in sources]

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 10))
fig.suptitle("XLM-RoBERTa-large  ·  Per-Source Test Performance", fontsize=13, fontweight="bold")

y = np.arange(len(src_names))

def color_for_acc(a):
    if a >= 0.85: return "#27AE60"
    if a >= 0.70: return "#F39C12"
    return "#E74C3C"

acc_colors = [color_for_acc(a) for a in src_acc]

bars1 = ax1.barh(y, src_acc, color=acc_colors, edgecolor="white", height=0.7)
for bar, v, n in zip(bars1, src_acc, src_n):
    ax1.text(v + 0.01, bar.get_y() + bar.get_height()/2,
             f"{v:.2f}  (n={n})", va="center", fontsize=8)
ax1.set_yticks(y); ax1.set_yticklabels(src_names, fontsize=8.5)
ax1.set_xlim(0, 1.15); ax1.set_xlabel("Accuracy")
ax1.set_title("Test Accuracy by Source")
ax1.axvline(transformer_metrics["accuracy"], color="black", linestyle="--", lw=1.2,
            label=f"Overall={transformer_metrics['accuracy']:.3f}")
ax1.legend(fontsize=8.5); ax1.grid(True, axis="x", alpha=0.3)
ax1.spines[["top", "right"]].set_visible(False)

# Legend
patches = [
    mpatches.Patch(color="#27AE60", label="≥ 0.85"),
    mpatches.Patch(color="#F39C12", label="0.70 – 0.85"),
    mpatches.Patch(color="#E74C3C", label="< 0.70"),
]
ax1.legend(handles=patches, title="Accuracy", fontsize=8, loc="lower right")

f1_colors = [color_for_acc(v) if v > 0 else "#CCCCCC" for v in src_f1]
bars2 = ax2.barh(y, src_f1, color=f1_colors, edgecolor="white", height=0.7)
for bar, v in zip(bars2, src_f1):
    ax2.text(v + 0.01, bar.get_y() + bar.get_height()/2,
             f"{v:.3f}" if v > 0 else "no fake preds", va="center", fontsize=8)
ax2.set_yticks(y); ax2.set_yticklabels(src_names, fontsize=8.5)
ax2.set_xlim(0, 1.15); ax2.set_xlabel("F1-Fake")
ax2.set_title("Test F1-Fake by Source")
ax2.axvline(transformer_metrics["f1_fake"], color="black", linestyle="--", lw=1.2,
            label=f"Overall={transformer_metrics['f1_fake']:.3f}")
ax2.legend(fontsize=8.5); ax2.grid(True, axis="x", alpha=0.3)
ax2.spines[["top", "right"]].set_visible(False)

plt.tight_layout()
out = os.path.join(REPORTS, "transformer_per_source.png")
plt.savefig(out, dpi=150, bbox_inches="tight")
plt.close()
print(f"Saved: {out}")

# ─────────────────────────────────────────────────────────────────────────
# Figure 6 — Confusion Matrix (XLM-RoBERTa)
# ─────────────────────────────────────────────────────────────────────────

cm = transformer_metrics["confusion_matrix"]  # [[TN, FP], [FN, TP]]
cm_arr = np.array(cm)
total = cm_arr.sum()

fig, ax = plt.subplots(figsize=(6, 5))
im = ax.imshow(cm_arr, interpolation="nearest", cmap="Blues")
plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

labels = ["Real", "Fake"]
tick_marks = [0, 1]
ax.set_xticks(tick_marks); ax.set_xticklabels(labels, fontsize=12)
ax.set_yticks(tick_marks); ax.set_yticklabels(labels, fontsize=12)
ax.set_xlabel("Predicted", fontsize=12); ax.set_ylabel("True", fontsize=12)
ax.set_title("XLM-RoBERTa-large  ·  Confusion Matrix (Test)", fontsize=12, fontweight="bold")

thresh = cm_arr.max() / 2
for i in range(2):
    for j in range(2):
        ax.text(j, i, f"{cm_arr[i, j]}\n({cm_arr[i,j]/total:.1%})",
                ha="center", va="center", fontsize=13,
                color="white" if cm_arr[i, j] > thresh else "black")

plt.tight_layout()
out = os.path.join(REPORTS, "transformer_confusion_matrix.png")
plt.savefig(out, dpi=150, bbox_inches="tight")
plt.close()
print(f"Saved: {out}")

# ─────────────────────────────────────────────────────────────────────────
# Figure 7 — AUC Gain Chart (waterfall-style)
# ─────────────────────────────────────────────────────────────────────────

all_models = list(BASELINES.keys()) + ["XLM-RoBERTa-large"]
aucs = [get_metric(m, "roc_auc") for m in all_models]

fig, ax = plt.subplots(figsize=(10, 5))
bar_colors = [COLORS[m] for m in all_models]
bars = ax.bar(range(len(all_models)), aucs, color=bar_colors, edgecolor="white", linewidth=0.8, width=0.6)
bars[-1].set_edgecolor("#222"); bars[-1].set_linewidth(2.5)

ax.axhline(0.5, color="gray", linestyle="--", lw=1.2, alpha=0.6, label="Random baseline (0.5)")
ax.set_xticks(range(len(all_models)))
ax.set_xticklabels(all_models, rotation=20, ha="right", fontsize=10)
ax.set_ylim(0, 1.0); ax.set_ylabel("ROC-AUC", fontsize=11)
ax.set_title("ROC-AUC Comparison — Baselines vs XLM-RoBERTa-large", fontsize=12, fontweight="bold")
ax.yaxis.grid(True, linestyle="--", alpha=0.4); ax.set_axisbelow(True)
ax.spines[["top", "right"]].set_visible(False)
ax.legend(fontsize=9)

for bar, v in zip(bars, aucs):
    ax.text(bar.get_x() + bar.get_width()/2, v + 0.012, f"{v:.3f}",
            ha="center", va="bottom", fontsize=9.5, fontweight="bold")

plt.tight_layout()
out = os.path.join(REPORTS, "final_auc_comparison.png")
plt.savefig(out, dpi=150, bbox_inches="tight")
plt.close()
print(f"Saved: {out}")

print("\nAll figures generated successfully.")
