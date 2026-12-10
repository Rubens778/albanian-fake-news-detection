"""Generate: (1) full pipeline diagram, (2) XLM frozen-probe architecture, (3) PR curves."""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
import matplotlib.patheffects as pe
import numpy as np
import pickle, json
from sklearn.metrics import precision_recall_curve, average_precision_score
from pathlib import Path

REPORTS = Path(__file__).parent
ROOT    = REPORTS.parent

# ══════════════════════════════════════════════════════════════════════════════
# FIG 1 — Full pipeline diagram
# ══════════════════════════════════════════════════════════════════════════════
fig, ax = plt.subplots(figsize=(14, 5.5))
ax.set_xlim(0, 14); ax.set_ylim(0, 5.5)
ax.axis('off'); fig.patch.set_facecolor('white')

def box(ax, x, y, w, h, label, sublabel='', color='#2c3e50', textcol='white', fs=9.5):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle='round,pad=0.12',
        facecolor=color, edgecolor='none', zorder=3))
    ax.text(x+w/2, y+h/2 + (0.13 if sublabel else 0), label,
            ha='center', va='center', fontsize=fs, color=textcol,
            fontweight='bold', zorder=4)
    if sublabel:
        ax.text(x+w/2, y+h/2 - 0.2, sublabel,
                ha='center', va='center', fontsize=7.5, color=textcol,
                alpha=0.88, zorder=4)

def arrow(ax, x1, y, x2, label=''):
    ax.annotate('', xy=(x2, y), xytext=(x1, y),
        arrowprops=dict(arrowstyle='->', color='#7f8c8d', lw=1.8), zorder=2)
    if label:
        ax.text((x1+x2)/2, y+0.18, label,
                ha='center', fontsize=7.5, color='#7f8c8d', style='italic')

C1 = '#2980b9'; C2 = '#27ae60'; C3 = '#8e44ad'; C4 = '#e67e22'; C5 = '#c0392b'

# Row 1 — data pipeline
box(ax, 0.15, 3.5, 1.8, 1.0, 'Raw Data', '13,509 articles\n32 sources', C1)
arrow(ax, 1.95, 4.0, 2.7, 'clean')
box(ax, 2.7,  3.5, 1.8, 1.0, 'Cleaning', '11,961 articles\n31 sources', C1)
arrow(ax, 4.5, 4.0, 5.25, 'split')
box(ax, 5.25, 3.5, 1.8, 1.0, 'Source-Aware\nSplit', 'Train 19 / Val 5\nTest 7 sources', C2)
arrow(ax, 7.05, 4.0, 7.8, '')

# Row 1 continued — two branches
box(ax, 7.8,  3.5, 2.0, 1.0, 'Feature Eng.', '34 features +\n50 LSA = 84-d', C3)
box(ax, 10.2, 3.5, 1.6, 1.0, 'Article Text', 'title + content\n(tokens)', C3)

arrow(ax, 9.8,  4.0, 10.2, '')

# Row 2 — models
box(ax, 7.0,  1.8, 1.4, 1.1, 'LightGBM',  'AUC 0.783', C4, fs=9)
box(ax, 8.55, 1.8, 1.4, 1.1, 'Random\nForest', 'AUC 0.754', C4, fs=9)
box(ax, 10.2, 1.8, 1.6, 1.1, 'XLM-RoBERTa\nlarge v5', 'AUC 0.826', C5, fs=9)

# Source centring note
ax.text(8.27, 2.85, 'Source-mean\ncentring ↓', ha='center', fontsize=7.5,
        color='#8e44ad', style='italic')
ax.text(11.0, 2.85, 'Frozen encoder +\nMLP probe ↓', ha='center', fontsize=7.5,
        color='#c0392b', style='italic')

# Arrows down to models
for bx in [7.7, 9.25]:
    ax.annotate('', xy=(bx, 2.9), xytext=(bx, 3.5),
        arrowprops=dict(arrowstyle='->', color='#7f8c8d', lw=1.5))
ax.annotate('', xy=(11.0, 2.9), xytext=(11.0, 3.5),
    arrowprops=dict(arrowstyle='->', color='#7f8c8d', lw=1.5))

# Row 3 — evaluation
box(ax, 7.5, 0.35, 3.8, 1.0, 'Evaluation',
    'AUC-ROC · F1-Fake · MCC · Threshold optimisation · McNemar test',
    '#2c3e50', fs=9)
for bx in [7.7, 9.25, 11.0]:
    ax.annotate('', xy=(9.4, 1.35), xytext=(bx, 1.8),
        arrowprops=dict(arrowstyle='->', color='#7f8c8d', lw=1.4))

ax.set_title('Figure 3.x  —  Experimental Pipeline Overview', fontsize=12,
             fontweight='bold', pad=8, color='#2c3e50')
plt.tight_layout(pad=0.3)
plt.savefig(REPORTS/'pipeline_diagram.png', dpi=170, bbox_inches='tight', facecolor='white')
plt.close()
print('Saved pipeline_diagram.png')


# ══════════════════════════════════════════════════════════════════════════════
# FIG 2 — XLM frozen probe architecture
# ══════════════════════════════════════════════════════════════════════════════
fig, ax = plt.subplots(figsize=(12, 5.8))
ax.set_xlim(0, 12); ax.set_ylim(0, 5.8)
ax.axis('off'); fig.patch.set_facecolor('white')

def rbox(ax, x, y, w, h, label, sub='', fc='#2c3e50', tc='white', fs=9.5, ls='-'):
    ax.add_patch(FancyBboxPatch((x,y), w, h, boxstyle='round,pad=0.1',
        facecolor=fc, edgecolor='none' if ls=='-' else '#888', linewidth=1.2,
        linestyle=ls, zorder=3))
    ax.text(x+w/2, y+h/2+(0.12 if sub else 0), label,
            ha='center', va='center', fontsize=fs, color=tc,
            fontweight='bold', zorder=4)
    if sub:
        ax.text(x+w/2, y+h/2-0.2, sub, ha='center', va='center',
                fontsize=7.5, color=tc, alpha=0.9, zorder=4)

def darrow(ax, x1, y1, x2, y2, lbl=''):
    ax.annotate('', xy=(x2,y2), xytext=(x1,y1),
        arrowprops=dict(arrowstyle='->', color='#555', lw=1.6), zorder=2)
    if lbl:
        mx,my = (x1+x2)/2, (y1+y2)/2
        ax.text(mx+0.12, my, lbl, fontsize=7.5, color='#555', style='italic', va='center')

# Input
rbox(ax, 0.2, 2.3, 1.6, 1.2, 'Article', 'title + body\n(tokenised)', '#2980b9')

# Frozen encoder
rbox(ax, 2.2, 1.6, 2.4, 2.6, 'XLM-RoBERTa-large', '24 layers  |  1024-d\n(ALL weights FROZEN)', '#7f8c8d')
ax.text(3.4, 4.42, '❄ Frozen — no gradient updates', ha='center', fontsize=8,
        color='#7f8c8d', style='italic')

# CLS embedding
rbox(ax, 5.0, 2.3, 1.5, 1.2, '[CLS]\nembedding', '1024-d', '#8e44ad')

# Source mean centring
rbox(ax, 6.85, 2.3, 2.0, 1.2, 'Source-Mean\nCentring', 'subtract per-source\nmean (train)', '#e67e22')
ax.text(7.85, 1.85, 'Global mean for\nunseen sources',
        ha='center', fontsize=7.5, color='#e67e22', style='italic')

# MLP
rbox(ax, 9.2, 2.3, 2.4, 1.2, 'MLP Probe', '1024→256→2\nLayerNorm·GELU·Drop(0.3)', '#27ae60')

# Output
rbox(ax, 9.5, 0.5, 1.8, 0.9, 'Output', 'Real / Fake + P', '#2c3e50')

# 5 seeds
ax.add_patch(FancyBboxPatch((9.1, 3.75), 2.6, 0.75, boxstyle='round,pad=0.08',
    facecolor='none', edgecolor='#27ae60', linewidth=1.5, linestyle='--', zorder=2))
ax.text(10.4, 4.12, '× 5 seeds  →  weighted ensemble', ha='center',
        fontsize=8, color='#27ae60', style='italic')

# Arrows
darrow(ax, 1.8, 2.9, 2.2, 2.9)
darrow(ax, 4.6, 2.9, 5.0, 2.9)
darrow(ax, 6.5, 2.9, 6.85, 2.9, '1024-d')
darrow(ax, 8.85, 2.9, 9.2, 2.9, 'centred\n1024-d')
darrow(ax, 10.4, 2.3, 10.4, 1.4)

ax.set_title('Figure 3.x  —  XLM-RoBERTa-large  Frozen Probe Architecture',
             fontsize=12, fontweight='bold', pad=6, color='#2c3e50')
plt.tight_layout(pad=0.3)
plt.savefig(REPORTS/'xlm_architecture.png', dpi=170, bbox_inches='tight', facecolor='white')
plt.close()
print('Saved xlm_architecture.png')


# ══════════════════════════════════════════════════════════════════════════════
# FIG 3 — Precision-Recall curves
# ══════════════════════════════════════════════════════════════════════════════
with open(str(ROOT/'modeling/checkpoints/test_predictions.pkl'), 'rb') as f:
    preds = pickle.load(f)
with open(str(ROOT/'modeling/checkpoints/best_thresholds.json')) as f:
    thr = json.load(f)

y_classical = np.load(str(ROOT/'modeling/checkpoints/y_test.npy'))
xlm_probs   = np.load(str(ROOT/'modeling/xlm_roberta_outputs/test_probs.npy'))

import pandas as pd
tr_test  = pd.read_csv(str(ROOT/'data/datasets_v5/transformer_test.csv'), encoding='utf-8-sig')
y_xlm    = tr_test['label'].values

fig, ax = plt.subplots(figsize=(8, 7))
configs = [
    ('LightGBM  (n=2,805)',              preds['lgbm'][:,1],  y_classical, '#3498db', '-'),
    ('Random Forest  (n=2,805)',         preds['rf'][:,1],    y_classical, '#27ae60', '--'),
    ('XLM-RoBERTa-large v5  (n=2,805)', xlm_probs[:,1],      y_xlm,       '#e74c3c', '-'),
]
for label, prob, y, color, ls in configs:
    prec, rec, _ = precision_recall_curve(y, prob)
    ap = average_precision_score(y, prob)
    ax.plot(rec, prec, color=color, lw=2.2, linestyle=ls,
            label=f'{label}  (AP = {ap:.3f})')

# Baseline (random)
baseline = y_classical.mean()
ax.axhline(baseline, color='black', lw=1, linestyle=':', alpha=0.5,
           label=f'Random baseline  (P = {baseline:.2f})')

ax.set_xlabel('Recall', fontsize=12)
ax.set_ylabel('Precision', fontsize=12)
ax.set_title('Precision-Recall Curves — Core Models\n(Source-aware split, n=2,805)',
             fontsize=12)
ax.legend(fontsize=10, loc='upper right')
ax.set_xlim(0, 1); ax.set_ylim(0, 1.02)
ax.grid(alpha=0.3)
plt.tight_layout()
plt.savefig(REPORTS/'pr_curves.png', dpi=150, bbox_inches='tight', facecolor='white')
plt.close()
print('Saved pr_curves.png')

print('\nAll 3 figures generated.')
