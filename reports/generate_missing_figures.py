"""Generate missing thesis figures: ROC curves, confusion matrices, feature importance, LOSO table."""
import json, pickle, sys
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import seaborn as sns
from sklearn.metrics import roc_curve, roc_auc_score, confusion_matrix, f1_score
from pathlib import Path
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent.parent))
from modeling.train import get_feature_cols

REPORTS = Path(__file__).parent
sns.set_theme(style='whitegrid', font_scale=1.15)

# ── Load predictions ──────────────────────────────────────────────────────────
with open('modeling/checkpoints/test_predictions.pkl', 'rb') as f:
    preds = pickle.load(f)
with open('modeling/checkpoints/best_thresholds.json') as f:
    thresholds = json.load(f)

y_test_classical = np.load('modeling/checkpoints/y_test.npy')          # 2805 source-aware
xlm_probs        = np.load('modeling/xlm_roberta_outputs/test_probs.npy')
tr_test_df       = pd.read_csv('data/datasets_v5/transformer_test.csv', encoding='utf-8-sig')
y_test_xlm       = tr_test_df['label'].values                           # 2393 transformer split

lgbm_probs = preds['lgbm'][:, 1]
rf_probs   = preds['rf'][:, 1]
xlm_p1     = xlm_probs[:, 1]
t_lgbm     = thresholds['lgbm']['threshold']
t_rf       = thresholds['rf']['threshold']
t_xlm      = 0.26

# ─────────────────────────────────────────────────────────────────────────────
# FIG 1: ROC Curves
# ─────────────────────────────────────────────────────────────────────────────
fig, ax = plt.subplots(figsize=(8, 7))
configs = [
    ('LightGBM  (n=2,805)',              lgbm_probs, y_test_classical, '#3498db', '-'),
    ('Random Forest  (n=2,805)',         rf_probs,   y_test_classical, '#2ecc71', '--'),
    ('XLM-RoBERTa-large v5  (n=2,805)', xlm_p1,     y_test_xlm,       '#e74c3c', '-'),
]
for label, probs, y, color, ls in configs:
    fpr, tpr, _ = roc_curve(y, probs)
    a = roc_auc_score(y, probs)
    ax.plot(fpr, tpr, color=color, lw=2.2, linestyle=ls,
            label=f'{label}  (AUC = {a:.3f})')
ax.plot([0, 1], [0, 1], 'k--', lw=1, alpha=0.4)
ax.set_xlabel('False Positive Rate', fontsize=12)
ax.set_ylabel('True Positive Rate', fontsize=12)
ax.set_title(
    'ROC Curves — Core Models\n'
    '(Source-aware split, n=2,805)',
    fontsize=12)
ax.legend(fontsize=10, loc='lower right')
ax.grid(alpha=0.3)
plt.tight_layout()
plt.savefig(REPORTS / 'roc_curves.png', dpi=150, bbox_inches='tight')
plt.close()
print('Saved roc_curves.png')

# ─────────────────────────────────────────────────────────────────────────────
# FIG 2: Confusion matrices — LGBM and RF
# ─────────────────────────────────────────────────────────────────────────────
fig, axes = plt.subplots(1, 2, figsize=(12, 5))
cm_configs = [
    ('LightGBM',      lgbm_probs, y_test_classical, t_lgbm),
    ('Random Forest', rf_probs,   y_test_classical, t_rf),
]
for ax, (label, probs, y, thr) in zip(axes, cm_configs):
    pred_bin = (probs >= thr).astype(int)
    cm = confusion_matrix(y, pred_bin)
    cm_norm = cm.astype(float) / cm.sum(axis=1, keepdims=True)
    annot = [[f'{cm[i,j]}\n({cm_norm[i,j]:.0%})' for j in range(2)] for i in range(2)]
    sns.heatmap(cm, annot=annot, fmt='', cmap='Blues', ax=ax,
                xticklabels=['Real', 'Fake'], yticklabels=['Real', 'Fake'],
                linewidths=0.5, cbar=False, annot_kws={'size': 12})
    f1 = f1_score(y, pred_bin, pos_label=1, zero_division=0)
    auc_v = roc_auc_score(y, probs)
    ax.set_title(f'{label}\nAUC={auc_v:.3f}  F1-Fake={f1:.3f}  t={thr:.2f}', fontsize=12)
    ax.set_xlabel('Predicted', fontsize=11)
    ax.set_ylabel('True', fontsize=11)
plt.suptitle(
    'Confusion Matrices — Classical Models\n(Source-Aware Test Split, n = 2,805)',
    fontsize=13, y=1.02)
plt.tight_layout()
plt.savefig(REPORTS / 'confusion_matrices_classical.png', dpi=150, bbox_inches='tight')
plt.close()
print('Saved confusion_matrices_classical.png')

# ─────────────────────────────────────────────────────────────────────────────
# FIG 3: Feature importance — top 20
# ─────────────────────────────────────────────────────────────────────────────
with open('modeling/checkpoints/lgbm/lgbm_model.pkl', 'rb') as f:
    lgbm_model = pickle.load(f)
imp = lgbm_model.booster_.feature_importance(importance_type='gain')

train_df  = pd.read_csv('data/datasets_v5/features_train.csv', encoding='utf-8-sig')
feat_cols = get_feature_cols(train_df)
all_names = feat_cols + [f'lsa_{i}' for i in range(50)]

def display(n):
    prefixes = {
        'lex_': 'Lex: ', 'disc_': 'Disc: ', 'emo_': 'Emo: ',
        'cb_': 'CB: ', 'read_': 'Read: ', 'evt_': 'Evt: ',
        'cred_sig_': 'Cred: ', 'lsa_': 'LSA-',
    }
    for p, rep in prefixes.items():
        if n.startswith(p):
            return rep + n[len(p):]
    return n

GROUP_COLOR = {
    'lex_': '#3498db', 'disc_': '#9b59b6', 'emo_': '#e74c3c',
    'cb_': '#e67e22',  'read_': '#1abc9c', 'evt_': '#f39c12',
    'cred_': '#95a5a6', 'lsa_': '#2c3e50',
}

def feat_color(n):
    for p, c in GROUP_COLOR.items():
        if n.startswith(p):
            return c
    return '#7f8c8d'

top_n   = 20
top_idx = np.argsort(imp)[::-1][:top_n]
top_names   = [all_names[i] for i in top_idx]
top_display = [display(n) for n in top_names]
top_imp     = imp[top_idx]
top_colors  = [feat_color(n) for n in top_names]

fig, ax = plt.subplots(figsize=(10, 7))
ax.barh(range(top_n), top_imp[::-1], color=top_colors[::-1], edgecolor='white', height=0.7)
ax.set_yticks(range(top_n))
ax.set_yticklabels(top_display[::-1], fontsize=10)
ax.set_xlabel('Split Gain (LightGBM)', fontsize=12)
ax.set_title(
    'Top 20 Feature Importances — LightGBM (Split Gain)\n'
    '84-dimensional feature space (34 hand-crafted + 50 LSA)',
    fontsize=12)
legend_patches = [mpatches.Patch(color=c, label=l) for l, c in [
    ('Lexical', '#3498db'), ('Discourse', '#9b59b6'), ('Emotional', '#e74c3c'),
    ('Clickbait', '#e67e22'), ('Readability', '#1abc9c'), ('Event', '#f39c12'),
    ('LSA', '#2c3e50'),
]]
ax.legend(handles=legend_patches, fontsize=9, loc='lower right', ncol=2, framealpha=0.9)
ax.grid(axis='x', alpha=0.3)
plt.tight_layout()
plt.savefig(REPORTS / 'feature_importance_top20.png', dpi=150, bbox_inches='tight')
plt.close()
print('Saved feature_importance_top20.png')

# ─────────────────────────────────────────────────────────────────────────────
# FIG 4: LOSO per-source table
# ─────────────────────────────────────────────────────────────────────────────
with open('reports/loso_results.json') as f:
    loso = json.load(f)

per_src = loso['per_source']

REAL_MISCLASSIFIED = {
    'ABC News Albania', 'Argumentum', 'BalkanWeb', 'Euronews Albania',
    'Reporter', 'Shekulli', 'Top Channel',
}
FAKE_MISCLASSIFIED = {'Nacionale Kosovo', 'Periskopi', 'Zeri Kosovo'}

rows = []
for src, d in sorted(per_src.items(), key=lambda x: (x[1]['true_label'], x[0])):
    true_lbl = 'Real' if d['true_label'] == 0 else 'Fake'
    lgbm_acc = d['lgbm']['acc']
    rf_acc   = d['rf']['acc']
    if src in REAL_MISCLASSIFIED:
        cat = 'Topical overlap (Real misclassified as Fake)'
    elif src in FAKE_MISCLASSIFIED:
        cat = 'Register similarity (Fake misclassified as Real)'
    else:
        cat = 'Correctly classified'
    rows.append([src, true_lbl, f'{lgbm_acc:.3f}', f'{rf_acc:.3f}', cat])

fig, ax = plt.subplots(figsize=(17, 11))
ax.axis('off')
col_labels = ['Source', 'Label', 'LGBM Acc', 'RF Acc', 'LOSO Failure Category']
table = ax.table(
    cellText=rows,
    colLabels=col_labels,
    cellLoc='left',
    loc='center',
)
table.auto_set_font_size(False)
table.set_fontsize(9.5)
table.auto_set_column_width([0, 1, 2, 3, 4])
table.scale(1, 1.5)

CAT_COLORS = {
    'Topical overlap (Real misclassified as Fake)':    '#fdebd0',
    'Register similarity (Fake misclassified as Real)': '#fde8e8',
    'Correctly classified':                             '#eafaf1',
}
for i, row in enumerate(rows):
    color = CAT_COLORS.get(row[4], 'white')
    for j in range(5):
        table[i + 1, j].set_facecolor(color)

for j in range(5):
    table[0, j].set_facecolor('#2c3e50')
    table[0, j].set_text_props(color='white', fontweight='bold')

legend_patches = [mpatches.Patch(color=c, label=l) for l, c in CAT_COLORS.items()]
ax.legend(handles=legend_patches, fontsize=9.5, loc='lower center',
          bbox_to_anchor=(0.5, -0.04), ncol=3, framealpha=0.9)

ax.set_title(
    'LOSO Per-Source Results  (29 sources, n ≥ 20)\n'
    'LGBM and Random Forest accuracy when each source is individually held out',
    fontsize=12, pad=18, fontweight='bold')
plt.tight_layout()
plt.savefig(REPORTS / 'loso_per_source_table.png', dpi=150, bbox_inches='tight')
plt.close()
print('Saved loso_per_source_table.png')

print('\nAll 4 figures generated successfully.')
