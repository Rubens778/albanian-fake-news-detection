"""Generate academic prediction output diagram using REAL articles and predictions."""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from pathlib import Path

REPORTS = Path(__file__).parent

# ── Load real data ─────────────────────────────────────────────────────────────
tr_test   = pd.read_csv(str(Path(__file__).parent.parent / 'data/datasets_v5/transformer_test.csv'),
                        encoding='utf-8-sig')
xlm_probs = np.load(str(Path(__file__).parent.parent / 'modeling/xlm_roberta_outputs/test_probs.npy'))
y_true    = tr_test['label'].values
sources   = tr_test['source'].values
titles    = tr_test['title'].values
prob_fake = xlm_probs[:, 1]
t         = 0.19
pred      = (prob_fake >= t).astype(int)

# ── Hand-pick representative real examples ────────────────────────────────────
# (index, intended_role)
picks = [
    (0,  'Correct — Real, high confidence'),
    (19, 'Correct — Real, high confidence'),
    (13, 'Correct — Fake, high confidence'),
    (2,  'Correct — Fake, moderate confidence'),
    (11, 'Misclassified — uncertain zone'),
]

rows = []
for idx, role in picks:
    src   = sources[idx]
    title = titles[idx][:65] + ('...' if len(titles[idx]) > 65 else '')
    true  = y_true[idx]
    p     = prob_fake[idx]
    pr    = pred[idx]
    correct = pr == true
    label_str = 'Fake' if pr == 1 else 'Real'
    rows.append((src, title, label_str, p, correct, role))

# ── Plot ──────────────────────────────────────────────────────────────────────
C_REAL = '#27ae60'
C_FAKE = '#c0392b'
C_GREY = '#555555'
C_LITE = '#aaaaaa'
C_WARN = '#d35400'

fig, ax = plt.subplots(figsize=(12, 5.2))
ax.set_xlim(0, 12)
ax.set_ylim(0, 5.2)
ax.axis('off')
fig.patch.set_facecolor('white')

# Column headers
ax.text(0.2,  4.85, 'Source',            fontsize=9,  color=C_LITE, style='italic')
ax.text(2.3,  4.85, 'Article title',     fontsize=9,  color=C_LITE, style='italic')
ax.text(8.55, 4.85, 'Prediction',        fontsize=9,  color=C_LITE, style='italic')
ax.text(9.85, 4.85, 'P(class)',          fontsize=9,  color=C_LITE, style='italic')
ax.text(11.1, 4.85, '',                  fontsize=9,  color=C_LITE, style='italic')
ax.axhline(4.62, xmin=0.015, xmax=0.985, color='#cccccc', lw=0.8)

# Vertical divider
ax.axvline(8.3, ymin=0.08, ymax=0.88, color='#dddddd', lw=1, linestyle='--')

y_pos = [4.25, 3.48, 2.71, 1.94, 1.17]

for (src, title, label, p, correct, role), y in zip(rows, y_pos):
    col  = C_REAL if label == 'Real' else C_FAKE
    conf = (1 - p) if label == 'Real' else p

    # Source
    ax.text(0.2, y, src, fontsize=8.5, va='center', color=C_GREY, style='italic')

    # Title
    ax.text(2.3, y, f'"{title}"', fontsize=8.5, va='center', color='#222222')

    # Arrow
    ax.annotate('', xy=(8.6, y), xytext=(8.35, y),
                arrowprops=dict(arrowstyle='->', color=C_LITE, lw=1))

    # Predicted label
    ax.text(8.7, y, label, fontsize=10.5, va='center',
            color=col, fontweight='bold')

    # Probability
    ax.text(9.85, y, f'{conf:.0%}', fontsize=10, va='center', color=C_GREY)

    # Tick / cross
    marker     = '✓' if correct else '✗'
    marker_col = '#27ae60' if correct else C_WARN
    ax.text(11.1, y, marker, fontsize=12, va='center',
            color=marker_col, fontweight='bold')

    # Separator
    if y > 1.1:
        ax.axhline(y - 0.38, xmin=0.015, xmax=0.985,
                   color='#eeeeee', lw=0.7)

# Uncertain zone annotation for last row
ax.text(9.85, 0.75, '← uncertain: recommend human review',
        fontsize=8, color=C_WARN, style='italic', va='center')

# Caption
ax.text(6.0, 0.28,
        'XLM-RoBERTa-large v5, threshold t = 0.19. '
        'P denotes P(Fake) for Fake predictions and P(Real) for Real predictions. '
        '✓ = correct,  ✗ = misclassified.',
        ha='center', va='center', fontsize=7.8, color=C_LITE, style='italic')

plt.tight_layout(pad=0.4)
plt.savefig(REPORTS / 'prediction_output_diagram.png', dpi=180,
            bbox_inches='tight', facecolor='white')
plt.close()
print('Saved prediction_output_diagram.png')
