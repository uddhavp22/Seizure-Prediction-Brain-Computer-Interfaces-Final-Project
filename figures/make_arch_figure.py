"""
EEGNet-Conformer architecture diagram — left to right, simple.
"""
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.patches import FancyBboxPatch

fig, ax = plt.subplots(figsize=(18, 5))
ax.set_xlim(0, 18)
ax.set_ylim(0, 5)
ax.axis('off')

# ── block definitions ───────────────────────────────────────────────────────
# (x_center, label_line1, label_line2, shape, color)
BH = 2.2   # block height
BW = 1.9   # block width
CY = 2.8   # centre y of all blocks

C_INPUT = '#546E7A'
C_CONV  = '#1565C0'
C_NONL  = '#90A4AE'
C_PROJ  = '#E65100'
C_TRANS = '#2E7D32'
C_HEAD  = '#6A1B9A'

blocks = [
    # x     label top          label bot          shape            color
    ( 1.2,  'Input',           'EEG',             'B×20×1280',     C_INPUT),
    ( 3.4,  'Temporal',        'Conv (k=64)',      'B×8×20×1281',   C_CONV),
    ( 5.6,  'Depthwise',       'Spatial Conv',     'B×16×1×1281',   C_CONV),
    ( 7.8,  'Depthwise-',      'Separable Conv',   'B×16×1×40',     C_CONV),
    (10.2,  'Token',           'Projection',       'B×40×32',       C_PROJ),
    (12.4,  'Transformer',     'Encoder ×2',       'B×40×32',       C_TRANS),
    (14.6,  'Global',          'Avg Pool',         'B×32',          C_NONL),
    (16.8,  'Linear',          'Head',             'B×2',           C_HEAD),
]

# ── background zones ─────────────────────────────────────────────────────────
# CNN zone
cnn_x0 = 2.25
cnn_x1 = 9.0
ax.add_patch(FancyBboxPatch((cnn_x0, CY - BH/2 - 0.55), cnn_x1 - cnn_x0, BH + 1.05,
    boxstyle="round,pad=0.1", lw=1.2, linestyle='--',
    edgecolor='#1565C0', facecolor='#E3F2FD', zorder=0, alpha=0.5))
ax.text((cnn_x0 + cnn_x1)/2, CY - BH/2 - 0.35, 'CNN Frontend (EEGNet)',
        ha='center', va='top', fontsize=8, color='#1565C0', style='italic')

# Transformer zone
tr_x0 = 9.15
tr_x1 = 15.65
ax.add_patch(FancyBboxPatch((tr_x0, CY - BH/2 - 0.55), tr_x1 - tr_x0, BH + 1.05,
    boxstyle="round,pad=0.1", lw=1.2, linestyle='--',
    edgecolor='#2E7D32', facecolor='#E8F5E9', zorder=0, alpha=0.5))
ax.text((tr_x0 + tr_x1)/2, CY - BH/2 - 0.35, 'Transformer',
        ha='center', va='top', fontsize=8, color='#2E7D32', style='italic')

# ── draw blocks ──────────────────────────────────────────────────────────────
for (xc, l1, l2, shape, color) in blocks:
    rect = FancyBboxPatch((xc - BW/2, CY - BH/2), BW, BH,
        boxstyle="round,pad=0.12", lw=1.5,
        edgecolor='#222222', facecolor=color, zorder=2)
    ax.add_patch(rect)
    # two-line label inside block
    ax.text(xc, CY + 0.28, l1, ha='center', va='center',
            fontsize=9, fontweight='bold', color='white', zorder=3)
    ax.text(xc, CY - 0.28, l2, ha='center', va='center',
            fontsize=9, fontweight='bold', color='white', zorder=3)
    # shape below block
    ax.text(xc, CY - BH/2 - 0.18, shape, ha='center', va='top',
            fontsize=7.8, color='#333333', style='italic', zorder=3)

# ── arrows ───────────────────────────────────────────────────────────────────
for i in range(len(blocks) - 1):
    x_from = blocks[i][0]   + BW/2
    x_to   = blocks[i+1][0] - BW/2
    ax.annotate('', xy=(x_to - 0.05, CY), xytext=(x_from + 0.05, CY),
                arrowprops=dict(arrowstyle='->', color='#333333', lw=1.6), zorder=1)

# ── title & param count ───────────────────────────────────────────────────────
ax.text(9, 4.75, 'EEGNet-Conformer Architecture',
        ha='center', va='top', fontsize=13, fontweight='bold', color='#111111')
ax.text(9, 0.22, 'Total: 28,786 parameters   (EEGNet baseline: 2,706)',
        ha='center', va='bottom', fontsize=8.5, color='#444444')

plt.tight_layout()
plt.savefig('figures/fig_architecture.png', dpi=180, bbox_inches='tight', facecolor='white')
print("Saved.")
plt.show()
