"""Minimal figure helpers used by controls.py (style, panel letters, layout check stub)."""
import matplotlib.pyplot as plt

def apply_figure_style(frame='open', font=None, sizes=(9, 8, 7), grid=False):
    b, m, s = sizes
    plt.rcParams.update({'font.size': b, 'axes.labelsize': b, 'axes.titlesize': b, 'legend.fontsize': m,
                         'xtick.labelsize': s, 'ytick.labelsize': s, 'axes.spines.top': False,
                         'axes.spines.right': False, 'legend.frameon': False, 'axes.titlelocation': 'left',
                         'savefig.dpi': 400, 'savefig.bbox': 'tight', 'pdf.fonttype': 42, 'axes.grid': grid})

def set_frame(ax, style='open'):
    for side in ('top', 'right'):
        ax.spines[side].set_visible(style == 'boxed')

def panel_letter(ax, letter, dx=-0.18, dy=1.02, case='lower', fontsize=None):
    t = letter.lower() if case == 'lower' else letter.upper()
    ax.text(dx, dy, t, transform=ax.transAxes, fontweight='bold',
            fontsize=fontsize or plt.rcParams['font.size'] + 1, va='bottom', ha='left')

def goodness_arrow(ax, text='higher = better', loc='upper left', axis='y', fontsize=None, arrow=None):
    a = arrow or ('↓' if text.startswith('lower') else '↑')
    ax.text(0.01, 0.99, f'{a} {text}', transform=ax.transAxes, va='top', ha='left', color='#6B6B6B',
            fontsize=fontsize or plt.rcParams['legend.fontsize'])

def panel_crops(*a, **k):
    return {}

def render_check(*a, **k):
    return dict.fromkeys(('overlaps', 'outside', 'cut', 'small', 'on_data'), ())
