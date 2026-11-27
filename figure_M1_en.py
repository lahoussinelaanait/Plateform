# -*- coding: utf-8 -*-
"""Figure M1 (v19, English labels): basin geometry under the smooth calibration
A-gamma (slice e0 = e_saddle), two regimes lambda = 0 / 0.5.
CSV codes: 0 = low basin, 1 = asymmetric cycle, 2 = high basin."""
import sys, csv, json
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import repo_paths as RP
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter
from matplotlib.lines import Line2D

plt.rcParams.update({
    'font.sans-serif': ['DejaVu Sans'], 'font.family': 'sans-serif',
    'axes.unicode_minus': False, 'font.size': 10.5,
    'axes.titlesize': 10.5, 'axes.labelsize': 10,
    'legend.fontsize': 9, 'figure.dpi': 200,
    'figure.constrained_layout.use': True,
})
OUT = str(RP.DIR_BASINS)
FIG = str(RP.DIR_FIG)

fr = FuncFormatter(lambda v, _: ('%g' % round(v, 2)))

d = json.load(open(f'{OUT}/bassins17.json'))
reg = d['equilibres']['regimes']
COL = {0: '#E87722', 1: '#8C7FC0', 2: '#1B9E77'}   # bas, cycle, haut

fig, axes = plt.subplots(1, 2, figsize=(7.6, 4.3), sharey=True)
titres = [('0.0', r'$\lambda = 0$, $\mu = 0.99787$ ($e_0 = e_{\mathrm{saddle}}$)'),
          ('0.5', r'$\lambda = 0.5$, $\mu = 1.00466$ ($e_0 = e_{\mathrm{saddle}}$)')]
fichiers = {'0.0': 'lam00', '0.5': 'lam05'}
for ax, (lam_s, titre) in zip(axes, titres):
    L = np.loadtxt(f'{OUT}/fig_M1_{fichiers[lam_s]}.csv', delimiter=',', dtype=int)
    img = np.zeros(L.shape + (3,))
    for code, c in COL.items():
        img[L.T == code] = matplotlib.colors.to_rgb(c)
    ax.imshow(img, origin='lower', extent=[0, 1, 0, 1], aspect='equal',
              interpolation='nearest')
    rec = reg[lam_s]
    XB, XS, XH = rec['eqs']
    ax.plot(XB['x'], XB['y'], 'o', mfc='white', mec='#374151', ms=7, mew=1.4, zorder=5)
    ax.plot(XH['x'], XH['y'], 'o', mfc='#17A2B8', mec='#374151', ms=7, mew=1.0, zorder=5)
    ax.plot(XS['x'], XS['y'], 'X', mfc='#F5C518', mec='#374151', ms=9, mew=1.0, zorder=6)
    if lam_s == '0.0':
        # frontières exactes de la structure produit dans la tranche e0 = e_selle
        ax.axvline(XS['x'], color='white', lw=0.9, ls=(0, (4, 3)), alpha=0.85, zorder=4)
        ax.axhline(XS['y'], color='white', lw=0.9, ls=(0, (4, 3)), alpha=0.85, zorder=4)
    ax.set_title(titre)
    ax.set_xlabel(r'Initial buyer mass $M_{B,0}$')
    ax.set_xlim(0, 1); ax.set_ylim(0, 1)
    ax.xaxis.set_major_formatter(fr); ax.yaxis.set_major_formatter(fr)
axes[0].set_ylabel(r'Initial seller mass $M_{S,0}$')

handles = [
    matplotlib.patches.Patch(facecolor=COL[0], label='Low basin ($x_B$)'),
    matplotlib.patches.Patch(facecolor=COL[2], label='High basin ($x_H$)'),
    matplotlib.patches.Patch(facecolor=COL[1], label='Asymmetric cycle (period 2)'),
    Line2D([], [], marker='X', mfc='#F5C518', mec='#374151', ls='none', ms=9,
           label=r'Saddle separatrix ($X_{\mathrm{saddle}}$)'),
    Line2D([], [], marker='o', mfc='white', mec='#374151', ls='none', ms=7,
           label='Low equilibrium $X_B$'),
    Line2D([], [], marker='o', mfc='#17A2B8', mec='#374151', ls='none', ms=7,
           label='High equilibrium $X_H$'),
]
fig.legend(handles=handles, loc='outside lower center', ncol=3, frameon=False)
fig.savefig(f'{FIG}/figM1_bassins.pdf')
fig.savefig(f'{FIG}/figM1_bassins.png')
plt.close(fig)
print('fig M1 écrite :', f'{FIG}/figM1_bassins.pdf / .png')
