# -*- coding: utf-8 -*-
"""Figures v19 (single smooth friction), English labels: witness, bifurcation, width, profit."""
import csv, json, math, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import repo_paths as RP
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import modele17_lisse as ML

OUT = str(RP.DIR_PROTO18)
FIG = str(RP.DIR_FIG)
C = json.load(open(f'{RP.DIR_CAL}/calib17_A3.json'))['C']
F_, K_, L_ = C['F'], C['kappa'], C['L']
BLEU, ROUGE, ORANGE, VERT, GRIS = '#2563EB', '#DC2626', '#EA580C', '#059669', '#9CA3AF'
NUIT = '#16213E'
plt.rcParams.update({'font.size': 9.5, 'axes.edgecolor': NUIT, 'axes.labelcolor': NUIT,
                     'xtick.color': NUIT, 'ytick.color': NUIT, 'axes.titlecolor': NUIT})

def a_of(mu):
    t = mu / 2.0
    return t * (1.0 - t)

def e_star0(mu):
    a = a_of(mu); e = 0.5 * a
    for _ in range(500):
        e_new = a * float(ML.phi_l(mu - F_ - K_ * e))
        if abs(e_new - e) < 1e-16:
            return e_new
        e = e_new
    return e

def psi(x, e, mu):
    return float(ML.quantities_lisse(x, e, mu, 0.0, C)['HM'])

def psi_newton(x0, mu):
    e = e_star0(mu); x = float(x0)
    for _ in range(80):
        d = psi(x, e, mu) / float(ML.quantities_lisse(x, e, mu, 0.0, C)['HM_x'])
        x -= d
        if abs(d) < 1e-13:
            return x
    return x

# ---------------------------------------------------------------- fig 2 : témoins
def fig2():
    Cw = dict(alpha_B=-1.60, alpha_S=-1.50, beta_B=2.50, beta_S=2.40,
              Gamma_B=1.80, Gamma_S=1.90, T0=0.12, F=0.15, kappa=0.25, L=1.0,
              g0_B=0.1, g0_S=0.1)
    mus = np.linspace(0.05, 2.0, 601)
    mx = []
    xs = np.linspace(0, 1, 401)
    for mu in mus:
        a = a_of(float(mu)); e = 0.5 * a
        for _ in range(500):
            e_new = a * float(ML.phi_l(float(mu) - Cw['F'] - Cw['kappa'] * e))
            if abs(e_new - e) < 1e-16:
                break
            e = e_new
        q = ML.quantities_lisse(xs, e, float(mu), 0.0, Cw)
        mx.append(float(np.max(q['bcR'])))
    bound = 12367383.0 / 26208800.0
    fig, ax = plt.subplots(figsize=(6.4, 3.1), constrained_layout=True)
    ax.plot(mus, mx, color=BLEU, lw=1.6, label=r'$\max_x\,\mathrm{bc}_R(x, e^{\star}(\mu))$ (smooth friction)')
    ax.axhline(bound, color=NUIT, ls='--', lw=1.1,
               label=r'analytic bound $12367383/26208800 \approx 0.4719$')
    ax.axhline(1.0, color=ROUGE, ls=':', lw=1.2, label='fold threshold $\\mathrm{bc}_R = 1$')
    ax.set_xlabel(r'commission $\mu$')
    ax.set_ylabel('maximal loop gain')
    ax.set_ylim(0, 1.15)
    ax.legend(loc='upper right', fontsize=8, frameon=False)
    ax.set_title('Witness case ($\\gamma^0 = 0.1$): no fold possible', fontsize=10)
    fig.savefig(f'{FIG}/fig2_temoins.pdf')
    plt.close(fig)
    print('fig2 ok, max courbe =', max(mx))

# ---------------------------------------------------------------- fig 3 : bifurcation
def fig3():
    rows = list(csv.DictReader(open(f'{OUT}/fig_branches18.csv')))
    up = [(float(r['mu']), float(r['x'])) for r in rows
          if r['branche'] == 'haute' and float(r['lam']) == 0.0]
    lo = [(float(r['mu']), float(r['x'])) for r in rows
          if r['branche'] == 'basse' and float(r['lam']) == 0.0]
    ref = [(float(r['mu']), float(r['x'])) for r in rows if r['branche'] == 'ref_e0']
    ctrl = json.load(open(f'{OUT}/controles18.json'))
    mu_c1, mu_c2 = ctrl['B']['pli_bas']['mu'], ctrl['B']['pli_haut']['mu']
    x_lo_f, x_up_f = ctrl['B']['pli_bas']['x'], ctrl['B']['pli_haut']['x']
    # branche médiane : racine intermédiaire de Psi dans la fenêtre
    med = []
    for mu in np.linspace(mu_c1 + 2e-4, mu_c2 - 2e-4, 140):
        xh = psi_newton(0.55, float(mu)); xb = psi_newton(0.25, float(mu))
        try:
            xm = ML.__dict__ and __import__('scipy.optimize', fromlist=['brentq']) \
                .brentq(lambda t: psi(t, e_star0(float(mu)), float(mu)),
                        xb + 1e-9, xh - 1e-9, xtol=1e-13)
            med.append((float(mu), xm))
        except Exception:
            pass
    # migration des plis (continuation)
    mig = {}
    for lam in (0.1, 0.3, 0.5):
        pl = min(ctrl['C']['pli_bas'], key=lambda t: abs(t['lam'] - lam))
        pu = min(ctrl['C']['pli_haut'], key=lambda t: abs(t['lam'] - lam))
        mig[lam] = (pl['mu'], pu['mu'])
    fig, ax = plt.subplots(figsize=(6.8, 3.6), constrained_layout=True)
    ax.axvspan(mu_c1, mu_c2, color=GRIS, alpha=0.18, lw=0)
    ax.plot([m for m, _ in ref], [x for _, x in ref], color=GRIS, ls='--', lw=1.2,
            label='reference at $e = 0$ (counterfactual)')
    ax.plot([m for m, _ in up], [x for _, x in up], color=BLEU, lw=1.7,
            label='high branch $x_H$ (stable)')
    ax.plot([m for m, _ in med], [x for _, x in med], color=ROUGE, lw=1.4,
            label='middle equilibrium (unstable)')
    ax.plot([m for m, _ in lo], [x for _, x in lo], color=ORANGE, lw=1.7,
            label='low branch $x_B$ (stable)')
    for lam, (m1, m2) in mig.items():
        ax.axvline(m1, color=NUIT, ls=':', lw=0.8)
        ax.axvline(m2, color=NUIT, ls=':', lw=0.8)
    ax.plot([mu_c1], [x_lo_f], 'o', color=NUIT, ms=5)
    ax.plot([mu_c2], [x_up_f], 'o', color=NUIT, ms=5)
    ax.annotate(r'$\mu_{c1}(\lambda)$', (mu_c1, 0.06), fontsize=8, color=NUIT,
                ha='right', rotation=90)
    ax.annotate(r'$\mu_{c2}(\lambda)$', (mu_c2, 0.06), fontsize=8, color=NUIT,
                ha='left', rotation=90)
    ax.set_xlabel(r'commission $\mu$')
    ax.set_ylabel(r'buyer mass $x$')
    ax.set_xlim(0.06, 1.25)
    ax.set_ylim(0, 1.0)
    ax.legend(loc='upper left', fontsize=8, frameon=False)
    ax.set_title(r'Participation equilibria at $\lambda = 0$ and fold migration '
                 r'($\lambda = 0.1\,;\,0.3\,;\,0.5$, smooth friction)', fontsize=9.5)
    fig.savefig(f'{FIG}/fig3_bifurcation.pdf')
    plt.close(fig)
    print('fig3 ok ; fenetre =', mu_c1, mu_c2)

# ---------------------------------------------------------------- fig 4 : largeur
def fig4():
    rows = list(csv.DictReader(open(f'{OUT}/fig_width18.csv')))
    lams = [float(r['lam']) for r in rows]
    Ws = [float(r['W']) for r in rows]
    ctrl = json.load(open(f'{OUT}/controles18.json'))
    W0 = ctrl['B']['W0']; slope = ctrl['B']['Wprime0_P7']
    fig, ax = plt.subplots(figsize=(5.6, 3.2), constrained_layout=True)
    ax.plot(lams, Ws, 'o-', color=BLEU, ms=3.5, lw=1.5, label=r'$W(\lambda)$ (continuation, 17 points)')
    lt = np.array([0.0, 0.5])
    ax.plot(lt, W0 + slope * lt, color=ROUGE, ls='--', lw=1.3,
            label=r"P7 tangent: $W'(0) = +0.009380$")
    ax.set_xlabel(r'learning intensity $\lambda$')
    ax.set_ylabel(r'window width $W(\lambda)$')
    ax.legend(loc='upper left', fontsize=8, frameon=False)
    ax.set_title(r'Widening of the bistability window (smooth friction, $\times\,2.22$ '
                 'over $[0;\\,0.5]$)', fontsize=9.5)
    fig.savefig(f'{FIG}/fig4_largeur.pdf')
    plt.close(fig)
    print('fig4 ok ; W(0.5) =', Ws[-1])

# ---------------------------------------------------------------- fig 5 : profit
def fig5():
    rows = list(csv.DictReader(open(f'{OUT}/fig_branches18.csv')))
    up = [(float(r['mu']), float(r['Pi'])) for r in rows
          if r['branche'] == 'haute' and float(r['lam']) == 0.0]
    lo = [(float(r['mu']), float(r['Pi'])) for r in rows
          if r['branche'] == 'basse' and float(r['lam']) == 0.0]
    lock = [(float(r['mu']), float(r['Pi'])) for r in rows
            if r['branche'] == 'verrouille' and float(r['lam']) == 0.0]
    prof = json.load(open(f'{OUT}/profit18.json'))
    st = prof['lambda_points'][0]['haute']['star']
    sup_lo = prof['lambda_points'][0]['basse']['sup']
    ctrl = json.load(open(f'{OUT}/controles18.json'))
    mu_c1, mu_c2 = ctrl['B']['pli_bas']['mu'], ctrl['B']['pli_haut']['mu']
    fig, ax = plt.subplots(figsize=(6.8, 3.6), constrained_layout=True)
    ax.axvspan(mu_c1, mu_c2, color=GRIS, alpha=0.18, lw=0)
    ax.plot([m for m, _ in lock], [p for _, p in lock], color=VERT, ls='--', lw=1.4,
            label=r'locked-in $\sigma = 0$ ($e \equiv 0$)')
    ax.plot([m for m, _ in lo], [p for _, p in lo], color=ORANGE, lw=1.7,
            label='low branch $x_B$')
    ax.plot([m for m, _ in up], [p for _, p in up], color=BLEU, lw=1.8,
            label='high branch $x_H$')
    ax.plot([st['mu_star']], [st['Pi_star']], 'o', color=ROUGE, ms=7, zorder=5,
            label=r'$\mu_H^* = 0.852276$, $\Pi_H^* = 0.458097$')
    ax.plot([sup_lo['mu_bord']], [sup_lo['Pi_sup']], 's', color=NUIT, ms=6, zorder=5,
            label=r'$\sup \Pi_B$ at the fold $\mu_{c1}$')
    ax.axvline(mu_c2, color=NUIT, ls=':', lw=0.9)
    ax.set_xlabel(r'commission $\mu$')
    ax.set_ylabel(r'profit $\Pi(\mu) = (\mu - c)(1-e)Q$, $c = 0$')
    ax.set_xlim(0.06, 1.4)
    ax.set_ylim(-0.02, 0.52)
    ax.legend(loc='upper right', fontsize=8, frameon=False)
    ax.set_title(r'Profit along the stable branches at $\lambda = 0$ (smooth friction); '
                 'shaded window', fontsize=9.5)
    fig.savefig(f'{FIG}/fig5_profit.pdf')
    plt.close(fig)
    print('fig5 ok ; mu* =', st['mu_star'], 'Pi* =', st['Pi_star'])

if __name__ == '__main__':
    import os
    os.makedirs(FIG, exist_ok=True)
    fig2(); fig3(); fig4(); fig5()
