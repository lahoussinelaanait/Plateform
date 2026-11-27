# -*- coding: utf-8 -*-
"""
v19 — vérification numérique du résumé/introduction proposés et du tableau
« trois situations » (fermé à son optimum / ouvert au même tarif / ouvert réoptimisé).

Sortie : out19/verification_v19.json
"""
import sys, json, os
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import repo_paths as RP
import numpy as np
from scipy.optimize import brentq, minimize_scalar
import modele17_lisse as ML

OUT = str(RP.DIR_V19)
os.makedirs(OUT, exist_ok=True)
os.makedirs(OUT, exist_ok=True)

C = json.load(open(f'{RP.DIR_CAL}/calib17_A3.json'))['C']
res = {}

def a_of(mu):
    t = mu / 2.0
    return t * (1.0 - t)

# ------------------------------------------------------------------ marché fermé (e = 0)
def closed_xy(mu, x0=0.5):
    """Équilibre fermé symétrique : x = D_B(mu/2 - g0B y), y = D_S(mu/2 - g0S x), e = 0."""
    ab, as_ = C['alpha_B'], C['alpha_S']
    bb, bs = C['beta_B'], C['beta_S']
    g0B, g0S = C['g0_B'], C['g0_S']
    x, y = x0, x0
    for _ in range(400):
        zB = mu / 2.0 - g0B * y
        zS = mu / 2.0 - g0S * x
        xn = ML.D_of(zB, ab, bb)
        yn = ML.D_of(zS, as_, bs)
        # amortissement simple
        xn = 0.5 * xn + 0.5 * x
        yn = 0.5 * yn + 0.5 * y
        if max(abs(xn - x), abs(yn - y)) < 1e-15:
            x, y = xn, yn
            break
        x, y = xn, yn
    # résidus
    rB = ML.D_of(mu / 2.0 - g0B * y, ab, bb) - x
    rS = ML.D_of(mu / 2.0 - g0S * x, as_, bs) - y
    return x, y, max(abs(rB), abs(rS))

def Pi_closed(mu):
    x, y, r = closed_xy(mu)
    return mu * x * y

def dPi_closed(mu, h=1e-6):
    return (Pi_closed(mu + h) - Pi_closed(mu - h)) / (2 * h)

# unicité : balayage grossier de Psi(x) = D(mu/2 - g0 x) - x sur x in (0,1)
def closed_roots(mu, n=4001):
    ab, bb = C['alpha_B'], C['beta_B']
    g0 = C['g0_B']
    xs = np.linspace(1e-6, 1 - 1e-6, n)
    vals = ML.D_of(mu / 2.0 - g0 * xs, ab, bb) - xs
    roots = []
    for i in range(n - 1):
        if vals[i] == 0.0:
            roots.append(xs[i])
        elif vals[i] * vals[i + 1] < 0:
            roots.append(brentq(lambda t: float(ML.D_of(mu / 2.0 - g0 * t, ab, bb)) - t,
                                xs[i], xs[i + 1], xtol=1e-15))
    return roots

# ------------------------------------------------------------------ marché ouvert (3D)
def open_eq(mu, lam=0.0, z0=(0.7, 0.85, 0.1)):
    """Point fixe 3D : x = R_B(y, e), y = R_S(x, e), e = a*phi(Delta)."""
    x, y, e = z0
    for _ in range(2000):
        dB, dS, en = ML.dyn_step(x, y, e, mu, lam, C)
        xn, yn, en2 = 0.5 * dB + 0.5 * x, 0.5 * dS + 0.5 * y, 0.5 * en + 0.5 * e
        if max(abs(xn - x), abs(yn - y), abs(en2 - e)) < 1e-15:
            x, y, e = xn, yn, en2
            break
        x, y, e = xn, yn, en2
    # polissage Newton 3D
    sol, _ = ML.newton_eq3((x, y, e), mu, lam, C, tol=1e-14, it_max=60)
    if sol is None:
        sol = np.array([x, y, e])
    x, y, e = sol
    Q = x * y
    QV = (1.0 - e) * Q
    Pi = mu * QV
    return dict(x=float(x), y=float(y), e=float(e), Q=float(Q), QV=float(QV), Pi=float(Pi))

def open_roots(mu, lam=0.0, n=1201):
    """Nombre d'équilibres ouverts : racines de Psi(x) via balayage + Newton."""
    xs = np.linspace(1e-4, 1 - 1e-4, n)
    vals = []
    for x in xs:
        e = ML.solve_e_star(mu, lam, C, x=x, y=0.7)
        _, yv, _ = ML.dyn_step(x, 0.0, e, mu, lam, C)
        vals.append(yv - x)
    vals = np.array(vals)
    signs = np.sign(vals)
    nch = int(np.sum(signs[:-1] * signs[1:] < 0))
    return nch + 1

# ================================================================== 1. marché fermé
# unicité sur la grille de commission
mu_grid = np.linspace(0.06, 2.0, 195)
nroots_max = 0
for mu in mu_grid:
    nr = len(closed_roots(mu, n=2001))
    nroots_max = max(nroots_max, nr)
res['closed_unique_max_roots'] = nroots_max

opt = minimize_scalar(lambda m: -Pi_closed(m), bounds=(0.06, 2.0), method='bounded',
                      options={'xatol': 1e-13})
mu_f = opt.x
# polissage Brent sur la dérivée
mu_c = brentq(dPi_closed, mu_f - 1e-3, mu_f + 1e-3, xtol=1e-14)
x_c, y_c, r_c = closed_xy(mu_c)
Q_c = x_c * y_c
Pi_c = mu_c * Q_c
res['closed'] = dict(mu_star=mu_c, x=x_c, y=y_c, Q=Q_c, Pi=Pi_c, resid=r_c,
                     n_roots_at_star=len(closed_roots(mu_c, n=8001)))
print("FERMÉ : mu* = %.9f  x = %.9f  y = %.9f  Q = %.9f  Pi = %.9f" % (mu_c, x_c, y_c, Q_c, Pi_c))

# ================================================================== 2. ouvert au même tarif
mu1 = mu_c
eq1 = open_eq(mu1, 0.0, z0=(x_c, y_c, 0.05))
res['open_same_fee'] = dict(mu=mu1, **eq1,
                            n_roots=open_roots(mu1))
print("OUVERT même tarif : mu = %.9f  x = %.9f  y = %.9f  e = %.9f  Q = %.9f  QV = %.9f  Pi = %.9f"
      % (mu1, eq1['x'], eq1['y'], eq1['e'], eq1['Q'], eq1['QV'], eq1['Pi']))
print("  ratios : rencontres %+.4f %% ; direct %+.4f %% ; QV %+.4f %% ; Pi %+.4f %%"
      % (100 * (eq1['Q'] / Q_c - 1), 100 * eq1['e'], 100 * (eq1['QV'] / Q_c - 1),
         100 * (eq1['Pi'] / Pi_c - 1)))
res['open_same_fee_ratios'] = dict(
    Q=(eq1['Q'] / Q_c - 1), e=eq1['e'], QV=(eq1['QV'] / Q_c - 1), Pi=(eq1['Pi'] / Pi_c - 1))

# ================================================================== 3. ouvert réoptimisé
P = json.load(open(f'{RP.DIR_PROTO18}/profit18.json'))
st = P['lambda_points'][0]['haute']['star']
mu2, e2, Q2, Pi2 = st['mu_star'], st['e_star'], st['Q_star'], st['Pi_star']
QV2 = (1.0 - e2) * Q2
res['open_reopt'] = dict(mu=mu2, e=e2, Q=Q2, QV=QV2, Pi=Pi2,
                         x=st['x_star'], y=st['y_star'])
print("OUVERT réoptimisé : mu* = %.9f  e* = %.9f  Q* = %.9f  QV* = %.9f  Pi* = %.9f"
      % (mu2, e2, Q2, QV2, Pi2))
print("  ratios vs fermé : rencontres %+.4f %% ; QV %+.4f %% ; Pi x%.4f"
      % (100 * (Q2 / Q_c - 1), 100 * (QV2 / Q_c - 1), Pi2 / Pi_c))
res['open_reopt_ratios'] = dict(Q=(Q2 / Q_c - 1), QV=(QV2 / Q_c - 1), Pi=Pi2 / Pi_c)

# unicité au voisinage des trois situations
res['open_roots_reopt'] = open_roots(mu2)

# ================================================================== 4. écarts de profit aux seuils
mu_c1, mu_c2 = 0.9957386013449908, 1.0
e_fold2 = 0.20342526767531313
Q_fold2 = 0.315
Pi_high_fold = mu_c2 * (1 - e_fold2) * Q_fold2
# équilibre haut juste avant le pli (continuation) :
eqH_c2 = open_eq(mu_c2 - 1e-6, 0.0, z0=(0.50, 0.75, 0.2))
eqL_c2 = open_eq(mu_c2, 0.0, z0=(0.25, 0.45, 0.2))
eqL_c1 = open_eq(mu_c1, 0.0, z0=(0.31, 0.56, 0.2))
eqH_c1 = open_eq(mu_c1 - 1e-6, 0.0, z0=(0.52, 0.78, 0.2))
Pi_low_c2 = eqL_c2['Pi']
Pi_low_c1 = eqL_c1['Pi']   # = valeur au pli bas (branche basse née au pli)
res['thresholds'] = dict(
    mu_c1=mu_c1, mu_c2=mu_c2,
    Pi_high_analytic_fold_c2=Pi_high_fold,
    eqH_just_below_c2=eqH_c2, eqL_at_c2=eqL_c2, eqL_at_c1=eqL_c1, eqH_just_below_c1=eqH_c1,
    gap_c2_rel_high=(Pi_high_fold - Pi_low_c2) / Pi_high_fold,
    ratio_c2=Pi_high_fold / Pi_low_c2,
    gap_c2_rel_low=(Pi_high_fold - Pi_low_c2) / Pi_low_c2,
    gap_c1_HL_rel_high=(eqH_c1['Pi'] - Pi_low_c1) / eqH_c1['Pi'],
    ratio_c1_HL=eqH_c1['Pi'] / Pi_low_c1)
print("PLI HAUT mu_c2=1 : Pi_haut(pli) = %.9f ; Pi_bas(1.0) = %.9f ; écart/ Pi_haut = %.4f ; facteur = %.4f"
      % (Pi_high_fold, Pi_low_c2, (Pi_high_fold - Pi_low_c2) / Pi_high_fold, Pi_high_fold / Pi_low_c2))
print("PLI BAS mu_c1 : Pi_haut(mu_c1-) = %.9f ; Pi_bas(pli) = %.9f ; écart/ Pi_haut = %.4f ; facteur = %.4f"
      % (eqH_c1['Pi'], Pi_low_c1, (eqH_c1['Pi'] - Pi_low_c1) / eqH_c1['Pi'], eqH_c1['Pi'] / Pi_low_c1))

# ================================================================== 5. contrôle e* au pli bas / sup Pi_B
Pi_supB = mu_c1 * (1 - 0.20304103487923475) * 0.16713484423185468
res['sup_Pi_B_analytic'] = Pi_supB
print("sup Pi_B analytique au pli bas = %.9f" % Pi_supB)

# ================================================================== 6. Lerner au fermé (contrôle)
# élasticité du volume fermé au optimum
h = 1e-7
epsQ_c = -mu_c * (Pi_closed(mu_c + h) - Pi_closed(mu_c - h)) / (2 * h) / Pi_c
res['closed_epsQ'] = epsQ_c
print("élasticité volume fermé à l'optimum = %.6f (attendu : 1)" % epsQ_c)

json.dump(res, open(os.path.join(OUT, 'verification_v19.json'), 'w'), indent=1)
print("\nJSON écrit dans", os.path.join(OUT, 'verification_v19.json'))
