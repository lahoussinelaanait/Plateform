# -*- coding: utf-8 -*-
"""Suite de vérification de l'audit : inf AC/AC0 (convention déclarée),
crochets normalisés, certification mpmath 40 digits des dérivées aux plis."""
import sys, json, csv, math
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import repo_paths as RP
import numpy as np
from mpmath import mp, mpf, exp as mpexp
import modele17_lisse as ML
import protocole18_lisse as P

C = P.C; F_, K_, L_ = C['F'], C['kappa'], C['L']
prof = json.load(open(f'{RP.DIR_PROTO18}/profit18.json'))
ctrl = json.load(open(f'{RP.DIR_PROTO18}/controles18.json'))

print('=' * 70)
print('C-bis. inf AC/AC0 à dénominateur figé mu=1, deux branches, mu in [0.06, 2]')
AC0_ref = 0.0014862653020742242 / 0.01   # AC(0) à mu=1
rows = [r for r in csv.DictReader(open(f'{RP.DIR_PROTO18}/fig_branches18.csv'))
        if r['branche'] in ('haute', 'basse') and float(r['lam']) == 0.0]
inf_ratio, at = 1e9, None
for r in rows:
    mu, e = float(r['mu']), float(r['e'])
    R = float(r['bcR'])
    if R <= 0 or e <= 1e-12:
        continue
    T = e * mu / 2
    LB = 0.1 + 0.6268258393719466 * T / (0.1 + T)
    AC = R / (LB * LB)
    ratio = AC / AC0_ref
    if ratio < inf_ratio:
        inf_ratio, at = ratio, (mu, e)
print(f'   inf ratio (dénominateur mu=1) = {inf_ratio:.3e} à mu={at[0]:.4f} e={at[1]:.2e}')
prod = 0.0014862653020742242 * 22.4752 * inf_ratio
print(f'   produit = 0,001486 x 22,49 x {inf_ratio:.2e} = {prod:.2e} < 1')
print(f'   audit (estimation) : ~3e-5 ; v17 : 0,0045')

print('=' * 70)
print('F3-bis. crochets P19(iii)c lambda=0.5 : non normalisé vs nu_x = 1')
rec5 = [r for r in prof['lambda_points'] if r['lam'] == 0.5][0]
mus_c = [c['mu'] for c in rec5['haute']['crochets_pli']]
rowsup = sorted([r for r in csv.DictReader(open(f'{RP.DIR_PROTO18}/fig_branches18.csv'))
                 if r['branche'] == 'haute' and float(r['lam']) == 0.5],
                key=lambda r: -float(r['mu']))
nn, uu = [], []
for r in rowsup[:5]:
    mu = float(r['mu'])
    s = P.solve2(float(r['x']), float(r['e']), mu, 0.5)
    if s is None:
        continue
    q = s['q']
    R = float(q['bcR']); Ce = float(q['HM_e']); Q_ = float(q['Q']); y_ = float(q['y'])
    x_ = float(s['x']); e_ = float(s['e']); c_R = float(q['c_R']); v_ = float(q['v'])
    Q_x = y_ + x_ * c_R; Q_e = x_ * v_
    nu_x, nu_e = Ce, 1.0 - R
    croch = (Q_x * nu_x + Q_e * nu_e) / Q_ - nu_e / (1 - e_)
    croch_u = (Q_x + Q_e * (nu_e / nu_x)) / Q_ - (nu_e / nu_x) / (1 - e_)
    nn.append(croch); uu.append(croch_u)
    print(f'   mu={mu:.6f} C_e={Ce:.4f} crochet_nn={croch:.3f} crochet_nux=1={croch_u:.3f} '
          f'nu_e/(1-e)_u={(nu_e/nu_x)/(1-e_):.4f}')
print(f'   plages : non normalisé [{min(nn):.2f} ; {max(nn):.2f}] ; nu_x=1 [{min(uu):.2f} ; {max(uu):.2f}]')

print('=' * 70)
print('F6. certification mpmath 40 digits des dérivées de H_M et H_E aux deux plis')
mp.dps = 40
alB, beB = mpf(C['alpha_B']), mpf(C['beta_B'])
alS, beS = mpf(C['alpha_S']), mpf(C['beta_S'])
GB, GS, T0 = mpf(C['Gamma_B']), mpf(C['Gamma_S']), mpf(C['T0'])
g0, Fm, km = mpf(C['g0_B']), mpf(C['F']), mpf(C['kappa'])
assert C['g0_S'] == C['g0_B'] and C['Gamma_S'] == C['Gamma_B'] and C['beta_S'] == C['beta_B']

def D(z, al, be):
    return 1 / (1 + mpexp(-(al - be * z)))

def gam(T):
    return g0 + GB * T / (T0 + T)

def HM(x, e, mu):
    T = e * mu / 2
    y = D((1 - 2 * e) * mu / 2 - gam(T) * x, alS, beS)
    return D(mu / 2 - gam(T) * y, alB, beB) - x

def HE(x, e, mu):
    a = (mu / 2) * (1 - mu / 2)
    return a / (1 + mpexp(-(mpf(ML.XI_A) + mpf(ML.XI_B) * (mu - Fm - km * e)))) - e

def rel(a, b):
    return float(abs(mpf(a) - mpf(b)) / (1 + abs(mpf(b))))

folds = [('bas', ctrl['B']['pli_bas']), ('haut', ctrl['B']['pli_haut'])]
worst = 0.0
for tag, f in folds:
    x0, e0, mu0 = mpf(f['x']), mpf(f['e']), mpf(f['mu'])
    q = ML.quantities_lisse(f['x'], f['e'], f['mu'], 0.0, C)
    checks = [
        ('H_M,x', float(mp.diff(lambda t: HM(t, e0, mu0), x0, 1)), float(q['HM_x'])),
        ('H_M,e', float(mp.diff(lambda t: HM(x0, t, mu0), e0, 1)), float(q['HM_e'])),
        ('H_M,mu', float(mp.diff(lambda t: HM(x0, e0, t), mu0, 1)), float(q['HM_mu'])),
        ('H_M,xx', float(mp.diff(lambda t: HM(t, e0, mu0), x0, 2)), float(q['HM_xx'])),
        ('H_M,xe', float(mp.diff(lambda t: mp.diff(lambda s: HM(s, t, mu0), x0, 1), e0, 1)), float(q['HM_xe'])),
        ('H_M,ee', float(mp.diff(lambda t: HM(x0, t, mu0), e0, 2)), float(q['HM_ee'])),
        ('H_E,e', float(mp.diff(lambda t: HE(x0, t, mu0), e0, 1)), float(q['HE_e'])),
        ('H_E,mu', float(mp.diff(lambda t: HE(x0, e0, t), mu0, 1)), float(q['HE_mu'])),
        ('H_E,ee', float(mp.diff(lambda t: HE(x0, t, mu0), e0, 2)), float(q['HE_ee'])),
        ('H_E,emu', float(mp.diff(lambda t: mp.diff(lambda s: HE(x0, s, t), e0, 1), mu0, 1)), float(q['HE_emu'])),
        ('H_E,mumu', float(mp.diff(lambda t: HE(x0, e0, t), mu0, 2)), float(q['HE_mumu'])),
    ]
    print(f'  --- pli {tag} ---')
    for name, mpm, npx in checks:
        rr = rel(mpm, npx)
        worst = max(worst, rr)
        print(f'    {name:9s} mpmath={mpm:+.15f} numpy={npx:+.15f} écart_rel={rr:.2e}')
print(f'  >>> écart relatif maximal sur les dérivées contrôlées : {worst:.2e}')
