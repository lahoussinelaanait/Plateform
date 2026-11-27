# -*- coding: utf-8 -*-
"""Vérification point par point de l'audit v18 — seul le vérifié sera corrigé."""
import sys, json, csv, math
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import repo_paths as RP
import numpy as np
import modele17_lisse as ML
import protocole18_lisse as P
from scipy.optimize import brentq

C = P.C; F_, K_, L_ = C['F'], C['kappa'], C['L']
ctrl = json.load(open(f'{RP.DIR_PROTO18}/controles18.json'))
prof = json.load(open(f'{RP.DIR_PROTO18}/profit18.json'))

print('=' * 70)
print('A. État exact au mu*_H = 0.852276 (audit 2.A)')
mu_star = prof['lambda_points'][0]['haute']['star']['mu_star']
print('   mu*_H archivé =', mu_star)
sol = P.psi_newton(0.740, mu_star)
pp = P.profit_point(mu_star, 0.0, sol)
print('   état exact : x=%.6f y=%.6f e=%.6f Q=%.6f Pi=%.6f' %
      (pp['x'], pp['y'], pp['e'], pp['Q'], pp['Pi']))
print('   eps_tot=%.4f eps_f=%.4f somme=%.10f' % (pp['epsQ'], pp['epsf'], pp['epsQ'] + pp['epsf']))
# comparaison avec la ligne publiée (évaluée à mu=0.852 sur la grille)
sol852 = P.psi_newton(0.740, 0.852)
pp852 = P.profit_point(0.852, 0.0, sol852)
print('   état à mu=0.852 (grille) : e=%.6f Q=%.6f Pi=%.6f  <-- ligne publiée' %
      (pp852['e'], pp852['Q'], pp852['Pi']))
print('   audit: e*(mu*) = 0.1850905 ; écart publié =', abs(0.185047 - pp['e']))

print('=' * 70)
print('B. sup Pi_B = valeur AU pli certifié (audit 2.B)')
for rec in prof['lambda_points']:
    lam = rec['lam']
    # replier : retrouver le pli bas à ce lambda depuis la continuation
    pl = min(ctrl['C']['pli_bas'], key=lambda t: abs(t['lam'] - lam))
    assert abs(pl['lam'] - lam) < 1e-12
    q = ML.quantities_lisse(pl['x'], pl['e'], pl['mu'], 0.0 if lam == 0 else lam, C)
    y = float(q['y']); Q = float(q['Q'])
    Pi_fold = pl['mu'] * (1 - pl['e']) * Q
    print(f'   lam={lam}: pli mu_c1={pl["mu"]:.9f} e={pl["e"]:.9f} Q={Q:.9f} -> '
          f'Pi_pli={Pi_fold:.9f}  (publié échantillonné: {rec["basse"]["sup"]["Pi_sup"]:.6f})')
print('   audit λ=0 : 0.1326320')

print('=' * 70)
print('C. inf A(e)C(e)/A(0)C(0) — normalisation par mu, deux branches, domaine complet')
R0_mu1 = 0.0014862653020742242  # bc_R(0) à mu=1
rows = [r for r in csv.DictReader(open(f'{RP.DIR_PROTO18}/fig_branches18.csv'))
        if r['branche'] in ('haute', 'basse') and float(r['lam']) == 0.0]
inf_ratio, at = 1e9, None
supB = 0.0
for r in rows:
    mu, e = float(r['mu']), float(r['e'])
    R = float(r['bcR'])
    if R <= 0 or e <= 1e-12:
        continue
    T = e * mu / 2
    LB = 0.1 + 0.6268258393719466 * T / (0.1 + T)
    AC = R / (LB * LB)
    # AC(0) au même mu : point fixe RT (sigma=1/2, e=0)
    x0, y0 = P.rt_reference_half(mu)
    q0m = ML.quantities_lisse(x0, 0.0, mu, 0.0, C)
    AC0 = float(q0m['bcR']) / 0.01
    ratio = AC / AC0
    Bf = (LB / 0.1) ** 2
    supB = max(supB, Bf)
    if ratio < inf_ratio:
        inf_ratio, at = ratio, (mu, e)
print(f'   inf ratio = {inf_ratio:.3e} atteint à mu={at[0]:.4f} e={at[1]:.2e}')
print(f'   sup B/B0 le long des équilibres = {supB:.2f} (borne analytique 22.49)')
prod = R0_mu1 * 22.4752 * inf_ratio
print(f'   produit diagnostique = 0.001486 x 22.49 x {inf_ratio:.2e} = {prod:.3e} < 1')

print('=' * 70)
print('D. trois slips arithmétiques (audit 4)')
e_lo = ctrl['B']['pli_bas']['e']; mu_lo = ctrl['B']['pli_bas']['mu']
print('   c_B pli bas : F+kappa*e = %.9f (publié 0.186042275, audit 0.186041486)' % (F_ + K_ * e_lo))
print('   Delta check : mu - cB = %.9f vs Delta publié 0.809697116' % (mu_lo - (F_ + K_ * e_lo)))
marges = []
for rec in prof['lambda_points']:
    pl = min(ctrl['C']['pli_bas'], key=lambda t: abs(t['lam'] - rec['lam']))
    marg = pl['mu'] - rec['haute']['star']['mu_star']
    marges.append(marg)
    print(f'   marge mu_c1 - mu*_H à lam={rec["lam"]} : {marg:.6f}')
print(f'   plage = [{min(marges):.4f} ; {max(marges):.4f}] (publié "0.143-0.147", audit [0.1356;0.1435])')
print('   facteur kappa*beta_xi = %.6f ; 16/(kappa*beta_xi) = %.4f (publié "24", audit 9.55)'
      % (K_ * ML.XI_B, 16 / (K_ * ML.XI_B)))

print('=' * 70)
print('E. mécanisme du spread beta_xi (audit 5)')
Delta_star = mu_star - F_ - K_ * pp['e']
ph = float(ML.phi_l(Delta_star))
print(f'   Delta* au mu*_H = {Delta_star:.6f} ; phi_lisse(Delta*) = {ph:.6f} ; ratio/linéaire = {ph/Delta_star:.4f}')
a_star = float(np.real(P.a_of(mu_star)))
e_lin = a_star * (mu_star - F_) / (1 + K_ * a_star)
print(f'   e* lisse = {pp["e"]:.6f} ; e* loi linéaire intérieure = {e_lin:.6f} ; ratio = {pp["e"]/e_lin:.4f}')

print('=' * 70)
print('F3. crochet P19(iii)c en normalisation unitaire (audit 6.3)')
rec5 = [r for r in prof['lambda_points'] if r['lam'] == 0.5][0]
for cch in rec5['haute']['crochets_pli'][:2]:
    mu_c = cch['mu']
    # résoudre l'équilibre au point le plus proche du pli sur la branche haute
print('   (valeurs recomputées ci-dessous via solve)')
pu_last = None
for cch in rec5['haute']['crochets_pli'][:3]:
    pass
# recompute crochet with unit normalization (nu_x = 1, i.e. divided by C_e)
p_up = min(ctrl['C']['pli_haut'], key=lambda t: abs(t['lam'] - 0.5))
s = None
for dx, de in ((0.02, 0.01), (0.01, 0.004)):
    s = P.solve2(p_up['x'] + dx, p_up['e'] + de, p_up['mu'] - 4e-3, 0.5)
    if s: break
q = s['q']
R = float(q['bcR']); Ce = float(q['HM_e']); Q_ = float(q['Q']); y_ = float(q['y'])
x_ = float(s['x']); e_ = float(s['e']); c_R = float(q['c_R']); v_ = float(q['v'])
Q_x = y_ + x_ * c_R; Q_e = x_ * v_
nu_x, nu_e = Ce, 1.0 - R
print('   C_e = %.4f ; crochet non normalisé = %.4f' % (
    Ce, (Q_x * nu_x + Q_e * nu_e) / Q_ - nu_e / (1 - e_)))
print('   crochet normalisé nu_x=1    = %.4f ; nu_e/(1-e) = %.4f' % (
    (Q_x + Q_e * nu_e / nu_x) / Q_ - (nu_e / nu_x) / (1 - e_), (nu_e / nu_x) / (1 - e_)))

print('=' * 70)
print('F4. q vs valeur propre stable à la selle lambda=0.5 (audit 6.4)')
d = json.load(open(f'{RP.DIR_BASINS}/bassins17.json'))
eq = d['equilibres']['regimes']['0.5']['eqs'][1]
J3, comp = ML.J3_dyn(eq['x'], eq['y'], eq['e'], 1.004663757728826, 0.5, C)
ev = np.linalg.eigvals(J3)
print('   q (entrée J3) = %.6f ; spectre propre = %s' %
      (comp['q'], ['%.6f' % v for v in sorted(ev, key=lambda z: -abs(z))]))
print('   audit : q = -0.0535, valeur propre stable = -0.0684')
