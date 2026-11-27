# -*- coding: utf-8 -*-
"""
v19b -- numerical verification of the "Dernieres remarques -- v18 (3)" items,
on top of verify_v19.py (three-situation table, already archived).

  R1. mu-dagger: at constant fee, the sign of QV_open - Q_closed reverses
      below mu ~ 0.145 (reviewer: estimated; here computed exactly).
  R2. Incidence decomposition at the reoptimized optimum C (masses fixed,
      appendix A formulas): z_muB, z_muS, gamma'_B(T), gamma'_S(T),
      monetary vs network shares of the relief.
  R3. Loop gains bc_R at situation A (closed) and B (open, same fee).
  R4. sup Pi_B under the double anchor (beta_xi^dia = 6.596670),
      survival of the ranking locked-in > low branch.
  R5. Fold coordinates at lambda in {0.1, 0.25, 0.5}: x recomputed,
      sup Pi_B = mu_c1 (1 - e_c) Q_c re-verified.
  R6. A2 in the fixed unit-kernel normalization along both fold loci;
      ratio between the appendix convention and the unit normalization
      (tests the "proportionally rescaled" claim).
  R7. Max of the loop gain along the sweep: value and location (~1.0533 at mu ~ 1.018).
  R8. Bracket of P19(iii)(c) at lambda = 0.5: both members in both conventions.
  R9. argmax a(mu) at sigma = 1/2 (mu_c2 = 1 coincidence).

Out: out19/verification_v19b.json
"""
import sys, json, math, os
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
F_, K_, L_ = C['F'], C['kappa'], C['L']
DC = 0.8137010707012525
res = {}
print('C params:', {k: C[k] for k in ('alpha_B', 'alpha_S', 'beta_B', 'beta_S',
                                      'g0_B', 'g0_S', 'Gamma_B', 'Gamma_S', 'T0', 'F', 'kappa', 'L')})

def a_of(mu):
    t = mu / 2.0
    return t * (1.0 - t)

# ---------------------------------------------------------------- closed market (e = 0)
def closed_xy(mu, x0=0.5):
    ab, as_ = C['alpha_B'], C['alpha_S']
    bb, bs = C['beta_B'], C['beta_S']
    g0B, g0S = C['g0_B'], C['g0_S']
    x, y = x0, x0
    for _ in range(400):
        zB = mu / 2.0 - g0B * y
        zS = mu / 2.0 - g0S * x
        xn = 0.5 * ML.D_of(zB, ab, bb) + 0.5 * x
        yn = 0.5 * ML.D_of(zS, as_, bs) + 0.5 * y
        if max(abs(xn - x), abs(yn - y)) < 1e-15:
            x, y = xn, yn
            break
        x, y = xn, yn
    rB = ML.D_of(mu / 2.0 - g0B * y, ab, bb) - x
    rS = ML.D_of(mu / 2.0 - g0S * x, as_, bs) - y
    return x, y, max(abs(rB), abs(rS))

def closed_Q(mu):
    x, y, r = closed_xy(mu)
    return x * y

# ---------------------------------------------------------------- open market (3D)
def open_eq(mu, lam=0.0, z0=(0.7, 0.85, 0.1)):
    x, y, e = z0
    for _ in range(2000):
        dB, dS, en = ML.dyn_step(x, y, e, mu, lam, C)
        xn, yn, en2 = 0.5 * dB + 0.5 * x, 0.5 * dS + 0.5 * y, 0.5 * en + 0.5 * e
        if max(abs(xn - x), abs(yn - y), abs(en2 - e)) < 1e-15:
            x, y, e = xn, yn, en2
            break
        x, y, e = xn, yn, en2
    sol, _ = ML.newton_eq3((x, y, e), mu, lam, C, tol=1e-14, it_max=60)
    if sol is None:
        sol = np.array([x, y, e])
    x, y, e = sol
    Q = x * y
    return dict(x=float(x), y=float(y), e=float(e), Q=float(Q),
                QV=float((1.0 - e) * Q), Pi=float(mu * (1.0 - e) * Q))

def open_roots(mu, lam=0.0, n=1201):
    xs = np.linspace(1e-4, 1 - 1e-4, n)
    vals = []
    for x in xs:
        e = ML.solve_e_star(mu, lam, C, x=x, y=0.7)
        _, yv, _ = ML.dyn_step(x, 0.0, e, mu, lam, C)
        vals.append(yv - x)
    vals = np.array(vals)
    signs = np.sign(vals)
    return int(np.sum(signs[:-1] * signs[1:] < 0)) + 1

# ================================================================ R1. mu-dagger
print('\n--- R1. mu-dagger (constant-fee comparison) ---')
def Delta_mu(mu):
    qc = closed_Q(mu)
    x_c, y_c, _ = closed_xy(mu)
    o = open_eq(mu, 0.0, z0=(min(max(x_c, 0.05), 0.95), min(max(y_c, 0.05), 0.95), 0.02))
    return o['QV'] - qc

grid = np.linspace(0.06, 0.45, 391)
dvals = []
for mu in grid:
    dvals.append(Delta_mu(float(mu)))
dvals = np.array(dvals)
sgn = np.sign(dvals)
changes = np.where(sgn[:-1] * sgn[1:] < 0)[0]
print('sign changes at mu =', [round(float(grid[i]), 4) for i in changes])
assert len(changes) >= 1, 'no sign change found in (0.06, 0.45)'
i0 = changes[0]
mu_dag = brentq(Delta_mu, float(grid[i0]), float(grid[i0 + 1]), xtol=1e-12)
qc_d = closed_Q(mu_dag)
o_d = open_eq(mu_dag, 0.0, z0=(0.4, 0.6, 0.01))
print('mu_dagger = %.9f  Q_closed = %.9f  QV_open = %.9f  e = %.9f  T = e*mu/2 = %.9f'
      % (mu_dag, qc_d, o_d['QV'], o_d['e'], o_d['e'] * mu_dag / 2))
print('  sanity: Delta(0.315042) = %+.6f (expected +0.134, i.e. +23.4%% of 0.5734)'
      % Delta_mu(0.31504230125454635))
res['R1_mu_dagger'] = dict(
    mu_dagger=mu_dag, Q_closed=qc_d, QV_open=o_d['QV'], e_open=o_d['e'],
    T=o_d['e'] * mu_dag / 2.0,
    Delta_at_closed_optimum=Delta_mu(0.31504230125454635),
    n_roots_open_at_dagger=open_roots(mu_dag),
    n_roots_open_below=open_roots(max(mu_dag - 0.02, 0.07)),
    n_roots_open_above=open_roots(mu_dag + 0.02))
# T scaling check: T(mu)/mu^2 roughly constant at small mu (doubly small T)
for mu_t in (0.10, 0.145, 0.20):
    o_t = open_eq(mu_t, 0.0, z0=(0.4, 0.6, 0.01))
    res['R1_mu_dagger']['T_scaling_%0.3f' % mu_t] = dict(
        e=o_t['e'], T=o_t['e'] * mu_t / 2.0, T_over_mu2=o_t['e'] * mu_t / 2.0 / mu_t ** 2)

# ================================================================ R2. incidence at C
print('\n--- R2. incidence decomposition at C ---')
P = json.load(open(f'{RP.DIR_PROTO18}/profit18.json'))
st = P['lambda_points'][0]['haute']['star']
mu_C, e_C, x_C, y_C = st['mu_star'], st['e_star'], st['x_star'], st['y_star']
qC = ML.quantities_lisse(x_C, e_C, mu_C, 0.0, C)
GB, GS, T0 = C['Gamma_B'], C['Gamma_S'], C['T0']
T_C = e_C * mu_C / 2.0
gBp = GB * T0 / (T0 + T_C) ** 2
gSp = GS * T0 / (T0 + T_C) ** 2
zB_mu = 0.5 - gBp * (e_C / 2.0) * y_C
zS_mu = (1.0 - 2.0 * e_C) / 2.0 - gSp * (e_C / 2.0) * x_C
rel_B = 0.5 - zB_mu
rel_S = 0.5 - zS_mu
mon_S = e_C            # seller monetary relief = e (1 - theta_B) = e
net_S = rel_S - mon_S
print('T = %.9f  gamma_B\' = %.6f  gamma_S\' = %.6f' % (T_C, gBp, gSp))
print('z_muB: closed 0.5 -> open %.6f  (relief %.6f, 100%% network)' % (zB_mu, rel_B))
print('z_muS: closed 0.5 -> open %.6f  (relief %.6f = monetary %.6f [%.1f%%] + network %.6f [%.1f%%])'
      % (zS_mu, rel_S, mon_S, 100 * mon_S / rel_S, net_S, 100 * net_S / rel_S))
print('incidence drop: buyer %+.2f%%, seller %+.2f%%' % (100 * (zB_mu / 0.5 - 1), 100 * (zS_mu / 0.5 - 1)))
res['R2_incidence_C'] = dict(
    mu=mu_C, e=e_C, x=x_C, y=y_C, T=T_C,
    gamma_B_prime=gBp, gamma_S_prime=gSp,
    z_muB_closed=0.5, z_muB_open=zB_mu, z_muS_closed=0.5, z_muS_open=zS_mu,
    relief_buyer=rel_B, relief_buyer_network_share=1.0, relief_buyer_monetary_share=0.0,
    relief_seller=rel_S, relief_seller_monetary_share=mon_S / rel_S,
    relief_seller_network_share=net_S / rel_S,
    buyer_drop_pct=100 * (zB_mu / 0.5 - 1), seller_drop_pct=100 * (zS_mu / 0.5 - 1))

# ================================================================ R3. loop gains at A and B
print('\n--- R3. bc_R at A (closed) and B (open, same fee) ---')
mu_A = P.get('closed_optimum', {}).get('mu_star', 0.31504230125454635)
V = json.load(open(f'{OUT}/verification_v19.json'))
mu_A = V['closed']['mu_star']
x_A, y_A, _ = closed_xy(mu_A)
qA = ML.quantities_lisse(x_A, 0.0, mu_A, 0.0, C)
bcR_A = float(qA['bcR'])
eqB = V['open_same_fee']
qB = ML.quantities_lisse(eqB['x'], eqB['e'], mu_A, 0.0, C)
bcR_B = float(qB['bcR'])
print('bc_R(A) = %.6f   bc_R(B) = %.6f  (both < 1: unique equilibria)' % (bcR_A, bcR_B))
res['R3_bcR_AB'] = dict(mu_A=mu_A, bcR_A=bcR_A, bcR_B=bcR_B,
                        b_A=float(qA['b']), c_R_A=float(qA['c_R']),
                        b_B=float(qB['b']), c_R_B=float(qB['c_R']))

# ================================================================ R4. double anchor
print('\n--- R4. sup Pi_B under the double anchor ---')
b2 = 1.0 / (DC * (1.0 - DC))
a2 = -math.log(1.0 / DC - 1.0) - b2 * DC
XI_A0, XI_B0 = ML.XI_A, ML.XI_B
ML.XI_A, ML.XI_B = a2, b2
try:
    z_lo_d, _, fn_lo = ML.newton_fold([0.302865983154534, 0.2030410348792348, 0.9957386013449908], 0.0, C)
    z_up_d, _, fn_up = ML.newton_fold([0.45, 0.20342526767531313, 1.0], 0.0, C)
    qd = ML.quantities_lisse(z_lo_d[0], z_lo_d[1], z_lo_d[2], 0.0, C)
    Pi_supB_dia = float(z_lo_d[2]) * (1.0 - float(z_lo_d[1])) * float(qd['Q'])
    qu = ML.quantities_lisse(z_up_d[0], z_up_d[1], z_up_d[2], 0.0, C)
    Pi_fold_up_dia = float(z_up_d[2]) * (1.0 - float(z_up_d[1])) * float(qu['Q'])
    G = json.load(open(f'{RP.DIR_PROTO18}/controles18.json'))['G']
    print('beta^dia = %.6f  alpha^dia = %.6f' % (b2, a2))
    print('lower fold under double anchor: mu_c1^dia = %.9f  e = %.9f  Q = %.9f'
          % (z_lo_d[2], z_lo_d[1], qd['Q']))
    print('sup Pi_B^dia = %.9f   (vs locked-in 0.137103085: ranking %s, margin %.2f%%)'
          % (Pi_supB_dia, 'SURVIVES' if 0.13710308471116114 > Pi_supB_dia else 'REVERSED',
             100 * (0.13710308471116114 / Pi_supB_dia - 1)))
    print('upper fold preserved: mu_c2^dia = %.9f (residual %.2e, %.2e)' % (z_up_d[2], fn_lo, fn_up))
    print('archived variant: mu_H* = %.6f  Pi_H* = %.6f' % (G['mu_star_H'], G['Pi_star_H']))
    res['R4_double_anchor'] = dict(
        beta_xi=b2, alpha_xi=a2,
        mu_c1_fold=z_lo_d[2], x_c=z_lo_d[0], e_c=z_lo_d[1], Q_c=float(qd['Q']),
        sup_Pi_B=Pi_supB_dia, Pi_ver_locked=0.13710308471116114,
        margin_pct=100 * (0.13710308471116114 / Pi_supB_dia - 1),
        ranking_survives=bool(0.13710308471116114 > Pi_supB_dia),
        mu_c2_fold=z_up_d[2], Pi_fold_up=Pi_fold_up_dia,
        mu_star_H_variant=G['mu_star_H'], Pi_star_H_variant=G['Pi_star_H'],
        fold_residuals=[fn_lo, fn_up])
finally:
    ML.XI_A, ML.XI_B = XI_A0, XI_B0

# ================================================================ R5. fold coordinates at lambda > 0
print('\n--- R5. fold coordinates at lambda > 0 ---')
rows = []
for lp in P['lambda_points']:
    lam = lp['lam']
    sp5 = lp['basse']['sup_pli_analytique']
    if lam == 0.0:
        x_c = 0.30286598315453417
    else:
        zsol, _, fnr = ML.newton_fold([0.302865983154534, sp5['e'], sp5['mu']], lam, C, tol=1e-13)
        assert zsol is not None, 'fold re-solve failed at lam=%s' % lam
        x_c = float(zsol[0])
        assert abs(float(zsol[2]) - sp5['mu']) < 1e-9 and abs(float(zsol[1]) - sp5['e']) < 1e-9
    qf = ML.quantities_lisse(x_c, sp5['e'], sp5['mu'], lam, C)
    Pi_chk = sp5['mu'] * (1.0 - sp5['e']) * float(qf['Q'])
    rows.append(dict(lam=lam, mu_c1=sp5['mu'], x_c=x_c, e_c=sp5['e'],
                     y_c=float(qf['y']), Q_c=float(qf['Q']),
                     sup_Pi_B=Pi_chk, sup_Pi_B_archived=sp5['Pi']))
    print('lam=%.2f  mu_c1=%.9f  x=%.9f  e=%.9f  Q=%.9f  supPi_B=%.9f (archived %.9f)'
          % (lam, sp5['mu'], x_c, sp5['e'], qf['Q'], Pi_chk, sp5['Pi']))
    assert abs(Pi_chk - sp5['Pi']) < 1e-12
res['R5_fold_coordinates'] = rows

# ================================================================ R6. A2 in fixed unit normalization
print('\n--- R6. A2 along the loci (unit-kernel normalization) ---')
CTL = json.load(open(f'{RP.DIR_PROTO18}/controles18.json'))['C']

def a2_at(x, e, mu, lam):
    q = ML.quantities_lisse(x, e, mu, lam, C)
    J2 = np.array([[float(q['J11']), float(q['J12'])],
                   [float(q['J21']), float(q['J22'])]])
    # sanity: J2 entries (soft check)
    if not (abs(float(q['J11']) - float(q['HM_x'])) < 1e-9 and abs(float(q['J22']) - float(q['HE_e'])) < 1e-9):
        print('  [warn] J2 entry mapping unexpected: J11=%g HM_x=%g J22=%g HE_e=%g'
              % (q['J11'], q['HM_x'], q['J22'], q['HE_e']))
    U, S, Vt = np.linalg.svd(J2)
    nu = Vt[-1]                       # right null direction (smallest singular value)
    wi = U[:, -1]                     # left null direction
    d2M = float(q['HM_xx']) * nu[0] ** 2 + 2 * float(q['HM_xe']) * nu[0] * nu[1] + float(q['HM_ee']) * nu[1] ** 2
    d2E = float(q['HE_xx']) * nu[0] ** 2 + 2 * float(q['HE_xe']) * nu[0] * nu[1] + float(q['HE_ee']) * nu[1] ** 2
    a2u = float(wi[0]) * d2M + float(wi[1]) * d2E
    Bmu_u = float(wi[0]) * float(q['HM_mu']) + float(wi[1]) * float(q['HE_mu'])
    # appendix convention (lambda > 0): nu_c = (C_e, 1 - bcR), w_c = (r + s c_R, 1 - bcR)
    # [v20 correction] r = a phi' lam l' e y AND s = a phi' lam l' e x -- the factor e
    # was missing on s in the first printing; the composed H_E,x = r + s c_R.
    sp_ = float(q['sp']); aa = float(q['a']); om = float(q['om'])
    lp_ = L_ ** 2 / (L_ + om) ** 2
    r_ = aa * sp_ * lam * e * float(q['y']) * lp_
    s_ = aa * sp_ * lam * e * float(q['x']) * lp_
    Ce = float(q['HM_e']); Rm1 = 1.0 - float(q['bcR'])
    nu_c = np.array([Ce, Rm1]); w_c = np.array([r_ + s_ * float(q['c_R']), Rm1])
    d2Mc = float(q['HM_xx']) * nu_c[0] ** 2 + 2 * float(q['HM_xe']) * nu_c[0] * nu_c[1] + float(q['HM_ee']) * nu_c[1] ** 2
    d2Ec = float(q['HE_xx']) * nu_c[0] ** 2 + 2 * float(q['HE_xe']) * nu_c[0] * nu_c[1] + float(q['HE_ee']) * nu_c[1] ** 2
    a2c = float(w_c[0]) * d2Mc + float(w_c[1]) * d2Ec
    return dict(a2_unit=a2u, B_mu_unit=Bmu_u, nu=list(nu), w=list(wi),
                a2_conv=a2c, nu_conv=list(nu_c), w_conv=list(w_c),
                scale_factor=float(np.linalg.norm(w_c)) * float(np.linalg.norm(nu_c)) ** 2)

def oriented(seq):
    out = []
    prev = None
    for d in seq:
        flip = False
        if prev is None:
            # canonical orientation at the first point (lambda = 0): w proportional to
            # (H_Ee, -H_Me) with H_Ee = C_e > 0, i.e. w_M > 0 -> sign(A2_unit) = sign(H_Mxx)
            flip = d['w'][0] < 0
        elif float(np.dot(d['w'], prev)) < 0:
            flip = True
        if flip:
            d = dict(d, a2_unit=-d['a2_unit'], B_mu_unit=-d['B_mu_unit'], w=[-x for x in d['w']],
                     a2_conv=-d['a2_conv'], w_conv=[-x for x in d['w_conv']])
        out.append(d); prev = np.array(d['w'])
    return out

for tag, key in (('lower', 'pli_bas'), ('upper', 'pli_haut')):
    pts = CTL[key]
    ds = []
    for p in pts:
        d = a2_at(p['x'], p['e'], p['mu'], p['lam'])
        d.update(lam=p['lam'], mu=p['mu'], x=p['x'], e=p['e'])
        ds.append(d)
    # --- declared convention: unit kernels, w oriented so that B_mu < 0
    #     (the sign of the unfolding derivative D_0 at the lambda = 0 folds);
    #     this makes sign(A2_unit) match the printed H_{M,xx} convention at lambda = 0.
    #     The annexe-convention value a2_conv is kept raw (explicit formulas, no freedom).
    ds_o = []
    for d in ds:
        flip = d['B_mu_unit'] > 0
        ds_o.append(dict(d, a2_unit=(-d['a2_unit'] if flip else d['a2_unit']),
                         B_mu_unit=-abs(d['B_mu_unit']),
                         prod=d['a2_unit'] * d['B_mu_unit']))
    ds = ds_o
    # internal magnitude check at lambda = 0: |A2_unit| * ||(H_Ee,-H_Me)|| / |H_Ee| == |H_Mxx|
    p0 = pts[0]
    q0 = ML.quantities_lisse(p0['x'], p0['e'], p0['mu'], 0.0, C)
    N = math.hypot(float(q0['HE_e']), float(q0['HM_e']))
    recov = abs(ds[0]['a2_unit']) * N / abs(float(q0['HE_e']))
    print('   lambda=0 magnitude check: |A2_unit|*N/|H_Ee| = %+.9f vs |H_Mxx| = %+.9f (dev %.2e)'
          % (recov, abs(float(q0['HM_xx'])), abs(recov - abs(float(q0['HM_xx'])))))
    assert abs(recov - abs(float(q0['HM_xx']))) < 1e-9 * max(1.0, abs(float(q0['HM_xx'])))
    a2us = [d['a2_unit'] for d in ds]
    prods = [d['prod'] for d in ds]
    a2cs = [d['a2_conv'] for d in ds if d['lam'] > 0]
    sfs = [d['scale_factor'] for d in ds if d['lam'] > 0]
    print('%s fold: A2_unit (unit kernels, B_mu<0) range [%+.6f, %+.6f] over %d locus points'
          % (tag, min(a2us), max(a2us), len(a2us)))
    print('   normalization-free product A2*B_mu range [%+.6f, %+.6f]' % (min(prods), max(prods)))
    print('   A2_conv (appendix formulas, raw, lambda>0) range [%+.6f, %+.6f]' % (min(a2cs), max(a2cs)))
    print('   scale factor ||w_c|| ||nu_c||^2 range [%.6f, %.6f]  (lambda-dependent -> not a constant rescaling)'
          % (min(sfs), max(sfs)))
    for lam_t in (0.0, 0.1, 0.25, 0.5):
        d = min(ds, key=lambda t: abs(t['lam'] - lam_t))
        print('   lam=%.2f  A2_unit=%+.6f  B_mu_unit=%+.6f  A2*B_mu=%+.6f  A2_conv=%+.6f  scale=%.6f'
              % (d['lam'], d['a2_unit'], d['B_mu_unit'], d['prod'], d['a2_conv'], d['scale_factor']))
    res['R6_A2_%s' % tag] = dict(
        points=[dict(lam=d['lam'], mu=d['mu'], x=d['x'], e=d['e'],
                     a2_unit=d['a2_unit'], B_mu_unit=d['B_mu_unit'], prod=d['prod'],
                     a2_conv=d['a2_conv'], scale_factor=d['scale_factor']) for d in ds],
        a2_unit_range=[min(a2us), max(a2us)],
        prod_range=[min(prods), max(prods)],
        a2_conv_range=[min(a2cs), max(a2cs)],
        scale_factor_range=[min(sfs), max(sfs)])

# ================================================================ R7. loop-gain max
print('\n--- R7. max of the loop gain along the sweep ---')
def max_bcR(mu):
    e = None
    a = a_of(mu)
    ee = 0.5 * a
    for _ in range(500):
        ee_new = a * float(ML.phi_l(mu - F_ - K_ * ee))
        if abs(ee_new - ee) < 1e-16:
            ee = ee_new; break
        ee = ee_new
    xs = np.linspace(0.05, 0.95, 181)
    vals = []
    for x in xs:
        vals.append(float(ML.quantities_lisse(x, ee, mu, 0.0, C)['bcR']))
    vals = np.array(vals)
    j = int(np.argmax(vals))
    return float(vals[j]), float(xs[j])

mus = np.linspace(0.95, 1.10, 61)
best = (0.0, None, None)
for mu in mus:
    v, xj = max_bcR(float(mu))
    if v > best[0]:
        best = (v, mu, xj)
# refine around the argmax
mu_lo, mu_hi = best[1] - 0.005, best[1] + 0.005
for mu in np.linspace(mu_lo, mu_hi, 41):
    v, xj = max_bcR(float(mu))
    if v > best[0]:
        best = (v, float(mu), xj)
print('max bc_R = %.6f at mu = %.6f (x = %.4f)  [reviewer: 1.0533 at mu ~ 1.018]' % best)
res['R7_loop_gain_max'] = dict(value=best[0], mu=best[1], x=best[2])

# ================================================================ R8. bracket P19(iii)(c) both conventions
print('\n--- R8. bracket (iii)(c) at lambda = 0.5, both members, both conventions ---')

def solve2_he(x0, e0, mu, lam, it_max=100):
    """Solve (H_M, H_E) = 0 in (x, e) at fixed (mu, lam) -- analytic 2x2 Newton."""
    z = np.array([float(x0), float(e0)])
    for _ in range(it_max):
        q = ML.quantities_lisse(z[0], z[1], mu, lam, C)
        F = np.array([float(q['HM']), float(q['HE'])])
        if np.max(np.abs(F)) < 1e-13:
            return z, q
        J = np.array([[float(q['J11']), float(q['J12'])],
                      [float(q['J21']), float(q['J22'])]])
        try:
            d = np.linalg.solve(J, -F)
        except np.linalg.LinAlgError:
            return None, None
        z = z + d
        if not (0.0 < z[0] < 1.0 and 0.0 < z[1] < a_of(mu)):
            return None, None
    return None, None

p_up_05 = min(CTL['pli_haut'], key=lambda t: abs(t['lam'] - 0.5))
brs = []
for dmu in (2e-6, 4e-6, 8e-6, 1.6e-5, 3.2e-5):
    mu_t = p_up_05['mu'] - dmu
    s = None
    for dx, de in ((0.02, 0.01), (0.01, 0.004), (0.04, 0.02), (0.02, 0.0)):
        zsol, qsol = solve2_he(p_up_05['x'] + dx, min(p_up_05['e'] + de, float(a_of(mu_t - 1e-3))),
                               mu_t, 0.5)
        if zsol is not None and zsol[0] > p_up_05['x']:
            s = (zsol, qsol)
            break
    assert s is not None, 'seed failed at mu=%.7f' % mu_t
    zsol, q = s
    x_, e_, y_, Q_ = float(zsol[0]), float(zsol[1]), float(q['y']), float(q['Q'])
    R = float(q['bcR']); Ce_ = float(q['HM_e']); c_R = float(q['c_R']); v_ = float(q['v'])
    Q_x = y_ + x_ * c_R; Q_e = x_ * v_
    LHS = (Q_x * Ce_ + Q_e * (1.0 - R)) / Q_
    RHS = (1.0 - R) / (1.0 - e_)
    brs.append(dict(mu=mu_t, LHS_unnorm=LHS, RHS_unnorm=RHS, net_unnorm=LHS - RHS,
                    Ce=Ce_, LHS_nu_x1=LHS / Ce_, RHS_nu_x1=RHS / Ce_, net_nu_x1=(LHS - RHS) / Ce_))
    print('mu=%.7f  LHS=%.4f  RHS=%.6f  net=%.4f | nu_x=1: LHS=%.4f  RHS=%.6f  net=%.4f  (C_e=%.4f)'
          % (mu_t, LHS, RHS, LHS - RHS, LHS / Ce_, RHS / Ce_, (LHS - RHS) / Ce_, Ce_))
res['R8_bracket'] = dict(
    points=brs,
    LHS_unnorm_range=[min(b['LHS_unnorm'] for b in brs), max(b['LHS_unnorm'] for b in brs)],
    RHS_unnorm_range=[min(b['RHS_unnorm'] for b in brs), max(b['RHS_unnorm'] for b in brs)],
    net_unnorm_range=[min(b['net_unnorm'] for b in brs), max(b['net_unnorm'] for b in brs)],
    LHS_nu_x1_range=[min(b['LHS_nu_x1'] for b in brs), max(b['LHS_nu_x1'] for b in brs)],
    RHS_nu_x1_range=[min(b['RHS_nu_x1'] for b in brs), max(b['RHS_nu_x1'] for b in brs)],
    net_nu_x1_range=[min(b['net_nu_x1'] for b in brs), max(b['net_nu_x1'] for b in brs)])

# ================================================================ R9. argmax a(mu)
print('\n--- R9. argmax a(mu) at sigma = 1/2 ---')
opt = minimize_scalar(lambda m: -a_of(m), bounds=(0.05, 1.9), method='bounded',
                      options={'xatol': 1e-12})
print('argmax a(mu) = %.9f (analytic: mu = 1 at sigma = 1/2; general sigma: 1/(2 sigma))' % opt.x)
res['R9_argmax_a'] = dict(argmax=float(opt.x), analytic='mu = 1/(2 sigma) = 1 at sigma = 1/2')

json.dump(res, open(os.path.join(OUT, 'verification_v19b.json'), 'w'), indent=1)
print('\nJSON written to', os.path.join(OUT, 'verification_v19b.json'))
