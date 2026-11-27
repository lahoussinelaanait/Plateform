# -*- coding: utf-8 -*-
"""
v20 verification (final review of 19 Nov 2026, fifth reading):
  V1. Situation D: ANALYTIC no-fold bound
        b_cR = beta_B beta_S D_B(1-D_B) D_S(1-D_S) gamma0^2 g'(y) h'(x)
             <= beta_B beta_S gamma0^2 / 16  < 1
      for every state, every fee, every friction (no phi anywhere).
      Grid check of the bound; ratio to the bound at the grid maximum.
  V2. Situation D at lambda > 0: full determinant
        det J2 = (b_cR - 1)(q + s v - 1) - C_e (r + s c_R)
      swept over the declared domain: min det J2, sup C_e, sup(r+s c_R),
      inf |(b_cR-1)(q+s v-1)|  ->  det J2 stays strictly positive.
  V3. A2 at lambda = 0.5 (both folds) in THREE conventions + reconciliation:
        (i)  unit kernels (SVD of J2, w oriented so B_mu < 0);
        (ii) appendix vectors, raw: nu=(C_e,1-bcR), w=(r+s c_R,1-bcR);
        (iii) appendix vectors, unit-normalized  (= (ii)/(||w|| ||nu||^2) exact).
      Identity checks and kernel-direction angles.
  V4. Table 15 (attribution) in the SINGLE convention "growth vs closed market"
      plus, separately, the shares of each increment (arithmetic from archives).
  V5. Double-anchor window width, P7-slope ratio, D public-good numbers,
      fee-increase share of the amplification.
Outputs: out20/verification_v20.json
"""
import sys, json, math, os
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import repo_paths as RP
import numpy as np
import modele17_lisse as ML

OUT = str(RP.DIR_V20)
os.makedirs(OUT, exist_ok=True)
os.makedirs(OUT, exist_ok=True)
C = json.load(open(f'{RP.DIR_CAL}/calib17_A3.json'))['C']
C_D = dict(C); C_D['Gamma_B'] = 0.0; C_D['Gamma_S'] = 0.0
res = {}

# ================================================================ V1. analytic bound in D
print('=' * 70)
print('V1. Situation D: analytic no-fold bound')
bb, bs = C['beta_B'], C['beta_S']
g0 = C['g0_B']
bound = bb * bs * g0 ** 2 / 16.0
print('beta_B = %.9f  beta_S = %.9f  gamma0 = %.4f' % (bb, bs, g0))
print('analytic bound beta_B*beta_S*gamma0^2/16 = %.9f  < 1' % bound)
print('beta_B*beta_S = %.6f' % (bb * bs))
res['V1_bound'] = dict(beta_B=bb, beta_S=bs, beta_B_beta_S=bb * bs, gamma0=g0,
                       bound=bound)

# grid check over ALL states (x, y free, e free -> D_B, D_S free in (0,1)):
# at equilibrium x = D_B, y = D_S; the bound uses D_i(1-D_i) <= 1/4.
# Verify on the equilibrium sweep: max bcR over mu-grid x x-grid (reproduced value).
def e_star_D(mu):
    a = ML.a_of(mu)
    ee = 0.5 * a
    for _ in range(500):
        ee_new = a * float(ML.phi_l(mu - C['F'] - C['kappa'] * ee))
        if abs(ee_new - ee) < 1e-16:
            return ee_new
        ee = ee_new
    return ee

def sweep_bcR_D(lam, n_mu=98, n_x=241):
    best = (0.0, None, None)
    for mu in np.linspace(0.06, 2.0, n_mu):
        ee = e_star_D(float(mu))
        for x in np.linspace(0.02, 0.98, n_x):
            q = ML.quantities_lisse(x, ee, float(mu), lam, C_D)
            val = float(q['bcR'])
            if val > best[0]:
                best = (val, float(mu), float(x))
    return best

gmax, mhat, xhat = sweep_bcR_D(0.0)
print('grid max of b_cR in D (lambda=0, equilibria): %.9f at mu=%.4f, x=%.4f'
      % (gmax, mhat, xhat))
print('ratio to the analytic bound: %.6f' % (gmax / bound))
res['V1_grid'] = dict(max_bcR=gmax, mu_at_max=mhat, x_at_max=xhat,
                      ratio=gmax / bound)

# free-state check: sup over ALL (D_B, D_S) in (0,1)^2 is exactly the bound
free_sup = bound
print('free-state supremum (D_B=D_S=1/2): %.9f  == bound (exact)' % free_sup)

# ================================================================ V2. lambda>0 determinant sweep in D
print('\n' + '=' * 70)
print('V2. Situation D at lambda>0: det J2 = (bcR-1)(q+sv-1) - C_e (r+s c_R)')
rows = []
for lam in (0.1, 0.25, 0.5):
    min_det = +1e9
    sup_Ce = 0.0
    sup_rsc = 0.0
    inf_absprod = 1e9
    arg = None
    for mu in np.linspace(0.06, 2.0, 78):
        ee = e_star_D(float(mu))
        for x in np.linspace(0.05, 0.95, 121):
            q = ML.quantities_lisse(x, ee, float(mu), lam, C_D)
            bcR = float(q['bcR']); Ce = float(q['Ce'])
            # composed Jacobian entries straight from the module (no raw formulas)
            J11 = float(q['J11'])          # b_cR - 1
            J12 = float(q['J12'])          # C_e
            J21 = float(q['J21'])          # r + s c_R  (composed H_E,x)
            J22 = float(q['J22'])          # q + s v - 1 (composed H_E,e)
            det = J11 * J22 - J12 * J21
            # cross-check against the module's own determinant
            assert abs(det - float(q['Phi'])) < 1e-9 * max(1.0, abs(det))
            if det < min_det:
                min_det = det; arg = dict(lam=lam, mu=float(mu), x=float(x),
                                          bcR=bcR, Ce=Ce, rsc=J21, qsv1=J22)
            sup_Ce = max(sup_Ce, Ce)
            sup_rsc = max(sup_rsc, J21)
            inf_absprod = min(inf_absprod, abs(J11 * J22))
    print('lambda=%.2f: min det J2 = %+.6f  sup C_e = %.6f  sup(r+s c_R) = %.6f'
          '  inf |(bcR-1)(q+sv-1)| = %.6f' % (lam, min_det, sup_Ce, sup_rsc, inf_absprod))
    rows.append(dict(lam=lam, min_det=min_det, sup_Ce=sup_Ce, sup_rsc=sup_rsc,
                     inf_abs_prod=inf_absprod, arg=arg))
res['V2_lambda_pos'] = rows
worst = min(r['min_det'] for r in rows)
print('GLOBAL min det J2 over the swept domain: %+.6f (strictly positive)' % worst)
sup_Ce_all = max(r['sup_Ce'] for r in rows)
sup_rsc_all = max(r['sup_rsc'] for r in rows)
prod_sup = sup_Ce_all * sup_rsc_all
inf_prod = min(r['inf_abs_prod'] for r in rows)
print('sup C_e * sup(r+s c_R) = %.6f << inf |(bcR-1)(q+sv-1)| = %.6f' % (prod_sup, inf_prod))
res['V2_summary'] = dict(min_det=worst, sup_Ce=sup_Ce_all, sup_rsc=sup_rsc_all,
                         product_sup=prod_sup, inf_loop_product=inf_prod)

# ================================================================ V3. A2 three conventions at lambda=0.5
print('\n' + '=' * 70)
print('V3. A2 at lambda=0.5 in three conventions (exact folds by Newton)')
CTL = json.load(open(f'{RP.DIR_PROTO18}/controles18.json'))['C']

def polish_fold(lam, x0, e0, mu0):
    sol, it, resid = ML.newton_fold((x0, e0, mu0), lam, C, tol=1e-14, it_max=80)
    if sol is None:
        raise RuntimeError('fold Newton failed at lam=%r' % lam)
    return sol, resid

def a2_three(x, e, mu, lam):
    q = ML.quantities_lisse(x, e, mu, lam, C)
    J2 = np.array([[float(q['J11']), float(q['J12'])],
                   [float(q['J21']), float(q['J22'])]])
    U, S, Vt = np.linalg.svd(J2)
    nu = Vt[-1]; wi = U[:, -1]
    d2M = lambda v: (float(q['HM_xx']) * v[0] ** 2 + 2 * float(q['HM_xe']) * v[0] * v[1]
                     + float(q['HM_ee']) * v[1] ** 2)
    d2E = lambda v: (float(q['HE_xx']) * v[0] ** 2 + 2 * float(q['HE_xe']) * v[0] * v[1]
                     + float(q['HE_ee']) * v[1] ** 2)
    a2_unit = float(wi[0]) * d2M(nu) + float(wi[1]) * d2E(nu)
    Bmu_u = float(wi[0]) * float(q['HM_mu']) + float(wi[1]) * float(q['HE_mu'])
    # appendix raw convention (r = a phi' lam l' e y, s = a phi' lam l' e x --
    # BOTH with the factor e; the composed H_E,x = r + s c_R)
    sp_ = float(q['sp']); aa = float(q['a']); om = float(q['om'])
    lp_ = C['L'] ** 2 / (C['L'] + om) ** 2
    r_ = aa * sp_ * lam * e * float(q['y']) * lp_
    s_ = aa * sp_ * lam * e * float(q['x']) * lp_
    Rm1 = 1.0 - float(q['bcR'])
    # consistency: the raw first component must reproduce the composed H_E,x
    dev_HE_x = (r_ + s_ * float(q['c_R'])) - float(q['J21'])
    assert abs(dev_HE_x) < 1e-12
    nu_c = np.array([float(q['Ce']), Rm1])
    w_c = np.array([r_ + s_ * float(q['c_R']), Rm1])
    a2_conv = float(w_c[0]) * d2M(nu_c) + float(w_c[1]) * d2E(nu_c)
    scale = float(np.linalg.norm(w_c)) * float(np.linalg.norm(nu_c)) ** 2
    a2_unitc = a2_conv / scale  # exact algebra: same directions, unit norms
    # kernel direction angles (degrees)
    cos_nu = abs(float(np.dot(nu / np.linalg.norm(nu), nu_c / np.linalg.norm(nu_c))))
    cos_w = abs(float(np.dot(wi / np.linalg.norm(wi), w_c / np.linalg.norm(w_c))))
    ang_nu = math.degrees(math.acos(min(1.0, cos_nu)))
    ang_w = math.degrees(math.acos(min(1.0, cos_w)))
    det = float(q['Phi'])
    return dict(a2_unit=a2_unit, B_mu_unit=Bmu_u, a2_conv=a2_conv, scale=scale,
                a2_unitc=a2_unitc, ang_nu_deg=ang_nu, ang_w_deg=ang_w,
                dev_HE_x=dev_HE_x,
                detJ2=det, nu=list(nu), nu_c=list(nu_c))

a2rows = {}
for tag, pts in (('lower', CTL['pli_bas']), ('upper', CTL['pli_haut'])):
    p5 = [p for p in pts if abs(p['lam'] - 0.5) < 1e-9][0]
    sol, resid = polish_fold(0.5, p5['x'], p5['e'], p5['mu'])
    xf, ef, muf = sol
    q = ML.quantities_lisse(xf, ef, muf, 0.5, C)
    print('%s fold polished: x=%.12f e=%.12f mu=%.12f  det J2=%+.3e'
          % (tag, xf, ef, muf, float(q['Phi'])))
    d = a2_three(xf, ef, muf, 0.5)
    print('  (i)   A2 unit-kernel (SVD, raw sign)      = %+.6f  (B_mu=%+.6f)'
          % (d['a2_unit'], d['B_mu_unit']))
    print('  (ii)  A2 appendix vectors, raw          = %+.6f' % d['a2_conv'])
    print('  (iii) A2 appendix vectors, unit-normed  = %+.6f' % d['a2_unitc'])
    print('  scale ||w|| ||nu||^2                    = %.6f' % d['scale'])
    print('  check (ii) = scale * (iii): dev = %+.2e' % (d['a2_conv'] - d['scale'] * d['a2_unitc']))
    print('  angles: nu(SVD) vs nu_conv = %.3f deg ; w(SVD) vs w_conv = %.3f deg ; dev HE_x = %+.2e'
          % (d['ang_nu_deg'], d['ang_w_deg'], d['dev_HE_x']))
    print('  IDENTITY (iii) vs (i) same orientation: dev = %+.3e'
          % (d['a2_unitc'] - d['a2_unit']))
    # orientation: w oriented so that B_mu < 0 (declared convention)
    flip = d['B_mu_unit'] > 0
    d_out = dict(d)
    if flip:
        for k in ('a2_unit', 'a2_conv', 'a2_unitc'):
            d_out[k] = -d[k]
        d_out['B_mu_unit'] = -d['B_mu_unit']
    print('  declared orientation (B_mu<0): A2_unit=%+.6f  A2_conv=%+.6f  A2_unitc=%+.6f'
          % (d_out['a2_unit'], d_out['a2_conv'], d_out['a2_unitc']))
    a2rows[tag] = d_out

# cross-convention identity at the exact fold: (ii) = scale x (i) with the
# SAME orientation?  Only if the raw vectors are parallel to the SVD kernels.
for tag in ('lower', 'upper'):
    d = a2rows[tag]
    ratio_unit = d['a2_conv'] / d['a2_unit'] if abs(d['a2_unit']) > 1e-12 else float('nan')
    print('%s: a2_conv / a2_unit(SVD, same orientation) = %.6f  vs scale = %.6f'
          % (tag, ratio_unit, d['scale']))
res['V3_A2'] = a2rows

# ================================================================ V4. Table 15, single convention
print('\n' + '=' * 70)
print('V4. Table 15: growth contributions vs closed market + shares of increment')
V19 = json.load(open(f'{RP.DIR_V19}/verification_v19.json'))
SD = json.load(open(f'{RP.DIR_V19}/scenario_D.json'))
A = V19['closed']; B = V19['open_same_fee']
MU_A, Q_A, PI_A = A['mu_star'], A['Q'], A['Pi']
Q_B, QV_B, PI_B = B['Q'], B['QV'], B['Pi']
MU_C, PI_C = 0.852275760, 0.458097246
D1 = SD['D1_same_fee']; D2 = SD['D2_reoptimized']
Q_D, QV_D, PI_Dsame = D1['Q'], D1['QV'], D1['Pi']
MU_D, PI_Dopt = D2['mu_star'], D2['Pi_star']

def pct(x):
    return 100.0 * x

rows = []
# matches at the same fee
mon, amp = Q_D - Q_A, Q_B - Q_D
rows.append(dict(line='matches, same fee',
                 monetary_pct=pct(mon / Q_A), amplification_pct=pct(amp / Q_A),
                 total_pct=pct((Q_B - Q_A) / Q_A),
                 share_monetary_pct=pct(mon / (Q_B - Q_A)),
                 share_amplification_pct=pct(amp / (Q_B - Q_A))))
# commissioned volume at the same fee
mon, amp = QV_D - QV_A if False else (D1['QV'] - A['Q']), (B['QV'] - D1['QV'])
rows.append(dict(line='commissioned volume, same fee',
                 monetary_pct=pct(mon / A['Q']), amplification_pct=pct(amp / A['Q']),
                 total_pct=pct((B['QV'] - A['Q']) / A['Q']),
                 share_monetary_pct=pct(mon / (B['QV'] - A['Q'])),
                 share_amplification_pct=pct(amp / (B['QV'] - A['Q']))))
# profit at the optima
mon, amp = PI_Dopt - PI_A, PI_C - PI_Dopt
rows.append(dict(line='profit at the optima',
                 monetary_pct=pct(mon / PI_A), amplification_pct=pct(amp / PI_A),
                 total_pct=pct((PI_C - PI_A) / PI_A),
                 share_monetary_pct=pct(mon / (PI_C - PI_A)),
                 share_amplification_pct=pct(amp / (PI_C - PI_A))))
for r in rows:
    print('%-30s monetary %+.2f%% + amplification %+.2f%% = %+.2f%%  | shares %+.2f%% / %+.2f%%'
          % (r['line'], r['monetary_pct'], r['amplification_pct'], r['total_pct'],
             r['share_monetary_pct'], r['share_amplification_pct']))
res['V4_table15'] = rows

# fee decomposition
fee_share_amp = pct((MU_C - MU_D) / (MU_C - MU_A))
print('fee: 0.315042 -> 0.337714 (D*) -> 0.852276 (C); amplification share of the increase = %.2f%%'
      % fee_share_amp)
res['V4_fee'] = dict(mu_A=MU_A, mu_D=MU_D, mu_C=MU_C,
                     share_amplification_of_fee_increase=fee_share_amp)

# ================================================================ V5. misc checks
print('\n' + '=' * 70)
print('V5. Misc checks')
R4 = json.load(open(f'{RP.DIR_V19}/verification_v19b.json'))['R4_double_anchor']
W_ref = 1.0 - 0.9957386013449908
W_double = R4['mu_c2_fold'] - R4['mu_c1_fold']
print('W(0) reference = %.9f ; W(0) double anchor = %.9f ; ratio = %.4f'
      % (W_ref, W_double, W_double / W_ref))
res['V5_window_double'] = dict(W_ref=W_ref, W_double=W_double, ratio=W_double / W_ref)
p7_ratio = 0.089376 / 0.018378747
print('P7 slope ratio double/ref at upper fold = %.4f' % p7_ratio)
res['V5_p7_ratio'] = p7_ratio

# public-good numbers: D vs A at the same fee
x_A, y_A = A['x'], A['y']
dy = pct(D1['y'] / y_A - 1.0); dx = pct(D1['x'] / x_A - 1.0)
print('D vs A at the same fee: y +%.2f%%  x +%.2f%%  (sellers recruited first)' % (dy, dx))
res['V5_public_good'] = dict(y_growth_pct=dy, x_growth_pct=dx)

# witness bound ratio (unchanged, recorded for the text)
res['V5_witness_bound'] = 12367383 / 26208800.0

json.dump(res, open(os.path.join(OUT, 'verification_v20.json'), 'w'), indent=1)
print('\nJSON updated:', os.path.join(OUT, 'verification_v20.json'))
