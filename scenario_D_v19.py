# -*- coding: utf-8 -*-
"""
Scenario D -- complementary comparison requested by the editorial opinion:
the direct channel remains OPEN (transfers, adoption equation, leakage all
unchanged) but the ADDITIONAL network amplification is neutralized:
    Gamma_B = Gamma_S = 0  =>  g_i(T) = g0_i  for every T.
The only behavioural difference from the closed market (A) is then the
commission saving on direct pairs (seller side; buyer gain G_B = 0 at
theta^B = 0).  The increment B - D isolates the additional amplification.

At lambda = 0 the adoption equation e = a(mu)*phi(mu - F - kappa e) does not
involve the network levels, so e(mu) is IDENTICAL in B, C and D -- a built-in
check of the implementation.

Outputs: out19/scenario_D.json  (D at the closed optimum fee, D reoptimized,
decomposition of the constant-fee gain and of the optimum-profit gain,
uniqueness checks, loop gains).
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
C = json.load(open(f'{RP.DIR_CAL}/calib17_A3.json'))['C']
C_D = dict(C)
C_D['Gamma_B'] = 0.0
C_D['Gamma_S'] = 0.0
assert C['Gamma_B'] > 0 and C['Gamma_S'] > 0

V = json.load(open(f'{OUT}/verification_v19.json'))
A = V['closed']          # closed market at its own fee optimum
B = V['open_same_fee']   # open market at the same fee
res = {}

MU_A = A['mu_star']
QV_A, Q_A, PI_A = A['Q'], A['Q'], A['Pi']   # closed market: e = 0, QV = Q
QV_B, Q_B, PI_B = B['QV'], B['Q'], B['Pi']
PI_C = 0.458097246        # reoptimized open optimum (archived, out18/profit18.json)
MU_C = 0.852275760

print('A (closed, own optimum): mu=%.9f  Q=%.9f  QV=%.9f  Pi=%.9f' % (MU_A, Q_A, QV_A, PI_A))
print('B (open, same fee):      Q =%.9f  QV=%.9f  Pi=%.9f  e=%.9f' % (Q_B, QV_B, PI_B, B['e']))
print('C (open, reoptimized):   mu=%.9f  Pi=%.9f' % (MU_C, PI_C))

# ---------------------------------------------------------------- equilibria under C_D
def open_eq_D(mu, z0=(0.7, 0.85, 0.1)):
    x, y, e = z0
    for _ in range(2000):
        dB, dS, en = ML.dyn_step(x, y, e, mu, 0.0, C_D)
        xn, yn, en2 = 0.5 * dB + 0.5 * x, 0.5 * dS + 0.5 * y, 0.5 * en + 0.5 * e
        if max(abs(xn - x), abs(yn - y), abs(en2 - e)) < 1e-15:
            x, y, e = xn, yn, en2
            break
        x, y, e = xn, yn, en2
    sol, _ = ML.newton_eq3((x, y, e), mu, 0.0, C_D, tol=1e-14, it_max=60)
    if sol is None:
        sol = np.array([x, y, e])
    x, y, e = sol
    Q = x * y
    return dict(x=float(x), y=float(y), e=float(e), Q=float(Q),
                QV=float((1.0 - e) * Q), Pi=float(mu * (1.0 - e) * Q))

def n_roots_D(mu, n=1201):
    xs = np.linspace(1e-4, 1 - 1e-4, n)
    vals = []
    for x in xs:
        e = ML.solve_e_star(mu, 0.0, C_D, x=x, y=0.7)
        _, yv, _ = ML.dyn_step(x, 0.0, e, mu, 0.0, C_D)
        vals.append(yv - x)
    vals = np.array(vals)
    sgn = np.sign(vals)
    return int(np.sum(sgn[:-1] * sgn[1:] < 0)) + 1

# ---------------------------------------------------------------- D at the same fee
print('\n--- D1: open channel, same fee, Gamma = 0 ---')
seeds = [(0.7, 0.85, 0.1), (0.3, 0.4, 0.01), (0.9, 0.9, 0.15), (0.5, 0.5, 0.05), (0.2, 0.95, 0.2)]
sols = []
for s0 in seeds:
    sols.append(open_eq_D(MU_A, z0=s0))
ref = sols[0]
spread = max(max(abs(s['x'] - ref['x']), abs(s['y'] - ref['y']), abs(s['e'] - ref['e'])) for s in sols)
print('multistart spread over 5 seeds: %.2e' % spread)
D1 = ref
# e(mu) must equal the open-market value at the same fee (lambda = 0 adoption eq.)
print('D1: x=%.9f y=%.9f e=%.9f  Q=%.9f  QV=%.9f  Pi=%.9f'
      % (D1['x'], D1['y'], D1['e'], D1['Q'], D1['QV'], D1['Pi']))
print('e check: D1 e - B e = %+.3e (adoption equation independent of Gamma at lambda=0)'
      % (D1['e'] - B['e']))
assert abs(D1['e'] - B['e']) < 1e-8
r_D1 = n_roots_D(MU_A)
q_D1 = ML.quantities_lisse(D1['x'], D1['e'], MU_A, 0.0, C_D)
print('root count (composed map) at mu=%.6f: %d   bc_R = %.6f' % (MU_A, r_D1, float(q_D1['bcR'])))
res['D1_same_fee'] = dict(mu=MU_A, x=D1['x'], y=D1['y'], e=D1['e'], Q=D1['Q'], QV=D1['QV'],
                          Pi=D1['Pi'], n_roots=r_D1, bcR=float(q_D1['bcR']),
                          multistart_spread=spread,
                          e_equals_B=bool(abs(D1['e'] - B['e']) < 1e-8))

# ---------------------------------------------------------------- D reoptimized
print('\n--- D2: open channel, reoptimized, Gamma = 0 ---')
def Pi_D(mu):
    o = open_eq_D(float(mu), z0=(0.5 * min(1.0, 2 * mu), 0.6, 0.02))
    return o['Pi'], o

grid = np.linspace(0.10, 1.30, 241)
vals = [Pi_D(m)[0] for m in grid]
vals = np.array(vals)
j = int(np.argmax(vals))
print('grid max: Pi=%.9f at mu=%.6f' % (vals[j], grid[j]))
lo, hi = grid[max(j - 2, 0)], grid[min(j + 2, len(grid) - 1)]
opt = minimize_scalar(lambda m: -Pi_D(float(m))[0], bounds=(lo, hi), method='bounded',
                      options={'xatol': 1e-10})
MU_D = float(opt.x)
D2 = Pi_D(MU_D)[1]
# polish: local derivative check by central difference
h = 1e-6
pL, _ = Pi_D(MU_D - h)
pR, _ = Pi_D(MU_D + h)
dPi = (pR - pL) / (2 * h)
print('D2: mu_D* =%.9f  Pi_D* = %.9f  (dPi/dmu = %+.3e)' % (MU_D, D2['Pi'], dPi))
print('    x=%.9f y=%.9f e=%.9f Q=%.9f QV=%.9f' % (D2['x'], D2['y'], D2['e'], D2['Q'], D2['QV']))
r_D2 = n_roots_D(MU_D)
q_D2 = ML.quantities_lisse(D2['x'], D2['e'], MU_D, 0.0, C_D)
print('root count at mu_D*: %d   bc_R = %.6f' % (r_D2, float(q_D2['bcR'])))
# global sanity: profit at 0.852 under Gamma=0 (far from optimum?)
o852 = open_eq_D(MU_C, z0=(0.6, 0.8, 0.1))
print('control: Pi_D(0.852276) = %.9f (below Pi_D* = %.9f: %s)'
      % (o852['Pi'], D2['Pi'], o852['Pi'] < D2['Pi']))
res['D2_reoptimized'] = dict(mu_star=MU_D, Pi_star=D2['Pi'], x=D2['x'], y=D2['y'],
                             e=D2['e'], Q=D2['Q'], QV=D2['QV'],
                             dPi_at_star=dPi, n_roots=r_D2, bcR=float(q_D2['bcR']),
                             Pi_at_0852=o852['Pi'])

# ---------------------------------------------------------------- decompositions
print('\n--- decompositions ---')
gQ = Q_B - Q_A; gQV = QV_B - QV_A; gPi_same = PI_B - PI_A
mon_Q = D1['Q'] - Q_A; amp_Q = Q_B - D1['Q']
mon_QV = D1['QV'] - QV_A; amp_QV = QV_B - D1['QV']
mon_Pi = D1['Pi'] - PI_A; amp_Pi = PI_B - D1['Pi']
print('constant fee, matches    gain %+.6f: monetary %+.6f (%.1f%%) + amplification %+.6f (%.1f%%)'
      % (gQ, mon_Q, 100 * mon_Q / gQ, amp_Q, 100 * amp_Q / gQ))
print('constant fee, QV        gain %+.6f: monetary %+.6f (%.1f%%) + amplification %+.6f (%.1f%%)'
      % (gQV, mon_QV, 100 * mon_QV / gQV, amp_QV, 100 * amp_QV / gQV))
print('constant fee, profit    gain %+.6f: monetary %+.6f (%.1f%%) + amplification %+.6f (%.1f%%)'
      % (gPi_same, mon_Pi, 100 * mon_Pi / gPi_same, amp_Pi, 100 * amp_Pi / gPi_same))
gPi_opt = PI_C - PI_A
mon_opt = D2['Pi'] - PI_A
amp_opt = PI_C - D2['Pi']
print('optima,       profit    gain %+.6f (x2.54): monetary %+.6f (%.1f%%) + amplification %+.6f (%.1f%%)'
      % (gPi_opt, mon_opt, 100 * mon_opt / gPi_opt, amp_opt, 100 * amp_opt / gPi_opt))
print('fee choice: mu_A = %.6f -> mu_D* = %.6f -> mu_C = %.6f' % (MU_A, MU_D, MU_C))
res['decomposition'] = dict(
    same_fee=dict(gain_Q=gQ, gain_QV=gQV, gain_Pi=gPi_same,
                  monetary_Q=mon_Q, amplification_Q=amp_Q,
                  monetary_QV=mon_QV, amplification_QV=amp_QV,
                  monetary_Pi=mon_Pi, amplification_Pi=amp_Pi,
                  share_monetary_QV=mon_QV / gQV, share_amplification_QV=amp_QV / gQV,
                  share_monetary_Q=mon_Q / gQ, share_amplification_Q=amp_Q / gQ,
                  share_monetary_Pi=mon_Pi / gPi_same,
                  share_amplification_Pi=amp_Pi / gPi_same),
    optima=dict(gain_Pi=gPi_opt, monetary=mon_opt, amplification=amp_opt,
                share_monetary=mon_opt / gPi_opt, share_amplification=amp_opt / gPi_opt,
                mu_A=MU_A, mu_D=MU_D, mu_C=MU_C))

# ---------------------------------------------------------------- extra checks
print('\n--- extras ---')
# (i) sign crossing of the monetary-only effect (D vs A at same fee)
def closed_xy_mu(mu):
    ab, as_ = C['alpha_B'], C['alpha_S']
    bb, bs = C['beta_B'], C['beta_S']
    g0B, g0S = C['g0_B'], C['g0_S']
    x, y = 0.5, 0.5
    for _ in range(400):
        zB = mu / 2.0 - g0B * y
        zS = mu / 2.0 - g0S * x
        xn = 0.5 * ML.D_of(zB, ab, bb) + 0.5 * x
        yn = 0.5 * ML.D_of(zS, as_, bs) + 0.5 * y
        x, y = xn, yn
    return x, y

def Delta_D(mu):
    xc, yc = closed_xy_mu(float(mu))
    o = open_eq_D(float(mu), z0=(min(max(xc, 0.05), 0.95), min(max(yc, 0.05), 0.95), 0.02))
    return o['QV'] - (xc * yc)

grid2 = np.linspace(0.06, 1.20, 229)
dv = np.array([Delta_D(float(m)) for m in grid2])
sgn = np.sign(dv)
ch = np.where(sgn[:-1] * sgn[1:] < 0)[0]
print('sign changes of QV_D - Q_closed at mu =', [round(float(grid2[i]), 4) for i in ch])
crossings = []
for i in ch:
    mc = brentq(Delta_D, float(grid2[i]), float(grid2[i + 1]), xtol=1e-12)
    crossings.append(mc)
    print('  crossing: mu_D_dagger = %.9f' % mc)
res['monetary_crossings'] = crossings
print('  Delta_D at 0.315042 = %+.6f (monetary-only effect at the closed optimum fee)'
      % Delta_D(MU_A))

# (ii) global optimum sanity beyond the grid
for m_t in (1.4, 1.6, 1.9):
    o_t = open_eq_D(m_t, z0=(0.4, 0.6, 0.02))
    print('  Pi_D(%.1f) = %.9f  (max stays %.9f)' % (m_t, o_t['Pi'], D2['Pi']))

# (iii) uniqueness sweep for D: loop gain along mu
def max_bcR_D(mu):
    a = ML.a_of(mu)
    ee = 0.5 * a
    for _ in range(500):
        ee_new = a * float(ML.phi_l(mu - C['F'] - C['kappa'] * ee))
        if abs(ee_new - ee) < 1e-16:
            ee = ee_new; break
        ee = ee_new
    xs = np.linspace(0.05, 0.95, 121)
    vals = [float(ML.quantities_lisse(x, ee, mu, 0.0, C_D)['bcR']) for x in xs]
    vals = np.array(vals)
    j = int(np.argmax(vals))
    return float(vals[j]), float(xs[j])

mus_s = np.linspace(0.06, 2.0, 98)
best = (0.0, None)
for m in mus_s:
    v, xj = max_bcR_D(float(m))
    if v > best[0]:
        best = (v, m)
print('max bc_R in D over mu in [0.06, 2]: %.6f at mu = %.4f  (<< 1: unique everywhere)'
      % (best[0], best[1]))
res['max_bcR_D'] = dict(value=best[0], mu=best[1])

json.dump(res, open(os.path.join(OUT, 'scenario_D.json'), 'w'), indent=1)
print('\nJSON updated:', os.path.join(OUT, 'scenario_D.json'))
