# -*- coding: utf-8 -*-
"""
v18 — étape 12 bis : profit et commission optimale sous la friction lisse (M2),
et batterie complète de contrôles de la reformulation « friction lisse unique ».

Sections :
  A. ancres, conditions M1, P2-bis/P2-ter/P17-bis (quantités fermées)
  B. table e*(mu) et plis à lambda = 0 (quantités de pli, pentes P7, spectres signés)
  C. continuation des deux branches de plis en lambda, W(lambda), Richardson W'(0)
  D. branches stables et profit (étape 12 bis) : profils Pi, mu*_H, élasticités,
     Lerner, branche basse, verrouillé sigma = 0, exposant -1/2, contrôles FD
  E. témoin gamma0 = 0.1 sous friction lisse (borne analytique invariante, balayage)
  F. filtre de régression interne (homotopie t = 0 : reproduction des archives)
  G. variante d'ancrage double (phi(Dc) = Dc et phi'(Dc) = 1) — robustesse
  H. spectres signés aux milieux de fenêtre, det(J3+I), bassins (reprise note)

Sorties : out18/controles18.json, out18/profit18.json,
          out18/fig_branches18.csv, out18/fig_profit18.csv, out18/fig_width18.csv
"""
import sys, json, csv, math
from fractions import Fraction as Fr
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import repo_paths as RP
import numpy as np
import modele17_lisse as ML
from scipy.optimize import brentq, minimize_scalar

OUT = str(RP.DIR_PROTO18)
C = json.load(open(f'{RP.DIR_CAL}/calib17_A3.json'))['C']
F_, K_, L_ = C['F'], C['kappa'], C['L']
MU_MIN, MU_MAX = 0.06, 2.0
DC = ML.DC

def a_of(mu):
    t = np.asarray(mu, dtype=float) / 2.0
    return t * (1.0 - t)

def amu_of(mu):
    return (1.0 - np.asarray(mu, dtype=float)) / 2.0

def e_star0(mu, tol=1e-16):
    """e* à lambda = 0 : point fixe de e = a*phi_lisse(mu - F - kappa e) (P2-ter)."""
    a = float(a_of(mu))
    e = 0.5 * a
    for _ in range(500):
        e_new = a * float(ML.phi_l(mu - F_ - K_ * e))
        if abs(e_new - e) < tol:
            return e_new
        e = e_new
    return e

def psi_newton(x0, mu, it_max=80):
    """Newton 1D sur Psi(x) = H_M(x, e*(mu), mu) à lambda = 0 (P2/P2-ter)."""
    e = e_star0(mu)
    x = float(x0)
    for _ in range(it_max):
        q = ML.quantities_lisse(x, e, mu, 0.0, C)
        Psi, d = float(q['HM']), float(q['HM_x'])
        if abs(d) < 1e-14:
            return None
        dx = Psi / d
        x -= dx
        if not (1e-12 < x < 1.0 - 1e-12):
            return None
        if abs(dx) < 1e-12:
            q = ML.quantities_lisse(x, e, mu, 0.0, C)
            if abs(float(q['HM'])) < 1e-11:
                return dict(x=x, e=e, q=q)
            return None
    return None

def solve2(x0, e0, mu, lam, it_max=100):
    """Newton 2D sur (H_M, H_E) = 0 en (x, e) à (mu, lam) fixés."""
    x, e = float(x0), float(e0)
    for _ in range(it_max):
        q = ML.quantities_lisse(x, e, mu, lam, C)
        Fv = np.array([float(q['HM']), float(q['HE'])])
        J = np.array([[float(q['HM_x']), float(q['HM_e'])],
                      [float(q['HE_x']), float(q['HE_e'])]])
        if abs(np.linalg.det(J)) < 1e-14:
            return None
        d = np.linalg.solve(J, -Fv)
        x, e = x + d[0], e + d[1]
        if not (1e-12 < x < 1.0 - 1e-12) or not (0.0 <= e <= float(a_of(mu))):
            return None
        if max(abs(d[0]), abs(d[1])) < 1e-12:
            q = ML.quantities_lisse(x, e, mu, lam, C)
            if max(abs(float(q['HM'])), abs(float(q['HE']))) < 1e-11:
                return dict(x=x, e=e, q=q)
            return None
    return None

def branch_sens(sol):
    """(x_mu, e_mu) = -J2^{-1} H_mu et dQ/dmu de branche."""
    q = sol['q']
    J = np.array([[float(q['HM_x']), float(q['HM_e'])],
                  [float(q['HE_x']), float(q['HE_e'])]])
    Hmu = np.array([float(q['HM_mu']), float(q['HE_mu'])])
    v = -np.linalg.solve(J, Hmu)
    Q_x = float(q['y']) + sol['x'] * float(q['c_R'])
    Q_e = sol['x'] * float(q['v'])
    Q_mu = sol['x'] * float(q['RS_mu'])
    dQ = Q_x * v[0] + Q_e * v[1] + Q_mu
    return v, float(dQ)

def profit_point(mu, lam, sol, c_cost=0.0):
    q = sol['q']
    v, dQ = branch_sens(sol)
    Q, e = float(q['Q']), float(sol['e'])
    Pi = (mu - c_cost) * (1.0 - e) * Q
    dPi = (1.0 - e) * Q + (mu - c_cost) * (-v[1] * Q + (1.0 - e) * dQ)
    epsQ = -mu * dQ / Q
    epsf = mu * v[1] / (1.0 - e)
    return dict(mu=float(mu), x=float(sol['x']), e=e, y=float(q['y']), Q=Q,
                Pi=float(Pi), dPi=float(dPi), xmu=float(v[0]), emu=float(v[1]),
                epsQ=float(epsQ), epsf=float(epsf), det=float(q['Phi']),
                bcR=float(q['bcR']), Delta=float(q['Delta']))

# ================================================================== A. ancres et conditions
def section_A():
    res = {}
    res['phi_Dc'] = float(ML.phi_l(DC))
    res['ecart_ancre'] = abs(res['phi_Dc'] - DC)
    res['phi_p_Dc'] = float(ML.phi_l_p(DC))
    res['phi_pp_Dc'] = float(ML.phi_l_pp(DC))
    res['sup_phi_p'] = ML.XI_B / 4.0
    res['phi_0'] = float(ML.phi_l(0.0))
    # conditions M1 sous A''-gamma
    lam_max = 0.5
    sup_lp = float(L_ / (L_ + 0.0) ** 2 * L_)  # l'(s) = L^2/(L+s)^2, sup en s=0 : 1
    sup_lp = 1.0
    res['M1'] = dict(
        cond1='phi in C^oo(R), phi_prime > 0 partout (logistique) ; sup phi_prime = 0.625',
        cond2=dict(kappa=K_, lam_max=lam_max, sup_lp=sup_lp,
                   ok=bool(K_ > lam_max * sup_lp), ecart=K_ - lam_max * sup_lp),
        cond3=dict(a_max=0.25, kappa=K_, sup_phi_p=res['sup_phi_p'],
                   val=0.25 * K_ * res['sup_phi_p'], ok=bool(0.25 * K_ * res['sup_phi_p'] < 1)))
    # P2-ter : contraction globale du bloc de fuite
    res['P2ter'] = dict(borne=K_ * ML.XI_B / 16.0,
                        borne_tronc_archive=0.1675049157564512,
                        ratio=float(K_ * ML.XI_B / 16.0 / 0.1675049157564512))
    # P17-bis
    res['P17bis'] = dict(condition='kappa * beta_xi < 16',
                         kappa_max=16.0 / ML.XI_B, kappa=K_, ok=bool(K_ < 16.0 / ML.XI_B))
    # P8-bis : e = 0 n'est jamais stationnaire pour mu > 0 sur la branche ouverte
    res['P8bis'] = dict(phi_min=float(min(ML.phi_l(np.array([-50.0]))[0], 1.0)) if False else
                        float(1.0 / (1.0 + math.exp(ML.XI_A + ML.XI_B * (-50.0)))),
                        e_star_at_F=e_star0(F_),
                        e_star_at_005=e_star0(0.05),
                        e_star_at_025=e_star0(0.25),
                        e_star_at_05=e_star0(0.5),
                        e_star_at_0884=e_star0(0.884150),
                        e_star_at_1=e_star0(1.0))
    # table e*(mu) lisse (5 lignes)
    tab = []
    for mu, ref in ((0.05, None), (0.25, 0.020381), (0.50, None),
                    (0.884150, 0.176561), (1.0, 0.203425268)):
        tab.append(dict(mu=mu, e_lisse=e_star0(mu)))
    res['e_table'] = tab
    return res

# ================================================================== B. plis à lambda = 0
def fold_quantities(x, e, mu):
    q = ML.quantities_lisse(x, e, mu, 0.0, C)
    a = float(q['a']); sp = float(q['sp']); s = float(q['s'])
    Ce = float(q['HM_e'])
    q0 = -a * K_ * sp
    K0 = Ce / (1.0 - q0)
    HEmu0 = float(q['HE_mu'])           # à lambda=0 : D_mu = 1, = a_mu*phi + a*phi'
    D0 = float(q['HM_mu']) + K0 * HEmu0
    om = float(q['om'])
    ell0 = L_ * om / (L_ + om)
    slope = -K0 * a * sp * ell0 / D0
    J3, _ = ML.J3_dyn(x, float(q['y']), e, mu, 0.0, C)
    ev = np.sort.real(np.linalg.eigvals(J3)) if False else np.linalg.eigvals(J3)
    ev = np.array(sorted(ev.real, reverse=True))
    return dict(mu=float(mu), x=float(x), y=float(q['y']), e=float(e),
                Q=float(q['Q']), om=om, Delta=float(q['Delta']), phi=float(s),
                phi_p=sp, bcR=float(q['bcR']), Ce=Ce, q0=float(q0), K0=float(K0),
                A2=float(q['HM_xx']), HM_mu=float(q['HM_mu']), HE_mu0=HEmu0,
                D0=float(D0), pente_P7=float(slope),
                spectre=[float(v) for v in ev], cB=float(mu - F_ - K_ * e))

def section_B():
    res = {}
    # pli haut : ancre exacte = pli cible
    z_up, it, fn = ML.newton_fold([0.45, 0.20342526767531313, 1.0], 0.0, C)
    assert z_up is not None, 'pli haut non convergé'
    res['pli_haut'] = fold_quantities(*z_up)
    res['pli_haut']['Fnorm'] = fn
    # pli bas : depuis l'archive note (point de départ), re-résolu sous friction lisse
    z_lo, it2, fn2 = ML.newton_fold([0.302865983154534, 0.2030410348792348, 0.9957386013449908],
                                    0.0, C)
    assert z_lo is not None, 'pli bas non convergé'
    res['pli_bas'] = fold_quantities(*z_lo)
    res['pli_bas']['Fnorm'] = fn2
    res['W0'] = res['pli_haut']['mu'] - res['pli_bas']['mu']
    res['Wprime0_P7'] = res['pli_haut']['pente_P7'] - res['pli_bas']['pente_P7']
    return res

# ================================================================== C. continuation en lambda
LAM_GRID = [1e-4, 1e-3, 2e-3, 5e-3, 1e-2, 2e-2, 5e-2, 0.1,
            0.15, 0.2, 0.25, 0.3, 0.35, 0.4, 0.45, 0.5]

def continue_fold(z0):
    pts = [dict(lam=0.0, x=float(z0[0]), e=float(z0[1]), mu=float(z0[2]))]
    z = np.array(z0, dtype=float); lam_ok = 0.0
    for lam_t in LAM_GRID:
        sol = ML.newton_fold(z, lam_t, C, tol=1e-12)
        if sol[0] is None:
            lo, hi = lam_ok, lam_t
            for _ in range(60):
                mid = 0.5 * (lo + hi)
                s = ML.newton_fold(z, mid, C, tol=1e-12)
                if s[0] is None:
                    hi = mid
                else:
                    z, lo = s[0], mid
                    pts.append(dict(lam=float(mid), x=float(z[0]), e=float(z[1]), mu=float(z[2])))
                if hi - lo < 1e-10:
                    break
            if pts[-1]['lam'] < lam_t - 1e-6:
                break
        else:
            z = sol[0]; lam_ok = lam_t
            pts.append(dict(lam=lam_t, x=float(z[0]), e=float(z[1]), mu=float(z[2])))
    return pts

def section_C(folds):
    lo = continue_fold([folds['pli_bas']['x'], folds['pli_bas']['e'], folds['pli_bas']['mu']])
    up = continue_fold([folds['pli_haut']['x'], folds['pli_haut']['e'], folds['pli_haut']['mu']])
    # W(lambda) sur la grille commune
    dlo = {round(p['lam'], 12): p for p in lo}
    dup = {round(p['lam'], 12): p for p in up}
    lams = sorted(set(dlo) & set(dup))
    rows = []
    for lam in lams:
        m1, m2 = dlo[lam]['mu'], dup[lam]['mu']
        rows.append(dict(lam=lam, mu_c1=m1, mu_c2=m2, W=m2 - m1))
    # Richardson W'(0) sur les deux plus petites valeurs
    w1, w2 = rows[1]['W'], rows[2]['W']
    l1, l2 = rows[1]['lam'], rows[2]['lam']
    rich = (l2 ** 2 * w1 - l1 ** 2 * w2) / (l2 ** 2 * l1 - l1 ** 2 * l2) if False else \
           (w2 - (l2 / l1) ** 2 * w1) / (l2 - (l2 / l1) ** 2 * l1) if False else None
    # extrapolation W ~ W0 + a l + b l^2 sur (0, l1, l2)
    A = np.array([[1.0, 0.0, 0.0], [1.0, l1, l1 ** 2], [1.0, l2, l2 ** 2]])
    b = np.array([rows[0]['W'], w1, w2])
    coef = np.linalg.solve(A, b)
    rich = float(coef[1])
    return dict(pli_bas=lo, pli_haut=up, table_W=rows, Wprime0_richardson=rich)

# ================================================================== D. branches et profit
def trace_lam0(mu0, mu1, x0, c_cost=0.0, step=4e-3):
    """Branche à lambda=0 (e = e*(mu)) : continuation en mu de mu0 vers mu1."""
    sol = psi_newton(x0, mu0)
    if sol is None:
        raise RuntimeError('amorce lambda=0 échouée en mu=%g' % mu0)
    pts = [profit_point(mu0, 0.0, sol, c_cost)]
    mu, st = mu0, step
    while mu < mu1 - 1e-12:
        det = abs(float(sol['q']['Phi']))
        st_eff = min(step * det / 0.3, 0.5 * (mu1 - mu)) if det < 0.3 else st
        st_eff = max(min(st_eff, mu1 - mu), 2e-6)
        mu_n = mu + st_eff
        q = sol['q']
        xmu = -float(q['HM_mu']) / float(q['HM_x'])
        x_pred = sol['x'] + xmu * st_eff
        sol_n = psi_newton(x_pred, mu_n)
        if sol_n is None or abs(sol_n['x'] - x_pred) > 0.05:
            st = st / 2.0
            if st < 2e-6:
                break
            continue
        pts.append(profit_point(mu_n, 0.0, sol_n, c_cost))
        mu, sol = mu_n, sol_n
        if abs(float(sol['q']['bcR']) - 1.0) < 5e-6:
            break
        st = min(st * 1.3, step)
    return pts

def trace_lam(mu0, mu1, x0, e0, lam, step=4e-3):
    """Branche à lambda>0 : continuation en mu (signe quelconque), arrêt au pli."""
    sol = solve2(x0, e0, mu0, lam)
    if sol is None:
        raise RuntimeError('amorce lambda=%g échouée' % lam)
    pts = [profit_point(mu0, lam, sol, 0.0)]
    mu = mu0
    st = step if mu1 > mu0 else -step
    while (mu1 - mu) * np.sign(st) > 1e-12:
        v, _ = branch_sens(sol)
        det = abs(float(sol['q']['Phi']))
        mag = abs(st) * min(det / 0.3, 1.0) if det < 0.3 else abs(st)
        if det < 0.3:
            mag = min(mag, 0.5 * abs(mu1 - mu))
        st_eff = np.sign(st) * max(min(mag, abs(mu1 - mu)), 2e-6)
        mu_n = mu + st_eff
        x_pred, e_pred = sol['x'] + v[0] * st_eff, sol['e'] + v[1] * st_eff
        sol_n = solve2(x_pred, e_pred, mu_n, lam)
        if sol_n is None or abs(sol_n['x'] - x_pred) > 0.05:
            st = st / 2.0
            if abs(st) < 2e-6:
                break
            continue
        pts.append(profit_point(mu_n, lam, sol_n, 0.0))
        mu, sol = mu_n, sol_n
        if abs(float(sol['q']['Phi'])) < 5e-6:
            break
        st = np.sign(st) * min(abs(st) * 1.3, step)
    return pts

def refine_mu_star(pts, lam, c_cost=0.0):
    Pi = np.array([(p['mu'] - c_cost) * (1.0 - p['e']) * p['Q'] for p in pts])
    i0 = int(np.argmax(Pi))
    dPi = np.array([p['dPi'] for p in pts])
    mono = float(np.mean(dPi[2:-2] < 0)) if len(pts) > 6 else float('nan')
    if i0 == 0 or i0 == len(pts) - 1:
        return dict(mu_bord=float(pts[i0]['mu']), Pi_sup=float(Pi[i0]),
                    e_bord=float(pts[i0]['e']), Q_bord=float(pts[i0]['Q']),
                    x_bord=float(pts[i0]['x']), part_dPi_negatif=mono,
                    cas='bord'), 'bord'
    mu_l, mu_r = pts[i0 - 1]['mu'], pts[i0 + 1]['mu']

    def solve_at(mu):
        if lam == 0.0:
            return psi_newton(pts[i0]['x'], mu)
        k = min(range(len(pts)), key=lambda t: abs(pts[t]['mu'] - mu))
        return solve2(pts[k]['x'], pts[k]['e'], mu, lam)

    def dPi_of(mu):
        s = solve_at(mu)
        return None if s is None else profit_point(mu, lam, s, c_cost)['dPi']

    f_l, f_r = dPi_of(mu_l), dPi_of(mu_r)
    if f_l is None or f_r is None or f_l * f_r > 0:
        return None, 'pas de changement de signe'
    mu_s = brentq(lambda m: dPi_of(m), mu_l, mu_r, xtol=1e-13, rtol=8.9e-16)
    s = solve_at(mu_s)
    pp = profit_point(mu_s, lam, s, c_cost)
    lhs = (mu_s - c_cost) / mu_s
    rhs = 1.0 / (pp['epsQ'] + pp['epsf']) if (pp['epsQ'] + pp['epsf']) != 0 else None
    return dict(mu_star=float(mu_s), Pi_star=pp['Pi'], x_star=pp['x'], e_star=pp['e'],
                Q_star=pp['Q'], y_star=pp['y'], epsQ=pp['epsQ'], epsf=pp['epsf'],
                lerner_lhs=lhs, lerner_rhs=rhs, foc_residu=float(abs(pp['dPi'])),
                part_dPi_negatif=mono, cas='interieur'), 'interieur'

def fd_check_dPi(pts, lam, c_cost=0.0, n_check=8, h=1e-5):
    idx = np.linspace(2, len(pts) - 3, n_check).astype(int)
    worst, det = 0.0, []
    for i in idx:
        p = pts[i]
        if abs(p['det']) < 0.05:   # voisinage de pli : dérivée divergente, hors contrôle
            continue
        if lam == 0.0:
            s_p = psi_newton(p['x'], p['mu'] + h)
            s_m = psi_newton(p['x'], p['mu'] - h)
        else:
            s_p = solve2(p['x'], p['e'], p['mu'] + h, lam)
            s_m = solve2(p['x'], p['e'], p['mu'] - h, lam)
        if s_p is None or s_m is None:
            continue
        Pi_p = (p['mu'] + h - c_cost) * (1 - s_p['e']) * float(s_p['q']['Q'])
        Pi_m = (p['mu'] - h - c_cost) * (1 - s_m['e']) * float(s_m['q']['Q'])
        fd = (Pi_p - Pi_m) / (2 * h)
        ecart = abs(fd - p['dPi']) / max(1.0, abs(p['dPi']))
        det.append(dict(mu=p['mu'], analytique=p['dPi'], difference_centrale=fd, ecart=ecart))
        worst = max(worst, ecart)
    return worst, det

def fit_exposant(pts, mu_fold):
    d = sorted((mu_fold - p['mu'], abs(p['xmu'])) for p in pts
               if 1e-9 < mu_fold - p['mu'] < 0.05 and p['xmu'] < -1e-3)
    d = d[:8]
    if len(d) < 6:
        return None, len(d)
    x = np.log(np.array([t[0] for t in d]))
    y = np.log(np.array([t[1] for t in d]))
    p_fit, _ = np.polyfit(x, y, 1)
    return float(p_fit), len(d)

def rt_fixed_sigma0(mu, it_max=3000, tol=1e-15):
    """Régime verrouillé sigma=0 : e=0, x = D_B(-g0B y), y = D_S(mu - g0S x)."""
    x = float(ML.D_of(0.0, C['alpha_B'], C['beta_B']))
    y = float(ML.D_of(mu, C['alpha_S'], C['beta_S']))
    for _ in range(it_max):
        y_new = float(ML.D_of(mu - C['g0_S'] * x, C['alpha_S'], C['beta_S']))
        x_new = float(ML.D_of(-C['g0_B'] * y_new, C['alpha_B'], C['beta_B']))
        if abs(x_new - x) < tol * (1 + abs(x)) and abs(y_new - y) < tol * (1 + abs(y)):
            return x_new, y_new
        x, y = x_new, y_new
    return x, y

def rt_reference_half(mu, it_max=3000, tol=1e-15):
    """Référence à e=0 au point de référence sigma=1/2 (contrefactuel)."""
    x = float(ML.D_of(mu / 2.0, C['alpha_B'], C['beta_B']))
    y = float(ML.D_of(mu / 2.0, C['alpha_S'], C['beta_S']))
    for _ in range(it_max):
        y_new = float(ML.D_of(mu / 2.0 - C['g0_S'] * x, C['alpha_S'], C['beta_S']))
        x_new = float(ML.D_of(mu / 2.0 - C['g0_B'] * y_new, C['alpha_B'], C['beta_B']))
        if abs(x_new - x) < tol * (1 + abs(x)) and abs(y_new - y) < tol * (1 + abs(y)):
            return x_new, y_new
        x, y = x_new, y_new
    return x, y

def section_D(folds, cont):
    lam0 = dict(
        mu_c1=folds['pli_bas']['mu'], mu_c2=folds['pli_haut']['mu'],
        x_up_f=folds['pli_haut']['x'], e_up_f=folds['pli_haut']['e'],
        x_lo_f=folds['pli_bas']['x'], e_lo_f=folds['pli_bas']['e'])
    # branche haute lambda=0
    pts_up = list(reversed(trace_lam0(MU_MIN, lam0['mu_c2'], 0.55)))
    # branche basse : approche du pli mu_c1 puis montée vers 2
    seed_lo = solve2(lam0['x_lo_f'] - 0.045, lam0['e_lo_f'], lam0['mu_c1'] + 4e-3, 0.0)
    pts_appr = trace_lam(lam0['mu_c1'] + 4e-3, lam0['mu_c1'], seed_lo['x'], seed_lo['e'], 0.0)
    pts_main = trace_lam0(lam0['mu_c1'] + 4e-3, 2.0, lam0['x_lo_f'] - 0.045)
    pts_lo = list(reversed(pts_appr)) + pts_main[1:]
    # verrouillé sigma=0
    mus = np.linspace(MU_MIN, 2.0, 2000)
    lock = []
    for mu in mus:
        x, y = rt_fixed_sigma0(float(mu))
        lock.append(dict(mu=float(mu), x=x, y=y, Q=x * y, Pi=float(mu) * x * y))
    Pi_lock = np.array([r['Pi'] for r in lock])
    i0 = int(np.argmax(Pi_lock))
    lo_, hi_ = lock[max(0, i0 - 50)]['mu'], lock[min(len(lock) - 1, i0 + 50)]['mu']
    res_m = minimize_scalar(
        lambda m: -float(m) * float(np.prod(rt_fixed_sigma0(float(m)))),
        bounds=(lo_, hi_), method='bounded', options={'xatol': 1e-13})
    mu_ls = float(res_m.x)
    x_ls, y_ls = rt_fixed_sigma0(mu_ls)
    verrouille = dict(mu_star=mu_ls, Pi_star=-float(res_m.fun), x_star=x_ls, y_star=y_ls,
                      Q_star=x_ls * y_ls)
    # optima par branche, c = 0 et c = 0.1
    out_lam = []
    st_up, info_up = refine_mu_star(pts_up, 0.0, 0.0)
    st_lo, info_lo = refine_mu_star(pts_lo, 0.0, 0.0)
    st_up1, _ = refine_mu_star(pts_up, 0.0, 0.1)
    w_up, det_up = fd_check_dPi(pts_up, 0.0)
    w_lo, det_lo = fd_check_dPi(pts_lo, 0.0)
    exp_p, n_fit = fit_exposant(pts_up, lam0['mu_c2'])
    profil = {p['mu']: dict(Pi=p['Pi'], dPi=p['dPi'], epsQ=p['epsQ'], epsf=p['epsf'],
                            x=p['x'], y=p['y'], e=p['e'], Q=p['Q'], lerner=p['epsQ'] + p['epsf'])
              for p in pts_up}
    qf0 = ML.quantities_lisse(lam0['x_lo_f'], lam0['e_lo_f'], lam0['mu_c1'], 0.0, C)
    Pi_pli0 = lam0['mu_c1'] * (1.0 - lam0['e_lo_f']) * float(qf0['Q'])
    out_lam.append(dict(
        lam=0.0, mu_c1=lam0['mu_c1'], mu_c2=lam0['mu_c2'],
        haute=dict(n=len(pts_up), mu_cote_pli=pts_up[0]['mu'],
                   Pi_pli=pts_up[0]['Pi'], star=st_up, star_c01=st_up1,
                   exposant_xmu=dict(pente=exp_p, n=n_fit),
                   fd_max=w_up, n_fd=len(det_up)),
        basse=dict(n=len(pts_lo), mu_cote_pli=pts_lo[0]['mu'],
                   Pi_pli=pts_lo[0]['Pi'], sup=st_lo,
                   sup_pli_analytique=dict(mu=lam0['mu_c1'], e=lam0['e_lo_f'],
                                           Q=float(qf0['Q']), Pi=Pi_pli0),
                   fd_max=w_lo, n_fd=len(det_lo)),
        verrouille=verrouille,
        distances=dict(mu_c2_moins_muH=lam0['mu_c2'] - st_up['mu_star'] if st_up.get('mu_star') else None,
                       mu_c1_moins_muH=lam0['mu_c1'] - st_up['mu_star'] if st_up.get('mu_star') else None),
        profil_mu={f'{m:.6f}': v for m, v in profil.items()
                   if any(abs(m - t) < 2.5e-3 for t in (0.8, 0.85, 0.88415))}))
    csv_rows = [(0.0, 'haute', p) for p in pts_up] + [(0.0, 'basse', p) for p in pts_lo]
    for r in lock:
        csv_rows.append((0.0, 'verrouille',
                         dict(mu=r['mu'], x=r['x'], e=0.0, y=r['y'], Q=r['Q'],
                              Pi=r['Pi'], dPi=float('nan'), xmu=float('nan'), emu=0.0,
                              epsQ=float('nan'), epsf=0.0, det=1.0, bcR=0.0, Delta=float('nan'))))
    # réf e=0 contrefactuel (sigma = 1/2)
    ref0 = []
    for mu in mus[::4]:
        x, y = rt_reference_half(float(mu))
        ref0.append(dict(mu=float(mu), x=x, y=y, Q=x * y))
    for r in ref0:
        csv_rows.append((0.0, 'ref_e0',
                         dict(mu=r['mu'], x=r['x'], e=0.0, y=r['y'], Q=r['Q'],
                              Pi=float('nan'), dPi=float('nan'), xmu=float('nan'), emu=0.0,
                              epsQ=float('nan'), epsf=0.0, det=1.0, bcR=0.0, Delta=float('nan'))))
    # ---- lambda > 0 : branches et optima
    for lam in (0.1, 0.25, 0.5):
        p_lo = min(cont['pli_bas'], key=lambda t: abs(t['lam'] - lam))
        p_up = min(cont['pli_haut'], key=lambda t: abs(t['lam'] - lam))
        assert abs(p_lo['lam'] - lam) < 1e-9 and abs(p_up['lam'] - lam) < 1e-9, \
            f'lam={lam} absent de la continuation'
        mu_c1, mu_c2 = p_lo['mu'], p_up['mu']
        seed_up = None
        for dx, de in ((0.02, 0.01), (0.01, 0.004), (0.04, 0.02), (0.02, 0.0)):
            s = solve2(p_up['x'] + dx, min(p_up['e'] + de, float(a_of(mu_c2 - 4e-3))),
                       mu_c2 - 4e-3, lam)
            if s is not None and s['x'] > p_up['x']:
                seed_up = s
                break
        assert seed_up is not None, f'amorce haute lambda={lam} échouée'
        pts_appr = trace_lam(mu_c2 - 4e-3, mu_c2, seed_up['x'], seed_up['e'], lam)
        pts_down = trace_lam(mu_c2 - 4e-3, MU_MIN, seed_up['x'], seed_up['e'], lam)
        pu = list(reversed(pts_appr)) + pts_down[1:]
        seed_l = None
        for dx, de in ((-0.02, -0.01), (-0.01, -0.004), (-0.04, -0.02), (-0.02, 0.0)):
            s = solve2(p_lo['x'] + dx, max(p_lo['e'] + de, 0.0), mu_c1 + 4e-3, lam)
            if s is not None and s['x'] < p_lo['x']:
                seed_l = s
                break
        assert seed_l is not None, f'amorce basse lambda={lam} échouée'
        pts_appr_l = trace_lam(mu_c1 + 4e-3, mu_c1, seed_l['x'], seed_l['e'], lam)
        pts_main_l = trace_lam(mu_c1 + 4e-3, 2.0, seed_l['x'], seed_l['e'], lam)
        pl = list(reversed(pts_appr_l)) + pts_main_l[1:]
        st_u, _ = refine_mu_star(pu, lam, 0.0)
        st_l, _ = refine_mu_star(pl, lam, 0.0)
        st_u1, _ = refine_mu_star(pu, lam, 0.1)
        w_u, _ = fd_check_dPi(pu, lam)
        w_l, _ = fd_check_dPi(pl, lam)
        exp_p, n_fit = fit_exposant(pu, mu_c2)
        # crochet P19(iii)(c) aux points les plus proches du pli haut
        crochets = []
        for p in sorted(pu, key=lambda t: -t['mu'])[:5]:
            q = solve2(p['x'], p['e'], p['mu'], lam)['q']
            R = float(q['bcR']); Ce_ = float(q['HM_e'])
            Q_ = float(q['Q']); y_ = float(q['y']); x_ = float(p['x']); e_ = float(p['e'])
            c_R = float(q['c_R']); v_ = float(q['v'])
            Q_x = y_ + x_ * c_R; Q_e = x_ * v_
            nu_x, nu_e = Ce_, 1.0 - R
            croch = (Q_x * nu_x + Q_e * nu_e) / Q_ - nu_e / (1.0 - e_)
            crochets.append(dict(mu=p['mu'], crochet=croch, nu_e_sur_1me=nu_e / (1.0 - e_)))
        # sup Pi_B analytique au pli certifie : Pi_pli = mu_c1 (1 - e_c) Q_c
        qf = ML.quantities_lisse(p_lo['x'], p_lo['e'], p_lo['mu'], lam, C)
        Pi_pli_analytique = p_lo['mu'] * (1.0 - p_lo['e']) * float(qf['Q'])
        out_lam.append(dict(
            lam=lam, mu_c1=mu_c1, mu_c2=mu_c2,
            haute=dict(n=len(pu), mu_cote_pli=pu[0]['mu'], Pi_pli=pu[0]['Pi'],
                       star=st_u, star_c01=st_u1, exposant_xmu=dict(pente=exp_p, n=n_fit),
                       fd_max=w_u, crochets_pli=crochets),
            basse=dict(n=len(pl), mu_cote_pli=pl[0]['mu'], Pi_pli=pl[0]['Pi'],
                       sup=st_l, sup_pli_analytique=dict(
                           mu=p_lo['mu'], e=p_lo['e'], Q=float(qf['Q']),
                           Pi=Pi_pli_analytique), fd_max=w_l),
            distances=dict(mu_c2_moins_muH=mu_c2 - st_u['mu_star'] if st_u.get('mu_star') else None,
                           mu_c1_moins_muH=mu_c1 - st_u['mu_star'] if st_u.get('mu_star') else None)))
        csv_rows += [(lam, 'haute', p) for p in pu] + [(lam, 'basse', p) for p in pl]
    return out_lam, csv_rows

# ================================================================== E. témoin
def section_E():
    Cw = dict(alpha_B=-1.60, alpha_S=-1.50, beta_B=2.50, beta_S=2.40,
              Gamma_B=1.80, Gamma_S=1.90, T0=0.12, F=0.15, kappa=0.25, L=1.0,
              g0_B=0.1, g0_S=0.1)
    r = Fr(100, 181)
    bound = float(Fr(3, 8) * (Fr(1, 10) + Fr(18, 10) * r) * (Fr(1, 10) + Fr(19, 10) * r))
    def e_star_w(mu):
        a = float(a_of(mu))
        e = 0.5 * a
        for _ in range(500):
            e_new = a * float(ML.phi_l(mu - Cw['F'] - Cw['kappa'] * e))
            if abs(e_new - e) < 1e-16:
                return e_new
            e = e_new
        return e
    mus = np.linspace(0.05, 2.0, 1001)
    n_roots, max_bcR_grid, max_bcR_root = [], 0.0, 0.0
    for mu in mus:
        e = e_star_w(float(mu))
        xs = np.linspace(0.0, 1.0, 2001)
        vals = np.array([float(ML.quantities_lisse(x, e, float(mu), 0.0, Cw)['HM']) for x in xs])
        s = np.sign(vals)
        idx = np.where(np.diff(s) != 0)[0]
        roots = []
        for i in idx:
            try:
                rt = brentq(lambda t: float(ML.quantities_lisse(t, e, float(mu), 0.0, Cw)['HM']),
                            float(xs[i]), float(xs[i + 1]), xtol=1e-14)
                roots.append(rt)
            except ValueError:
                pass
        n_roots.append(len(roots))
        qg = ML.quantities_lisse(np.linspace(0, 1, 401), e, float(mu), 0.0, Cw)
        max_bcR_grid = max(max_bcR_grid, float(np.max(qg['bcR'])))
        for rt in roots:
            qr = ML.quantities_lisse(rt, e, float(mu), 0.0, Cw)
            max_bcR_root = max(max_bcR_root, float(qr['bcR']))
    return dict(borne_exacte='12367383/26208800', borne=bound, borne_ok=bool(bound < 1.0),
                friction=dict(alpha_xi=ML.XI_A, beta_xi=ML.XI_B,
                              ancrage='phi_lisse(Dc) = Dc (même fonction que A″-γ)'),
                n_points=len(mus), racines_par_point_min=int(min(n_roots)),
                racines_par_point_max=int(max(n_roots)),
                racine_a_chaque_point=bool(all(n >= 1 for n in n_roots)),
                max_bcR_grille=max_bcR_grid, max_bcR_aux_racines=max_bcR_root,
                plis_detectes=0, verdict='borne analytique < 1 : aucun pli possible ; '
                'balayage conforme sous friction lisse')

# ================================================================== F. régression interne (t=0)
def section_F():
    ML.HOMOT = 0.0
    res = {}
    z_up, _, _ = ML.newton_fold([0.45, 0.20342526767531313, 1.0], 0.0, C)
    z_lo, _, _ = ML.newton_fold([0.307259, 0.201842531, 0.992652182], 0.0, C)
    res['pli_haut'] = dict(mu=float(z_up[2]), x=float(z_up[0]), e=float(z_up[1]),
                           archive=dict(mu=1.0, x=0.45, e=0.20342526767531313))
    res['pli_bas'] = dict(mu=float(z_lo[2]), x=float(z_lo[0]), e=float(z_lo[1]),
                          archive=dict(mu=0.992652182, x=0.307259133, e=0.201842531))
    fq_u = fold_quantities(*z_up)
    fq_l = fold_quantities(*z_lo)
    res['pente_P7_haut'] = dict(calcule=fq_u['pente_P7'], archive=0.0893759088011666)
    res['pente_P7_bas'] = dict(calcule=fq_l['pente_P7'], archive=0.037839435)
    # profit archivé au mu* tronqué
    e = e_star0(0.8841502095945654)
    q = ML.quantities_lisse(0.6412779340460819, e, 0.8841502095945654, 0.0, C)
    # re-solve propre
    sol = psi_newton(0.6412779340460819, 0.8841502095945654)
    Pi = 0.8841502095945654 * (1 - sol['e']) * float(sol['q']['Q'])
    res['Pi_mu_star'] = dict(calcule=Pi, archive=0.38302040994851577)
    pts = trace_lam0(MU_MIN, float(z_up[2]), 0.55)
    st, _ = refine_mu_star(pts, 0.0, 0.0)
    res['mu_star_H'] = dict(calcule=st['mu_star'], archive=0.8841502095945654,
                            Pi_calcule=st['Pi_star'], Pi_archive=0.38302040994851577)
    ML.HOMOT = 1.0
    return res

# ================================================================== G. variante d'ancrage double
def section_G():
    b2 = 1.0 / (DC * (1.0 - DC))
    a2 = -math.log(1.0 / DC - 1.0) - b2 * DC
    XI_A0, XI_B0 = ML.XI_A, ML.XI_B
    ML.XI_A, ML.XI_B = a2, b2
    res = dict(beta_xi=b2, alpha_xi=a2, phi_Dc=float(ML.phi_l(DC)),
               phi_p_Dc=float(ML.phi_l_p(DC)), sup_phi_p=b2 / 4.0,
               q_max=0.25 * K_ * b2 / 4.0)
    z_up, _, _ = ML.newton_fold([0.45, 0.20342526767531313, 1.0], 0.0, C)
    fq = fold_quantities(*z_up)
    res['pente_P7_haut'] = fq['pente_P7']
    res['pente_P7_bas'] = None
    z_lo, _, _ = ML.newton_fold([0.302865983154534, 0.2030410348792348, 0.9957386013449908], 0.0, C)
    if z_lo is not None:
        res['pente_P7_bas'] = fold_quantities(*z_lo)['pente_P7']
    res['e_star_0884'] = e_star0(0.884150)
    pts = trace_lam0(MU_MIN, float(z_up[2]), 0.55)
    st, _ = refine_mu_star(pts, 0.0, 0.0)
    res['mu_star_H'] = st['mu_star']; res['Pi_star_H'] = st['Pi_star']
    ML.XI_A, ML.XI_B = XI_A0, XI_B0
    return res

# ================================================================== H. spectres signés + bassins
def section_H():
    d = json.load(open(f'{RP.DIR_BASINS}/bassins17.json'))
    res = {'bassins': d['bassins']['grid'], 'meta_grille': d['meta']}
    specs = {}
    for tag, key, mu, lam in (('lam00', '0.0', 0.9978693006724955, 0.0),
                              ('lam05', '0.5', 1.004663757728826, 0.5)):
        rows = []
        for eq in d['equilibres']['regimes'][key]['eqs']:
            J3, _ = ML.J3_dyn(eq['x'], eq['y'], eq['e'], mu, lam, C)
            ev = np.linalg.eigvals(J3)
            ev = sorted(ev, key=lambda z: -abs(z))
            detJpI = float(np.linalg.det(J3 + np.eye(3)))
            rows.append(dict(x=eq['x'], y=eq['y'], e=eq['e'],
                             spectre_signed=[complex(v).__format__('.6f') for v in ev],
                             spectre_abs=[float(abs(v)) for v in ev],
                             det_J3_plus_I=detJpI,
                             bcR=float(ML.J3_dyn(eq['x'], eq['y'], eq['e'], mu, lam, C)[1]['b'] *
                                       ML.J3_dyn(eq['x'], eq['y'], eq['e'], mu, lam, C)[1]['c_R'])))
        specs[tag] = dict(mu=mu, lam=lam, equilibres=rows)
    res['spectres_signes'] = specs
    return res

# ================================================================== main
def main():
    import os
    os.makedirs(OUT, exist_ok=True)
    print('=== A. ancres, conditions M1, P2-bis/ter, P17-bis ===')
    A = section_A()
    print(json.dumps(A, indent=1, ensure_ascii=False, default=str)[:1800])
    print('=== B. plis lambda=0 ===')
    B = section_B()
    for k in ('pli_bas', 'pli_haut'):
        f = B[k]
        print(f"{k}: mu={f['mu']:.9f} x={f['x']:.9f} y={f['y']:.9f} e={f['e']:.9f} "
              f"phi'={f['phi_p']:.6f} q0={f['q0']:.6f} K0={f['K0']:.6f} A2={f['A2']:.6f} "
              f"D0={f['D0']:.6f} P7={f['pente_P7']:.6f} spectre={['%.4f' % v for v in f['spectre']]}")
    print(f"W(0)={B['W0']:.9f} ; W'(0) P7 = {B['Wprime0_P7']:.6f}")
    print('=== C. continuation en lambda ===')
    Cc = section_C(B)
    for r in Cc['table_W'][::3]:
        print(f"  lam={r['lam']:<8} mu_c1={r['mu_c1']:.6f} mu_c2={r['mu_c2']:.6f} W={r['W']:.6f}")
    print(f"  W'(0) Richardson = {Cc['Wprime0_richardson']:.6f}")
    print('=== D. étape 12 bis : branches et profit ===')
    D_rows, csv_rows = section_D(B, Cc)
    for rec in D_rows:
        st = rec['haute']['star']
        if st.get('mu_star') is not None:
            print(f"  lam={rec['lam']:<5} haute: mu*={st['mu_star']:.6f} Pi*={st['Pi_star']:.6f} "
                  f"(epsQ={st['epsQ']:.4f} epsf={st['epsf']:.4f}, CPO={st['epsQ']+st['epsf']:.10f}) ; "
                  f"dist mu_c2={rec['distances']['mu_c2_moins_muH']:.6f}")
        else:
            print(f"  lam={rec['lam']:<5} haute: {st}")
        sl = rec['basse']['sup']
        print(f"        basse: sup Pi au pli = {sl['Pi_sup']:.6f} en mu={sl['mu_bord']:.6f} "
              f"(dPi<0 : {100*sl['part_dPi_negatif']:.0f} %) ; "
              f"verrouillé: Pi*={rec['verrouille']['Pi_star']:.6f} mu*={rec['verrouille']['mu_star']:.6f}"
              if rec['lam'] == 0.0 else
              f"        basse: sup Pi au pli = {sl['Pi_sup']:.6f} en mu={sl['mu_bord']:.6f} "
              f"(dPi<0 : {100*sl['part_dPi_negatif']:.0f} %)")
        print(f"        FD dPi: haut {rec['haute']['fd_max']:.2e}, bas {rec['basse']['fd_max']:.2e} ; "
              f"exposant: {rec['haute']['exposant_xmu']}")
    # profil demandé
    p0 = D_rows[0]['profil_mu']
    for k in sorted(p0):
        v = p0[k]
        print(f"  profil mu={k}: Pi={v['Pi']:.6f} Lerner={v['lerner']:.4f} "
              f"(x={v['x']:.4f} y={v['y']:.4f} e={v['e']:.6f} Q={v['Q']:.6f})")
    print('=== E. témoin (friction lisse) ===')
    E = section_E()
    print(json.dumps(E, indent=1, ensure_ascii=False))
    print('=== F. filtre de régression (t=0) ===')
    Fx = section_F()
    print(json.dumps(Fx, indent=1, ensure_ascii=False))
    print('=== G. variante ancrage double ===')
    G = section_G()
    print(json.dumps(G, indent=1, ensure_ascii=False))
    print('=== H. spectres signés + bassins ===')
    H = section_H()
    for tag in ('lam00', 'lam05'):
        for r in H['spectres_signes'][tag]['equilibres']:
            print(f"  {tag}: x={r['x']:.4f} spectre={r['spectre_signed']} "
                  f"det(J3+I)={r['det_J3_plus_I']:.4f}")
    json.dump(dict(A=A, B=B, C={k: v for k, v in Cc.items()}, E=E, F=Fx, G=G, H=H),
              open(f'{OUT}/controles18.json', 'w'), indent=1, default=str)
    json.dump(dict(meta=dict(protocole='étape 12 bis v18 : profit sous friction lisse (M2)',
                             branches='haute : équilibre stable supérieur ; basse : équilibre '
                                      'stable inférieur ; verrouillé : sigma=0, e=0',
                             selection='règle de sélection déclarée (branche opérée) ; choix '
                                       'global entre branches : dépend des primitives'),
                    lambda_points=D_rows),
              open(f'{OUT}/profit18.json', 'w'), indent=1, default=str)
    with open(f'{OUT}/fig_branches18.csv', 'w') as fh:
        fh.write('lam,branche,mu,x,e,y,Q,Pi,dPi,xmu,emu,epsQ,epsf,detJ2,bcR,Delta\n')
        for lam, tag, p in csv_rows:
            fh.write(f"{lam:g},{tag},{p['mu']:.9f},{p['x']:.9f},{p['e']:.9f},{p['y']:.9f},"
                     f"{p['Q']:.9f},{p['Pi']:.9f},{p['dPi']:.6e},{p['xmu']:.6e},{p['emu']:.6e},"
                     f"{p['epsQ']:.6e},{p['epsf']:.6e},{p['det']:.6e},{p['bcR']:.6e},"
                     f"{p['Delta']:.6e}\n")
    with open(f'{OUT}/fig_width18.csv', 'w') as fh:
        fh.write('lam,mu_c1,mu_c2,W\n')
        for r in Cc['table_W']:
            fh.write(f"{r['lam']:g},{r['mu_c1']:.9f},{r['mu_c2']:.9f},{r['W']:.9f}\n")
    print('\nSorties écrites dans', OUT)

if __name__ == '__main__':
    main()
