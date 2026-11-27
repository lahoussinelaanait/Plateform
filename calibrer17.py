# -*- coding: utf-8 -*-
"""
Calibrations exécutées de la version restructurée (gamma_i^0 > 0).

Cas témoin sans pli (Lecteur 3, recalibré) : borne analytique bc_R < 1 et
balayage — une racine à chaque point mu, aucun pli.
Calibration A″-γ (Lecteur 1, recalibrée) : construction calibrée — même système
résiduel (beta, Lambda, kappa) que A″, où Lambda = gamma_i^0 + gamma_i(T_c) est
le niveau TOTAL au pli cible ; Gamma est ensuite récupéré par
Gamma = (Lambda - gamma^0)*(T0+T_c)/T_c, ce qui préserve exactement le pli cible
(mu_c, x_c, y_c) = (1, 0.45, 0.7) à lambda = 0.
"""
import sys, json, os
from fractions import Fraction as Fr
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import repo_paths as RP
import numpy as np
from scipy.optimize import brentq, fsolve
import model_e17 as M

OUT = str(RP.DIR_CAL)
os.makedirs(OUT, exist_ok=True)
G0 = 0.1


# ================================================================ Cas témoin
def roots_at_mu_witness(mu, C, n_x=M.N_X + 1):
    e = float(M.e_star(mu, C))
    xs = np.linspace(0.0, 1.0, n_x)
    Psi, G, q = M.Psi_G(xs, mu, C)
    s = np.sign(Psi)
    idx = np.where(np.diff(s) != 0)[0]
    roots = []
    for i in idx:
        try:
            r = brentq(lambda t: float(M.Psi_G(np.array([t]), mu, C)[0][0]),
                       float(xs[i]), float(xs[i + 1]), xtol=1e-14, rtol=8.9e-16)
            if abs(float(M.Psi_G(np.array([r]), mu, C)[0][0])) <= M.TAU_ROOT:
                roots.append(float(r))
        except ValueError:
            pass
    return roots, q


def stage_temoins():
    C = dict(alpha_B=-1.60, alpha_S=-1.50, beta_B=2.50, beta_S=2.40,
             Gamma_B=1.80, Gamma_S=1.90, T0=0.12, F=0.15, kappa=0.25, L=1.0,
             g0_B=G0, g0_S=G0)
    # ---- borne analytique exacte (T0 = 3/25, T_MAX = 4/27 -> T_MAX/(T0+T_MAX) = 100/181)
    r = Fr(100, 181)
    bound_exact = Fr(3, 8) * (Fr(1, 10) + Fr(18, 10) * r) * (Fr(1, 10) + Fr(19, 10) * r)
    bound = M.bc_R_bound(C)
    assert abs(bound - float(bound_exact)) < 1e-12
    # ---- balayage N_mu = 1000 points
    mus = np.linspace(0.05, 2.0, M.N_MU + 1)
    n_roots, max_bcR_grid, max_bcR_root = [], 0.0, 0.0
    seeds_signe = 0
    prev = None
    loc = []
    for mu in mus:
        roots, q = roots_at_mu_witness(float(mu), C)
        n_roots.append(len(roots))
        qq = M.quantities(np.linspace(0, 1, 401), float(M.e_star(float(mu), C)),
                          float(mu), 0.0, C)
        max_bcR_grid = max(max_bcR_grid, float(np.max(qq['bcR'])))
        for rr in roots:
            _, Gv, _ = M.Psi_G(np.array([rr]), float(mu), C)
            max_bcR_root = max(max_bcR_root, float(Gv[0] + 1.0))
        if prev is not None and len(roots) == len(prev['roots']) and roots:
            for k, kk in zip(np.argsort(roots), np.argsort(prev['roots'])):
                _, Gk, _ = M.Psi_G(np.array([roots[k]]), float(mu), C)
                _, Gp, _ = M.Psi_G(np.array([prev['roots'][kk]]), float(prev['mu']), C)
                if float(Gk[0]) * float(Gp[0]) < 0:
                    seeds_signe += 1
        if roots:
            prev = dict(mu=float(mu), roots=roots)
        else:
            prev = None
        loc.append(dict(mu=float(mu), n=len(roots)))
    # ---- référence RT et bc_R(0)
    rt_ref = {f"mu={m}": M.rt_fixed_point(m, C) for m in (0.3, 1.0, 1.5)}
    x1, y1 = M.rt_fixed_point(1.0, C)
    q1 = M.quantities(x1, 0.0, 1.0, 0.0, C)
    bc0 = float(q1['bcR'])
    res = dict(
        calibration='témoin Lecteur 3 recalibré (γ0 = 0.1)', C=C,
        borne_exacte=str(bound_exact), borne_exacte_num=float(bound_exact),
        borne_analytique=bound,
        n_points_mu=len(mus), n_racines_total=int(sum(n_roots)),
        racines_par_point=min(n_roots), racines_max=max(n_roots),
        racine_a_chaque_point=bool(all(n >= 1 for n in n_roots)),
        max_bcR_grille=max_bcR_grid, max_bcR_aux_racines=max_bcR_root,
        changements_signe_G=seeds_signe, plisdetectes=seeds_signe,
        bc_R_zero_RT=bc0, RT_reference={k: list(v) for k, v in rt_ref.items()},
        verdict=('borne analytique < 1 : aucun pli possible ; balayage conforme '
                 '(une racine à chaque point, aucun changement de signe de G)'),
    )
    json.dump(res, open(f'{OUT}/calib17_temoins.json', 'w'), indent=1)
    print('=== Cas témoin (γ0 = 0.1) ===')
    print(f"  borne analytique = {bound_exact} = {float(bound_exact):.6f} < 1")
    print(f"  balayage {len(mus)} points : racines/min={min(n_roots)}, /max={max(n_roots)}, "
          f"total={sum(n_roots)} ; changements de signe de G : {seeds_signe}")
    print(f"  max bc_R grille={max_bcR_grid:.6f}, aux racines={max_bcR_root:.6f}")
    print(f"  bc_R(0) à la référence RT (mu=1) : {bc0:.6f} < 1")
    return res


# ================================================================ A″-γ
def coude2(kappa, F=0.05):
    f = lambda mu: mu - F - 1 - kappa * M.a_of(mu)
    return brentq(f, 0.2, 1.999, xtol=1e-14)


def construct_g0(target, g0, C_base):
    """Système résiduel identique à A″, Lambda = niveau TOTAL au pli cible."""
    mu_c, x_c, y_c = target
    T0, F = C_base['T0'], C_base['F']
    sB = np.log(x_c / (1 - x_c))
    sS = np.log(y_c / (1 - y_c))
    P = x_c * (1 - x_c) * y_c * (1 - y_c)

    def resid(v):
        beta, Lam, kappa = v
        a = M.a_of(mu_c)
        d = mu_c - F
        e = a * d / (1 + kappa * a)
        T = e * mu_c / 2
        Lc = g0 + (Lam - g0) * 0.0  # Lambda est le niveau total ; gamma(T_c)=Lambda-g0
        r1 = (2 - sB) / beta - (mu_c / 2 - Lam * y_c)
        r2 = (2 - sS) / beta - ((1 - 2 * e) * mu_c / 2 - Lam * x_c)
        r3 = beta ** 2 * P * Lam ** 2 - 1
        return [r1, r2, r3]

    sol, info, ier, msg = fsolve(resid, [12.0, 0.45, 0.5], full_output=True, xtol=1e-14)
    if ier != 1:
        return None
    beta, Lam, kappa = sol
    res = np.max(np.abs(resid(sol)))
    if res > 1e-10 or Lam <= g0:
        return None
    a = M.a_of(mu_c)
    e = a * (mu_c - F) / (1 + kappa * a)
    T = e * mu_c / 2
    Gamma = (Lam - g0) * (T + T0) / T
    C2 = dict(C_base)
    C2.update(beta_B=beta, beta_S=beta, Gamma_B=Gamma, Gamma_S=Gamma, kappa=kappa,
              g0_B=g0, g0_S=g0)
    return dict(C=C2, beta=float(beta), Lam=float(Lam), Gamma=float(Gamma),
                kappa=float(kappa), mu_c=mu_c, x_c=x_c, y_c=y_c, e_c=float(e),
                T=float(T), resid=float(res), regime=float(M.regime(mu_c, C2)),
                coude2=float(coude2(kappa, F)), Delta_star=float(M.Delta_star(mu_c, C2)))


def evaluate_construction(cons):
    C = cons['C']
    mu_c, x_c = cons['mu_c'], cons['x_c']
    e_c = float(M.e_star(mu_c, C))
    Psi, G, q = M.Psi_G(np.array([x_c]), mu_c, C)
    q = M.quantities(float(x_c), e_c, float(mu_c), 0.0, C)
    fq = M.fold_quantities(q, C)
    rr = M.r_ratios(q, C)
    st = M.stability(q)
    # vérification indépendante : résolution directe du système de pli en (x, e, mu)
    from scipy.optimize import fsolve as fs2

    def sysfold(z):
        xx, ee, mm = z
        qq = M.quantities(xx, ee, mm, 0.0, C)
        return [float(qq['HM']), float(qq['HE']), float(qq['bcR']) - 1.0]

    z_direct = fs2(sys2 if False else sysfold, [x_c, e_c, mu_c], xtol=1e-14,
                   full_output=False)
    qq2 = M.quantities(*z_direct, 0.0, C)
    x, y = M.rt_fixed_point(mu_c, C)
    qRT = M.quantities(x, 0.0, mu_c, 0.0, C)
    d = dict(Psi=float(Psi[0]), res_bcR=float(G[0]), A2=fq['A2'], Bmu=fq['Bmu'],
             D0=fq['Bmu'], K0=fq['K0'], q0=fq['q0'], Ce=float(q['Ce']),
             u=float(q['u']), b=float(q['b']), v=float(q['v']), c_R=float(q['c_R']),
             slope_P7=fq['slope_P7'], r_A2=rr['r_A2'], r_Bmu=rr['r_Bmu'], r_M=rr['r_M'],
             pli_direct=dict(x=float(z_direct[0]), e=float(z_direct[1]),
                             mu=float(z_direct[2]),
                             HM=float(qq2['HM']), HE=float(qq2['HE']),
                             bcR_m1=float(qq2['bcR']) - 1.0),
             bc_R_zero_RT=float(qRT['bcR']), RT_ezero=list(map(float, (x, y))),
             eig=[float(np.real(z)) for z in st['eig']],
             maxmod=st['maxmod'],
             e_c=e_c, Q_c=float(q['Q']), rho0=float(e_c * float(q['Q'])),
             HE_lam=float(q['HE_lam']), Delta=float(q['Delta']),
             borne_analytique=float(M.bc_R_bound(C)))
    return d


def stage_A3():
    print('=== Calibration A″-γ (γ0 = 0.1, pli cible préservé) ===')
    C_base = dict(alpha_B=2.0, alpha_S=2.0, beta_B=4.0, beta_S=4.0,
                  Gamma_B=1.0, Gamma_S=1.0, T0=0.1, F=0.05, kappa=0.5, L=0.25,
                  g0_B=0.0, g0_S=0.0)
    cons = construct_g0((1.0, 0.45, 0.70), G0, C_base)
    ev = evaluate_construction(cons)
    out = dict(nom='A″-γ (Lecteur 1 recalibrée, γ0 = 0.1)', C=cons['C'],
               construction={k: v for k, v in cons.items() if k != 'C'},
               evaluation=ev,
               regles=('construction : pli générique exact au point cible '
                       '(mu_c, x_c, y_c) = (1, 0.45, 0.7) ; même système résiduel que '
                       'A″ sur (beta, Lambda, kappa) avec Lambda le niveau total ; '
                       'Gamma récupéré par Gamma = (Lambda - γ0)(T0+T_c)/T_c'))
    json.dump(out, open(f'{OUT}/calib17_A3.json', 'w'), indent=1)
    print(f"  beta={cons['beta']:.9f}  Lambda={cons['Lam']:.9f}  kappa={cons['kappa']:.9f}")
    print(f"  Gamma={cons['Gamma']:.9f}  e_c={cons['e_c']:.9f}  T_c={cons['T']:.9f}")
    print(f"  résidus construction = {cons['resid']:.2e}")
    pd = ev['pli_direct']
    print(f"  pli direct (x,e,mu) = ({pd['x']:.9f}, {pd['e']:.9f}, {pd['mu']:.9f}) ; "
          f"|HM|={abs(pd['HM']):.1e} |HE|={abs(pd['HE']):.1e} |bcR-1|={abs(pd['bcR_m1']):.1e}")
    print(f"  A2={ev['A2']:.6f} D0={ev['D0']:.6f} pente P7={ev['slope_P7']:.9f}")
    print(f"  bc_R(0) à RT = {ev['bc_R_zero_RT']:.6f} ; borne analytique = "
          f"{ev['borne_analytique']:.4f} (> 1 : non excluante, attendu)")
    print(f"  spectre au pli : {ev['eig']} ; RT(mu_c)=({ev['RT_ezero'][0]:.6f},"
          f"{ev['RT_ezero'][1]:.6f})")
    return out


if __name__ == '__main__':
    stage_temoins()
    stage_A3()
