# -*- coding: utf-8 -*-
"""
Protocole de la note modificative v17-ext — régularité globale, bassins
d'attraction et configurations économiques (friction logistique lisse ancrée).

Étapes :
  B0  contrôles de dérivées de la vue lisse (différences finies) ;
  B1  ancres : phi_lisse(Dc) = Dc, phi'(Dc), sup phi', pli cible exact (bc_R = 1) ;
  B2  plis mu_c1/mu_c2 sous friction lisse à lambda = 0 (homotopie depuis la
      Table 3) puis continuation en lambda jusqu'à 0,5 ; fenêtre W(lambda) ;
  B3  équilibres au milieu de fenêtre, spectres de J3 (hyperbolicité, comptage
      stable/instable), vecteurs propres gauches w_u, cycles-2 (attracteur mixte
      et cycles-selle), vérification de la structure produit à lambda = 0 ;
  B4  exploration des bassins : grille 25 x 25 x 15 = 9 375 CI par régime,
      pourcentages, règle quadrants exacte à lambda = 0, coupes fines e0 = e_selle
      pour la Figure M1, sensibilité à e0 à lambda = 0,5.

Sorties : out17/bassins17.json, out17/fig_M1_{lam0,lam05}.csv
"""
import sys, json, csv, os
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import repo_paths as RP
import numpy as np
from scipy.optimize import brentq
import modele17_lisse as ML

OUT = str(RP.DIR_BASINS)
os.makedirs(OUT, exist_ok=True)
TOL = 1e-9
T_MAX = 60000
BLOC = 200


# --------------------------------------------------------------- B0 : FD
def b0_controles(C):
    rng = np.random.default_rng(17)
    x, e, mu, lam = 0.52, 0.19, 1.004, 0.37
    q = ML.quantities_lisse(x, e, mu, lam, C)
    h = 1e-6
    FD = {}

    def Q(xx, ee, mm, ll=lam):
        return ML.quantities_lisse(xx, ee, mm, ll, C)

    def fd1(f, x0):
        return (f(x0 + h) - f(x0 - h)) / (2 * h)

    def fd2(f, x0):
        return (f(x0 + h) - 2 * f(x0) + f(x0 - h)) / h ** 2

    FD['HE_x'] = abs(fd1(lambda t: float(Q(t, e, mu)['HE']), x) - float(q['HE_x']))
    FD['HE_e'] = abs(fd1(lambda t: float(Q(x, t, mu)['HE']), e) - float(q['HE_e']))
    FD['HE_mu'] = abs(fd1(lambda t: float(Q(x, e, t)['HE']), mu) - float(q['HE_mu']))
    FD['HE_xx'] = abs(fd2(lambda t: float(Q(t, e, mu)['HE']), x) - float(q['HE_xx']))
    FD['HE_ee'] = abs(fd2(lambda t: float(Q(x, t, mu)['HE']), e) - float(q['HE_ee']))
    FD['HE_xe'] = abs((float(Q(x + h, e + h, mu)['HE']) - float(Q(x + h, e - h, mu)['HE'])
                       - float(Q(x - h, e + h, mu)['HE']) + float(Q(x - h, e - h, mu)['HE']))
                      / (4 * h * h) - float(q['HE_xe']))
    FD['HE_emu'] = abs((float(Q(x, e + h, mu + h)['HE']) - float(Q(x, e + h, mu - h)['HE'])
                        - float(Q(x, e - h, mu + h)['HE']) + float(Q(x, e - h, mu - h)['HE']))
                       / (4 * h * h) - float(q['HE_emu']))
    FD['HE_xmu'] = abs((float(Q(x + h, e, mu + h)['HE']) - float(Q(x + h, e, mu - h)['HE'])
                        - float(Q(x - h, e, mu + h)['HE']) + float(Q(x - h, e, mu - h)['HE']))
                       / (4 * h * h) - float(q['HE_xmu']))
    FD['Phi_mu'] = abs(fd1(lambda t: float(Q(x, e, t)['Phi']), mu) - float(q['Phi_mu']))
    FD['Phi_x'] = abs(fd1(lambda t: float(Q(t, e, mu)['Phi']), x) - float(q['Phi_x']))
    FD['Phi_e'] = abs(fd1(lambda t: float(Q(x, t, mu)['Phi']), e) - float(q['Phi_e']))
    FD['HE_lam'] = abs(fd1(lambda t: float(Q(x, e, mu, t)['HE']), lam) - float(q['HE_lam']))
    # carte dynamique vs vue statique à l'équilibre composé
    _, y_comp, _ = ML.dyn_step(x, 0.0, e, mu, lam, C)
    FD['RS_compose'] = abs(y_comp - float(q['y']))
    print('--- B0 contrôles FD (vue lisse) : max = %.3e' % max(FD.values()))
    return FD


# --------------------------------------------------------------- B1 : ancres
def b1_ancres(C):
    s = float(ML.phi_l(ML.DC))
    sp_dc = float(ML.phi_l_p(ML.DC))
    sp_max = ML.XI_B / 4.0
    e_c = 0.25 * ML.DC
    q = ML.quantities_lisse(0.45, e_c, 1.0, 0.0, C)
    res = dict(xi_a=float(ML.XI_A), xi_b=ML.XI_B, Delta_c=ML.DC,
               phi_Dc=s, ecart_ancre=abs(s - ML.DC),
               phi_p_Dc=sp_dc, sup_phi_p=sp_max,
               e_c=e_c, HM_pli=float(q['HM']), HE_pli=float(q['HE']),
               Phi_pli=float(q['Phi']), bcR_pli=float(q['bcR']),
               b_pli=float(q['b']), cR_pli=float(q['c_R']),
               u_pli=float(q['u']), v_pli=float(q['v']), Ce_pli=float(q['Ce']))
    print('--- B1 ancres : phi(Dc)-Dc = %.2e ; phi\'(Dc) = %.6f ; pli cible : '
          'HM=%.2e HE=%.2e Phi=%.2e bcR-1=%.2e' %
          (res['ecart_ancre'], sp_dc, res['HM_pli'], res['HE_pli'],
           res['Phi_pli'], res['bcR_pli'] - 1.0))
    return res


# --------------------------------------------------------------- B2 : plis lisses
def b2_plis(C):
    global ML
    rows = {}
    # -- lambda = 0 : homotopie t: 0 -> 1 depuis le pli bas tronqué de la Table 3
    folds_lam0 = sorted([f for f in json.load(open(f'{RP.DIR_BASINS}/folds17_lam0.json'))['folds']
                         if f['certifie']], key=lambda f: f['mu'])
    f0 = folds_lam0[0]
    seed = [f0['x'], f0['e'], f0['mu']]
    for t in [0.0, 0.25, 0.5, 0.75, 1.0]:
        ML.HOMOT = t
        if t == 0.0:
            z = np.array(seed)
        else:
            z, it, fn = ML.newton_fold(z, 0.0, C)
            if z is None:
                raise RuntimeError('homotopie échouée à t=%s' % t)
        if t == 1.0:
            mu_c1_l0 = dict(x=float(z[0]), e=float(z[1]), mu=float(z[2]), it=it, Fnorm=fn)
    # pli supérieur : cible exacte (1, e_c, 1) — polissage Newton pour confirmation
    ML.HOMOT = 1.0
    z2, it2, fn2 = ML.newton_fold([0.45, 0.25 * ML.DC, 1.0], 0.0, C)
    mu_c2_l0 = dict(x=float(z2[0]), e=float(z2[1]), mu=float(z2[2]), it=it2, Fnorm=fn2)
    rows['lam0'] = dict(mu_c1=mu_c1_l0, mu_c2=mu_c2_l0,
                        W0=mu_c2_l0['mu'] - mu_c1_l0['mu'])
    print('--- B2 lambda=0 : mu_c1 = %.9f (x=%.9f, e=%.9f) ; mu_c2 = %.9f ; W0 = %.9f'
          % (mu_c1_l0['mu'], mu_c1_l0['x'], mu_c1_l0['e'], mu_c2_l0['mu'], rows['lam0']['W0']))

    # -- continuation en lambda des deux plis, pas 0.01, jusqu'à 0.5
    curves = {1: [dict(lam=0.0, **{k: mu_c1_l0[k] for k in ('x', 'e', 'mu')})],
              2: [dict(lam=0.0, **{k: mu_c2_l0[k] for k in ('x', 'e', 'mu')})]}
    lams = np.arange(0.01, 0.5001, 0.01)
    for lam in lams:
        for k in (1, 2):
            prev = curves[k][-1]
            z, it, fn = ML.newton_fold([prev['x'], prev['e'], prev['mu']], float(lam), C)
            if z is None:
                z, it, fn = ML.newton_fold([prev['x'], prev['e'] * 1.02, prev['mu'] + 1e-4],
                                           float(lam), C)
            if z is None:
                raise RuntimeError('continuation pli %d échouée à lambda=%.2f' % (k, lam))
            curves[k].append(dict(lam=float(lam), x=float(z[0]), e=float(z[1]),
                                  mu=float(z[2]), it=it, Fnorm=fn))
    rows['continuation'] = {str(k): curves[k] for k in (1, 2)}
    mu_c1_05 = curves[1][-1]['mu']
    mu_c2_05 = curves[2][-1]['mu']
    rows['lam05'] = dict(mu_c1=mu_c1_05, mu_c2=mu_c2_05, W=mu_c2_05 - mu_c1_05)
    print('--- B2 lambda=0.5 : mu_c1 = %.9f ; mu_c2 = %.9f ; W = %.9f (rapport %.3f)'
          % (mu_c1_05, mu_c2_05, rows['lam05']['W'],
             rows['lam05']['W'] / rows['lam0']['W0']))
    return rows


# --------------------------------------------------------------- B3 : équilibres, J3, cycles
def equilibria_lambda0(mu, C):
    """À lambda=0 : e* (1D exact) puis toutes les racines de la composition f."""
    g = lambda e: ML.a_of(mu) * float(ML.phi_l(mu - C['F'] - C['kappa'] * e)) - e
    e_star = brentq(g, 1e-9, ML.a_of(mu) * 0.999, xtol=1e-15)
    xs = np.linspace(1e-6, 1 - 1e-6, 4001)

    def comp(x):
        _, yy, _ = ML.dyn_step(x, 0.0, e_star, mu, 0.0, C)
        xb, _, _ = ML.dyn_step(0.0, yy, e_star, mu, 0.0, C)
        return xb - x

    vals = np.array([comp(t) for t in xs])
    roots = []
    for i in np.where(np.diff(np.sign(vals)) != 0)[0]:
        r = brentq(comp, xs[i], xs[i + 1], xtol=1e-15)
        roots.append(r)
    eqs = []
    for x in roots:
        _, y, _ = ML.dyn_step(x, 0.0, e_star, mu, 0.0, C)
        eqs.append(dict(x=float(x), y=float(y), e=float(e_star)))
    eqs.sort(key=lambda d: d['x'])
    return eqs


def equilibria_lambda05(mu, lam, C):
    """Newton 3D depuis un semis de graines ; regroupement."""
    roots = []
    for x0 in (0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.75, 0.9):
        for y0 in (0.2, 0.35, 0.5, 0.65, 0.8, 0.95):
            for e0 in (0.05, 0.15, 0.24):
                z, it = ML.newton_eq3((x0, y0, e0), mu, lam, C)
                if z is not None:
                    if all(np.max(np.abs(z - np.array(r['z']))) > 1e-7 for r in roots):
                        roots.append(dict(z=[float(t) for t in z], it=it))
    roots.sort(key=lambda d: d['z'][0])
    return roots


def b3_equilibres(C, folds):
    out = {}
    regimes = {}
    mus_mid = {}
    mus_mid[0.0] = 0.5 * (folds['lam0']['mu_c1']['mu'] + folds['lam0']['mu_c2']['mu'])
    mus_mid[0.5] = 0.5 * (folds['lam05']['mu_c1'] + folds['lam05']['mu_c2'])
    out['mu_mid'] = {str(k): v for k, v in mus_mid.items()}
    for lam, mu in mus_mid.items():
        if lam == 0.0:
            eqs = equilibria_lambda0(mu, C)
        else:
            eqs = [dict(x=r['z'][0], y=r['z'][1], e=r['z'][2])
                   for r in equilibria_lambda05(mu, 0.5, C)]
        assert len(eqs) == 3, (lam, mu, eqs)
        XB, XS, XH = eqs
        rec = dict(mu=mu, lam=lam, eqs=eqs, J3={}, eig={}, wgauche={}, cycles={})
        for nom, eq in zip(('XB', 'XS', 'XH'), eqs):
            J3, comp = ML.J3_dyn(eq['x'], eq['y'], eq['e'], mu, lam, C)
            ev, VD = np.linalg.eig(J3)
            evL, VL = np.linalg.eig(J3.T)
            n_un, n_st = int(np.sum(np.abs(ev) > 1)), int(np.sum(np.abs(ev) < 1))
            rec['J3'][nom] = J3.tolist()
            rec.setdefault('J3comp', {})[nom] = comp
            rec['eig'][nom] = dict(re=[float(z.real) for z in ev],
                                   im=[float(z.imag) for z in ev],
                                   mod=[float(abs(z)) for z in ev],
                                   n_instable=n_un, n_stable=n_st,
                                   hyperbolique=bool(np.all(np.abs(ev) != 1.0)))
            wg = {}
            for i, nu in enumerate(evL):
                w = VL[:, i]
                if abs(w[2]) > 1e-12:
                    w = w * np.sign(w[2]) / np.linalg.norm(w)
                else:
                    w = w / np.linalg.norm(w)
                wg[str(i)] = dict(nu_re=float(nu.real), nu_im=float(nu.imag),
                                  mod=float(abs(nu)),
                                  w=[float(np.real(t)) for t in w])
            rec['wgauche'][nom] = wg
        # cycles : attracteur mixte et cycles-selle (exactement vrais à lambda=0)
        xB, yB, eB = XB['x'], XB['y'], XB['e']
        xS, yS, eS = XS['x'], XS['y'], XS['e']
        xH, yH, eH = XH['x'], XH['y'], XH['e']
        rec['cycles']['mixte_P1'] = [xH, yB]
        rec['cycles']['mixte_P2'] = [xB, yH]
        rec['cycles']['selle_P1'] = [xS, yB]
        rec['cycles']['selle_P2'] = [xB, yS]
        rec['cycles']['selleH_P1'] = [xS, yH]
        rec['cycles']['selleH_P2'] = [xH, yS]
        if lam == 0.0:
            # multiplicateurs de T^2 des trois 2-cycles (produits de gains croisés)
            def bg(yv):   # gain acheteur b au niveau y
                _, _, _ = None, None, None
                tau = mu / 2.0
                T = eB * tau
                gB = C['g0_B'] + C['Gamma_B'] * T / (C['T0'] + T)
                zB = tau - gB * yv
                dB = 1.0 / (1.0 + np.exp(-(C['alpha_B'] - C['beta_B'] * zB)))
                return C['beta_B'] * dB * (1 - dB) * gB

            def cRg(xv):  # gain vendeur c_R au niveau x
                tau = mu / 2.0
                T = eB * tau
                gS = C['g0_S'] + C['Gamma_S'] * T / (C['T0'] + T)
                zS = (1 - 2 * eB) * tau - gS * xv
                dS = 1.0 / (1.0 + np.exp(-(C['alpha_S'] - C['beta_S'] * zS)))
                return C['beta_S'] * dS * (1 - dS) * gS

            rec['cycles']['mult_T2_mixte'] = [bg(yH) * cRg(xH), cRg(xB) * bg(yB)]
            rec['cycles']['mult_T2_selle'] = [bg(yS) * cRg(xS), cRg(xB) * bg(yB)]
            rec['cycles']['mult_T2_selleH'] = [bg(yS) * cRg(xS), cRg(xH) * bg(yH)]
            rec['quadrants'] = dict(x_selle=xS, y_selle=yS)
        regimes[str(lam)] = rec
        print('--- B3 lambda=%.1f mu=%.6f : XB=(%.6f, %.6f, %.6f) XS=(%.6f, %.6f, %.6f) '
              'XH=(%.6f, %.6f, %.6f)' % (lam, mu, xB, yB, eB, xS, yS, eS, xH, yH, eH))
        for nom in ('XB', 'XS', 'XH'):
            d = rec['eig'][nom]
            print('    %s : spectre = %s ; %d stable / %d instable ; hyperbolique=%s'
                  % (nom, np.round(d['mod'], 6), d['n_stable'], d['n_instable'],
                     d['hyperbolique']))
        if lam == 0.0:
            print('    cycles T2 : mixte %s ; selle %s ; selleH %s' %
                  (np.round(rec['cycles']['mult_T2_mixte'], 6),
                   np.round(rec['cycles']['mult_T2_selle'], 6),
                   np.round(rec['cycles']['mult_T2_selleH'], 6)))
    out['regimes'] = regimes
    return out


def newton_cycle2(z0, mu, lam, C, tol=1e-13, it_max=100):
    """Newton 6D sur G(z) = (T(z1) - z2, T(z2) - z1) : cycle de période 2 de la
    carte (M1), z = (x1, y1, e1, x2, y2, e2). Jacobienne par différences finies."""
    z = np.array(z0, dtype=float)

    def G(zz):
        z1, z2 = zz[:3], zz[3:]
        a1 = np.array(ML.dyn_step(z1[0], z1[1], z1[2], mu, lam, C))
        a2 = np.array(ML.dyn_step(z2[0], z2[1], z2[2], mu, lam, C))
        return np.concatenate([a1 - z2, a2 - z1])

    for it in range(it_max):
        g = G(z)
        if np.max(np.abs(g)) < tol:
            return z, it
        J = np.zeros((6, 6))
        h = 1e-7
        for j in range(6):
            zp = z.copy()
            zp[j] += h
            J[:, j] = (G(zp) - g) / h
        try:
            d = np.linalg.solve(J, -g)
        except np.linalg.LinAlgError:
            return None, it
        z = z + d
        if not (0 < z[0] < 1 and 0 < z[1] < 1 and 0 < z[2] < ML.a_of(mu)
                and 0 < z[3] < 1 and 0 < z[4] < 1 and 0 < z[5] < ML.a_of(mu)):
            return None, it
    if np.max(np.abs(G(z))) < 1e-9:
        return z, it_max
    return None, it_max


def multipliers_cycle2(z, mu, lam, C):
    """Multiplicateurs de T^2 au cycle (produit des jacobiennes ponctuelles 3x3)."""
    z1, z2 = z[:3], z[3:]
    J1, _ = ML.J3_dyn(z1[0], z1[1], z1[2], mu, lam, C)
    J2, _ = ML.J3_dyn(z2[0], z2[1], z2[2], mu, lam, C)
    ev = np.linalg.eigvals(J2 @ J1)
    return ev, J1, J2


def find_cycle2_mixte(mu, lam, C, eqs):
    """Cycle-2 attracteur issu du croisement (xH, yB) <-> (xB, yH) : à lambda=0 il
    est exact ; à lambda>0 il se déforme (Newton 6D depuis le croisement)."""
    XB, XS, XH = eqs
    e0 = 0.5 * (XB['e'] + XH['e'])
    seeds = ([XH['x'], XB['y'], e0, XB['x'], XH['y'], e0]
             if lam > 0 else
             [XH['x'], XB['y'], XS['e'], XB['x'], XH['y'], XS['e']])
    z, it = newton_cycle2(seeds, mu, lam, C)
    if z is None:
        return None
    ev, J1, J2 = multipliers_cycle2(z, mu, lam, C)
    return dict(P1=[float(t) for t in z[:3]], P2=[float(t) for t in z[3:]],
                it=it, mult=[float(abs(t)) for t in ev],
                mult_re=[float(np.real(t)) for t in ev])


# --------------------------------------------------------------- B4 : bassins
def classify_grid(mu, lam, C, targets, x0s, y0s, e0s, t_max=T_MAX, tol=TOL):
    """Classification vectorisée de toutes les CI (x0s x y0s x e0s).
    targets : liste [(label, (x, y)), ...] — plusieurs cibles peuvent partager un
    label (les deux points du cycle). Renvoie labels (codes) et n_iter."""
    X0, Y0, E0 = np.meshgrid(x0s, y0s, e0s, indexing='ij')
    x = X0.ravel().copy()
    y = Y0.ravel().copy()
    e = E0.ravel().copy()
    n = x.size
    lab = np.full(n, -1, dtype=np.int8)
    labels = sorted(set(t[0] for t in targets))
    lab_codes = {k: i for i, k in enumerate(labels)}
    T = np.array([t[1] for t in targets])
    T_lab = np.array([lab_codes[t[0]] for t in targets])
    reste = np.arange(n)
    nit = np.zeros(n)
    t = 0
    while reste.size and t < t_max:
        xb, yb, en = ML.dyn_step(x[reste], y[reste], e[reste], mu, lam, C)
        x[reste], y[reste], e[reste] = xb, yb, en
        t += 1
        dx = np.abs(xb[:, None] - T[None, :, 0])
        dy = np.abs(yb[:, None] - T[None, :, 1])
        close = (dx < tol) & (dy < tol)
        hit = close.any(axis=1)
        if hit.any():
            idx = reste[hit]
            first = close[hit].argmax(axis=1)
            lab[idx] = T_lab[first]
            reste = reste[~hit]
            nit[idx] = t
    if reste.size:
        # non classés à T_max : cible la plus proche au dernier itéré
        dx = np.abs(x[reste][:, None] - T[None, :, 0])
        dy = np.abs(y[reste][:, None] - T[None, :, 1])
        lab[reste] = T_lab[(dx + dy).argmin(axis=1)]
        nit[reste] = t_max
    return lab.reshape(X0.shape), nit.reshape(X0.shape), t


def b4_bassins(C, b3):
    out = {}
    grid_report = {}
    for lam_s, rec in b3['regimes'].items():
        lam = float(lam_s)
        mu = rec['mu']
        XB, XS, XH = rec['eqs']
        xB, yB, eB = XB['x'], XB['y'], XB['e']
        xS, yS, eS = XS['x'], XS['y'], XS['e']
        xH, yH, eH = XH['x'], XH['y'], XH['e']
        cyc = find_cycle2_mixte(mu, lam, C, rec['eqs'])
        rec['cycle_mixte_num'] = cyc
        if cyc is not None:
            print('--- B4 cycle-2 mixte (lambda=%.1f) : P1=(%.6f, %.6f, %.6f) '
                  'P2=(%.6f, %.6f, %.6f) ; |mult T2| = %s'
                  % (lam, cyc['P1'][0], cyc['P1'][1], cyc['P1'][2],
                     cyc['P2'][0], cyc['P2'][1], cyc['P2'][2],
                     np.round(cyc['mult'], 6)))
            cible_cyc = [tuple(cyc['P1'][:2]), tuple(cyc['P2'][:2])]
        else:
            cible_cyc = [(xB, yH), (xH, yB)]
        targets = [('bas', (xB, yB)), ('haut', (xH, yH)),
                   ('cycle', cible_cyc[0]), ('cycle', cible_cyc[1])]
        x0s = np.linspace(0.0, 1.0, 25)
        y0s = np.linspace(0.0, 1.0, 25)
        e0s = np.linspace(0.0, float(ML.a_of(mu)), 15)
        lab, nit, t_used = classify_grid(mu, lam, C, targets, x0s, y0s, e0s)
        n = lab.size
        # codes : tri alphabétique des labels -> bas=0, cycle=1, haut=2
        pct = {'bas': float(100.0 * np.mean(lab.ravel() == 0)),
               'cycle': float(100.0 * np.mean(lab.ravel() == 1)),
               'haut': float(100.0 * np.mean(lab.ravel() == 2))}
        n_force = int(np.sum(nit == T_MAX))
        grid_report[lam_s] = dict(pct=pct, n=n, cibles_cycle=cible_cyc,
                                  t_max_utilise=t_used,
                                  nit_max=float(nit.max()), nit_mean=float(nit.mean()),
                                  n_force_classifies=n_force)
        print('--- B4 lambda=%.1f mu=%.6f (grille 25x25x15) : %s ; iter max %.0f ; '
              'reclassés à T_max : %d'
              % (lam, mu, {k: round(v, 2) for k, v in pct.items()}, nit.max(), n_force))
        if lam == 0.0:
            # structure produit TRANCHÉE PAR TRANCHE (Prop. M2 de la note) :
            # à e0 fixé, la séquence e_t(e0) est la même pour toute CI et la
            # dynamique (x,y) est le produit de deux applications croissantes ;
            # les bassins sont donc des quadrants, de frontières x_b(e0), y_b(e0).
            x0g, y0g = np.meshgrid(x0s, y0s, indexing='ij')
            bornes = []
            accords = []
            for k in range(len(e0s)):
                sl = lab[:, :, k]
                pts_b = sl == 0
                pts_h = sl == 2
                if pts_b.any() and pts_h.any():
                    xb_e0 = float(x0g[pts_b].max())
                    yb_e0 = float(y0g[pts_b].max())
                    xh_e0 = float(x0g[pts_h].min())
                    yh_e0 = float(y0g[pts_h].min())
                    lab_q = np.where((x0g < xb_e0) & (y0g < yb_e0), 0,
                                     np.where((x0g > xh_e0) & (y0g > yh_e0), 2, 1))
                    accords.append(float(100.0 * np.mean(lab_q == sl)))
                else:
                    xb_e0 = yb_e0 = xh_e0 = yh_e0 = None
                    accords.append(None)
                bornes.append(dict(e0=float(e0s[k]), x_b=xb_e0, y_b=yb_e0,
                                   x_h=xh_e0, y_h=yh_e0))
            grid_report[lam_s]['bornes_par_e0'] = bornes
            grid_report[lam_s]['accord_quadrants_par_tranche'] = accords
            # tranche de référence e0 = e_selle : frontières = (x_selle, y_selle)
            k_ref = int(np.argmin(np.abs(e0s - eS)))
            grid_report[lam_s]['tranche_reference'] = dict(
                e0=float(e0s[k_ref]), x_b=bornes[k_ref]['x_b'], y_b=bornes[k_ref]['y_b'],
                x_selle=xS, y_selle=yS,
                ecart_x=abs(bornes[k_ref]['x_b'] - xS) if bornes[k_ref]['x_b'] else None,
                ecart_y=abs(bornes[k_ref]['y_b'] - yS) if bornes[k_ref]['y_b'] else None)
            print('    quadrants par tranche : accord min %.1f %% ; tranche e0=e* : '
                  'frontières (%.4f, %.4f) vs selle (%.4f, %.4f)'
                  % (min(a for a in accords if a is not None),
                     bornes[k_ref]['x_b'] or -1, bornes[k_ref]['y_b'] or -1, xS, yS))
            print('    courbe x_b(e0) : %s' %
                  ['%.3f' % b['x_b'] if b['x_b'] is not None else '—' for b in bornes])
            print('    courbe y_b(e0) : %s' %
                  ['%.3f' % b['y_b'] if b['y_b'] is not None else '—' for b in bornes])
        # coupe fine à e0 = e_selle pour la Figure M1
        nf = 480
        xf = np.linspace(0.0, 1.0, nf)
        yf = np.linspace(0.0, 1.0, nf)
        lab_f, nit_f, _ = classify_grid(mu, lam, C, targets, xf, yf, np.array([eS]),
                                        t_max=T_MAX)
        np.savetxt(f'{OUT}/fig_M1_lam{str(lam).replace(".", "")}.csv',
                   lab_f[:, :, 0], fmt='%d', delimiter=',')
        grid_report[lam_s]['coupe_fine_force'] = int(np.sum(nit_f == T_MAX))
        if lam > 0.0:
            # seuils effectifs de la séparatrice dans la coupe : par ligne y
            b_haut_rows = []
            for jy in range(nf):
                row = lab_f[:, jy, 0]
                idx_h = np.where(row == 2)[0]
                b_haut_rows.append(float(xf[idx_h.min()]) if idx_h.size else np.nan)
            b_haut_rows = np.array(b_haut_rows)
            ok = ~np.isnan(b_haut_rows)
            grid_report[lam_s]['seuil_x_min_haut'] = dict(
                min=float(np.nanmin(b_haut_rows[ok])) if ok.any() else None,
                max=float(np.nanmax(b_haut_rows[ok])) if ok.any() else None,
                mediane=float(np.nanmedian(b_haut_rows[ok])) if ok.any() else None)
            b_bas_rows = []
            for jy in range(nf):
                row = lab_f[:, jy, 0]
                idx_b = np.where(row == 0)[0]
                b_bas_rows.append(float(xf[idx_b.max()]) if idx_b.size else np.nan)
            b_bas_rows = np.array(b_bas_rows)
            okb = ~np.isnan(b_bas_rows)
            grid_report[lam_s]['seuil_x_max_bas'] = dict(
                min=float(np.nanmin(b_bas_rows[okb])) if okb.any() else None,
                max=float(np.nanmax(b_bas_rows[okb])) if okb.any() else None,
                mediane=float(np.nanmedian(b_bas_rows[okb])) if okb.any() else None)
        # sensibilité à e0 (tranches) : codes 0=bas, 1=cycle, 2=haut
        pct_e = np.array([[100.0 * np.mean(lab[:, :, k] == i) for k in range(15)]
                          for i in range(3)])
        grid_report[lam_s]['pct_par_e0'] = pct_e.tolist()
        out['grid'] = grid_report
    # vérification ciblée du cycle-2 : orbite depuis (xH, yB)
    for lam_s, rec in b3['regimes'].items():
        lam = float(lam_s)
        mu = rec['mu']
        XB, XS, XH = rec['eqs']
        xH, yB = XH['x'], XB['y']
        x, y, e = xH, yB, XS['e']
        traj = []
        for t in range(12):
            x, y, e = [float(v) for v in ML.dyn_step(x, y, e, mu, lam, C)]
            traj.append([x, y, e])
        out.setdefault('orbite_mixte', {})[lam_s] = traj
        d_min = min(min(abs(tr[0] - XB['x']), abs(tr[0] - XH['x'])) for tr in traj)
        print('--- B4 orbite depuis (xH, yB) lambda=%.1f : écart min aux équilibres %.4f '
              '(oscillation attendue)' % (lam, d_min))
    return out




# --------------------------------------------------------------- principal
if __name__ == '__main__':
    data = json.load(open(f'{RP.DIR_CAL}/calib17_A3.json'))
    C = data['C']
    print('=== calibration A″-gamma (gamma0 = 0.1) ===')
    fd = b0_controles(C)
    anc = b1_ancres(C)
    folds = b2_plis(C)
    b3 = b3_equilibres(C, folds)
    b4 = b4_bassins(C, b3)
    result = dict(controles_FD=fd, ancres=anc, plis=folds, equilibres=b3,
                  bassins=b4,
                  meta=dict(script='protocole17_bassins.py',
                            module='modele17_lisse.py',
                            xi_b=ML.XI_B, xi_a=float(ML.XI_A), Delta_c=ML.DC,
                            grille='25x25x15 = 9375 CI uniformes sur [0,1]^2 x [0,a(mu)]',
                            tol=TOL, t_max=T_MAX))
    json.dump(result, open(f'{OUT}/bassins17.json', 'w'), indent=1)
    print(f'=== écrit : {OUT}/bassins17.json ===')
