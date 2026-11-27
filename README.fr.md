# Model E — Codes de calibration et de reproduction (README en français)

Ce dossier contient les codes et les résultats archivés de l'analyse par
bifurcations calibrée de **Model E — Two-sided platforms, bypass, learning and
bifurcations** (document de travail, v20 definitive, en anglais). Chaque chiffre
cité dans le manuscrit est produit par les scripts de ce dépôt ; le dossier
`results/` expédie les sorties archivées exactes dont le manuscrit est issu.

> Dans la calibration étudiée, l'économie de commission suffit à attirer les
> participants, mais l'amplification de réseau est nécessaire pour que l'ouverture
> accroisse le volume commissionné au tarif initial et le profit après
> réoptimisation. La plateforme choisit alors un tarif auquel la forte
> participation demeure l'équilibre unique.

La version anglaise (`README.md`) fait foi ; la présente page en est le miroir
condensé.

## 1. Le modèle en bref

Plateforme bilatérale (participation acheteur `x`, vendeur `y`). Les paires
appariées peuvent contourner la plateforme par un **canal direct** ; l'adoption de
ce canal suit

$$e = a(\mu)\,\varphi(\Delta),\quad
\Delta = \mu - F - \kappa e + \lambda\, l(\omega),\quad
l(\omega) = \frac{L\,\omega}{L+\omega},\quad \omega = e\,x\,y ,$$

avec `mu` le tarif, `a(mu) = mu(2-mu)/4` (partage ad valorem sigma = 1/2),
`l(omega)` le terme d'apprentissage/fuite, `lambda >= 0` l'intensité du retour de
réseau. Les participations proviennent de choix logistiques composés
(`R_B(y,e)`, `R_S(x,e)`), avec amplification de réseau
`g_i(T) = g0_i + Gamma_i T/(T0+T)`, `T = e*mu/2`.

**Friction d'appariement** (spécification unique du corpus, lisse et ancrée) :

$$\varphi(\Delta) = \frac{1}{1+\exp\bigl(-(\alpha_\xi + \beta_\xi \Delta)\bigr)},
\quad \beta_\xi = 2.5,\quad \alpha_\xi = -0.560012144,$$

ancrée en `phi(Delta_c) = Delta_c` avec `Delta_c = 0.813701071`, la marge du canal direct au pli supérieur sans apprentissage, où la proportion de paires traitant en direct vaut 0,203425268 ;
`sup phi' = 0.625`, `phi'(Delta_c) = 0.378979`.

Les équilibres annulent `H_M = D_B - x` et `H_E = a*phi(Delta) - e` ; les **plis
stationnaires** annulent `Phi = det J2` en `(x, e, mu)` ; la dynamique est la
carte M1 de jacobienne d'état `J3`. À `lambda = 0`, un pli exige exactement
`b_cR = 1` (P5) ; à `lambda > 0`, le déterminant complet
`det J2 = (b_cR-1)(q+sv-1) - C_e(r+s c_R)` régit les deux familles de plis (P6).
Dans la calibration de référence, la bistabilité existe déjà sans apprentissage. À `lambda = 0`, deux équilibres stables de participation coexistent pour les commissions strictement comprises entre 0,995739 et 1,000000. Lorsque `lambda` passe de 0 à 0,5, les deux seuils augmentent et la largeur de l’intervalle est multipliée par 2,22.

## 2. La calibration (construction A″-γ)

Cible : un **pli générique exact** au point prescrit
`(mu_c, x_c, y_c) = (1, 0.45, 0.70)` à `lambda = 0`, niveaux de réseau de base
`g0 = 0.1`. Le système résiduel en `(beta, Lambda, kappa)` :

$$\frac{2 - s_B}{\beta} = \frac{\mu_c}{2} - \Lambda\, y_c,\qquad
\frac{2 - s_S}{\beta} = \frac{(1-2e_c)\,\mu_c}{2} - \Lambda\, x_c,\qquad
\beta^2\, P_c\, \Lambda^2 = 1,$$

puis `Gamma = (Lambda - g0)(T0 + T_c)/T_c`, ce qui préserve exactement le pli
cible. Résidu : `2.2e-16`.

| Paramètre | Valeur | | Paramètre | Valeur |
|---|---|---|---|---|
| alpha_B = alpha_S | 2.0 | | T0 | 0.1 |
| beta_B = beta_S | 10.542223877215479 | | F | 0.05 |
| Gamma_B = Gamma_S | 0.6268258393719466 | | kappa | 0.6700196630258048 |
| g0_B = g0_S | 0.1 | | L | 0.25 |

Intermédiaires : `beta = 10.542223877`, niveau total `Lambda = 0.416073941`,
`e_c = 0.203425268`, `T_c = 0.101712634`.

**Cas témoin** (`g0 = 0.1`, `beta_B = 2.5`, `beta_S = 2.4`, `Gamma_B = 1.8`,
`Gamma_S = 1.9`, `T0 = 0.12`, `F = 0.15`, `kappa = 0.25`, `L = 1.0`) : borne
analytique `b_cR <= 12367383/26208800 = 0.471879 < 1` — aucun pli à `lambda = 0`.

## 3. Résultats principaux (tous reproduits par ce code)

Quatre situations : **A** marché fermé à son tarif optimum ; **B** canal direct
ouvert, tarif inchangé ; **C** ouvert et réoptimisé ; **D** ouvert mais
amplification additionnelle neutralisée (`Gamma_B = Gamma_S = 0`).

| Situation | Tarif mu | Adoption e | Rencontres Q | Sur plateforme Q_V | Profit Pi |
|---|---|---|---|---|---|
| A fermé (optimum) | 0.315042301 | — | 0.573436308 | = Q | 0.180656694 |
| B ouvert, même tarif | 0.315042301 | 0.066085303 | 0.757815110 | 0.707734669 | 0.222966359 |
| C ouvert, réoptimisé | 0.852275760 | 0.185090403 | 0.659580963 | 0.537498856 | 0.458097246 |
| D ouvert, sans amplification (même tarif) | 0.315042301 | 0.066085303 | 0.609231190 | 0.568969962 | 0.179249606 |
| D ouvert, sans amplification (réoptimisé) | 0.337714229 | 0.071554947 | 0.574753015 | 0.533626594 | 0.180213294 |

* Ce que l'ouverture apporte (B vs A) : rencontres **+32.2 %**, volume sur
  plateforme **+23.4 %**, profit **+23.4 %**.
* Ce que la plateforme en fait (C vs A) : tarif `0.315 -> 0.852`, rencontres
  **+15.0 %**, volume sur plateforme **−6.3 %**, profit **×2.54**.
* Attribution (décomposition B − D, parts des accroissements à tarif constant) :
  l'effet monétaire seul explique **19.4 %** de l'expansion des rencontres et
  **−3.3 %** de la variation du volume sur plateforme ; l'amplification porte le
  reste — **80.6 %** des rencontres, **103.3 %** du volume, **100.2 %** de la
  croissance du profit atteignable et **95.8 %** de la hausse du tarif
  (`0.315 -> 0.338 -> 0.852`). Au tarif du marché fermé, l'effet monétaire seul
  recrute essentiellement des vendeurs (`y +5.2 %`, `x +1.0 %`) — lecture
  « bien public » du point de référence.
* Fenêtre de multiplicité à `lambda = 0` :
  `[mu_c1, mu_c2] = [0.995738601, 1.0]`, largeur `W(0) = 0.004261399` ; l'optimum
  choisi `0.852` est strictement en dessous du premier seuil `0.996`. Sous la
  **double ancre** (`phi(Delta_c) = Delta_c` et `phi'(Delta_c) = 1`), la fenêtre
  s'élargit à `W(0) = 0.007452942` (**×1.75**), pente P7 au pli haut **×4.86**.
* Deux exclusions analytiques encadrent la calibration : borne du témoin
  `0.471879` (corollaire limité à `lambda = 0`) et, pour la situation D,
  `b_cR <= beta_B beta_S g0^2/16 = 111.138484 * 0.01/16 = 0.069461553 < 1` pour
  **tout** état, tarif et friction ; sur le domaine balayé
  `lambda in {0.1, 0.25, 0.5}`, `mu in [0.06, 2]` : `det J2 >= +0.987`.

## 4. Arborescence

```
modele-e-calibration/
├── run_all.py                  pipeline complet + comparaison au snapshot de référence
├── repo_paths.py               gestion centralisée des chemins (clonable n'importe où)
├── model/                      model_e17.py (couche de construction) ;
│                               modele17_lisse.py = LE modèle du manuscrit
├── calibration/calibrer17.py   cas témoin + construction A″-γ
├── protocols/                  protocole17_bassins.py (carte M1, bassins),
│                               protocole18_lisse.py (protocole principal),
│                               scenario_D_v19.py (situation D, attribution)
├── verification/               verify_v19.py, verify_v19b.py, verify_v20.py,
│                               verif_audit.py, verif_audit2.py (mpmath)
├── figures/                    figures19_en.py (fig2-fig5), figure_M1_en.py (figM1)
└── results/                    sorties archivées + _reference/ (snapshot pristine)
```

## 5. Installation et lancement

```bash
pip install -r requirements.txt
python run_all.py            # ~3 min (protocole lisse + bassins dominent)
python run_all.py --skip-basins --skip-audits --skip-figures   # variante rapide
```

`run_all.py` exécute les onze étapes dans l'ordre des dépendances puis compare
chaque JSON/CSV régénéré au snapshot expédié dans `results/_reference/`
(tolérance relative `1e-6`). Chaque étape peut aussi être lancée directement,
par ex. `python verification/verify_v20.py`.

Environnement : Python 3.10+ (développé sous 3.12.16, NumPy 2.1.3, SciPy 1.14.1,
Matplotlib 3.9.2, mpmath 1.3.0). LaTeX n'est pas requis.

## 6. Notes

* Docstrings et commentaires du code **en français** ; les identifiants suivent la
  notation du manuscrit (`b_cR`, `C_e`, `A2`, `B_mu`, `q0`, `K0`, `mu_c1`...).
* `modele17_lisse.py` expose l'homotopie de régression
  `phi_t(D) = D + t*(phi(D) - D)`, valeur de production `HOMOT = 1.0`.
* `protocole17_basins` lit la graine archivée `results/basins/folds17_lam0.json`
  uniquement pour démarrer l'homotopie `t: 0 -> 1` ; tout le reste est recalculé
  sous la friction lisse.
* `make_figures19_en.py` et `cover_merge_v20.py` (chaîne LaTeX/Tectonic du
  manuscrit) ne font pas partie de ce dépôt.
* Tout est déterministe ; sur une autre version de NumPy/SciPy, le verdict
  `[PASS]` à `1e-6` relatif doit persister — un écart plus grand mérite d'être
  investigué, pas ignoré.

## 7. Citation

> *Model E — Two-sided platforms, bypass, learning and bifurcations*,
> document de travail, version 20 (definitive), novembre 2026.

## 8. Publier sur GitHub (mémo pour l'auteur)

```bash
cd modele-e-calibration
git init -b main
git add .
git commit -m "Model E: calibration and reproduction code (v20)"
git remote add origin git@github.com:<votre-compte>/modele-e-calibration.git
git push -u origin main
```

## 9. Licence

MIT — voir [LICENSE](LICENSE).
