#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Full pipeline of the Model E calibration & verification code.

Runs, in dependency order:
  1. calibration/calibrer17.py          -> results/calibration/   (witness case + A''-gamma)
  2. protocols/protocole17_bassins.py   -> results/basins/         (map M1, basins of attraction)
  3. protocols/protocole18_lisse.py     -> results/protocol18/     (anchors, folds, W(lambda), profit)
  4. verification/verify_v19.py         -> results/v19/            (situations A / B / C, Table 13)
  5. protocols/scenario_D_v19.py        -> results/v19/            (situation D, Table 15)
  6. verification/verify_v19b.py        -> results/v19/            (mu-dagger, incidence, A2)
  7. verification/verify_v20.py         -> results/v20/            (analytic bounds, final suite)
  8. verification/verif_audit.py        (independent audit prints)
  9. verification/verif_audit2.py       (mpmath audit of derivatives)
 10. figures/figures19_en.py            -> results/figures/        (fig2-fig5)
 11. figures/figure_M1_en.py            -> results/figures/        (figM1)

After the run, every regenerated JSON/CSV is compared against the pristine
snapshot shipped in results/_reference/ (float tolerance 1e-6 relative).
Usage:
    python run_all.py                     # everything (~10-20 min)
    python run_all.py --skip-basins       # reuse the archived basins outputs
    python run_all.py --skip-figures --skip-audits --skip-basins
"""
import argparse
import csv
import json
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
import repo_paths as RP  # noqa: E402

STEPS = [
    ('calibration', 'Calibration (witness case + A\'\'-gamma construction)',
     'calibration/calibrer17.py'),
    ('basins', 'Basins of attraction, map M1 (9,375 initial conditions)',
     'protocols/protocole17_bassins.py'),
    ('protocol', 'Smooth-friction protocol (anchors, folds, W(lambda), profit)',
     'protocols/protocole18_lisse.py'),
    ('core', 'Verification v19: closed / open / reoptimized (Table 13)',
     'verification/verify_v19.py'),
    ('core', 'Scenario D: no additional amplification (Table 15)',
     'protocols/scenario_D_v19.py'),
    ('core', 'Verification v19b: mu-dagger, incidence, A2 conventions',
     'verification/verify_v19b.py'),
    ('core', 'Verification v20: analytic bounds, final suite',
     'verification/verify_v20.py'),
    ('audits', 'Independent audit (v18 values)', 'verification/verif_audit.py'),
    ('audits', 'mpmath audit of derivatives', 'verification/verif_audit2.py'),
    ('figures', 'Figures fig2-fig5 (English labels)', 'figures/figures19_en.py'),
    ('figures', 'Figure figM1 (basins)', 'figures/figure_M1_en.py'),
]

JSON_FILES = [
    'calibration/calib17_temoins.json', 'calibration/calib17_A3.json',
    'basins/bassins17.json',
    'protocol18/controles18.json', 'protocol18/profit18.json',
    'v19/verification_v19.json', 'v19/verification_v19b.json',
    'v19/scenario_D.json', 'v20/verification_v20.json',
]
CSV_FILES = ['basins/fig_M1_lam00.csv', 'basins/fig_M1_lam05.csv',
             'protocol18/fig_branches18.csv', 'protocol18/fig_width18.csv']

TOL = 1e-6  # relative tolerance for the reference comparison


# ------------------------------------------------------------- comparison
def cmp_json(a, b, path='$', diffs=None):
    """Recursive comparison; appends (path, ref, fresh, rel-deviation) to diffs."""
    if diffs is None:
        diffs = []
    if isinstance(a, dict) and isinstance(b, dict):
        for k in sorted(set(a) | set(b)):
            if k not in a or k not in b:
                diffs.append((f'{path}.{k}', '<missing>', '<missing>', float('inf')))
            else:
                cmp_json(a[k], b[k], f'{path}.{k}', diffs)
    elif isinstance(a, list) and isinstance(b, list):
        if len(a) != len(b):
            diffs.append((path, f'len={len(a)}', f'len={len(b)}', float('inf')))
        for i, (x, y) in enumerate(zip(a, b)):
            cmp_json(x, y, f'{path}[{i}]', diffs)
    elif isinstance(a, bool) or isinstance(b, bool):
        if a != b:
            diffs.append((path, a, b, float('inf')))
    elif isinstance(a, (int, float)) and isinstance(b, (int, float)):
        rel = abs(a - b) / max(abs(a), abs(b), 1e-12)
        if rel > TOL:
            diffs.append((path, a, b, rel))
    else:
        if str(a) != str(b):
            diffs.append((path, str(a)[:60], str(b)[:60], float('inf')))


def cmp_csv(ref_path, fresh_path):
    """Row-by-row numeric comparison of two CSV files."""
    ra = list(csv.reader(open(ref_path)))
    rb = list(csv.reader(open(fresh_path)))
    if len(ra) != len(rb):
        return [('<n_rows>', len(ra), len(rb), float('inf'))]
    diffs = []
    for i, (row_a, row_b) in enumerate(zip(ra, rb)):
        if len(row_a) != len(row_b):
            diffs.append((f'row{i}', len(row_a), len(row_b), float('inf')))
            continue
        for j, (ca, cb) in enumerate(zip(row_a, row_b)):
            if i == 0 or j == 0 and not _is_num(ca):
                if ca != cb:
                    diffs.append((f'r{i}c{j}', ca, cb, float('inf')))
                continue
            if _is_num(ca) and _is_num(cb):
                va, vb = float(ca), float(cb)
                rel = abs(va - vb) / max(abs(va), abs(vb), 1e-12)
                if rel > TOL:
                    diffs.append((f'r{i}c{j}', va, vb, rel))
            elif ca != cb:
                diffs.append((f'r{i}c{j}', ca, cb, float('inf')))
    return diffs


def _is_num(s):
    try:
        float(s)
        return True
    except ValueError:
        return False


def compare_to_reference():
    print('\n' + '=' * 70)
    print('COMPARISON AGAINST THE SHIPPED REFERENCE SNAPSHOT (tol = %.0e rel)' % TOL)
    print('=' * 70)
    n_bad = 0
    for rel in JSON_FILES:
        ref, fresh = RP.DIR_REF / rel, RP.RESULTS / rel
        if not fresh.exists():
            print(f'  [MISSING] {rel} (not regenerated)')
            n_bad += 1
            continue
        if not ref.exists():
            print(f'  [no ref]  {rel}')
            continue
        diffs = []
        cmp_json(json.load(open(ref)), json.load(open(fresh)), diffs=diffs)
        if diffs:
            n_bad += 1
            worst = max(diffs, key=lambda d: d[3])
            print(f'  [DIFF]    {rel}: {len(diffs)} deviation(s); worst {worst[0]} '
                  f'ref={worst[1]} fresh={worst[2]} rel={worst[3]:.2e}')
        else:
            print(f'  [PASS]    {rel}')
    for rel in CSV_FILES:
        ref, fresh = RP.DIR_REF / rel, RP.RESULTS / rel
        if not fresh.exists():
            print(f'  [MISSING] {rel} (not regenerated)')
            n_bad += 1
            continue
        if not ref.exists():
            print(f'  [no ref]  {rel}')
            continue
        diffs = cmp_csv(ref, fresh)
        if diffs:
            n_bad += 1
            worst = max(diffs, key=lambda d: d[3])
            print(f'  [DIFF]    {rel}: {len(diffs)} deviation(s); worst {worst[0]} '
                  f'ref={worst[1]} fresh={worst[2]} rel={worst[3]:.2e}')
        else:
            print(f'  [PASS]    {rel}')
    print('-' * 70)
    if n_bad == 0:
        print('ALL REGENERATED FILES MATCH THE REFERENCE SNAPSHOT.')
    else:
        print(f'{n_bad} file(s) differ from the reference snapshot '
              '(see messages above; small deviations can come from a different '
              'NumPy/SciPy version — check the worst relative deviations).')
    return n_bad


# ------------------------------------------------------------- runner
def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--skip-basins', action='store_true',
                    help='keep the archived basins outputs (slowest step)')
    ap.add_argument('--skip-audits', action='store_true')
    ap.add_argument('--skip-figures', action='store_true')
    ap.add_argument('--no-compare', action='store_true',
                    help='skip the comparison with results/_reference/')
    args = ap.parse_args()

    print('Model E — full pipeline; Python', sys.version.split()[0])
    for step_id, title, script in STEPS:
        if ((step_id == 'basins' and args.skip_basins) or
                (step_id == 'audits' and args.skip_audits) or
                (step_id == 'figures' and args.skip_figures)):
            print(f'--- skipped: {title}')
            continue
        print('-' * 70)
        print(f'>>> {title}   [{script}]')
        t0 = time.time()
        r = subprocess.run([sys.executable, str(ROOT / script)], cwd=str(ROOT))
        dt = time.time() - t0
        if r.returncode != 0:
            print(f'!!! step FAILED (return code {r.returncode}): {script}')
            sys.exit(r.returncode)
        print(f'<<< done in {dt:.1f}s')

    if not args.no_compare:
        compare_to_reference()


if __name__ == '__main__':
    main()
