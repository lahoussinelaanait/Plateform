# -*- coding: utf-8 -*-
"""Central path handling for the Model E calibration repository.

Every script resolves its inputs/outputs through this module, so the repository
can be cloned anywhere and run from any working directory:

    results/calibration/  calibrated parameter set (A''-gamma) + witness case
    results/basins/       map-M1 basins of attraction and fold seeds
    results/protocol18/   smooth-friction protocol: branches, profit, widths
    results/v19/          three-situation verification + scenario D
    results/v20/          final verification suite (analytic bounds, A2, table 15)
    results/figures/      generated figures (fig2-fig5, figM1)
    results/_reference/   pristine snapshot shipped with the repo (run_all.py
                          compares fresh runs against it)
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent

# make the code packages importable from any script, any working directory
for _sub in ('model', 'calibration', 'protocols', 'verification', 'figures'):
    _p = str(ROOT / _sub)
    if _p not in sys.path:
        sys.path.insert(0, _p)

RESULTS = ROOT / 'results'
DIR_CAL = RESULTS / 'calibration'
DIR_BASINS = RESULTS / 'basins'
DIR_PROTO18 = RESULTS / 'protocol18'
DIR_V19 = RESULTS / 'v19'
DIR_V20 = RESULTS / 'v20'
DIR_FIG = RESULTS / 'figures'
DIR_REF = RESULTS / '_reference'
