"""Shared test setup.

Under pytest-xdist every worker is its own process. If each one also lets NumPy/SciPy
and scikit-learn use every CPU core, the workers fight over the cores and the parallel
run is slower than a serial one. Limit each worker to one math thread. CI also sets
OMP_NUM_THREADS=1; this covers `pytest -n auto` run locally.
"""

from __future__ import annotations

import os

if os.environ.get("PYTEST_XDIST_WORKER"):
    for var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ.setdefault(var, "1")
    try:
        from threadpoolctl import threadpool_limits

        # covers libraries that were already imported before this file ran
        threadpool_limits(1)
    except ImportError:  # threadpoolctl comes with scikit-learn; fine without it
        pass
