"""Factors that predict USA Ultimate national championships."""

import os

# Backtests run one process per division; letting each also start a pool of BLAS threads
# makes them fight over the cores and run many times slower.
for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
