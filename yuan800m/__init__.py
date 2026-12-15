"""Yuan-0.8B: a from-scratch causal language model."""

import os

# Set before torch is imported so oneDNN / OpenMP pick up the intended pool.
_threads = os.environ.get("OMP_NUM_THREADS") or str(os.cpu_count() or 4)
os.environ.setdefault("OMP_NUM_THREADS", _threads)
os.environ.setdefault("MKL_NUM_THREADS", os.environ["OMP_NUM_THREADS"])
os.environ.setdefault("OPENBLAS_NUM_THREADS", os.environ["OMP_NUM_THREADS"])

from .config import YuanConfig
from .model import YuanForCausalLM

__all__ = ["YuanConfig", "YuanForCausalLM"]
__version__ = "0.1.0"
