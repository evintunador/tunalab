"""Seeding and determinism helpers for reproducible reruns.

Seeds for processes and DataLoader workers are derived with ``numpy.random.SeedSequence``
from ``(base_seed, rank, worker_id, epoch)``, so every combination gets an independent
stream: nearby base seeds don't share streams across ranks, and workers on different
ranks don't draw the same augmentations.
"""
import functools
import logging
import os
import random
from typing import Callable, Optional

import numpy as np
import torch


logger = logging.getLogger(__name__)


def derive_seed(*entropy: int) -> int:
    """A 32-bit seed derived from ``entropy`` (e.g. base seed, rank, worker id, epoch)."""
    return int(np.random.SeedSequence([int(e) for e in entropy]).generate_state(1, dtype=np.uint32)[0])


def seed_all(seed: int) -> None:
    """Seed Python ``random``, NumPy, PyTorch CPU and every CUDA device."""
    if not 0 <= seed < 2**32:
        raise ValueError(f"seed must be in [0, 2^32 - 1] for NumPy, got {seed}")
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def get_process_seed(base_seed: int, rank: int) -> int:
    """Seed for process ``rank`` of a run seeded with ``base_seed``."""
    return derive_seed(base_seed, rank)


def _worker_init(worker_id: int, base_seed: int, rank: int, epoch: Optional[int],
                 user_fn: Optional[Callable[[int], None]]) -> None:
    seed = derive_seed(base_seed, rank, worker_id) if epoch is None else derive_seed(base_seed, rank, worker_id, epoch)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if user_fn is not None:
        user_fn(worker_id)


def make_worker_init_fn(
    base_seed: Optional[int] = None,
    rank: Optional[int] = None,
    epoch: Optional[int] = None,
    user_fn: Optional[Callable[[int], None]] = None,
) -> Callable[[int], None]:
    """A picklable DataLoader ``worker_init_fn`` that seeds each worker deterministically.

    Args:
        base_seed: defaults to ``torch.initial_seed()`` of the calling process.
        rank: defaults to the torch.distributed rank (0 when not distributed).
        epoch: pass the epoch when recreating loaders per epoch to vary streams by epoch.
        user_fn: called with ``worker_id`` after seeding.
    """
    if base_seed is None:
        base_seed = torch.initial_seed()
    if rank is None:
        from tunalab.distributed import get_rank
        rank = get_rank()
    return functools.partial(_worker_init, base_seed=base_seed, rank=rank, epoch=epoch, user_fn=user_fn)


def enable_deterministic_cuda(warn: bool = True) -> None:
    """Deterministic cuDNN/cuBLAS and ``torch.use_deterministic_algorithms(True)``.

    ``CUBLAS_WORKSPACE_CONFIG`` only applies to cuBLAS handles created after it is set,
    so call this before any CUDA work (or export the variable before launch).
    """
    if not torch.cuda.is_available():
        logger.info("CUDA not available; deterministic CUDA mode not applicable")
        return
    if torch.cuda.is_initialized() and os.environ.get('CUBLAS_WORKSPACE_CONFIG') is None:
        logger.warning(
            "CUDA is already initialized: CUBLAS_WORKSPACE_CONFIG set now won't apply to existing "
            "cuBLAS handles. Call enable_deterministic_cuda() before any CUDA work, or export "
            "CUBLAS_WORKSPACE_CONFIG=:4096:8 before launch."
        )
    os.environ['CUBLAS_WORKSPACE_CONFIG'] = ':4096:8'
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.use_deterministic_algorithms(True)
    if warn:
        logger.warning("Deterministic CUDA mode enabled; this may reduce performance, and ops "
                       "without a deterministic implementation will raise.")


def disable_deterministic_cuda() -> None:
    if not torch.cuda.is_available():
        return
    torch.backends.cudnn.deterministic = False
    torch.backends.cudnn.benchmark = True
    torch.use_deterministic_algorithms(False)


def enable_full_reproducibility(seed: int, warn: bool = True) -> None:
    """``seed_all(seed)`` plus ``enable_deterministic_cuda()``."""
    seed_all(seed)
    enable_deterministic_cuda(warn=warn)
