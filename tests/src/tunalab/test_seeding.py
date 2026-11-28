import random

import numpy as np
import pytest
import torch

from tunalab.seeding import derive_seed, get_process_seed, make_worker_init_fn, seed_all


def test_process_seeds_do_not_collide_across_nearby_base_seeds():
    seeds = {get_process_seed(base, rank) for base in range(40, 50) for rank in range(8)}
    assert len(seeds) == 80


def test_worker_seed_depends_on_rank_worker_and_epoch():
    def draw(worker_id=0, **kw):
        make_worker_init_fn(base_seed=42, **kw)(worker_id)
        return (random.random(), np.random.rand(), torch.rand(1).item())

    base = draw(rank=0)
    assert draw(rank=0) == base
    assert draw(rank=1) != base
    assert draw(worker_id=1, rank=0) != base
    assert draw(rank=0, epoch=1) != base


def test_worker_init_calls_user_fn():
    seen = []
    make_worker_init_fn(base_seed=1, rank=0, user_fn=seen.append)(3)
    assert seen == [3]


def test_default_base_seed_uses_full_initial_seed():
    torch.manual_seed(257)  # low byte identical to seed 1
    a = make_worker_init_fn(rank=0)
    torch.manual_seed(1)
    b = make_worker_init_fn(rank=0)
    assert a.keywords["base_seed"] != b.keywords["base_seed"]


def test_seed_all_range_and_determinism():
    with pytest.raises(ValueError):
        seed_all(2**32)
    seed_all(5)
    first = (random.random(), np.random.rand(), torch.rand(1).item())
    seed_all(5)
    assert (random.random(), np.random.rand(), torch.rand(1).item()) == first


def test_derive_seed_is_32_bit_and_stable():
    assert derive_seed(1, 2, 3) == derive_seed(1, 2, 3)
    assert 0 <= derive_seed(1, 2, 3) < 2**32
