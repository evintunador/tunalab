"""Content hashes for tensors and checkpoint structures.

A checkpoint is identified by the hashes of its tensors, not by its file bytes, so the
same weights hash identically whether they came from a ``.pt`` file, a ``.safetensors``
file, or an object already in memory.
"""
import hashlib
import logging
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np
import torch


logger = logging.getLogger(__name__)


def hash_tensor(tensor: Union[torch.Tensor, np.ndarray]) -> str:
    """BLAKE2b (8-byte digest, 16 hex chars) of a tensor's raw bytes.

    Handles CPU/GPU tensors, numpy arrays, non-contiguous and 0-dim tensors, and
    torch-only dtypes (bfloat16, fp8) by hashing a uint8 view of the storage.
    """
    try:
        if isinstance(tensor, np.ndarray):
            tensor_bytes = np.ascontiguousarray(tensor).tobytes()
        elif isinstance(tensor, torch.Tensor):
            # view(uint8) is byte-identical to the storage and works for dtypes numpy lacks;
            # flatten() first because view(uint8) rejects 0-dim tensors.
            tensor_bytes = tensor.detach().cpu().contiguous().flatten().view(torch.uint8).numpy().tobytes()
        else:
            raise TypeError(f"Expected torch.Tensor or np.ndarray, got {type(tensor)}")
        hasher = hashlib.blake2b(digest_size=8)
        hasher.update(tensor_bytes)
        return hasher.hexdigest()
    except Exception as e:
        logger.warning(f"Failed to hash tensor: {e}")
        return "ERROR"


def compute_tensor_hashes(obj: Any, path: str = "", depth: int = 0) -> Optional[Any]:
    """Mirror ``obj``'s nesting, replacing each tensor with ``{hash, shape, dtype}``.

    Non-tensor leaves are dropped. Returns None if ``obj`` holds no tensors.
    """
    if depth > 50:
        logger.warning(f"Max recursion depth reached at path: {path}")
        return None

    if isinstance(obj, (torch.Tensor, np.ndarray)):
        return {'hash': hash_tensor(obj), 'shape': list(obj.shape), 'dtype': str(obj.dtype)}

    if isinstance(obj, dict):
        result = {}
        for key, value in obj.items():
            child = compute_tensor_hashes(value, f"{path}.{key}" if path else str(key), depth + 1)
            if child is not None:
                result[key] = child
        return result or None

    if isinstance(obj, (list, tuple)):
        results = []
        for i, item in enumerate(obj):
            child = compute_tensor_hashes(item, f"{path}[{i}]", depth + 1)
            if child is not None:
                results.append(child)
        return results or None

    return None


def flatten_hashes(obj: Any, prefix: str = "") -> List[Tuple[str, str]]:
    """Flatten a ``compute_tensor_hashes`` structure to ``(path, hash)`` pairs."""
    if isinstance(obj, dict):
        if 'hash' in obj:
            return [(prefix, obj['hash'])]
        items = []
        for key, value in obj.items():
            items.extend(flatten_hashes(value, f"{prefix}.{key}" if prefix else str(key)))
        return items
    if isinstance(obj, list):
        items = []
        for i, item in enumerate(obj):
            items.extend(flatten_hashes(item, f"{prefix}[{i}]"))
        return items
    return []


def count_tensors(tensor_hashes: Any) -> int:
    return len(flatten_hashes(tensor_hashes))


def compute_aggregate_hash(tensor_hashes: Dict[str, Any]) -> str:
    """One hash over every tensor hash in ``{'tensors': ...}``, ordered by path."""
    items = sorted(flatten_hashes(tensor_hashes.get('tensors', {})), key=lambda x: x[0])
    hasher = hashlib.blake2b(digest_size=8)
    hasher.update(''.join(h for _, h in items).encode('utf-8'))
    return hasher.hexdigest()
