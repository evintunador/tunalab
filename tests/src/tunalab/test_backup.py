import json
import os
from pathlib import Path

import pytest
import torch

from tunalab.backup import (
    FilesystemBackupBackend,
    PyTorchCheckpointHandler,
    claim_backup_dir,
    create_default_registry,
    default_backup_dir,
)
from tunalab.hashing import compute_aggregate_hash, compute_tensor_hashes, hash_tensor


def _upload(src: Path, dest: Path, **kw) -> Path:
    FilesystemBackupBackend(str(dest), **kw).upload(str(src))
    return dest


def test_construction_has_no_side_effects(tmp_path: Path):
    FilesystemBackupBackend(str(tmp_path / "never_created"))
    assert not (tmp_path / "never_created").exists()


def test_checkpoint_hashed_not_copied(tmp_path: Path):
    src = tmp_path / "run"
    (src / "checkpoints").mkdir(parents=True)
    sd = torch.nn.Linear(3, 2).state_dict()
    torch.save({"model": sd, "step": 7}, src / "checkpoints" / "best.pt")
    dest = _upload(src, tmp_path / "backup")

    assert not (dest / "checkpoints" / "best.pt").exists()
    meta = json.loads((dest / "checkpoints" / "best.pt.json").read_text())
    assert meta["aggregate"] == compute_aggregate_hash({"tensors": compute_tensor_hashes({"model": sd})})
    assert meta["tensor_count"] == 2


def test_safetensors_hash_equals_pt_hash(tmp_path: Path):
    safetensors = pytest.importorskip("safetensors.torch")
    sd = {k: v.contiguous() for k, v in torch.nn.Linear(3, 2).state_dict().items()}
    torch.save(sd, tmp_path / "a.pt")
    safetensors.save_file(sd, str(tmp_path / "a.safetensors"))
    registry = create_default_registry()
    pt = registry.get_handler(str(tmp_path / "a.pt"), "a.pt").load_query_metadata(str(tmp_path / "a.pt"))
    st = registry.get_handler(str(tmp_path / "a.safetensors"), "a.safetensors").load_query_metadata(
        str(tmp_path / "a.safetensors"))
    assert pt["aggregate"] == st["aggregate"]


def test_size_cap_writes_excluded_marker(tmp_path: Path):
    src = tmp_path / "run"
    src.mkdir()
    (src / "big.bin").write_bytes(b"z" * 2048)
    (src / "small.bin").write_bytes(b"z" * 10)
    (src / "big.csv").write_text("a,b\n" + "1,2\n" * 500)
    (src / "config.yaml").write_text("lr: 0.1\n")
    dest = _upload(src, tmp_path / "backup", max_file_size_bytes=1024)

    marker = json.loads((dest / "big.bin.excluded").read_text())
    assert marker["file_size_bytes"] == 2048 and len(marker["sha256_hash"]) == 64
    assert not (dest / "big.bin").exists()
    assert (dest / "small.bin").read_bytes() == b"z" * 10
    assert (dest / "big.csv.preview").read_text().splitlines()[0] == "a,b"
    assert (dest / "config.yaml").exists() and (dest / "config.yaml.meta").exists()


def test_reproducibility_dir_copied_verbatim(tmp_path: Path):
    src = tmp_path / "run"
    (src / "reproducibility" / "node_x").mkdir(parents=True)
    (src / "reproducibility" / "node_x" / "rng_state_initial.pt").write_bytes(b"not a real checkpoint")
    dest = _upload(src, tmp_path / "backup")
    assert (dest / "reproducibility" / "node_x" / "rng_state_initial.pt").read_bytes() == b"not a real checkpoint"


def test_symlinked_dir_followed_and_cycle_safe(tmp_path: Path):
    external = tmp_path / "external_ckpt"
    external.mkdir()
    (external / "weights.txt").write_text("w")
    src = tmp_path / "run"
    src.mkdir()
    os.symlink(external, src / "linked")
    os.symlink(src, src / "loop")
    dest = _upload(src, tmp_path / "backup")
    assert (dest / "linked" / "weights.txt").read_text() == "w"


def test_claim_backup_dir_suffixes(tmp_path: Path):
    base = str(tmp_path / "u" / "12-00-00")
    assert claim_backup_dir(base) == base
    assert claim_backup_dir(base) == base + "_1"
    assert claim_backup_dir(base) == base + "_2"


def test_default_backup_dir_layout(tmp_path: Path):
    import datetime
    d = default_backup_dir(str(tmp_path), datetime.datetime(2026, 3, 4, 5, 6, 7))
    assert d.endswith(os.path.join("2026-03", "04", "05-06-07"))


def test_match_score_exact_partial_incompatible(tmp_path: Path):
    handler = PyTorchCheckpointHandler()
    a = torch.nn.Linear(3, 2).state_dict()
    b = {"weight": a["weight"], "bias": torch.zeros(2)}
    for name, sd in (("a", a), ("b", b)):
        torch.save(sd, tmp_path / f"{name}.pt")
    qa = handler.load_query_metadata(str(tmp_path / "a.pt"))
    qb = handler.load_query_metadata(str(tmp_path / "b.pt"))
    assert handler.compute_match_score(qa, qa).match_type == "exact"
    partial = handler.compute_match_score(qa, qb)
    assert partial.match_type == "partial" and partial.matched_count == 1
    other = handler.load_query_metadata(str(tmp_path / "a.pt"))
    other["aggregate"], other["tensors"] = "x", {"w": {"hash": "nope"}}
    assert handler.compute_match_score(qa, other).match_type == "incompatible"


def test_hash_tensor_bfloat16_and_scalar():
    assert len(hash_tensor(torch.ones(3, dtype=torch.bfloat16))) == 16
    assert hash_tensor(torch.tensor(1.0)) == hash_tensor(torch.tensor(1.0))
    assert hash_tensor(torch.arange(6).reshape(2, 3).t()) == hash_tensor(torch.arange(6).reshape(2, 3).t().contiguous())
