import json
import os
import subprocess
from pathlib import Path

import pytest
import torch

from tunalab.match import match_file, main_reproducibility_dir
from tunalab.reproducibility import ReproducibilityManager
from tunalab.restore import RestoreError, restore_run


def _git(repo: Path, *args: str) -> str:
    return subprocess.check_output(["git", *args], cwd=repo, text=True).strip()


@pytest.fixture
def repo(tmp_path: Path, monkeypatch) -> Path:
    repo = tmp_path / "repo"
    repo.mkdir()
    _git(repo, "init", "-q")
    _git(repo, "config", "user.name", "T")
    _git(repo, "config", "user.email", "t@example.com")
    (repo / ".gitignore").write_text("runs/\n")
    (repo / "train.py").write_text("print('v1')\n")
    _git(repo, "add", ".")
    _git(repo, "commit", "-qm", "init")
    monkeypatch.chdir(repo)
    return repo


def _run(repo: Path, backup_root: Path, name: str, state_dict) -> ReproducibilityManager:
    with ReproducibilityManager(
        output_dir=str(repo / "runs" / name), is_main_process=True, backup_root=str(backup_root),
    ) as rm:
        torch.save({"model": state_dict}, Path(rm.output_dir) / "best.pt")
    return rm


def test_match_exact_and_partial(repo: Path, tmp_path: Path):
    backups = tmp_path / "backups"
    base = torch.nn.Linear(4, 4).state_dict()
    rm = _run(repo, backups, "a", base)
    tuned = {"weight": base["weight"], "bias": torch.ones(4)}

    torch.save({"model": base}, tmp_path / "query.pt")
    result = match_file(str(tmp_path / "query.pt"), str(backups))
    assert [m.backup_dir for m in result.exact] == [Path(rm.backup_dir)]
    assert result.exact[0].git_info["commit_hash"] == _git(repo, "rev-parse", "HEAD")

    torch.save({"model": tuned}, tmp_path / "tuned.pt")
    result = match_file(str(tmp_path / "tuned.pt"), str(backups))
    assert not result.exact and result.partial[0].matched_count == 1


def test_restore_dirty_run_into_worktree(repo: Path, tmp_path: Path):
    head = _git(repo, "rev-parse", "HEAD")
    (repo / "train.py").write_text("print('v2 uncommitted')\n")
    (repo / "helper.py").write_text("X = 1\n")
    torch.manual_seed(7)
    rm = _run(repo, tmp_path / "backups", "dirty", torch.nn.Linear(2, 2).state_dict())

    work = tmp_path / "restored"
    result = restore_run(rm.backup_dir, str(work), build_venv=False)
    assert result.used_snapshot
    assert (result.code_dir / "train.py").read_text() == "print('v2 uncommitted')\n"
    assert (result.code_dir / "helper.py").read_text() == "X = 1\n"
    # The caller's checkout is untouched.
    assert _git(repo, "rev-parse", "HEAD") == head
    assert (repo / "train.py").read_text() == "print('v2 uncommitted')\n"

    manifest = json.loads(result.manifest_path.read_text())
    assert set(manifest["rng_states"]) == {"0"}
    assert "TUNALAB_RESTORE_MANIFEST" in result.activate_script.read_text()


def test_restore_falls_back_to_patch_without_snapshot(repo: Path, tmp_path: Path):
    (repo / "train.py").write_text("print('patched')\n")
    rm = _run(repo, tmp_path / "backups", "patchonly", torch.nn.Linear(2, 2).state_dict())
    node = main_reproducibility_dir(Path(rm.backup_dir))
    info = json.loads((node / "git_info.json").read_text())
    _git(repo, "update-ref", "-d", f"refs/tunalab/runs/{info['snapshot_commit']}")
    info["snapshot_commit"] = "0" * 40  # unreachable snapshot
    (node / "git_info.json").write_text(json.dumps(info))

    result = restore_run(rm.backup_dir, str(tmp_path / "restored"), build_venv=False)
    assert not result.used_snapshot
    assert (result.code_dir / "train.py").read_text() == "print('patched')\n"


def test_restore_rejects_other_repo(repo: Path, tmp_path: Path):
    _git(repo, "remote", "add", "origin", "https://github.com/someone/project.git")
    rm = _run(repo, tmp_path / "backups", "r", torch.nn.Linear(2, 2).state_dict())
    _git(repo, "remote", "set-url", "origin", "git@github.com:someone/other.git")
    with pytest.raises(RestoreError, match="Repository mismatch"):
        restore_run(rm.backup_dir, str(tmp_path / "restored"), build_venv=False)


def test_restore_accepts_ssh_and_https_forms(repo: Path, tmp_path: Path):
    _git(repo, "remote", "add", "origin", "https://github.com/someone/project.git")
    rm = _run(repo, tmp_path / "backups", "r2", torch.nn.Linear(2, 2).state_dict())
    _git(repo, "remote", "set-url", "origin", "git@github.com:someone/project.git")
    restore_run(rm.backup_dir, str(tmp_path / "restored"), build_venv=False)


def test_partition_packages_reinstalls_in_repo_projects_as_editable(tmp_path: Path):
    from tunalab.restore import _partition_packages
    (tmp_path / "libs" / "mylib").mkdir(parents=True)
    (tmp_path / "libs" / "mylib" / "pyproject.toml").write_text('[project]\nname = "My_Lib"\n')
    pinned, local = _partition_packages(
        {"numpy": "2.1.0", "my-lib": "0.3.0", "# Editable install with no version control (x": "1)"}, tmp_path,
    )
    assert pinned == ["numpy==2.1.0"]
    assert local == [tmp_path / "libs" / "mylib"]
