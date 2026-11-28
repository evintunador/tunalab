import os
import subprocess
import json
from pathlib import Path
import shutil
import pytest
import signal
from unittest.mock import MagicMock, patch
import torch
import socket
import hashlib

from tunalab.reproducibility import (
    ReproducibilityManager,
    get_git_submodules_info,
    get_git_superprojects_info,
    compute_file_hash,
)


# --- Test Fixtures and Helpers ---

@pytest.fixture
def git_repo(tmp_path: Path) -> Path:
    """Creates a temporary git repository for testing."""
    repo_path = tmp_path / "test_repo"
    repo_path.mkdir()
    
    # Save current directory to restore later
    original_cwd = os.getcwd()
    
    try:
        os.chdir(repo_path)
        subprocess.run(["git", "init"], check=True, capture_output=True)
        subprocess.run(["git", "config", "user.name", "Test User"], check=True)
        subprocess.run(["git", "config", "user.email", "test@example.com"], check=True)
        
        (repo_path / "file1.txt").write_text("initial content")
        subprocess.run(["git", "add", "file1.txt"], check=True)
        subprocess.run(["git", "commit", "-m", "Initial commit"], check=True, capture_output=True)
        
        return repo_path
    finally:
        os.chdir(original_cwd)


class MockStorageBackend:
    """A mock storage backend that records calls for testing purposes."""
    def __init__(self, remote_dir: Path):
        self.upload_calls = []
        self.download_calls = []
        self.remote_dir = remote_dir

    def upload(self, source_dir: str):
        self.upload_calls.append(source_dir)
        # Simulate the upload by copying to a "remote" location
        if self.remote_dir.exists():
            shutil.rmtree(self.remote_dir)
        shutil.copytree(source_dir, self.remote_dir)

    def download(self, destination_dir: str):
        self.download_calls.append(destination_dir)
        # Simulate download by copying from the "remote" location
        if not self.remote_dir.exists():
            raise FileNotFoundError(f"Remote not found: {self.remote_dir}")
        shutil.copytree(self.remote_dir, destination_dir)


# --- Core Functionality Tests ---

def test_manager_requires_is_main_process(git_repo: Path):
    """Verify that is_main_process is a required argument."""
    runs_dir = git_repo / "experiments" / "test-exp" / "runs"
    with pytest.raises(ValueError, match="is_main_process must be explicitly provided"):
        ReproducibilityManager(output_dir=str(runs_dir))


def test_manager_clean_repo(git_repo: Path):
    """Verify manager behavior in a clean git repository."""
    original_cwd = os.getcwd()
    try:
        os.chdir(git_repo)
        runs_dir = git_repo / "experiments" / "test-exp" / "runs"
        with ReproducibilityManager(output_dir=str(runs_dir), is_main_process=True) as manager:
            output_dir = Path(manager.output_dir)
            assert output_dir.is_dir()

            # Check for process-specific subdirectory
            hostname = socket.gethostname()
            pid = os.getpid()
            repro_subdir = output_dir / "reproducibility" / f"node_{hostname}_pid_{pid}"
            assert repro_subdir.is_dir()

            # Check git_info.json (now in process-specific subfolder)
            git_info_file = repro_subdir / "git_info.json"
            assert git_info_file.exists()
            with open(git_info_file, "r") as f:
                git_info = json.load(f)
            assert not git_info["git_is_dirty"]
            # New git topology fields should be present, even if empty
            assert "submodules" in git_info
            assert "superprojects" in git_info
            assert isinstance(git_info["submodules"], list)
            assert isinstance(git_info["superprojects"], list)
        
            # Check that no patch file was created
            assert not (repro_subdir / "uncommitted_changes.patch").exists()
            
            # Check for symlink (best effort, might fail on some OS/perms)
            symlink = output_dir / "reproducibility" / "main"
            if symlink.exists():
                assert symlink.is_symlink()
                assert symlink.resolve() == repro_subdir
    finally:
        os.chdir(original_cwd)


@pytest.mark.parametrize("dirty_type", ["modified", "untracked"])
def test_manager_dirty_repo(git_repo: Path, dirty_type: str):
    """Verify manager behavior in a dirty git repository."""
    original_cwd = os.getcwd()
    try:
        os.chdir(git_repo)
        
        if dirty_type == "modified":
            (git_repo / "file1.txt").write_text("modified content")
        elif dirty_type == "untracked":
            (git_repo / "new_file.txt").write_text("untracked file")

        runs_dir = git_repo / "experiments" / "test-exp" / "runs"
        with ReproducibilityManager(output_dir=str(runs_dir), is_main_process=True) as manager:
            output_dir = Path(manager.output_dir)
            hostname = socket.gethostname()
            pid = os.getpid()
            repro_subdir = output_dir / "reproducibility" / f"node_{hostname}_pid_{pid}"
            
            assert repro_subdir.is_dir()

            # Check git_info.json
            git_info_file = repro_subdir / "git_info.json"
            assert git_info_file.exists()
            with open(git_info_file, "r") as f:
                git_info = json.load(f)
            assert git_info["git_is_dirty"]
        
            # Check that a patch file was created and is not empty
            patch_file = repro_subdir / "uncommitted_changes.patch"
            assert patch_file.exists()
            assert patch_file.read_text().strip() != ""

            # Verify patch file hash is present and correct
            assert "patch_file_hash" in git_info
            assert git_info["patch_file_hash"] is not None
            
            # Verify the hash matches the actual file content
            computed_hash = compute_file_hash(str(patch_file))
            assert git_info["patch_file_hash"] == computed_hash
            assert len(git_info["patch_file_hash"]) == 64 
    finally:
        os.chdir(original_cwd)


def test_manager_non_main_process(git_repo: Path):
    """Verify the manager behavior on non-main processes."""
    original_cwd = os.getcwd()
    try:
        os.chdir(git_repo)
        runs_dir = git_repo / "experiments" / "test-exp" / "runs"
        
        # Non-main process should still create its own repro directory and save artifacts
        with ReproducibilityManager(output_dir=str(runs_dir), is_main_process=False) as manager:
            assert manager._is_main_process_val is False
            
            output_dir = Path(manager.output_dir)
            hostname = socket.gethostname()
            pid = os.getpid()
            repro_subdir = output_dir / "reproducibility" / f"node_{hostname}_pid_{pid}"
            
            assert repro_subdir.is_dir()
            assert (repro_subdir / "git_info.json").exists()
            assert (repro_subdir / "runtime_environment.json").exists()
            assert (repro_subdir / "rng_state_initial.pt").exists()

    finally:
        os.chdir(original_cwd)


def test_manager_callable_is_main(git_repo: Path):
    """Verify that is_main_process can be a callable."""
    runs_dir = git_repo / "experiments" / "test-exp" / "runs"
    
    def is_main():
        return True
        
    with ReproducibilityManager(output_dir=str(runs_dir), is_main_process=is_main) as manager:
        assert manager._is_main_process_val is True


def test_manager_storage_upload(git_repo: Path, tmp_path: Path):
    """Verify that the manager calls the storage backend's upload method."""
    original_cwd = os.getcwd()
    try:
        os.chdir(git_repo)
        mock_storage = MockStorageBackend(remote_dir=tmp_path / "remote_storage")
        
        runs_dir = git_repo / "experiments" / "test-exp" / "runs"
        with ReproducibilityManager(
            output_dir=str(runs_dir),
            is_main_process=True,
            backup_storage_backend=mock_storage
        ) as manager:
            # Simulate creating an output file in the experiment dir
            (Path(manager.output_dir) / "results.txt").write_text("success")

        assert len(mock_storage.upload_calls) == 1
        
        # Check that the uploaded content is correct
        assert (tmp_path / "remote_storage" / "results.txt").read_text() == "success"
    finally:
        os.chdir(original_cwd)


def test_environment_snapshots_persisted_and_exposed(git_repo: Path):
    """Verify that software and runtime environment info are saved and exposed via the manager."""
    original_cwd = os.getcwd()
    try:
        os.chdir(git_repo)
        runs_dir = git_repo / "experiments" / "test-exp" / "runs"
        with ReproducibilityManager(output_dir=str(runs_dir), is_main_process=True) as manager:
            output_dir = Path(manager.output_dir)
            hostname = socket.gethostname()
            pid = os.getpid()
            repro_subdir = output_dir / "reproducibility" / f"node_{hostname}_pid_{pid}"
            
            assert repro_subdir.is_dir()

            # Software environment
            software_file = repro_subdir / "software_environment.json"
            assert software_file.exists()
            sw = json.loads(software_file.read_text())
            assert "python_version" in sw
            assert "package_versions" in sw
            assert "torch_repro_settings" in sw

            sw_prop = manager.software_environment
            assert isinstance(sw_prop, dict)
            assert "python_version" in sw_prop
            assert "torch_repro_settings" in sw_prop

            # Runtime environment
            runtime_file = repro_subdir / "runtime_environment.json"
            assert runtime_file.exists()
            rt = json.loads(runtime_file.read_text())
            assert "cuda_available" in rt
            assert "device_count" in rt
            assert "distributed" in rt

            rt_prop = manager.runtime_environment
            assert isinstance(rt_prop, dict)
            assert "cuda_available" in rt_prop
            assert "distributed" in rt_prop
    finally:
        os.chdir(original_cwd)


def test_initial_rng_state_persisted_and_exposed(git_repo: Path):
    """Verify that initial RNG state is saved and exposed via the manager."""
    original_cwd = os.getcwd()
    try:
        os.chdir(git_repo)
        runs_dir = git_repo / "experiments" / "test-exp" / "runs"
        with ReproducibilityManager(output_dir=str(runs_dir), is_main_process=True) as manager:
            output_dir = Path(manager.output_dir)
            hostname = socket.gethostname()
            pid = os.getpid()
            repro_subdir = output_dir / "reproducibility" / f"node_{hostname}_pid_{pid}"
            
            assert repro_subdir.is_dir()

            # File was written
            rng_file = repro_subdir / "rng_state_initial.pt"
            assert rng_file.exists()
            # RNG state includes non-tensor Python/numpy objects; use weights_only=False
            loaded = torch.load(rng_file, weights_only=False)
            assert isinstance(loaded, dict)
            for key in ("torch", "numpy", "random"):
                assert key in loaded

            # Properties/methods are available
            initial = manager.initial_rng_state
            assert isinstance(initial, dict)
            current = manager.get_rng_states()
            assert isinstance(current, dict)

            # Sanity check set_rng_states works round-trip for torch RNG
            rng_before = manager.get_rng_states()
            _ = torch.rand(1)  # change RNG
            manager.set_rng_states(rng_before)
            rng_after = manager.get_rng_states()
            assert torch.equal(rng_before["torch"], rng_after["torch"])
            
        # Final RNG state file should exist by the time context exits
        final_rng_file = repro_subdir / "rng_state_final.pt"
        assert final_rng_file.exists()
        final_state = torch.load(final_rng_file, weights_only=False)
        assert isinstance(final_state, dict)
        for key in ("torch", "numpy", "random"):
            assert key in final_state

    finally:
        os.chdir(original_cwd)


def test_run_invocation_persisted_and_exposed(git_repo: Path):
    """Verify that run invocation information is saved and exposed."""
    original_cwd = os.getcwd()
    try:
        os.chdir(git_repo)
        runs_dir = git_repo / "experiments" / "test-exp" / "runs"
        with ReproducibilityManager(output_dir=str(runs_dir), is_main_process=True) as manager:
            output_dir = Path(manager.output_dir)
            hostname = socket.gethostname()
            pid = os.getpid()
            repro_subdir = output_dir / "reproducibility" / f"node_{hostname}_pid_{pid}"
            
            assert repro_subdir.is_dir()

            inv_file = repro_subdir / "run_invocation.json"
            assert inv_file.exists()
            data = json.loads(inv_file.read_text())
            assert "argv" in data
            assert "env" in data
            assert isinstance(data["argv"], list)
            assert isinstance(data["env"], dict)

            # Property mirrors the file contents' structure
            ri = manager.run_invocation
            assert isinstance(ri, dict)
            assert "argv" in ri and isinstance(ri["argv"], list)
            assert "env" in ri and isinstance(ri["env"], dict)
    finally:
        os.chdir(original_cwd)


def test_daemon_hook_lifecycle(git_repo: Path):
    """Verify the DaemonHook's start and end methods are called."""
    original_cwd = os.getcwd()
    try:
        os.chdir(git_repo)
        mock_hook = MagicMock()
        
        runs_dir = git_repo / "experiments" / "test-exp" / "runs"
        
        with ReproducibilityManager(
            output_dir=str(runs_dir),
            is_main_process=True,
            daemon_hook=mock_hook
        ):
            # 1. Check on_run_start was called
            mock_hook.on_run_start.assert_called_once()

        # 2. Check on_run_end was called on __exit__
        mock_hook.on_run_end.assert_called_once()

    finally:
        os.chdir(original_cwd)


def test_daemon_hook_survives_exception(git_repo: Path):
    """Verify the hook's on_run_end is called even if the experiment fails."""
    original_cwd = os.getcwd()
    try:
        os.chdir(git_repo)
        mock_hook = MagicMock()
        
        runs_dir = git_repo / "experiments" / "test-exp" / "runs"
        
        with pytest.raises(ValueError, match="Experiment failed"):
            with ReproducibilityManager(
                output_dir=str(runs_dir),
                is_main_process=True,
                daemon_hook=mock_hook
            ):
                mock_hook.on_run_start.assert_called_once()
                raise ValueError("Experiment failed")

        # on_run_end should still be called
        mock_hook.on_run_end.assert_called_once()
    finally:
        os.chdir(original_cwd)


@pytest.mark.parametrize("sig", [signal.SIGINT, signal.SIGTERM])
def test_manager_signal_handling(git_repo: Path, tmp_path: Path, sig: int):
    """Verify that artifacts are saved on SIGINT or SIGTERM."""
    # This test might be flaky on some systems if signal handling is slow.
    original_cwd = os.getcwd()
    try:
        os.chdir(git_repo)
        mock_storage = MockStorageBackend(remote_dir=tmp_path / "remote_storage")
        runs_dir = git_repo / "experiments" / "test-exp" / "runs"

        with pytest.raises(SystemExit) as e:
            with ReproducibilityManager(
                output_dir=str(runs_dir),
                is_main_process=True,
                backup_storage_backend=mock_storage
            ) as manager:
                (Path(manager.output_dir) / "results.txt").write_text("partial success")
                os.kill(os.getpid(), sig)
                # The process should exit via the signal handler, so this is a failure.
                pytest.fail("Code continued execution after signal-induced exit.")

        assert e.value.code == 1
        assert len(mock_storage.upload_calls) == 1
        
        remote_file = tmp_path / "remote_storage" / "results.txt"
        assert remote_file.read_text() == "partial success"

    finally:
        os.chdir(original_cwd)


def test_output_dir_guard(git_repo: Path):
    """Verify that reusing an output directory with existing reproducibility artifacts raises an error."""
    runs_dir = git_repo / "experiments" / "test-exp" / "runs"
    
    # First run - creates artifacts
    with ReproducibilityManager(output_dir=str(runs_dir), is_main_process=True):
        pass
        
    # Second run - should fail because reproducibility folder exists and is not empty
    with pytest.raises(ValueError, match="already contains a 'reproducibility' folder"):
        ReproducibilityManager(output_dir=str(runs_dir), is_main_process=True)


def test_output_dir_guard_allows_clean_reuse(git_repo: Path):
    """Verify that reusing an output directory is allowed if it doesn't contain reproducibility artifacts."""
    runs_dir = git_repo / "experiments" / "test-exp" / "runs"
    runs_dir.mkdir(parents=True)
    
    # Create some non-reproducibility files
    (runs_dir / "some_log.txt").write_text("log content")
    
    # Should succeed
    with ReproducibilityManager(output_dir=str(runs_dir), is_main_process=True):
        pass


def test_git_helpers_no_submodules_or_superprojects(git_repo: Path):
    """Verify git helper functions return empty lists in a simple repo."""
    original_cwd = os.getcwd()
    try:
        os.chdir(git_repo)
        submodules = get_git_submodules_info(output_dir=None)
        superprojects = get_git_superprojects_info(output_dir=None)
        assert submodules == []
        assert superprojects == []
    finally:
        os.chdir(original_cwd)


def test_exit_barrier_skipped_on_exception(git_repo: Path):
    """The __exit__ barrier must run on a CLEAN exit but be SKIPPED on an
    exception exit.

    Rationale: on an exception the failing rank is unwinding due to an error
    (e.g. a one-rank CUDA OOM); its peers are still training and never reach the
    barrier, so blocking here would deadlock the whole job and mask the
    traceback (surfacing only as an opaque NCCL collective timeout). See the
    __exit__ barrier guard in reproducibility.py.
    """
    original_cwd = os.getcwd()
    try:
        os.chdir(git_repo)

        # Measure the DELTA that __exit__ adds. Each manager needs a fresh output
        # dir (the emptiness guard rejects a dir that already holds reproducibility
        # artifacts).

        # Clean exit → __exit__ adds a barrier.
        clean_dir = git_repo / "experiments" / "test-exp" / "runs_clean"
        with patch("tunalab.reproducibility.cpu_barrier") as mock_barrier:
            mgr = ReproducibilityManager(output_dir=str(clean_dir), is_main_process=True)
            with mgr:
                calls_at_enter = mock_barrier.call_count
            assert mock_barrier.call_count == calls_at_enter + 1, (
                "clean exit must add exactly one barrier"
            )

        # Exception exit → __exit__ adds NO barrier (no deadlock, traceback survives).
        err_dir = git_repo / "experiments" / "test-exp" / "runs_err"
        with patch("tunalab.reproducibility.cpu_barrier") as mock_barrier:
            mgr = ReproducibilityManager(output_dir=str(err_dir), is_main_process=True)
            with pytest.raises(RuntimeError, match="simulated one-rank failure"):
                with mgr:
                    calls_at_enter = mock_barrier.call_count
                    raise RuntimeError("simulated one-rank failure")
            assert mock_barrier.call_count == calls_at_enter, (
                "exception exit must NOT add a barrier"
            )
    finally:
        os.chdir(original_cwd)


# --- Snapshot commits, pinning, size caps ---

def _git(repo: Path, *args: str) -> str:
    return subprocess.check_output(["git", *args], cwd=repo, text=True).strip()


def _git_info(manager: ReproducibilityManager) -> dict:
    with open(Path(manager._repro_dir) / "git_info.json") as f:
        return json.load(f)


def test_clean_tree_pins_head_and_skips_snapshot(git_repo: Path, monkeypatch):
    monkeypatch.chdir(git_repo)
    head = _git(git_repo, "rev-parse", "HEAD")
    with ReproducibilityManager(output_dir=str(git_repo / "out"), is_main_process=True) as rm:
        info = _git_info(rm)
    assert info["snapshot_ref"] == f"refs/snapshots/{head}"
    assert _git(git_repo, "rev-parse", f"refs/snapshots/{head}") == head
    assert "snapshot_commit" not in info


def test_dirty_tree_snapshot_commit(git_repo: Path, monkeypatch):
    monkeypatch.chdir(git_repo)
    head = _git(git_repo, "rev-parse", "HEAD")
    (git_repo / "file1.txt").write_text("modified content")
    (git_repo / "new_file.py").write_text("print('hi')\n")
    (git_repo / "staged.txt").write_text("staged")
    _git(git_repo, "add", "staged.txt")
    index_before = _git(git_repo, "diff", "--cached", "--name-only")

    out_dir = git_repo / "out"
    with ReproducibilityManager(output_dir=str(out_dir), is_main_process=True) as rm:
        info = _git_info(rm)

    sha = info["snapshot_commit"]
    assert _git(git_repo, "rev-parse", f"refs/tunalab/runs/{sha}") == sha
    assert _git(git_repo, "rev-parse", f"{sha}^") == head
    assert _git(git_repo, "show", f"{sha}:file1.txt") == "modified content"
    assert _git(git_repo, "show", f"{sha}:new_file.py") == "print('hi')"
    assert _git(git_repo, "show", f"{sha}:staged.txt") == "staged"
    # The user's HEAD and index are untouched; the RM's own output dir is in the snapshot
    # only because this test writes it inside the repo.
    assert _git(git_repo, "rev-parse", "HEAD") == head
    assert _git(git_repo, "diff", "--cached", "--name-only") == index_before


def test_large_untracked_files_excluded(git_repo: Path, monkeypatch):
    monkeypatch.chdir(git_repo)
    (git_repo / "small.txt").write_text("x" * 10)
    (git_repo / "big.txt").write_text("y" * 5000)
    with ReproducibilityManager(
        output_dir=str(git_repo / "out"), is_main_process=True, max_untracked_file_bytes=1000,
    ) as rm:
        info = _git_info(rm)
        patch_text = (Path(rm._repro_dir) / "uncommitted_changes.patch").read_text()
    assert info["untracked_files_excluded"] == [{"path": "big.txt", "size_bytes": 5000}]
    assert "small.txt" in patch_text and "big.txt" not in patch_text
    tree = _git(git_repo, "ls-tree", "--name-only", info["snapshot_commit"]).split()
    assert "small.txt" in tree and "big.txt" not in tree


def test_snapshot_in_linked_worktree(git_repo: Path, tmp_path: Path, monkeypatch):
    wt = tmp_path / "wt"
    _git(git_repo, "worktree", "add", "-q", str(wt))
    (wt / "file1.txt").write_text("from worktree")
    monkeypatch.chdir(wt)
    with ReproducibilityManager(output_dir=str(tmp_path / "out"), is_main_process=True) as rm:
        sha = _git_info(rm)["snapshot_commit"]
    assert _git(git_repo, "show", f"{sha}:file1.txt") == "from worktree"


# --- Startup checks ---

def test_world_size_without_process_group_raises(git_repo: Path, monkeypatch):
    monkeypatch.chdir(git_repo)
    monkeypatch.setenv("WORLD_SIZE", "2")
    with pytest.raises(RuntimeError, match="not initialized"):
        ReproducibilityManager(output_dir=str(git_repo / "out"), is_main_process=True)


def test_require_pushed(git_repo: Path, tmp_path: Path, monkeypatch):
    remote = tmp_path / "remote.git"
    subprocess.run(["git", "init", "-q", "--bare", str(remote)], check=True)
    _git(git_repo, "remote", "add", "origin", str(remote))
    branch = _git(git_repo, "rev-parse", "--abbrev-ref", "HEAD")
    _git(git_repo, "push", "-q", "-u", "origin", branch)
    monkeypatch.chdir(git_repo)

    with ReproducibilityManager(output_dir=str(tmp_path / "ok"), is_main_process=True, require_pushed=True):
        pass

    (git_repo / "file1.txt").write_text("unpushed")
    _git(git_repo, "commit", "-qam", "unpushed")
    with pytest.raises(RuntimeError, match="must be pushed"):
        ReproducibilityManager(output_dir=str(tmp_path / "bad"), is_main_process=True, require_pushed=True)


# --- Loaded artifacts, worker seeds, RNG restore ---

def test_record_loaded_artifacts_path_matches_in_memory(git_repo: Path, tmp_path: Path, monkeypatch):
    monkeypatch.chdir(git_repo)
    model = torch.nn.Linear(4, 3)
    ckpt = tmp_path / "pretrained.pt"
    torch.save(model.state_dict(), ckpt)
    with ReproducibilityManager(output_dir=str(tmp_path / "out"), is_main_process=True) as rm:
        rm.record_loaded_artifacts(str(ckpt))
        record = rm.record_loaded_artifacts({"encoder": model, "source": "s3://bucket/key"})
    assert record[str(ckpt)]["aggregate"] == record["encoder"]["aggregate"]
    assert record[str(ckpt)]["handler"] == "PyTorchCheckpointHandler"
    assert record["source"] == "s3://bucket/key"
    on_disk = json.loads((Path(rm._repro_dir) / "loaded_artifacts.json").read_text())
    assert set(on_disk) == {str(ckpt), "encoder", "source"}


def test_worker_init_fn_differs_by_rank(git_repo: Path, tmp_path: Path, monkeypatch):
    monkeypatch.chdir(git_repo)
    with ReproducibilityManager(output_dir=str(tmp_path / "out"), is_main_process=True) as rm:
        draws = {}
        for rank in (0, 1):
            rm.rank = rank
            rm.get_worker_init_fn()(0)
            draws[rank] = torch.rand(1).item()
    assert draws[0] != draws[1]


def test_restore_state_from_manifest(git_repo: Path, tmp_path: Path, monkeypatch):
    monkeypatch.chdir(git_repo)
    torch.manual_seed(1234)
    with ReproducibilityManager(output_dir=str(tmp_path / "first"), is_main_process=True) as rm:
        expected = torch.rand(3)
        state_path = Path(rm._repro_dir) / "rng_state_initial.pt"
    manifest = tmp_path / "restore_manifest.json"
    manifest.write_text(json.dumps({
        "rng_states": {"0": str(state_path)},
        "torch_repro_settings": {"float32_matmul_precision": "medium"},
    }))
    monkeypatch.setenv("TUNALAB_RESTORE_MANIFEST", str(manifest))
    torch.manual_seed(999)
    previous = torch.get_float32_matmul_precision()
    try:
        with ReproducibilityManager(output_dir=str(tmp_path / "second"), is_main_process=True, restore_state=True):
            assert torch.equal(torch.rand(3), expected)
            assert torch.get_float32_matmul_precision() == "medium"
    finally:
        torch.set_float32_matmul_precision(previous)


def test_backup_root_backs_up_through_handlers(git_repo: Path, tmp_path: Path, monkeypatch):
    monkeypatch.chdir(git_repo)
    backup_root = tmp_path / "backups"
    with ReproducibilityManager(
        output_dir=str(tmp_path / "out"), is_main_process=True, backup_root=str(backup_root),
    ) as rm:
        torch.save(torch.nn.Linear(2, 2).state_dict(), Path(rm.output_dir) / "model.pt")
        backup_dir = Path(rm.backup_dir)
    assert backup_dir.is_relative_to(backup_root)
    assert (backup_dir / "model.pt.json").exists() and not (backup_dir / "model.pt").exists()
    assert (backup_dir / "reproducibility" / "main" / "git_info.json").exists()


# --- Two real processes over Gloo ---

def _two_rank_worker(rank: int, port: int, repo: str, out_dir: str, results: str):
    import torch.distributed as dist
    os.chdir(repo)
    os.environ.update(MASTER_ADDR="127.0.0.1", MASTER_PORT=str(port), RANK=str(rank), WORLD_SIZE="2")
    dist.init_process_group("gloo", rank=rank, world_size=2)
    try:
        with ReproducibilityManager(output_dir=out_dir, is_main_process=rank == 0) as rm:
            outcome = {"ok": True, "software_env": (Path(rm._repro_dir) / "software_environment.json").exists()}
    except ValueError as e:
        outcome = {"ok": False, "error": str(e)}
    Path(results, f"rank{rank}.json").write_text(json.dumps(outcome))
    dist.destroy_process_group()


def _spawn_two_ranks(repo: Path, out_dir: Path, tmp_path: Path) -> dict:
    import torch.multiprocessing as mp
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    results = tmp_path / f"results_{out_dir.name}"
    results.mkdir()
    mp.spawn(_two_rank_worker, args=(port, str(repo), str(out_dir), str(results)), nprocs=2, join=True)
    return {r: json.loads((results / f"rank{r}.json").read_text()) for r in (0, 1)}


def test_two_ranks_clean_start(git_repo: Path, tmp_path: Path):
    outcome = _spawn_two_ranks(git_repo, tmp_path / "out_clean", tmp_path)
    assert outcome[0] == {"ok": True, "software_env": True}
    assert outcome[1] == {"ok": True, "software_env": False}


def test_two_ranks_reused_output_dir_all_raise(git_repo: Path, tmp_path: Path):
    out_dir = tmp_path / "out_reused"
    (out_dir / "reproducibility" / "node_old_pid_1").mkdir(parents=True)
    outcome = _spawn_two_ranks(git_repo, out_dir, tmp_path)
    for rank in (0, 1):
        assert outcome[rank]["ok"] is False
        assert "already contains a 'reproducibility' folder" in outcome[rank]["error"]
