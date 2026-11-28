import json
import os
import subprocess
import datetime
import logging
import signal
import sys
import tempfile
import threading
from typing import Optional, Dict, Any, List, Mapping, Tuple, Union, Callable
import random
import platform
import shutil
import socket
import hashlib

import torch
import torch.distributed as dist
import numpy as np

from tunalab.protocols import DaemonHook, StorageBackend
from tunalab.distributed import cpu_barrier
from tunalab import distributed as _distributed


# Untracked files above this size are left out of the uncommitted-changes patch and the
# snapshot commit, and listed (path + size) in git_info.json instead. Reading them would
# stall startup (a stray multi-GB file in the checkout is read in full) for content that
# isn't source code anyway.
DEFAULT_MAX_UNTRACKED_FILE_BYTES = 10 * 1024 * 1024

# Hidden ref namespace that keeps snapshot commits alive: never shown by `git branch`,
# not fetched by default clones, never moved once written.
SNAPSHOT_REF_NAMESPACE = "refs/tunalab/runs"

# `tunalab repro restore` writes a manifest ({"rng_states": {rank: path}, "torch_repro_settings": {...}})
# and points this variable at it; a ReproducibilityManager with restore_state=True applies it.
RESTORE_MANIFEST_ENV = "TUNALAB_RESTORE_MANIFEST"


logger = logging.getLogger(__name__)


def get_rng_state():
    """
    Captures the complete RNG state for reproducibility.
    
    Includes:
    - PyTorch CPU RNG state
    - CUDA RNG states for all devices (if CUDA is available)
    - NumPy RNG state
    - Python random module state
    
    This matches what PyTorch Lightning's seed_everything captures.
    """
    state = {
        'torch': torch.get_rng_state(),
        'numpy': np.random.get_state(),
        'random': random.getstate(),
    }
    
    # Capture CUDA RNG states for all devices (if CUDA is available)
    if torch.cuda.is_available():
        state['torch_cuda'] = torch.cuda.get_rng_state_all()
        state['cuda_device_count'] = torch.cuda.device_count()
    else:
        state['torch_cuda'] = None
        state['cuda_device_count'] = 0
    
    return state


def compute_file_hash(filepath: str) -> Optional[str]:
    """Computes the SHA-256 hash of a file."""
    if not os.path.exists(filepath):
        return None
    sha256_hash = hashlib.sha256()
    try:
        with open(filepath, "rb") as f:
            # Read and update hash string value in blocks of 4K
            for byte_block in iter(lambda: f.read(4096), b""):
                sha256_hash.update(byte_block)
        return sha256_hash.hexdigest()
    except (IOError, OSError):
        return None


def get_git_commit_hash(repo_path: Optional[str] = None) -> Optional[str]:
    """Retrieves the current git commit hash for the given repository."""
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"], text=True, cwd=repo_path
        ).strip()
    except (subprocess.CalledProcessError, FileNotFoundError):
        return None


def get_git_remote_url(repo_path: Optional[str] = None) -> Optional[str]:
    """Retrieves the git remote URL for the given repository."""
    try:
        return subprocess.check_output(
            ["git", "config", "--get", "remote.origin.url"], text=True, cwd=repo_path
        ).strip()
    except (subprocess.CalledProcessError, FileNotFoundError):
        return None


def get_git_branch(repo_path: Optional[str] = None) -> Optional[str]:
    """Retrieves the current git branch name for the given repository."""
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "--abbrev-ref", "HEAD"], text=True, cwd=repo_path
        ).strip()
    except (subprocess.CalledProcessError, FileNotFoundError):
        return None


def is_git_dirty(repo_path: Optional[str] = None) -> bool:
    """Checks if the git working directory has uncommitted changes."""
    try:
        # Check for modified files
        result = subprocess.run(
            ["git", "diff", "--quiet"], 
            capture_output=True,
            cwd=repo_path,
        )
        if result.returncode != 0:
            return True
            
        # Check for untracked files
        result = subprocess.check_output(
            ["git", "ls-files", "--others", "--exclude-standard"],
            text=True,
            cwd=repo_path,
        )
        return bool(result.strip())
    except (subprocess.CalledProcessError, FileNotFoundError):
        return False


def split_untracked_files(
    repo_path: Optional[str] = None,
    max_file_bytes: Optional[int] = DEFAULT_MAX_UNTRACKED_FILE_BYTES,
) -> Tuple[List[str], List[Dict[str, Any]]]:
    """Untracked, non-ignored files split into ``(included, excluded)`` by size.

    ``included`` holds repo-relative paths at or under ``max_file_bytes``; ``excluded``
    holds ``{"path", "size_bytes"}`` for the rest. Sizes come from ``stat``, so a huge file
    costs nothing to exclude.
    """
    root_path = repo_path or os.getcwd()
    try:
        out = subprocess.check_output(
            ["git", "ls-files", "-z", "--others", "--exclude-standard"], cwd=root_path,
        )
    except (subprocess.CalledProcessError, FileNotFoundError):
        return [], []
    included, excluded = [], []
    for rel in filter(None, out.decode("utf-8", errors="surrogateescape").split("\0")):
        try:
            size = os.path.getsize(os.path.join(root_path, rel))
        except OSError:
            continue
        if max_file_bytes is not None and size > max_file_bytes:
            excluded.append({"path": rel, "size_bytes": size})
        else:
            included.append(rel)
    return included, excluded


def create_git_patch(
    repo_path: Optional[str] = None,
    max_untracked_file_bytes: Optional[int] = DEFAULT_MAX_UNTRACKED_FILE_BYTES,
) -> Optional[str]:
    """Creates a patch string containing all uncommitted changes for a repo.

    Untracked text files are appended as new-file hunks; binary files and those over
    ``max_untracked_file_bytes`` are skipped (see ``split_untracked_files``).
    """
    root_path = repo_path or os.getcwd()
    try:
        # Get all changes (staged and unstaged)
        diff_output = subprocess.check_output(
            ["git", "diff", "HEAD"],
            text=True,
            cwd=root_path,
        )

        untracked_files, _ = split_untracked_files(root_path, max_untracked_file_bytes)

        # Add untracked files to the patch
        for file_path in untracked_files:
            if file_path:  # Skip empty strings
                try:
                    file_on_disk = os.path.join(root_path, file_path)
                    with open(file_on_disk, 'r') as f:
                        file_content = f.read()
                    diff_output += f"\ndiff --git a/{file_path} b/{file_path}\n"
                    diff_output += f"new file mode 100644\n"
                    diff_output += f"index 0000000..1234567\n"
                    diff_output += f"--- /dev/null\n"
                    diff_output += f"+++ b/{file_path}\n"
                    diff_output += f"@@ -0,0 +1,{len(file_content.split(chr(10)))} @@\n"
                    for line in file_content.split('\n'):
                        diff_output += f"+{line}\n"
                except (IOError, UnicodeDecodeError):
                    # Skip binary or unreadable files
                    pass
        
        return diff_output if diff_output.strip() else None
    except (subprocess.CalledProcessError, FileNotFoundError):
        return None


def get_package_versions() -> Dict[str, Any]:
    """Retrieves versions of installed packages."""
    try:
        result = subprocess.check_output(
            [sys.executable, "-m", "pip", "freeze"], text=True
        )
        return {
            line.split("==")[0]: line.split("==")[1]
            for line in result.strip().split("\n")
            if "==" in line
        }
    except Exception as e:
        return {"error": f"Could not run 'pip freeze': {e}"}


def get_run_invocation_info() -> Dict[str, Any]:
    """
    Captures command-line arguments and a filtered snapshot of environment variables
    relevant to training/distributed execution.
    """
    # Focus on knobs that meaningfully affect runtime behavior; avoid dumping full env.
    prefixes = (
        "CUDA_",
        "NCCL_",
        "OMP_",
        "WORLD_SIZE",
        "RANK",
        "LOCAL_RANK",
        "SLURM_",
        "MASTER_ADDR",
        "MASTER_PORT",
    )
    extra_keys = (
        "PYTHONHASHSEED",
        "PYTHONPATH",
        "VIRTUAL_ENV",
    )
    env_filtered: Dict[str, Any] = {}
    for k, v in os.environ.items():
        if any(k.startswith(prefix) for prefix in prefixes) or k in extra_keys:
            env_filtered[k] = v
    return {
        "argv": list(sys.argv),
        "env": env_filtered,
    }


def get_torch_determinism_info() -> Dict[str, Any]:
    """
    Introspects PyTorch determinism and precision-related knobs.
    """
    info: Dict[str, Any] = {}

    # Deterministic algorithms switch
    try:
        if hasattr(torch, "are_deterministic_algorithms_enabled"):
            info["deterministic_algorithms"] = torch.are_deterministic_algorithms_enabled()
    except Exception as e:  # pragma: no cover - very defensive
        info["deterministic_algorithms_error"] = str(e)

    # Default dtype and float32 matmul precision (PyTorch 2.x+)
    try:
        info["default_dtype"] = str(torch.get_default_dtype())
    except Exception:
        pass

    if hasattr(torch, "get_float32_matmul_precision"):
        try:
            info["float32_matmul_precision"] = torch.get_float32_matmul_precision()
        except Exception:
            pass

    # cuDNN / CUDA backend knobs
    cudnn_info: Dict[str, Any] = {}
    if hasattr(torch.backends, "cudnn"):
        for attr in ("deterministic", "benchmark", "allow_tf32"):
            if hasattr(torch.backends.cudnn, attr):
                cudnn_info[attr] = getattr(torch.backends.cudnn, attr)
    if cudnn_info:
        info["cudnn"] = cudnn_info

    cuda_matmul_info: Dict[str, Any] = {}
    if hasattr(torch.backends, "cuda") and hasattr(torch.backends.cuda, "matmul"):
        matmul = torch.backends.cuda.matmul
        for attr in ("allow_tf32", "allow_fp16_reduced_precision_reduction"):
            if hasattr(matmul, attr):
                cuda_matmul_info[attr] = getattr(matmul, attr)
    if cuda_matmul_info:
        info["cuda_matmul"] = cuda_matmul_info

    return info


def apply_torch_determinism_settings(settings: Dict[str, Any]) -> None:
    """Apply settings in the shape ``get_torch_determinism_info`` records."""
    if "deterministic_algorithms" in settings:
        torch.use_deterministic_algorithms(bool(settings["deterministic_algorithms"]))
    if "float32_matmul_precision" in settings and hasattr(torch, "set_float32_matmul_precision"):
        torch.set_float32_matmul_precision(settings["float32_matmul_precision"])
    for attr, value in (settings.get("cudnn") or {}).items():
        if hasattr(torch.backends, "cudnn") and hasattr(torch.backends.cudnn, attr):
            setattr(torch.backends.cudnn, attr, value)
    for attr, value in (settings.get("cuda_matmul") or {}).items():
        if hasattr(torch.backends, "cuda") and hasattr(torch.backends.cuda.matmul, attr):
            setattr(torch.backends.cuda.matmul, attr, value)


def get_distributed_topology() -> Dict[str, Any]:
    """
    Returns a lightweight snapshot of the distributed topology.
    """
    is_avail = torch.distributed.is_available()
    is_init = is_avail and torch.distributed.is_initialized()
    
    if is_init:
        world_size = torch.distributed.get_world_size()
        rank = torch.distributed.get_rank()
        # Try to infer local_rank from env vars since torch.distributed doesn't expose it directly
        local_rank = int(os.environ.get("LOCAL_RANK", 0))
    else:
        world_size = 1
        rank = 0
        local_rank = 0

    topology: Dict[str, Any] = {
        "is_initialized": is_init,
        "is_distributed": bool(is_init and world_size > 1),
        "world_size": world_size,
        "rank": rank,
        "local_rank": local_rank,
    }

    return topology


def get_software_environment_info() -> Dict[str, Any]:
    """
    Captures the software environment: Python / PyTorch versions, installed packages,
    and PyTorch determinism / precision knobs.
    """
    return {
        "python_version": sys.version,
        "package_versions": get_package_versions(),
        "torch_repro_settings": get_torch_determinism_info(),
    }


def get_runtime_environment_info() -> Dict[str, Any]:
    """
    Captures the runtime environment: devices and distributed topology.
    """
    cuda_available = torch.cuda.is_available()
    device_count = torch.cuda.device_count() if cuda_available else 0

    # Basic device names list (kept for backwards compatibility)
    devices = [
        torch.cuda.get_device_name(i) for i in range(device_count)
    ] if cuda_available else []

    # Richer device properties
    device_properties = []
    if cuda_available:
        for idx in range(device_count):
            try:
                name = torch.cuda.get_device_name(idx)
                capability = torch.cuda.get_device_capability(idx)
                props = torch.cuda.get_device_properties(idx)
                total_memory = getattr(props, "total_memory", None)
            except Exception:
                name = devices[idx] if idx < len(devices) else f"cuda:{idx}"
                capability = None
                total_memory = None

            device_properties.append(
                {
                    "index": idx,
                    "name": name,
                    "capability": capability,
                    "total_memory_bytes": int(total_memory) if total_memory is not None else None,
                }
            )

    # OS / platform information
    os_info = {
        "system": platform.system(),
        "release": platform.release(),
        "version": platform.version(),
        "machine": platform.machine(),
        "processor": platform.processor(),
    }

    # CUDA / driver versions (best-effort)
    cuda_runtime: Dict[str, Any] = {
        "torch_cuda_version": getattr(torch.version, "cuda", None),
        "cudnn_version": None,
        "nvidia_driver_version": None,
    }
    try:
        if hasattr(torch.backends, "cudnn") and hasattr(torch.backends.cudnn, "version"):
            cuda_runtime["cudnn_version"] = torch.backends.cudnn.version()
    except Exception:
        pass

    try:
        # This will fail gracefully on systems without nvidia-smi
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"],
            text=True,
        )
        first_line = out.strip().splitlines()[0].strip() if out.strip() else None
        cuda_runtime["nvidia_driver_version"] = first_line
    except Exception:
        pass

    return {
        "cuda_available": cuda_available,
        "device_count": device_count,
        "devices": devices,
        "device_properties": device_properties,
        "distributed": get_distributed_topology(),
        "os": os_info,
        "cuda_runtime": cuda_runtime,
    }


def _build_github_url(commit_hash: Optional[str], remote_url: Optional[str]) -> Optional[str]:
    """Best-effort construction of a GitHub commit URL from a remote+hash."""
    if not commit_hash or not remote_url:
        return None
    if "github.com" not in remote_url:
        return None

    if remote_url.startswith("git@github.com:"):
        repo_path = remote_url.replace("git@github.com:", "").replace(".git", "")
        return f"https://github.com/{repo_path}/commit/{commit_hash}"
    # HTTPS or other GitHub-style URL
    repo_path = remote_url.split("github.com/")[-1].replace(".git", "")
    return f"https://github.com/{repo_path}/commit/{commit_hash}"


def _sanitize_path_for_patch(path: str) -> str:
    """Sanitize a relative path for safe inclusion in a filename."""
    safe = path.replace(os.sep, "__")
    safe = safe.replace("..", "__")
    return safe or "root"


def get_git_submodules_info(
    output_dir: Optional[str] = None,
    repo_root: Optional[str] = None,
) -> Any:
    """
    Returns git metadata for all submodules (recursively), optionally writing
    patch files for dirty submodules into output_dir.
    """
    root = repo_root or os.getcwd()
    try:
        status = subprocess.check_output(
            ["git", "submodule", "status", "--recursive"],
            text=True,
            cwd=root,
        )
    except (subprocess.CalledProcessError, FileNotFoundError):
        return []

    submodules = []

    for line in status.strip().splitlines():
        line = line.strip()
        if not line:
            continue

        parts = line.split()
        if len(parts) < 2:
            continue
        # Format: "[+-]SHA path (branch)" – we only need the path here.
        rel_path = parts[1]
        sub_repo_path = os.path.abspath(os.path.join(root, rel_path))

        commit_hash = get_git_commit_hash(sub_repo_path)
        remote_url = get_git_remote_url(sub_repo_path)
        branch = get_git_branch(sub_repo_path)
        git_is_dirty = is_git_dirty(sub_repo_path)
        github_url = _build_github_url(commit_hash, remote_url)

        info: Dict[str, Any] = {
            "path": rel_path,
            "repo_path": sub_repo_path,
            "commit_hash": commit_hash,
            "branch": branch,
            "remote_url": remote_url,
            "github_url": github_url,
            "git_is_dirty": git_is_dirty,
        }

        if git_is_dirty and output_dir is not None:
            patch_content = create_git_patch(sub_repo_path)
            if patch_content:
                safe_name = _sanitize_path_for_patch(rel_path)
                patch_file = os.path.join(
                    output_dir, f"uncommitted_changes.submodule.{safe_name}.patch"
                )
                try:
                    with open(patch_file, "w") as f:
                        f.write(patch_content)
                    info["patch_file"] = patch_file
                    info["patch_file_hash"] = compute_file_hash(patch_file)
                except OSError:
                    # Best-effort; if we can't write the patch file, we just skip it.
                    pass

        submodules.append(info)

    return submodules


def get_git_superprojects_info(output_dir: Optional[str] = None) -> Any:
    """
    Returns git metadata for any enclosing superprojects (if this repo is used
    as a submodule), walking up through nested superprojects if present.
    """
    superprojects = []
    seen_paths = set()
    current_path = os.getcwd()

    while True:
        try:
            super_root = subprocess.check_output(
                ["git", "rev-parse", "--show-superproject-working-tree"],
                text=True,
                cwd=current_path,
            ).strip()
        except (subprocess.CalledProcessError, FileNotFoundError):
            break

        if not super_root or super_root in seen_paths:
            break

        seen_paths.add(super_root)

        commit_hash = get_git_commit_hash(super_root)
        remote_url = get_git_remote_url(super_root)
        branch = get_git_branch(super_root)
        git_is_dirty = is_git_dirty(super_root)
        github_url = _build_github_url(commit_hash, remote_url)

        info: Dict[str, Any] = {
            "path": super_root,
            "commit_hash": commit_hash,
            "branch": branch,
            "remote_url": remote_url,
            "github_url": github_url,
            "git_is_dirty": git_is_dirty,
        }

        # Also capture any submodules that live inside this superproject
        submodules = get_git_submodules_info(output_dir=output_dir, repo_root=super_root)
        if submodules:
            info["submodules"] = submodules

        if git_is_dirty and output_dir is not None:
            patch_content = create_git_patch(super_root)
            if patch_content:
                safe_name = _sanitize_path_for_patch(os.path.basename(super_root) or "superproject")
                idx = len(superprojects)
                patch_file = os.path.join(
                    output_dir,
                    f"uncommitted_changes.superproject.{idx}.{safe_name}.patch",
                )
                try:
                    with open(patch_file, "w") as f:
                        f.write(patch_content)
                    info["patch_file"] = patch_file
                    info["patch_file_hash"] = compute_file_hash(patch_file)
                except OSError:
                    pass

        superprojects.append(info)
        current_path = super_root

    return superprojects


def pin_commit_with_ref(commit_hash: str, repo_path: Optional[str] = None) -> Optional[str]:
    """Keep ``commit_hash`` alive against ``git gc`` via a ``refs/snapshots/<sha>`` ref.

    A recorded hash with no ref pointing at it survives only while some branch reaches
    it; once that branch is deleted or rebased away the commit lives on in the reflog
    alone, which expires, and restore silently breaks. The ref name is the hash, so
    pinning is idempotent. Best-effort: returns the ref name, or None on failure.
    """
    if not commit_hash:
        return None
    ref = f"refs/snapshots/{commit_hash}"
    try:
        subprocess.check_output(
            ["git", "update-ref", ref, commit_hash], text=True, stderr=subprocess.DEVNULL, cwd=repo_path,
        )
        return ref
    except (subprocess.CalledProcessError, FileNotFoundError) as e:
        logger.warning(f"Could not pin commit {commit_hash[:8]} with a snapshot ref: {e}")
        return None


def _git_out(args: List[str], cwd: Optional[str], env: Optional[Dict[str, str]] = None) -> Optional[str]:
    try:
        return subprocess.check_output(
            ["git", *args], text=True, cwd=cwd, stderr=subprocess.DEVNULL,
            env=None if env is None else {**os.environ, **env},
        ).strip()
    except (subprocess.CalledProcessError, FileNotFoundError):
        return None


def create_snapshot_commit(
    repo_path: Optional[str] = None,
    max_untracked_file_bytes: Optional[int] = DEFAULT_MAX_UNTRACKED_FILE_BYTES,
    push: bool = False,
    label: str = "run",
) -> Optional[str]:
    """Commit the working tree as it is now, without touching the index, HEAD or any branch.

    Builds a tree in a throwaway index (HEAD + tracked changes + untracked files up to
    ``max_untracked_file_bytes``), commits it with HEAD as parent, and anchors it at
    ``refs/tunalab/runs/<sha>``. The run's exact code is then one fetchable SHA, which
    ``git worktree add <dir> <sha>`` restores, instead of a patch that has to apply
    cleanly. With ``push=True`` the ref is also pushed to ``origin`` so other clones can
    fetch it by SHA.

    Returns the snapshot SHA, or None when the tree is clean (HEAD already is the code)
    or anything fails. Best-effort: a run is never blocked by this.
    """
    root = _git_out(["rev-parse", "--show-toplevel"], repo_path)
    head = _git_out(["rev-parse", "HEAD"], repo_path)
    git_dir = _git_out(["rev-parse", "--absolute-git-dir"], repo_path)  # a linked worktree's .git is a file
    if not (root and head and git_dir):
        return None

    fd, tmp_index = tempfile.mkstemp(dir=git_dir, prefix="tunalab_snapshot_index_")
    os.close(fd)
    os.unlink(tmp_index)  # git refuses to read an empty file as an index
    env = {"GIT_INDEX_FILE": tmp_index}
    try:
        # Start from a copy of the real index so staged-but-uncommitted new files are kept;
        # without one (nothing ever staged), start from HEAD.
        real_index = os.path.join(git_dir, "index")
        if os.path.exists(real_index):
            shutil.copyfile(real_index, tmp_index)
        elif _git_out(["read-tree", "HEAD"], root, env) is None:
            return None
        if _git_out(["add", "-u"], root, env) is None:
            return None
        included, _ = split_untracked_files(root, max_untracked_file_bytes)
        if included:
            subprocess.run(
                ["git", "add", "--pathspec-from-file=-", "--pathspec-file-nul"],
                input="\0".join(included).encode("utf-8", errors="surrogateescape"),
                cwd=root, env={**os.environ, **env}, capture_output=True,
            )
        tree = _git_out(["write-tree"], root, env)
    finally:
        try:
            os.unlink(tmp_index)
        except OSError:
            pass

    if not tree or tree == _git_out(["rev-parse", "HEAD^{tree}"], root):
        return None
    sha = _git_out(["commit-tree", tree, "-p", head, "-m", f"tunalab {label} snapshot"], root)
    if not sha:
        return None
    ref = f"{SNAPSHOT_REF_NAMESPACE}/{sha}"
    if _git_out(["update-ref", ref, sha], root) is None:
        return None
    if push:
        result = subprocess.run(["git", "push", "origin", f"{ref}:{ref}"], cwd=root, capture_output=True, text=True)
        if result.returncode != 0:
            logger.warning(f"Could not push snapshot ref {ref}: {result.stderr.strip()}")
    return sha


def _check_repo_pushed(repo_path: str) -> Optional[Dict[str, Optional[str]]]:
    """``{path, local_hash, remote_hash}`` if HEAD of ``repo_path`` isn't on origin, else None.

    Tries, in order: the upstream tracking branch; a same-named branch on origin; any ref
    on origin (detached HEAD). If none can be checked (no remote, offline) it warns and
    returns None.
    """
    local = _git_out(["rev-parse", "HEAD"], repo_path)
    if not local:
        return None
    upstream = _git_out(["rev-parse", "--abbrev-ref", "@{u}"], repo_path)
    if upstream:
        remote = _git_out(["rev-parse", upstream], repo_path)
        return None if remote == local else {"path": repo_path, "local_hash": local, "remote_hash": remote}
    branch = _git_out(["rev-parse", "--abbrev-ref", "HEAD"], repo_path)
    if branch and branch != "HEAD":
        out = _git_out(["ls-remote", "origin", f"refs/heads/{branch}"], repo_path)
        if out is not None:
            remote = out.split()[0] if out else None
            return None if remote == local else {"path": repo_path, "local_hash": local, "remote_hash": remote}
    out = _git_out(["ls-remote", "origin"], repo_path)
    if out is not None:
        remote_commits = {line.split()[0] for line in out.splitlines() if line.strip()}
        return None if local in remote_commits else {"path": repo_path, "local_hash": local, "remote_hash": None}
    logger.warning(f"Could not verify whether HEAD of {repo_path} is pushed (no reachable origin?)")
    return None


def find_unpushed_repos(repo_path: Optional[str] = None) -> List[Dict[str, Optional[str]]]:
    """Repos (this one, its submodules, enclosing superprojects) whose HEAD isn't on origin."""
    root = os.path.abspath(repo_path or os.getcwd())
    paths = [root]
    paths += [s["repo_path"] for s in get_git_submodules_info(repo_root=root)]
    paths += [s["path"] for s in get_git_superprojects_info()]
    return [r for r in (_check_repo_pushed(p) for p in paths) if r is not None]


def _broadcast_from_main(obj: Any) -> Any:
    """Rank 0's ``obj`` on every rank (identity when not distributed). Uses the Gloo
    group when one exists so it never waits on the NCCL watchdog."""
    if not (dist.is_available() and dist.is_initialized()):
        return obj
    payload = [obj]
    dist.broadcast_object_list(payload, src=0, group=_distributed._CPU_GROUP)
    return payload[0]


class ReproducibilityManager:
    """
    Manages the reproducibility of an experiment.
    This is the main user-facing context manager for experiment reproducibility.

    Every process writes ``<output_dir>/reproducibility/node_<host>_pid_<pid>/`` with its
    git info, runtime environment, invocation and RNG states. The main process also
    writes the software environment and uncommitted-change patches, pins the commit,
    snapshots a dirty tree as a commit, and uploads the output dir to the backup backend
    on exit.

    Args:
        output_dir: the run's output directory; must not already hold reproducibility artifacts.
        is_main_process: bool or zero-arg callable; required.
        backup_storage_backend: where the output dir is uploaded on exit (main process only).
        daemon_hook: notified at run start and end (main process only).
        backup_root: shortcut for ``FilesystemBackupBackend`` at a fresh
            ``<backup_root>/<user>/<YYYY-MM>/<DD>/<HH-MM-SS>`` dir; ignored when
            ``backup_storage_backend`` is given.
        max_untracked_file_bytes: untracked files above this are left out of the patch and
            snapshot and listed in ``git_info.json``; None for no cap.
        require_pushed: raise unless HEAD of this repo, its submodules and superprojects is on origin.
        push_snapshot: also push the snapshot commit's ref to origin.
        restore_state: on enter, apply the manifest at ``$TUNALAB_RESTORE_MANIFEST`` written by
            ``tunalab repro restore``: this rank's original initial RNG state and the original
            run's torch determinism/precision settings.
    """

    def __init__(
        self,
        output_dir: str,
        is_main_process: Union[bool, Callable[[], bool]] = None,
        backup_storage_backend: Optional[StorageBackend] = None,
        daemon_hook: Optional[DaemonHook] = None,
        *,
        backup_root: Optional[str] = None,
        max_untracked_file_bytes: Optional[int] = DEFAULT_MAX_UNTRACKED_FILE_BYTES,
        require_pushed: bool = False,
        push_snapshot: bool = False,
        restore_state: bool = False,
    ):
        if is_main_process is None:
            raise ValueError("is_main_process must be explicitly provided (bool or callable).")

        if callable(is_main_process):
            self._is_main_process_val = is_main_process()
        else:
            self._is_main_process_val = bool(is_main_process)

        dist_initialized = dist.is_available() and dist.is_initialized()
        self.rank = dist.get_rank() if dist_initialized else 0
        env_world_size = int(os.environ.get("WORLD_SIZE", "1") or 1)
        if env_world_size > 1 and not dist_initialized:
            raise RuntimeError(
                f"WORLD_SIZE={env_world_size} but torch.distributed is not initialized. Create the "
                "ReproducibilityManager after init_process_group() (or inside DistributedManager)."
            )
        if not self._is_main_process_val and not dist_initialized:
            logger.warning("ReproducibilityManager created with is_main_process=False outside a "
                           "process group; nothing will be uploaded from this process.")

        self.output_dir = os.path.abspath(output_dir)
        self._max_untracked_file_bytes = max_untracked_file_bytes
        self._push_snapshot = push_snapshot
        self._restore_state = restore_state

        # Unique subdirectory for this process's reproducibility artifacts
        self.hostname = socket.gethostname()
        self.pid = os.getpid()
        self._repro_subdir_name = f"node_{self.hostname}_pid_{self.pid}"
        repro_root = os.path.join(self.output_dir, "reproducibility")
        self._repro_dir = os.path.join(repro_root, self._repro_subdir_name)

        # The main process checks the output dir BEFORE any other rank writes into it, then
        # broadcasts the verdict so every rank raises together instead of the others hanging
        # in their next collective.
        error = None  # (exception class name, message), decided by the main process
        if self._is_main_process_val:
            if os.path.isdir(repro_root) and os.listdir(repro_root):
                error = ("ValueError",
                    f"Output directory '{self.output_dir}' already contains a 'reproducibility' folder. "
                    "To ensure reproducibility, please use a new, unique output directory for each run, "
                    "or ensure the target directory does not contain previous reproducibility artifacts."
                )
            else:
                os.makedirs(repro_root, exist_ok=True)
            if not error and require_pushed:
                unpushed = find_unpushed_repos()
                if unpushed:
                    lines = ["HEAD must be pushed to origin before this run starts (require_pushed=True):"]
                    lines += [f"  {r['path']}: local {r['local_hash'][:8]}, origin "
                              f"{(r['remote_hash'] or 'missing')[:8]}" for r in unpushed]
                    error = ("RuntimeError", "\n".join(lines))
        error = _broadcast_from_main(error)
        if error:
            raise {"ValueError": ValueError, "RuntimeError": RuntimeError}[error[0]](error[1])

        os.makedirs(self._repro_dir, exist_ok=True)

        if self._is_main_process_val:
            logger.info(
                f"Experiment output directory set: {self.output_dir}",
                extra={"output_dir": self.output_dir},
            )

        # Lazily populated caches for additional reproducibility metadata
        self._software_environment: Optional[Dict[str, Any]] = None
        self._runtime_environment: Optional[Dict[str, Any]] = None
        self._initial_rng_state: Optional[Dict[str, Any]] = None
        self._run_invocation: Optional[Dict[str, Any]] = None
        self._torch_determinism: Optional[Dict[str, Any]] = None
        self._distributed_topology: Optional[Dict[str, Any]] = None
        self._loaded_artifacts_lock = threading.Lock()
        self._handler_registry = None

        self._get_git_info()

        # Save artifacts for this process's reproducibility subdirectory
        git_info_file = os.path.join(self._repro_dir, "git_info.json")
        with open(git_info_file, "w") as f:
            json.dump(self.git_info, f, indent=2)
        logger.info(f"Saved git info to: {git_info_file}")

        # pip freeze is the slowest capture and identical on every rank: main process only.
        if self._is_main_process_val:
            self._software_environment = get_software_environment_info()
            software_env_file = os.path.join(self._repro_dir, "software_environment.json")
            with open(software_env_file, "w") as f:
                json.dump(self._software_environment, f, indent=2)
            logger.info(f"Saved software environment info to: {software_env_file}")

        self._runtime_environment = get_runtime_environment_info()
        runtime_env_file = os.path.join(self._repro_dir, "runtime_environment.json")
        with open(runtime_env_file, "w") as f:
            json.dump(self._runtime_environment, f, indent=2)
        logger.info(f"Saved runtime environment info to: {runtime_env_file}")

        self._initial_seed = torch.initial_seed()
        self._initial_rng_state = get_rng_state()
        rng_state_file = os.path.join(self._repro_dir, "rng_state_initial.pt")
        torch.save(self._initial_rng_state, rng_state_file)
        logger.info(f"Saved initial RNG state to: {rng_state_file}")

        self._run_invocation = get_run_invocation_info()
        run_invocation_file = os.path.join(self._repro_dir, "run_invocation.json")
        with open(run_invocation_file, "w") as f:
            json.dump(self._run_invocation, f, indent=2)
        logger.info(f"Saved run invocation info to: {run_invocation_file}")

        self.daemon_hook = daemon_hook

        self._is_shutting_down = False
        self.original_sigint_handler = None
        self.original_sigterm_handler = None

        if backup_storage_backend is None and backup_root is not None and self._is_main_process_val:
            from tunalab.backup import FilesystemBackupBackend, claim_backup_dir, default_backup_dir
            backup_storage_backend = FilesystemBackupBackend(claim_backup_dir(default_backup_dir(backup_root)))
        self.backup_storage_backend = backup_storage_backend
        if self.backup_storage_backend is None and self._is_main_process_val:
            logger.warning(f"No backup storage backend initialized. "
                f"Artifacts in {output_dir} may be lost or corrupted if edited/moved/deleted without a backup.")

    @property
    def backup_dir(self) -> Optional[str]:
        """Where this run's output dir is backed up, if the backend has a filesystem location."""
        return getattr(self.backup_storage_backend, "remote_dir", None)

    def _get_git_info(self):
        commit_hash = get_git_commit_hash()
        remote_url = get_git_remote_url()
        branch = get_git_branch()
        git_is_dirty = is_git_dirty()
        logger.debug(f"Git commit: {commit_hash}")
        logger.debug(f"Git branch: {branch}")
        logger.debug(f"Git dirty: {git_is_dirty}")

        github_url = _build_github_url(commit_hash, remote_url)

        self.git_info = {
            "commit_hash": commit_hash,
            "branch": branch,
            "remote_url": remote_url,
            "github_url": github_url,
            "git_is_dirty": git_is_dirty,
        }

        # Patches, pinning and the snapshot commit describe one working tree, identical on
        # every rank: the main process writes them; other ranks record the commit only.
        if not self._is_main_process_val:
            self.git_info["submodules"] = get_git_submodules_info(None)
            self.git_info["superprojects"] = get_git_superprojects_info(None)
            return

        if commit_hash:
            snapshot_ref = pin_commit_with_ref(commit_hash)
            if snapshot_ref:
                self.git_info["snapshot_ref"] = snapshot_ref

        if git_is_dirty and self.output_dir:
            _, excluded = split_untracked_files(max_file_bytes=self._max_untracked_file_bytes)
            if excluded:
                self.git_info["untracked_files_excluded"] = excluded
                logger.warning(
                    f"{len(excluded)} untracked file(s) over {self._max_untracked_file_bytes} bytes left out "
                    f"of the patch and snapshot (listed in git_info.json): "
                    + ", ".join(e["path"] for e in excluded[:5])
                )
            snapshot = create_snapshot_commit(
                max_untracked_file_bytes=self._max_untracked_file_bytes, push=self._push_snapshot,
            )
            if snapshot:
                self.git_info["snapshot_commit"] = snapshot

            patch_content = create_git_patch(max_untracked_file_bytes=self._max_untracked_file_bytes)
            if patch_content:
                patch_file = os.path.join(self._repro_dir, "uncommitted_changes.patch")
                try:
                    with open(patch_file, "w") as f:
                        f.write(patch_content)
                    self.git_info["patch_file"] = patch_file
                    self.git_info["patch_file_hash"] = compute_file_hash(patch_file)
                except OSError:
                    logger.warning(f"Failed to write main repo patch file to {patch_file}")

        # Collect submodule and superproject git metadata (and write their patches)
        self.git_info["submodules"] = get_git_submodules_info(self._repro_dir)
        self.git_info["superprojects"] = get_git_superprojects_info(self._repro_dir)

        # Log git info (without any large patch content, which we don't store)
        log_git_info = dict(self.git_info)
        logger.info(f"Git state captured", extra={"git_info": log_git_info})

    def _signal_handler(self, signum, frame):
        """Custom signal handler for graceful shutdown."""
        if self._is_shutting_down:
            return  # Avoid re-entrant calls
        self._is_shutting_down = True

        signal_name = "SIGINT" if signum == signal.SIGINT else "SIGTERM"
        logger.info(f"\n--- Interrupted by {signal_name}. Saving artifacts before exiting. ---")
        logger.warning(f"Received {signal_name}, attempting graceful shutdown.")

        # Best-effort capture of final RNG state before cleanup/upload
        try:
            self._save_final_rng_state()
        except Exception as e:
            logger.error(f"Failed to save final RNG state on signal {signal_name}: {e}", exc_info=True)

        # Perform cleanup and upload
        self._cleanup_and_upload(exc_type=signal_name)

        # Exit after saving
        sys.exit(1)

    def __enter__(self):
        """Sets up the experiment environment and captures git state."""
        if self._is_main_process_val:
            logger.info("Entering reproducibility manager")

            # Try to create symlink 'main' -> this process's subdir
            try:
                repro_root = os.path.join(self.output_dir, "reproducibility")
                symlink_path = os.path.join(repro_root, "main")
                # Remove existing if it exists (e.g. from a previous run if output_dir reused)
                if os.path.exists(symlink_path) or os.path.islink(symlink_path):
                    os.remove(symlink_path)
                os.symlink(self._repro_subdir_name, symlink_path)
            except OSError:
                pass # Best effort

            if self.daemon_hook:
                self.daemon_hook.on_run_start()

        # Every rank saves its own final RNG state on SIGINT/SIGTERM; handlers are restored
        # on every rank in __exit__.
        logger.debug("Registering signal handlers for graceful shutdown.")
        self.original_sigint_handler = signal.signal(signal.SIGINT, self._signal_handler)
        self.original_sigterm_handler = signal.signal(signal.SIGTERM, self._signal_handler)

        if self._restore_state:
            self._restore_from_manifest()

        return self

    def _restore_from_manifest(self) -> None:
        manifest_path = os.environ.get(RESTORE_MANIFEST_ENV)
        if not manifest_path or not os.path.exists(manifest_path):
            logger.warning(f"restore_state=True but ${RESTORE_MANIFEST_ENV} is unset or missing; nothing "
                           "restored (expected unless running from a `tunalab repro restore` env).")
            return
        with open(manifest_path, "r") as f:
            manifest = json.load(f)
        apply_torch_determinism_settings(manifest.get("torch_repro_settings") or {})
        rng_states = manifest.get("rng_states") or {}
        path = rng_states.get(str(self.rank))
        if path is None:
            logger.warning(f"Rank {self.rank} not in restore manifest {manifest_path} "
                           f"(ranks: {sorted(rng_states)}); RNG state not restored.")
            return
        self.set_rng_states(torch.load(path, weights_only=False))
        logger.info(f"Restored RNG state for rank {self.rank} from {path}")

    def _cleanup_and_upload(self, exc_type=None, exc_val=None):
        """Handles daemon hook cleanup and artifact uploading."""
        if not self._is_main_process_val:
            return

        # Call daemon hook on end, regardless of outcome
        if self.daemon_hook:
            self.daemon_hook.on_run_end()

        if self.backup_storage_backend and self.output_dir:
            if exc_type is not None:
                if exc_type in ("SIGINT", "SIGTERM"):
                    # The message is printed in the handler
                    logger.error(f"Experiment interrupted by {exc_type}. Partial artifacts saved.")
                else:
                    print(f"\n--- Experiment exited with an error. Attempting to save partial artifacts. ---")
                    logger.error(f"Experiment exited with error: {exc_type.__name__}: {exc_val}")

            logger.info("Finalizing experiment artifacts")

            try:
                self.backup_storage_backend.upload(source_dir=self.output_dir)
                logger.info(f"Artifacts uploaded to backup storage backend from {self.output_dir}")
            except Exception as e:
                print(f"[Reproducibility] Warning: Failed to upload artifacts: {e}")
                logger.error(f"Failed to upload artifacts: {e}", exc_info=True)

    def __exit__(self, exc_type, exc_val, exc_tb):
        """Cleans up and optionally uploads artifacts."""
        if self._is_shutting_down:
            return  # Shutdown is already being handled by the signal handler

        # Every rank logs its own traceback: when one rank fails, the launcher may tear the
        # others down before anything else reports it.
        if exc_type is not None:
            logger.error(
                f"Experiment exited with error on {self.hostname} pid {self.pid} (rank {self.rank})",
                exc_info=(exc_type, exc_val, exc_tb),
            )

        # Capture final RNG state at end of context (normal or error exit)
        try:
            self._save_final_rng_state()
        except Exception as e:
            logger.error(f"Failed to save final RNG state on __exit__: {e}", exc_info=True)

        # Perform cleanup and upload for normal exit or exception
        self._cleanup_and_upload(exc_type, exc_val)

        if self.original_sigint_handler is not None:
            signal.signal(signal.SIGINT, self.original_sigint_handler)
        if self.original_sigterm_handler is not None:
            signal.signal(signal.SIGTERM, self.original_sigterm_handler)

        # Peers wait for the main process to finish uploading. A Gloo barrier: the upload is
        # NFS I/O plus hashing every checkpoint, which can outlast the NCCL watchdog.
        #
        # Only on a CLEAN exit: on an exception this rank's peers are still mid-training and
        # never reach this barrier, so waiting would deadlock the job and swallow the
        # traceback until an opaque collective timeout. Skipping it lets the failing rank
        # exit and the launcher tear down the rest.
        if exc_type is None:
            cpu_barrier()

    def _save_final_rng_state(self) -> None:
        """Saves the final RNG state to disk."""
        if not self.output_dir:
            return
        rng_state = get_rng_state()
        rng_state_file = os.path.join(self._repro_dir, "rng_state_final.pt")
        torch.save(rng_state, rng_state_file)
        logger.info(f"Saved final RNG state to: {rng_state_file}")

    def record_loaded_artifacts(self, artifacts: Any) -> Dict[str, Any]:
        """Hash artifacts this run *loaded* into ``loaded_artifacts.json``.

        Checkpoints a run saves are hashed when the output dir is backed up; this covers
        the other direction, e.g. a pretrained checkpoint loaded from a path that may move
        later. An artifact is a filesystem path, an in-memory checkpoint (state_dict,
        ``torch.load`` result, tensor, ``nn.Module``), or other metadata recorded verbatim
        (e.g. a URI). A checkpoint path and the same checkpoint loaded in memory hash
        identically, so record before or after loading.

        ``artifacts`` is one value, a list/tuple of values, or a ``{label: value}`` mapping
        (always read as label -> value; wrap a raw state_dict as ``{"model": sd}``). Calls
        accumulate; each write is atomic.
        """
        if isinstance(artifacts, Mapping):
            items = dict(artifacts)
        elif isinstance(artifacts, (str, os.PathLike)):
            items = {os.fspath(artifacts): artifacts}
        elif isinstance(artifacts, (list, tuple)):
            items = {
                os.fspath(a) if isinstance(a, (str, os.PathLike)) else f"loaded_artifact_{i}": a
                for i, a in enumerate(artifacts)
            }
        else:
            items = {"loaded_checkpoint": artifacts}

        record_path = os.path.join(self._repro_dir, "loaded_artifacts.json")
        with self._loaded_artifacts_lock:
            record: Dict[str, Any] = {}
            if os.path.exists(record_path):
                with open(record_path, "r") as f:
                    record = json.load(f)
            for label, value in items.items():
                record[label] = self._describe_loaded_artifact(value)
            fd, tmp = tempfile.mkstemp(dir=self._repro_dir, prefix=".loaded_artifacts.", suffix=".tmp")
            try:
                with os.fdopen(fd, "w") as f:
                    json.dump(record, f, indent=2)
                os.replace(tmp, record_path)
            except BaseException:
                os.unlink(tmp)
                raise
        return record

    def _describe_loaded_artifact(self, value: Any) -> Any:
        from tunalab.hashing import compute_aggregate_hash, compute_tensor_hashes

        now = datetime.datetime.now(datetime.timezone.utc).isoformat()
        if isinstance(value, (str, os.PathLike)) and os.path.isfile(os.fspath(value)):
            path = os.fspath(value)
            if self._handler_registry is None:
                from tunalab.backup import create_default_registry
                self._handler_registry = create_default_registry()
            handler = self._handler_registry.get_handler(path, os.path.basename(path))
            return {"path": path, "recorded_utc": now, "handler": type(handler).__name__,
                    **handler.load_query_metadata(path)}

        obj = value.state_dict() if isinstance(value, torch.nn.Module) else value
        if isinstance(obj, (torch.Tensor, np.ndarray, Mapping, list, tuple)):
            tensor_hashes = compute_tensor_hashes(obj)
            if tensor_hashes:
                return {
                    "recorded_utc": now,
                    "tensors": tensor_hashes,
                    "aggregate": compute_aggregate_hash({"tensors": tensor_hashes}),
                    "hash_algorithm": "blake2b",
                    "source": "in_memory",
                }
        return value

    def get_worker_init_fn(
        self, user_fn: Optional[Callable[[int], None]] = None, epoch: Optional[int] = None,
    ) -> Callable[[int], None]:
        """DataLoader ``worker_init_fn`` seeded from this run's initial seed and rank.

        See ``tunalab.seeding.make_worker_init_fn``.
        """
        from tunalab.seeding import make_worker_init_fn
        return make_worker_init_fn(base_seed=self._initial_seed, rank=self.rank, epoch=epoch, user_fn=user_fn)

    def get_git_info(self) -> Dict[str, Any]:
        """Returns the git information captured for this experiment."""
        return self.git_info.copy()

    @property
    def software_environment(self) -> Dict[str, Any]:
        """Returns captured software environment information."""
        if self._software_environment is None:
            self._software_environment = get_software_environment_info()
        return self._software_environment.copy()

    @property
    def runtime_environment(self) -> Dict[str, Any]:
        """Returns captured runtime environment information."""
        if self._runtime_environment is None:
            self._runtime_environment = get_runtime_environment_info()
        return self._runtime_environment.copy()

    @property
    def run_invocation(self) -> Dict[str, Any]:
        """Returns the captured run invocation (argv + filtered env vars)."""
        if self._run_invocation is None:
            self._run_invocation = get_run_invocation_info()
        # Shallow copy is sufficient; nested values are simple types
        return self._run_invocation.copy()

    @property
    def torch_determinism(self) -> Dict[str, Any]:
        """Returns PyTorch determinism/precision settings snapshot."""
        if self._torch_determinism is None:
            self._torch_determinism = get_torch_determinism_info()
        return self._torch_determinism.copy()

    @property
    def distributed_topology(self) -> Dict[str, Any]:
        """Returns the distributed topology snapshot."""
        if self._distributed_topology is None:
            self._distributed_topology = get_distributed_topology()
        return self._distributed_topology.copy()

    @property
    def initial_rng_state(self) -> Dict[str, Any]:
        """Returns the RNG state that was captured at experiment start.

        If it was not captured yet on this process (e.g., non-main), returns the current RNG state.
        """
        if self._initial_rng_state is None:
            self._initial_rng_state = get_rng_state()
        return self._initial_rng_state

    @property
    def final_rng_state(self) -> Optional[Dict[str, Any]]:
        """Returns the RNG state captured at the end of the run, if available."""
        rng_state_file = os.path.join(self._repro_dir, "rng_state_final.pt")
        if os.path.exists(rng_state_file):
            # RNG state includes Python/numpy objects; use weights_only=False.
            return torch.load(rng_state_file, weights_only=False)
        return None

    def get_rng_states(self) -> Dict[str, Any]:
        """Returns the current RNG states for torch, numpy, and random."""
        return get_rng_state()

    def set_rng_states(self, rng_state: Dict[str, Any]) -> None:
        """
        Restores RNG states for torch, numpy, random, and CUDA devices.
        
        This matches PyTorch Lightning's seed_everything behavior by restoring
        all RNG states including CUDA device states.
        """
        torch.set_rng_state(rng_state["torch"])
        np.random.set_state(rng_state["numpy"])
        random.setstate(rng_state["random"])
        
        # Restore CUDA RNG states if available and present in the saved state
        if torch.cuda.is_available() and rng_state.get("torch_cuda") is not None:
            cuda_states = rng_state["torch_cuda"]
            saved_device_count = rng_state.get("cuda_device_count", len(cuda_states))
            current_device_count = torch.cuda.device_count()
            
            # Only restore if the device count matches
            if saved_device_count == current_device_count:
                torch.cuda.set_rng_state_all(cuda_states)
            else:
                logger.warning(
                    f"Cannot restore CUDA RNG states: device count mismatch "
                    f"(saved: {saved_device_count}, current: {current_device_count})"
                )
