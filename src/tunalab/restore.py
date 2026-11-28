"""Rebuild a recorded run's code, environment and initial state in a fresh directory.

``restore_run`` reads a run's reproducibility artifacts (the run dir or its backup) and,
inside ``work_dir``:

* checks out the run's code into ``work_dir/code`` as a new ``git worktree`` of the
  current repo: the snapshot commit when the run recorded one, else its commit plus the
  saved patch; submodules are moved to their recorded commits and patched;
* optionally builds ``work_dir/venv`` with the recorded package versions, re-installing
  packages that live in the checked-out code as editables;
* writes ``work_dir/restore_manifest.json`` (each rank's initial RNG state and the run's
  torch determinism settings), applied by ``ReproducibilityManager(restore_state=True)``;
* writes ``work_dir/activate.sh``, which activates the venv, exports
  ``TUNALAB_RESTORE_MANIFEST`` and enters the code dir.

The caller's checkout, index and branches are never modified.
"""
import json
import logging
import os
import re
import shutil
import subprocess
import sys
import venv
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

try:
    import tomllib
except ModuleNotFoundError:  # Python < 3.11
    tomllib = None

from tunalab.match import main_reproducibility_dir
from tunalab.reproducibility import (
    RESTORE_MANIFEST_ENV,
    get_git_remote_url,
    get_runtime_environment_info,
)


logger = logging.getLogger(__name__)

_PKG_NAME = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*$")


class RestoreError(RuntimeError):
    pass


@dataclass
class RestoreResult:
    code_dir: Path
    commit: str
    used_snapshot: bool
    manifest_path: Path
    activate_script: Path
    venv_dir: Optional[Path]
    warnings: List[str] = field(default_factory=list)


def _run(args: List[str], cwd: Optional[Path] = None, check: bool = True, **kw) -> subprocess.CompletedProcess:
    return subprocess.run(args, cwd=cwd, check=check, capture_output=True, text=True, **kw)


def _normalize_remote(url: Optional[str]) -> str:
    if not url:
        return ""
    url = url.strip()
    if url.endswith(".git"):
        url = url[:-4]
    m = re.match(r"^[\w.-]+@([\w.-]+):(.+)$", url)  # scp-like ssh: git@host:owner/repo
    if m:
        url = f"https://{m.group(1)}/{m.group(2)}"
    return url.rstrip("/").lower()


def _have_commit(repo: Path, sha: str) -> bool:
    return _run(["git", "cat-file", "-e", f"{sha}^{{commit}}"], cwd=repo, check=False).returncode == 0


def _ensure_commit(repo: Path, sha: str) -> bool:
    """True if ``sha`` is (or after fetching it from origin, becomes) available locally."""
    if _have_commit(repo, sha):
        return True
    _run(["git", "fetch", "--quiet", "origin", sha], cwd=repo, check=False)
    return _have_commit(repo, sha)


def _load_json(path: Path) -> Dict[str, Any]:
    try:
        return json.loads(path.read_text())
    except (OSError, json.JSONDecodeError):
        return {}


def _sanitize(path: str) -> str:
    return path.replace(os.sep, "__").replace("..", "__") or "root"


def _rng_states(node_dir: Path) -> Dict[str, str]:
    states = {}
    for node in sorted(node_dir.parent.glob("node_*")):
        rng = node / "rng_state_initial.pt"
        if not rng.exists():
            continue
        rank = _load_json(node / "runtime_environment.json").get("distributed", {}).get("rank", 0)
        states[str(rank)] = str(rng.resolve())
    return states


def _environment_warnings(runtime: Dict[str, Any], software: Dict[str, Any]) -> List[str]:
    now = get_runtime_environment_info()
    warnings = []
    rec_py = (software.get("python_version") or "").split()[:1]
    if rec_py and rec_py != sys.version.split()[:1]:
        warnings.append(f"Python {rec_py[0]} recorded, running {sys.version.split()[0]}")
    for key in ("system", "machine"):
        a, b = runtime.get("os", {}).get(key), now["os"].get(key)
        if a and a != b:
            warnings.append(f"OS {key}: {a} recorded, {b} here")
    if runtime.get("devices") and runtime["devices"] != now["devices"]:
        warnings.append(f"GPUs: {runtime['devices']} recorded, {now['devices']} here")
    for key in ("torch_cuda_version", "nvidia_driver_version"):
        a, b = runtime.get("cuda_runtime", {}).get(key), now["cuda_runtime"].get(key)
        if a and a != b:
            warnings.append(f"{key}: {a} recorded, {b} here")
    world = runtime.get("distributed", {}).get("world_size", 1)
    if world > 1:
        warnings.append(f"Run used world_size={world}; relaunch with the same launcher and process count")
    return warnings


def _editable_sources(code_dir: Path) -> Dict[str, Path]:
    """Normalized project name -> dir, for every pyproject.toml in the checked-out code."""
    found = {}
    if tomllib is None:
        return found
    for pyproject in code_dir.rglob("pyproject.toml"):
        if any(part in (".venv", "venv", "node_modules") for part in pyproject.parts):
            continue
        try:
            name = tomllib.loads(pyproject.read_text()).get("project", {}).get("name")
        except Exception:
            continue
        if name:
            found[re.sub(r"[-_.]+", "-", name).lower()] = pyproject.parent
    return found


def _partition_packages(versions: Dict[str, str], code_dir: Path) -> Tuple[List[str], List[Path]]:
    editables = _editable_sources(code_dir)
    pinned, local = [], []
    for name, version in versions.items():
        if not _PKG_NAME.match(name):
            continue  # e.g. pip freeze comment lines
        source = editables.get(re.sub(r"[-_.]+", "-", name).lower())
        if source is not None:
            local.append(source)
        else:
            pinned.append(f"{name}=={version.strip()}")
    return pinned, local


def _build_venv(venv_dir: Path, versions: Dict[str, str], code_dir: Path, warnings: List[str]) -> None:
    uv = shutil.which("uv")
    if uv:
        _run([uv, "venv", "-q", "--python", sys.executable, str(venv_dir)])
        install = [uv, "pip", "install", "--python", str(venv_dir / "bin" / "python")]
    else:
        venv.create(venv_dir, with_pip=True)
        install = [str(venv_dir / "bin" / "python"), "-m", "pip", "install"]
    pinned, local = _partition_packages(versions, code_dir)
    req = venv_dir.parent / "restored_requirements.txt"
    req.write_text("\n".join(pinned) + "\n")
    result = _run([*install, "-r", str(req)], check=False)
    if result.returncode != 0:
        warnings.append(f"Installing pinned packages failed; venv may be incomplete:\n{result.stderr.strip()[-2000:]}")
    for source in local:
        result = _run([*install, "-e", str(source)], check=False)
        if result.returncode != 0:
            warnings.append(f"Editable install of {source} failed: {result.stderr.strip()[-500:]}")


def restore_run(
    run_path: str,
    work_dir: str,
    repo: Optional[str] = None,
    build_venv: bool = True,
) -> RestoreResult:
    """Restore the run recorded at ``run_path`` into ``work_dir`` (see module docstring).

    Args:
        run_path: a run's output dir or backup dir, its ``reproducibility/`` dir, or one
            ``node_*`` dir.
        work_dir: a new or empty directory for the restored code, venv and scripts.
        repo: a clone of the run's repository (default: the repo containing the cwd).
        build_venv: create ``work_dir/venv`` from the recorded package versions.
    """
    node = main_reproducibility_dir(Path(run_path))
    if node is None:
        raise RestoreError(f"No reproducibility artifacts (git_info.json) found under {run_path}")
    git_info = _load_json(node / "git_info.json")
    software = _load_json(node / "software_environment.json")
    runtime = _load_json(node / "runtime_environment.json")

    work = Path(work_dir).resolve()
    if work.exists() and any(work.iterdir()):
        raise RestoreError(f"work_dir {work} is not empty")
    work.mkdir(parents=True, exist_ok=True)

    toplevel = _run(["git", "rev-parse", "--show-toplevel"], cwd=Path(repo or os.getcwd()), check=False)
    if toplevel.returncode != 0:
        raise RestoreError("Run from inside a clone of the run's repository, or pass repo=")
    repo_dir = Path(toplevel.stdout.strip())
    recorded_remote, here_remote = git_info.get("remote_url"), get_git_remote_url(str(repo_dir))
    if recorded_remote and here_remote and _normalize_remote(recorded_remote) != _normalize_remote(here_remote):
        raise RestoreError(f"Repository mismatch: run used {recorded_remote}, this clone is {here_remote}")

    warnings: List[str] = []
    snapshot, commit = git_info.get("snapshot_commit"), git_info.get("commit_hash")
    if not commit:
        raise RestoreError("The run recorded no commit (it was not launched from a git repository)")
    used_snapshot = bool(snapshot) and _ensure_commit(repo_dir, snapshot)
    if snapshot and not used_snapshot:
        warnings.append(f"Snapshot commit {snapshot[:12]} not found locally or on origin; using "
                        f"{commit[:12]} plus the saved patch instead")
    target = snapshot if used_snapshot else commit
    if not used_snapshot and not _ensure_commit(repo_dir, commit):
        raise RestoreError(f"Commit {commit} not found locally or on origin")

    code_dir = work / "code"
    _run(["git", "worktree", "add", "--detach", str(code_dir), target], cwd=repo_dir)

    if not used_snapshot and git_info.get("git_is_dirty"):
        patch = node / "uncommitted_changes.patch"
        if patch.exists():
            result = _run(["git", "apply", "--whitespace=nowarn", str(patch)], cwd=code_dir, check=False)
            if result.returncode != 0:
                raise RestoreError(f"Saved patch did not apply: {result.stderr.strip()}")
        else:
            warnings.append("Run was dirty but no uncommitted_changes.patch was saved")

    if git_info.get("submodules"):
        _run(["git", "submodule", "update", "--init", "--recursive"], cwd=code_dir, check=False)
        for sub in git_info["submodules"]:
            sub_dir = code_dir / sub["path"]
            if not sub.get("commit_hash") or not sub_dir.exists():
                warnings.append(f"Submodule {sub.get('path')} not restored")
                continue
            if not _ensure_commit(sub_dir, sub["commit_hash"]) or \
                    _run(["git", "checkout", "-q", sub["commit_hash"]], cwd=sub_dir, check=False).returncode != 0:
                warnings.append(f"Submodule {sub['path']}: could not check out {sub['commit_hash'][:12]}")
                continue
            sub_patch = node / f"uncommitted_changes.submodule.{_sanitize(sub['path'])}.patch"
            if sub.get("git_is_dirty") and sub_patch.exists():
                if _run(["git", "apply", str(sub_patch)], cwd=sub_dir, check=False).returncode != 0:
                    warnings.append(f"Submodule {sub['path']}: saved patch did not apply")

    for sup in git_info.get("superprojects") or []:
        warnings.append(f"Run was inside superproject {sup.get('path')} at {str(sup.get('commit_hash'))[:12]}; "
                        "restore that checkout separately if the run depended on it")
    excluded = git_info.get("untracked_files_excluded") or []
    if excluded:
        warnings.append("Untracked files left out of the snapshot for size (restore them by hand): "
                        + ", ".join(e["path"] for e in excluded))

    manifest_path = work / "restore_manifest.json"
    manifest_path.write_text(json.dumps({
        "source": str(node),
        "rng_states": _rng_states(node),
        "torch_repro_settings": software.get("torch_repro_settings") or {},
    }, indent=2))

    venv_dir = None
    if build_venv:
        if software.get("package_versions") and "error" not in software["package_versions"]:
            venv_dir = work / "venv"
            _build_venv(venv_dir, software["package_versions"], code_dir, warnings)
        else:
            warnings.append("No package versions recorded; venv not built")

    activate = work / "activate.sh"
    lines = ["# source this file"]
    if venv_dir is not None:
        lines.append(f'source "{venv_dir}/bin/activate"')
    lines += [f'export {RESTORE_MANIFEST_ENV}="{manifest_path}"', f'cd "{code_dir}"', ""]
    activate.write_text("\n".join(lines))

    warnings += _environment_warnings(runtime, software)
    return RestoreResult(code_dir, target, used_snapshot, manifest_path, activate, venv_dir, warnings)


def format_restore(result: RestoreResult, invocation: Dict[str, Any]) -> str:
    lines = [
        f"Code:     {result.code_dir} @ {result.commit[:12]}"
        + (" (snapshot commit)" if result.used_snapshot else " (commit + saved patch)"),
        f"Manifest: {result.manifest_path}",
    ]
    if result.venv_dir:
        lines.append(f"Venv:     {result.venv_dir}")
    argv = invocation.get("argv") or []
    if argv:
        lines += ["", "Original command (script and args; the launcher is not recorded):", "  " + " ".join(argv)]
    env = invocation.get("env") or {}
    if env:
        lines += ["", "Recorded environment (set what applies; WORLD_SIZE/RANK/SLURM_* come from the launcher):"]
        lines += [f"  {k}={v}" for k, v in sorted(env.items())]
    if result.warnings:
        lines += ["", "Warnings:"] + [f"  - {w}" for w in result.warnings]
    lines += [
        "",
        f"Next: source {result.activate_script}",
        "      then rerun with ReproducibilityManager(..., restore_state=True) to reapply each rank's",
        "      initial RNG state and the recorded torch determinism settings.",
    ]
    return "\n".join(lines)


def load_invocation(run_path: str) -> Dict[str, Any]:
    node = main_reproducibility_dir(Path(run_path))
    return _load_json(node / "run_invocation.json") if node else {}
