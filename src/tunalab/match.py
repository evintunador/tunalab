"""Find the run that produced a file, by content, across a backup root.

Backups written by ``FilesystemBackupBackend`` under the ``default_backup_dir`` layout
(``<root>/<user>/<YYYY-MM>/<DD>/<HH-MM-SS>``) carry hash sidecars for checkpoints,
config files and oversized files. ``match_file`` hashes a query file with the handler
that owns its type and compares it against every sidecar of that type: an equal
aggregate hash is an exact match; for checkpoints, shared tensors give a partial match
(e.g. a fine-tune that kept a pretrained encoder).
"""
import datetime
import json
import logging
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional

from tunalab.backup import FileHandlerRegistry, create_default_registry


logger = logging.getLogger(__name__)


@dataclass
class FileMatch:
    backup_dir: Path
    metadata_file: Path
    original_file: str
    match_type: str  # 'exact' or 'partial'
    score: float
    matched_count: Optional[int] = None
    total_count: Optional[int] = None
    git_info: Dict[str, Any] = field(default_factory=dict)


@dataclass
class MatchResult:
    query_path: Path
    handler: str
    exact: List[FileMatch]
    partial: List[FileMatch]
    backups_scanned: int
    files_scanned: int
    seconds: float


def scan_backups(
    backup_root: str,
    usernames: Optional[List[str]] = None,
    date_from: Optional[datetime.date] = None,
    date_to: Optional[datetime.date] = None,
) -> List[Path]:
    """Backup dirs (those holding ``reproducibility/``) under ``backup_root``, oldest first."""
    root = Path(backup_root)
    if not root.exists():
        raise FileNotFoundError(f"Backup root does not exist: {backup_root}")
    user_dirs = [root / u for u in usernames] if usernames else [d for d in root.iterdir() if d.is_dir()]

    found = []
    for user_dir in user_dirs:
        if not user_dir.is_dir():
            continue
        for month_dir in user_dir.iterdir():
            try:
                month = datetime.datetime.strptime(month_dir.name, "%Y-%m").date()
            except ValueError:
                continue
            for day_dir in month_dir.iterdir():
                try:
                    day = month.replace(day=int(day_dir.name))
                except ValueError:
                    continue
                if (date_from and day < date_from) or (date_to and day > date_to):
                    continue
                found += [d for d in day_dir.iterdir() if (d / "reproducibility").is_dir()]
    return sorted(found)


def main_reproducibility_dir(run_dir: Path) -> Optional[Path]:
    """The main process's ``node_*`` dir under ``run_dir/reproducibility`` (or ``run_dir``
    itself if it already is one): the ``main`` symlink, else the only node dir, else the
    one whose runtime environment says rank 0."""
    run_dir = Path(run_dir)
    if (run_dir / "git_info.json").exists():
        return run_dir
    repro = run_dir / "reproducibility" if (run_dir / "reproducibility").is_dir() else run_dir
    main = repro / "main"
    if main.exists() and (main / "git_info.json").exists():
        return main.resolve()
    nodes = sorted(d for d in repro.glob("node_*_pid_*") if (d / "git_info.json").exists())
    if len(nodes) == 1:
        return nodes[0]
    for node in nodes:
        try:
            rank = json.loads((node / "runtime_environment.json").read_text())["distributed"]["rank"]
        except (OSError, KeyError, json.JSONDecodeError):
            continue
        if rank == 0:
            return node
    return None


def _git_info(backup_dir: Path) -> Dict[str, Any]:
    node = main_reproducibility_dir(backup_dir)
    if node is None:
        return {}
    try:
        return json.loads((node / "git_info.json").read_text())
    except (OSError, json.JSONDecodeError):
        return {}


def match_file(
    query_path: str,
    backup_root: str,
    usernames: Optional[List[str]] = None,
    date_from: Optional[datetime.date] = None,
    date_to: Optional[datetime.date] = None,
    top_k: int = 3,
    find_all: bool = False,
    registry: Optional[FileHandlerRegistry] = None,
) -> MatchResult:
    """Look ``query_path`` up across every backup under ``backup_root``.

    Stops at the first exact match unless ``find_all``. Partial matches are collected only
    while no exact match has been found, and the best ``top_k`` are kept (-1 for all).
    """
    query = Path(query_path)
    registry = registry or create_default_registry()
    handler = registry.get_handler(str(query), query.name)
    patterns = handler.get_metadata_patterns()
    if not patterns:
        raise ValueError(f"{type(handler).__name__} writes no metadata, so {query.name} can't be matched")
    query_meta = handler.load_query_metadata(str(query))

    start = time.time()
    exact: List[FileMatch] = []
    partial: List[FileMatch] = []
    backups = scan_backups(backup_root, usernames, date_from, date_to)
    files_scanned = 0
    for backup_dir in backups:
        for pattern in patterns:
            for meta_file in backup_dir.glob(pattern):
                files_scanned += 1
                try:
                    backup_meta = handler.load_backup_metadata(str(meta_file))
                except (OSError, json.JSONDecodeError):
                    continue
                score = handler.compute_match_score(query_meta, backup_meta)
                if score.match_type == "exact" or (score.match_type == "partial" and not exact):
                    hit = FileMatch(
                        backup_dir=backup_dir, metadata_file=meta_file,
                        original_file=backup_meta.get("original_path", backup_meta.get("original_filename", "?")),
                        match_type=score.match_type, score=score.score,
                        matched_count=score.matched_count, total_count=score.total_count,
                        git_info=_git_info(backup_dir),
                    )
                    (exact if score.match_type == "exact" else partial).append(hit)
                if exact and not find_all:
                    return MatchResult(query, type(handler).__name__, exact, [], len(backups),
                                       files_scanned, time.time() - start)

    if exact:
        partial = []
    partial.sort(key=lambda m: m.score, reverse=True)
    if top_k >= 0:
        partial = partial[:top_k]
    return MatchResult(query, type(handler).__name__, exact, partial, len(backups), files_scanned, time.time() - start)


def format_result(result: MatchResult) -> str:
    lines = [f"Query: {result.query_path} ({result.handler})",
             f"Scanned {result.files_scanned} metadata file(s) in {result.backups_scanned} backup(s) "
             f"in {result.seconds:.1f}s"]

    def describe(m: FileMatch) -> List[str]:
        commit = m.git_info.get("snapshot_commit") or m.git_info.get("commit_hash") or "?"
        out = [f"  {m.backup_dir}", f"    file:   {m.original_file}", f"    commit: {commit}"]
        if m.git_info.get("branch"):
            out.append(f"    branch: {m.git_info['branch']}")
        if m.match_type == "partial":
            out.append(f"    shared: {m.matched_count}/{m.total_count} tensors ({m.score:.1%})")
        return out

    if result.exact:
        lines.append(f"\n{len(result.exact)} exact match(es):")
        for m in result.exact:
            lines += describe(m)
    elif result.partial:
        lines.append(f"\nNo exact match. Top {len(result.partial)} partial match(es):")
        for m in result.partial:
            lines += describe(m)
    else:
        lines.append("\nNo matches.")
    return "\n".join(lines)
