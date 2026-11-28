"""Filesystem backup of a run's output directory.

``FilesystemBackupBackend.upload`` copies a run's output dir to a backup location, routing
each file through the first handler that claims it:

* checkpoints (``.pt``/``.pth``/``.ckpt``/``.safetensors``) are not copied; a
  ``<name>.json`` sidecar records per-tensor hashes and an aggregate hash, so the backup
  can later be matched against a checkpoint found anywhere (``tunalab repro match``);
* ``.safetensors.index.json`` and small config files (json/yaml/toml/ini) are copied and
  hashed;
* oversized CSVs keep a preview plus a sha256 ``.excluded`` marker;
* anything else is copied, or replaced by a sha256 ``.excluded`` marker above the size cap.

``reproducibility/`` metadata is always copied verbatim.
"""
import datetime
import getpass
import hashlib
import json
import logging
import os
import shutil
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any, Dict, List, Optional

import torch

from tunalab.hashing import compute_aggregate_hash, compute_tensor_hashes, count_tensors, flatten_hashes


logger = logging.getLogger(__name__)


def sha256_file(path: str, chunk_size: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(chunk_size), b''):
            h.update(chunk)
    return h.hexdigest()


def _now() -> str:
    return datetime.datetime.now().isoformat()


def _original_path(src_path: str, dest_dir: str) -> str:
    return os.path.relpath(src_path, os.path.dirname(dest_dir))


@dataclass
class MatchScore:
    """How well a query file's metadata matches a backup's metadata."""
    score: float
    match_type: str  # 'exact', 'partial' or 'incompatible'
    matched_count: Optional[int] = None
    total_count: Optional[int] = None
    details: Optional[Dict[str, Any]] = None


class FileHandler(ABC):
    """Owns one file type's backup format in both directions: writing it at backup time
    and comparing a query file against it at match time."""

    priority: int = 0

    @abstractmethod
    def can_handle(self, filepath: str, filename: str) -> bool:
        ...

    @abstractmethod
    def create_metadata(
        self, src_path: str, dest_dir: str, filename: str, max_file_size_bytes: Optional[int] = None
    ) -> Optional[Dict[str, Any]]:
        """Back up ``src_path`` into ``dest_dir``; return the metadata written, if any."""

    def get_metadata_patterns(self) -> List[str]:
        """Glob patterns (relative to a backup dir) of the metadata files this handler writes."""
        return []

    def load_query_metadata(self, query_path: str) -> Dict[str, Any]:
        """Metadata for a file being looked up, comparable with ``load_backup_metadata``."""
        return {'sha256_hash': sha256_file(query_path), 'file_size_bytes': os.path.getsize(query_path)}

    def load_backup_metadata(self, metadata_path: str) -> Dict[str, Any]:
        with open(metadata_path, 'r') as f:
            return json.load(f)

    def compute_match_score(self, query_metadata: Dict[str, Any], backup_metadata: Dict[str, Any]) -> MatchScore:
        q, b = query_metadata.get('sha256_hash'), backup_metadata.get('sha256_hash')
        if q and b and q == b:
            return MatchScore(score=1.0, match_type='exact')
        return MatchScore(score=0.0, match_type='incompatible')


class CheckpointHandler(FileHandler):
    """Checkpoints are recorded as tensor hashes (``<name>.json``), never copied."""

    priority = 100
    extensions: tuple = ()

    def can_handle(self, filepath: str, filename: str) -> bool:
        return filename.endswith(self.extensions)

    @abstractmethod
    def load_checkpoint(self, filepath: str) -> Any:
        ...

    def _hash(self, filepath: str) -> Dict[str, Any]:
        tensor_hashes = compute_tensor_hashes(self.load_checkpoint(filepath)) or {}
        return {
            'tensors': tensor_hashes,
            'aggregate': compute_aggregate_hash({'tensors': tensor_hashes}) if tensor_hashes else None,
            'tensor_count': count_tensors(tensor_hashes),
        }

    def create_metadata(self, src_path, dest_dir, filename, max_file_size_bytes=None):
        try:
            metadata = {
                'format_version': '1.0',
                'original_filename': filename,
                'original_path': _original_path(src_path, dest_dir),
                **self._hash(src_path),
                'hash_algorithm': 'blake2b',
                'digest_size': 8,
                'created_at': _now(),
                'handler_type': type(self).__name__,
            }
            if not metadata['tensors']:
                metadata['warning'] = 'No tensors found in checkpoint'
            with open(os.path.join(dest_dir, f"{filename}.json"), 'w') as f:
                json.dump(metadata, f, indent=2)
            logger.info(f"Hashed checkpoint: {filename}")
            return metadata
        except Exception as e:
            logger.error(f"Failed to hash checkpoint {src_path}: {e}")
            return None

    def get_metadata_patterns(self) -> List[str]:
        return [f"**/*{ext}.json" for ext in self.extensions]

    def load_query_metadata(self, query_path: str) -> Dict[str, Any]:
        return {'format_version': '1.0', **self._hash(query_path)}

    def compute_match_score(self, query_metadata, backup_metadata) -> MatchScore:
        q_agg, b_agg = query_metadata.get('aggregate'), backup_metadata.get('aggregate')
        count = query_metadata.get('tensor_count')
        if q_agg and b_agg and q_agg == b_agg:
            return MatchScore(score=1.0, match_type='exact', matched_count=count, total_count=count)
        q_set = set(flatten_hashes(query_metadata.get('tensors', {})))
        b_set = set(flatten_hashes(backup_metadata.get('tensors', {})))
        matched, total = len(q_set & b_set), len(q_set | b_set)
        if matched == 0:
            return MatchScore(score=0.0, match_type='incompatible')
        return MatchScore(score=matched / total, match_type='partial', matched_count=matched, total_count=total)


class PyTorchCheckpointHandler(CheckpointHandler):
    """``.pt``/``.pth`` files and Lightning ``.ckpt`` files (plain torch pickles)."""

    extensions = ('.pt', '.pth', '.ckpt')

    def load_checkpoint(self, filepath: str) -> Any:
        return torch.load(filepath, weights_only=False, map_location="cpu")


class SafeTensorsCheckpointHandler(CheckpointHandler):
    """``.safetensors`` files; only active when ``safetensors`` is installed."""

    extensions = ('.safetensors',)

    def can_handle(self, filepath: str, filename: str) -> bool:
        if not filename.endswith(self.extensions):
            return False
        try:
            import safetensors  # noqa: F401
            return True
        except ImportError:
            logger.warning("safetensors not installed; backing up %s as a regular file", filename)
            return False

    def load_checkpoint(self, filepath: str) -> Any:
        from safetensors import safe_open
        with safe_open(filepath, framework="pt", device="cpu") as f:
            return {key: f.get_tensor(key) for key in f.keys()}


class SafeTensorsIndexHandler(FileHandler):
    """A sharded checkpoint's index: copied, plus a hash of its canonical JSON."""

    priority = 100

    def can_handle(self, filepath: str, filename: str) -> bool:
        return filename.endswith('.safetensors.index.json')

    @staticmethod
    def _describe(path: str) -> Dict[str, Any]:
        with open(path, 'r') as f:
            index_data = json.load(f)
        weight_map = index_data.get('weight_map', {})
        shard_files = sorted(set(weight_map.values()))
        return {
            'format_version': '1.0',
            'index_hash': hashlib.sha256(json.dumps(index_data, sort_keys=True).encode('utf-8')).hexdigest(),
            'hash_algorithm': 'sha256',
            'shard_files': shard_files,
            'num_shards': len(shard_files),
            'num_weights': len(weight_map),
        }

    def create_metadata(self, src_path, dest_dir, filename, max_file_size_bytes=None):
        try:
            metadata = {
                'original_filename': filename,
                'original_path': _original_path(src_path, dest_dir),
                **self._describe(src_path),
                'created_at': _now(),
                'handler_type': type(self).__name__,
            }
            shutil.copy2(src_path, os.path.join(dest_dir, filename))
            with open(os.path.join(dest_dir, f"{filename}.meta"), 'w') as f:
                json.dump(metadata, f, indent=2)
            return metadata
        except Exception as e:
            logger.error(f"Failed to process safetensors index {src_path}: {e}")
            return None

    def get_metadata_patterns(self) -> List[str]:
        return ["**/*.safetensors.index.json.meta"]

    def load_query_metadata(self, query_path: str) -> Dict[str, Any]:
        return self._describe(query_path)

    def compute_match_score(self, query_metadata, backup_metadata) -> MatchScore:
        q, b = query_metadata.get('index_hash'), backup_metadata.get('index_hash')
        if q and b and q == b:
            return MatchScore(score=1.0, match_type='exact', details={
                'num_shards': query_metadata.get('num_shards'),
                'num_weights': query_metadata.get('num_weights'),
            })
        return MatchScore(score=0.0, match_type='incompatible')


def _write_excluded_marker(src_path, dest_dir, filename, max_file_size_bytes, reason, **extra) -> Dict[str, Any]:
    marker = {
        'format_version': '1.0',
        'original_filename': filename,
        'original_path': _original_path(src_path, dest_dir),
        'reason': reason,
        'file_size_bytes': os.path.getsize(src_path),
        'max_size_bytes': max_file_size_bytes,
        'sha256_hash': sha256_file(src_path),
        **extra,
        'created_at': _now(),
    }
    with open(os.path.join(dest_dir, f"{filename}.excluded"), 'w') as f:
        json.dump(marker, f, indent=2)
    return marker


def _is_oversized(path: str, max_file_size_bytes: Optional[int]) -> bool:
    return max_file_size_bytes is not None and os.path.getsize(path) > max_file_size_bytes


class CSVHandler(FileHandler):
    """CSVs over the size cap keep their first lines as a preview, plus a sha256 marker."""

    priority = 50

    def __init__(self, preview_lines: int = 10):
        self.preview_lines = preview_lines

    def can_handle(self, filepath: str, filename: str) -> bool:
        return filename.endswith('.csv')

    def create_metadata(self, src_path, dest_dir, filename, max_file_size_bytes=None):
        try:
            if not _is_oversized(src_path, max_file_size_bytes):
                shutil.copy2(src_path, os.path.join(dest_dir, filename))
                return None
            preview_name = f"{filename}.preview"
            with open(src_path, 'r', encoding='utf-8', errors='replace') as src, \
                    open(os.path.join(dest_dir, preview_name), 'w', encoding='utf-8') as preview:
                for i, line in enumerate(src):
                    if i >= self.preview_lines:
                        break
                    preview.write(line)
            return _write_excluded_marker(
                src_path, dest_dir, filename, max_file_size_bytes, 'csv_file_too_large',
                preview_lines=self.preview_lines, preview_file=preview_name, handler_type=type(self).__name__,
            )
        except Exception as e:
            logger.warning(f"Failed to process CSV {src_path}: {e}")
            return None

    def get_metadata_patterns(self) -> List[str]:
        return ["**/*.csv.excluded"]


class SmallConfigFileHandler(FileHandler):
    """JSON/YAML/TOML/INI files up to 10 MB: copied, plus a sha256 ``.meta`` sidecar."""

    priority = 25
    extensions = ('.json', '.yaml', '.yml', '.toml', '.ini')
    max_size = 10 * 1024 * 1024

    def can_handle(self, filepath: str, filename: str) -> bool:
        if os.path.splitext(filename)[1].lower() not in self.extensions:
            return False
        try:
            return os.path.getsize(filepath) <= self.max_size
        except OSError:
            return False

    def create_metadata(self, src_path, dest_dir, filename, max_file_size_bytes=None):
        try:
            metadata = {
                'format_version': '1.0',
                'original_filename': filename,
                'original_path': _original_path(src_path, dest_dir),
                'sha256_hash': sha256_file(src_path),
                'hash_algorithm': 'sha256',
                'file_size_bytes': os.path.getsize(src_path),
                'file_type': os.path.splitext(filename)[1].lower(),
                'created_at': _now(),
                'handler_type': type(self).__name__,
            }
            shutil.copy2(src_path, os.path.join(dest_dir, filename))
            with open(os.path.join(dest_dir, f"{filename}.meta"), 'w') as f:
                json.dump(metadata, f, indent=2)
            return metadata
        except Exception as e:
            logger.error(f"Failed to process config file {src_path}: {e}")
            return None

    def get_metadata_patterns(self) -> List[str]:
        return [f"**/*{ext}.meta" for ext in self.extensions]


class DefaultFileHandler(FileHandler):
    """Everything else: copied, or a sha256 ``.excluded`` marker above the size cap."""

    priority = 0

    def can_handle(self, filepath: str, filename: str) -> bool:
        return True

    def create_metadata(self, src_path, dest_dir, filename, max_file_size_bytes=None):
        try:
            if _is_oversized(src_path, max_file_size_bytes):
                return _write_excluded_marker(src_path, dest_dir, filename, max_file_size_bytes, 'file_too_large')
            shutil.copy2(src_path, os.path.join(dest_dir, filename))
        except Exception as e:
            logger.warning(f"Failed to process file {src_path}: {e}")
        return None

    def get_metadata_patterns(self) -> List[str]:
        return ["**/*.excluded"]


class FileHandlerRegistry:
    """Handlers ordered by priority; the first that claims a file handles it."""

    def __init__(self, handlers: Optional[List[FileHandler]] = None):
        self.handlers: List[FileHandler] = []
        for handler in handlers or []:
            self.register(handler)

    def register(self, handler: FileHandler) -> None:
        self.handlers.append(handler)
        self.handlers.sort(key=lambda h: h.priority, reverse=True)

    def get_handler(self, filepath: str, filename: str) -> FileHandler:
        for handler in self.handlers:
            if handler.can_handle(filepath, filename):
                return handler
        raise ValueError(f"No handler found for file: {filename}")


def create_default_registry() -> FileHandlerRegistry:
    return FileHandlerRegistry([
        PyTorchCheckpointHandler(),
        SafeTensorsCheckpointHandler(),
        SafeTensorsIndexHandler(),
        CSVHandler(preview_lines=10),
        SmallConfigFileHandler(),
        DefaultFileHandler(),
    ])


def claim_backup_dir(path: str) -> str:
    """Create and return ``path``, or ``path_1``, ``path_2``, ... if another run holds it.

    Backup dirs are usually named by the second a run starts, so runs that start
    together would otherwise share one. ``os.mkdir`` fails on an existing dir, so two
    runs never claim the same one.
    """
    os.makedirs(os.path.dirname(path), exist_ok=True)
    candidate, n = path, 0
    while True:
        try:
            os.mkdir(candidate)
            return candidate
        except FileExistsError:
            n += 1
            candidate = f"{path}_{n}"


def default_backup_dir(backup_root: str, now: Optional[datetime.datetime] = None) -> str:
    """``<backup_root>/<user>/<YYYY-MM>/<DD>/<HH-MM-SS>``: the layout ``tunalab repro match`` scans."""
    now = now or datetime.datetime.now()
    return os.path.join(
        backup_root, getpass.getuser(), now.strftime("%Y-%m"), now.strftime("%d"), now.strftime("%H-%M-%S")
    )


class FilesystemBackupBackend:
    """``StorageBackend`` that copies a run's output dir to ``remote_dir`` through handlers.

    ``remote_dir`` is created on first upload, so constructing the backend has no side
    effects.
    """

    def __init__(
        self,
        remote_dir: str,
        max_file_size_bytes: Optional[int] = 10 * 1024 * 1024,
        handler_registry: Optional[FileHandlerRegistry] = None,
    ):
        self.remote_dir = os.path.abspath(remote_dir)
        self.max_file_size_bytes = max_file_size_bytes
        self.handler_registry = handler_registry or create_default_registry()

    def upload(self, source_dir: str) -> None:
        source_dir = os.path.abspath(source_dir)
        if source_dir == self.remote_dir:
            logger.info(f"Artifacts are already in their final destination: {self.remote_dir}")
            return
        if not os.path.exists(source_dir):
            raise FileNotFoundError(f"No artifacts found at source: {source_dir}")

        logger.info(f"Backing up {source_dir} to {self.remote_dir}")
        # followlinks=True so a whole checkpoint DIR can be staged with one symlink (plain
        # os.walk lists symlinked files but skips symlinked dirs). Pruning any dir whose
        # real path was already walked keeps a symlink cycle from looping forever.
        visited_real_dirs = set()
        for root, dirs, files in os.walk(source_dir, followlinks=True):
            real_root = os.path.realpath(root)
            if real_root in visited_real_dirs:
                dirs[:] = []
                continue
            visited_real_dirs.add(real_root)
            dirs[:] = [d for d in dirs if os.path.realpath(os.path.join(root, d)) not in visited_real_dirs]

            relative_root = os.path.relpath(root, source_dir).replace('\\', '/')
            dest_root = os.path.join(self.remote_dir, relative_root)
            os.makedirs(dest_root, exist_ok=True)
            in_repro_metadata = relative_root == 'reproducibility' or relative_root.startswith('reproducibility/')
            # Symlinks inside reproducibility/ (the `main` -> node_* pointer) are copied as
            # symlinks; following them would prune whichever of the two paths came second.
            for d in list(dirs):
                if in_repro_metadata and os.path.islink(os.path.join(root, d)):
                    link_dest = os.path.join(dest_root, d)
                    if not os.path.lexists(link_dest):
                        os.symlink(os.readlink(os.path.join(root, d)), link_dest)
                    dirs.remove(d)

            for filename in files:
                src_path = os.path.join(root, filename)
                if in_repro_metadata:
                    shutil.copy2(src_path, os.path.join(dest_root, filename))
                else:
                    handler = self.handler_registry.get_handler(src_path, filename)
                    handler.create_metadata(src_path, dest_root, filename, self.max_file_size_bytes)

        logger.info(f"Backup complete: {self.remote_dir}")

    def download(self, destination_dir: str) -> None:
        destination_dir = os.path.abspath(destination_dir)
        if self.remote_dir == destination_dir:
            return
        shutil.copytree(self.remote_dir, destination_dir, dirs_exist_ok=False)
