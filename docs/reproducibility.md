# Reproducibility

`tunalab.ReproducibilityManager` records what a run needs to be reproduced and, optionally, backs the run's output directory up when it ends.

```python
from tunalab import ReproducibilityManager, DistributedManager

with DistributedManager() as dm:
    with ReproducibilityManager(
        output_dir="runs/exp1",
        is_main_process=dm.is_main_process,
        backup_root="/shared/repro_backups",   # optional
    ) as rm:
        loader = DataLoader(ds, num_workers=8, worker_init_fn=rm.get_worker_init_fn())
        rm.record_loaded_artifacts({"pretrained": "ckpts/encoder.pt"})
        train()
```

Create the manager after the process group exists. With `WORLD_SIZE > 1` in the environment and no process group it raises.

## What gets recorded

Every process writes `<output_dir>/reproducibility/node_<host>_pid_<pid>/`; `reproducibility/main` points at the main process's dir.

| File | Who | Contents |
| --- | --- | --- |
| `git_info.json` | all | commit, branch, remote, dirty flag, submodules/superprojects; main also: `snapshot_ref`, `snapshot_commit`, `untracked_files_excluded`, patch paths |
| `uncommitted_changes*.patch` | main | `git diff HEAD` plus untracked text files, per repo / submodule / superproject |
| `software_environment.json` | main | Python version, `pip freeze`, torch determinism and precision settings |
| `runtime_environment.json` | all | GPUs, driver, CUDA/cuDNN, OS, distributed rank and world size |
| `run_invocation.json` | all | argv and launcher-relevant env vars (`CUDA_*`, `NCCL_*`, `SLURM_*`, ...) |
| `rng_state_initial.pt`, `rng_state_final.pt` | all | Python, NumPy, torch CPU and CUDA RNG states |
| `loaded_artifacts.json` | caller | hashes of artifacts passed to `record_loaded_artifacts` |

### Code state

- **Pinned commit.** HEAD is anchored at `refs/snapshots/<sha>`, so deleting or rebasing the branch it was on can't let `git gc` drop it.
- **Snapshot commit.** A dirty tree is committed as it was at start (tracked changes, staged files and untracked files) without touching your index, HEAD or branches. The commit's parent is HEAD and it is anchored at `refs/tunalab/runs/<sha>`. `push_snapshot=True` also pushes that ref so other clones can fetch it by SHA.
- **Size cap.** Untracked files over `max_untracked_file_bytes` (default 10 MB) are left out of both the patch and the snapshot and listed with their size in `git_info.json`. A stray dataset in the checkout therefore can't stall startup.
- `require_pushed=True` refuses to start unless HEAD of the repo, its submodules and its superprojects is on `origin`.

### Inputs

`rm.record_loaded_artifacts(x)` hashes what the run *read*: a path, an in-memory checkpoint (state_dict, tensor, `nn.Module`), or a `{label: value}` mapping of either. Other values, such as a URI, are recorded verbatim. A checkpoint path and the same weights in memory produce the same aggregate hash.

### Seeding

`tunalab.seeding` derives every seed with `numpy.random.SeedSequence`, so streams are independent across base seed, rank, DataLoader worker and epoch.

- `rm.get_worker_init_fn(user_fn=None, epoch=None)`: a DataLoader `worker_init_fn` seeded from the run's initial seed and rank.
- `seed_all`, `get_process_seed(base, rank)`, `make_worker_init_fn(...)`.
- `enable_deterministic_cuda()` / `enable_full_reproducibility(seed)`. Call these before any CUDA work; `CUBLAS_WORKSPACE_CONFIG` doesn't apply to cuBLAS handles that already exist.

## Backups

`backup_root=` uploads the output dir on exit to a fresh `<backup_root>/<user>/<YYYY-MM>/<DD>/<HH-MM-SS>` directory through `tunalab.backup.FilesystemBackupBackend`. Passing your own `backup_storage_backend=` does the same with any `StorageBackend`.

| File type | Backed up as |
| --- | --- |
| `.pt` `.pth` `.ckpt` `.safetensors` | not copied; `<name>.json` with per-tensor BLAKE2b hashes and an aggregate hash |
| `.safetensors.index.json`, `.json` `.yaml` `.toml` `.ini` ≤ 10 MB | copied, plus a sha256 `.meta` sidecar |
| `.csv` over the size cap | first 10 lines as `.preview`, plus a sha256 `.excluded` marker |
| anything else | copied, or a sha256 `.excluded` marker over the size cap (default 10 MB) |
| `reproducibility/` | copied as-is |

Symlinked directories are followed, so a checkpoint dir can be staged with one symlink; cycles are skipped.

## Process behaviour

- Rank 0 rejects an output dir whose `reproducibility/` is not empty, before any other rank writes to it, and every rank raises the same error.
- SIGINT/SIGTERM on any rank saves that rank's final RNG state; the main process then uploads and every rank exits with code 1.
- On a clean exit all ranks wait at a Gloo barrier (`cpu_barrier`) while the main process uploads, which keeps a long upload from tripping the NCCL watchdog. On an exception there is no barrier: the failing rank logs its own traceback and exits.

## `tunalab repro`

### match: which run produced this file?

```bash
tunalab repro match ckpts/best.pt --backup-root /shared/repro_backups [--user alice] [--date-from 2026-01-01] [--find-all]
```

The command hashes the file with the handler for its type and compares it against every sidecar of that type under the backup root. An equal aggregate hash is an exact match. For checkpoints, shared tensors give partial matches ranked by the fraction they share, e.g. a fine-tune that kept a pretrained encoder. Each match prints its backup dir, original path, commit and branch. The search scans backups linearly, so narrowing by `--user` or date speeds it up.

### restore: rebuild a run

```bash
cd <a clone of the run's repo>
tunalab repro restore <run output dir or backup dir> <empty work dir> [--no-venv]
source <work dir>/activate.sh
```

- **Code.** The run's code goes into `<work dir>/code` as a new `git worktree`: the snapshot commit if the run made one (fetched from `origin` by SHA when needed), otherwise its commit plus the saved patch. Submodules are moved to their recorded commits and patched. Your current checkout is never modified.
- **Environment.** `<work dir>/venv` gets the recorded package versions. Packages whose project lives in the checked-out code are reinstalled as editables. This uses uv when it is on `PATH`.
- **Initial state.** `<work dir>/restore_manifest.json` holds each rank's initial RNG state and the run's torch determinism settings. `activate.sh` exports `TUNALAB_RESTORE_MANIFEST`, and a rerun with `ReproducibilityManager(..., restore_state=True)` applies both.
- **Report.** The command prints the original argv and launcher-relevant env vars, and warns about differences: Python, OS, GPUs, CUDA/driver, world size, untracked files excluded for size, superprojects.
