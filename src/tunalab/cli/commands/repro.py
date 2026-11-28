"""`tunalab repro`: find the run behind a file, and restore a run's code and state."""
import argparse
import datetime
import sys


def _date(value: str) -> datetime.date:
    return datetime.datetime.strptime(value, "%Y-%m-%d").date()


def _match(args: argparse.Namespace) -> int:
    from tunalab.match import format_result, match_file
    result = match_file(
        args.file, args.backup_root,
        usernames=args.user.split(",") if args.user else None,
        date_from=args.date_from, date_to=args.date_to,
        top_k=args.top_k, find_all=args.find_all,
    )
    print(format_result(result))
    return 0 if (result.exact or result.partial) else 1


def _restore(args: argparse.Namespace) -> int:
    from tunalab.restore import RestoreError, format_restore, load_invocation, restore_run
    try:
        result = restore_run(args.run, args.work_dir, repo=args.repo, build_venv=not args.no_venv)
    except RestoreError as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    print(format_restore(result, load_invocation(args.run)))
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="tunalab repro", description=Command.description)
    sub = parser.add_subparsers(dest="action", required=True)

    m = sub.add_parser("match", help="find the backed-up run that produced a file (checkpoint, config, ...)")
    m.add_argument("file")
    m.add_argument("--backup-root", required=True, help="root passed to ReproducibilityManager(backup_root=...)")
    m.add_argument("--user", help="comma-separated users to search (default: all)")
    m.add_argument("--date-from", type=_date, help="YYYY-MM-DD")
    m.add_argument("--date-to", type=_date, help="YYYY-MM-DD")
    m.add_argument("--top-k", type=int, default=3, help="partial matches to show (-1 for all)")
    m.add_argument("--find-all", action="store_true", help="keep searching after the first exact match")
    m.set_defaults(func=_match)

    r = sub.add_parser("restore", help="check out a run's code into a new worktree and rebuild its env")
    r.add_argument("run", help="the run's output dir or backup dir")
    r.add_argument("work_dir", help="new or empty dir for the restored code, venv and activate.sh")
    r.add_argument("--repo", help="clone of the run's repository (default: the one containing the cwd)")
    r.add_argument("--no-venv", action="store_true", help="skip building a venv")
    r.set_defaults(func=_restore)
    return parser


class Command:
    name = "repro"
    description = "Find the run behind a checkpoint, or restore a run's code, env and RNG state"

    @staticmethod
    def main():
        args = build_parser().parse_args()
        sys.exit(args.func(args))
