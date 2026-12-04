"""Identify the installed engine and its source checkout when a journal is created."""
import subprocess
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path


def journal_provenance():
    try:
        release = version("backtesting-engine-auto-improvement")
    except PackageNotFoundError:
        release = "source checkout"

    root = Path(__file__).resolve().parents[2]
    if not (root / ".git").exists():
        root = root.parent
    sha = "unavailable"
    if (root / ".git").exists():
        try:
            def git(*args):
                return subprocess.check_output(
                    ["git", *args], cwd=root, text=True, stderr=subprocess.DEVNULL
                ).strip()

            revision = git("rev-parse", "HEAD")
            dirty = git("status", "--porcelain", "--untracked-files=no")
            sha = revision + (" (local changes)" if dirty else "")
        except (OSError, subprocess.SubprocessError):
            pass
    return {"engine_version": release, "git_sha": sha}
