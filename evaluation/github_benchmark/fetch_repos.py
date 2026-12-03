"""
Fetch the 20 benchmark repositories at their pinned commits.

    python -m evaluation.github_benchmark.fetch_repos [--dest evaluation/github_benchmark/repos]

Each repository is shallow-fetched at exactly the commit recorded in
repositories.json (about 1.3 GB in total). Existing checkouts at the right
commit are skipped; a checkout at any other commit is an error.
"""

from __future__ import annotations

import argparse
import json
import subprocess
from pathlib import Path

HERE = Path(__file__).resolve().parent


def git(*args: str, cwd: Path) -> str:
    return subprocess.run(["git", *args], cwd=cwd, capture_output=True, text=True, check=True).stdout.strip()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dest", type=Path, default=HERE / "repos")
    args = parser.parse_args()

    lock = json.loads((HERE / "repositories.json").read_text(encoding="utf-8"))["repositories"]
    args.dest.mkdir(parents=True, exist_ok=True)
    for rid, meta in lock.items():
        target = args.dest / meta["name"]
        if (target / ".git").exists():
            head = git("rev-parse", "HEAD", cwd=target)
            if head != meta["commit"]:
                raise SystemExit(f"{target} is at {head}, expected {meta['commit']}")
            print(f"{rid} {meta['repository']}: already at pinned commit")
            continue
        target.mkdir(parents=True, exist_ok=True)
        git("init", "-q", cwd=target)
        git("remote", "add", "origin", f"https://github.com/{meta['repository']}.git", cwd=target)
        git("fetch", "-q", "--depth", "1", "origin", meta["commit"], cwd=target)
        git("checkout", "-q", "FETCH_HEAD", cwd=target)
        print(f"{rid} {meta['repository']}: {git('rev-parse', 'HEAD', cwd=target)}")


if __name__ == "__main__":
    main()
