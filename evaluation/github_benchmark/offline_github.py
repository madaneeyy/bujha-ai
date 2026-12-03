"""
Offline stand-in for the GitHub REST API, served from pinned git checkouts.

The production GitHub pipeline (GitHubContentService) reads repositories
through five REST endpoints. To evaluate that exact code reproducibly, this
module replaces GitHubContentService._get with a function that answers the
same endpoints from local repositories checked out at the benchmark's locked
commits:

    GET /repos/{owner}/{repo}                         repository metadata
    GET /repos/{owner}/{repo}/readme                  README (base64)
    GET /repos/{owner}/{repo}/git/trees/{ref}?recursive=1
    GET /repos/{owner}/{repo}/contents[/{path}]       directory listing / file

GitHub behaviour that changes what production sees is kept:
  * files larger than 1 MB come back with empty content (the Contents API
    does not inline them, and production then uses "" for the file);
  * the recursive tree is reported truncated above 100,000 entries;
  * a missing README is a 404.

File bytes are read from git objects (`git cat-file`), not the working tree,
so line endings are exactly those of the commit regardless of platform.
The disk cache is replaced by an in-memory one so that no earlier live
GitHub response can leak into a benchmark run.
"""

from __future__ import annotations

import base64
import json
import subprocess
import threading
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
from urllib.parse import unquote, urlparse

import requests

CONTENTS_INLINE_LIMIT = 1024 * 1024  # GitHub Contents API: >1 MB is not inlined
TREE_TRUNCATION_LIMIT = 100_000


class _Response:
    def __init__(self, status_code: int, payload: Any, url: str):
        self.status_code = status_code
        self._payload = payload
        self.url = url
        self.text = json.dumps(payload) if not isinstance(payload, str) else payload

    def json(self) -> Any:
        return self._payload

    def raise_for_status(self) -> None:
        if self.status_code >= 400:
            raise requests.HTTPError(f"{self.status_code} for {self.url}", response=self)


class LocalRepository:
    """One repository at its pinned commit, read through git."""

    def __init__(self, path: Path, commit: str, metadata: Dict[str, Any]):
        self.path = Path(path)
        self.commit = commit
        self.metadata = metadata
        head = self._git("rev-parse", "HEAD").decode().strip()
        if head != commit:
            raise RuntimeError(f"{path}: HEAD is {head}, expected pinned commit {commit}")
        # path -> (git type, size or None)
        self.entries: Dict[str, Tuple[str, Optional[int]]] = {}
        raw = self._git("ls-tree", "-r", "-t", "-l", "-z", commit)
        for record in raw.split(b"\0"):
            if not record:
                continue
            meta, _, name = record.partition(b"\t")
            mode, kind, _sha, size = meta.decode().split(maxsplit=3)
            if mode == "120000":
                kind = "symlink"
            size_value = int(size) if size.strip().isdigit() else None
            self.entries[name.decode("utf-8", errors="surrogateescape")] = (kind, size_value)
        self._children: Dict[str, List[str]] = {}
        for entry in self.entries:
            parent = entry.rsplit("/", 1)[0] if "/" in entry else ""
            self._children.setdefault(parent, []).append(entry)
        self._blob_cache: Dict[str, bytes] = {}
        self._lock = threading.Lock()

    def _git(self, *args: str) -> bytes:
        return subprocess.run(
            ["git", "-C", str(self.path), *args], capture_output=True, check=True
        ).stdout

    def blob(self, path: str) -> bytes:
        with self._lock:
            if path not in self._blob_cache:
                self._blob_cache[path] = self._git("cat-file", "blob", f"{self.commit}:{path}")
            return self._blob_cache[path]

    # -- endpoint payloads -------------------------------------------------

    def repo_payload(self) -> Dict[str, Any]:
        return {
            "default_branch": self.metadata.get("default_branch") or "main",
            "description": self.metadata.get("description"),
            "language": self.metadata.get("language"),
            "stargazers_count": None,
            "forks_count": None,
            "html_url": f"https://github.com/{self.metadata['repository']}",
        }

    def readme_payload(self) -> Optional[Dict[str, Any]]:
        candidates = [
            p for p in self._children.get("", [])
            if self.entries[p][0] == "blob" and p.lower().startswith("readme")
        ]
        if not candidates:
            return None
        # GitHub prefers the Markdown README when several exist.
        candidates.sort(key=lambda p: (not p.lower().endswith(".md"), p))
        return self._file_payload(candidates[0])

    def tree_payload(self) -> Dict[str, Any]:
        type_map = {"blob": "blob", "tree": "tree", "commit": "commit", "symlink": "blob"}
        tree = []
        for p, (k, size) in sorted(self.entries.items()):
            item = {"path": p, "type": type_map.get(k, k)}
            if item["type"] == "blob" and size is not None:
                item["size"] = size  # GitHub includes blob sizes in tree responses
            tree.append(item)
        return {"tree": tree[:TREE_TRUNCATION_LIMIT], "truncated": len(tree) > TREE_TRUNCATION_LIMIT}

    def contents_payload(self, path: str) -> Optional[Any]:
        path = path.strip("/")
        if path and path not in self.entries:
            return None
        kind = self.entries[path][0] if path else "tree"
        if kind == "tree":
            listing = []
            for child in sorted(self._children.get(path, [])):
                child_kind, size = self.entries[child]
                listing.append({
                    "name": child.rsplit("/", 1)[-1],
                    "path": child,
                    "type": {"blob": "file", "tree": "dir", "commit": "submodule"}.get(child_kind, child_kind),
                    "size": size or 0,
                })
            return listing
        if kind == "symlink":
            return {"type": "symlink", "path": path, "target": self.blob(path).decode(errors="replace")}
        if kind == "commit":
            return {"type": "submodule", "path": path}
        return self._file_payload(path)

    def _file_payload(self, path: str) -> Dict[str, Any]:
        size = self.entries[path][1] or 0
        if size > CONTENTS_INLINE_LIMIT:
            content, encoding = "", "none"
        else:
            content, encoding = base64.b64encode(self.blob(path)).decode("ascii"), "base64"
        return {
            "type": "file", "path": path, "name": path.rsplit("/", 1)[-1], "size": size,
            "encoding": encoding, "content": content, "download_url": None,
        }


class OfflineGitHub:
    """Routes GitHub API URLs to LocalRepository objects."""

    def __init__(self) -> None:
        self.repositories: Dict[str, LocalRepository] = {}
        self.requests: Dict[str, int] = {}

    def add(self, repository: LocalRepository) -> None:
        self.repositories[repository.metadata["repository"].lower()] = repository

    def get(self, url: str) -> _Response:
        parsed = urlparse(url)
        parts = [unquote(p) for p in parsed.path.split("/") if p]
        if len(parts) < 3 or parts[0] != "repos":
            return _Response(404, {"message": "Not Found"}, url)
        repo = self.repositories.get(f"{parts[1]}/{parts[2]}".lower())
        if repo is None:
            return _Response(404, {"message": "Not Found (repository not pinned)"}, url)
        rest = parts[3:]
        kind = rest[0] if rest else "repo"
        self.requests[kind] = self.requests.get(kind, 0) + 1

        if not rest:
            return _Response(200, repo.repo_payload(), url)
        if rest == ["readme"]:
            payload = repo.readme_payload()
            return _Response(200, payload, url) if payload else _Response(404, {"message": "Not Found"}, url)
        if rest[:2] == ["git", "trees"]:
            return _Response(200, repo.tree_payload(), url)
        if rest[0] == "contents":
            payload = repo.contents_payload("/".join(rest[1:]))
            return _Response(200, payload, url) if payload is not None else _Response(404, {"message": "Not Found"}, url)
        return _Response(404, {"message": "Not Found"}, url)


class _MemoryCache:
    """Drop-in replacement for GitHubCache that never touches disk."""

    def __init__(self) -> None:
        self._data: Dict[Tuple[str, ...], Any] = {}

    def get(self, namespace: str, *parts: Any) -> Any:
        return self._data.get((namespace, *map(str, parts)))

    def set(self, namespace: str, value: Any, *parts: Any) -> None:
        self._data[(namespace, *map(str, parts))] = value

    def clear(self) -> None:
        self._data.clear()

    def stats(self) -> Dict[str, int]:
        return {"entries": len(self._data)}


def install(offline: OfflineGitHub) -> None:
    """Route GitHubContentService through `offline` (process-wide)."""
    from src.services.github import github_content

    def _offline_get(cls, url: str, timeout: int = 30):  # noqa: ARG001 - same signature as production
        response = offline.get(url)
        response.raise_for_status()
        return response

    github_content.GitHubContentService._get = classmethod(_offline_get)
    github_content._github_cache = _MemoryCache()

    def _no_network(*args: Any, **kwargs: Any):
        raise RuntimeError("Network access attempted during offline GitHub benchmark")

    # fetch_file only calls requests.get directly for non-inlined files with a
    # download_url; the emulator never returns one, so this must not happen.
    github_content.requests = type("NoNetworkRequests", (), {"get": staticmethod(_no_network),
                                                             "HTTPError": requests.HTTPError})
