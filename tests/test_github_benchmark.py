import base64
import subprocess

import pytest

from evaluation.github_benchmark.offline_github import CONTENTS_INLINE_LIMIT, LocalRepository, OfflineGitHub
from evaluation.github_benchmark.run_github_benchmark import file_metrics, norm, split_of, unique_files


@pytest.fixture(scope="module")
def pinned_repo(tmp_path_factory):
    root = tmp_path_factory.mktemp("repo")

    def git(*args):
        return subprocess.run(["git", "-C", str(root), *args], capture_output=True, text=True, check=True).stdout

    git("init", "-q")
    (root / "README.md").write_text("# Demo\n", encoding="utf-8")
    (root / "src").mkdir()
    (root / "src" / "app.py").write_bytes(b"def run():\n    return 1\n")
    (root / ".github").mkdir()
    (root / ".github" / "ci.yml").write_text("on: push\n", encoding="utf-8")
    (root / "big.txt").write_bytes(b"x" * (CONTENTS_INLINE_LIMIT + 1))
    git("add", "-A")
    git("-c", "user.name=t", "-c", "user.email=t@example.com", "commit", "-q", "-m", "init")
    commit = git("rev-parse", "HEAD").strip()

    offline = OfflineGitHub()
    offline.add(LocalRepository(root, commit, {"repository": "owner/demo", "default_branch": "main",
                                               "description": "Demo repo", "language": "Python"}))
    return offline


API = "https://api.github.com/repos/owner/demo"


def test_metadata_and_readme(pinned_repo):
    meta = pinned_repo.get(API).json()
    assert meta["default_branch"] == "main" and meta["description"] == "Demo repo"

    readme = pinned_repo.get(API + "/readme").json()
    assert base64.b64decode(readme["content"]) == b"# Demo\n"


def test_tree_lists_blobs_and_directories(pinned_repo):
    tree = pinned_repo.get(API + "/git/trees/main?recursive=1").json()
    blobs = {item["path"] for item in tree["tree"] if item["type"] == "blob"}
    assert blobs == {"README.md", "src/app.py", ".github/ci.yml", "big.txt"}
    assert tree["truncated"] is False


def test_contents_directory_file_and_github_size_limit(pinned_repo):
    root = {e["path"]: e["type"] for e in pinned_repo.get(API + "/contents").json()}
    assert root["src"] == "dir" and root["README.md"] == "file"

    source = pinned_repo.get(API + "/contents/src/app.py?ref=main").json()
    assert base64.b64decode(source["content"]) == b"def run():\n    return 1\n"

    # GitHub's Contents API does not inline files over 1 MB.
    big = pinned_repo.get(API + "/contents/big.txt").json()
    assert big["content"] == "" and big["encoding"] == "none"


def test_unknown_paths_and_repositories_are_404(pinned_repo):
    assert pinned_repo.get(API + "/contents/missing.py").status_code == 404
    assert pinned_repo.get("https://api.github.com/repos/other/repo").status_code == 404


def test_repository_must_be_at_pinned_commit(tmp_path):
    subprocess.run(["git", "-C", str(tmp_path), "init", "-q"], check=True)
    (tmp_path / "a.txt").write_text("a", encoding="utf-8")
    subprocess.run(["git", "-C", str(tmp_path), "add", "-A"], check=True)
    subprocess.run(["git", "-C", str(tmp_path), "-c", "user.name=t", "-c", "user.email=t@example.com",
                    "commit", "-q", "-m", "a"], check=True)
    with pytest.raises(RuntimeError):
        LocalRepository(tmp_path, "0" * 40, {"repository": "o/r"})


def test_file_metrics_collapse_chunks_to_files():
    ranked = unique_files(["src/b.py", "src/b.py", "./src/a.py", "docs/x.md"])
    assert ranked == ["src/b.py", "src/a.py", "docs/x.md"]

    metrics = file_metrics(fetched=["src/a.py", "src/b.py"], ranked=ranked, gold=["src/a.py", "src/c.py"])
    assert metrics["acquisition"] == 0.5
    assert metrics["hit@5"] == 1.0
    assert metrics["recall@5"] == 0.5
    assert metrics["mrr"] == 0.5


def test_paths_keep_leading_dot_directories():
    assert norm(".github/ci.yml") == ".github/ci.yml"
    assert norm("./src\\a.py") == "src/a.py"


def test_split_is_fixed_by_repository_number():
    assert [split_of(r) for r in ("R01", "R02", "R19", "R20")] == ["dev", "test", "dev", "test"]
