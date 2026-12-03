from src.services.github import path_ranking as pr
from src.services.github.github_content import GitHubContentService


def test_stemming_aligns_agent_nouns_with_actions():
    pairs = [("router", "routing"), ("binder", "binding"), ("processor", "processing"),
             ("mapper", "mapping"), ("controller", "controlling"), ("dispatcher", "dispatch")]
    for left, right in pairs:
        assert pr.stem(left) == pr.stem(right), (left, right)
    # Short words are left alone.
    assert pr.stem("user") == "user"


def test_path_tokens_split_camel_case_and_weight_file_name():
    tokens = pr.path_tokens("spring-context/src/main/java/DefaultLifecycleProcessor.java")
    assert tokens.count("lifecycl") == 2 and tokens.count("process") == 2
    assert tokens.count("context") == 1


def test_bm25_prefers_files_combining_several_query_concepts():
    paths = [
        "spring-context/src/main/java/org/springframework/context/Lifecycle.java",
        "spring-context/src/main/java/org/springframework/context/support/DefaultLifecycleProcessor.java",
        "spring-core/src/main/java/org/springframework/core/Ordered.java",
    ]
    scores = pr.bm25_path_scores(paths, "How does the lifecycle processor coordinate start and stop phases?")
    assert max(scores, key=scores.get).endswith("DefaultLifecycleProcessor.java")


def test_question_words_do_not_match_paths():
    assert pr.query_tokens("Where is it implemented and defined?") == []


def test_path_roles():
    assert pr.path_role("src/test/java/FooTests.java") == "test"
    assert pr.path_role("packages/core/router.spec.ts") == "test"
    assert pr.path_role("binding/form_mapping_test.go") == "test"
    assert pr.path_role("examples/mvc/index.js") == "example"
    assert pr.path_role("docs/guide.md") == "docs"
    assert pr.path_role("README.md") == "docs"
    assert pr.path_role("src/flask/app.py") == "primary"
    assert pr.path_role("src/Contest.java") == "primary"


def test_wanted_roles_follow_the_question():
    assert pr.wanted_roles("Where is routing implemented?") == {"primary"}
    assert "test" in pr.wanted_roles("Which tests cover routing?")
    assert "docs" in pr.wanted_roles("Where is the interface documented for users?")
    assert "example" in pr.wanted_roles("Is there an example of error pages?")


def test_reciprocal_rank_fusion():
    fused = pr.fuse_rankings([["a", "b", "c"], ["b", "c"]])
    assert fused == ["b", "c", "a"]  # found by both lists beats first in only one


def test_prefer_wanted_roles_is_a_stable_reorder():
    items = [{"path": "tests/test_app.py"}, {"path": "src/app.py"}, {"path": "docs/app.md"},
             {"path": "src/cli.py"}]
    ordered = GitHubContentService._prefer_wanted_roles(items, "Where is the app object implemented?")
    assert [i["path"] for i in ordered] == ["src/app.py", "src/cli.py", "tests/test_app.py", "docs/app.md"]


def test_class_defaults_stay_legacy():
    # The class keeps the pre-benchmark behaviour; backend/main.py switches the
    # new behaviour on via backend/services/github_settings.py.
    assert GitHubContentService.PATH_RANKING == "lexical"
    assert GitHubContentService.PREFER_PRIMARY_FILES is False


def test_weighted_fusion_down_weights_a_ranking():
    # Without weights "z" (first in two lists) wins; a small weight on the
    # second list lets "a" (first in the main list) win.
    assert pr.fuse_rankings([["a", "z"], ["z", "a"], ["z"]])[0] == "z"
    assert pr.fuse_rankings([["a", "z"], ["z", "a"]], weights=[1.0, 0.1])[0] == "a"


def test_size_prior_only_reorders_matching_files():
    candidates = [{"path": "src/small_router.py", "score": 100.0, "matched_terms": [], "reasons": []}]
    supported = ["src/small_router.py", "src/routing.py", "src/huge_unrelated.py"]
    sizes = {"src/small_router.py": 100, "src/routing.py": 90_000, "src/huge_unrelated.py": 10_000_000}
    saved = GitHubContentService.SIZE_PRIOR_WEIGHT
    try:
        GitHubContentService.SIZE_PRIOR_WEIGHT = 1.0
        fused = GitHubContentService._fuse_path_rankings(candidates, supported, "Where is routing done?", sizes=sizes)
    finally:
        GitHubContentService.SIZE_PRIOR_WEIGHT = saved
    paths = [c["path"] for c in fused]
    assert "src/huge_unrelated.py" not in paths  # a big file that matches nothing never enters
    assert set(paths) == {"src/small_router.py", "src/routing.py"}


def test_query_expansion_adds_terms_and_falls_back_on_failure(monkeypatch):
    # No network: the layout comes from a stub.
    monkeypatch.setattr(GitHubContentService, "repository_layout", classmethod(lambda cls, url, branch=None: ["src/"]))
    meta = {"owner": "o", "repository": "r"}

    def working(**kwargs):
        assert kwargs["repository"] == "o/r" and kwargs["layout"] == ["src/"]
        return ["sessions.py", "sessions.py", "SessionInterface"]

    monkeypatch.setattr(GitHubContentService, "query_expander", staticmethod(working))
    out = GitHubContentService._expand_query_for_paths("https://github.com/o/r", "Where is state kept?", None, meta)
    assert out == "Where is state kept?\nsessions.py SessionInterface"

    def broken(**kwargs):
        raise RuntimeError("no api key")

    monkeypatch.setattr(GitHubContentService, "query_expander", staticmethod(broken))
    out = GitHubContentService._expand_query_for_paths("https://github.com/o/r", "Where is routing?", None, meta)
    assert out == "Where is routing?"


def test_expander_reply_parsing():
    from backend.services.github_query_expansion import _parse_terms

    assert _parse_terms('Sure: {"terms": ["sessions.py", "SessionInterface"]}') == ["sessions.py", "SessionInterface"]
    assert _parse_terms('"routing.py", "Router"') == ["routing.py", "Router"]
    assert _parse_terms("nothing useful") == []


def test_new_switches_default_off():
    assert GitHubContentService.SIZE_PRIOR_WEIGHT == 0.0
    assert GitHubContentService.QUERY_EXPANSION is False
    assert GitHubContentService.CONTENT_RANKING == "legacy"
