"""
LLM-guided query expansion for GitHub file selection.

The first stage of GitHub retrieval chooses files from their paths alone, so
a question that never names the file ("where is per-user state persisted?")
cannot match `sessions.py` lexically. This expander asks the configured LLM
for likely file, class and directory names, given the repository name,
description and a compact folder layout. GitHubContentService adds them to
the query used for path ranking only; chunk retrieval still uses the
original question.

Failures (no API key, timeout, unparsable reply) return [] so the pipeline
falls back to the plain question.

Caveat measured in evaluation/github_benchmark/GITHUB_RETRIEVAL.md: on
well-known repositories the LLM may recall real file names from training
data, so benchmark gains can overstate the benefit on unfamiliar code.
"""

from __future__ import annotations

import json
import os
import re
from typing import List, Sequence

from backend.services import llm_service

# Expansion must never make a GitHub question slow: past this many seconds
# the question continues without suggested names.
TIMEOUT_SECONDS = float(os.getenv("GITHUB_QUERY_EXPANSION_TIMEOUT", "8"))

PROMPT = """You help locate source code in the GitHub repository {repository}.
Description: {description}

Repository layout (directories up to two levels, then root files):
{layout}

Question: {question}

List up to 10 short search terms that are likely to appear in the PATHS of the
files that answer the question: file names, class or module names, or
directory names. Prefer concrete identifiers (e.g. "sessions.py",
"DispatcherServlet", "routing") over generic words. Do not repeat the question.
Reply with JSON only: {{"terms": ["...", "..."]}}"""


def _parse_terms(text: str) -> List[str]:
    match = re.search(r"\{.*\}", text or "", flags=re.DOTALL)
    if match:
        try:
            terms = json.loads(match.group(0)).get("terms", [])
            return [str(t) for t in terms if isinstance(t, (str, int, float))]
        except (ValueError, AttributeError):
            pass
    # Fallback: a bare list of quoted strings.
    return re.findall(r'"([^"\n]{1,80})"', text or "")


def expand_query(
    *,
    question: str,
    repository: str,
    description: str,
    layout: Sequence[str],
) -> List[str]:
    prompt = PROMPT.format(
        repository=repository,
        description=description or "not provided",
        layout="\n".join(layout) or "(unknown)",
        question=question,
    )
    try:
        response = llm_service.chat(
            messages=[{"role": "user", "content": prompt}], stream=False, timeout=TIMEOUT_SECONDS
        )
        return _parse_terms(llm_service.extract_content(response))[:10]
    except Exception as exc:  # never break a question because expansion failed
        print("GitHub query expansion unavailable:", exc)
        return []
