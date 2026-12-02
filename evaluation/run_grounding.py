"""
Grounding (faithfulness) evaluation of generated answers.

For each benchmark question the production pipeline retrieves evidence,
builds the production prompt and generates an answer. The answer is split
into claims (sentences / bullet points); for every claim that cites evidence
([n]), an LLM judge from a different model family decides whether the cited
passages support it.

    python -m evaluation.run_grounding                   # v1 benchmark (32 questions)
    python -m evaluation.run_grounding --dataset evaluation/datasets/benchmark_v2.json --limit 40

Metrics (per answer, then averaged over answers):
* citation coverage   = claims with >= 1 citation / all claims
* invalid citations   = citations to evidence numbers that do not exist
* supported rate      = cited claims judged "supported" / cited claims
* partial / unsupported rates likewise
* fully grounded      = share of answers whose cited claims are all supported

Limitations: the judge is an LLM and has not been validated against human
labels; uncited claims are counted but not judged; one answer per question.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from dotenv import load_dotenv  # noqa: E402

load_dotenv(ROOT / ".env")
os.environ["DENSE_RETRIEVAL_BACKEND"] = "local"
os.environ["PGVECTOR_ENABLED"] = "false"
os.environ.setdefault("OLLAMA_TEMPERATURE", "0")  # deterministic-as-possible generation

import requests  # noqa: E402

from evaluation.retrieval_metrics import bootstrap_ci, mean  # noqa: E402
from evaluation.run_benchmark import CHUNKS, DATASET, SEED, _git_commit, _load, _sha256  # noqa: E402

JUDGE_MODEL = os.getenv("GROUNDING_JUDGE_MODEL", "qwen/qwen3.8-27b")
GROQ_URL = "https://api.groq.com/openai/v1/chat/completions"
RESULTS = ROOT / "evaluation" / "results"

# Accepts [3], [2, 5], [Evidence 3], 【3】 and gpt-oss style 【3†L1-L8】.
CITATION_RE = re.compile(
    r"【\s*(?:Evidence\s*)?(\d{1,3})(?:†[^】]*)?\s*】"
    r"|\[\s*Evidence\s+(\d{1,3})\s*\]"
    r"|\[(\d{1,3}(?:\s*,\s*\d{1,3})*)\]"
)
TRUNCATION_MARK = "cut off because it reached the length limit"

JUDGE_PROMPT = """You check whether claims in an answer are supported by the evidence passages they cite.

Rules:
- Judge each claim ONLY against the passages it cites (listed under "cites").
- "supported": the cited passages state or directly imply the claim.
- "partial": the cited passages support part of the claim, but some content (a detail, number, name or conclusion) is not in them.
- "unsupported": the cited passages do not support the claim, or contradict it.
- Do not use outside knowledge. Paraphrase is fine; meaning must match.

EVIDENCE PASSAGES:
{passages}

CLAIMS:
{claims}

Return JSON only: {{"claims": [{{"id": <claim id>, "label": "supported|partial|unsupported", "reason": "<= 20 words"}}]}}"""


# ---------------------------------------------------------------------------
# Answer generation (production code paths)
# ---------------------------------------------------------------------------


def generate(question: str, chunks: List[Dict[str, Any]], retriever) -> Dict[str, Any]:
    from backend.main import build_messages, build_system_prompt, format_retrieved_context
    from backend.services import llm_service

    retrieved = retriever.retrieve(question, chunks, top_k=5)
    context = format_retrieved_context(retrieved)
    system = build_system_prompt(context, None, question)
    response = _with_retry(lambda: llm_service.chat(messages=build_messages(question, [], system), stream=False))
    answer = llm_service.extract_content(response)
    return {"answer": answer, "evidence": [c.get("content", "") for c in retrieved],
            "evidence_pages": [c.get("page") for c in retrieved]}


# ---------------------------------------------------------------------------
# Claims and citations
# ---------------------------------------------------------------------------


def split_claims(answer: str) -> List[Dict[str, Any]]:
    """Sentences and bullet points with the citation numbers they carry."""
    claims = []
    for line in answer.splitlines():
        text = line.strip().lstrip("-*•").strip()
        if not text or text.startswith("#") or text.startswith("|---") or TRUNCATION_MARK in text:
            continue
        if text.startswith("|"):  # table row: one claim per row
            parts = [text]
        else:
            parts = re.split(r"(?<=[.!?])\s+(?=[A-Z*(\[])", text)
        for part in parts:
            cites: List[int] = []
            for match in CITATION_RE.finditer(part):
                group = match.group(1) or match.group(2) or match.group(3)
                cites += [int(n) for n in re.split(r"\s*,\s*", group)]
            plain = CITATION_RE.sub("", part).strip(" *_:")
            if len(plain) >= 25:  # skip fragments and labels
                claims.append({"text": plain, "cites": sorted(set(cites))})
    return claims


# ---------------------------------------------------------------------------
# Judge
# ---------------------------------------------------------------------------


def _with_retry(call, attempts: int = 6):
    for attempt in range(attempts):
        try:
            return call()
        except requests.HTTPError as exc:
            status = exc.response.status_code if exc.response is not None else None
            if status in (429, 500, 502, 503) and attempt < attempts - 1:
                retry_after = exc.response.headers.get("retry-after") if exc.response is not None else None
                time.sleep(float(retry_after) if retry_after and retry_after.replace(".", "").isdigit()
                           else 5 * (attempt + 1))
                continue
            raise


def judge(claims: List[Dict[str, Any]], evidence: List[str]) -> List[Dict[str, Any]]:
    cited = [c for c in claims if c["cites"]]
    if not cited:
        return []
    used = sorted({n for c in cited for n in c["cites"] if 1 <= n <= len(evidence)})
    passages = "\n\n".join(f"[{n}] {evidence[n - 1][:2500]}" for n in used)
    claim_lines = "\n".join(
        f'{{"id": {i}, "claim": {json.dumps(c["text"])}, "cites": {[n for n in c["cites"] if n in used]}}}'
        for i, c in enumerate(cited, 1)
    )
    payload = {
        "model": JUDGE_MODEL,
        "temperature": 0,
        "max_tokens": 2048,
        "response_format": {"type": "json_object"},
        "reasoning_format": "hidden",
        "messages": [{"role": "user", "content": JUDGE_PROMPT.format(passages=passages, claims=claim_lines)}],
    }

    def call():
        response = requests.post(GROQ_URL, json=payload, timeout=(15, 120),
                                 headers={"Authorization": f"Bearer {os.environ['GROQ_API_KEY']}"})
        response.raise_for_status()
        return response.json()

    data = _with_retry(call)
    content = data["choices"][0]["message"]["content"]
    labels = {int(item["id"]): item for item in json.loads(content).get("claims", [])}
    results = []
    for i, claim in enumerate(cited, 1):
        valid = [n for n in claim["cites"] if 1 <= n <= len(evidence)]
        item = labels.get(i, {})
        label = item.get("label") if valid else "unsupported"
        if label not in {"supported", "partial", "unsupported"}:
            label = "unjudged"
        results.append({**claim, "valid_cites": valid, "label": label,
                        "reason": item.get("reason", "" if valid else "only invalid citations")})
    return results


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dataset", type=Path, default=DATASET)
    parser.add_argument("--limit", type=int, default=0, help="evaluate only the first N questions")
    parser.add_argument("--reranker", action="store_true",
                        help="use the int8 reranker (default: off, as deployed on Render)")
    parser.add_argument("--pause", type=float, default=2.0, help="seconds between LLM calls (rate limits)")
    args = parser.parse_args()

    from backend.services import llm_service
    from src.services.document_rag.document_retriever import DocumentRetriever

    dataset_path = args.dataset if args.dataset.is_absolute() else ROOT / args.dataset
    questions, corpora, dataset, _ = _load(dataset_path.resolve(), include_drafts=False)
    if args.limit:
        questions = questions[: args.limit]
    retriever = DocumentRetriever(
        fusion_mode="equal", reranker_enabled=args.reranker,
        reranker_model_name="cross-encoder/ms-marco-MiniLM-L-6-v2-int8",
    )

    run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    out = RESULTS / f"grounding_{run_id}"
    out.mkdir(parents=True, exist_ok=True)
    records = []
    for index, q in enumerate(questions, 1):
        generated = generate(q["question"], corpora[q["document"]], retriever)
        time.sleep(args.pause)
        claims = split_claims(generated["answer"])
        judged = judge(claims, generated["evidence"])
        time.sleep(args.pause)
        counts = Counter(c["label"] for c in judged)
        all_cites = [n for c in claims for n in c["cites"]]
        record = {
            "id": q["id"], "document": q["document"], "query_type": q["query_type"],
            "question": q["question"], "answer": generated["answer"],
            "evidence_pages": generated["evidence_pages"],
            "claims": len(claims), "cited_claims": len(judged),
            "invalid_citations": sum(1 for n in all_cites if not 1 <= n <= len(generated["evidence"])),
            "supported": counts["supported"], "partial": counts["partial"],
            "unsupported": counts["unsupported"], "unjudged": counts["unjudged"],
            "truncated": TRUNCATION_MARK in generated["answer"],
            "judgements": judged,
        }
        records.append(record)
        with open(out / "answers.jsonl", "a", encoding="utf-8") as handle:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")
        print(f"  [{index}/{len(questions)}] {q['id']}: {record['cited_claims']}/{record['claims']} cited, "
              f"{record['supported']} supported, {record['partial']} partial, "
              f"{record['unsupported']} unsupported", flush=True)

    def rate(record, key):
        return record[key] / record["cited_claims"] if record["cited_claims"] else None

    answered = [r for r in records if r["cited_claims"]]
    coverage = [r["cited_claims"] / r["claims"] for r in records if r["claims"]]
    supported = [rate(r, "supported") for r in answered]
    summary = {
        "questions": len(records),
        "answers_with_citations": len(answered),
        "claims": sum(r["claims"] for r in records),
        "cited_claims": sum(r["cited_claims"] for r in records),
        "citation_coverage_mean": mean(coverage),
        "invalid_citations_total": sum(r["invalid_citations"] for r in records),
        "supported_rate_mean": mean(supported),
        "supported_rate_ci95": bootstrap_ci(supported, seed=SEED),
        "partial_rate_mean": mean([rate(r, "partial") for r in answered]),
        "unsupported_rate_mean": mean([rate(r, "unsupported") for r in answered]),
        "fully_grounded_answers": sum(1 for r in answered if r["supported"] == r["cited_claims"]) / max(1, len(answered)),
        "truncated_answers": sum(1 for r in records if r["truncated"]),
        "unjudged_claims": sum(r["unjudged"] for r in records),
    }
    run = {
        "run_id": run_id, "dataset": {"path": str(dataset_path.relative_to(ROOT)), "sha256": _sha256(dataset_path)},
        "generator": {"provider": llm_service.LLM_PROVIDER, "model": llm_service.get_model(),
                      "temperature": os.environ.get("OLLAMA_TEMPERATURE")},
        "judge": {"model": JUDGE_MODEL, "temperature": 0},
        "retrieval": {"fusion_mode": "equal", "reranker": "int8" if args.reranker else "off", "top_k": 5},
        "git": _git_commit(), "summary": summary,
    }
    (out / "run.json").write_text(json.dumps(run, indent=2), encoding="utf-8")

    by_type: Dict[str, List[float]] = {}
    for r in answered:
        by_type.setdefault(r["query_type"], []).append(rate(r, "supported"))
    lines = [
        f"# Grounding evaluation — run {run_id}", "",
        f"* Dataset: `{run['dataset']['path']}`, {summary['questions']} questions",
        f"* Generator: {run['generator']['model']} ({run['generator']['provider']}, temperature "
        f"{run['generator']['temperature']}); judge: {JUDGE_MODEL} (temperature 0)",
        f"* Retrieval: production document retriever, equal-weight RRF, reranker {run['retrieval']['reranker']}, top 5",
        f"* Code: commit `{(run['git']['commit'] or 'unknown')[:10]}`{' (uncommitted changes)' if run['git']['dirty'] else ''}",
        "", "## Summary", "",
        "| Metric | Value |", "|---|---:|",
        f"| Answers with at least one citation | {summary['answers_with_citations']} / {summary['questions']} |",
        f"| Claims (sentences / bullets) | {summary['claims']} |",
        f"| Citation coverage (cited claims / claims, mean per answer) | {summary['citation_coverage_mean']:.4f} |",
        f"| Invalid citations (non-existent evidence numbers) | {summary['invalid_citations_total']} |",
        f"| Supported rate (mean per answer) | {summary['supported_rate_mean']:.4f} "
        f"[{summary['supported_rate_ci95'][0]:.4f}, {summary['supported_rate_ci95'][1]:.4f}] |",
        f"| Partially supported rate | {summary['partial_rate_mean']:.4f} |",
        f"| Unsupported rate | {summary['unsupported_rate_mean']:.4f} |",
        f"| Fully grounded answers (all cited claims supported) | {summary['fully_grounded_answers']:.4f} |",
        f"| Truncated answers | {summary['truncated_answers']} |",
        "", "## Supported rate by query type", "", "| Query type | Answers | Supported rate |", "|---|---:|---:|",
        *[f"| {t} | {len(v)} | {mean(v):.4f} |" for t, v in sorted(by_type.items())],
        "", "## Unsupported and partially supported claims", "",
    ]
    for r in records:
        for j in r["judgements"]:
            if j["label"] in {"unsupported", "partial"}:
                lines.append(f"* **{r['id']}** ({j['label']}, cites {j['cites']}): {j['text'][:180]} — _{j['reason']}_")
    lines += ["", "## Notes", "",
              "* The judge is an LLM from a different model family than the generator; its labels have not "
              "been validated against human judgements.",
              "* Only claims with citations are judged; uncited claims are reported via citation coverage.",
              "* One generated answer per question; generation at temperature 0 is close to, but not "
              "guaranteed, deterministic."]
    (out / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"\nResults: {out.relative_to(ROOT)}\n")
    print("\n".join(lines[:22]))


if __name__ == "__main__":
    main()
