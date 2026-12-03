import { useMemo, useState } from "react";
import {
  BookOpen,
  ChevronDown,
  ExternalLink,
  FileText,
  SlidersHorizontal,
} from "lucide-react";

import { citedEvidenceNumbers } from "../lib/answerFormatting";
import { SourceLogo } from "./SourceLogo";

/** One retrieved passage as returned by /ask (fields vary by retriever). */
export type EvidenceItem = Record<string, unknown>;

export type SourceKind = "document" | "paper" | "repository" | "other";

export interface SourceInfo {
  title: string;
  kind: SourceKind;
  url?: string;
}

interface Passage {
  number: number; // citation number [n] = position in the evidence list
  item: EvidenceItem;
  cited: boolean;
  /** Text to display (the chunk overlap may be trimmed, see below). */
  content: string;
}

/**
 * Neighbouring chunks share a short overlap (the end of chunk k is repeated
 * at the start of chunk k+1). When both are shown, drop that repeated
 * opening paragraph from the later one.
 */
function trimSharedOverlap(previous: string, current: string): string {
  const [first, ...rest] = current.split(/\n\s*\n/);
  const opening = first.trim();
  if (rest.length > 0 && opening.length >= 40 && previous.includes(opening)) {
    return rest.join("\n\n");
  }
  return current;
}

interface SourceGroup {
  key: string;
  info: SourceInfo;
  passages: Passage[];
}

const SCORE_FIELDS: Array<[string, string]> = [
  ["relevance_score", "relevance"],
  ["hybrid_score", "hybrid"],
  ["semantic_score", "dense"],
  ["similarity_score", "dense"],
  ["bm25_score", "BM25"],
  ["lexical_score", "lexical"],
  ["rrf_score", "RRF"],
  ["mmr_score", "MMR"],
  ["redundancy_score", "redundancy"],
];

function text(value: unknown): string {
  return typeof value === "string" ? value.trim() : "";
}

const LIGATURES: Record<string, string> = {
  "ﬀ": "ff",
  "ﬁ": "fi",
  "ﬂ": "fl",
  "ﬃ": "ffi",
  "ﬄ": "ffl",
  "ﬅ": "st",
  "ﬆ": "st",
};

/**
 * Display cleanup: page markers, PDF ligatures ("eﬃcient"), words broken
 * across lines ("consump-\ntion"), and paragraphs repeated back to back
 * (left over in chunks stored before the ingestion fix).
 */
function cleanExcerpt(value: string): string {
  const text = value
    .replace(/\[Page \d+\]/gi, " ")
    .replace(/[ﬀ-ﬆ]/g, (ch) => LIGATURES[ch] ?? ch)
    .replace(/([A-Za-z])-\n([a-z])/g, "$1$2")
    .replace(/[ \t]+/g, " ");

  const paragraphs: string[] = [];
  for (const paragraph of text.split(/\n\s*\n/)) {
    const trimmed = paragraph.trim();
    if (trimmed && trimmed !== paragraphs[paragraphs.length - 1]) {
      paragraphs.push(trimmed);
    }
  }
  return paragraphs.join("\n\n");
}

function groupKey(item: EvidenceItem): string {
  return (
    text(item.document_id) ||
    text(item.repository) ||
    text(item.github_url) ||
    text(item.filename) ||
    text(item.path) ||
    text(item.source) ||
    "unknown"
  );
}

function fallbackInfo(item: EvidenceItem): SourceInfo {
  const retriever = text(item.retrieval_source).toLowerCase();
  const source = text(item.source);
  const filename = text(item.filename);

  if (retriever.includes("github") || /github\.com/i.test(source)) {
    const repo = source.replace(/^https?:\/\/github\.com\//i, "").replace(/\/$/, "");
    return {
      title: repo || filename || "GitHub repository",
      kind: "repository",
      url: /^https?:/i.test(source) ? source : undefined,
    };
  }

  return {
    title: filename || (/^https?:/i.test(source) ? source : "") || "Workspace document",
    kind: "document",
    url: /^https?:/i.test(source) ? source : undefined,
  };
}

function KindIcon({ kind }: { kind: SourceKind }) {
  const className = "shrink-0 text-[var(--cyan)]";
  if (kind === "paper") return <BookOpen size={13} className={className} />;
  if (kind === "repository")
    return <SourceLogo source="github" size={13} className="text-[var(--ink)]" />;
  return <FileText size={13} className={className} />;
}

function PassageView({
  messageId,
  passage,
  highlighted,
  showDetails,
  showPath,
}: {
  messageId: string;
  passage: Passage;
  highlighted: boolean;
  showDetails: boolean;
  showPath: boolean;
}) {
  const [expanded, setExpanded] = useState(false);
  const item = passage.item;
  const excerpt = cleanExcerpt(passage.content);
  const long = excerpt.length > 320;
  const page = typeof item.page === "number" ? item.page : null;
  const section = text(item.section);
  const path = showPath ? text(item.path) || text(item.filename) : "";

  const scores = SCORE_FIELDS.flatMap(([field, label]) => {
    const value = item[field];
    return typeof value === "number" ? [`${label} ${value.toFixed(3)}`] : [];
  }).filter((entry, index, all) => all.indexOf(entry) === index);
  const queryType = text(item.query_type);

  return (
    <div
      id={`evidence-${messageId}-${passage.number}`}
      className={[
        "rounded-lg border px-3 py-2.5 transition-colors duration-500",
        highlighted
          ? "border-[var(--cyan)] bg-[var(--cyan-dim)] ring-1 ring-[var(--cyan)]"
          : "border-[var(--line-soft)] bg-[var(--paper)]",
      ].join(" ")}
    >
      <div className="flex flex-wrap items-center gap-2 text-[10px] text-[var(--muted)]">
        <span
          className={[
            "inline-flex h-[18px] min-w-[18px] items-center justify-center rounded-md border px-1 font-[family-name:var(--font-mono)] text-[10px] font-semibold",
            passage.cited
              ? "border-[var(--line)] bg-[var(--paper-dim)] text-[var(--cyan)]"
              : "border-[var(--line-soft)] text-[var(--muted)]",
          ].join(" ")}
        >
          {passage.number}
        </span>
        {page !== null && <span>Page {page}</span>}
        {section && <span className="truncate">{section}</span>}
        {path && <span className="truncate font-[family-name:var(--font-mono)]">{path}</span>}
      </div>

      {excerpt && (
        <>
          <p
            className={[
              "mt-2 whitespace-pre-line text-xs leading-5 text-[var(--ink-soft)]",
              expanded ? "" : "line-clamp-3",
            ].join(" ")}
          >
            {excerpt}
          </p>
          {long && (
            <button
              type="button"
              onClick={() => setExpanded((value) => !value)}
              className="mt-1 text-[10px] font-medium text-[var(--cyan)] hover:underline"
            >
              {expanded ? "Show less" : "Show more"}
            </button>
          )}
        </>
      )}

      {showDetails && (scores.length > 0 || queryType) && (
        <p className="mt-2 font-[family-name:var(--font-mono)] text-[9px] leading-4 text-[var(--muted)]">
          {[`rank ${passage.number}`, ...scores, queryType && `query type ${queryType}`]
            .filter(Boolean)
            .join("  ·  ")}
        </p>
      )}
    </div>
  );
}

/**
 * Sources used for an answer: grouped by document, cited passages first,
 * short cleaned excerpts, uncited passages behind "Also retrieved", and an
 * optional "Retrieval details" view with per-passage scores.
 */
export function EvidencePanel({
  messageId,
  answer,
  sources,
  open,
  onToggle,
  highlighted,
  resolveSource,
  isGeneralChat,
}: {
  messageId: string;
  answer: string;
  sources: EvidenceItem[];
  open: boolean;
  onToggle: () => void;
  highlighted: number | null;
  resolveSource: (item: EvidenceItem) => SourceInfo | null;
  isGeneralChat: boolean;
}) {
  const [showUncited, setShowUncited] = useState(false);
  const [showDetails, setShowDetails] = useState(false);

  const cited = useMemo(
    () => citedEvidenceNumbers(answer, sources.length),
    [answer, sources.length],
  );

  const groups = useMemo(() => {
    const byKey = new Map<string, SourceGroup>();
    sources.forEach((item, index) => {
      const key = groupKey(item);
      let group = byKey.get(key);
      if (!group) {
        group = {
          key,
          info: resolveSource(item) ?? fallbackInfo(item),
          passages: [],
        };
        byKey.set(key, group);
      }
      group.passages.push({
        number: index + 1,
        item,
        cited: cited.has(index + 1),
        content: text(item.content),
      });
    });

    // Trim the shared overlap when a passage's preceding chunk is also shown.
    for (const group of byKey.values()) {
      const byChunkIndex = new Map<number, Passage>();
      for (const passage of group.passages) {
        if (typeof passage.item.chunk_index === "number") {
          byChunkIndex.set(passage.item.chunk_index, passage);
        }
      }
      for (const passage of group.passages) {
        const index = passage.item.chunk_index;
        const previous =
          typeof index === "number" ? byChunkIndex.get(index - 1) : undefined;
        if (previous) {
          passage.content = trimSharedOverlap(text(previous.item.content), passage.content);
        }
      }
    }

    // Documents with cited passages first, in order of their first citation.
    const firstCited = (group: SourceGroup) =>
      Math.min(...group.passages.filter((p) => p.cited).map((p) => p.number), Infinity);
    return [...byKey.values()].sort((a, b) => firstCited(a) - firstCited(b));
  }, [sources, cited, resolveSource]);

  const citedCount = cited.size;
  const uncitedCount = sources.length - citedCount;
  // Answers without any citation (e.g. older answers): show everything.
  const hideUncited = citedCount > 0 && !showUncited;

  if (sources.length === 0) {
    return (
      <p className="mt-3 text-[10px] text-[var(--muted)]">
        {isGeneralChat ? "Answered from general knowledge (no sources)." : "No sources were retrieved."}
      </p>
    );
  }

  const summary = [
    `${groups.length} ${groups.length === 1 ? "source" : "sources"}`,
    citedCount > 0
      ? `${citedCount} cited ${citedCount === 1 ? "passage" : "passages"}`
      : `${sources.length} ${sources.length === 1 ? "passage" : "passages"}`,
  ].join(" · ");

  return (
    <div className="mt-4">
      <button
        type="button"
        onClick={onToggle}
        className="flex w-full items-center gap-3 rounded-xl border border-[var(--line)] bg-[var(--paper-dim)] px-3.5 py-2.5 text-left"
        aria-expanded={open}
      >
        <BookOpen size={13} className="text-[var(--cyan)]" />
        <span className="min-w-0 flex-1 truncate text-[11px] font-semibold">
          Sources <span className="font-normal text-[var(--muted)]">· {summary}</span>
        </span>
        <ChevronDown
          size={13}
          className={["text-[var(--muted)] transition-transform", open ? "rotate-180" : ""].join(" ")}
        />
      </button>

      {open && (
        <div className="mt-2 space-y-3">
          {groups.map((group) => {
            const passages = group.passages
              .filter((p) => !hideUncited || p.cited)
              .sort((a, b) => Number(b.cited) - Number(a.cited) || a.number - b.number);
            if (passages.length === 0) return null;

            const pages = [
              ...new Set(
                group.passages
                  .map((p) => p.item.page)
                  .filter((page): page is number => typeof page === "number"),
              ),
            ].sort((a, b) => a - b);

            return (
              <div key={group.key} className="rounded-xl border border-[var(--line)] bg-[var(--paper)] p-3">
                <div className="flex items-start gap-2">
                  <KindIcon kind={group.info.kind} />
                  <div className="min-w-0 flex-1">
                    <p className="truncate text-xs font-semibold text-[var(--ink)]" title={group.info.title}>
                      {group.info.title}
                    </p>
                    {group.passages.some((p) => p.item.paper_full_text === false) && (
                      <p className="mt-0.5 text-[11px] text-[var(--muted)]">
                        <span className="font-[family-name:var(--font-mono)] text-[9px] font-semibold uppercase tracking-[0.08em] text-[var(--accent)]">
                          Abstract only
                        </span>{" "}
                        · the full text couldn't be downloaded
                      </p>
                    )}
                    {pages.length > 0 && (
                      <p className="mt-0.5 text-[10px] text-[var(--muted)]">
                        {pages.length === 1 ? "Page" : "Pages"} {pages.join(", ")}
                      </p>
                    )}
                  </div>
                  {group.info.url && (
                    <a
                      href={group.info.url}
                      target="_blank"
                      rel="noopener noreferrer"
                      className="inline-flex shrink-0 items-center gap-1 text-[10px] font-medium text-[var(--muted)] hover:text-[var(--ink)]"
                    >
                      <ExternalLink size={11} />
                      Open
                    </a>
                  )}
                </div>

                <div className="mt-2.5 space-y-2">
                  {passages.map((passage) => (
                    <PassageView
                      key={passage.number}
                      messageId={messageId}
                      passage={passage}
                      highlighted={highlighted === passage.number}
                      showDetails={showDetails}
                      showPath={group.info.kind === "repository"}
                    />
                  ))}
                </div>
              </div>
            );
          })}

          <div className="flex flex-wrap items-center justify-between gap-2 px-1">
            {citedCount > 0 && uncitedCount > 0 ? (
              <button
                type="button"
                onClick={() => setShowUncited((value) => !value)}
                className="text-[10px] font-medium text-[var(--muted)] hover:text-[var(--ink)]"
              >
                {showUncited
                  ? "Hide passages not cited in the answer"
                  : `Also retrieved (${uncitedCount}) — not cited in the answer`}
              </button>
            ) : (
              <span />
            )}

            <button
              type="button"
              onClick={() => setShowDetails((value) => !value)}
              className="inline-flex items-center gap-1.5 text-[10px] font-medium text-[var(--muted)] hover:text-[var(--ink)]"
              aria-pressed={showDetails}
            >
              <SlidersHorizontal size={11} />
              {showDetails ? "Hide retrieval details" : "Retrieval details"}
            </button>
          </div>
        </div>
      )}
    </div>
  );
}
