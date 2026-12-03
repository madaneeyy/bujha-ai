import type { ReactNode } from "react";
import ReactMarkdown, { type Components } from "react-markdown";
import rehypeKatex from "rehype-katex";
import remarkGfm from "remark-gfm";
import remarkMath from "remark-math";
import "katex/dist/katex.min.css";

import { CITE_PREFIX, normalizeAnswer } from "../lib/answerFormatting";

/**
 * Renders an assistant answer: Markdown (GFM tables, lists, code), math via
 * KaTeX, and evidence citations "[n]" as clickable chips.
 *
 * Raw HTML in the model output is NOT rendered (react-markdown escapes it),
 * so answer text cannot inject markup into the page.
 */

function buildComponents(onCite?: (n: number) => void): Components {
  return {
    a({ href, children }) {
      if (href?.startsWith(CITE_PREFIX)) {
        const n = Number(href.slice(CITE_PREFIX.length));
        return (
          <button
            type="button"
            onClick={() => onCite?.(n)}
            className="mx-0.5 inline-flex h-[18px] min-w-[18px] -translate-y-px items-center justify-center rounded-md border border-[var(--line)] bg-[var(--paper-dim)] px-1 align-middle font-[family-name:var(--font-mono)] text-[10px] font-semibold leading-none text-[var(--cyan)] transition-colors hover:border-[var(--cyan)] hover:bg-[var(--cyan-dim)]"
            title={`Show evidence ${n}`}
            aria-label={`Show evidence ${n}`}
          >
            {n}
          </button>
        );
      }

      return (
        <a
          href={href}
          target="_blank"
          rel="noopener noreferrer"
          className="text-[var(--cyan)] underline-offset-2 hover:underline"
        >
          {children}
        </a>
      );
    },
    h1: ({ children }) => (
      <h3 className="mt-5 mb-2 font-[family-name:var(--font-display)] text-base font-semibold text-[var(--ink)] first:mt-0">
        {children}
      </h3>
    ),
    h2: ({ children }) => (
      <h3 className="mt-5 mb-2 font-[family-name:var(--font-display)] text-base font-semibold text-[var(--ink)] first:mt-0">
        {children}
      </h3>
    ),
    h3: ({ children }) => (
      <h4 className="mt-4 mb-1.5 text-sm font-semibold text-[var(--ink)] first:mt-0">
        {children}
      </h4>
    ),
    h4: ({ children }) => (
      <h5 className="mt-3 mb-1 text-sm font-semibold text-[var(--ink)] first:mt-0">
        {children}
      </h5>
    ),
    p: ({ children }) => <p className="my-2.5 first:mt-0 last:mb-0">{children}</p>,
    ul: ({ children }) => <ul className="my-2.5 list-disc space-y-1 pl-5">{children}</ul>,
    ol: ({ children }) => <ol className="my-2.5 list-decimal space-y-1 pl-5">{children}</ol>,
    li: ({ children }) => <li className="pl-0.5 marker:text-[var(--muted)]">{children}</li>,
    strong: ({ children }) => (
      <strong className="font-semibold text-[var(--ink)]">{children}</strong>
    ),
    blockquote: ({ children }) => (
      <blockquote className="my-3 border-l-2 border-[var(--line)] pl-3 text-[var(--muted)]">
        {children}
      </blockquote>
    ),
    hr: () => <hr className="my-4 border-[var(--line-soft)]" />,
    table: ({ children }) => (
      <div className="my-3 overflow-x-auto rounded-lg border border-[var(--line)]">
        <table className="w-full border-collapse text-left text-xs">{children}</table>
      </div>
    ),
    thead: ({ children }) => <thead className="bg-[var(--paper-dim)]">{children}</thead>,
    th: ({ children }) => (
      <th className="border-b border-[var(--line)] px-3 py-2 font-semibold text-[var(--ink)]">
        {children}
      </th>
    ),
    td: ({ children }) => (
      <td className="border-b border-[var(--line-soft)] px-3 py-2 align-top">{children}</td>
    ),
    pre: ({ children }) => (
      <pre className="my-3 overflow-x-auto rounded-lg border border-[var(--line)] bg-[var(--paper-dim)] p-3 text-xs leading-5">
        {children}
      </pre>
    ),
    code: ({ className, children }) => (
      <code
        className={
          className
            ? `${className} font-[family-name:var(--font-mono)]`
            : "rounded bg-[var(--paper-dim)] px-1 py-0.5 font-[family-name:var(--font-mono)] text-[0.85em]"
        }
      >
        {children}
      </code>
    ),
  };
}

export function MarkdownAnswer({
  content,
  evidenceCount,
  onCite,
}: {
  content: string;
  evidenceCount: number;
  onCite?: (n: number) => void;
}): ReactNode {
  return (
    <div className="text-sm leading-7 text-[var(--ink-soft)]">
      <ReactMarkdown
        remarkPlugins={[remarkGfm, remarkMath]}
        rehypePlugins={[rehypeKatex]}
        components={buildComponents(onCite)}
      >
        {normalizeAnswer(content, evidenceCount)}
      </ReactMarkdown>
    </div>
  );
}
