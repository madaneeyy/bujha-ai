/**
 * Helpers for rendering assistant answers (see components/MarkdownAnswer).
 */

export const CITE_PREFIX = "#cite-";

/**
 * Bring model output into the shape the renderer expects:
 * - citations written as 【Evidence 3】, 【3】, [Evidence 3] or (Evidence 3)
 *   become [3]; "[2, 5]" becomes "[2][5]";
 * - \( ... \) and \[ ... \] math become $...$ and $$...$$;
 * - [n] becomes a link to "#cite-n" (rendered as a chip), but only for
 *   evidence numbers that exist.
 * Fenced code blocks are left untouched.
 */
export function normalizeAnswer(text: string, evidenceCount: number): string {
  return text
    .split(/(```[\s\S]*?```)/g)
    .map((segment, index) => {
      if (index % 2 === 1) return segment; // code fence

      let out = segment
        // 【3】, 【Evidence 3】 and gpt-oss style 【3†L1-L8】
        .replace(/【\s*(?:Evidence\s*)?(\d{1,3})(?:†[^】]*)?\s*】/gi, "[$1]")
        .replace(/\[\s*Evidence\s+(\d{1,3})\s*\]/gi, "[$1]")
        .replace(/\(\s*Evidence\s+(\d{1,3})\s*\)/gi, "[$1]")
        .replace(/\[(\d{1,3}(?:\s*,\s*\d{1,3})+)\]/g, (_match, list: string) =>
          list
            .split(",")
            .map((value) => `[${value.trim()}]`)
            .join(""),
        )
        .replace(/\\\[([\s\S]+?)\\\]/g, (_match, math: string) => `$$${math}$$`)
        .replace(/\\\(([\s\S]+?)\\\)/g, (_match, math: string) => `$${math}$`);

      // [n] -> [[n]](#cite-n), unless it is already link text "[n](" .
      out = out.replace(/\[(\d{1,3})\](?!\()/g, (match, value: string) => {
        const n = Number(value);
        return n >= 1 && n <= evidenceCount
          ? `[[${n}]](${CITE_PREFIX}${n})`
          : match;
      });

      return out;
    })
    .join("");
}

/** Evidence numbers the answer actually cites (same rules as the chips). */
export function citedEvidenceNumbers(text: string, evidenceCount: number): Set<number> {
  const cited = new Set<number>();
  // Matches the "](#cite-n)" links produced by normalizeAnswer.
  const pattern = /\]\(#cite-(\d+)\)/g;
  for (const match of normalizeAnswer(text, evidenceCount).matchAll(pattern)) {
    cited.add(Number(match[1]));
  }
  return cited;
}
