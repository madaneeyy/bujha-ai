export type BrandSource = "github" | "arxiv" | "huggingface";

/** Tile colours (background + text) that keep each brand mark legible in both themes. */
export const SOURCE_TILE: Record<BrandSource, string> = {
  github: "bg-[var(--paper-dim)] text-[var(--ink)]",
  arxiv: "bg-[var(--brand-arxiv-dim)]",
  huggingface: "bg-[#12233D]",
};
