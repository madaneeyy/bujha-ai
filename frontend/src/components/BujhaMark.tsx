/**
 * The Bujha AI symbol: a monoline "b" whose dot is a square footnote marker.
 *
 * Small-size cut of branding/final/bujha-symbol-small.svg (heavier stroke,
 * larger square), which is the right drawing below 48 px. Colours come from
 * the theme tokens, so the mark follows light and dark mode automatically.
 */
export function BujhaMark({
  className = "",
  title = "Bujha AI",
}: {
  className?: string;
  title?: string;
}) {
  return (
    <svg
      viewBox="22 22 208 208"
      className={className}
      role={title ? "img" : undefined}
      aria-hidden={title ? undefined : true}
      aria-label={title || undefined}
    >
      {title && <title>{title}</title>}
      <path
        fill="var(--ink)"
        d="M48 48A18 18 0 0 1 84 48V204A18 18 0 0 1 48 204ZM48 152A70 70 0 1 1 188 152A70 70 0 1 1 48 152ZM84 152A34 34 0 1 0 152 152A34 34 0 1 0 84 152Z"
      />
      <path fill="var(--accent)" d="M160 30H204V74H160Z" />
    </svg>
  );
}
