"""Builds the Bujha AI logo masters (outlined, no strokes) in branding/final/.

Geometry (all in SVG units):
  symbol   viewBox 0 0 256 256: stem 28 wide with round ends (x 56-84, y 36-216),
           ring centre (120,152) R64 / r36 (stroke 28), footnote square 32 (x 168-200, y 36-68).
  wordmark monoline, stroke 15, x-height 60, ascender 90; j-dot is the 18-unit footnote square.
All outlines run clockwise and holes counter-clockwise, so the default nonzero fill unions them.
"""

from pathlib import Path

INK, ACCENT = "#12233D", "#FF5A1F"
INK_DARK, ACCENT_DARK = "#EAF0F7", "#FF7A45"
OUT = Path(__file__).resolve().parent / "final"


def f(v):
    return f"{v:.2f}".rstrip("0").rstrip(".")


def stem(x, y_top, y_bot, w):
    """Vertical bar with round ends; (x, y_top)-(x, y_bot) are the cap centres."""
    h = w / 2
    return (f"M{f(x - h)} {f(y_top)}A{f(h)} {f(h)} 0 0 1 {f(x + h)} {f(y_top)}"
            f"V{f(y_bot)}A{f(h)} {f(h)} 0 0 1 {f(x - h)} {f(y_bot)}Z")


def ring(cx, cy, r, w):
    R, ri = r + w / 2, r - w / 2
    outer = (f"M{f(cx - R)} {f(cy)}A{f(R)} {f(R)} 0 1 1 {f(cx + R)} {f(cy)}"
             f"A{f(R)} {f(R)} 0 1 1 {f(cx - R)} {f(cy)}Z")
    inner = (f"M{f(cx - ri)} {f(cy)}A{f(ri)} {f(ri)} 0 1 0 {f(cx + ri)} {f(cy)}"
             f"A{f(ri)} {f(ri)} 0 1 0 {f(cx - ri)} {f(cy)}Z")
    return outer + inner


def square(x, y, s):
    return f"M{f(x)} {f(y)}H{f(x + s)}V{f(y + s)}H{f(x)}Z"


# ---------------------------------------------------------------- symbol
def symbol_paths(w=28):
    body = stem(70, 50, 202, w) + ring(120, 152, 50, w)
    return body, square(168, 36, 32)


# ---------------------------------------------------------------- wordmark
def wordmark_paths(w=15):
    h = w / 2
    b = stem(6, 90, 180, w) + ring(36, 150, 30, w)
    # u: left stem + bowl (one outline), right stem
    u = (f"M{f(96 - h)} 120A{f(h)} {f(h)} 0 0 1 {f(96 + h)} 120V150"
         f"A{f(30 - h)} {f(30 - h)} 0 0 0 {f(156 - h)} 150H{f(156 + h)}"
         f"A{f(30 + h)} {f(30 + h)} 0 0 1 {f(96 - h)} 150Z") + stem(156, 120, 180, w)
    # j: stem with hook to the left, round end
    j = (f"M{f(192 - h)} 120A{f(h)} {f(h)} 0 0 1 {f(192 + h)} 120V192"
         f"A{f(12 + h)} {f(12 + h)} 0 0 1 {f(168 - h)} 192"
         f"A{f(h)} {f(h)} 0 0 1 {f(168 + h)} 192"
         f"A{f(12 - h)} {f(12 - h)} 0 0 0 {f(192 - h)} 192Z")
    # h: stem + shoulder with right leg
    hh = stem(228, 90, 180, w) + (
        f"M{f(228 - h)} 150A{f(30 + h)} {f(30 + h)} 0 0 1 {f(288 + h)} 150V180"
        f"A{f(h)} {f(h)} 0 0 1 {f(288 - h)} 180V150"
        f"A{f(30 - h)} {f(30 - h)} 0 0 0 {f(228 + h)} 150Z")
    a = ring(342, 150, 30, w) + stem(372, 120, 180, w)
    return b + u + j + hh + a, square(183, 84, 18)


def write(name, view_box, groups):
    (OUT / name).write_text(svg(view_box, groups), encoding="utf-8")


def main():
    OUT.mkdir(exist_ok=True)
    s_body, s_dot = symbol_paths()
    w_body, w_dot = wordmark_paths()

    # Wordmark content spans x -1.5..379.5, y 82.5..211.5 (descender of j).
    wm_vb = "-14 70 406 154"
    # Horizontal lockup: wordmark scaled 1.3 so its baseline (187.5) sits on the
    # symbol's baseline (216) and its ascenders reach ~0.75 of the symbol height;
    # gap between symbol (right edge 200) and wordmark = 72.
    def lockup_h(ink, accent):
        shift = "translate(274 -27.75) scale(1.3)"
        return [(ink, s_body), (accent, s_dot),
                (ink, _transform(w_body, shift)), (accent, _transform(w_dot, shift))]

    # Stacked lockup: both centred on x = 200; wordmark 48 below the symbol.
    def lockup_v(ink, accent):
        s_shift, w_shift = "translate(72 0)", "translate(11 181.5)"
        return [(ink, _transform(s_body, s_shift)), (accent, _transform(s_dot, s_shift)),
                (ink, _transform(w_body, w_shift)), (accent, _transform(w_dot, w_shift))]

    for suffix, ink, accent in (("", INK, ACCENT), ("-dark", INK_DARK, ACCENT_DARK),
                                ("-black", "#000000", "#000000"), ("-white", "#FFFFFF", "#FFFFFF")):
        write(f"bujha-symbol{suffix}.svg", "0 0 256 256", [(ink, s_body), (accent, s_dot)])
        write(f"bujha-wordmark{suffix}.svg", wm_vb, [(ink, w_body), (accent, w_dot)])
        write(f"bujha-lockup-horizontal{suffix}.svg", "36 16 764 252", lockup_h(ink, accent))
        write(f"bujha-lockup-stacked{suffix}.svg", "0 16 400 394", lockup_v(ink, accent))
    print("wrote", len(list(OUT.glob("*.svg"))), "files to", OUT)


def _transform(d, transform):
    """Mark a path to be emitted with a transform attribute."""
    return f"__G__{transform}__D__{d}"


def svg(view_box, groups, title="Bujha AI"):
    parts = []
    for fill, d in groups:
        if d.startswith("__G__"):
            transform, d = d[5:].split("__D__", 1)
            parts.append(f'<path fill="{fill}" transform="{transform}" d="{d}"/>')
        else:
            parts.append(f'<path fill="{fill}" d="{d}"/>')
    return (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="{view_box}">'
            f"<title>{title}</title>{''.join(parts)}</svg>\n")


if __name__ == "__main__":
    main()
