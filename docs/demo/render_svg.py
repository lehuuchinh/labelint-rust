"""Turn colored labelint output into an animated terminal SVG (docs/demo.svg).

Usage: python render_svg.py OUTPUT.ansi "COMMAND" OUT.svg [--static]

OUTPUT.ansi is captured with `labelint ... --color always > OUTPUT.ansi`.
The SVG uses CSS animations only (no script), so GitHub renders it in READMEs.
"""
import re
import sys
from xml.sax.saxutils import escape

FONT = 14
CW = FONT * 0.6          # monospace cell width
LH = 20                  # line height
PAD = 20
BAR = 34                 # title bar height
COLS = 100               # wrap long lines at this width, like a terminal

BG, FG = "#0d1117", "#c9d1d9"
COLORS = {31: "#ff7b72", 32: "#3fb950", 33: "#e3b341", 34: "#79c0ff", 36: "#56d4dd"}

TYPE_START, TYPE_STEP = 0.6, 0.055   # seconds
RUN_PAUSE, LINE_STEP = 0.7, 0.07
HOLD = 7.0


def parse_ansi(text):
    """Return lines of (text, color, bold) segments."""
    lines = []
    for raw in text.rstrip("\n").split("\n"):
        segs, color, bold, pos = [], None, False, 0
        for m in re.finditer(r"\x1b\[([0-9;]*)m", raw):
            if m.start() > pos:
                segs.append((raw[pos:m.start()], color, bold))
            for code in (int(c) if c else 0 for c in m.group(1).split(";")):
                if code == 0:
                    color, bold = None, False
                elif code == 1:
                    bold = True
                elif code in COLORS:
                    color = COLORS[code]
            pos = m.end()
        if pos < len(raw):
            segs.append((raw[pos:], color, bold))
        lines.extend(wrap(segs))
    return lines


def wrap(segs):
    """Word-wrap one line of segments at COLS columns, indenting continuations."""
    words = []  # (text, color, bold), split so spaces stay attached to words
    for text, color, bold in segs:
        for piece in re.findall(r"\S+\s*|\s+", text):
            words.append((piece, color, bold))
    out, cur, width = [], [], 0
    indent = "    "
    for piece, color, bold in words:
        if width + len(piece.rstrip()) > COLS and cur:
            out.append(cur)
            cur, width = [(indent, None, False)], len(indent)
        cur.append((piece, color, bold))
        width += len(piece)
    out.append(cur)
    return out


def text_el(x, y, s, color, bold, extra=""):
    """One <text> per word, each pinned to its terminal column.

    Pinning every word (instead of relying on whitespace handling and the
    font's real advance width) keeps the grid identical in every renderer.
    """
    weight = ' font-weight="700"' if bold else ""
    out = []
    for m in re.finditer(r"\S+", s):
        word = m.group(0)
        out.append(f'<text x="{x + m.start() * CW:.1f}" y="{y}" fill="{color or FG}"{weight} '
                   f'textLength="{len(word) * CW:.1f}" lengthAdjust="spacingAndGlyphs"{extra}>'
                   f"{escape(word)}</text>")
    return "".join(out)


def main(ansi_path, command, out_path, static=False):
    lines = parse_ansi(open(ansi_path, encoding="utf-8").read())
    n_out = len(lines)
    width = int(PAD * 2 + COLS * CW)
    height = int(BAR + PAD * 2 + LH * (n_out + 3))

    type_end = TYPE_START + TYPE_STEP * len(command)
    out_start = type_end + RUN_PAUSE
    out_end = out_start + LINE_STEP * n_out
    total = out_end + HOLD
    pct = lambda t: f"{100 * t / total:.3f}%"

    css, body = [], []
    y0 = BAR + PAD + FONT

    # prompt + typed command
    prompt_x = PAD
    cmd_x = PAD + 2 * CW
    body.append(text_el(prompt_x, y0, "$", COLORS[32], True))
    body.append(text_el(cmd_x, y0, command, FG, True))
    cmd_w = len(command) * CW
    css.append(
        f"@keyframes type{{0%,{pct(TYPE_START)}{{transform:translateX(0);"
        f"animation-timing-function:steps({len(command)},end)}}"
        f"{pct(type_end)},100%{{transform:translateX({cmd_w:.1f}px)}}}}"
        f".cover{{animation:type {total:.2f}s infinite}}"
    )
    body.append(f'<rect class="cover" x="{cmd_x:.1f}" y="{y0 - FONT}" '
                f'width="{cmd_w + CW:.1f}" height="{LH}" fill="{BG}"/>')
    css.append(
        f"@keyframes cur1{{0%,{pct(out_start)}{{opacity:1}}"
        f"{pct(out_start + 0.01)},100%{{opacity:0}}}}"
        f".cur1{{animation:type {total:.2f}s infinite,cur1 {total:.2f}s infinite}}"
    )
    # first cursor rides on the cover's left edge
    body.append(f'<rect class="cur1" x="{cmd_x:.1f}" y="{y0 - FONT + 2}" '
                f'width="{CW:.1f}" height="{FONT + 3}" fill="{FG}" opacity="0.8"/>')

    # output lines
    for i, segs in enumerate(lines):
        t = out_start + LINE_STEP * i
        css.append(f"@keyframes l{i}{{0%,{pct(t)}{{opacity:0}}"
                   f"{pct(t + 0.01)},100%{{opacity:1}}}}"
                   f".l{i}{{opacity:0;animation:l{i} {total:.2f}s infinite}}")
        y = y0 + LH * (i + 1)
        col, parts = 0, []
        for s, color, bold in segs:
            parts.append(text_el(PAD + col * CW, y, s, color, bold))
            col += len(s)
        body.append(f'<g class="l{i}">{"".join(parts)}</g>')

    # final prompt with a blinking cursor
    yp = y0 + LH * (n_out + 2)
    css.append(f"@keyframes fin{{0%,{pct(out_end)}{{opacity:0}}"
               f"{pct(out_end + 0.01)},100%{{opacity:1}}}}"
               f".fin{{opacity:0;animation:fin {total:.2f}s infinite}}"
               f"@keyframes blink{{0%,50%{{opacity:.8}}50.01%,100%{{opacity:0}}}}"
               f".blink{{animation:blink 1s step-end infinite}}")
    body.append(f'<g class="fin">{text_el(prompt_x, yp, "$", COLORS[32], True)}'
                f'<rect class="blink" x="{cmd_x:.1f}" y="{yp - FONT + 2}" '
                f'width="{CW:.1f}" height="{FONT + 3}" fill="{FG}"/></g>')

    plain = "$ " + command + "\n" + "\n".join("".join(s for s, _, _ in segs) for segs in lines)
    svg = f"""<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}" role="img" aria-labelledby="t d">
<title id="t">labelint demo</title>
<desc id="d">{escape(plain)}</desc>
<style>
text{{font-family:ui-monospace,SFMono-Regular,"SF Mono",Menlo,Consolas,"Liberation Mono","DejaVu Sans Mono",monospace;font-size:{FONT}px;white-space:pre}}
{"".join(css)}
@media (prefers-reduced-motion:reduce){{*{{animation:none!important}}g{{opacity:1!important}}.cover,.cur1{{display:none}}}}
</style>
<rect width="{width}" height="{height}" rx="10" fill="{BG}" stroke="#30363d"/>
<path d="M0 10a10 10 0 0 1 10-10h{width - 20}a10 10 0 0 1 10 10v{BAR - 10}h-{width}z" fill="#161b22"/>
<circle cx="20" cy="{BAR / 2}" r="6" fill="#ff5f56"/><circle cx="40" cy="{BAR / 2}" r="6" fill="#ffbd2e"/><circle cx="60" cy="{BAR / 2}" r="6" fill="#27c93f"/>
<text x="{width / 2}" y="{BAR / 2 + 4.5}" fill="#8b949e" text-anchor="middle" style="font-size:13px">labelint</text>
{chr(10).join(b for b in body if b)}
</svg>
"""
    if static:
        # last frame, no CSS animation: for previews and for checking the layout
        style = "<style>text{font-family:monospace;font-size:%dpx}</style>" % FONT
        svg = re.sub(r"<style>.*?</style>", style, svg, flags=re.S)
        svg = re.sub(r'<rect class="(cover|cur1)"[^>]*/>', "", svg)
        svg = svg.replace('<rect class="blink"', '<rect opacity="0.8"')
    with open(out_path, "w", encoding="utf-8", newline="\n") as f:
        f.write(svg)
    print(f"{out_path}: {width}x{height}, {n_out} lines, {total:.1f}s loop")


if __name__ == "__main__":
    main(*sys.argv[1:4], static="--static" in sys.argv[4:])
