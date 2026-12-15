"""Draw docs/progress.svg: strict success of each step on eval_v1 and the gap to the teacher.

Values are the README table (reports/stage1_report.md, sections 3.1 and 8a to 8l).
Run: python scripts/make_progress_figure.py
"""
from pathlib import Path

ROWS = [  # label, strict success in %, kind
    ("Qwen3-4B, no thinking †", 0.5, "smoke"),
    ("Qwen3-4B, thinking", 21.6, "ours"),
    ("SFT v1: teacher tool calls only", 42.0, "ours"),
    ("SFT v4: + written filter-and-rank working", 81.2, "ours"),
    ("SFT v6: + check and fix of the ranking", 89.4, "ours"),
    ("v6 + 3x tasks, self-distilled", 94.2, "ours"),
    ("v6 + 3x tasks, teacher rollouts (control)", 97.6, "ours"),
    ("control + plan before the first tool call (published)", 96.8, "ours"),
    ("control + paraphrased training instructions", 96.8, "ours"),
    ("Codex gpt-6-astra (teacher)", 99.8, "ref"),
]
REF = 99.8
SURFACE, TEXT, TEXT2, GRID = "#ffffff", "#191919", "#666666", "#e6e6e6"
FILL = {"ours": "#257de0", "smoke": "#257de0", "ref": "#9c9c9c"}
REF_SMOKE = 99.5  # the teacher on the smoke set, for the row measured there
W, X0, X1, TOP, ROW, BAR = 900, 330, 690, 92, 34, 18
FONT = "font-family=\"-apple-system, 'Segoe UI', Helvetica, Arial, sans-serif\""


def x(v):
    return X0 + (X1 - X0) * v / 100


def bar(y, v, fill):
    w, r = x(v) - X0, 4
    if w < 2 * r:
        return f'<rect x="{X0}" y="{y}" width="{max(w, 1.5):.1f}" height="{BAR}" fill="{fill}"/>'
    return (f'<path d="M{X0},{y} h{w - r:.1f} a{r},{r} 0 0 1 {r},{r} v{BAR - 2 * r} '
            f'a{r},{r} 0 0 1 -{r},{r} h-{w - r:.1f} z" fill="{fill}"/>')


def main():
    bottom = TOP + ROW * len(ROWS)
    H = bottom + 78
    o = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}" height="{H}" {FONT} '
         f'role="img" aria-label="Strict success on eval_v1 for each step, from 21.6% for Qwen3-4B with '
         f'thinking to 96.8% for the published adapter; the teacher reaches 99.8%">',
         f'<rect width="{W}" height="{H}" fill="{SURFACE}"/>',
         f'<text x="20" y="30" font-size="17" font-weight="600" fill="{TEXT}">From 21.6% to 96.8%: strict '
         f'success after each step</text>',
         f'<text x="20" y="52" font-size="13" fill="{TEXT2}">500 held-out MPF tasks (eval_v1), greedy '
         f'decoding. Dashed line: the teacher, Codex gpt-6-astra.</text>',
         f'<text x="{W - 20}" y="{TOP - 12}" font-size="12" fill="{TEXT2}" text-anchor="end">Gap to teacher '
         f'(points)</text>']
    for t in (0, 25, 50, 75, 100):
        o.append(f'<line x1="{x(t):.1f}" x2="{x(t):.1f}" y1="{TOP - 4}" y2="{bottom}" stroke="{GRID}"/>')
        o.append(f'<text x="{x(t):.1f}" y="{bottom + 18}" font-size="12" fill="{TEXT2}" '
                 f'text-anchor="middle">{t}%</text>')
    for i, (label, v, kind) in enumerate(ROWS):
        y = TOP + ROW * i + (ROW - BAR) / 2
        mid = y + BAR / 2 + 4.5
        o.append(f'<text x="{X0 - 12}" y="{mid:.1f}" font-size="13" fill="{TEXT}" text-anchor="end">{label}</text>')
        o.append(bar(y, v, FILL[kind]))
        o.append(f'<rect x="{x(v) + 4:.1f}" y="{y}" width="46" height="{BAR}" fill="{SURFACE}"/>')
        o.append(f'<text x="{x(v) + 8:.1f}" y="{mid:.1f}" font-size="13" font-weight="600" fill="{TEXT}">{v:.1f}%</text>')
        gap = {"ref": "teacher", "smoke": f"-{REF_SMOKE - v:.1f} †"}.get(kind, f"-{REF - v:.1f}")
        o.append(f'<text x="{W - 20}" y="{mid:.1f}" font-size="13" fill="{TEXT2}" text-anchor="end">{gap}</text>')
    o.insert(-4 * len(ROWS), "")  # keeps the reference line under the value labels
    ref = (f'<line x1="{x(REF):.1f}" x2="{x(REF):.1f}" y1="{TOP - 4}" y2="{bottom}" stroke="{TEXT2}" '
           f'stroke-width="1.5" stroke-dasharray="6 4"/>')
    o[o.index("")] = ref
    o.append(f'<text x="20" y="{bottom + 44}" font-size="12" fill="{TEXT2}">† Measured on the 200-task '
             f'smoke set (teacher there: 99.5%); not run on eval_v1. One training seed per row.</text>')
    o.append(f'<text x="20" y="{bottom + 62}" font-size="12" fill="{TEXT2}">The last two blue rows are two '
             f'separate changes to the control, not consecutive steps.</text>')
    o.append("</svg>")
    out = Path(__file__).resolve().parents[1] / "docs" / "progress.svg"
    out.write_text("\n".join(o) + "\n")
    print(out)


if __name__ == "__main__":
    main()
