"""Render the README benchmark figure from committed fold reports (stdlib only)."""

import json
from html import escape
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DARK = "#132843"
MID = "#465e79"


def load(file, model):
    return json.loads((ROOT / "results" / (file + ".json")).read_text())["pooled"][
        model
    ]


def draw():
    out = [
        '<svg xmlns="http://www.w3.org/2000/svg" width="1160" height="546" viewBox="0 0 1160 546" font-family="DejaVu Sans, sans-serif" role="img">',
        f"<title>{escape(TITLE)}</title>",
    ]

    def label(x, y, s, size=18, color=DARK, weight=400, anchor="start"):
        out.append(
            f'<text x="{x}" y="{y}" fill="{color}" font-weight="{weight}" text-anchor="{anchor}" font-size="{size}">{escape(str(s))}</text>'
        )

    def rect(x, y, w, h, fill, rx=0, opacity=1):
        out.append(
            f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="{rx}" fill="{fill}" opacity="{opacity}"/>'
        )

    rect(0, 0, 1160, 546, "#f6f8fc", 18)
    rect(32, 29, 6, 56, ACCENT, 3)
    label(56, 45, TITLE, 16, ACCENT, 700)
    label(55, 82, SUBTITLE, 29, DARK, 700)
    label(1120, 45, DATA, 17, MID, 500, "end")
    label(1120, 81, SPLIT, 19, DARK, 700, "end")
    rect(34, 108, 1092, 1, "#ced8e5")
    label(36, 149, METRIC.replace("_", " ").title() + "  /  %", 20, DARK, 700)
    label(738, 149, "Predictions by true class", 20, DARK, 700)
    step = 264 / len(ROWS)
    for i, (name, file, model) in enumerate(ROWS):
        y = 183 + step * (i + 0.5)
        value = load(file, model)[METRIC]
        label(36, y + 6, name, 17, DARK, 700 if i == HIGHLIGHT else 400)
        rect(298, y - 9, 275, 18, "#e0e7f0", 5)
        rect(
            298,
            y - 9,
            round(value * 275, 2),
            18,
            ACCENT if i == HIGHLIGHT else "#91a8c5",
            5,
        )
        label(
            655,
            y + 6,
            f"{value:.2%}",
            18,
            ACCENT if i == HIGHLIGHT else DARK,
            700,
            "end",
        )
    rect(695, 139, 1, 305, "#d5deeb")
    cm = load(*ROWS[HIGHLIGHT][1:])["confusion"]
    width = 300 / len(cm)
    height = 237 / len(cm)
    for i, row in enumerate(cm):
        y = 202 + i * height
        label(810, y + height / 2 + 5, LABELS[i], 15, MID, 500, "end")
        for j, count in enumerate(row):
            x = 820 + j * width
            if i == 0:
                label(x + width / 2, 189, LABELS[j], 15, MID, 500, "middle")
            frac = count / max(sum(row), 1)
            rect(
                x + 1,
                y + 1,
                width - 3,
                height - 3,
                ACCENT,
                5,
                round(0.06 + 0.94 * frac, 3),
            )
            label(
                x + width / 2,
                y + height / 2 + 5,
                f"{count:,}",
                15 if count > 999 else 16,
                "white" if frac >= 0.55 else DARK,
                700 if i == j else 400,
                "middle",
            )
    label(36, 477, NOTE, 16, MID, 400)
    label(
        36,
        510,
        "Matrix  /  "
        + ROWS[HIGHLIGHT][0]
        + "     ·     Rows are targets, columns are predictions. Cells show counts shaded by row fraction.",
        15,
        MID,
    )
    out.append("</svg>")
    (ROOT / "docs" / "benchmark.svg").write_text("\n".join(out) + "\n")


TITLE = "SLEEP-EDF    /    FIVE SLEEP STAGES"
SUBTITLE = "Temporal context helps distinguish sleep stages"
DATA = "42,307 epochs    ·    39 nights"
SPLIT = "Ten folds    /    20 people"
METRIC = "macro_f1"
ACCENT = "#006c70"
LABELS = ["W", "N1", "N2", "N3", "REM"]
ROWS = [
    ("Single epoch · trees", "benchmark", "epoch"),
    ("Context · trees", "benchmark", "context"),
    ("Context + Viterbi", "benchmark", "context_viterbi"),
    ("CNN + Transformer", "temporal", "temporal"),
    ("Equal-weight ensemble", "temporal", "ensemble"),
]
HIGHLIGHT = 4
NOTE = "Every epoch is scored once, on a held-out person. The temporal models use offline context from the same night."

if __name__ == "__main__":
    draw()
