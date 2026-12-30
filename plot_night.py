"""Plot the first held-out night in file order from locally generated scores."""

from pathlib import Path

import numpy as np


def draw():
    with np.load("data/oof.npz") as data:
        first = data["record"] == 0
        truth = data["y"][first]
        tree = data["probs"][first]
        idx = data["idx"][first]
    neural = np.load("data/temporal_oof.npy")[first]
    pred = (tree + neural).argmax(1)
    labels = ["W", "REM", "N1", "N2", "N3"]
    order = np.array([0, 2, 3, 4, 1])
    xstep = 1020 / (idx[-1] + 1 - idx[0])

    def x(t):
        return round(100 + (t - idx[0]) * xstep, 2)

    items = [
        '<svg xmlns="http://www.w3.org/2000/svg" width="1160" height="472" viewBox="0 0 1160 472" font-family="DejaVu Sans, sans-serif" role="img">',
        "<title>Sleep-EDF SC4001E0 reference and out-of-fold predicted stages</title>",
        '<rect width="1160" height="472" rx="16" fill="#111d32"/>',
    ]

    def text(a, b, t, size=16, c="#ccd8ee", w=400):
        items.append(
            f'<text x="{a}" y="{b}" font-size="{size}" fill="{c}" font-weight="{w}">{t}</text>'
        )

    text(
        32,
        42,
        "SLEEP-EDF    /    SC4001E0    /    FIRST HELD-OUT NIGHT",
        16,
        "#71e3d1",
        700,
    )
    text(32, 87, "Reference", 20, "#aebeff", 700)
    text(32, 264, "Ensemble", 20, "#6ae7ce", 700)
    text(
        730,
        42,
        f"{len(pred)} epochs    ·    {np.mean(pred == truth):.2%} agreement",
        18,
        "#ffffff",
    )
    for y, series, color in [(110, truth, "#aebeff"), (288, pred, "#6ae7ce")]:
        for j, name in enumerate(labels):
            v = y + j * 26
            text(34, v + 5, name, 14)
            items.append(f'<path d="M100 {v}H1120" stroke="#303d55"/>')
        for run in np.split(np.arange(len(idx)), np.flatnonzero(np.diff(idx) != 1) + 1):
            path = f"M{x(idx[run[0]])} {y + order[series[run[0]]] * 26}"
            for k in run[1:]:
                if series[k] != series[k - 1]:
                    path += f"H{x(idx[k])}V{y + order[series[k]] * 26}"
            path += f"H{x(idx[run[-1]] + 1)}"
            items.append(
                f'<path d="{path}" fill="none" stroke="{color}" stroke-width="2"/>'
            )
    for t in idx[truth != pred]:
        items.append(
            f'<rect x="{x(t)}" y="409" width="{xstep:.2f}" height="6" fill="#ffba85"/>'
        )
    text(32, 414, "Error", 14, "#ffba85")
    for h in range(1 + int((idx[-1] - idx[0]) / 120)):
        text(x(idx[0] + h * 120) - 4, 439, str(h), 14)
    text(390, 457, "Hours from the start of the retained interval", 15)
    Path("docs/night.svg").write_text("\n".join(items) + "\n</svg>\n")


if __name__ == "__main__":
    draw()
