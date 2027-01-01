"""Regenerate the figures from machine-readable results."""

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

navy, orange, green = "#1E3F61", "#C0542F", "#007875"
plt.rcParams.update(
    {
        "axes.spines.right": False,
        "axes.spines.top": False,
        "axes.labelcolor": navy,
        "axes.titlecolor": navy,
        "axes.titleweight": "bold",
        "font.size": 10,
        "axes.grid": True,
        "grid.alpha": 0.17,
        "axes.axisbelow": True,
        "pdf.fonttype": 42,
        "lines.linewidth": 2,
    }
)


def finish(fig, key):
    fig.tight_layout(w_pad=2)
    fig.savefig("figures/" + key + ".pdf", metadata={"CreationDate": None})
    fig.savefig("figures/" + key + ".png", dpi=160)
    plt.close(fig)


def geometry():
    fig, (a, b) = plt.subplots(1, 2, figsize=(9, 3.35))
    q = np.linspace(0, 2, 201)
    k = (3 * (5 / 4) ** (q + 1) * 0.75 - (5 / 3) ** (q + 1) * 4 / 3) / (
        3 * (5 / 4) ** (q + 2) + (5 / 3) ** (q + 2)
    )
    a.plot(q, k, color=navy)
    a.scatter([0, 1], k[[0, 100]], color=orange, zorder=4)
    a.axhline(0, color="gray", lw=1)
    a.set(
        title="A   Four tokens on one geodesic",
        xlabel="Weight exponent p",
        ylabel="Signed Klein coordinate",
    )
    a.annotate("Ein", (0, k[0]), (10, -4), textcoords="offset points")
    a.annotate("OEM", (1, k[100]), (-40, -10), textcoords="offset points")
    theta = np.linspace(0, np.pi, 181)
    c = np.sinh(1) * np.cos(theta / 2)
    for beta, label, col in [(0, "Centroid", navy), (8, "Anchor", green)]:
        r = np.arctanh((c + beta * c * np.sinh(1)) / (np.cosh(1) * (1 + beta * c)))
        b.plot(np.degrees(theta), r, label=label, color=col)
    b.set(
        title="B   Two tokens at radius one",
        xlabel="Angle between directions (degrees)",
        ylabel="Pooled radius",
        xticks=[0, 45, 90, 135, 180],
    )
    b.legend(frameon=False)
    finish(fig, "geometry")


def benchmark():
    s = pd.read_csv("results/summary.csv")
    pairs = pd.read_csv("results/paired.csv")
    fig, axes = plt.subplots(2, 2, figsize=(9.5, 6.6))
    for i, name in enumerate(["scifact", "nfcorpus"]):
        ax = axes[0, i]
        for method, col, ls in [
            ("Cos", navy, "-"),
            ("OEM", "#947431", "--"),
            ("Routed", orange, "-"),
            ("Shell", green, "--"),
        ]:
            z = s[(s.dataset == name) & (s.scale == 1) & (s.model == method)]
            ax.plot(z.dim, z.ndcg10, "o", ls=ls, label=method, color=col, markersize=4)
        ax.set(
            title=["SciFact", "NFCorpus"][i],
            xlabel="Total coordinates",
            ylabel="nDCG@10",
            xticks=[64, 128, 384],
        )
        ax.legend(ncol=2, fontsize=8, frameon=False)
        ax = axes[1, i]
        z = pairs[
            (pairs.dataset == name) & (pairs.dim == 384) & (pairs.a == "Routed")
        ].set_index("b")
        z = z.loc[
            [
                "Cos",
                "Shell",
                "AngleMatch",
                "FlatMatch",
                "SingleMatch",
                "Twin",
                "Routed0",
            ]
        ]
        ax.axvline(0, c=navy, lw=1)
        for j, row in enumerate(z.itertuples()):
            ax.plot([row.low, row.high], [j, j], c=orange)
            ax.scatter(row.delta, j, c=orange, s=22)
        ax.set_yticks(range(len(z)), z.index)
        ax.invert_yaxis()
        ax.set_xlabel("Routed minus comparator at 384 dimensions")
    finish(fig, "retrieval")


if __name__ == "__main__":
    geometry()
    benchmark()
