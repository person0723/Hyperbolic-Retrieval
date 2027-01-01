"""Build the two figures for the follow-up report."""

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
from matplotlib import pyplot as plt
from experiments.axis_data import OUT
from experiments.plot import navy, green, orange, finish


def plot():
    fig, (a, b) = plt.subplots(1, 2, figsize=(10, 3.55))
    probe = pd.read_csv(OUT / "probe.csv")
    tr = pd.read_csv(OUT / "transfer.csv")
    tr = tr[tr.source == "docs"].copy()
    tr["mode"] = tr.universe
    tr["joint"] *= tr.n
    tr = tr.groupby(["mode", "task"])[["joint", "n"]].sum().reset_index()
    tr["joint"] /= tr.n
    z = pd.concat([probe, tr]).pivot_table(index="mode", columns="task", values="joint")
    y = np.arange(7)
    z = z.loc[["random", "permuted", "all", "union", "shuffle", "tree", "flat"]]
    for tag, color, label in [
        ("unseen", navy, "Unseen pair"),
        ("prefix", orange, "Shared ancestry"),
    ]:
        a.scatter(z[tag], y, c=color, s=38, label=label)
    a.axvline(0.5, lw=1, color="gray", ls="--")
    a.set_yticks(
        y,
        [
            "Random blocks",
            "Permuted labels",
            "Names, all",
            "Names, C + D",
            "Shuffled paths",
            "True paths",
            "Flat labels",
        ],
    )
    a.set(
        xlim=(0.45, 0.84),
        xlabel="Within-anchor comparison score",
        title="A   Distinguishing the two roles",
    )
    a.legend(loc="lower right", fontsize=8, frameon=False)
    r = pd.read_csv(OUT / "ir_paired.csv")
    sub = r[(r.model == "variable64") & (r.control == "tree")].copy()
    sub = sub[sub.other.isin(["angle64", "flat64", "single64"])]
    for j, (ds, c, lab) in enumerate(
        [("nfcorpus", green, "NFCorpus"), ("scifact", navy, "SciFact")]
    ):
        t = (
            sub[sub.dataset == ds]
            .set_index("other")
            .loc[["angle64", "flat64", "single64"]]
        )
        b.errorbar(
            t.delta,
            np.arange(3) + 0.16 * (j - 0.5),
            xerr=[t.delta - t.lo, t.hi - t.delta],
            fmt="o",
            color=c,
            capsize=3,
            label=lab,
        )
    b.axvline(0, color="gray", lw=1)
    b.set_yticks([0, 1, 2], ["Cosine", "Euclidean", "Single H"])
    b.set(
        xlim=(-0.036, 0.031),
        ylim=(-0.55, 2.45),
        xlabel="Product minus control, nDCG@10",
        title="B   Same 64 coordinates",
    )
    b.legend(loc="lower right", frameon=False, fontsize=8)
    finish(fig, "roles")

    fig, (a, b) = plt.subplots(1, 2, figsize=(9, 3.35))
    for x, y, lab in [
        (0, 1, "(C₁, D₁)"),
        (1.6, 1, "(C₁, D₂)"),
        (0, 0, "(C₂, D₁)"),
        (1.6, 0, "(C₂, D₂)"),
    ]:
        a.scatter(x, y, color=navy, s=45, zorder=5)
        a.text(x, y + 0.11 * (2 * y - 1), lab, ha="center", va="bottom" if y else "top")
    for y in [0, 1]:
        a.plot([0, 1.6], [y, y], color=green)
        a.plot([1.6 * y] * 2, [0, 1], color=orange)
        a.plot([0, 1.6], [y, 1 - y], color=navy, ls="--", lw=1)
    a.text(0.8, 1.08, "Change chemical", color=green, ha="center")
    a.text(
        -0.08, 0.5, "Change disease", color=orange, ha="right", va="center", rotation=90
    )
    a.set(xlim=(-0.42, 2.02), ylim=(-0.38, 1.38), title="A   Ideal product rectangle")
    a.axis("off")
    n = pd.read_csv(OUT / "noise.csv").iloc[:4]
    y = np.arange(len(n))
    b.bar(y - 0.18, n.raw, width=0.36, label="Cell means", color=navy)
    b.bar(y + 0.18, n.corrected, width=0.36, label="Noise corrected", color=green)
    b.set_xticks(y, [f"{k}+\n({count:,})" for k, count in zip(n.min_docs, n.n)])
    b.set(
        title="B   Interaction energy",
        ylabel="Ratio of mean energies",
        xlabel="Titles per cell (number of rectangles)",
        ylim=(0, 0.336),
    )
    b.axhline(1 / 3, c="gray", ls="--", lw=1)
    b.legend(ncol=2, loc="upper center", frameon=False, fontsize=8)
    finish(fig, "crossed")


if __name__ == "__main__":
    plot()
