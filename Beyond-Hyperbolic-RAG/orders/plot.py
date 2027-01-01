"""Rebuild figures from released summaries alone."""

import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from orders.grids import OUT, HERE

N = "#153c57"
T = "#00827b"
R = "#bc5329"
plt.rcParams.update(
    {
        "font.size": 9,
        "axes.spines.right": False,
        "axes.spines.top": False,
        "text.color": N,
        "axes.labelcolor": N,
        "axes.edgecolor": "#aabac5",
        "xtick.color": N,
        "ytick.color": N,
        "axes.titleweight": "bold",
        "pdf.fonttype": 42,
    }
)


def draw(axes, titles, file):
    for ax, title in zip(axes, titles):
        ax.grid(axis="y", color="#e1e9e9", lw=0.6)
        ax.set_axisbelow(True)
        ax.set_title(title, loc="left", pad=11, fontsize=10)
    for ext in ["pdf", "png"]:
        plt.savefig(
            HERE / "figures" / (file + "." + ext),
            dpi=200,
            bbox_inches="tight",
            pad_inches=0.08,
        )
    plt.close()


def main():
    t = pd.read_csv(OUT / "order_mean.csv").query("domain=='binding'")
    z = t[t["view"] == "original"]
    f, axes = plt.subplots(1, 2, figsize=(7.2, 2.75), layout="constrained")
    ax, b = axes
    for key, label, color in [
        ("retained", "All variation", N),
        ("binding", "Assignment contrast", T),
    ]:
        ax.plot(z.k, 100 * z[key], ".-", color=color, label=label, lw=2, ms=9)
    for name, label, c in [
        ("original", "Two order bits", N),
        ("assignment", "Explicit assignment bit", R),
    ]:
        y = t[t["view"] == name]
        b.plot(y.k, 100 * y.match, "o-", ms=4, color=c, label=label)
    for u in axes:
        u.set(xticks=z.k, xlabel="Maximum interaction order")
        u.legend(frameon=False, fontsize=8, loc="lower right")
    ax.set(ylabel="Retained (%)", ylim=(-6, 108))
    b.set(ylabel="Joint accuracy (%)", ylim=(43, 104))
    draw(
        axes,
        ["A   Total energy hides assignment", "B   Changing coordinates shifts order"],
        "order",
    )

    t = pd.read_csv(OUT / "cluster_ci.csv")
    f, axes = plt.subplots(1, 2, figsize=(7.2, 2.8), layout="constrained")
    ax, b = axes
    v = t[t.model == "global"].set_index("metric")
    a = np.arange(3)
    opp = [v.loc["random_orientation", "baseline"]] + [
        t[(t.model == m) & (t.metric == "random_orientation")].estimate.item()
        for m in ["global", "local"]
    ]
    extra = [v.loc["excess", "baseline"]] + [
        t[(t.model == m) & (t.metric == "excess")].estimate.item()
        for m in ["global", "local"]
    ]
    ax.bar(a, np.array(opp) * 100, color=N, width=0.57, label="Half the opposite rate")
    ax.bar(
        a,
        np.array(extra) * 100,
        bottom=np.array(opp) * 100,
        color=T,
        width=0.57,
        label="Individual excess over 50%",
    )
    ax.set(
        xticks=a,
        xticklabels=["Cosine", "Rank one", "Local"],
        ylabel="Both correct (%)",
        ylim=(0, 39),
    )
    ax.legend(frameon=False, fontsize=8, loc="upper left")
    for i, val in enumerate(np.add(opp, extra)):
        ax.text(i, val * 100 + 0.7, f"{100*val:.1f}", ha="center")
    labels = ["Both correct", "Individual", "Joint", "nDCG@10", "MRR"]
    w = (
        t[t.model == "local"]
        .set_index("metric")
        .loc[["strict_coin", "individual", "match", "ndcg10", "mrr"]]
    )
    for j, (_, row) in enumerate(w.iterrows()):
        c = T if row.lo > 0 else R if row.hi < 0 else N
        b.plot(100 * np.array([row.lo, row.hi]), [j, j], lw=2, color=c)
        b.plot(100 * row.delta, j, "o", color=c, ms=4)
    b.axvline(0, ls="--", color="#8aa1aa", lw=0.9)
    b.set(
        yticks=range(5),
        yticklabels=labels,
        xlabel="Change × 100 (95% cluster interval)",
        ylim=(4.6, -0.6),
    )
    draw(
        axes, ["A   Why strict accuracy rises", "B   Local swaps versus cosine"], "pair"
    )


if __name__ == "__main__":
    main()
