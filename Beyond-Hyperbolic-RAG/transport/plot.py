"""Paper figures from released numeric tables."""

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from transport.data import OUT

blue, teal, red, gray = "#183D61", "#007C79", "#C85626", "#727986"
plt.rcParams.update(
    {
        "font.size": 10,
        "text.color": blue,
        "axes.labelcolor": blue,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.edgecolor": "#abb6c0",
        "xtick.color": blue,
        "ytick.color": blue,
        "pdf.fonttype": 42,
        "legend.frameon": False,
    }
)


def save(fig, name):
    for ext in ["pdf", "png"]:
        fig.savefig(
            OUT.parent / "figures" / (name + "." + ext), bbox_inches="tight", dpi=190
        )
    plt.close(fig)


def main():
    f, ax = plt.subplots(1, 2, figsize=(10.4, 3.4), layout="constrained")
    data = pd.read_csv(OUT / "replicate.csv").query("adjustment=='direct'")
    tab = data.groupby(["context", "source", "method"]).cos.mean()
    a = ax[0]
    a.set_title(
        "A    Can two halves agree spuriously?", loc="left", weight="bold", fontsize=11
    )
    for i, (src, model, label, col) in enumerate(
        [
            ("additive", "thin", "Additive only, shared fit", gray),
            ("titles", "thin", "Real titles, shared fit", red),
            ("titles", "refit", "Real titles, separate fits", teal),
        ]
    ):
        a.bar(
            np.arange(2) + (i - 1) * 0.23,
            [tab.loc[k, src, model] for k in "CD"],
            width=0.21,
            color=col,
            label=label,
        )
    a.axhline(0, color=blue, lw=0.75)
    a.set(
        xticks=[0, 1],
        xticklabels=["Disease contexts", "Chemical contexts"],
        ylim=(-0.09, 1.11),
        ylabel="Mean cosine of triangle coefficients",
    )
    a.legend(fontsize=8.5, loc="upper center", bbox_to_anchor=(0.5, -0.12), ncol=2)
    b = ax[1]
    b.set_title(
        "B    What survives adjustment?", loc="left", weight="bold", fontsize=11
    )
    tab = pd.read_csv(OUT / "null.csv").query("pc==1 and method=='haar'")
    for i, (k, col, label) in enumerate(
        [("C", blue, "Disease contexts"), ("D", teal, "Chemical contexts")]
    ):
        sub = tab[tab.context == k]
        ticks = np.arange(3) + 0.15 * (2 * i - 1)
        b.vlines(
            ticks,
            sub.q025 / sub.predicted,
            sub.q975 / sub.predicted,
            color=col,
            lw=6,
            alpha=0.26,
        )
        b.scatter(ticks, sub.obs / sub.predicted, label=label, color=col, s=48)
    b.axhline(1, color=gray, lw=0.8, ls="--")
    b.set(
        xticks=[0, 1, 2],
        xticklabels=["Intercept", "+ Roots & PCs", "+ Descriptors"],
        xlim=(-0.5, 2.5),
        ylim=(0, 11.3),
        ylabel="Observed energy / rotation expectation",
    )
    b.legend(fontsize=8.5, loc="upper center", bbox_to_anchor=(0.5, -0.12), ncol=2)
    save(f, "replication")
    f, ax = plt.subplots(1, 2, figsize=(10.4, 3.1), layout="constrained")
    tab = pd.read_csv(OUT / "calibration.csv")
    for a, field, name in zip(
        ax,
        ["one_column", "turning"],
        ["A    Moving planes, zero loop coefficient", "B    Nonzero loop coefficient"],
    ):
        t = tab[tab.field == field]
        a.set_title(name, loc="left", weight="bold", fontsize=11)
        a.plot(t.amplitude, t.naive, "o-", color=red, label="Naive square")
        a.plot(t.amplitude, t.target, "-", color=blue, lw=2.4, label="Known energy")
        a.errorbar(
            t.amplitude,
            t.corrected,
            yerr=2 * t.se,
            fmt="o",
            mfc="white",
            mec=teal,
            mew=1.8,
            ms=7,
            color=teal,
            capsize=3,
            label="Corrected mean",
        )
        a.set(
            xlabel="Signal amplitude",
            ylabel="Mean squared coefficient",
            xticks=t.amplitude,
        )
        a.legend(fontsize=9, loc="upper left")
    save(f, "calibration")


if __name__ == "__main__":
    main()
