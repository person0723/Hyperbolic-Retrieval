"""Rebuild figures from published tables only."""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import numpy as np
from edits.encode import HERE, OUT

blue = "#193D60"
teal = "#007D78"
red = "#BD4F24"
gray = "#73869A"
plt.rcParams.update(
    {
        "axes.spines.right": False,
        "axes.spines.top": False,
        "text.color": blue,
        "axes.edgecolor": "#A0B1C1",
        "axes.labelcolor": blue,
        "ytick.color": blue,
        "xtick.color": blue,
        "pdf.fonttype": 42,
        "legend.frameon": False,
        "font.size": 10,
    }
)


def save(fig, stem):
    for ext in ("pdf", "png"):
        fig.savefig(HERE / "figures" / (stem + "." + ext), dpi=190, bbox_inches="tight")
    plt.close(fig)


def main():
    f, (a, b) = plt.subplots(1, 2, figsize=(10.6, 3.55), layout="constrained")
    a.set_title(
        "A    Complete relabeling in 384 dimensions",
        loc="left",
        weight="bold",
        fontsize=11,
    )
    s = pd.read_csv(OUT / "sweep.csv").groupby("n").mean()
    a.axvspan(19.5, 24.4, color="#EEF4F8")
    for key, label, col, mark in [
        ("near", "Nearest exact grid", red, "o"),
        ("oracle", "Fitted maps", teal, "s"),
        ("floor", "Relaxed bound", blue, "^"),
    ]:
        a.plot(
            s.index, s[key] * 100, label=label, color=col, marker=mark, ms=4.5, lw=1.8
        )
    a.set(
        xlabel="Number of terms in each slot",
        ylabel="Relative squared error (%)",
        xticks=s.index,
        xlim=(14.7, 24.4),
        ylim=(-0.18, 5.2),
    )
    a.legend(loc="upper left", fontsize=9)
    b.set_title(
        "B    Interactions across encoder layers",
        loc="left",
        weight="bold",
        fontsize=11,
    )
    t = pd.read_csv(OUT / "layers.csv")
    for domain, col in [("medical", red), ("sport", teal)]:
        for norm, ls in [("unit", "-"), ("raw", "--")]:
            y = (
                t[(t.domain == domain) & (t.norm == norm)]
                .groupby("layer")
                .interaction.mean()
            )
            b.plot(
                y.index,
                y * 100,
                ls=ls,
                color=col,
                lw=2,
                marker="o" if norm == "unit" else None,
                ms=4,
                label=domain.title() + ", " + norm,
            )
    b.set(
        xticks=[0, 1, 3, 6],
        xlabel="Encoder layer (0 is the input)",
        ylabel="Within-wording interaction (%)",
        ylim=(-0.18, 5.2),
    )
    b.legend(fontsize=8.5, loc="upper left")
    save(f, "capacity")
    f, (a, b) = plt.subplots(1, 2, figsize=(10.6, 3.6), layout="constrained")
    a.set_title(
        "A    Error on unseen wording and pairs", loc="left", weight="bold", fontsize=11
    )
    t = (
        pd.concat([pd.read_csv(OUT / k) for k in ["targets.csv.gz", "shear.csv.gz"]])
        .groupby(["domain", "method"])
        .error2.mean()
        .unstack()
    )
    names = ["translation", "swap", "write", "flat_shear", "free_shear"]
    labels = ["Translation", "Joint swap", "Overwrite", "Flat shear", "Free shear"]
    pos = np.arange(len(names))
    for i, (d, c) in enumerate([("medical", red), ("sport", teal)]):
        a.barh(pos + 0.34 * (i - 0.5), t.loc[d, names], 0.32, color=c, label=d.title())
    a.set(
        yticks=pos, yticklabels=labels, xlabel="Squared endpoint error", xlim=(0, 0.135)
    )
    a.invert_yaxis()
    a.legend(loc="upper center", bbox_to_anchor=(0.5, -0.18), ncol=2)
    b.set_title(
        "B    Retrieval of co-indexed titles", loc="left", weight="bold", fontsize=11
    )
    w = pd.read_csv(OUT / "wording.csv").set_index("method")
    show = ["bare", "ensemble", "shear_avg", "literal_avg"]
    for i, k in enumerate(show):
        r = w.loc[k]
        b.hlines(i, r.cross_lo, r.cross_hi, color="#A0B1C1", lw=5)
        b.hlines(i, r.pair_lo, r.pair_hi, color=blue, lw=2)
        b.scatter(r.advantage, i, s=38, color=red, zorder=4)
    b.axvline(0, ls="--", lw=1, color=gray)
    b.set(
        yticks=np.arange(4),
        yticklabels=["Bare terms", "Six prompts", "Flat shear", "Literal"],
        ylim=(3.6, -0.6),
        xlabel="Prototype minus control, nDCG@10",
    )
    b.text(
        0.5,
        -0.31,
        "Wide bars resample both slots, thin bars resample pairs.",
        ha="center",
        transform=b.transAxes,
        fontsize=8.5,
    )
    save(f, "retrieval")


if __name__ == "__main__":
    main()
