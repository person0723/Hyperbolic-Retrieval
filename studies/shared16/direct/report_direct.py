"""Descriptive domain-paired differences, after averaging seeds within domains."""

from direct import here, np
from run import csv, save
from collections import defaultdict

out = here / "results"


def read(p):
    with p.open() as fp:
        return list(csv.DictReader(fp))


def keys(row):
    return (row["encoder"], row["split"], row["mode"], row["domain"], row["seed"])


def main():
    old = {
        keys(r): r
        for r in read(here.parent / "results/pair_seeds.csv")
        if r["method"] == "angle"
    }
    oldq = {
        keys(r): r
        for r in read(here.parent / "results/dual_seeds.csv")
        if r["method"] == "aligned"
    }
    group = defaultdict(list)
    tags = ["encoder", "split", "mode", "method", "domain"]
    metrics = [
        "loss",
        "span_gap",
        "scale_gap",
        "mare",
        "p95",
        "doc_overlap",
        "overlap10",
        "recall10",
        "aligned_overlap",
        "aligned_recall",
    ]
    for r in read(out / "runs.csv"):
        group[tuple(r[k] for k in tags)].append(r)
        if r["method"] == "trained":
            for m in ("loss", "mare", "doc_overlap", "overlap10", "recall10"):
                assert abs(float(r[m]) - float(old[keys(r)][m])) < 1e-8
            for m, o in [
                ("aligned_overlap", "overlap10"),
                ("aligned_recall", "recall10"),
            ]:
                assert abs(float(r[m]) - float(oldq[keys(r)][o])) < 1e-8
    dom = []
    res = []
    pair = []

    def avg(rows, k):
        if rows[0][k] == "":
            return ""
        return float(np.mean([float(x[k]) for x in rows]))

    for key, ls in sorted(group.items()):
        assert sorted(int(r["seed"]) for r in ls) == list(
            range(1 if key[3] == "exact" else 5)
        )
        dom.append(
            dict(**dict(zip(tags, key)), **{k: avg(ls, k) for k in ["bound"] + metrics})
        )
    save(out / "domains.csv", dom)
    for a, b, c in sorted(set(key[:3] for key in group)):
        sel = dict(encoder=a, split=b, mode=c)
        g = defaultdict(dict)
        for row in dom:
            if all(row[k] == v for k, v in sel.items()):
                g[row["method"]][row["domain"]] = row
        domains = sorted(g["trained"])
        assert (
            len(domains) == (12 if a == "potion" else 5) - (b == "validation")
            and len(g) == 8
        )
        for m in g:
            ls = [g[m][d] for d in domains]
            scores = {k: avg(ls, k) for k in ["bound"] + metrics}
            for k in ["loss", "mare", "overlap10", "recall10"]:
                scores[k + "_sd"] = (
                    np.std(
                        [
                            avg([group[a, b, c, m, d][i] for d in domains], k)
                            for i in range(5)
                        ],
                        ddof=1,
                    )
                    if m != "exact"
                    else ""
                )
            res.append(dict(**sel, method=m, domains=len(ls), **scores))
        for m, base in [
            ("one", "plain"),
            ("one", "exact"),
            ("one", "trained"),
            ("short", "trained"),
            ("response", "one"),
            ("response", "trained"),
            ("twice", "one"),
        ]:
            for k in metrics:
                if g[m][domains[0]][k] == "" or g[base][domains[0]][k] == "":
                    continue
                d = np.array([g[m][x][k] - g[base][x][k] for x in domains])
                lo, hi = np.quantile(
                    np.random.default_rng(42).choice(d, (5000, len(d))).mean(1),
                    [0.025, 0.975],
                )
                pair.append(
                    dict(
                        **sel,
                        first=m,
                        second=base,
                        metric=k,
                        delta=d.mean(),
                        lo=lo,
                        hi=hi,
                        n=len(d),
                        positive=(d > 1e-12).sum(),
                        negative=(d < -1e-12).sum()
                    )
                )
    save(out / "summary.csv", res)
    save(out / "effects.csv", pair)


if __name__ == "__main__":
    main()
