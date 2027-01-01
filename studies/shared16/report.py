"""Aggregate equal-domain experiments, and cross-check earlier baselines."""

from run import np, here, csv, save, bank
from collections import defaultdict

root = here / "results"


def read(path):
    with path.open() as fp:
        return list(csv.DictReader(fp))


def avg(rows, k):
    return float(np.mean([float(r[k]) for r in rows])) if rows[0][k] != "" else ""


def main():
    base = read(bank / "results/per_domain.csv")
    ref = {
        (r["encoder"], r["mode"], r["domain"], r["method"]): r
        for r in base
        if r["k"] == "16"
    }
    rows = read(root / "seeds.csv")
    group = defaultdict(list)
    tags = ["encoder", "split", "mode", "domain", "method"]
    for row in rows:
        group[tuple(row[k] for k in tags)].append(row)
    metrics = ["overlap10", "recall10", "ndcg10", "top1"]
    domains = []
    summary = []
    effects = []
    for key, ls in group.items():
        a, b, c, d, name = key
        count = (
            10
            if name == "RAP"
            else (
                5
                if name
                in ["sketch", "random", "haar", "symmetric", "both_foot", "no_center"]
                else 1
            )
        )
        assert sorted(int(r["seed"]) for r in ls) == list(range(count))
        scores = {k: avg(ls, k) for k in metrics + ["objective", "upper"]}
        if b == "test" and name in ["AHP", "RAP", "Klein_norm"]:
            old = ref[a, c, d, name]
            for m in metrics:
                assert (
                    abs(
                        float(old[m if m != "recall10" else "rel_recall10"]) - scores[m]
                    )
                    < 1e-7
                ), (key, m, scores, old)
        domains.append(
            dict(
                **dict(zip(tags, key)),
                **{k: ls[0][k] for k in ["docs", "queries", "labeled"]},
                seeds=count,
                **scores
            )
        )
    save(root / "domains.csv", domains)
    for a, b, c in sorted(set(key[:3] for key in group)):
        lab = dict(encoder=a, split=b, mode=c)
        subset = [r for r in domains if all(r[k] == v for k, v in lab.items())]
        ds = sorted(set(r["domain"] for r in subset))
        assert len(ds) == (12 if a == "potion" else 5) - (b == "validation")
        by = defaultdict(dict)
        for r in subset:
            by[r["method"]][r["domain"]] = r
        assert len(by) == 13
        for name, dd in by.items():
            assert sorted(dd) == ds
            vals = [dd[d] for d in ds]
            count = vals[0]["seeds"]
            stats = {k: avg(vals, k) for k in metrics + ["objective", "upper"]}
            gap = 0.0
            if stats["upper"] != "":
                gap = max(
                    float(row["upper"]) - float(row["objective"])
                    for d in ds
                    for row in group[a, b, c, d, name]
                )
            for k in metrics[:2]:
                stats[k + "_sd"] = (
                    float(
                        np.std(
                            [
                                avg([group[a, b, c, d, name][i] for d in ds], k)
                                for i in range(count)
                            ],
                            ddof=1,
                        )
                    )
                    if count > 1
                    else ""
                )
            summary.append(
                dict(
                    **lab,
                    method=name,
                    domains=len(ds),
                    queries=sum(int(v["queries"]) for v in vals),
                    labeled=sum(int(v["labeled"]) for v in vals),
                    seeds=count,
                    **stats,
                    max_gap=gap if stats["upper"] != "" else ""
                )
            )
        for name in by:
            if name == "random":
                continue
            for k in metrics[:2]:
                diff = np.array([by["random"][d][k] - by[name][d][k] for d in ds])
                lo, hi = np.quantile(
                    np.random.default_rng(42).choice(diff, (5000, len(ds))).mean(1),
                    [0.025, 0.975],
                )
                effects.append(
                    dict(
                        **lab,
                        control=name,
                        metric=k,
                        delta=diff.mean(),
                        lo=lo,
                        hi=hi,
                        wins=(diff > 1e-12).sum(),
                        losses=(diff < -1e-12).sum(),
                        n=len(ds)
                    )
                )
    save(root / "summary.csv", summary)
    save(root / "effects.csv", effects)


if __name__ == "__main__":
    main()
