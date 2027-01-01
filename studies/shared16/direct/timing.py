"""Single-process, one BLAS thread, interleaved build timings from unit directions."""

from direct import np, here, build, directions, boost, center
from run import save, Path, texts, SPLITS
from geometry import initialize, improve
from gram import refine
import time, platform, scipy


def train(U, seed, name):
    if name == "RAP":
        return np.random.default_rng(seed).standard_normal((16, U.shape[1])).T
    if name in ("trained", "polar"):
        P = improve(U, initialize(U, seed))
        if name == "polar":
            return P
        return refine(U, P, np.ones((len(U), 1)) / len(U))[0]
    return build(U, seed, method=name)


def main():
    methods = (
        "RAP",
        "polar",
        "single",
        "short",
        "one",
        "twice",
        "response",
        "exact",
        "trained",
    )
    rows = []
    summary = []
    print(
        platform.machine(), platform.python_version(), np.__version__, scipy.__version__
    )
    rng = np.random.default_rng(57)
    for d in SPLITS:
        docs, _ = texts(Path("raw") / (d + ".parquet"))
        X = np.load(Path("potion") / (d + ".npz"))["feat"][: len(docs), 2]
        U = directions(boost(X, center(X)))
        for i in range(-1, 5):
            for name in rng.permutation(methods):
                cpu = time.process_time_ns()
                start = time.perf_counter_ns()
                B = train(U, max(0, i), name)
                wall = (time.perf_counter_ns() - start) / 1e6
                elapsed = (time.process_time_ns() - cpu) / 1e6
                assert B.shape == (256, 16)
                if i >= 0:
                    rows.append(
                        dict(
                            domain=d,
                            docs=len(X),
                            method=name,
                            seed=i,
                            wall_ms=wall,
                            cpu_ms=elapsed,
                        )
                    )
        print(d, flush=True)
    for name in methods:
        totals = []
        for metric in ["wall_ms", "cpu_ms"]:
            totals.append(
                sum(
                    np.median(
                        [
                            r[metric]
                            for r in rows
                            if r["domain"] == d and r["method"] == name
                        ]
                    )
                    for d in SPLITS
                )
            )
        summary.append(dict(method=name, wall_ms=totals[0], cpu_ms=totals[1]))
    save(here / "results/timing.csv", rows)
    save(here / "results/time_summary.csv", summary)


if __name__ == "__main__":
    main()
