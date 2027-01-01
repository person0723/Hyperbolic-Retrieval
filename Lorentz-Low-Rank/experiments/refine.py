"""Post-hoc insertion weights, extra seeds, and a large-n fit-only check."""
import time
import tracemalloc
import numpy as np
import pandas as pd
from .data import CASES, sample
from .run import scores, train
from src.strain import insertion, strain_fit
from src.geometry import gram


def ablate():
    rows = []
    for case in ['varied', 'fixed', 'clusters', 'anisotropic']:
        for seed in range(3, 13):
            x, q, a = sample(CASES[case], seed)
            for name in ['RAP', 'PCA-RAP', 'strain', 'Klein']:
                y, func, _ = train(x, 8, a, name)
                options = {'native': func}
                if name in ('Klein', 'strain'):
                    for power in (0, 1, 2, 3):
                        options[str(power)] = insertion(x, y, name == 'Klein',
                                                        x[:, 0]**(-float(power)))
                for power, trans in options.items():
                    z = trans(q)
                    rows.append(dict(case=case, seed=seed, method=name, power=power,
                                     **scores(x, y, q, z, 1.)))
    pd.DataFrame(rows).to_csv('results/ablation.csv', index=False, float_format='%.9g')


def scale():
    rows = []
    for n in [512, 2048, 8192, 32768]:
        x, q, _ = sample((n, 32, 8, 1., 'uniform'), 0)
        tracemalloc.start()
        start = time.perf_counter()
        y, stats = strain_fit(x, 8, steps=15)
        query = insertion(x, y)
        elapsed = time.perf_counter() - start
        mb = tracemalloc.get_traced_memory()[1] / 2**20
        tracemalloc.stop()
        z = query(q)
        # O(32n) score sample, outside the timer.
        e = np.arccosh(np.maximum(1, gram(z, y)))
        d = np.arccosh(np.maximum(1, gram(q, x)))
        rows.append(dict(n=n, fit_s=elapsed, peak_MiB=mb,
                         query_mre=np.abs(1-e/d).mean(), **stats))
    pd.DataFrame(rows).to_csv('results/scale.csv', index=False, float_format='%.9g')


if __name__ == '__main__':
    scale()
    ablate()
