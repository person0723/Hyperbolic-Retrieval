import pandas as pd
from .data import sample, CASES
from src.geometry import certificate
from src.dual import dual_fit


def main():
    rows = []
    for name, cfg in CASES.items():
        for seed in range(3):
            x, _, _ = sample(cfg, seed)
            k = cfg[2]
            y, lb, upper, nit = dual_fit(x, k)
            trace = certificate(x, k, w=1/x[:, 0])
            assert lb >= trace-1e-6 and upper >= lb-1e-6
            rows.append(dict(case=name, seed=seed, trace=trace, dual=lb, upper=upper,
                             rel_gap=upper/lb-1, iterations=nit))
    pd.DataFrame(rows).to_csv('results/dual.csv', index=False, float_format='%.13g')


if __name__ == '__main__':
    main()
