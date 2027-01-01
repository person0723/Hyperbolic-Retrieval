"""Fresh seeds after selecting p=2 on the insertion ablation."""
from .run import train, scores
from .data import CASES, sample
from src.strain import insertion
import pandas as pd


def main():
    rows = []
    for case in ('varied', 'fixed', 'clusters', 'anisotropic'):
        for seed in range(13, 43):
            x, q, a = sample(CASES[case], seed)
            for name in ('RAP', 'PCA-RAP', 'Klein', 'strain'):
                y, fun, _ = train(x, 8, a, name)
                for kind in ('direct', 'p2'):
                    if kind == 'p2':
                        if name == 'RAP':
                            continue
                        fun = insertion(x, y, fixed=name != 'strain', w=x[:, 0]**-2)
                    rows.append(dict(case=case, seed=seed, method=name, rule=kind,
                                     **scores(x, y, q, fun(q), 1.)))
    pd.DataFrame(rows).to_csv('results/holdout.csv', index=False, float_format='%.9g')


if __name__ == '__main__':
    main()
