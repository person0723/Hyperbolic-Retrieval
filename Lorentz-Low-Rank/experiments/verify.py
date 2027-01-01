"""Check a fresh run against the published values and spectral lower bounds."""
import sys
from pathlib import Path
import numpy as np
import pandas as pd


def verify(root):
    root = Path(root)
    m = pd.read_csv(root/'metrics.csv')
    b = pd.read_csv(root/'bounds.csv')
    train = m[m.split == 'train']
    for bound in b.itertuples():
        a = train[(train.case == bound.case) & (train.seed == bound.seed)]
        if bound.fixed:
            a = a[a.radial < 1e-10]
        assert len(a)
        assert a['scaled' if bound.scaled else 'strain'].min() >= bound.lb - 1e-7
        assert a.worst.min() >= bound.floor - 1e-7
    cols = ['mre', 'worst', 'mae', 'r5', 'r10', 'tau', 'order', 'local10', 'radial']
    keys = ['case', 'seed', 'method', 'split']
    ref = pd.read_csv('results/metrics.csv').set_index(keys)
    m = m.set_index(keys)
    assert m.index.is_unique and np.isfinite(m[cols]).all().all()
    np.testing.assert_allclose(m[cols], ref.loc[m.index, cols], atol=1e-6, rtol=1e-5)
    print(f'Checked {len(m)} metric rows and {len(b)} bounds.')


if __name__ == '__main__':
    verify(sys.argv[1])
