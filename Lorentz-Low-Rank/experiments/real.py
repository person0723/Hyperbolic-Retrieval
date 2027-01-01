"""Public frozen Poincare embeddings. Cache only outside the repository."""
from hashlib import sha256
from pathlib import Path
from urllib.request import urlopen
import numpy as np
from src.geometry import polar

HASHES = {
    'mammal': '321b94059b78892c37b8219a7477aa871417d22024155a53ca25a528aec42474',
    'bio-diseasome': 'e900efc26b208e81364317dd0da24d0ca1f9dc46ff64929cedca87c66acd1ee1',
    'ca-CSphd': '09fdff256a198a8d0096ef4e1c6377be2d3ddc06200df7fd2c2939db453828d9',
    'phylo-tree': 'b4ab2584d288f5c69f436607ba5baa1925322ee0425e9757f4abc44b356837e5',
}


def frozen(name, cache='../data'):
    file = Path(cache)/name
    if not file.exists():
        url = ('piskvorky/gensim/develop/gensim/test/test_data/poincare_vectors.bin'
               if name == 'mammal' else
               'HazyResearch/HoroPCA/main/data/embeddings/'+name+'_50_poincare.npy')
        data = urlopen('https://raw.githubusercontent.com/'+url, timeout=60).read()
        if sha256(data).hexdigest() != HASHES[name]:
            raise ValueError('Changed source: '+name)
        file.parent.mkdir(parents=True, exist_ok=True)
        file.write_bytes(data)
    if sha256(file.read_bytes()).hexdigest() != HASHES[name]:
        raise ValueError('Cache mismatch: '+name)
    if name == 'mammal':
        with file.open('rb') as f:
            n, d = map(int, f.readline().split())
            a = np.empty((n, d))
            for i in range(n):
                while (ch := f.read(1)) != b' ':
                    if not ch:
                        raise EOFError
                a[i] = np.frombuffer(f.read(4*d), '<f4')
    else:
        a = np.load(file, allow_pickle=False).astype(float)
    radius = np.linalg.norm(a, axis=1)
    if not (0 < radius.min() <= radius.max() < 1):
        raise ValueError('Expected nonzero Poincare points inside unit ball')
    return polar(2*np.arctanh(radius), a)
