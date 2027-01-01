"""Build missing title caches with the local NumPy implementation only."""

import numpy as np
from edits.encode import Encoder, DATA, corpus
from experiments.axis_route import development


def generate(tok, texts, key):
    ids = [v.ids for v in tok.tokenizer.encode_batch(texts)]
    lengths = np.array(list(map(len, ids)))
    off = np.r_[0, lengths.cumsum()]
    out = np.lib.format.open_memmap(
        DATA / (key + ".part.npy"), dtype="f4", mode="w+", shape=(off[-1], 384)
    )
    order = np.argsort(lengths, kind="stable")
    for k in range(0, len(order), 32):
        ix = order[k : k + 32]
        batch = np.zeros((len(ix), max(lengths[ix])), dtype=int)
        for r, i in enumerate(ix):
            batch[r, : lengths[i]] = ids[i]
        h = tok.run(batch)
        for r, i in enumerate(ix):
            out[off[i] : off[i + 1]] = h[r, : lengths[i]]
    out.flush()
    del out
    np.savez(DATA / (key + ".npz"), offset=off, ids=np.concatenate(ids))
    (DATA / (key + ".part.npy")).replace(DATA / (key + ".npy"))


def main():
    model = Encoder()
    for name in ["nfcorpus", "scifact", "facets_dev"]:
        key = name + "_titles"
        if all((DATA / (key + ext)).exists() for ext in [".npy", ".npz"]):
            continue
        if name == "facets_dev":
            texts = development()[0]
        else:
            d, q, _ = corpus(name)
            texts = [*d.values(), *q.values()]
        generate(model, texts, key)


if __name__ == "__main__":
    main()
