"""Encode the pinned public NevIR splits locally. No raw records are committed."""

import hashlib, json, os
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from edits.encode import DATA, Encoder
from orders.grids import OUT

FILES = {
    "train": "341a291bc603b8d70393568dcba939bffb8da699cced300f14ebddc94510a03d",
    "validation": "01915fa27134ceb0439abd61a7427bddf5b3be6356aaac962bef6520ab446ae4",
    "test": "5eb79ec32e82ff17ef6c2f47b75baca182013053ed74672d426bbc338af05d67",
}
KEYS = ["q1", "q2", "doc1", "doc2"]
MODEL = None


def init():
    global MODEL
    MODEL = Encoder()


def batch(data):
    ix, seq = data
    ids = np.zeros((len(seq), max(map(len, seq))), dtype="int64")
    for j, x in enumerate(seq):
        ids[j, : len(x)] = x
    z = MODEL.run(ids)
    return ix, np.stack([z[j, : len(x)].mean(0) for j, x in enumerate(seq)])


def run():
    from tokenizers import Tokenizer

    tok = Tokenizer.from_file(str(DATA / "tokenizer.json"))
    tok.no_padding()
    tok.no_truncation()
    audit = {}
    with ProcessPoolExecutor(
        max_workers=int(os.getenv("ORDER_JOBS", "3")), initializer=init
    ) as pool:
        for name, sha in FILES.items():
            path = DATA / "nevir" / (name + ".jsonl")
            assert hashlib.sha256(path.read_bytes()).hexdigest() == sha
            items = list(map(json.loads, path.read_text().splitlines()))
            texts = [x[k] for x in items for k in KEYS]
            n = len(items)
            # Serial tokenizer, matching the parent cache's first 256 including SEP.
            raw = [tok.encode(t).ids for t in texts]
            ids = [x if len(x) <= 256 else x[:255] + x[-1:] for x in raw]
            audit[name] = dict(
                n=n,
                sha256=sha,
                clipped=sum(len(x) > 256 for x in raw),
                identical_documents=sum(
                    ids[4 * i + 2] == ids[4 * i + 3] for i in range(n)
                ),
            )
            order = np.argsort(list(map(len, ids)), kind="stable")
            result = np.empty((4 * n, 384), "f4")
            parts = [order[i : i + 16] for i in range(0, len(order), 16)]
            todo = []
            for j, ix in enumerate(parts):
                cache = DATA / "nevir" / f"{name}_{j:04}.npy"
                if cache.exists():
                    result[ix] = np.load(cache)
                else:
                    todo.append((j, ix))
            jobs = [(ix, [ids[l] for l in ix]) for j, ix in todo]
            for (j, _), (ix, a) in zip(todo, pool.map(batch, jobs)):
                assert np.all(np.isfinite(a))
                result[ix] = a
                np.save(DATA / "nevir" / f"{name}_{j:04}.npy", a)
                if j % 25 == 0:
                    print(name, j, len(parts), flush=True)
            np.save(DATA / ("order_nevir_" + name + ".npy"), result.reshape(n, 4, 384))
            print(name, audit[name], flush=True)
    (OUT / "nevir_inputs.json").write_text(json.dumps(audit, indent=2) + "\n")


if __name__ == "__main__":
    run()
