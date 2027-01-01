"""Local NumPy forward pass for the pinned FP32 MiniLM export. No network calls."""

import hashlib
import json
from pathlib import Path
import numpy as np
from scipy.special import erf, softmax
from src.corpus import DATA, cached, corpus

HERE = Path(__file__).parent
OUT = HERE / "results"


class Encoder:
    def __init__(self):
        import onnx
        from tokenizers import Tokenizer

        checks = {
            f: h
            for h, f in [
                s.split()
                for s in Path("experiments/inputs.sha256").read_text().splitlines()
            ]
        }
        for f in ["model.onnx", "tokenizer.json"]:
            assert hashlib.sha256((DATA / f).read_bytes()).hexdigest() == checks[f]
        self.tokenizer = Tokenizer.from_file(str(DATA / "tokenizer.json"))
        self.tokenizer.no_padding()
        self.tokenizer.enable_truncation(max_length=256)
        g = onnx.load(DATA / "model.onnx", load_external_data=False).graph
        init = {t.name: onnx.numpy_helper.to_array(t) for t in g.initializer}
        for node in g.node:
            if node.op_type == "MatMul" and node.input[1] in init:
                key = node.name[1:].removesuffix("/MatMul").replace("/", ".")
                init[key + ".weight"] = init[node.input[1]]
        self.w = init

    def run(self, ids, trace=False):
        w = self.w

        def ln(x, k):
            z = x - x.mean(-1, keepdims=True)
            return (
                z
                / np.sqrt(np.mean(z * z, -1, keepdims=True) + 1e-12)
                * w[k + ".weight"]
                + w[k + ".bias"]
            )

        b, n = ids.shape
        x = ln(
            w["embeddings.word_embeddings.weight"][ids]
            + w["embeddings.token_type_embeddings.weight"][0]
            + w["embeddings.position_embeddings.weight"][:n],
            "embeddings.LayerNorm",
        )
        mask = (ids == 0)[:, None, None, :]
        layers = [x]
        for layer in range(6):

            def dense(y, k):
                name = f"encoder.layer.{layer}." + k
                return y @ w[name + ".weight"] + w[name + ".bias"]

            q, k, v = [
                dense(x, "attention.self." + k)
                .reshape(b, n, 12, 32)
                .transpose(0, 2, 1, 3)
                for k in ("query", "key", "value")
            ]
            a = (q @ k.transpose(0, 1, 3, 2)) / (32**0.5)
            att = softmax(np.where(mask, -1.0e9, a), axis=-1)
            h = (att @ v).transpose(0, 2, 1, 3).reshape(b, n, 384)
            x = ln(
                x + dense(h, "attention.output.dense"),
                f"encoder.layer.{layer}.attention.output.LayerNorm",
            )
            y = dense(x, "intermediate.dense")
            y = 0.5 * y * (1 + erf(y / (2**0.5)))
            x = ln(
                x + dense(y, "output.dense"), f"encoder.layer.{layer}.output.LayerNorm"
            )
            if layer in (0, 2, 5):
                layers.append(x)
        return layers if trace else x

    def batch(self, texts, trace=False):
        toks = [v.ids for v in self.tokenizer.encode_batch(list(texts))]
        lens = np.array(list(map(len, toks)))
        out = np.empty((len(lens), 4 if trace else 1, 384), "f4")
        order = np.argsort(lens, kind="stable")
        for j in range(0, len(order), 48):
            ix = order[j : j + 48]
            ids = np.zeros((len(ix), lens[ix].max()), int)
            for i, key in enumerate(ix):
                ids[i, : lens[key]] = toks[key]
            h = self.run(ids, trace) if trace else [self.run(ids)]
            for i, key in enumerate(ix):
                out[key] = [v[i, : lens[key]].mean(0) for v in h]
        return out if trace else out[:, 0]

    def parity(self):
        rows = {}
        for dataset in ["nfcorpus", "scifact"]:
            docs, qs, _ = corpus(dataset)
            h, _, o = cached(dataset + "_titles")
            names = list(docs.values()) + list(qs.values())
            ix = np.r_[np.arange(24), len(docs) + np.arange(8)]
            a = self.batch([names[i] for i in ix]).astype(float)
            b = np.array([h[o[i] : o[i + 1]].mean(0) for i in ix], float)
            cos = (a * b).sum(1) / np.linalg.norm(a, axis=1) / np.linalg.norm(b, axis=1)
            rows[dataset] = dict(
                n=len(ix), min_cosine=cos.min(), max_abs=np.max(abs(a - b))
            )
            print(dataset, rows[dataset], flush=True)
            assert cos.min() > 0.999999
        (OUT / "parity.json").write_text(json.dumps(rows, indent=2) + "\n")


if __name__ == "__main__":
    Encoder().parity()
