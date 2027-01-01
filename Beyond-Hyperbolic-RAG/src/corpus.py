"""Frozen contextual tokens for the official BEIR test queries and full collections."""

from pathlib import Path
import json
import numpy as np
import pandas as pd

DATA = Path("data")
SETS = ("scifact", "nfcorpus")


def corpus(name, full=False):
    base = DATA / name
    rel = pd.read_csv(base / "qrels/test.tsv", sep="\t", dtype=str)
    qrels = {}
    for q, d, s in rel.values:
        if int(s) > 0:
            qrels.setdefault(q, {})[d] = int(s)

    def read(filename):
        with open(base / (filename + ".jsonl"), encoding="utf8") as f:
            return {
                str(r["_id"]): (
                    (r.get("title", "") + " " + r["text"]).strip()
                    if full or filename == "queries"
                    else r["title"].strip()
                )
                for r in map(json.loads, f)
            }

    docs, queries = read("corpus"), read("queries")
    return docs, {q: queries[q] for q in qrels}, qrels


def encoder(threads=1):
    from tokenizers import Tokenizer
    import onnxruntime as ort

    ort.disable_telemetry_events()

    tok = Tokenizer.from_file(str(DATA / "tokenizer.json"))
    tok.enable_truncation(max_length=256)
    tok.no_padding()
    opt = ort.SessionOptions()
    opt.intra_op_num_threads = threads
    sess = ort.InferenceSession(
        str(DATA / "model.onnx"), opt, providers=["CPUExecutionProvider"]
    )
    return tok, sess


def encode(tok, sess, texts, key):
    tokens = [x.ids for x in tok.encode_batch(list(texts))]
    lengths = np.array(list(map(len, tokens)))
    offset = np.r_[0, lengths.cumsum()]
    array = np.lib.format.open_memmap(
        DATA / (key + ".tmp.npy"), mode="w+", dtype="f4", shape=(int(offset[-1]), 384)
    )
    order = lengths.argsort(kind="stable")
    for k in range(0, len(order), 16):
        ix = order[k : k + 16]
        ids = np.zeros((len(ix), lengths[ix].max()), dtype="int64")
        for row, i in enumerate(ix):
            ids[row, : lengths[i]] = tokens[i]
        (states,) = sess.run(
            None,
            dict(
                input_ids=ids,
                attention_mask=(ids != 0).astype("int64"),
                token_type_ids=np.zeros_like(ids),
            ),
        )
        for row, i in enumerate(ix):
            array[offset[i] : offset[i + 1]] = states[row, : lengths[i]]
        if k % 800 == 0:
            print(key, k, len(order), flush=True)
    array.flush()
    np.savez(DATA / (key + ".npz"), ids=np.concatenate(tokens), offset=offset)
    (DATA / (key + ".tmp.npy")).replace(DATA / (key + ".npy"))


def cached(key):
    f = np.load(DATA / (key + ".npz"))
    return np.load(DATA / (key + ".npy"), mmap_mode="r"), f["ids"], f["offset"]


if __name__ == "__main__":
    import sys

    full = "--abstract" in sys.argv
    tokenizer, model = encoder()
    for name in SETS:
        docs, queries, _ = corpus(name, full)
        encode(
            tokenizer,
            model,
            list(docs.values()) + list(queries.values()),
            name if full else name + "_titles",
        )
