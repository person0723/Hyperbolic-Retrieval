"""Two controlled crossed designs, indexed by wording, first slot, second slot."""

from collections import Counter
import json
import numpy as np
from experiments.axis_data import annotations
from experiments.axis_names import preferred
from edits.encode import DATA, Encoder, OUT

MED = [
    "Find papers about {a} and {b}.",
    "{b} in the literature on {a}",
    "Research on {a} mentioning {b}",
    "Indexed terms: {b}; {a}.",
    "What research mentions both {a} and {b}?",
    "A review of {b} in relation to {a}",
    "Search for {a} with the keyword {b}.",
    "List publications on {b} that discuss {a}.",
    "Are there studies on {a} that also mention {b}?",
    "{b} and {a}: a bibliography",
    "The topic is {a}. The other search term is {b}.",
    "I am looking for articles about {b}, specifically those related to {a}.",
]
SPORT = [
    "Find articles about {b} in {a}.",
    "{a} and international {b}",
    "What is the history of {b} in {a}?",
    "Search terms: {a}; {b}.",
    "Coverage of {b} competitions in {a}",
    "A report from {a} on {b}",
    "I want to read about {b} in {a}.",
    "{a} in the world of {b}",
    "How popular is {b} in {a}?",
    "News from {a} about the sport of {b}",
    "A bibliography of books about {b} in {a}",
    "The country is {a}. The sport is {b}.",
]
COUNTRIES = "Japan Spain Canada Mexico France Italy Brazil Norway Germany India Kenya Egypt China Greece Australia Sweden".split()
SPORTS = "swimming chess tennis football basketball badminton cycling diving rowing boxing fencing volleyball gymnastics skating archery golf".split()


def specifications():
    rows, trees = annotations()
    names = preferred()
    ids = []
    for side in (0, 1):
        counts = Counter(
            k
            for row in rows
            if row & trees[1 - side].keys()
            for k in row
            if k in trees[side]
        )
        ids.append(sorted(counts, key=lambda k: (-counts[k], k))[:24])
    return {
        "medical": dict(
            a=[names[k] for k in ids[0]],
            b=[names[k] for k in ids[1]],
            ids=ids,
            styles=MED,
        ),
        "sport": dict(a=COUNTRIES, b=SPORTS, styles=SPORT),
    }


def token_grid(spec):
    return [
        s.format(a=a, b=b) for s in spec["styles"] for a in spec["a"] for b in spec["b"]
    ]


def build():
    model = Encoder()
    model.parity()
    grids = specifications()
    for name, spec in grids.items():
        words = token_grid(spec)
        assert len(set(words)) == len(words)
        print(name, len(words), spec["a"], spec["b"], flush=True)
        arr = model.batch(words, True)
        assert np.all(np.isfinite(arr))
        np.save(
            DATA / ("edit_" + name + ".npy"),
            arr.reshape(len(spec["styles"]), len(spec["a"]), len(spec["b"]), 4, 384),
        )
    (OUT / "design.json").write_text(json.dumps(grids, indent=2) + "\n")


if __name__ == "__main__":
    build()
