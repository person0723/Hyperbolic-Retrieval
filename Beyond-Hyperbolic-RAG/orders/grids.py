"""Balanced prompt designs. The order of entries is part of the experiment."""

from itertools import product
import json
from pathlib import Path
import numpy as np
from edits.encode import Encoder, DATA

HERE = Path(__file__).parent
OUT = HERE / "results"
SPORT = [
    ["Japan", "Spain", "Canada", "Brazil"],
    ["tennis", "football", "swimming", "golf"],
    ["2016", "2018", "2020", "2022"],
    ["youth", "amateur", "college", "professional"],
    ["coaches", "players", "fans", "sponsors"],
]
SPORT_TEXT = [
    "Reports from {0} in {2} about {4} in {3} {1}.",
    "Find news on {3} {1} in {0} in {2} with a focus on {4}.",
    "In {2}, what was reported about {4} in {0}'s {3} {1} scene?",
    "Topic: {4}. Level: {3}. Sport: {1}. Country: {0}. Year: {2}.",
]
FIRST = [
    ["Alice", "David", "Emma", "James"],
    ["Bob", "Mary", "Peter", "Sarah"],
    ["hat", "bike", "lamp", "watch"],
    ["book", "cup", "key", "phone"],
]
SECOND = [
    ["Kate", "John", "Linda", "Paul"],
    ["Tom", "Lisa", "Sam", "Jane"],
    ["bag", "clock", "radio", "pen"],
    ["ring", "ball", "boat", "car"],
]
PAIR_TEXT = [
    "{0} owns the {2}. {1} owns the {3}.",
    "The {2} belongs to {0}. The {3} belongs to {1}.",
    "{0} has the {2}, while {1} has the {3}.",
    "Owner of the {2}: {0}. Owner of the {3}: {1}.",
]
DESIGNS = {
    "binding": (FIRST + [[0, 1], [0, 1]], PAIR_TEXT),
    "sport": (SPORT, SPORT_TEXT),
    "transfer": (SECOND + [[0, 1], [0, 1]], PAIR_TEXT),
}


def render(name, template, values):
    if name == "sport":
        return template.format(*values)
    a, b, x, y, p, q = values
    if p:
        a, b = b, a
    if q:
        x, y = y, x
    return template.format(a, b, x, y)


def grid(name):
    levels, text = DESIGNS[name]
    return [render(name, t, v) for t in text for v in product(*levels)]


def build():
    enc = Encoder()
    (OUT / "design.json").write_text(json.dumps(DESIGNS, indent=2) + "\n")
    for name, (levels, text) in DESIGNS.items():
        examples = grid(name)
        assert len(set(examples)) == len(examples)
        shape = tuple(map(len, levels))
        result = []
        for i, t in enumerate(text):
            key = DATA / f"order_{name}_{i}.npy"
            count = int(np.prod(shape))
            a = enc.batch(examples[i * count : (i + 1) * count], trace=True)
            assert np.isfinite(a).all()
            np.save(key, a.reshape(*shape, 4, 384))
            print(name, i, count, flush=True)


def load(name, layer=6):
    j = [0, 1, 3, 6].index(layer)
    return np.stack(
        [
            np.load(DATA / f"order_{name}_{i}.npy", mmap_mode="r")[..., j, :]
            for i in range(len(DESIGNS[name][1]))
        ]
    ).astype(float)


if __name__ == "__main__":
    build()
