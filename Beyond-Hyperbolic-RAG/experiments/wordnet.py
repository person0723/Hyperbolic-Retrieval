"""A connected sample using standard noun hypernyms only, with induced edges."""

from collections import defaultdict
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import shortest_path
import numpy as np
from src.corpus import DATA, encoder, encode


def nouns():
    names, edges = {}, []
    for line in (DATA / "wordnet/data.noun").read_text().splitlines():
        if not line[:1].isdigit():
            continue
        a, gloss = line.split("|", 1)
        row = a.split()
        node, j = row[0], 4 + 2 * int(row[3], 16)
        names[node] = row[4].replace("_", " ") + ". " + gloss.split(";")[0].strip()
        for p in range(j + 1, j + 1 + 4 * int(row[j]), 4):
            if row[p] == "@":
                edges.append((row[p + 1], node))
    child = defaultdict(list)
    for a, b in edges:
        child[a].append(b)
    root = "00001740"
    rng = np.random.default_rng(47)
    nodes = {root: 0}
    frontier = [root]
    while len(nodes) < 1024:
        a = frontier.pop(int(rng.integers(len(frontier))))
        for b in rng.permutation(child[a]):
            if b not in nodes:
                nodes[b] = len(nodes)
                frontier.append(b)
                if len(nodes) == 1024:
                    break
    links = [(nodes[a], nodes[b]) for a, b in edges if a in nodes and b in nodes]
    a, b = np.array(links).T
    D = shortest_path(
        csr_matrix((np.ones(len(a)), (a, b)), shape=(1024, 1024)),
        directed=False,
        unweighted=True,
    )
    return D, [names[x] for x in nodes]


if __name__ == "__main__":
    _, texts = nouns()
    encode(*encoder(), texts, "gloss")
