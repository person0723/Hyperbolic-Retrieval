"""Recreate PMID-to-descriptor associations from the public BEIR URL field."""

from pathlib import Path
import json, re, time, subprocess
import xml.etree.ElementTree as ET

P = Path("data/facets")
P.mkdir(exist_ok=True, parents=True)


def records():
    for s in open("data/nfcorpus/corpus.jsonl"):
        doc = json.loads(s)
        match = re.search(r"/pubmed/(\d+)/?(?:[?#].*)?$", doc["metadata"]["url"])
        if match:
            yield doc["_id"], match[1]


def fetch(ids):
    key = P / (ids[0] + "_batch.json")
    if key.exists():
        return json.loads(key.read_text())
    url = (
        "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/efetch.fcgi?db=pubmed&id="
        + ",".join(ids)
        + "&retmode=xml"
    )
    time.sleep(0.4)
    body = subprocess.check_output(
        ["curl", "--max-time", "100", "-fsSL", "--retry", "2", url]
    )
    out = {}
    for c in ET.fromstring(body).findall("./PubmedArticle/MedlineCitation"):
        p = c.findtext("PMID")
        if p in ids:
            out[p] = sorted(
                h.get("UI")
                for h in c.findall("./MeshHeadingList/MeshHeading/DescriptorName")
            )
    assert len(out) >= len(ids) * 0.9, (len(out), len(ids))
    key.write_text(json.dumps(out, sort_keys=True))
    return out


if __name__ == "__main__":
    data = list(records())
    ids = list(dict.fromkeys(p for _, p in data))
    print(len(data), len(ids), flush=True)
    headings = {}
    for i in range(0, len(ids), 175):
        headings.update(fetch(ids[i : i + 175]))
        print(i, len(headings), flush=True)
    (P / "headings.tsv").write_text(
        "".join(
            k + "\t" + p + "\t" + (" ".join(headings.get(p, [])) or "-") + "\n"
            for k, p in data
        )
    )
