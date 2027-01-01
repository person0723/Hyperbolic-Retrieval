#!/usr/bin/env bash
set -euo pipefail
mkdir -p data
cd data
model=https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2/resolve/1110a243fdf4706b3f48f1d95db1a4f5529b4d41
fetch(){
    if [[ ! -s "$1" ]]; then
        curl -fSL --retry 3 "$2" -o "$1.part"
        mv "$1.part" "$1"
    fi
}
for s in scifact nfcorpus; do
    fetch "$s.zip" "https://public.ukp.informatik.tu-darmstadt.de/thakur/BEIR/datasets/$s.zip"
done
fetch wordnet.zip https://raw.githubusercontent.com/nltk/nltk_data/gh-pages/packages/corpora/wordnet.zip
fetch model.onnx "$model/onnx/model.onnx"
fetch tokenizer.json "$model/tokenizer.json"
sha256sum -c ../experiments/inputs.sha256
for s in scifact nfcorpus wordnet; do unzip -oq "$s.zip"; done
