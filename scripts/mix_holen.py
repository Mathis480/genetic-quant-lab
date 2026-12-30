"""Vier Textsorten, Suche und Endtest aus getrennten Quellen oder Hälften."""
import json
from pathlib import Path

import pyarrow.parquet as pq
from huggingface_hub import hf_hub_download
from transformers import AutoTokenizer

tok = AutoTokenizer.from_pretrained("modelle/original")


def tabelle(repo, datei):
    return pq.read_table(hf_hub_download(repo, datei, repo_type="dataset")).to_pylist()


def schreibe(teil, bereich, text):
    text = text[:400_000]
    Path(f"daten/mix_{teil}_{bereich}.txt").write_text(text, encoding="utf-8")
    print(teil, bereich, len(tok(text, verbose=False)["input_ids"]) // 512, "Stücke")


for teil, quelle in (("suche", "suche"), ("end", "endtest")):
    schreibe(teil, "wiki", Path(f"daten/{quelle}.txt").read_text(encoding="utf-8"))
for teil, split in (("suche", "train"), ("end", "test")):
    z = tabelle("HuggingFaceH4/no_robots", f"data/{split}-00000-of-00001.parquet")
    schreibe(teil, "chat", "".join(tok.apply_chat_template(x["messages"], tokenize=False) for x in z[:400]))
z = tabelle("google-research-datasets/mbpp", "full/train-00000-of-00001.parquet")
schreibe("suche", "code", "\n\n".join(f'# {x["text"]}\n{x["code"]}' for x in z))
z = tabelle("openai/openai_humaneval", "openai_humaneval/test-00000-of-00001.parquet")
schreibe("end", "code", "\n\n".join(x["prompt"] + x["canonical_solution"] for x in z))
with open(hf_hub_download("google/wmt24pp", "en-de_DE.jsonl", repo_type="dataset"), encoding="utf-8") as fh:
    z = [x for x in map(json.loads, fh) if not x["is_bad_source"]]
# Ganze Dokumente trennen, damit kein Dokument in beiden Teilen steckt
doks = sorted({x["document_id"] for x in z})
for teil, wahl in (("suche", set(doks[::2])), ("end", set(doks[1::2]))):
    schreibe(teil, "deutsch", "\n".join(x["target"] for x in z if x["document_id"] in wahl))
