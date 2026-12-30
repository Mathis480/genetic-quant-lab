"""Aufgaben für den Schiedsrichter: ARC-Easy (englisch), Belebele (deutsch) und Aufträge zum freien Schreiben."""
import json
from pathlib import Path

import pyarrow.parquet as pq
from huggingface_hub import hf_hub_download


def hole(repo, datei):
    return hf_hub_download(repo, datei, repo_type="dataset")


fragen = []
for z in pq.read_table(hole("allenai/ai2_arc", "ARC-Easy/test-00000-of-00001.parquet")).to_pylist():
    c = z["choices"]
    if len(c["text"]) == 4:
        fragen.append({"satz": "ARC-Easy", "frage": z["question"], "wahl": c["text"], "richtig": c["label"].index(z["answerKey"])})
fragen = fragen[:1000]
with open(hole("facebook/belebele", "data/deu_Latn.jsonl"), encoding="utf-8") as fh:
    for z in map(json.loads, fh):
        fragen.append({"satz": "Belebele deutsch", "frage": f'{z["flores_passage"]}\n\n{z["question"]}',
                       "wahl": [z[f"mc_answer{i}"] for i in range(1, 5)], "richtig": int(z["correct_answer_num"]) - 1})
auftraege = [z["messages"][0]["content"] for z in pq.read_table(hole("HuggingFaceH4/no_robots", "data/test-00000-of-00001.parquet")).to_pylist()
             if z["messages"][0]["role"] == "user" and len(z["messages"][0]["content"]) < 600]
Path("daten/aufgaben.json").write_text(json.dumps({"fragen": fragen, "auftraege": auftraege[:128]}, ensure_ascii=False))
print(len(fragen), "Fragen,", len(auftraege[:128]), "Aufträge")
