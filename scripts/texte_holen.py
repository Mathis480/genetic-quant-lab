"""WikiText-2 (raw) in drei getrennten Teilen: imatrix/Probes, Suche, Endvergleich."""
from pathlib import Path

import pyarrow.parquet as pq
from huggingface_hub import hf_hub_download

ziel = Path("daten")
ziel.mkdir(exist_ok=True)
for split, name in [("train", "kalibrierung"), ("validation", "suche"), ("test", "endtest")]:
    p = hf_hub_download("Salesforce/wikitext", f"wikitext-2-raw-v1/{split}-00000-of-00001.parquet", repo_type="dataset")
    text = "".join(pq.read_table(p)["text"].to_pylist())
    (ziel / f"{name}.txt").write_text(text, encoding="utf-8")
    print(name, len(text))
