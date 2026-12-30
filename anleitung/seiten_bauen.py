"""Baut docs/de.html und docs/index.html (englisch) aus Vorlage, daten.json und englisch.json."""
import json
from pathlib import Path

hier = Path(__file__).parent
ziel = hier.parent / "docs"
vorlage = (hier / "vorlage.html").read_text(encoding="utf-8")
daten = (hier / "daten.json").read_text(encoding="utf-8").replace("</", "<\\/")
englisch = vorlage
for de, en in json.loads((hier / "englisch.json").read_text(encoding="utf-8")).items():
    if de not in englisch:
        raise SystemExit(f"Nicht in der Vorlage gefunden: {de[:70]}")
    englisch = englisch.replace(de, en)
for name, text in (("de.html", vorlage), ("index.html", englisch)):
    (ziel / name).write_text(text.replace("/*DATEN*/null", daten), encoding="utf-8")
