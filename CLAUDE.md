# genetic-quant-lab

- Richtung und Operatoren der GA bestimmt der Nutzer: Ideen anbieten, aber nicht ungefragt ausbauen.
- `daten/endtest.txt` nur für `02_vergleich.py`, nie zum Optimieren oder Abstimmen.
- Das Repo ist öffentlich (github.com/Mathis480/genetic-quant-lab), README englisch, Code und Kommentare deutsch. Eigene Texte gehören nach `privat/` (steht in .gitignore).
- Anleitung: `anleitung/vorlage.html` und `englisch.json` ändern, dann `python3 anleitung/seiten_bauen.py`. `docs/` nie von Hand ändern.
- llama.cpp ist auf den Commit in `scripts/llama_commit.txt` festgelegt. Nach einem Wechsel alle Quants neu bauen.
- Nach Änderungen an `messung.py`: Q4_K überall muss auf 8 Stücken weiter 0,0934 ergeben.
