# quant-labor

Welches Format bekommt welcher Tensor? Dieses Projekt sucht für ein kleines Sprachmodell (Qwen3-0.6B)
die Bit-Verteilung, die bei fester Dateigröße am nächsten am Original bleibt. Bewertet wird das ganze
gemischte Modell, Wechselwirkungen zwischen Tensoren sind also enthalten.

## Problem

- **Lösung:** ein Vektor mit 197 Genen, eines pro Tensor. Werte 0 bis 5 für Q2_K, Q3_K, Q4_K, Q5_K, Q6_K, Q8_0.
- **Fitness:** mittlere KL-Divergenz zum Original auf festem Text (kleiner ist besser).
- **Nebenbedingung:** Dateigröße höchstens gleich dem Budget.

## Einrichten

Braucht eine NVIDIA-Karte (rund 5 GB VRAM), `uv`, `gcc`, etwa 20 GB Platz.

    ./scripts/1_setup.sh               # Umgebung, llama.cpp, Modell, Texte
    ./scripts/2_vorbereiten.sh         # Importance Matrix, Modell in jedem Format (rund 10 min)
    ./scripts/3_vergleichsmodelle.sh   # llama.cpp --target-size als Messlatte
    uv run pytest

## Eigene Suche schreiben

```python
from quantlabor import budget as b
from quantlabor.aufbau import lade, schadenstabelle

bank, messer = lade()
schaden = schadenstabelle(bank, messer)        # Schaden jedes Tensors einzeln, einmalig gemessen
ziel = bank.budget(3.5)                        # Bytes bei 3,5 Bit pro Gewicht

x = b.additives_optimum(schaden, bank, ziel)   # exaktes Optimum, falls sich Schäden addieren
y = b.tausche(rng, x, bank, ziel)              # größenneutrale Mutation
y = b.repariere(y, schaden, bank, ziel)        # nach Crossover wieder ins Budget bringen
messer.kld(y)                                  # Fitness, rund 0,5 s auf einer RTX 3060
b.summe(schaden, y)                            # schnelle Vorhersage ohne Messung
```

Die beste Lösung als Ziffernfolge nach `ergebnisse/loesungen/<name>.txt` schreiben, dann nimmt
`02_vergleich.py` sie in den Endvergleich auf.

## Experimente

| Skript | Frage |
|---|---|
| `01_additivitaet.py` | Sagt die Summe der Einzelschäden die gemessene KLD voraus? |
| `02_vergleich.py` | Wie steht alles auf ungesehenem Text da, auch gegen fertige Quants? |
| `03_lokale_suche.py` | Was schafft einfaches Tauschen? Maßstab für jede GA bei gleich vielen Messungen. |

## Regeln für faire Vergleiche

- Drei getrennte Texte (WikiText-2): Kalibrierung für die Importance Matrix, Suche, Endtest.
  Auf dem Endtest wird nie optimiert.
- **Verteilung vergleichen:** gegen `ziel6_*` (llama.cpp mit denselben sechs Formaten und derselben Importance Matrix).
- **Gesamtergebnis vergleichen:** gegen `ziel_*` und die fertigen Quants von Unsloth. Die nutzen weitere Formate
  und andere Kalibrierungstexte, der Unterschied liegt dann nicht nur an der Verteilung.

## Messung geprüft

- Das BF16-GGUF enthält bitgleich die Gewichte von Qwen (`scripts/original_pruefen.py`).
- Q4_K auf 8 Textstücken: hier 0,0934. `llama-perplexity` mit denselben Gewichten als F32: 0,0935.
  Mit echtem Q4_K auf der CPU misst llama.cpp 0,1008, weil dort auch die Aktivierungen quantisiert werden.

## Erste Ergebnisse (29.12.2026)

**Schäden addieren sich weitgehend.** Nahe am additiven Optimum liegt die Rangkorrelation zwischen Vorhersage und
Messung bei 0,92 (4,5 Bit), 0,83 (3,5 Bit) und 0,77 (3,0 Bit). Je weniger Bits, desto mehr Wechselwirkung.

**Endvergleich auf ungesehenem Text**, KLD relativ zum additiven Optimum (gepaart, 32 Stücke, negativ = besser):

| Budget | additives Optimum | lokale Suche, 120 Messungen | llama.cpp, gleiche 6 Formate | llama.cpp, alle Formate |
|---|---|---|---|---|
| 4,5 Bit | 0,0869 | +5,2 % ± 1,0 | +3,0 % ± 1,0 | -4,9 % ± 2,1 |
| 3,5 Bit | 0,3560 | +0,3 % ± 1,0 | +0,2 % ± 0,6 | -10,8 % ± 1,5 |
| 3,0 Bit | 0,8426 | -4,7 % ± 0,9 | +5,4 % ± 1,3 | -4,3 % ± 1,5 |

- **Überanpassung:** Auf dem Suchtext (8 Stücke) verbesserte sich die lokale Suche um 4,6 %, 5,5 % und 8,7 %.
  Nur bei 3,0 Bit überträgt sich das auf neuen Text.
- **Formate:** llama.cpp gewinnt mit allen Formaten vor allem durch die IQ-Typen, die hier noch fehlen.
- **Einschränkungen:** ein Modell, ein Seed, nur englischer Wikipedia-Text. Die Importance Matrix stammt aus derselben
  Textsorte wie der Endtest. Das begünstigt unsere Varianten gegenüber den Quants von Unsloth.

Alle Werte: `ergebnisse/02_vergleich.txt`.
