"""Neutraler Vergleich: ungesehener Text mit allen Maßen, Aufgaben und freies Schreiben.

Bei starker Quantisierung kreuzt das Modell bevorzugt einen bestimmten Buchstaben an. Deshalb steht jede
Antwort einmal bei A, B, C und D, und gezählt wird die im Mittel wahrscheinlichste. Nichts davon steuert eine Suche. Unterschiede sind gepaart gegen das additive Optimum.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
from transformers import AutoTokenizer

from quantlabor import budget as b
from quantlabor.aufbau import BEREICHE, mix
from quantlabor.bank import ZEHN, Bank, lade_gguf
from quantlabor.messung import MASSE, Mehrmesser

p = argparse.ArgumentParser()
p.add_argument("--je", type=int, default=48, help="Textstücke je Bereich")
p.add_argument("--fragen", type=int, default=None, help="nur jede n-te Frage, zum Ausprobieren")
p.add_argument("--nur", type=int, default=None, help="nur die ersten n Lösungen, zum Ausprobieren")
p.add_argument("--dateien", nargs="+", default=None, help="statt der Suchlösungen fertige GGUF-Dateien prüfen")
p.add_argument("--ziel", default=None, help="Rohwerte hierhin speichern, auch bei anderer Fragenzahl")
a = p.parse_args()

BPW, NEU = 3.0, 64
bank = Bank("modelle/rein_unsloth", ZEHN)
schaden = np.load("ergebnisse/schaden_mix.npz")["schaden"]
start = b.additives_optimum(schaden, bank, bank.budget(BPW))
messer = Mehrmesser(bank, mix("end", a.je), batch=8)
modell, tok = messer.modell, AutoTokenizer.from_pretrained("modelle/original")
aufgaben = json.loads(Path("daten/aufgaben.json").read_text())
fragen, auftraege = aufgaben["fragen"][::a.fragen or 2], aufgaben["auftraege"][::a.fragen]
satz = np.array([f["satz"] for f in fragen])
buchstaben = [tok.encode(c)[0] for c in "ABCD"]


def vorlage(text):
    return tok.apply_chat_template([{"role": "user", "content": text}], tokenize=False, add_generation_prompt=True, enable_thinking=False)


def frage(f, dreh):
    """Antwort i steht bei Buchstabe (i + dreh) % 4."""
    wahl = "\n".join(f"{c}. {f['wahl'][(j - dreh) % 4]}" for j, c in enumerate("ABCD"))
    return tok.encode(vorlage(f'{f["frage"]}\n\n{wahl}\n\nAnswer with the letter only.'))


ids = [frage(f, d) for f in fragen for d in range(4)]
folge = np.argsort([len(i) for i in ids])


@torch.inference_mode()
def antworten() -> np.ndarray:
    """Gewählte Antwort je Frage. Rechts aufgefüllt, das stört ein kausales Modell nicht."""
    aus = np.zeros((len(ids), 4))
    for s in range(0, len(folge), 16):
        teil = folge[s:s + 16]
        lang = torch.tensor([len(ids[i]) for i in teil], device="cuda")
        t = torch.zeros(len(teil), int(lang.max()), dtype=torch.long, device="cuda")
        for j, i in enumerate(teil):
            t[j, :len(ids[i])] = torch.tensor(ids[i])
        with torch.autocast("cuda", torch.float16):
            h = modell.model(t, use_cache=False).last_hidden_state
        aus[teil] = modell.lm_head(h[torch.arange(len(teil)), lang - 1].float())[:, buchstaben].log_softmax(-1).cpu().numpy()
    aus = aus.reshape(-1, 4, 4)  # Frage, Drehung, Buchstabe
    je_antwort = np.stack([[aus[:, d, (i + d) % 4] for d in range(4)] for i in range(4)])  # Antwort, Drehung, Frage
    return je_antwort.mean(1).argmax(0)


tok.padding_side = "left"
auftrag = tok([vorlage(t) for t in auftraege], return_tensors="pt", padding=True).to("cuda")


@torch.inference_mode()
def schreibe() -> np.ndarray:
    with torch.autocast("cuda", torch.float16):
        aus = modell.generate(**auftrag, max_new_tokens=NEU, min_new_tokens=NEU, do_sample=False, temperature=None, top_p=None, top_k=None)
    return aus[:, auftrag["input_ids"].shape[1]:].cpu().numpy()


richtig = np.array([f["richtig"] for f in fragen])
messer.setze(np.full(len(bank), -1))
original = antworten()
text = schreibe()


def pruefe():
    m, w, t = messer.masse(alle=True), antworten(), schreibe()
    gleich = np.cumprod(t == text, 1).sum(1)  # so viele Token, bis der Text vom Original abweicht
    return {"masse": m, "richtig": (w == richtig).astype(float), "wie_original": (w == original).astype(float), "gleich": gleich.astype(float)}


def diff(v, basis, prozent=False):
    d = (v - basis) / (basis.mean() if prozent else 1)
    return d.mean(), d.std(ddof=1) / np.sqrt(len(d))


saetze = list(dict.fromkeys(satz))
print("Original richtig:", ", ".join(f"{s} {(original == richtig)[satz == s].mean():.1%}" for s in saetze), flush=True)
messer.setze(start)
null = pruefe()
print("Additives Optimum:", ", ".join(f"{n} {v:.4f}" for n, v in zip(MASSE, null["masse"].mean(0))),
      "|", ", ".join(f"{s} {null['richtig'][satz == s].mean():.1%} richtig" for s in saetze),
      f"| Antwort wie Original {null['wie_original'].mean():.1%} | {null['gleich'].mean():.1f} gleiche Token\n", flush=True)

quellen = {"llama.cpp": None}
for muster in ("ga/lokal_3.0_*_n1200", "ga/hybrid_3.0_*_n1200", "wechsel/*_3.0_*"):
    quellen |= {str(f.relative_to("ergebnisse").with_suffix("")): f for f in sorted(Path("ergebnisse").glob(muster + ".json"))}
if a.dateien:
    quellen = {Path(d).stem: Path(d) for d in a.dateien}
roh = {"additives Optimum": null}
for name, f in list(quellen.items())[:a.nur]:
    if f is None or f.suffix == ".gguf":
        messer.setze_gguf(lade_gguf(f or f"modelle/basis_unsloth/ziel_{BPW}.gguf"))
    else:
        messer.setze([int(c) for c in json.loads(f.read_text())["gene"]])
    e = roh[name] = pruefe()
    print(name)
    print("   Text:    ", ", ".join("{} {:+.1%} ± {:.1%}".format(n, *diff(e["masse"][:, i], null["masse"][:, i], True)) for i, n in enumerate(MASSE)))
    print("   KL:      ", ", ".join(f"{n} {v:+.1%}" for n, v in zip(BEREICHE, e["masse"][:, 0].reshape(4, -1).mean(1) / null["masse"][:, 0].reshape(4, -1).mean(1) - 1)))
    print("   Aufgaben:", ", ".join("{} {:.1%} ({:+.1%} ± {:.1%})".format(s, e["richtig"][satz == s].mean(), *diff(e["richtig"][satz == s], null["richtig"][satz == s])) for s in saetze),
          "| wie Original {:+.1%} ± {:.1%}".format(*diff(e["wie_original"], null["wie_original"])),
          "| gleiche Token {:+.1f} ± {:.1f}".format(*diff(e["gleich"], null["gleich"])), flush=True)
if a.ziel or (a.nur is None and a.fragen is None):
    np.savez_compressed(a.ziel or "ergebnisse/schiedsrichter_dateien.npz" if a.ziel or a.dateien else "ergebnisse/schiedsrichter.npz", namen=np.array(list(roh)), bereiche=np.array(BEREICHE), satz=satz,
                        **{k: np.stack([r[k] for r in roh.values()]).astype(np.float32) for k in null})
