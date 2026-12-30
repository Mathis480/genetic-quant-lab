"""Gemeinsamer Aufbau für Experimente: Bank, Messer und die gemessene Schadenstabelle."""
from pathlib import Path

import numpy as np
import torch

from .bank import Bank
from .messung import Messer, stuecke

SUCH_STUECKE = 8


def lade(anzahl=SUCH_STUECKE, text="daten/suche.txt"):
    bank = Bank()
    return bank, Messer(bank, stuecke(text, anzahl))


def schadenstabelle(bank, messer, datei="ergebnisse/schaden.npz") -> np.ndarray:
    """schaden[i, f]: KLD, wenn allein Tensor i im Format f vorliegt. Einmal messen, dann laden."""
    datei = Path(datei)
    kennung = np.array([len(messer.token), int(messer.token.sum())])
    if datei.exists():
        z = np.load(datei)
        if list(z["namen"]) == bank.namen and np.array_equal(z["kennung"], kennung):
            return z["schaden"]
        raise ValueError(f"{datei} gehört zu anderem Text oder anderen Tensoren, bitte löschen")
    s = np.zeros((len(bank), len(bank.formate)))
    for i in range(len(bank)):
        for f in range(len(bank.formate)):
            x = np.full(len(bank), -1)
            x[i] = f
            s[i, f] = messer.kld(x)
        if i % 20 == 0:
            print(f"  Schadenstabelle {i}/{len(bank)}", flush=True)
    datei.parent.mkdir(exist_ok=True)
    np.savez(datei, schaden=s, namen=np.array(bank.namen), formate=np.array(bank.formate), kennung=kennung)
    return s


BEREICHE = ("wiki", "chat", "code", "deutsch")


def mix(teil: str, je_bereich: int) -> torch.Tensor:
    """Gemischter Text, teil ist "suche" oder "end". Reihenfolge wie BEREICHE."""
    return torch.cat([stuecke(f"daten/mix_{teil}_{b}.txt", je_bereich) for b in BEREICHE])
