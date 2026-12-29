"""Gemeinsamer Aufbau für Experimente: Bank, Messer und die gemessene Schadenstabelle."""
from pathlib import Path

import numpy as np

from .bank import FORMATE, Bank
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
    s = np.zeros((len(bank), len(FORMATE)))
    for i in range(len(bank)):
        for f in range(len(FORMATE)):
            x = np.full(len(bank), -1)
            x[i] = f
            s[i, f] = messer.kld(x)
        if i % 20 == 0:
            print(f"  Schadenstabelle {i}/{len(bank)}", flush=True)
    datei.parent.mkdir(exist_ok=True)
    np.savez(datei, schaden=s, namen=np.array(bank.namen), formate=np.array(FORMATE), kennung=kennung)
    return s
