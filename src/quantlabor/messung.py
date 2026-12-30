"""Fitness: mittlere KL-Divergenz des ganzen Modells zum Original.

Gleiches Fenster wie llama-perplexity: Stücke zu 512 Token, gewertet wird die zweite Hälfte
(255 Positionen). Alle Kandidaten sehen denselben Text, Unterschiede sind also gepaart.
"""
import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from .bank import Bank, hf_name

torch.backends.cuda.matmul.allow_tf32 = True

CTX = 512
ERSTE = CTX // 2


def stuecke(textdatei, anzahl: int, ab: int = 0, modell="modelle/original") -> torch.Tensor:
    tok = AutoTokenizer.from_pretrained(modell)
    with open(textdatei, encoding="utf-8") as fh:
        ids = tok(fh.read(), add_special_tokens=False, verbose=False)["input_ids"]
    if len(ids) < (ab + anzahl) * CTX:
        raise ValueError(f"{textdatei} reicht nur für {len(ids) // CTX} Stücke")
    return torch.tensor(ids[ab * CTX:(ab + anzahl) * CTX]).view(anzahl, CTX)


class Messer:
    def __init__(self, bank: Bank | None, token: torch.Tensor, modell="modelle/original", geraet="cuda", batch=4):
        self.bank, self.token, self.batch = bank, token.to(geraet), batch
        self.modell = AutoModelForCausalLM.from_pretrained(modell, dtype=torch.float32).to(geraet).eval()
        self.param = dict(self.modell.named_parameters())
        self.original = {n: p.detach().to("cpu", torch.bfloat16, copy=True) for n, p in self.param.items()}
        self.batches = [slice(a, min(a + batch, len(token))) for a in range(0, len(token), batch)]
        self.x = None if bank is None else np.full(len(bank), -1)  # -1 = Original
        self.schicht = None if bank is None else np.array([int(n.split(".")[1]) if n[:4] == "blk." else 0 for n in bank.namen])
        self.messungen = 0
        self._rechne_original()

    @torch.inference_mode()
    def _rechne_original(self):
        """Original einmal rechnen: Zustände vor jeder Schicht und Log-Wahrscheinlichkeiten."""
        self.zustand, self.referenz = [], []
        for b in self.batches:
            vor = []
            h = self._rumpf(b, merken=vor)
            self.zustand.append(vor)
            self.referenz.append(torch.log_softmax(self.modell.lm_head(h), -1))

    def _rumpf(self, b, ab=0, start=None, merken=None):
        """Zustände der gewerteten Positionen. Mit ab > 0 erst ab dieser Schicht rechnen."""
        m = self.modell.model
        h = m.embed_tokens(self.token[b]) if start is None else start
        pos = m.rotary_emb(h, torch.arange(CTX, device=h.device)[None])
        # float16 im Rumpf halbiert die Zeit und ändert die KLD erst in der 5. Nachkommastelle
        with torch.autocast(h.device.type, torch.float16):
            for schicht in m.layers[ab:]:
                if merken is not None:
                    merken.append(h)
                h = schicht(h, attention_mask=None, position_embeddings=pos)
                h = h[0] if isinstance(h, tuple) else h
        return m.norm(h.float())[:, ERSTE:CTX - 1]

    def _erste_geaenderte(self) -> int:
        """Schichten vor der ersten Änderung liefern dasselbe wie im Original."""
        if self.x is None or (self.x == -2).any():
            return 0
        anders = self.schicht[self.x != -1]
        return int(anders.min()) if len(anders) else 0

    @torch.no_grad()
    def setze(self, x):
        """Nur geänderte Tensoren tauschen. -1 steht für das Original."""
        x = np.asarray(x)
        for i in np.flatnonzero(x != self.x):
            name = hf_name(self.bank.namen[i])
            quelle = self.original[name] if x[i] < 0 else self.bank.gewicht(i, int(x[i]))
            self.param[name].copy_(quelle)
        self.x = x.copy()

    @torch.no_grad()
    def setze_gguf(self, tensoren):
        """Fertiges GGUF laden (Ergebnis von bank.lade_gguf), für Vergleiche mit fremden Quants."""
        for name, (_, werte) in tensoren.items():
            if name == "output.weight":
                raise ValueError("GGUF mit eigenem Ausgabekopf wird nicht unterstützt")
            self.param[hf_name(name)].copy_(werte)
        if self.x is not None:
            self.x[:] = -2  # unbekannt: nächster setze()-Aufruf tauscht alles

    @torch.inference_mode()
    def kld_pro_stueck(self, anzahl: int | None = None) -> np.ndarray:
        """KLD je Textstück für das aktuell gesetzte Modell."""
        n = len(self.token) if anzahl is None else anzahl
        ab = self._erste_geaenderte()
        aus = []
        for b, vor, lp in zip(self.batches, self.zustand, self.referenz):
            if b.start >= n:
                break
            h = self._rumpf(b, ab, vor[ab] if ab else None)
            for p, z in zip(lp, h):
                lq = torch.log_softmax(self.modell.lm_head(z), -1)
                aus.append((p.exp() * (p - lq)).sum(-1).mean())
        self.messungen += 1
        return torch.stack(aus)[:n].double().cpu().numpy()

    def kld(self, x, anzahl: int | None = None) -> float:
        """Die Fitness: Genvektor rein, mittlere KLD raus (kleiner ist besser)."""
        self.setze(x)
        return float(self.kld_pro_stueck(anzahl).mean())


MASSE = ("KL", "KL schlechteste 5 %", "Kipppunkte", "Top-1 anders", "Totalvariation", "Hellinger")
SUCHMASSE = 3  # so viele der MASSE steuern die Suche, der Rest dient nur dem Endtest
SICHER = 0.5  # ab dieser Wahrscheinlichkeit gilt das Original als sicher


class Mehrmesser(Messer):
    """Mehrere Abstandsmaße je Textstück, auf frei wählbaren Stücken aus einem großen Vorrat.

    Vom Original bleiben nur die letzten Zustände im Speicher, seine Wahrscheinlichkeiten entstehen
    beim Messen neu. So passen Hunderte Stücke auf die Karte statt weniger Dutzend.
    """

    @torch.inference_mode()
    def _rechne_original(self):
        self.kopf = self.modell.lm_head.weight.detach().clone()
        self.ende = torch.cat([self._rumpf(b) for b in self.batches])

    @torch.inference_mode()
    def masse(self, auswahl=None, alle=False) -> np.ndarray:
        """Tabelle Stück x Maß für das gesetzte Modell: die drei Suchmaße oder alle MASSE.

        Überall gilt: kleiner ist besser.
        """
        auswahl = np.arange(len(self.token)) if auswahl is None else np.asarray(auswahl)
        aus = []
        for a in range(0, len(auswahl), self.batch):
            b = torch.as_tensor(auswahl[a:a + self.batch], device=self.token.device)
            for z, h in zip(self._rumpf(b), self.ende[b]):
                lp = torch.log_softmax(h @ self.kopf.T, -1)
                lq = torch.log_softmax(self.modell.lm_head(z), -1)
                p, q = lp.exp(), lq.exp()
                kl = (p * (lp - lq)).sum(-1)
                pmax, wahl = p.max(-1)
                anders = q.argmax(-1) != wahl
                werte = [kl.mean(), kl.topk(max(1, round(0.05 * len(kl)))).values.mean(),
                         (anders & (pmax >= SICHER)).float().mean()]
                if alle:
                    werte += [anders.float().mean(), (p - q).abs().sum(-1).mean() / 2,
                              (1 - ((lp + lq) / 2).exp().sum(-1)).clamp(min=0).sqrt().mean()]
                aus.append(torch.stack(werte))
        self.messungen += 1
        return torch.stack(aus).double().cpu().numpy()
