"""Abstand zum Original genau dort, wo das Modell eine Auswahlfrage beantwortet."""
import numpy as np
import torch


def vorlage(tok, text):
    return tok.apply_chat_template([{"role": "user", "content": text}], tokenize=False, add_generation_prompt=True, enable_thinking=False)


def frage(tok, f, dreh):
    """Antwort i steht bei Buchstabe (i + dreh) % 4."""
    wahl = "\n".join(f"{c}. {f['wahl'][(j - dreh) % 4]}" for j, c in enumerate("ABCD"))
    return tok.encode(vorlage(tok, f'{f["frage"]}\n\n{wahl}\n\nAnswer with the letter only.'))


class Fragenmesser:
    """Misst das im messer gesetzte Modell.

    Stark quantisierte Modelle bevorzugen einen Buchstaben. Deshalb läuft jede Frage in allen vier Reihenfolgen,
    und je Antwort zählt das Mittel. So bleibt übrig, was das Modell über den Inhalt weiß.
    """

    def __init__(self, messer, tok, fragen, batch=64):
        self.messer, self.batch = messer, batch
        self.ids = [frage(tok, f, d) for f in fragen for d in range(4)]
        self.alle = np.arange(len(fragen))
        self.buchstaben = [tok.encode(c)[0] for c in "ABCD"]
        alt = messer.x.copy()
        messer.setze(np.full(len(alt), -1))
        self.referenz = self._antwort(self.alle)

    @torch.inference_mode()
    def _antwort(self, auswahl):
        """Log-Wahrscheinlichkeit je Frage und Antwort, ohne Buchstabenvorliebe. Rechts aufgefüllt."""
        aus, m = [], self.messer.modell
        ids = [self.ids[4 * i + d] for i in auswahl for d in range(4)]
        folge = np.argsort([len(i) for i in ids])
        for s in range(0, len(folge), self.batch):
            teil = [ids[i] for i in folge[s:s + self.batch]]
            lang = torch.tensor([len(t) for t in teil], device="cuda")
            x = torch.zeros(len(teil), int(lang.max()), dtype=torch.long, device="cuda")
            for j, t in enumerate(teil):
                x[j, :len(t)] = torch.tensor(t)
            with torch.autocast("cuda", torch.float16):
                h = m.model(x, use_cache=False).last_hidden_state
            aus.append(m.lm_head(h[torch.arange(len(teil)), lang - 1].float())[:, self.buchstaben])
        roh = torch.empty(len(ids), 4, device="cuda")
        roh[torch.as_tensor(folge, device="cuda")] = torch.log_softmax(torch.cat(aus), -1)
        roh = roh.view(-1, 4, 4)  # Frage, Drehung, Buchstabe
        inhalt = torch.stack([torch.stack([roh[:, d, (i + d) % 4] for d in range(4)]).mean(0) for i in range(4)], 1)
        return torch.log_softmax(inhalt, -1)

    @torch.inference_mode()
    def masse(self, auswahl=None) -> np.ndarray:
        """Je Frage: KL über die vier Antworten, andere Antwort als das Original."""
        auswahl = self.alle if auswahl is None else np.asarray(auswahl)
        q, p = self._antwort(auswahl), self.referenz[torch.as_tensor(auswahl, device="cuda")]
        return torch.stack([(p.exp() * (p - q)).sum(-1), (p.argmax(-1) != q.argmax(-1)).float()], 1).double().cpu().numpy()
