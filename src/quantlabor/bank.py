"""Tensorbank: jeder Tensor in jedem Format, zurückgerechnet und sofort austauschbar."""
import json
from pathlib import Path

import numpy as np
import torch
from gguf import GGUFReader
from gguf.quants import dequantize
from safetensors import safe_open
from safetensors.torch import save_file

FORMATE = ("Q2_K", "Q3_K", "Q4_K", "Q5_K", "Q6_K", "Q8_0")

_TEILE = {
    "attn_q": "self_attn.q_proj", "attn_k": "self_attn.k_proj", "attn_v": "self_attn.v_proj",
    "attn_output": "self_attn.o_proj", "attn_q_norm": "self_attn.q_norm", "attn_k_norm": "self_attn.k_norm",
    "ffn_gate": "mlp.gate_proj", "ffn_up": "mlp.up_proj", "ffn_down": "mlp.down_proj",
    "attn_norm": "input_layernorm", "ffn_norm": "post_attention_layernorm",
}


def hf_name(gguf_name: str) -> str:
    """GGUF-Tensorname -> Name im Hugging-Face-Modell (Qwen3)."""
    fest = {"token_embd.weight": "model.embed_tokens.weight", "output_norm.weight": "model.norm.weight",
            "output.weight": "lm_head.weight"}
    if gguf_name in fest:
        return fest[gguf_name]
    _, schicht, teil, endung = gguf_name.split(".")
    return f"model.layers.{schicht}.{_TEILE[teil]}.{endung}"


def _werte(t) -> np.ndarray:
    """Zurückgerechnete Werte eines GGUF-Tensors, ohne angehängte Einser-Dimensionen."""
    dims = [int(d) for d in t.shape]
    while len(dims) > 1 and dims[-1] == 1:
        dims.pop()
    return dequantize(t.data, t.tensor_type).reshape(dims[::-1])


def lade_gguf(pfad) -> dict[str, tuple[str, torch.Tensor]]:
    """Alle Tensoren einer GGUF-Datei als (Format, float32-Tensor)."""
    aus = {}
    for t in GGUFReader(str(pfad)).tensors:
        aus[t.name] = (t.tensor_type.name, torch.from_numpy(np.array(_werte(t), dtype=np.float32)))
    return aus


class Bank:
    """namen[i] ist Gen i; bytes_[i, f] die Größe und gewicht(i, f) die Werte in FORMATE[f]."""

    def __init__(self, ordner="modelle/rein"):
        ordner = Path(ordner)
        datei = ordner / "bank.safetensors"
        stand = str([(ordner / f"{f}.gguf").stat().st_mtime_ns for f in FORMATE])
        if not self._aktuell(datei, stand):
            self._baue(ordner, datei, stand)
        with safe_open(datei, "pt") as st:
            kopf = json.loads(st.metadata()["kopf"])
            self._werte = [[st.get_tensor(f"{n}|{f}") for f in FORMATE] for n in kopf["namen"]]
        self.namen = kopf["namen"]
        self.bytes_ = np.array(kopf["bytes"], dtype=np.int64)
        self.sockel = kopf["sockel"]
        self.anzahl = np.array([z[0].numel() for z in self._werte])

    @staticmethod
    def _aktuell(datei, stand) -> bool:
        if not datei.exists():
            return False
        with safe_open(datei, "pt") as st:
            return st.metadata().get("stand") == stand

    @staticmethod
    def _baue(ordner, datei, stand):
        """GGUF lesen und zurückrechnen dauert fast eine Minute, deshalb einmal ablegen (rund 7 GB).

        float16 halbiert den Platz; der Rundungsfehler liegt weit unter dem von Q8_0.
        """
        tabellen = [{t.name: t for t in GGUFReader(str(ordner / f"{f}.gguf")).tensors} for f in FORMATE]
        namen = [n for n, t in tabellen[0].items() if t.tensor_type.name == FORMATE[0]]
        werte = {}
        for n in namen:
            for f, fmt in enumerate(FORMATE):
                t = tabellen[f][n]
                if t.tensor_type.name != fmt:
                    raise ValueError(f"{n}: {t.tensor_type.name} statt {fmt}")
                werte[f"{n}|{fmt}"] = torch.from_numpy(_werte(t).astype(np.float16))
        groessen = [[int(tab[n].n_bytes) for tab in tabellen] for n in namen]
        # Sockel = Rest der Datei: Normen, Metadaten, Ausrichtung
        sockel = (ordner / f"{FORMATE[2]}.gguf").stat().st_size - sum(z[2] for z in groessen)
        kopf = json.dumps({"namen": namen, "bytes": groessen, "sockel": sockel})
        temp = datei.with_suffix(".tmp")
        save_file(werte, temp, metadata={"stand": stand, "kopf": kopf})
        temp.replace(datei)

    def __len__(self):
        return len(self.namen)

    def gewicht(self, i: int, f: int) -> torch.Tensor:
        return self._werte[i][f]

    def groesse(self, x) -> int:
        """Dateigröße in Bytes für den Genvektor x."""
        return self.sockel + int(self.bytes_[np.arange(len(self)), np.asarray(x)].sum())

    def bpw(self, x) -> float:
        return 8 * (self.groesse(x) - self.sockel) / int(self.anzahl.sum())

    def budget(self, bpw: float) -> int:
        return self.sockel + int(bpw * int(self.anzahl.sum()) / 8)
