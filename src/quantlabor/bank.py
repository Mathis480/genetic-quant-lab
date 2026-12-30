"""Tensorbank: jeder Tensor in jedem Format, zurückgerechnet und sofort austauschbar."""
import json
from pathlib import Path

import numpy as np
import torch
from gguf import GGUFReader
from gguf.quants import dequantize
from safetensors import safe_open
from safetensors.torch import save_file

# Gen g steht für FORMATE[g], aufsteigend nach Größe. Zehn Formate passen in eine Ziffer pro Gen.
SECHS = ("Q2_K", "Q3_K", "Q4_K", "Q5_K", "Q6_K", "Q8_0")
ZEHN = ("IQ2_XXS", "IQ2_XS", "IQ2_S", "IQ3_XXS", "IQ3_S", "IQ4_XS", "Q4_K", "Q5_K", "Q6_K", "Q8_0")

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
    """namen[i] ist Gen i; bytes_[i, f] die Größe und gewicht(i, f) die Werte in formate[f]."""

    def __init__(self, ordner="modelle/rein", formate=SECHS, sortiert=True):
        """sortiert=False erlaubt Formate in beliebiger Reihenfolge. Dann passen nur Verfahren, die nicht stufenweise tauschen."""
        self.formate, ordner = tuple(formate), Path(ordner)
        spalten = [self._spalte(ordner, f) for f in self.formate]
        kopf = spalten[0][0]
        self.namen = list(kopf["bytes"])
        self.bytes_ = np.array([[k["bytes"][n] for k, _ in spalten] for n in self.namen], dtype=np.int64)
        self._werte = [[w[n] for _, w in spalten] for n in self.namen]
        # Kleinstes erlaubtes Gen je Tensor: das Embedding gibt es in IQ2_XXS und IQ2_XS nicht
        erlaubt = np.array([[k["format"][n] == f for (k, _), f in zip(spalten, self.formate)] for n in self.namen])
        self.untergrenze = erlaubt.argmax(1)
        if any(not z[u:].all() for z, u in zip(erlaubt, self.untergrenze)):
            raise ValueError("Formatlücke oberhalb der Untergrenze")
        self.sockel = max(k["sockel"] for k, _ in spalten)  # Normen, Metadaten, Ausrichtung
        self.anzahl = np.array([z[0].numel() for z in self._werte])
        if sortiert and any((np.diff(z[u:]) <= 0).any() for z, u in zip(self.bytes_, self.untergrenze)):
            raise ValueError("Formate müssen nach Größe aufsteigend sortiert sein")

    @staticmethod
    def _spalte(ordner, fmt):
        """Ein Format laden. Zurückrechnen ist langsam, deshalb liegt das Ergebnis als float16 daneben.

        float16 halbiert den Platz; der Rundungsfehler liegt weit unter dem von Q8_0.
        """
        quelle, datei = ordner / f"{fmt}.gguf", ordner / f"{fmt}.safetensors"
        stand = str(quelle.stat().st_mtime_ns)
        if datei.exists():
            with safe_open(datei, "pt") as st:
                if st.metadata().get("stand") == stand:
                    kopf = json.loads(st.metadata()["kopf"])
                    return kopf, {n: st.get_tensor(n) for n in kopf["bytes"]}
        tensoren = [t for t in GGUFReader(str(quelle)).tensors if t.tensor_type.name != "F32"]
        werte = {t.name: torch.from_numpy(_werte(t).astype(np.float16)) for t in tensoren}
        groessen = {t.name: int(t.n_bytes) for t in tensoren}
        kopf = {"bytes": groessen, "format": {t.name: t.tensor_type.name for t in tensoren}, "sockel": quelle.stat().st_size - sum(groessen.values())}
        temp = datei.with_suffix(".tmp")
        save_file(werte, temp, metadata={"stand": stand, "kopf": json.dumps(kopf)})
        temp.replace(datei)
        return kopf, werte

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
