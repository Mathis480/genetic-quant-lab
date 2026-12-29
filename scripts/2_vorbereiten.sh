#!/usr/bin/env bash
# Importance Matrix samt dKL-Probes, dann das Modell einmal komplett in jedem Format quantisieren.
set -euo pipefail
cd "$(dirname "$0")/.."
BIN=third_party/llama.cpp/build/bin
SRC=modelle/unsloth/Qwen3-0.6B-BF16.gguf
uv run python scripts/original_pruefen.py

if [ ! -f modelle/imatrix.gguf ]; then
  "$BIN/llama-imatrix" -m "$SRC" -f daten/kalibrierung.txt --chunks 200 --no-ppl \
    --dkl-probe -o modelle/imatrix.tmp.gguf
  mv modelle/imatrix.tmp.gguf modelle/imatrix.gguf
fi
mkdir -p modelle/rein
for f in Q2_K Q3_K Q4_K Q5_K Q6_K Q8_0; do
  ziel=modelle/rein/$f.gguf
  [ -f "$ziel" ] && continue
  # Q3_K/Q4_K/Q5_K sind Tensorformate, der Dateityp heißt dort *_S. --pure hält alles einheitlich.
  case $f in Q3_K|Q4_K|Q5_K) typ=${f}_S ;; *) typ=$f ;; esac
  "$BIN/llama-quantize" --pure --imatrix modelle/imatrix.gguf "$SRC" "$ziel.tmp" "$typ" 10
  mv "$ziel.tmp" "$ziel"
done
