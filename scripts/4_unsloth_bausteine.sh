#!/usr/bin/env bash
# Dieselben Bausteine wie Unsloth: deren Importance Matrix, unser Zehner-Satz an Formaten,
# dazu Q2_K und Q3_K, die auf dem Prozessor deutlich schneller sind als IQ-Formate gleicher Größe.
set -euo pipefail
cd "$(dirname "$0")/.."
BIN=third_party/llama.cpp/build/bin
SRC=modelle/unsloth/Qwen3-0.6B-BF16.gguf
uv run hf download unsloth/Qwen3-0.6B-GGUF Qwen3-0.6B-UD-Q3_K_XL.gguf --local-dir modelle/unsloth
uv run python scripts/mix_holen.py
mkdir -p modelle/rein_unsloth
for f in IQ2_XXS IQ2_XS IQ2_S IQ3_XXS IQ3_S IQ4_XS Q4_K Q5_K Q6_K Q8_0 Q2_K Q3_K; do
  ziel=modelle/rein_unsloth/$f.gguf
  [ -f "$ziel" ] && continue
  # Dateitypen heißen teils anders als das Tensorformat, das sie benutzen
  case $f in Q3_K|Q4_K|Q5_K) typ=${f}_S ;; IQ2_S) typ=IQ2_M ;; *) typ=$f ;; esac
  # Fürs Embedding gibt es keine Gewichtung, die beiden kleinsten Formate verlangen aber eine.
  extra=(); case $f in IQ2_XXS|IQ2_XS) extra=(--token-embedding-type iq2_s) ;; esac
  "$BIN/llama-quantize" --pure "${extra[@]}" --imatrix modelle/unsloth/imatrix_unsloth.dat "$SRC" "$ziel.tmp" "$typ" 11 > "$ziel.log" 2>&1
  mv "$ziel.tmp" "$ziel"
done
