#!/usr/bin/env bash
# llama.cpp verteilt selbst: Unsloths Importance Matrix, Probes auf unserem Suchtext, Größen wie Unsloth.
set -euo pipefail
cd "$(dirname "$0")/.."
BIN=third_party/llama.cpp/build/bin
SRC=modelle/unsloth/Qwen3-0.6B-BF16.gguf
Z=modelle/basis_unsloth
mkdir -p "$Z"
if [ ! -f "$Z/imatrix.gguf" ]; then
  # Ein Textstück je Bereich, etwas großzügig geschnitten
  for b in wiki chat code deutsch; do head -c 1900 "daten/mix_suche_$b.txt" | iconv -c -t utf-8; echo; done > "$Z/probe.txt"
  "$BIN/llama-imatrix" -m "$SRC" -f "$Z/probe.txt" --in-file modelle/unsloth/imatrix_unsloth.dat \
    --dkl-probe --probe-chunks 3 -t 8 -o "$Z/imatrix.tmp.gguf" > "$Z/probe.log" 2>&1
  mv "$Z/imatrix.tmp.gguf" "$Z/imatrix.gguf"
fi
for n in UD-IQ2_M UD-Q2_K_XL UD-Q3_K_XL Q4_K_M UD-Q4_K_XL; do
  [ -f "$Z/$n.gguf" ] && continue
  "$BIN/llama-quantize" --imatrix "$Z/imatrix.gguf" --target-size "$(stat -c %s "modelle/unsloth/Qwen3-0.6B-$n.gguf")" \
    --target-scoring measured --state-file "$Z/scores.state" "$SRC" "$Z/$n.tmp" 8 > "$Z/$n.log" 2>&1
  mv "$Z/$n.tmp" "$Z/$n.gguf"
done
ls -l "$Z"/*.gguf
