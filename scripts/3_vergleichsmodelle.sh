#!/usr/bin/env bash
# Messlatte: llama.cpp mit gemessener Tensor-Empfindlichkeit, gleiche Größe wie unsere Budgets.
#   ziel_*    alle Formate von llama.cpp
#   ziel6_*   nur unsere sechs Formate, vergleicht also allein die Verteilung
set -euo pipefail
cd "$(dirname "$0")/.."
BIN=third_party/llama.cpp/build/bin
SRC=modelle/unsloth/Qwen3-0.6B-BF16.gguf
OHNE=IQ1_S,IQ1_M,IQ2_XXS,IQ2_XS,IQ2_S,IQ3_XXS,IQ3_S,IQ4_XS,IQ4_NL,Q4_0,Q4_1,Q5_0,Q5_1,F16,BF16
mkdir -p modelle/basis

baue() { # Name, Bytes, Rest: weitere Optionen
  local ziel=modelle/basis/$1.gguf bytes=$2; shift 2
  [ -f "$ziel" ] && return
  "$BIN/llama-quantize" --imatrix modelle/imatrix.gguf --target-size "$bytes" --target-scoring measured \
    --state-file modelle/basis/scores.state "$@" "$SRC" "$ziel.tmp" 5 > "${ziel%.gguf}.log" 2>&1
  mv "$ziel.tmp" "$ziel"
}
mapfile -t ZEILEN < <(uv run python -c "
from quantlabor.bank import Bank
b = Bank()
for x in (4.5, 3.5, 3.0): print(x, b.budget(x))")
# Der erste Lauf bewertet alle Formate (gut eine Minute) und legt scores.state an.
read -r bpw bytes <<< "${ZEILEN[0]}"; baue "ziel_$bpw" "$bytes"
for z in "${ZEILEN[@]}"; do
  read -r bpw bytes <<< "$z"
  baue "ziel_$bpw" "$bytes" & p1=$!
  baue "ziel6_$bpw" "$bytes" --target-exclude "$OHNE" & p2=$!
  wait $p1; wait $p2
done
ls -l modelle/basis/*.gguf
