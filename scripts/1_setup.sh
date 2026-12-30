#!/usr/bin/env bash
# Umgebung, llama.cpp (fester Commit, CPU-Build), Modell, Vergleichsquants und Texte holen.
set -euo pipefail
cd "$(dirname "$0")/.."
LLAMA_COMMIT=$(cat scripts/llama_commit.txt)

uv sync
if [ ! -d third_party/llama.cpp/.git ]; then
  git init -q third_party/llama.cpp
  git -C third_party/llama.cpp remote add origin https://github.com/ggml-org/llama.cpp
fi
git -C third_party/llama.cpp fetch -q --depth 1 origin "$LLAMA_COMMIT"
git -C third_party/llama.cpp checkout -q FETCH_HEAD
# Nur CPU: Suche und Messung laufen in PyTorch auf der GPU, llama.cpp quantisiert und prüft gegen.
uv run cmake -S third_party/llama.cpp -B third_party/llama.cpp/build -G Ninja \
  -DCMAKE_MAKE_PROGRAM="$PWD/.venv/bin/ninja" -DCMAKE_BUILD_TYPE=Release -DLLAMA_CURL=OFF
uv run cmake --build third_party/llama.cpp/build -j 10 \
  --target llama-quantize llama-imatrix llama-perplexity llama-bench

uv run hf download Qwen/Qwen3-0.6B --local-dir modelle/original
uv run hf download unsloth/Qwen3-0.6B-GGUF Qwen3-0.6B-BF16.gguf imatrix_unsloth.dat \
  Qwen3-0.6B-Q4_K_M.gguf Qwen3-0.6B-UD-Q4_K_XL.gguf Qwen3-0.6B-UD-IQ2_M.gguf \
  Qwen3-0.6B-UD-Q2_K_XL.gguf Qwen3-0.6B-Q3_K_M.gguf --local-dir modelle/unsloth
uv run python scripts/texte_holen.py
