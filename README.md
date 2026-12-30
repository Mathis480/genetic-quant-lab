# genetic-quant-lab

Which tensor of a language model deserves how many bits? This lab searches for the best mix of GGUF formats at a
fixed file size, scoring candidates by running the whole mixed model instead of adding up per-tensor estimates.

**[Interactive guide](https://mathis480.github.io/genetic-quant-lab/)** ([deutsch](https://mathis480.github.io/genetic-quant-lab/de.html)): change the bits of all 197 tensors yourself
and see how encoding, fitness and repair work.

A hobby and learning project, written together with Claude. Code comments are in German.

## The problem

- **Individual:** 197 digits, one per tensor of Qwen3-0.6B. 0 is IQ2_XXS, 9 is Q8_0.
- **Fitness:** mean KL divergence from the original model on fixed text (lower is better).
- **Constraint:** file size. Children that are too large get repaired, there is no penalty term.

## Results so far

### Fair duel at equal file size (2026-12-30)

Same weights, same importance matrix (Unsloth's own), unseen text from Wikipedia, chat, code and German. "Ours" is the
exact optimum of the additive model, before any search. Mean KL divergence:

| Size of | MB | Unsloth | llama.cpp `--target-size` | ours | ours vs llama.cpp |
|---|---|---|---|---|---|
| UD-IQ2_M | 268.7 | 0.9684 | 0.3385 | 0.3408 | +0.7 % ± 1.8 |
| UD-Q2_K_XL | 301.7 | 0.7228 | 0.1950 | 0.1834 | -5.9 % ± 3.5 |
| UD-Q3_K_XL | 356.6 | 0.1842 | 0.0701 | 0.0652 | -6.9 % ± 2.0 |
| Q4_K_M | 396.7 | 0.0641 | 0.0365 | 0.0338 | -7.4 % ± 1.9 |
| UD-Q4_K_XL | 405.4 | 0.0535 | 0.0310 | 0.0290 | -6.5 % ± 1.8 |

- Rebuilding Unsloth's recipes from our tensors gives exactly their scores, so the gap comes from the bit allocation.
- Our 268.7 MB mix as a real GGUF, measured with `llama-perplexity` (4 chunks): 0.518 vs 1.415 on German,
  0.197 vs 0.657 on code.
- **Read this with care.** Unsloth keeps the embedding at Q5_K or Q6_K. It holds 26 % of this tiny model but far less of
  a large one, so the gap will probably shrink there. llama.cpp beats Unsloth here just as clearly.
- llama.cpp measured tensor sensitivity on 3 text chunks, we used 16.

### Genetic algorithm

Three bits per weight, same start (the additive optimum), same number of measurements, two seeds each. Change in KL
divergence against the start, ± is the standard error over 32 paired chunks of unseen text:

| Search | Measurements | Search text | Unseen text |
|---|---|---|---|
| GA, random repair | 400 | -7.1 % / -4.9 % | -0.5 % ± 0.8 / -0.2 % ± 1.1 |
| GA, exact repair | 400 | -6.1 % / -6.8 % | -1.2 % ± 0.9 / -1.2 % ± 1.0 |
| Local search | 400 | -10.0 % / -8.7 % | -3.9 % ± 1.0 / -1.8 % ± 1.1 |
| Hybrid (GA + local search) | 1200 | -11.8 % / -11.0 % | -4.9 % ± 0.9 / -1.6 % ± 0.8 |
| Local search | 1200 | -15.7 % / -12.8 % | **-6.6 % ± 1.1** / -2.6 % ± 1.1 |

- **Plain local search wins so far**, in both seeds and at every budget tested. Two seeds are few.
- **Most of the gain is overfitting** to the 16 search chunks: 58 to 96 % of it is gone on unseen text.
- The hybrid improves smoothly. It makes about 80 % of its progress in the first half and still creeps on after
  29 generations. The population does not collapse (10 to 37 of 197 genes differ between individuals).
- **A weak recurring pattern:** all four long runs give the `attn_k` tensors more bits (+0.29 to +0.50 steps on average,
  random swaps without selection stay below +0.25). As a blanket rule, one step up for every `attn_k`, it gains nothing
  (-0.1 % ± 0.7), so it depends on which layers are raised, or it is fitted to the shared search text.
- llama.cpp at the same size is 19.7 % ± 2.3 worse than the additive optimum here. It measured on 3 chunks, we used 16.

### Mixed fitness on changing text (in progress)

The fitness now combines mean KL, KL of the worst 5 % of positions and flips (the original gives a token at least 50 %, the
quantized model picks another one), each relative to the start, per domain, plus half the worst domain. Every round uses
different text and re-measures all survivors. Change on 64 chunks set aside for the final pick, first results:

| Search | Seed 1 | Seed 2 |
|---|---|---|
| Local search | +7.3 % (worse) | +9.6 % (worse) |
| Hybrid | -0.3 % | running |
| Hybrid with lexicase selection | -1.9 % | running |

These chunks come from the search pool, so this is not a test on unseen text yet. Local search on *fixed* text (table above)
may still be the best method. `09_schiedsrichter.py` will decide on unseen text.

### Speed: smaller is not always faster

Qwen3-0.6B with one format everywhere, Ryzen 5 7600X, 4 threads, `llama-bench`, measured next to a running GPU job:

| Format | Size | Generation (tokens/s) |
|---|---|---|
| Q2_K | 196 MB | 189 |
| Q3_K | 256 MB | 144 |
| IQ3_S | 256 MB | 70 |
| IQ4_XS | 317 MB | 126 |
| Q4_K | 336 MB | 128 |

- Q3_K and IQ3_S have the same size, but Q3_K generates twice as fast. Below 4 bits our search has only used IQ formats so far.
- Generation time adds up per tensor: five mixed models were predicted within 2 to 9 % from the uniform ones. Prompt speed was not.
- `--repack 0` raises prompt speed from 508 to 1000 tokens/s (Q2_K) and from 733 to 1099 (Q4_K everywhere) on this machine.
  Q4_K_M, Q3_K and Q8_0 do not change. The cause is not yet known.

### Do errors add up?

Mostly. Near the additive optimum, the rank correlation between predicted and measured KL is 0.92 at 4.5 bits per
weight, 0.83 at 3.5 and 0.77 at 3.0 (six formats, Wikipedia text). Interactions matter more the fewer bits there are.

## Limits

One very small model so far. KL divergence measures closeness to the original, not the quality of answers.

## Run it

Needs an NVIDIA card (12 GB VRAM for the final tests), `uv`, `gcc` and about 40 GB of disk. llama.cpp is pinned and
built for the CPU.

    ./scripts/1_setup.sh                    # environment, llama.cpp, model, texts
    ./scripts/2_vorbereiten.sh              # importance matrix, model in six formats
    ./scripts/3_vergleichsmodelle.sh        # llama.cpp --target-size baselines
    ./scripts/4_unsloth_bausteine.sh        # ten formats with Unsloth's importance matrix, mixed texts
    ./scripts/5_llamacpp_gleiche_zutaten.sh # llama.cpp with the same ingredients
    uv run python scripts/aufgaben_holen.py  # questions for the final comparison
    uv run pytest

| Experiment | Question |
|---|---|
| `01_additivitaet.py` | Does the sum of single-tensor errors predict the measured KL? |
| `02_vergleich.py` | Six formats against llama.cpp and ready-made quants on unseen text |
| `03_lokale_suche.py` | What does plain swapping achieve? |
| `04_gegen_unsloth.py` | The fair duel above |
| `05_ga.py` | Genetic algorithm (two repair methods, hybrid) against local search |
| `06_ga_endtest.py` | Its results on unseen text |
| `07_muster.py` | Do the solutions share a pattern beyond chance? |
| `08_wechsel.py` | Mixed fitness on changing text: local search, hybrid, lexicase |
| `09_schiedsrichter.py` | All solutions on unseen text, questions and free writing |
| `10_tempo_vorhersage.py` | Does generation time add up per tensor? |

## Rules for fair comparisons

- Calibration, search and test texts are separate. Nothing is ever tuned on the test text.
- Every search gets the same number of measurements, and differences are paired per text chunk.
- The bar is llama.cpp and local search, not Unsloth.

## Where this is going

Mixture-of-experts models, above all [Qwen4-35B-A3B](moe/README.md): 10,240 experts that may not all need the same precision.

## Checks on the measurement

- The BF16 GGUF holds bit-identical weights to Qwen's original (`scripts/original_pruefen.py`).
- Q4_K on 8 chunks: 0.0934 here, 0.0935 in `llama-perplexity` with the same weights as F32. Real Q4_K on the CPU gives
  0.1008, because llama.cpp quantizes activations there too.

Code under the [MIT license](LICENSE). Models and texts are downloaded from their original sources and are not included.
