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

### Mixed fitness on changing text

The fitness combined mean KL, KL of the worst 5 % of positions and flips, per domain, on text that changes every round.
KL on 192 unseen chunks against the additive optimum:

| Search | Seed 1 | Seed 2 |
|---|---|---|
| Local search, fixed text | **-4.9 % ± 0.5** | -2.2 % ± 0.5 |
| Hybrid, fixed text | -3.0 % ± 0.5 | -1.5 % ± 0.5 |
| Staged selection after EvoPress, changing text | -2.4 % | not run |
| Hybrid with lexicase selection, changing text | -1.3 % ± 0.5 | -1.5 % ± 0.4 |
| Hybrid, changing text | -0.4 % ± 0.3 | -0.6 % ± 0.3 |
| Local search, changing text | +7.1 % ± 0.7 | +9.5 % ± 0.7 |

**None of this shows up in answers.** On 950 multiple-choice questions, twelve of these mixes, llama.cpp's included, are
statistically hard to tell apart (differences of -3.4 to +1.6 points, ± 1.6), although their KL spans almost 25 %.

### A mix per device: fast, but not good enough yet

`12_geraete.py` solves "least damage within a size and a minimum speed" exactly, from a damage table (once per model) and
a one-minute speed test (once per device). Real 230 MB files against llama.cpp's `--target-size`:

| Mix | KL, unseen text | Generation, Ryzen 7600X / 7700X | Correct answers |
|---|---|---|---|
| llama.cpp | reference | 97 / 103 tokens/s | 52.0 % |
| size only | -17.6 % ± 0.9 | 87 / 91 | 53.4 % (+1.4 ± 1.6) |
| 1.3x target | -6.4 % ± 1.1 | 115 / 123 | **42.2 % (-9.8 ± 1.9)** |
| 1.5x target | +1.0 % ± 1.1 | 134 / 144 | **38.8 % (-13.2 ± 2.0)** |

- **Equal KL does not mean equal answers.** The fast mixes match llama.cpp on KL and clearly lose on questions. Average KL
  on running text is not a sufficient fitness for this trade-off.
- The best format depends on the device. On an RTX 3060 (CUDA), Q2_K generates 74 % faster than IQ3_XXS, on an RX 7800 XT
  (Vulkan) both are equally fast. All mixes run at about the same speed on the RX 7800 XT.
- Questions are asked in all four answer orders. Before that fix, 3-bit models mostly picked "A" and the scores were useless.

### Answers break through interactions

A second fitness counts how often a mix answers differently from the original, on 256 training questions that are not in
the final test, each asked in all four answer orders. Usable mixes: 29 to 36 %. The broken fast ones and one test variant:
41 to 58 %.

Swapping one part at a time from the good 230 MB file to the fastest mix changes almost nothing (-4 to +7 points, ± 3).
Swapping everything adds **26 points ± 5**. KL on text adds up over the same parts (+0.22 predicted, +0.25 measured).
So an additive model with an exact solver is fine for KL, but it cannot see this failure.

### Last test of the search: same answers, 1.3x generation, slower reading

Criteria were committed before the runs (`22_letzter_test.py`): one candidate from two seeds, no larger than llama.cpp's
229.7 MB file, at least 1.3x as fast, and at most 2 points fewer correct answers on all 1900 questions, without a
statistically clear deficit. The search evolves weights per layer, tensor type and format. An exact solver turns them into a
valid mix, and real answers are part of the fitness.

| Mix, all 229.7 MB | Generation | Reading prompts | Correct answers | KL, unseen text |
|---|---|---|---|---|
| llama.cpp `--target-size` | 103 tokens/s | 1124 tokens/s | 51.8 % | reference |
| Exact solver, no search | 1.304x | 0.78x | **40.8 % (-10.9 ± 1.4)** | +1.5 % ± 0.9 |
| **Search** | **1.297x** | **0.785x** | **52.4 % (+0.6 ± 1.3)** | -4.9 % ± 0.7 |

Ryzen 5 7600X, 4 threads, three alternating rounds of five repetitions.

- **Formally failed:** 1.297x is just below the required 1.3x. We did not measure again until it fit.
- **The search does repair the answers.** With the same size and speed, it recovers the 11 points that the additive model loses.
- **Reading prompts is 21 % slower.** The criteria did not cover this. With long prompts and short answers the mix is slower overall.
- One small model, one processor. As agreed beforehand, this closes the work on bit allocation.

### Expert usage in a small MoE

OLMoE-1B-7B (64 experts per layer, 8 per token), 96 chunks. Share of expert calls that hit the GPU if only part of the
experts fits there. Layer-wise offloading gives a hit rate equal to that share:

| Experts on the GPU | 25 % | 50 % | 75 % |
|---|---|---|---|
| Most used, mixed text | 40 % | 65 % | 86 % |
| Most used, chosen on German for German | 59 % | 82 % | 95 % |
| Most used, chosen on code for code | 72 % | 90 % | 98 % |
| Chosen on the other domains, used for code | 19 % | 37 % | 56 % |
| Most recently used (cache) | 59 % | 81 % | 94 % |

Experts specialize by domain. A fixed choice helps only if it fits the actual use. These are hit rates, not speeds: a real
cache also has to move experts over PCIe.

### Expert cache: measured speed

llama.cpp already has an expert cache (`--moe-cache-mib`). OLMoE-1B-7B on an RTX 3060 and Ryzen 5 7600X, generation in
tokens/s, harmonic mean over four domains, 256 tokens each, second pass, one run per setting. The "25 %" and "50 %" budgets
are 930 and 1860 MiB for experts. Everything on the GPU: 311 (Q4_K_M).

| | Experts on CPU | 25 % | 50 % |
|---|---|---|---|
| Q4_K_M, whole layers on the GPU | 88 | 109 | 140 |
| Q4_K_M, cache, CPU computes half of the misses | | 127 | 176 |
| Q3_K_M, same cache | 106 | 156 | 217 |
| Q2_K, same cache | 132 | 210 | 285 |

At the same quality and memory the cache gives 1.17x to 1.26x over whole layers, far below what the hit rates suggested.

**Coarser formats for rarely used experts do not pay off here.** KL on 24 unseen chunks, only the experts are replaced:

| Experts | Size | KL |
|---|---|---|
| Q4_K_M | 3720 MiB | 0.037 |
| **Q3_K_M everywhere** | 2928 MiB | **0.098** |
| Rarest half in Q2_K, rest Q4_K_M | 2972 MiB | 0.122 |
| Random half in Q2_K | 2972 MiB | 0.175 |
| Most used half in Q2_K | 2972 MiB | 0.242 |
| Q2_K everywhere | 2224 MiB | 0.303 |

Choosing by usage clearly beats choosing at random, but plain 3 bit at the same size is better (by 0.024 ± 0.006). A replay of
the recorded expert choices puts the mix at about the same speed as Q3_K_M. So we did not build it into the engine.
Not tested: files made with an importance matrix, and other pairs of formats.

### Expert cache on a large MoE

Qwen4-35B-A3B (Balanced v3) in Strata, 262k context setup, same RTX 3060. One run per setting, 320 tokens on each of four domains
after a warm-up round. Strata needs the cache for its multi-token drafting, so "almost none" stands in for "off".

| Experts cached (of 10240) | Hit rate | Generation (tokens/s) | VRAM in use |
|---|---|---|---|
| 64 (almost none) | 13 to 18 % | 43.9 | 8095 MiB |
| 1400 | 60 to 71 % | 56.1 | 9087 MiB |
| 2802 (automatic) | 63 to 74 % | 59.8 | 11407 MiB |

The full cache gives 1.36x. Half of it already gives 1.28x.

Same model with 128k context on two machines (Strata's own settings for each card, same texts):

| | RTX 3060 12 GB, Ryzen 5 7600X, Linux | RX 7800 XT 16 GB, Ryzen 7 7700X, Windows |
|---|---|---|
| Generation (tokens/s) | 71.0 (one run) | 89.7 and 95.8 (two runs) |
| Reading prompts of 700 to 960 tokens (tokens/s) | 794 to 964 | 653 to 669 (first run) |
| Experts cached | 2865 | 3701 (first run) |

Engine versions differ (0.1.94 and 0.1.99), so part of the gap may come from the software.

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
| `11_schaden_teil.py` | Damage table in parts, on several machines (checked: CUDA and ROCm agree within 0.8 %) |
| `12_geraete.py` | Best mix for a size and a minimum speed, per device |
| `13_echte_dateien.py`, `14_dateien_pruefen.py` | Build these mixes as GGUF and check them on unseen text |
| `15_fragen_fitness.py`, `17_wo_bricht_es.py` | Does a question-based fitness spot broken mixes, and where do they break? |
| `16_experten.py`, `16b_experten_auswertung.py` | How unevenly does a small MoE use its experts? |
| `22_letzter_test.py`, `23_kandidat.py` | Last test: as good as llama.cpp at the same size, but 1.3x as fast? |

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
