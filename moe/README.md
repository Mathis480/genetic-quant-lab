# Next target: Qwen4-35B-A3B

Status: planned, nothing measured yet.

## What we know (from the published config and weight index)

- 114 GB repository. About 41 GB of it is a lookup table (PLE), which leaves roughly 73 GB of model in BF16.
- 40 layers with 256 experts each, 8 active per token. The experts hold about 64 GB, almost 90 % of the 73 GB.
- Experts are stored as two large tensors per layer. One gene per tensor gives 80 genes.

## The idea

If some experts are rarely used, they could be stored much more coarsely than the busy ones: one gene per expert or
group of experts instead of one per layer. GGUF allows only one format per tensor, so this needs changes in the engine.

## Order of work

1. **Measure expert usage.** One pass over mixed text. If all experts are used about equally, the idea is mostly dead.
2. **Practice on a small MoE** that fits into RAM, for example OLMoE-1B-7B.
3. **Layer-wise fitness.** 73 GB do not fit into 61 GB of RAM. Load one layer at a time from SSD and run a whole
   generation of candidates through it before loading the next one.
4. **Search at 16 to 18 GB.** Existing packs cover about 11.5 GB and 24.9 GB. The larger one was trained with
   quantization in mind, so bit allocation alone will hardly beat it at its own size.
