---
license: apache-2.0
license_link: https://ai.google.dev/gemma/docs/gemma_4_license
language:
- en
- ko
- ja
base_model:
- google/gemma-4-26B-A4B-it-qat-q4_0-unquantized
- google/gemma-4-26B-A4B-it-qat-q4_0-gguf
tags:
- gguf
- quantized
- mixed-precision
- moe
- gemma4
- qat
- ptq
library_name: gguf
pipeline_tag: text-generation
---

# Model Card (Draft): Gemma 4 26B A4B — `D36-Hybrid` (`3.627 orig_bpw` GGUF)

> **Draft Notice (Unofficial Gemma 4 Research Derivative):** This model card is staged as a **draft** prior to any approved public release. **No GGUF weights have been uploaded or published to Hugging Face.** This is an unofficial mixed-precision research derivative built from upstream Google Gemma 4 checkpoints, not an official Google release.

[Technical report](https://github.com/Tyoti/gemma4-moe-quantization-research/blob/main/reports/TECHNICAL_REPORT.md)

## 1. Model Overview

**`D36-Hybrid`** (`Gemma4-26B-A4B-D36-Hybrid-pad768.gguf`) is a memory-constrained mixed-precision GGUF quantization of **Google Gemma 4 26B A4B** (`25.8B` total parameters, `128` routed experts / `top-8` active per token) engineered to run **100% offloaded (`31/31` layers) with a 64K F16 KV context allocation on a single 16 GB consumer GPU**.

- **Upstream Base Checkpoints & License:**
  - `google/gemma-4-26B-A4B-it-qat-q4_0-unquantized` (commit `f1e06dc520982d9b9edd76859fdb7ab209449949`, **Apache 2.0**)
  - `google/gemma-4-26B-A4B-it-qat-q4_0-gguf` (commit `d1c082be9cf3c8a514acf63b8761f4b41935842e`, **Apache 2.0**)
- **Quantization Architecture (`Pad-768`):**
  - For each expert, insert 64 zero rows after each `gate_up` half (`[gate; zeros; up; zeros]`) and append 64 zero columns to `down` along its intermediate-input axis before quantization. GGUF metadata sets `gemma4.expert_feed_forward_length = 768`.
  - **`ffn_gate_up_exps` (30 layers):** Encoded to **`Q3_K`** after layerwise LSQ+STE QAT targeting local expert MSE, MoE post-norm MSE, and layer output MSE.
  - **`ffn_down_exps` (30 layers):** Encoded to **`Q2_K`** via imatrix-calibrated **PTQ** from `D36`. In the D36 ablation on Wiki dev, restoring calibrated `down` PTQ while retaining `gate_up` QAT lowered NLL from `6.7386` to `6.6014`. The all-PTQ D36 reference was `6.6306`.
  - **All other tensor payloads** are copied verbatim from `C`, including attention, shared MLP, tied embeddings, norms, routers and `rope_freqs.weight`.

## 2. File Integrity & Supported Runtime

- **Filename:** `Gemma4-26B-A4B-D36-Hybrid-pad768.gguf`
- **File Size:** `11,454,854,176` bytes (`11.455 GB` decimal / `10.668 GiB`)
- **Tensor Payload:** `11,439,029,368` bytes (`3.626668 orig_bpw`). `orig_bpw = 8 × payload bytes / 25,233,142,046` counts against the 658 unpadded text tensors of `C`, including generated RoPE and excluding the separate vision projector. File size adds the GGUF header, metadata and alignment.
- **SHA-256:** `c019baa173ec1a98ad40c29e07ea27ce123cc11f78e5b376e696dac8694102d9`
- **Recorded runtimes.** Native encoding used llama.cpp `b12720` (`33aeb17f8`). Final CUDA generation used the LM Studio packaged llama.cpp backend `2.83.0` with Flash Attention, F16 KV, `temperature=0`, and a non-thinking text chat template.

## 3. Verified Footprint & Evaluation Scope

Measured on a single **NVIDIA RTX 4080 SUPER (`16,376 MiB` VRAM)** (`31/31` GPU layers offloaded):

| Metric | Official `C` (`4.573 bpw`) | `M1` (`3.932 bpw`) | `D36-Hybrid` (`3.627 bpw`) |
|---|---:|---:|---:|
| File Size (GB) | 14.439 | 12.417 | **11.455** (`-20.7%` vs `C`) |
| CUDA Weight Buffer (MiB) | 13,755.42 | 11,826.98 | **10,909.16** (`-918 MiB` vs `M1`) |
| Peak device VRAM, short bench (`8K` / `64K`, MiB) | `15,863` (separate `8K` development run) | `13,768` / `14,901` | **`12,848` / `13,983`** |
| Private Final `ARC-221` / `GSM-300` | — | `212/221` / `291/300` | `207/221` (`Δ -2.3%p [-5.0, +0.5]`, `p=0.18`) / `292/300` (`Δ +0.3%p [-0.7, +1.7]`, `p=1.0`) |
| Private Final NTREX Corpus `chrF` (`112` passages/lang, `224` total) | — | `35.23` / `38.98` | **`35.68`** (`p=0.008`) / **`39.84`** (`p<0.001`) |
| Private Blinded Consensus Pref (`30` passages/lang, *model reviewers, not human*) | — | `13:9` / `11:7` | `9:13` (`8` ties, `p=0.52`) / `7:11` (`12` ties, `p=0.48`) |

`M1` keeps Native-704, re-encodes all 30 `gate_up` tensors to `Q3_K` from Model B BF16 without an imatrix, and retains `C`'s `Q4_0` down and other tensor payloads. Both models allocated `n_ctx = 65,536` with F16 KV and separately completed a `49,127`-token input test. At that setting, short `tg128` was `160.6 / 165.9 tok/s` and long-prompt decode was `127.4 / 129.1 tok/s` (M1 / Hybrid). Long-input device peaks were `14,915 / 13,997 MiB`. **No wiki NLL/KL final holdout was run**; all Wiki NLL/KL figures are from development data. The final `chrF` p-values use paired passage-level differences over all 112 passages per language. Blinded KO and JA reviews used 30 passages per language (`inter-model same-family κ = 0.60` preference, `0.78 / 0.86` major+, `0.83 / 0.88` weighted); on those exact same 30 passages, `D36-Hybrid` had higher `chrF` (`35.62 vs 35.25` KO, `39.37 vs 38.12` JA) and format pass rates (`29 vs 27` KO, `29 vs 26` JA), yet did not lead in semantic preference (directional, non-significant). Phase 8 final generation wall times were about `2–4%` shorter for Hybrid across GSM, KO and JA jobs. GPU sharing was unconfirmed.

## 4. Evaluation and Runtime Limits

- **Text-Only Verification:** Only **text-generation** (`EN`/`KO`/`JA` translation, reasoning, and instruction following in non-thinking mode) was tested. **Multimodal vision (`mmproj`), audio, or tool-calling capabilities were NOT verified and are NOT claimed supported.**
- **Quality Parity Not Demonstrated & Model-Based Evaluation Limits:** Under the internal decision rules fixed before the final run, neither reasoning nor blinded semantic comparisons demonstrated quality equivalence (`p > 0.05` reflects insufficient power, not parity). All blinded reviewers and the aggregating reviewer came from a single LLM family (`model_review_not_human`), so shared systematic biases cannot be ruled out even with high inter-reviewer `κ`; no human evaluation was performed. `M1` remains the primary baseline when VRAM headroom permits.
- **Padding Compatibility:** Requires a `llama.cpp` build supporting `gemma4.expert_feed_forward_length = 768` (native encoding tested with `llama.cpp b12720`; CUDA serving evaluated with LM Studio packaged `llama.cpp 2.83.0`).
