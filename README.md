# Memory-Constrained Mixed-Precision Quantization of Gemma 4 26B A4B on a Single 16GB GPU

[![License: Apache 2.0](https://img.shields.io/badge/License-Apache%202.0-blue.svg)](LICENSE)

> **Empirical Engineering Study:** Applying existing quantization formats (GGML K-quants, PTQ, and QAT) to a single 25.8B MoE model on one consumer GPU; no new general-purpose quantization algorithm is proposed.  
> **Role:** `Independent Researcher — AI-Assisted Model Optimization` (human researcher defined research questions, constraints, hypotheses, internal criteria, and final model selections; AI coding and research agents assisted script implementation, execution, and blinded model reviews).

---

## 1. Research Objective & 16 GB Hardware Constraint

Deploying **Gemma 4 26B A4B** (`25.8B` total parameters, `128` routed MoE experts / `top-8` active per layer) locally on a single **NVIDIA RTX 4080 SUPER (16,376 MiB VRAM)** faces a memory wall with the official QAT `Q4_0` checkpoint (**Official C**: `14.439 GB` text GGUF, `13,755.42 MiB` CUDA weight buffer), which leaves essentially zero headroom even at `8K` F16 KV context (`15,587–15,863 MiB` device peak across recorded 8K runs).

The goal was to compress text weights enough to run with 31/31 layers GPU-offloaded and up to a **64K F16 KV context allocation** (`n_ctx=65,536`) with stable generation speed while auditing not just perplexity/KL, but real English/Korean/Japanese translation fidelity and structured formatting.

## 2. File-Size Reduction vs. Official C (`-20.67%`)

- **Architectural bottleneck diagnosed:** Routed MoE `gate_up` projections (`[128, 1408, 2816]`, 60.34% of text elements) align natively with 256-weight GGML K-quant super-blocks, whereas `down` projections (`[128, 2816, 704]`, 30.17%) fail 256-element alignment (`704 % 256 != 0`).
- **Dimension padding + hybrid quantization (`D36-Hybrid`):** Inserting 64 zero rows after each half of `gate_up` (`[gate; zeros; up; zeros]`) and appending 64 zero columns to `down` (`704 → 768`) enabled `Q2_K` encoding on `down` while retaining layerwise `Q3_K` LSQ+STE QAT on `gate_up` and restoring calibrated `Q2_K` PTQ on `down` (avoiding the Wiki dev NLL increase `6.6306 → 6.7386` seen when `down` was also trained with QAT; restoring PTQ `down` lowered Wiki dev NLL to `6.6014`, `-0.1371`, `p < 1e-4` for the tested D36 recipe).
- **Result:** Text GGUF size dropped from **`14.439 GB`** (`14,439,363,584` B, `4.572887 orig_bpw`) to **`11.455 GB`** (`11,454,854,176` B, `3.626668 orig_bpw`) — a **`20.67%` (`-2.985 GB`) file-size reduction**.

## 3. CUDA Weight-Buffer Reduction vs. `M1` (`-918 MiB`)

- Against the unpadded 3.93-bpw practical baseline **`M1`** (`Q3_K` PTQ `gate_up` + `C` `Q4_0` `down`, `12.417 GB`), `D36-Hybrid` reduced the measured **CUDA weight buffer by `917.82 MiB` (~`918 MiB`)**: from `11,826.98 MiB` to **`10,909.16 MiB`**.
- Both `M1` and `D36-Hybrid` ran with 31/31 layers GPU-offloaded at `n_ctx = 65,536` (F16 KV) and evaluated `49,127` prompt tokens in separate long-input runs. At 64K, `D36-Hybrid` kept device peak VRAM around **`13,983 MiB`** (`tg128` at `165.9 tok/s`) and **`13,997 MiB`** after 49,127 prompt tokens (`129.1 tok/s`), versus `14,901 / 14,915 MiB` (`160.6 / 127.4 tok/s`) for `M1`. In the one-time final evaluation (`8K`), job-level generation wall times for `D36-Hybrid` were ~`2–4%` shorter than `M1` (GPU sharing unconfirmed).

## 4. Final Model Selection & Evaluation Limits

- **Model Tiers:**
  - **`M1` (`3.931790 orig_bpw`) — Primary Baseline:** Retained as default when VRAM headroom allows.
  - **`D36-Hybrid` (`3.626668 orig_bpw`) — Lower-Memory Alternative:** Resource-motivated alternative (`-918 MiB` weights, 64K headroom). Quality parity was **not** demonstrated under internal decision rules fixed before the one-time final run.
  - **`MP34-Local`, `Native704-Q2K`, `N704_3L_B` (`NO PROMOTE`, recipe only) — Unpromoted Research Models:** Explored down to `3.39–3.54 orig_bpw`; none cleared internal promotion criteria.
- **One-Time Final Holdout Summary (`M1` vs. `D36-Hybrid`):**
  - **Reasoning (`ARC-221`, `GSM-300`):** `ARC` `212/221 (95.9%)` vs `207/221 (93.7%)`, `Δ -2.3%p [-5.0, +0.5]`, `p = 0.18`; `GSM` `291/300 (97.0%)` vs `292/300 (97.3%)`, `Δ +0.3%p [-0.7, +1.7]`, `p = 1.0`. Both comparisons are statistically **indeterminate**. Non-significant results do not establish equivalence; statistical power may be limited.
  - **Automated vs. Blinded Translation:** On the **full 112 NTREX passages per language (`224` total)**, `D36-Hybrid` had higher corpus chrF (`KO 35.68 vs 35.23 p=0.008`; `JA 39.84 vs 38.98 p<0.001`) and fewer Japanese formatting errors (`11 vs 23 p=0.0075`; `KO 4 vs 12 p=0.057`, not significant). On the **30-passage-per-language subset** used for blinded model review, `D36-Hybrid` still led in `chrF` (`KO 35.62 vs 35.25`; `JA 39.37 vs 38.12`) and valid formatting (`KO 29 vs 27`; `JA 29 vs 26`), yet preference leaned toward `M1` (`13:9` KO, `8` ties, `p=0.52`; `11:7` JA, `12` ties, `p=0.48`; `major+` `9 vs 13` KO, `9 vs 7` JA). Across 10 blinded BBC `ja→ko` segments (`193` lines), preferences were `3:3` (`4` ties; `M1` had 1 major name error vs 0 for `D36-Hybrid`; too few to establish parity).
  - **Key Limitations:**
    - **No final Wiki NLL/KL holdout was run;** all NLL/KL figures in this repository are development-set measurements.
    - **No human evaluation was performed.** All blinded semantic reviews (`model_review_not_human`) came from isolated LLM reviewers from a **single model family**; shared systematic biases cannot be ruled out, and high inter-model `κ` (`0.60–0.88`) does not remove that risk.

## 5. Detailed Reports & Reproduction Code Links

- **Detailed Technical Report (9 Sections):** [reports/TECHNICAL_REPORT.md](reports/TECHNICAL_REPORT.md)
- **Recruiter Summary (English / Korean):** [reports/PORTFOLIO_SUMMARY.md](reports/PORTFOLIO_SUMMARY.md) · [reports/PORTFOLIO_SUMMARY.ko.md](reports/PORTFOLIO_SUMMARY.ko.md)
- **Reproduction Guide (Scope & CPU Fixtures):** [reproduce/REPRODUCE.md](reproduce/REPRODUCE.md)
  - Note: Public scripts are **synthetic-input CPU fixtures** verifying specific mechanics and CSV figure generation ([generate_figures.py](reproduce/generate_figures.py), [shape_budget.py](reproduce/code/shape_budget.py), [native704_assembly.py](reproduce/code/native704_assembly.py), [surrogate_fixture.py](reproduce/code/surrogate_fixture.py)), **not** an end-to-end build/training pipeline for the research GGUFs.
- **Sanitized Aggregate CSVs (`results/`):** [model_comparison_summary.csv](results/model_comparison_summary.csv) · [final_holdout_m1_vs_d36hybrid.csv](results/final_holdout_m1_vs_d36hybrid.csv) · [context_vram_throughput_8k_to_64k.csv](results/context_vram_throughput_8k_to_64k.csv) · [blockwise_vjp_memory_profile.csv](results/blockwise_vjp_memory_profile.csv) · [phase10b_selective_recovery_summary.csv](results/phase10b_selective_recovery_summary.csv)
- **D36-Hybrid GGUF:** [Hugging Face model repository](https://huggingface.co/Tyoti/Gemma-4-26B-A4B-D36-Hybrid-GGUF)
- **Review Summary, Model Card & Licensing:** [TECHNICAL_REVIEW.md](TECHNICAL_REVIEW.md) · [MODEL_CARD_D36_HYBRID.md](huggingface/MODEL_CARD_D36_HYBRID.md) · [LICENSE](LICENSE) · [NOTICE](NOTICE) · [LICENSES_AND_PUBLICATION_CHECKLIST.md](LICENSES_AND_PUBLICATION_CHECKLIST.md)

---

## Summary Table & Key Technical Highlights

| Model | Layout (`expert_ffn_len`) | `orig_bpw` | File Size (GB) | CUDA Weight Buffer (MiB) | Dev ARC (78) / GSM (200) | One-time final holdout (vs `M1`) | Status |
|---|---|---:|---:|---:|---|---|---|
| **Official C** | Native-704 | 4.572887 | 14.439 | 13,755.42* | 76/78 · 191/200 | Reference Teacher | Reference Teacher |
| **M1** | Native-704 | 3.931790 | 12.417 | 11,826.98 | 76/78 · 191/200 | 212/221 ARC · 291/300 GSM | **Primary Baseline** |
| **D36-Hybrid** | Pad-768 | **3.626668** | **11.455** | **10,909.16** (`-918 MiB`) | 74/78 · 189/200 | 207/221 ARC · 292/300 GSM | **Lower-Memory Alternative** |
| **MP34-Local** | Pad-768 | 3.394913 | 10.724 | 10,212.04 | 76/78 · 192/200 | Not run | Unpromoted Research Model |
| **Native704-Q2K** | Native-704 | 3.441538 | 10.871 | 10,352.29 | 75/78 · 189/200 | Not run | Unpromoted Research Model |
| **N704_3L_B** | Native-704 | 3.490564 | 11.026 | 10,499.76 | 75/78 · 190/200 | Not run | **NO PROMOTE** (Recipe Only) |

*\*Official C reaches 15,587–15,863 MiB device peak VRAM across recorded 8K development runs. `orig_bpw = 8 × GGUF tensor payload bytes / 25,233,142,046` (computed against the 658 unpadded text tensors of C, excluding the vision projector; file size also includes GGUF header, metadata, and alignment).*

![Bits-per-Weight and CUDA Weight Buffer Trade-off](figures/fig1_bpw_vram_tradeoff.png)

- **16 GB Single-GPU Downstream VJP & `Q8_1` Backward Audit:** On an L6 continuous fixture, passing gradients unchanged across `Q8_1` activation quantization via Identity STE increased nonzero pre-`Q8` hidden gradients (`2.865% → 91.667%`) while matching forward values, though semantic quality gains remained unproven. Two-block FP32 chained VJP matched full autograd (`max |Δgrad| = 0.0`), while a separate 23-block (`L7–L29`) streamed BF16 run demonstrated single-16GB execution feasibility (`3,073.9 MiB` PyTorch allocated, `4,751 MiB` device peak, ~92.5% wall time in CPU GGUF dequantization, forward hidden cosine `0.999828` vs native forward; gradient accuracy vs full autograd unverified for 23 blocks).
- **KL/chrF Divergence Below `3.63 bpw`:** Lowering unseen development KL (`0.478 → 0.440 → 0.420`) via 6-layer late recovery (`N704_6L_C`) was not better than 3-layer `N704_3L_B` in one single-reviewer dev round (`10` vs `7` major+ passages; untested), and `N704_3L_B` itself failed internal marker/pipeline criteria (`NO PROMOTE`; independent pairwise review showed `6→3` major+ vs `Native704-Q2K` at `p=0.15`, not significant, and a persistent gap vs `D36-Hybrid` at `4 vs 9` major+).
