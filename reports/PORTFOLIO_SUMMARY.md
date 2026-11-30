# Portfolio Summary: Memory-Constrained Mixed-Precision Quantization of Gemma 4 26B A4B (16 GB GPU)

- **Role:** `Independent Researcher — AI-Assisted Model Optimization`
  - **Human Researcher Scope:** Research objectives, hypothesis selection, bit-budget/VRAM trade-offs, prospectively fixed internal criteria, and final model promotion decisions.
  - **AI Agent Support:** Script implementation, automated experiment execution, and isolated blinded model reviews (`model_review_not_human`).
- **Study Scope:** Empirical engineering evaluation applying existing quantization formats (GGML K-quants, PTQ, QAT) on a single NVIDIA RTX 4080 SUPER (16,376 MiB VRAM); no new general-purpose quantization algorithm is claimed.

---

## Executive Snapshot

1. **Problem:** The official `Q4_0` Gemma 4 26B A4B model (`14.439 GB`, `13,755 MiB` CUDA weights) sits near the 16 GB VRAM ceiling even at `8K` context (`15.6–15.9 GB` peak), blocking reliable long-context local serving.
2. **Primary Compression Results (`D36-Hybrid`):** Cut text GGUF size by **20.67%** vs Official C (`14.439 → 11.455 GB`) and reduced the **CUDA weight buffer by `918 MiB`** vs the unpadded 3.93-bpw baseline (`M1`: `11,827 → 10,909 MiB`), running `31/31` GPU-offloaded up to `64K` F16 KV (`13,983 MiB` short-bench peak).
3. **Final Model Decision:** Retain **`M1`** (`3.932 orig_bpw`) as the **primary baseline** when VRAM permits; adopt **`D36-Hybrid`** (`3.627 orig_bpw`) as the **resource-motivated lower-memory alternative** (`-918 MiB` weights). Quality parity between them was **not** demonstrated.
4. **Core Method Finding:** Exploited the 704-width MoE `down_proj` alignment bottleneck via `704 → 768` split-half padding, then resolved QAT regression by pairing `Q3_K` QAT `gate_up` with calibrated `Q2_K` PTQ `down`.
5. **Key Evaluation Limits:** No final Wiki NLL/KL holdout was run; blinded semantic fidelity came from single-family LLM reviewers (`model_review_not_human`, shared bias possible) rather than human translators; lower-bit `3.39–3.54 bpw` explorations were halted cleanly under internal gates (`NO PROMOTE`).

---

## Technical Highlights (For Deep Details See [TECHNICAL_REPORT.md](TECHNICAL_REPORT.md))

1. **Structural MoE Diagnosis & `704 → 768` Split-Half Padding:**
   - Audited tensor shapes and GGML super-block constraints across `128` routed experts (`60.34%` `gate_up`, `30.17%` `down`), using direct `llama.cpp` native encoder bindings (`90,066 / 90,066` `Q4_0` block parity vs Official C).
   - Appending 64 zero elements per gate/up split-half and down input enabled 2-bit `Q2_K` compression on `down`, breaking below `3.93 bpw` without breaking quantized tensor geometry.
2. **Isolating 2-Bit `down_proj` QAT Regression (`D36-Hybrid`):**
   - Full-30-layer STE QAT unexpectedly worsened development Wiki NLL (`6.6306 → 6.7386`). Controlled ablations traced the drop to `Q2_K` QAT on `down_proj`; restoring calibrated PTQ `down` while keeping `Q3_K` QAT on `gate_up` recovered Wiki dev NLL to `6.6014` (`-0.1371`, `p < 1e-4` for the tested recipe).
3. **16 GB Downstream Gradient Audit & Disciplined Negative Results (`3.39–3.54 bpw`):**
   - Audited an `Q8_1` activation STE backward sparsity defect (`2.865% → 91.667%` nonzero hidden grads with Identity STE) and executed 23-block CPU-streamed checkpointed VJP inside `3,074 MiB` PyTorch / `4,751 MiB` device VRAM (exactness verified on a 2-block FP32 surrogate, `max |Δgrad| = 0.0`; 92.5% wall time spent in CPU GGUF dequantization).
   - Lower KL/NLL and higher `chrF` repeatedly failed to guarantee translation fidelity: sub-3.6-bpw candidates (`MP34-Local`, `Native704-Q2K`, and 3-layer `N704_3L_B`) improved local or dev KL/metrics yet fell short on blinded development review (`N704_3L_B` trailed `D36-Hybrid` `3:11`, `p = 0.057`, `4 vs 9` `major+`) and structured JSON gates (`7/8`), ending further compression with an explicit `NO PROMOTE`.

---

## Final Holdout Snapshot (`M1` vs. `D36-Hybrid`, One-Time Evaluation)

- **Reasoning:** `ARC-221` `212/221` vs `207/221` (`Δ -2.3%p [-5.0, +0.5]`, `p = 0.18`); `GSM-300` `291/300` vs `292/300` (`Δ +0.3%p [-0.7, +1.7]`, `p = 1.0`) — both statistically indeterminate.
- **Translation (`112` passages/lang full automated vs. `30` passages/lang blinded model review):** `D36-Hybrid` led corpus chrF (`+0.45` KO `p=0.008`, `+0.84` JA `p<0.001`) and Japanese format errors (`23 → 11`, `p=0.0075`), and also led chrF/format on the exact 30-passage review subset, yet model semantic preferences leaned toward `M1` (`13:9` KO `p=0.52`; `11:7` JA `p=0.48`).

- **Full Technical Report:** [TECHNICAL_REPORT.md](TECHNICAL_REPORT.md) · **CSV Tables:** [final_holdout_m1_vs_d36hybrid.csv](../results/final_holdout_m1_vs_d36hybrid.csv) · [context_vram_throughput_8k_to_64k.csv](../results/context_vram_throughput_8k_to_64k.csv) · **CPU Verification Fixtures:** [REPRODUCE.md](../reproduce/REPRODUCE.md)
