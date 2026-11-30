# Memory-Constrained Mixed-Precision Quantization of Gemma 4 26B A4B on a Single 16GB GPU

**Technical Report** | Model Family: `google/gemma-4-26B-A4B` (`25.8B` total parameters, `128` routed experts / `top-8` active)  
**Target Hardware:** Single NVIDIA RTX 4080 SUPER (`16,376 MiB` VRAM), 31.58 GiB RAM, `llama.cpp b12720`

---

## 1. Research Motivation and Hardware Constraints

This is an empirical engineering study applying existing quantization formats (GGML K-quants, PTQ, and QAT) to a single model on a single consumer GPU; no new general-purpose quantization algorithm is proposed.

Running a `25.8B`-parameter Mixture-of-Experts LLM (`30` transformer layers, `2,816` hidden width, `128` routed experts per layer, `262,144` vocabulary) locally on a single `16 GB` GPU creates a severe memory cliff:

- **Official QAT `Q4_0` Checkpoints (`C`, `4.572887 orig_bpw`)** use a `14,439,363,584` B (`14.439 GB`) text GGUF file with `14,423,538,808` B of tensor payload (plus `1,194,828,160` B `mmproj` if vision is loaded), pushing `8K` F16 KV serving (`31/31` GPU layers) up to `15,587–15,863 MiB` peak device VRAM with essentially zero margin for long contexts or desktop GPU load.
- **Target Constraints:**
  1. Fit weights plus **`8K` to `64K` F16 KV cache** safely inside `16,376 MiB` VRAM with `31/31` GPU offload.
  2. Maintain `160+ tok/s` short decode throughput and `125–155 tok/s` long-input throughput without repetition collapse.
  3. Preserve **real downstream Korean/Japanese translation fidelity**, entity transliteration consistency, instruction formatting, and structured JSON output—metrics observed to degrade in low-bit MoE experiments in this project even when perplexity looks benign.

---

## 2. Upstream Checkpoints & Weight Structure Analysis

We audited three pinned Hugging Face checkpoints under Apache 2.0:
- **Model A** (`google/gemma-4-26B-A4B-it` @ `4d7ae4984b7db7de8f8457170b3f1a419ee76d52`): BF16 base instruction-tuned weights (`1,013` tensors, `51,611,872,412` B tensor payload).
- **Model B** (`google/gemma-4-26B-A4B-it-qat-q4_0-unquantized` @ `f1e06dc520982d9b9edd76859fdb7ab209449949`): BF16 QAT-trained source with the same tensor names, dtypes and shapes as Model A.
- **Model C** (`google/gemma-4-26B-A4B-it-qat-q4_0-gguf` @ `d1c082be9cf3c8a514acf63b8761f4b41935842e`): Official `Q4_0` GGUF (`658` text tensors, `25,233,142,046` original text elements, `14,423,538,808` B payload, `14,439,363,584` B file).

Here, `orig_bpw = 8 × sum(GGUF tensor n_bytes) / 25,233,142,046`. The fixed denominator counts all elements in the 658 unpadded text tensors of `C`, including 256 generated RoPE elements. The HF text checkpoint counts 25,233,141,790 elements. The vision projector and padded elements are excluded from the denominator. Tensor payload includes stored quantization scales and any padded tensor elements. File size adds GGUF headers, metadata and alignment.

### Architectural Bottlenecks (`Phase 0–3`)
- **Routed MoE Block Geometry:** Text storage is dominated by routed MoE projections: combined `gate_up` (`[128, 1408, 2816]`, **`60.34%`** of text elements) and `down` (`[128, 2816, 704]`, **`30.17%`**). Shared dense MLP (`2,112` width) and attention account for the small remaining fraction.
- **The `704`-Width K-Quant Wall:** GGML `K`-quant formats (`Q3_K` = `110 B / 256 weights`, `Q2_K` = `84 B / 256 weights`) require row widths divisible by `256`. Because `gate_up` has input width `2816` (`11 × 256`), it encodes directly in `Q3_K`/`Q2_K`. However, `down` has intermediate width **`704`** (`704 % 256 != 0`, divisible only by `32` for `Q4_0`), preventing `Native-704` K-quant compression on `down`.
- **Parity with Official Encoder (`b12720`):** Direct FFI calls to `ggml_quantize_chunk` from Model B BF16 matched Official `C` on **`90,066 / 90,066` `Q4_0` blocks** byte-for-byte and `88/88` `Q6_K` embedding rows tested.
- **5:1 SWA + Attention Delta Profile:** Layers `5, 11, 17, 23, 29` are full attention with shared `K=V` projections (`final_logit_softcapping=30.0`, `num_key_value_heads=2`), and showed the largest QAT relative weight delta (`61.63–64.10%` on output projections).

---

## 3. Mixed-Precision Design & GGUF Assembly

### 3.1 `M1`: Unpadded `3.93 bpw` Practical Baseline (`Phase 2–3`)
`M1` keeps Native-704 and re-encodes all 30 `gate_up_exps` tensors directly from Model B BF16 as `Q3_K` PTQ without an imatrix. The `Q4_0` routed `down_exps` and all other tensor payloads are copied from `C`. It has `12,401,425,528` B of payload (`3.931790 orig_bpw`), a `12,417,250,304` B file and an `11,826.98 MiB` CUDA weight buffer. It scored `76/78` on ARC dev and `191/200` on GSM8K dev.

### 3.2 `D36-Hybrid`: Dimension-Padded `3.63 bpw` Layout (`Phase 7–8B`)
For each expert, the `704 → 768` split-half padding transforms `gate_up` into `[gate(704); zeros(64); up(704); zeros(64)]` on its output axis and appends 64 zero columns to the intermediate-input axis of `down` before quantization. The unquantized GEGLU computation is preserved, and the GGUF metadata sets `gemma4.expert_feed_forward_length = 768`. `D36-Hybrid` combines the 30 `Q3_K` layerwise LSQ+STE QAT `gate_up` tensors from `D36-QAT` with the 30 imatrix-calibrated `Q2_K` `down` tensors from `D36` PTQ. All other payloads are copied from `C`. The payload is `11,439,029,368` B (`3.626668 orig_bpw`) and the file is `11,454,854,176` B.
- **File size reduction vs Official `C`:** `-2.984 GB` (`11.455 GB` vs `14.439 GB`, `-20.7%`).
- **CUDA weight buffer reduction vs `M1`:** **`-917.82 MiB`** (`10,909.16 MiB` vs `11,826.98 MiB`).

![Context Scaling and Throughput 8K to 64K](../figures/fig2_context_vram_and_tps.png)

Both models allocated `n_ctx = 65,536` with F16 KV and completed `31/31` GPU offload. At that setting, short `tg128` measured `160.6 / 165.9 tok/s` with `14,901 / 13,983 MiB` device peaks (M1 / Hybrid). The separate long-input runs evaluated `49,127` prompt tokens each and reached EOS after `218 / 220` generated tokens. Decode after that prompt measured `127.4 / 129.1 tok/s` with `14,915 / 13,997 MiB` device peaks. Figure 2 shows these workload classes separately. [Context results](../results/context_vram_throughput_8k_to_64k.csv)

### 3.3 Native-704 `Q2_K` Mixed Exploration (`Phase 10A–10B`)
Re-examining unpadded `Native-704` (`Q4_0 down_proj` from `C` verbatim + `im704`-calibrated `Q2_K gate_up` from Model B) produced **`Native704-Q2K`** (`3.441538 orig_bpw`, `10,870,928,384` B, `10,352.29 MiB` CUDA weights) and selective `Q3_K` restoration candidates **`N704_3L_B`** (`[24, 28, 29]`, `3.490564 orig_bpw`, `11,025,560,576` B) and **`N704_6L_C`** (`[24..29]`, `3.539589 orig_bpw`, `11,180,192,768` B).

---

## 4. Low-Bit QAT & Output-Aware Optimization

1. **D36 QAT and Down PTQ Ablation (Phase 8B)**
   - Applying layerwise LSQ+STE QAT (`PathBGPUQuantizer`) across all 30 `gate_up` and `down` projections (`D36-QAT`) **increased** `wiki_{ko,ja}_dev` NLL (`6.6306 → 6.7386`, `+0.1080` nats).
   - In the tested D36 configuration, hybrid swaps (`H1–H5`) localized the NLL regression to the QAT `down` component. Reverting `down_proj` to calibrated PTQ (`D36`) while keeping `Q3_K` QAT on all `30` `gate_up` layers (**`D36-Hybrid`**) dropped NLL to **`6.6014`** (`-0.1371` vs `D36-QAT`, `68/75` documents improved, `p < 1e-4`, and `-0.0292` vs `D36` PTQ, `p < 1e-4`). This ablation covers the D36 recipe and its Wiki dev set.
2. **Projected Master & `B1` Direct-Pack Export (`Phase 9A–9E`)**:
   - Naively re-encoding continuous post-training masters through the host `ggml` quantizer (`B2m`) introduced step-0 quantization jumps. Clamping BF16 masters inside initial native quantization cells (`cell_project_master`) paired with `export_b1_direct_pack` achieved exact bit-for-bit parity at optimization step 0.
3. **Why KL/Output-Aware QAT Stalled Below `3.63 bpw` (`Phase 9A2–9E`)**:
   - Output-aware KL optimization on `L26–L29` (`9A2/9A3`) and sequential `MP34-Local` (`3.394913 orig_bpw`, `10,723,865,632` B) direct recovery (`9D/9E`) improved targeted NLL/KL and preserved dev `ARC` (`76/78`) / `GSM` (`192/200`), yet repeatedly introduced regressions in high-confidence token probabilities, proper nouns, or subject/object roles in open generation.

---

## 5. `Q8_1` Gradient Debugging & Blockwise VJP (`Phase 9F`)

- **`Q8_1` Backward Comparison (`Phase 9F Stage 0`)**: In the research simulator, `round` has zero backward gradient and the remaining path through the block scale reaches maximum-absolute-value positions, with ties sharing that gradient. The identity STE keeps the simulated `Q8_1` forward values (`max_abs_diff = 0.0` in the A/B) and passes the incoming gradient through unchanged as an approximation at the discontinuous quantizer. The L6 fixture measured `2.865%` versus `91.667%` nonzero pre-`Q8` hidden gradients. Semantic quality improvement remains unproven.
- **Two-block numerical check (`L28–L29`, FP32 continuous surrogate).** Full autograd and chained VJP agreed on the gradient at the suffix input (`max_abs_diff = 0.0`, `rel_l2 = 0.0`). The directional central-difference relative error at `ε = 1e-6` was `8.15 × 10⁻⁵` in the local tangent check. The two-block BF16 variant had gradient cosine `0.999926` versus the FP32 continuous reference.
- **23-block execution (`L7–L29`, BF16 continuous surrogate).** Layerwise CPU GGUF dequantization and recomputation produced a finite output-loss VJP at the `L6` boundary. On the 120-token fixture, PyTorch peak allocated was `3,073.9 MiB` (~`3.00 GiB`), reserved was `3,530 MiB`, and device peak was `4,751 MiB` (~`4.64 GiB`). The 23-block run had no full-autograd gradient reference. Its `0.999828` cosine measures final hidden-state agreement with the native forward run.
  - **Measured Bottleneck:** ~`92.5%` of single-document wall time (`~633s / 684.7s`; amortized `57.48s/doc` across `12` docs) was CPU GGUF dequantization vs `~8s` GPU compute.
  - **Surrogate scope.** These VJPs differentiate the replay graph under its chosen activation mode and fixed routed expert indices. In `Phase 9F Stage 3`, adding gradient-guided VJP improved targeted anchor/translation NLL (`-0.349` / `-0.034`) after `B1` export, yet raised `wiki_nll` (`+0.04655` nats) and underperformed `ObjB` controls on `new_confirm_p9e`, ending further scaling.

---

## 6. Independent Final Holdout & Development Evaluations

We strictly separate **one-time private final holdout** (`M1` vs `D36-Hybrid`) from **repeated dev benchmarks** (`Phase 9–10B`). All blinded semantic reviews used isolated model reviewers (`model_review_not_human`), NOT human annotators.

![Final Holdout and Dev Quality](../figures/fig3_final_holdout_and_dev_quality.png)

### 6.1 Phase 8 Private Final Holdout (`M1` vs `D36-Hybrid`, One-Time)
- **Reasoning (`ARC-221`, `GSM-300`):** `ARC` `212/221` (`95.9%`) vs `207/221` (`93.7%`, gain/loss `2/7`, `Δ -2.3%p [-5.0, +0.5]`, McNemar `p = 0.18`); `GSM` `291/300` (`97.0%`) vs `292/300` (`97.3%`, gain/loss `2/1`, `Δ +0.3%p [-0.7, +1.7]`, `p = 1.0`). The internal decision rules fixed before the one-time final run returned **indeterminate** for both comparisons.
- **Automated Translation Metrics (Full Final NTREX Sets: `112` passages per language, `224` total):** `D36-Hybrid` achieved higher corpus `chrF` (`KO 35.68 vs 35.23, p=0.008`; `JA 39.84 vs 38.98, p<0.001`) and had fewer format errors (`KO 4 vs 12, p=0.057` — not significant — and `JA 11 vs 23, p=0.0075`). The `chrF` p-values are for paired passage-level differences.
- **Blinded Semantic Fidelity (`30` passages per language from those sets, 2 reviewers + consensus tie-breaker from the same model family, `model_review_not_human`):**
  - `EN->KO` preference: **`M1 13 : D36-Hybrid 9`** (`8` ties, `p = 0.52`, inter-model same-family `κ = 0.60`), `major+` `9 vs 13` (unique `2 vs 6`, `p = 0.29`, inter-model major `κ = 0.78`, weighted `κ = 0.83`).
  - `EN->JA` preference: **`M1 11 : D36-Hybrid 7`** (`12` ties, `p = 0.48`, inter-model same-family `κ = 0.60`), `major+` `9 vs 7` (unique `3 vs 2`, inter-model major `κ = 0.86`, weighted `κ = 0.88`).
  - Both systems had `0` unique critical errors (`1` shared critical error in KO and JA).
- **Same-30-Passage Automated vs. Semantic Divergence:** On the **exact same 30 passages per language** used in the blinded model review above, `D36-Hybrid` still led on automated `chrF` (`KO 35.62 vs 35.25`; `JA 39.37 vs 38.12`) and format pass counts (`KO 29/30 vs 27/30`; `JA 29/30 vs 26/30`), yet did not lead in model semantic preference (`M1 13:9` KO, `11:7` JA; directional, non-significant). Separately, in a repeated-use 30-passage dev review (`Opus v9`), `Native704-Q2K` led on automated KL and markers yet trailed `D36-Hybrid` (`2:15`, `p = 0.002`) and `MP34-Local` (`2:11`, `p = 0.022`).
- **BBC practical `ja->ko`:** Across `10` blinded segments (`193` lines total), preferences were `3 : 3` with `4` ties and `193/193` lines retained; `M1` had one major name error and `D36-Hybrid` had zero (`10` segments are too few to establish parity).

No wiki NLL/KL measurement was run on the final holdout; all NLL/KL figures in this report are development-set values (`wiki_{ko,ja}_dev`, `75` documents).

---

Phase 8 final generation wall times for GSM, KO and JA were `503 / 375 / 343 s` for `M1` and `485 / 364 / 337 s` for `D36-Hybrid` (roughly `2–4%` shorter). GPU sharing during the final run was unconfirmed. These job-level wall times include processing across the jobs. Short `tg128` and decode after a long prompt are separate token-throughput measurements. [Final aggregate results](../results/final_holdout_m1_vs_d36hybrid.csv)

## 7. Negative Results & Technical Lessons

![Blockwise VJP Footprint and Phase 10B KL-Semantic Divergence](../figures/fig4_vjp_footprint_and_kl_semantic_gap.png)

1. **`NLL / KL` and `chrF` Diverge from Semantic Fidelity (`Phase 10B`):**
   - On `Native-704` (`down = C Q4_0`), late-layer `Q3_K` recovery (`N704_3L_B = [24, 28, 29]`) outperformed early+late (`N704_3L_A = [0, 28, 29]` — reversing Pad-768 `MP34` where `L0` dominated because `L0` hurt `trans_dKL` by `+0.012683` on Native-704).
   - Extending to 6 layers (`N704_6L_C = [24..29]`) further lowered development KL (`unseen KL 0.4780 → 0.4405 → 0.4204`; `trans KL 0.1772 → 0.1660 → 0.1583`), yet in one 4-candidate single-reviewer dev packet (without significance testing) `N704_6L_C` was not better than `N704_3L_B` (`10` vs `7` `major+` passages, `wins 9 vs 12`).
2. **Phase 10B Gate Failure & Independent Review (`N704_3L_B`, `NO PROMOTE`):**
   - `N704_3L_B` passed structural (`G0`, `3.491 bpw`, `-409.4 MiB` vs `D36-Hybrid`), reasoning (`ARC 75/78`, `GSM 190/200`), and 8K/32K resource gates (`G3`, `G4`), yet failed prospectively fixed internal criteria for semantics (`G1`: `NTREX KO54 markers 49/54 < 52`) and pipeline reliability (`G2`: `Pipe B clean_unchanged 12/21 < 15`; `Pipe C2` syntax failure on `E03` with `7/8` JSON valid).
   - In the separate independent 2-candidate pairwise review (`Opus v10`, 30 dev passages), `N704_3L_B` showed partial recovery vs `Native704-Q2K` (`9:3`, `18` ties, `p = 0.15`, **not significant**; `major+ 6 → 3`), recovering `5/12` v9 major passages (`2/6` common + `3/6` single-reviewer) while adding `1` new major error (character name replaced with actor name). Against `D36-Hybrid`, a clear gap remained (`D36-Hybrid 11 : N704_3L_B 3`, `16` ties, `p = 0.057`; `major+ 4 vs 9`; one-sided unique `major+ 0 vs 5`, `McNemar p = 0.0625`).
   - **Pipeline C2 `E03` Classification:** The original `E03` output failed JSON parsing (`7/8` valid). Inspection of its trailing second JSON block (**diagnostic-only**) showed all `4` injected errors were missed (`2` mistranslations including `1` idiom, `1` exaggeration/addition, and `1` volition shift).
   - **Opus `v10` Erratum on `Pipeline B`:** The historical Phase 10B summary recorded `0` meaning-harm incidents among `N704_3L_B`'s `9` edited clean lines and was left unmodified; the independent review (`v10`) recorded **`1` minor meaning-harm edit** (`B:P01#1` shifting a rumor inquiry to an immediate-present question), alongside `2` improvements and `6` stylistic/punctuation edits. This public report documents that correction.
   - **Final Verdict:** **`NO PROMOTE`** (internal criteria `G1`/`G2` not met; independent review found the gap to `D36-Hybrid` persisting).
3. **Interpretation: Structured Output vs. Model Precision:** Schema/GBNF constraints, deterministic `has_error=false` draft preservation, and chunked marker retries in a translator client are expected to mitigate syntax/numbering failures, though they cannot repair underlying semantic mistranslations or missed errors observed in the evaluated runs.

---

## 8. Final Model Selection & Deployment Policy

Following Phase 10B-R and Opus `v10`, Gemma 4 compression exploration is closed with a two-option selection grounded in resource trade-offs:
- **`M1` (`3.931790 orig_bpw`, `12.417 GB`, `11,827 MiB` CUDA weights):** Retained as the **primary baseline** when VRAM headroom permits (`14,901 MiB` short-bench device peak at the `64K` setting).
- **`D36-Hybrid` (`3.626668 orig_bpw`, `11.455 GB`, `10,909 MiB` CUDA weights):** **Resource-motivated lower-memory alternative (`-918 MiB` CUDA weight savings, `13,983 MiB` short-bench device peak at the `64K` setting)**. No quality difference was detected under the fixed internal criteria, and quality parity was not demonstrated.
- **`MP34-Local`, `Native704-Q2K`, `N704_3L_B` (`NO PROMOTE`):** Unpromoted research models / recipe only.

---

## 9. Limitations & Future Extensions

- **Public evidence scope.** `results/` contains aggregate tables. Original run logs, private evaluation items, and the production model build pipeline are outside this repository. [Reproduction scope](../reproduce/REPRODUCE.md)
- **No Human Evaluation & Same-Model-Family Shared Bias:** All blinded reviewers (and the aggregating reviewer) belong to one LLM family. Shared systematic biases (e.g., tolerance of particular transliterations or preference for fluent phrasing) cannot be ruled out. High inter-reviewer `κ` (`0.60`–`0.88`) does not remove this risk, and no human evaluation was performed.
- **Statistical Power at 30–221 Samples:** The fixed internal decision rules returned *indeterminate* for `ARC-221` (`Δ -2.3%p [-5.0, +0.5]`, `p = 0.18`) and the `30`-passage blinded preferences (`p = 0.52`, `p = 0.48`). Non-significant results do not establish equivalence; statistical power may be limited.
- **8K Long-Input `n_predict=256` Cap Note (`N704_3L_B`):** Stage 4B `8K` long-input repeats stopped at `limit` (`256` tokens) with `max_ngram8=1` (`tail_repeat=False`) rather than `eos`, unlike `32K` (`214 tok` `eos`); raw text was not saved, leaving that tail undetermined.
- **Roles Disclosure (`Independent Researcher — AI-Assisted Model Optimization`):** An independent human researcher defined all research objectives, hypotheses, hardware/bit-budget constraints, prospectively fixed internal criteria, and final model selections; AI coding and research agents assisted with script implementation, experiment execution, and blinded model reviews.
