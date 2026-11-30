# Reproduction Guide

> **Scope Notice:** This repository is **NOT** an end-to-end build or training reproduction package for the actual research GGUFs. The three CPU scripts under `reproduce/code/` are lightweight synthetic-input fixtures demonstrating and verifying specific implementation mechanics (`704 -> 768` padding & `orig_bpw` accounting, Native-704 GGUF header/offset assembly, and `Q8_1` Identity STE / 2-block VJP parity). Full GGUF build orchestration, BF16 donors, calibration inputs, QAT captures, private holdout data, and raw run logs are outside this package.

## Minimal Dependencies & Run on CPU

From the repository root, use Python 3.11 with minimal packages (`pip install numpy matplotlib gguf==0.19.0`, plus CPU-only `torch` for `surrogate_fixture.py`):

```bash
python -B reproduce/generate_figures.py
python -B reproduce/code/shape_budget.py
python -B reproduce/code/native704_assembly.py
python -B reproduce/code/surrogate_fixture.py
```

| Script | Dependencies | Scope |
|---|---|---|
| [generate_figures.py](generate_figures.py) | Matplotlib (`3.11.1` tested) | Reads the five staged result tables and renders four PNGs. |
| [shape_budget.py](code/shape_budget.py) | NumPy (`2.4.4` tested) | Phase 10A bit accounting and the Phase 7 split-half/tail padding helpers. Uses the real widths and a small synthetic gated projection. |
| [native704_assembly.py](code/native704_assembly.py) | NumPy and `gguf==0.19.0` | Phase 10B GGUF header patch, aligned offsets, tensor copies and SHA-256 verification. The fixture writes a small synthetic GGUF and rejects an undersized donor. |
| [surrogate_fixture.py](code/surrogate_fixture.py) | PyTorch (`2.7.1+cu118` tested on CPU, CPU-only builds can be used) | Phase 9 `Q8_1` simulator and Phase 9F chained VJP replay adapted to synthetic FP32 CPU inputs. Tests forward equality, gradient routing and two-block input VJP agreement. |

The Native-704 routine expects a little-endian Gemma 4 GGUF v3 with Native-704 metadata and a `Q2_K` gate/up and `Q4_0` down at each selected layer. It takes raw, contiguous, already-encoded `Q3_K` gate/up bytes for each replacement. It keeps the shapes, metadata other than the same-byte-length name field, and all untouched tensor payloads. It needs an existing output directory on a filesystem supporting hard links, an unused destination, and free space for the candidate. The public fixture checks packaging with synthetic bytes. Real builds also require compatible encoded donors from Model B using the pinned native quantizer and Native-704 imatrix. Donor encoding, kernel execution and exact research-artifact hashes are outside the fixture.

## Historical Build Specifications

The experiments used Windows 11, a Ryzen 7 7800X3D, 31.58 GiB RAM and an RTX 4080 SUPER (16,376 MiB). Native encoding used llama.cpp `b12720` (`33aeb17f8`). The final CUDA evaluation used the LM Studio packaged backend `llama.cpp-win-x86_64-nvidia-cuda13-avx2-2.83.0` with full offload, Flash Attention, F16 KV and deterministic non-thinking text settings. [llama.cpp release](https://github.com/ggml-org/llama.cpp/releases/tag/b12720)

- **Model A**, BF16 IT reference. [Pinned card](https://huggingface.co/google/gemma-4-26B-A4B-it/blob/4d7ae4984b7db7de8f8457170b3f1a419ee76d52/README.md)
- **Model B**, BF16 weights from the upstream Q4_0 QAT run. [Pinned card](https://huggingface.co/google/gemma-4-26B-A4B-it-qat-q4_0-unquantized/blob/f1e06dc520982d9b9edd76859fdb7ab209449949/README.md)
- **Model C**, official Q4_0 text GGUF and separate vision projector. [Pinned card](https://huggingface.co/google/gemma-4-26B-A4B-it-qat-q4_0-gguf/blob/d1c082be9cf3c8a514acf63b8761f4b41935842e/README.md)

`orig_bpw = 8 × tensor payload bytes / 25,233,142,046`. The denominator is the sum of element counts for the 658 tensors of the unpadded text GGUF `C`, including 256 generated RoPE elements. It excludes the separate vision projector. The HF text tensor count is 25,233,141,790. Payload sums the stored tensor bytes, including quantization scales and padded tensor storage. File size adds headers, metadata and alignment.

| Model | Layout and replacement recipe | Tensor payload (bytes) | File (bytes) |
|---|---|---:|---:|
| Official C | Native-704 reference | 14,423,538,808 | 14,439,363,584 |
| M1 | Native-704. Encode all 30 `gate_up` tensors as uncalibrated `Q3_K` PTQ from Model B BF16. Copy `C`'s `Q4_0 down` and all other tensor payloads. | 12,401,425,528 | 12,417,250,304 |
| D36-Hybrid | Pad-768. Use the 30 `Q3_K gate_up` LSQ+STE QAT tensors from `D36-QAT` and 30 imatrix-calibrated `Q2_K down` PTQ tensors from `D36`. Copy all other tensor payloads from `C`. | 11,439,029,368 | 11,454,854,176 |

For Pad-768, split the fused `gate_up` rows at 704. Insert 64 zero rows after each half to give `[gate(704); zeros(64); up(704); zeros(64)]`, append 64 zero columns to `down`, and set `gemma4.expert_feed_forward_length = 768`. This preserves the unquantized computation. Replacing the `D36-QAT` down component with calibrated PTQ lowered Wiki dev NLL from `6.7386` to `6.6014`. The all-PTQ D36 value was `6.6306`. This ablation covers the specific D36 recipe.

Native704-Q2K replaces all 30 `gate_up` tensors with `Q2_K` from Model B BF16 plus Native-704 imatrix, with `C`'s `Q4_0 down` intact. The calibration filled 20 zero-visit expert entries with layer means. N704_3L_B restores the `L24/L28/L29` gate/up tensors to `Q3_K` via direct encoding from B and that same imatrix, adding `51,544,064` bytes per layer. MP34-Local uses `Q2_K` for 13 gate/up layers (`0, 2, 3, 4, 6, 9, 10, 11, 12, 13, 15, 16, 20`), `Q3_K` for the others and `Q2_K` for down at Pad-768. These candidates stayed in research. [Model aggregates](../results/model_comparison_summary.csv)

## Read the Aggregate Results

- **Context.** In the Phase 8B rows, `n_ctx` is the configured length. Both models allocated 65,536 positions and evaluated 49,127 actual input tokens in separate long runs. `tg128_tps` is short decode, `tg_long_tps` is decode after the long prompt, and `pp_long_tps` is long-prefill throughput. Phase 8B reports short-bench peaks in `device_peak_vram_mib` and long-bench peaks in `long_input_device_peak_vram_mib`. Phase 10A/10B rows retain their own suite-level peak statistics. [Context results](../results/context_vram_throughput_8k_to_64k.csv)
- **Phase 8 final.** Generation wall times cover the full GSM, KO and JA jobs at `n_ctx=8192`. The observed Hybrid times were roughly 2–4% shorter. GPU sharing was unconfirmed. The translation quality table gives corpus chrF and its paired passage-level test separately. Blinded preferences are isolated model judgments. [Final results](../results/final_holdout_m1_vs_d36hybrid.csv)
- **Gradient experiments.** Full versus chained input VJP agreement was measured on the `L28–L29` FP32 continuous surrogate. The `L7–L29` BF16 run demonstrated 23-block execution feasibility at `3,073.9 MiB` (~`3.00 GiB`) PyTorch peak allocated and `4,751 MiB` (~`4.64 GiB`) device peak on the 120-token continuous fixture. The longer run has no full-autograd reference. Identity STE preserves the simulated forward values and approximates the backward pass with an identity map. Legacy backward reaches maximum-absolute-value positions via the block scale. The A/B measured gradient density. Semantic quality improvement remains unproven. [VJP results](../results/blockwise_vjp_memory_profile.csv)

The phase and suite labels in the tables identify the historical experiments. Source logs, private holdout items, and unpublished model artifacts cannot be retrieved from this package.
