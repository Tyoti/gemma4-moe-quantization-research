# Phase 11B Technical Review

2026-12-01 · Technical review complete

- **Technical claims.** Fixed the `orig_bpw` denominator at the 25,233,142,046 elements of the unpadded text GGUF and distinguished tensor payload from file size. Documented split-half padding, both model recipes and the scope of the D36 down-PTQ ablation. [Technical report](reports/TECHNICAL_REPORT.md)
- **Numerical scope.** Separated the two-block FP32 surrogate's full-autograd agreement from execution feasibility for 23 BF16 blocks at ~3.00 GiB PyTorch allocation and ~4.64 GiB device peak. Described identity STE as an approximation and kept the semantic-quality claim open. [VJP results](results/blockwise_vjp_memory_profile.csv)
- **Benchmarks and figures.** Both models allocated 65,536 context positions and evaluated 49,127 input tokens in separate runs. Short decode, post-long-input decode and final generation wall time are reported separately. GPU sharing during the final run was unconfirmed. The four CSV-driven figures use zero-based bars and separate panels for unlike metrics. The public tables contain aggregate results.
- **Reproduction.** The shape/padding, synthetic GGUF assembly and Q8_1/two-block VJP CPU fixtures passed. Static checks covered the original GGUF descriptors, aggregate values, local links and staged file types. Full build orchestration, encoded donors, research weights, calibration inputs and raw/private evidence are outside the public package. [Reproduction guide](reproduce/REPRODUCE.md)
- **Licensing and release.** Replaced LICENSE with the official Apache 2.0 text and checked the three pinned Gemma model cards and the llama.cpp revision. Code, project documents and upstream materials have explicit scope in the checklist. The NOTICE records project copyright and upstream attribution. The D36-Hybrid model has a separate distribution package. [Licensing status](LICENSES_AND_PUBLICATION_CHECKLIST.md)

This review used CPU fixtures, static inspection and figure rendering. Research files and models were unchanged. GPU experiments, full benchmarks and public uploads were outside this review.
