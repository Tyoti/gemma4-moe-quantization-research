# Licensing and Publication Status

The research materials and the D36-Hybrid model have separate distributions. Copyright 2026 Tyoti applies to the original project materials.

## Scope

- **Project code.** Apache 2.0 is the license for the original Python plotting and reproduction code. The public samples are extracts from the research implementation with synthetic inputs. Their source phases and external dependencies are listed in [Reproduction Guide](reproduce/REPRODUCE.md).
- **Project documents and results.** Apache 2.0 also covers the original prose, aggregate tables and figures. Underlying datasets, third-party texts and upstream model weights retain their own terms.
- **Gemma checkpoints and derivative model files.** The three pinned model cards declare Apache 2.0 and point to the same official Gemma 4 license. The pinned repository file lists showed no standalone upstream NOTICE for those three snapshots. The project NOTICE records their revisions and model modifications. The separate D36-Hybrid model package includes an Apache 2.0 license, upstream attribution, a change notice and a model card. [Official Gemma 4 license](https://ai.google.dev/gemma/docs/gemma_4_license) · [Model A](https://huggingface.co/google/gemma-4-26B-A4B-it/blob/4d7ae4984b7db7de8f8457170b3f1a419ee76d52/README.md) · [Model B](https://huggingface.co/google/gemma-4-26B-A4B-it-qat-q4_0-unquantized/blob/f1e06dc520982d9b9edd76859fdb7ab209449949/README.md) · [Model C](https://huggingface.co/google/gemma-4-26B-A4B-it-qat-q4_0-gguf/blob/d1c082be9cf3c8a514acf63b8761f4b41935842e/README.md)
- **External runtime and dependencies.** llama.cpp b12720 is MIT-licensed. Installed Python packages and the historical LM Studio runtime are external. Runtime source, binaries and benchmark datasets are available from their respective upstream projects. [Pinned llama.cpp license](https://raw.githubusercontent.com/ggml-org/llama.cpp/33aeb17f8/LICENSE)

## Distribution Contents

- The research repository includes aggregate evaluation results and synthetic CPU fixtures. [Reproduction Guide](reproduce/REPRODUCE.md)
- The separate D36-Hybrid model package documents model provenance, file integrity, runtime requirements and evaluation scope. [Model card](huggingface/MODEL_CARD_D36_HYBRID.md)
