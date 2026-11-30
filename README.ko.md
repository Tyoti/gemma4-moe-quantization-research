# 단일 16GB GPU 환경에서의 Gemma 4 26B A4B 혼합 정밀도 양자화 연구

[![License: Apache 2.0](https://img.shields.io/badge/License-Apache%202.0-blue.svg)](LICENSE)

> **연구 성격:** 단일 모델과 단일 16GB GPU 환경에서 기존 양자화 포맷(GGML K-quant, PTQ, QAT)을 조합·평가한 **실증 엔지니어링 연구**이며, 새로운 범용 양자화 알고리즘을 제안하지 않습니다.  
> **역할 (`Independent Researcher — AI-Assisted Model Optimization`):** 연구 질문, 제약 조건, 가설 선택, 내부 평가 기준 및 최종 모델 선정을 직접 결정했고, 코드 구현·실험 실행·블라인드 모델 검토는 AI 코딩/연구 에이전트의 지원을 받아 수행했습니다.

---

## 1. 연구 목적과 16GB 하드웨어 제약

`Gemma 4 26B A4B`(`25.8B` 총 파라미터, 128 routed Expert / top-8 활성)를 단일 **RTX 4080 SUPER (16,376 MiB VRAM)** 에 올릴 경우, 공식 QAT `Q4_0` 모델(**공식 C**: 텍스트 GGUF `14.439 GB`, CUDA 가중치 버퍼 `13,755.42 MiB`)은 `8K` F16 KV 실행에서도 `15,587–15,863 MiB` 장치 피크에 도달해 장문 컨텍스트와 안정적 실사용 여유가 거의 남지 않습니다.

본 연구는 31개 층 모두 GPU에 오프로딩한 상태에서 **64K F16 KV 컨텍스트 할당(`n_ctx=65,536`)** 까지 안정 실행하도록 모델 크기를 줄이면서, NLL/KL·추론 정확도뿐 아니라 실제 영/한/일 번역 의미 충실도와 구조화 출력(JSON/형식) 준수 여부를 함께 검증하는 데 목적이 있습니다.

## 2. 공식 모델 대비 20.67% 파일 용량 절감

- **구조적 병목 진단:** MoE `gate_up` 텐서(`[128, 1408, 2816]`, 텍스트 원소의 60.34%)는 256-원소 GGML K-quant 블록과 배수가 맞지만, `down` 텐서(`[128, 2816, 704]`, 30.17%)는 중간 폭 `704`가 `256`의 배수가 아니어서(`704 % 256 != 0`) `Native-704` 구조에서는 2비트 `Q2_K` 적용이 제한되었습니다.
- **Split-Half 패딩 + 하이브리드 조합 (`D36-Hybrid`):** `gate`와 `up` 각 절반 뒤에 64개 영행을 삽입하고 `down` 입력 축 끝에 64개 영열을 붙여 `704 → 768`로 패딩함으로써 `down`까지 `Q2_K` 압축을 적용했습니다. 또한 전층 QAT(`D36-QAT`) 시 Wiki 개발 세트 NLL이 `6.6306 → 6.7386`으로 상승하는 원인을 `H1–H5` 아블레이션으로 `down` QAT 측에 좁힌 뒤, `gate_up`은 30층 `Q3_K` QAT를 유지하고 `down`만 imatrix 보정 `Q2_K` PTQ로 복원한 **`D36-Hybrid`** 를 구축해 개발 NLL `6.6014`(`D36-QAT` 대비 `-0.1371`, `p < 1e-4`)를 기록했습니다.
- **절감 실적:** 공식 `C` **`14.439 GB`**(`14,439,363,584` B, `4.572887 orig_bpw`) 대비 **`11.455 GB`**(`11,454,854,176` B, `3.626668 orig_bpw`)로 **파일 용량 `20.67%` (`-2.985 GB`) 절감**.

## 3. `M1` 대비 `918 MiB` CUDA 가중치 버퍼 절감

- 비패딩 3.93 bpw 실사용 기준 모델 **`M1`** (`Q3_K` PTQ `gate_up` + `C` `Q4_0` `down`, `12.417 GB`, CUDA 가중치 버퍼 `11,826.98 MiB`)과 비교해 **`D36-Hybrid`** 는 **CUDA 가중치 버퍼 `917.82 MiB`(약 `918 MiB`)를 추가 절감**했습니다(`10,909.16 MiB`).
- 두 모델 모두 `n_ctx=65,536` F16 KV에서 31개 층 모두 GPU에 오프로딩했고, 별도로 `49,127`토큰 장문 입력 평가를 완주했습니다. `64K` 설정에서 `D36-Hybrid` 장치 피크는 짧은 `tg128` `13,983 MiB` (`165.9 tok/s`), 장문 입력 후 `13,997 MiB` (`129.1 tok/s`)로 `M1`(`14,901 / 14,915 MiB`, `160.6 / 127.4 tok/s`)보다 약 `918 MiB` 낮은 점유를 보였습니다. 1회 `final holdout`(`8K`) 생성 벽시계 시간도 Hybrid 쪽이 약 `2–4%` 짧았으나 당시 GPU 공유 여부는 확인되지 않았습니다.

## 4. 최종 모델 선정과 평가 한계

- **최종 모델 등급:**
  - **`M1` (`3.931790 orig_bpw`) — 기본 실사용 기준:** VRAM 여유가 있을 때 기본 유지.
  - **`D36-Hybrid` (`3.626668 orig_bpw`) — 경량 대안 (자원 절감 근거):** 64K·저VRAM 환경용 대안. 내부 고정 기준상 품질 차이는 판별되지 않았으며, **동등성은 입증되지 않았습니다.**
  - **`MP34-Local`, `Native704-Q2K`, `N704_3L_B` (`NO PROMOTE`, 레시피 보존) — 미승격 연구 모델:** `3.39–3.54 orig_bpw` 대역 추가 탐색 결과 모두 내부 기준 미달로 미승격.
- **1회 `final holdout` 요약 (`M1` vs `D36-Hybrid`):**
  - **추론(`ARC-221`, `GSM-300`):** `ARC` `212/221 (95.9%)` vs `207/221 (93.7%)`, `Δ -2.3%p [-5.0, +0.5]`, `p=0.18`; `GSM` `291/300 (97.0%)` vs `292/300 (97.3%)`, `Δ +0.3%p [-0.7, +1.7]`, `p=1.0`. 두 비교 모두 **판별 불가**였습니다. 통계적으로 유의하지 않은 결과로 동등성을 입증할 수 없으며, 검정력이 제한적일 수 있습니다.
  - **자동 평가 vs 블라인드 모델 평가:** **전체 언어별 112문단(총 224문단)** 자동 지표에서는 `D36-Hybrid`의 corpus chrF(`KO 35.68 vs 35.23 p=0.008`, `JA 39.84 vs 38.98 p<0.001`)와 일본어 형식 오류(`11 vs 23 p=0.0075`; 한국어 `4 vs 12 p=0.057` 비유의)가 우세했습니다. 그러나 블라인드 검토 대상인 **언어별 동일 30문단** 내에서도 `D36-Hybrid`의 chrF(`KO 35.62 vs 35.25`, `JA 39.37 vs 38.12`)와 형식 통과 수(`KO 29 vs 27`, `JA 29 vs 26`)는 더 높았지만, 모델 의미 선호는 오히려 `M1` 방향(`13:9` KO `p=0.52`, `11:7` JA `p=0.48`, `major+` `9 vs 13` KO / `9 vs 7` JA)이었습니다. BBC `ja→ko` 10구간(`193`줄) 블라인드는 `3:3`(동률 `4`, `M1` 이름 major 1건 vs Hybrid 0건)으로 동등성 판단에는 표본이 부족했습니다.
  - **핵심 평가 한계:**
    - **Final holdout에서는 Wiki NLL/KL을 측정하지 않았으며**, 보고서의 모든 NLL/KL 수치는 개발 세트 결과입니다.
    - **사람 평가는 수행하지 않았습니다.** 모든 블라인드 의미 평가는 단일 LLM 계열의 격리된 검토자(`model_review_not_human`)가 수행해 공통 체계적 편향 가능성을 배제할 수 없으며, 높은 모델 간 일치도(`κ = 0.60–0.88`)가 이 위험을 제거하지는 않습니다.

## 5. 상세 보고서 및 재현 코드 링크

- **상세 기술 보고서 (영문 9장 전체):** [reports/TECHNICAL_REPORT.md](reports/TECHNICAL_REPORT.md)
- **채용·포트폴리오 요약 (국문 / 영문):** [reports/PORTFOLIO_SUMMARY.ko.md](reports/PORTFOLIO_SUMMARY.ko.md) · [reports/PORTFOLIO_SUMMARY.md](reports/PORTFOLIO_SUMMARY.md)
- **재현 가이드 및 CPU 예제:** [reproduce/REPRODUCE.md](reproduce/REPRODUCE.md)
  - 참고: 공개 코드는 **합성 입력 기반의 CPU 검증 예제 및 CSV 기반 그래프 생성기**([generate_figures.py](reproduce/generate_figures.py), [shape_budget.py](reproduce/code/shape_budget.py), [native704_assembly.py](reproduce/code/native704_assembly.py), [surrogate_fixture.py](reproduce/code/surrogate_fixture.py))이며, 실제 연구용 GGUF 전체 제작·학습을 처음부터 재현하는 end-to-end 패키지가 아닙니다.
- **정제 집계 CSV (`results/`):** [model_comparison_summary.csv](results/model_comparison_summary.csv) · [final_holdout_m1_vs_d36hybrid.csv](results/final_holdout_m1_vs_d36hybrid.csv) · [context_vram_throughput_8k_to_64k.csv](results/context_vram_throughput_8k_to_64k.csv) · [blockwise_vjp_memory_profile.csv](results/blockwise_vjp_memory_profile.csv) · [phase10b_selective_recovery_summary.csv](results/phase10b_selective_recovery_summary.csv)
- **D36-Hybrid GGUF:** [Hugging Face](https://huggingface.co/Tyoti/Gemma-4-26B-A4B-D36-Hybrid-GGUF)
- **기술 검토 요약, 모델 카드 및 라이선스:** [TECHNICAL_REVIEW.md](TECHNICAL_REVIEW.md) · [MODEL_CARD_D36_HYBRID.md](huggingface/MODEL_CARD_D36_HYBRID.md) · [LICENSE](LICENSE) · [NOTICE](NOTICE) · [LICENSES_AND_PUBLICATION_CHECKLIST.md](LICENSES_AND_PUBLICATION_CHECKLIST.md)

---

## 모델 비교 표 및 주요 기술 요약

| 모델 | 레이아웃 (`expert_ffn_len`) | `orig_bpw` | 파일 용량 (GB) | CUDA 가중치 버퍼 (MiB) | Dev (`ARC78` / `GSM200`) | 1회 Final Holdout (`M1` 대조) | 최종 지위 |
|---|---|---:|---:|---:|---|---|---|
| **공식 C** | Native-704 | 4.572887 | 14.439 | 13,755.42* | 76/78 · 191/200 | 교사 기준 | 교사 기준 |
| **M1** | Native-704 | 3.931790 | 12.417 | 11,826.98 | 76/78 · 191/200 | `ARC 212/221` · `GSM 291/300` | **기본 실사용 기준** |
| **D36-Hybrid** | Pad-768 | **3.626668** | **11.455** | **10,909.16** (`-918 MiB`) | 74/78 · 189/200 | `ARC 207/221` · `GSM 292/300` | **경량 대안** |
| **MP34-Local** | Pad-768 | 3.394913 | 10.724 | 10,212.04 | 76/78 · 192/200 | 미실행 | 미승격 연구 모델 |
| **Native704-Q2K** | Native-704 | 3.441538 | 10.871 | 10,352.29 | 75/78 · 189/200 | 미실행 | 미승격 연구 모델 |
| **N704_3L_B** | Native-704 | 3.490564 | 11.026 | 10,499.76 | 75/78 · 190/200 | 미실행 | **`NO PROMOTE`** (레시피만 보존) |

*\*공식 C는 기록된 8K 실행에서 `15,587–15,863 MiB` 장치 피크에 도달합니다. `orig_bpw = 8 × GGUF 텐서 payload 바이트 / 25,233,142,046`(패딩 전 공식 C의 텍스트 텐서 658개 기준, 비전 프로젝터 제외).*

![bits-per-weight vs CUDA VRAM](figures/fig1_bpw_vram_tradeoff.png)

- **16GB GPU Blockwise VJP 실험 코드 및 `Q8_1` 기울기 감사:** `Q8_1` 항등 STE는 순전파 값을 유지한 채 역전파를 항등 통과시켜 L6 기준 비영 기울기 비율을 `2.865% → 91.667%`로 높였으나 번역 품질 개선은 입증되지 않았습니다. `L28–L29` 2블록 FP32 연속 대리 그래프에서는 full autograd와 입력 VJP가 일치(`grad_max_abs_diff = 0.0`)했고, `L7–L29` 23블록 BF16 실험에서는 PyTorch `3,073.9 MiB` / 장치 피크 `4,751 MiB`(CPU GGUF 디양자화 ~92.5%, 순전파 은닉 코사인 `0.999828`)로 16GB 실행 가능성을 확인했습니다(23블록 전체 gradient 정확도는 full autograd와 미대조).
- **3.63 bpw 미만 구간에서의 KL–의미 괴리 관찰:** `N704_6L_C`가 unseen 개발 KL(`0.440 → 0.420`)을 낮췄으나 단일 검토자 1회 개발 블라인드 패킷에서 `N704_3L_B`보다 낫지 않았고(`10 vs 7` `major+`, 유의성 검정 없음), `N704_3L_B` 역시 독립 쌍비교(`W1` `9:3 p=0.15` 비유의, `D36-Hybrid` 대비 `major+ 4 vs 9` 격차)와 내부 마커/파이프라인 기준(`G1`/`G2`) 미달로 `NO PROMOTE` 결론을 내렸습니다.
