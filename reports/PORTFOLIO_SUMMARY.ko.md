# 포트폴리오 요약: 단일 16GB GPU 환경에서의 Gemma 4 26B A4B 혼합 정밀도 양자화 연구

- **역할:** `Independent Researcher — AI-Assisted Model Optimization` (개인 연구자 — AI 보조 모델 최적화)
  - **연구자 주도 영역:** 연구 목표 설정, 가설 선택, 비트·VRAM 트레이드오프 설계, 사전 고정 내부 평가 기준 정의 및 최종 모델 선정.
  - **AI 에이전트 지원 영역:** 스크립트 구현, 실험 자동화 실행 및 격리된 블라인드 모델 평가(`model_review_not_human`).
- **연구 성격:** 단일 RTX 4080 SUPER (16,376 MiB VRAM) 환경에서 기존 양자화 포맷(GGML K-quant, PTQ, QAT)을 조합·검증한 **실증 엔지니어링 연구**이며, 새로운 범용 양자화 알고리즘 발명을 주장하지 않습니다.

---

## 핵심 요약 (Executive Snapshot)

1. **해결 과제:** 공식 `Q4_0` Gemma 4 26B A4B 모델(`14.439 GB`, CUDA 가중치 `13,755 MiB`)은 `8K` 문맥에서도 `15.6–15.9 GB` 장치 피크에 도달해 16GB GPU에서 장문·실서비스 여유가 거의 없었습니다.
2. **핵심 절감 성과 (`D36-Hybrid`):** 공식 모델 대비 텍스트 GGUF **파일 용량 20.67% 절감**(`14.439 → 11.455 GB`), 비패딩 3.93 bpw 기준선(`M1`) 대비 **CUDA 가중치 버퍼 `918 MiB` 절감**(`11,827 → 10,909 MiB`)을 달성해 `31/31`층 GPU 오프로딩 상태로 `64K` F16 KV(`13,983 MiB` 피크) 실행 여유를 확보했습니다.
3. **최종 모델 선정:** VRAM 여유 시 **`M1`** (`3.932 orig_bpw`)을 **기본 기준 모델**로 유지하고, 저VRAM·64K 문맥이 필요할 때 **`D36-Hybrid`** (`3.627 orig_bpw`)를 **자원 절감형 경량 대안**으로 사용합니다. 두 모델 간 품질 동등성은 입증되지 않았습니다.
4. **기술적 핵심:** MoE `down` 투영 폭 `704`의 256-원소 블록 비정렬 병목을 `704 → 768` split-half 패딩으로 해소하고, 전층 QAT 성능 저하가 2비트 `down` QAT에서 비롯됨을 아블레이션으로 좁혀 `gate_up` QAT + `down` PTQ 조합으로 회복했습니다.
5. **평가 한계:** Final holdout에서 Wiki NLL/KL은 측정하지 않았고, 블라인드 의미 평가는 사람이 아닌 단일 LLM 계열 검토자(`model_review_not_human`) 결과로 공통 편향 가능성이 존재합니다. `3.39–3.54 bpw` 추가 압축 후보는 내부 기준 미달(`NO PROMOTE`)로 연구를 종료했습니다.

---

## 주요 엔지니어링 성과 (상세 수치·근거: [TECHNICAL_REPORT.md](TECHNICAL_REPORT.md))

1. **MoE 텐서 구조 분석 및 `704 → 768` Split-Half 패딩:**
   - 텍스트 원소의 60.34%를 차지하는 `gate_up`과 30.17%를 차지하는 `down`의 GGML K-quant 정렬 제약을 진단하고, 공식 `llama.cpp` 네이티브 인코더와 `Q4_0` `90,066/90,066` 블록 바이트 일치를 확보했습니다.
   - `gate`/`up` 각 절반 뒤와 `down` 입력 끝에 64개 0-패딩을 적용해 `down` 경로까지 `Q2_K` 압축을 가능하게 했습니다.
2. **2비트 `down` QAT 열화 규명 및 하이브리드 복원:**
   - 전 30층 STE QAT 시 개발 Wiki NLL이 `6.6306 → 6.7386`으로 악화됐으나, 성분 교차 아블레이션을 통해 `down` QAT가 원인임을 확인했습니다. `gate_up`만 30층 `Q3_K` QAT를 유지하고 `down`을 보정 PTQ로 복원한 **`D36-Hybrid`** 에서 개발 NLL이 `6.6014`(`-0.1371`, `p < 1e-4`)로 개선되었습니다.
3. **16GB GPU 내 Gradient 감사 및 저비트 한계 실증 (`3.39–3.54 bpw`):**
   - `Q8_1` 활성 역전파의 기울기 희소성(`2.865% → 91.667%`)을 항등 STE 근사로 감사하고, 23블록 CPU-스트리밍 체크포인팅 VJP를 `3,074 MiB` PyTorch / `4,751 MiB` 장치 피크 내에서 실행했습니다(2블록 FP32 대리 그래프 `max |Δgrad| = 0.0` 일치 확인, 전체 실행 시간의 ~92.5%가 CPU 디양자화 병목).
   - 그러나 `3.39–3.54 bpw` 구간에서는 개발 KL·`chrF`가 개선되어도 블라인드 번역 의미와 JSON 구조화 출력 신뢰도를 지키지 못해(`D36-Hybrid` 대비 `3:11 p=0.057`, `major+ 4 vs 9`), 무리한 승격 없이 **`NO PROMOTE`** 로 종결했습니다.

---

## 1회 Final Holdout 요약 (`M1` vs `D36-Hybrid`)

- **추론:** `ARC-221` `212/221` vs `207/221` (`Δ -2.3%p [-5.0, +0.5]`, `p=0.18`), `GSM-300` `291/300` vs `292/300` (`Δ +0.3%p [-0.7, +1.7]`, `p=1.0`) — 모두 통계적 판별 불가.
- **번역 (전체 언어별 112문단 자동 vs 언어별 30문단 블라인드 모델 평가):** 자동 `chrF`는 `D36-Hybrid`가 우세했고(`KO +0.45 p=0.008`, `JA +0.84 p<0.001`) 동일 30문단에서도 chrF·형식 통과가 더 높았으나, 동일 30문단의 모델 의미 선호는 `M1` 방향(`13:9` KO `p=0.52`, `11:7` JA `p=0.48`)이었습니다.

- **상세 기술 보고서:** [TECHNICAL_REPORT.md](TECHNICAL_REPORT.md) · **집계 결과표:** [final_holdout_m1_vs_d36hybrid.csv](../results/final_holdout_m1_vs_d36hybrid.csv) · [context_vram_throughput_8k_to_64k.csv](../results/context_vram_throughput_8k_to_64k.csv) · **CPU 검증 예제:** [REPRODUCE.md](../reproduce/REPRODUCE.md)
