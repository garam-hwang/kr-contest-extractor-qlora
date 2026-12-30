# 한국어 공모전 공고문 → JSON 추출기 (Qwen3-4B-Instruct-2507 QLoRA, Kaggle 무료 T4)

**Korean contest notice JSON extractor — Qwen3-4B-Instruct-2507 QLoRA on free Kaggle T4x2 (9.7% → 45.2% exact match)**

> Kaggle 무료 GPU(**T4 x2**)에서 **QLoRA(4-bit NF4 + LoRA, fp16 compute)** 방식으로 소형 한국어 LLM을 파인튜닝하고, 같은 hold-out 검증셋에서 **학습 전(Base) vs 학습 후(QLoRA)** 결과를 정량 비교한 포트폴리오 프로젝트입니다. 데이터는 100% 합성이며 개인정보는 포함되지 않았습니다.

- **Kaggle 노트북 (Public, Apache-2.0)**: https://www.kaggle.com/code/gureumsanchaek/kr-contest-extractor-qlora-t4
- **실행 상태**: Version 1 of 1 · **COMPLETE(Successful)** · Runtime **29m 21s · GPU T4 x2** · Logs `1760.7 second run - successful` (모든 셀 오류 0)
- **실행 완료 시각(UTC)**: 2026-12-29T18:23:26Z
- **기저 모델**: [`Qwen/Qwen3-4B-Instruct-2507`](https://huggingface.co/Qwen/Qwen3-4B-Instruct-2507) — 4.02B 파라미터, `apache-2.0`, 게이트 없음(비사고 모드 전용)
- **데이터**: 합성 한국어 공고문 **133건** (학습 102 / 검증 31, seed 42)
- **GPU**: Tesla T4 14.56 GB (T4 x2 세션 중 1번 GPU 사용) · 학습 시간 **1431.9초** · 학습 피크 VRAM **6.75 GB**

![Base vs QLoRA 결과 그래프](out/results_table.png)

## 1. 핵심 결과 (hold-out 검증셋 31건 실측, Version 1 기준)

| 지표 | Base | QLoRA | 변화 |
|---|---:|---:|---:|
| JSON 유효율 (strict) | 100.0% | 100.0% | +0.0%p |
| JSON 파싱 가능 (lenient) | 100.0% | 100.0% | +0.0%p |
| 스키마 유효율 (7키·타입·어휘) | 90.3% | 96.8% | +6.5%p |
| **전체 7필드 완전 일치** | **9.7%** | **45.2%** | **+35.5%p** |
| 필드별 exact 평균 (macro) | 77.4% | 88.9% | +11.5%p |
| 공고명 exact | 83.9% | 100.0% | +16.1%p |
| 대상 exact | 58.1% | 87.1% | +29.0%p |
| 대상 F1 (micro) | 83.9% | 96.0% | +12.1%p |
| 마감일 exact | 100.0% | 100.0% | +0.0%p |
| 제출형식 exact | 100.0% | 100.0% | +0.0%p |
| 제출형식 F1 (micro) | 100.0% | 100.0% | +0.0%p |
| 온라인전용 exact | 100.0% | 100.0% | +0.0%p |
| 지원가능 exact | 61.3% | 77.4% | +16.1%p |
| 지원불가사유 exact | 38.7% | 58.1% | +19.4%p |
| 지원불가사유 F1 (micro) | 34.8% | 60.9% | +26.1%p |

- 7개 필드를 한 번에 모두 맞춘 비율이 3/31(9.7%) → 14/31(45.2%)로 올랐습니다.
- 학습 로그(epoch별 mean loss): 1.307 → 0.2301 → 0.1286 (nonfinite step 0)
- 모델 로드 52.7초 · Base 추론 64.2초 · QLoRA 학습 1431.9초 · QLoRA 추론 118.3초
- 라이브러리: transformers 4.57.6 · peft 0.18.1 · bitsandbytes 0.51.0 · accelerate 1.12.0 · tokenizers 0.22.2 · huggingface_hub 0.36.2
- 같은 노트북을 대화형 GPU 세션에서 한 번 더 실행했을 때는 GPU 비결정성으로 QLoRA 수치가 소폭 달랐습니다(전체 7필드 일치 48.4% · 필드 평균 89.4% · 대상 F1 97.0%). 이 저장소의 공식 수치는 Kaggle Version 1 실행 기준입니다.

## 2. 과제 정의

공고문 텍스트를 입력하면 아래 7개 키의 JSON **하나만** 출력합니다.

```json
{"공고명": "...", "대상": ["대학생"], "마감일": "2027-01-15", "제출형식": ["PDF"], "온라인전용": true, "지원가능": true, "지원불가사유": []}
```

- **대상** 어휘(11): 대학생, 대학원생, 고등학생, 중학생, 청소년, 청년, 일반인, 지역주민, 소상공인, 기업, 누구나
- **제출형식** 어휘(7): PDF, HWP, HWPX, DOCX, PPTX, 영상링크, 이미지
- **지원불가사유** 어휘(5): 대상, 연령, 지역, 오프라인필수, 마감
- **지원가능 판정**: 고정 지원자 프로필(만 20세, 4년제 대학교 1학년 재학생, 서울특별시 거주, 온라인만 참여)과 기준일 2026-12-30 기준으로 대상·연령·지역·오프라인필수·마감 사유를 모두 판정합니다. 우대·가점 조건은 자격 제한으로 보지 않습니다.

## 3. 합성 데이터셋

- 총 **133건**: 학습 102 / 검증 31 (seed 42). `data/dataset_gen.py`가 Kaggle 노트북 안에서도 같은 코드로 동일하게 재생성됩니다.
- 공고문 레이아웃 4종(불릿1·불릿2·산문·혼합), 날짜 표기 6종, 문의처·슬로건·공고일·발표일 같은 방해 정보 포함
- 함정 케이스: 오프라인 참석 필수 vs 온라인 생중계 참석 선택, 졸업예정자/휴학생/고학년/석사 이상 제한, '재학생만(휴학생 제외)'은 지원 가능, 지역 제한(서울 외), 연령 제한(만 20세 제외), 지난 마감일, 상시 접수(마감 null), 기업·고등학생·중학생 등 대상 미달
- 검증셋 구성: 지원가능 True 12 / False 19, 온라인전용 True 25 / False 6, 사유 오프라인필수 6·지역 4·마감 2·대상 7·연령 3
- 연락처·이메일·기관명은 모두 가상(`example.com`, `02-555-0100` 등)이며 실제 개인정보는 없습니다.

## 4. 학습 설정 (QLoRA)

| 항목 | 값 |
|---|---|
| 양자화 | 4-bit NF4, double quant, compute dtype fp16 (T4) |
| LoRA | r=16, alpha=32, dropout=0.05, target=q_proj, k_proj, v_proj, o_proj, gate_proj, up_proj, down_proj |
| 학습 가능 파라미터 | 33,030,144 / 4,055,498,240 (0.81%) |
| 하이퍼파라미터 | epochs=3, grad_accum=8, lr=0.0002, cosine schedule, warmup 10%, grad clip 1.0 |
| 시퀀스 | max_len=1216, max_new_tokens=160, greedy decoding |
| 학습 시간 / 피크 VRAM | 1431.9초 / 6.75 GB |

## 5. 평가 지표 정의

- **JSON 유효율(strict)**: 출력 문자열을 그대로 `json.loads` 했을 때 dict가 되는 비율
- **JSON 파싱 가능(lenient)**: 코드블록 제거·첫 `{...}` 추출까지 허용했을 때 파싱되는 비율
- **스키마 유효율**: 7개 키·타입·어휘까지 모두 맞는 비율
- **필드 exact / F1**: 31건 기준. 목록 필드(대상·제출형식·지원불가사유)는 집합 비교(micro F1), 스칼라 필드는 exact match

`evaluate.py`는 저장된 원본 출력(`out/base_predictions.json`, `out/qlora_predictions.json`)을 같은 규칙으로 다시 채점해 `out/metrics.json`과 일치하는지 검증합니다.

```bash
python3 evaluate.py
# -> OK: recomputed metrics match out/metrics.json
```

## 6. 저장소 구조

```
├── README.md
├── LICENSE                      # Apache License 2.0
├── NOTICE                       # 라이선스 고지 (기저 모델 Qwen3-4B-Instruct-2507, Apache-2.0)
├── requirements.txt             # 노트북에 고정한 라이브러리 버전
├── evaluate.py                  # 예측 JSON에서 Base/QLoRA 지표 재계산·검증
├── make_results_chart.py        # out/results_table.png 재생성(matplotlib)
├── notebook/
│   ├── kr_contest_extractor_qlora_t4.ipynb   # Kaggle에 공개된 노트북 소스(동일 내용)
│   ├── build_main.py                         # 노트북 빌드 스크립트
│   └── kernel-metadata.json                  # Kaggle 커널 메타데이터(Public, GPU T4, internet on)
├── data/
│   ├── dataset_gen.py           # 합성 데이터 생성기(노트북에 그대로 내장)
│   ├── dataset_stats.json       # 데이터 통계
│   ├── train.jsonl              # 학습 102건
│   └── test.jsonl               # 검증 31건
└── out/
    ├── metrics.json             # Version 1 실행 결과 전체 수치(환경·학습 로그·메트릭)
    ├── base_predictions.json    # 검증셋 31건 Base 원본 출력·정답
    ├── qlora_predictions.json   # 검증셋 31건 QLoRA 원본 출력·정답
    ├── examples.json            # 대표 예시 3건(정답/Base/QLoRA)
    └── results_table.png        # Base vs QLoRA 결과 그래프
```

QLoRA 어댑터 가중치(`adapter_model.safetensors`, 약 132MB)는 Kaggle 노트북의 **Output** 탭에서 내려받을 수 있습니다.

## 7. 재현 방법

1. Kaggle에서 [노트북](https://www.kaggle.com/code/gureumsanchaek/kr-contest-extractor-qlora-t4)을 열고 **Copy & Edit** 합니다.
2. 설정: Accelerator `GPU T4 x2`, Internet on (노트북이 transformers 4.57.6 · peft 0.18.1 · bitsandbytes 0.51.0을 pip로 고정 설치합니다).
3. **Run All** — 합성 데이터 생성 → Base 추론 → QLoRA 학습(3 epoch, 약 24분) → QLoRA 추론 → 비교표·JSON 저장까지 약 29~30분(T4)이 걸립니다.
4. 로컬에서 `python3 evaluate.py`로 저장된 예측의 지표를 재검증하고, `python3 make_results_chart.py`로 그래프를 다시 그릴 수 있습니다(한글 폰트 필요).

## 8. 한계 및 다음 단계

- 데이터가 100% 합성이라 실제 공고문(오탈자·표·이미지·링크)에서의 일반화는 별도 검증이 필요합니다.
- 검증셋 31건은 작아서 필드별 수치는 ±수%p 변동 여지가 있습니다(특히 드문 어휘).
- QLoRA 후에도 `지원불가사유` exact 58.1%(F1 60.9%)·`지원가능` 77.4%로, 여러 사유를 동시에 판정하는 부분이 가장 어렵습니다. 반면 대상 자격 추출(공고명 100%, 대상 F1 96.0%)은 거의 완벽해져 병목이 '추출'에서 '복합 규칙 판정'으로 이동했습니다.
- 다음 단계: 실제 공개 공고문으로 zero-shot 평가, 사유 다중 판정 데이터 보강, 4-bit merge 후 GGUF 변환으로 로컬 실행, 규칙 기반 채점 유지(LLM-as-judge 미사용).

## 9. 라이선스 및 고지

- 이 저장소의 코드·노트북·합성 데이터셋은 **Apache License 2.0** 라이선스로 배포합니다(`LICENSE`, `NOTICE`).
- 기저 모델 [`Qwen/Qwen3-4B-Instruct-2507`](https://huggingface.co/Qwen/Qwen3-4B-Instruct-2507)은 **Apache-2.0** 라이선스이며, 학습은 해당 라이선스 조건에 따라 수행했습니다.
- Kaggle 노트북 페이지에도 Apache 2.0 라이선스가 적용되어 있습니다.
- 문의: GitHub [@garam-hwang](https://github.com/garam-hwang) · Kaggle [@gureumsanchaek](https://www.kaggle.com/gureumsanchaek)
