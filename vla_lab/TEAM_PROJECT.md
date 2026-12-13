# 팀 프로젝트: RB-Y1 SmolVLA 성공률 향상 연구

## 요약

- **연구 질문:** SmolVLA 정책은 왜 성공률이 낮은가?
- **진단:** 베이스라인 실패 183개 중 102개(56%)가 파지 단계다. 서랍 태스크(T4, T7)에서는 서랍을 덜 연 채 손잡이를 놓는 실패가 많다.
- **가설:** 행동 청크가 짧아 당기는 도중에 다음 청크로 넘어가면서 손잡이를 일찍 놓는다. 청크를 늘리면 서랍을 더 멀리 당긴다.
- **최종 모델:** `chunk_size` = `n_action_steps` = 100.
  - 평균 성공률이 63.4%에서 **73.4%**로 올랐다.
  - 같은 seed 500개 짝비교: +88 / −38, 정확 McNemar p = 1e-5.
- **판정: 지지.** 아래 반복 평가 차이(8.9%p)가 반복 평가 표준편차의 2배(3.1%p)를 넘는다.
- 두 번째 가설(정면 카메라 크롭으로 파지 개선)은 근소 지지다. 차이 3.7%p로 기준을 겨우 넘지만 짝비교는 유의하지 않다.

### 반복 평가 (같은 명령으로 2회, 회당 500 에피소드)

| 설정 | 1차 | 2차 | 평균 ± 표준편차 |
|---|---|---|---|
| 베이스라인 (청크 50) | 63.4% | 65.6% | 64.5 ± 1.6% |
| 정면 카메라 크롭 | 67.6% | 68.8% | 68.2 ± 0.8% |
| **청크 100 (최종)** | 73.4% | 73.4% | **73.4 ± 0.0%** |

- RTX 렌더링 차이로 같은 seed라도 회차마다 에피소드 결과가 바뀐다 (베이스라인 19%, 청크 100 14%, 크롭 19%). 합계는 거의 같다.
- 청크 100의 2차끼리 짝비교도 +83 / −44 (p = 7e-4)로 같은 방향이다.
- 크롭은 +3.7%p로 기준 3.1%p를 겨우 넘는다. 짝비교는 1차 p = 0.085, 2차 p = 0.18 (+70 / −54)로 유의하지 않다.
- 2회로 구한 표준편차라 불안정하다. 청크 100의 0.0은 두 회차 합계가 우연히 같았기 때문이다.

### 전체 설정 (1회 평가)

| 설정 | 평균 ± 표준편차 (태스크 간) | 베이스라인 대비 (+ / −) | p |
|---|---|---|---|
| 베이스라인 (청크 50) | 63.4 ± 27.8% | – | – |
| 10스텝 실행 (재학습 없음) | 46.2 ± 30.8% | +41 / −127 | 2e-11 |
| 25스텝 실행 (재학습 없음) | 58.8 ± 30.7% | +62 / −85 | 0.069 |
| **청크 100 (최종)** | **73.4 ± 24.3%** | **+88 / −38** | **1e-5** |
| 청크 300 | 70.6 ± 27.8% | +78 / −42 | 0.0013 |
| 정면 카메라 크롭 | 67.6 ± 27.4% | +78 / −57 | 0.085 |
| 크롭 + 청크 100 | 67.8 ± 29.8% | +82 / −60 | 0.078 |

- 평균의 이항 표준오차는 모든 설정에서 ±1.7–1.8%p다.
- 태스크별 성공률, 실패 단계, 학습 시간, VRAM, 결론과 한계는 [analysis/report/final_results.md](analysis/report/final_results.md)에 있다.

## 최종 모델 평가 명령

가중치(최종 모델의 `pretrained_model` 폴더만): https://huggingface.co/blackhuchu/rby1-smolvla-chunk100

```bash
# 1) 가중치 내려받기
hf download blackhuchu/rby1-smolvla-chunk100 --local-dir ~/vla_lab_runs/rby1_smolvla_chunk100

# 2) 평가
./vla_lab/eval_smolvla.sh \
    --policy-path ~/vla_lab_runs/rby1_smolvla_chunk100/pretrained_model \
    --output ~/vla_lab_runs/eval_final_chunk100 --n-action-steps 100
```

- `--n-action-steps 100`은 체크포인트 설정과 같다. 명시적으로 적었다.
- 새로 clone한 폴더에서 이 명령으로 10개 태스크를 모두 실행해 확인했다 (2026-12-04, 태스크당 1회). Hugging Face에서 내려받은 가중치로도 같은 명령을 실행해 확인했다 (2026-12-13, 태스크당 1회, 파일 해시 일치).
- 평가 VRAM 최대는 5.4 GB다 (nvidia-smi, 5,518 MiB).
- 같은 명령은 저장소 루트의 [EVAL_COMMAND.txt](../EVAL_COMMAND.txt)에도 있다.

## 기존 코드 대비 바꾼 것

| 파일 | 내용 |
|---|---|
| `vla_lab/train_smolvla_chunk100.sh` | **최종 모델 학습.** `train_smolvla.sh`에 `chunk_size` = `n_action_steps` = 100을 넣었다. PyTorch 메모리 상한은 12 GB(`MAX_VRAM_GB`)로 올렸다 (청크 100은 7 GB 상한에서 메모리 부족). |
| `vla_lab/train_smolvla_chunk.sh` | 같은 스크립트로, 청크 길이를 `CHUNK`로 받는다 (청크 300 실험). |
| `vla_lab/scripts/task_crop.py` | 정면 카메라 크롭 전처리 단계(`TaskCropProcessorStep`). 지시문으로 태스크를 찾아 그 영역을 512×512로 자른다. 크롭 실험에만 썼다. |
| `vla_lab/scripts/train_smolvla_crop.py`, `vla_lab/train_smolvla_crop.sh`, `vla_lab/train_smolvla_crop_chunk.sh` | 크롭 단계를 SmolVLA 전처리 파이프라인에 넣어 학습한다. 크롭은 체크포인트에 저장되어 평가 때 자동 적용된다. |
| `vla_lab/task_crop_boxes.json` | 태스크별 크롭 영역 |
| `vla_lab/analysis/head_camera.py`, `headcam_project.py`, `task_crop_boxes.py` | 크롭 영역 생성: oracle 데모의 잡기·놓기 위치를 정면 카메라로 투영 |
| `vla_lab/analysis/report_figures.py` | 결과 그림과 짝비교 통계 (`analysis/report/`) |

- 평가(`eval_smolvla.sh`), 실패 분석(`failure_analysis.py`), 데이터 수집 코드는 바꾸지 않았다.
- 장면, 카메라, 15 Hz, 성공 판정, 최대 스텝도 그대로다.

## 재현 순서

모든 명령은 `lightwheel_rby1_transfer/`에서 `conda activate lerobot-arena` 후 실행한다. 설치와 경로 설정은 저장소 [README](../README.md)의 "실행 환경과 경로 설정"과 [학생 매뉴얼](docs/VLA_실습_lightwheel_SmolVLA.md)을 따른다.

### 1. 데이터: oracle 시범 태스크당 100개, 총 1,000개

```bash
for T in T1 T2 T3 T4 T5 T6 T7 T8 T9 T10; do
    ./vla_lab/collect_oracle.sh --task $T --num-demos 100 --seed-start 0 --output ~/datasets/vla_lab/$T/oracle
    ./export_dataset.sh --output ~/datasets/vla_lab/$T/oracle --format rby1 --validate
done
./run_python.sh vla_lab/scripts/merge_datasets.py \
    --inputs ~/datasets/vla_lab/T{1..10}/oracle --output ~/datasets/vla_lab/merged/RBY1-T1-T10-Oracle
```

- oracle은 실패한 시도를 저장하지 않으므로 seed는 0부터 태스크당 최대 102까지 썼다. 학습 seed 범위(0–9999) 안이다.
- 결과: 1,000 에피소드, 376,821 프레임.

### 2. 학습

모든 실험의 공통 조건: 50,000 스텝, 배치 16, seed 1000, cosine decay 50,000 스텝. 비교에는 마지막 체크포인트를 쓴다.

```bash
COMMON="--steps=50000 --policy.scheduler_decay_steps=50000"

# 베이스라인 (청크 50)
./vla_lab/train_smolvla.sh --output_dir ~/vla_lab_runs/smolvla_baseline $COMMON
# 최종 모델 (청크 100)
./vla_lab/train_smolvla_chunk100.sh --output_dir ~/vla_lab_runs/smolvla_chunk100 $COMMON
# 청크 300
CHUNK=300 ./vla_lab/train_smolvla_chunk.sh --output_dir ~/vla_lab_runs/smolvla_chunk300 $COMMON
# 크롭, 크롭 + 청크 100
./vla_lab/train_smolvla_crop.sh --output_dir ~/vla_lab_runs/smolvla_crop $COMMON
./vla_lab/train_smolvla_crop_chunk.sh --output_dir ~/vla_lab_runs/smolvla_crop_chunk100 $COMMON
```

- 학습 VRAM은 `python vla_lab/scripts/vram_monitor.py --out <csv> -- <학습 명령>`으로 쟀다 (nvidia-smi 기준).
- 측정값:

| 설정 | 학습 VRAM 최대 | 학습 시간 |
|---|---|---|
| 베이스라인 | 6.8 GB | 6.1 h |
| 청크 100 | 7.8 GB | 6.4 h |
| 청크 300 | 12.1 GB | 8.3 h |
| 크롭 | 6.9 GB | 6.1 h |
| 크롭 + 청크 100 | 7.9 GB | 6.4 h |

### 3. 평가와 실패 분석

```bash
M=~/vla_lab_runs/smolvla_chunk100/checkpoints/last/pretrained_model
./vla_lab/eval_smolvla.sh --policy-path $M --output ~/vla_lab_runs/eval_chunk100 --n-action-steps 100
./run_python.sh vla_lab/scripts/failure_analysis.py --eval ~/vla_lab_runs/eval_chunk100 \
    --md ~/vla_lab_runs/eval_chunk100/failure_analysis.md
```

- 재추론 간격 실험(10스텝, 25스텝 실행)은 베이스라인 체크포인트를 그대로 쓴다. 평가에서 `--n-action-steps 10` 또는 `25`만 바꿨다.
- 반복 평가는 같은 명령을 `--output`만 바꿔 다시 실행했다 (`eval_baseline_r2`, `eval_chunk100_r2`, `eval_crop_r2`).

### 4. 그림과 짝비교 통계

```bash
python vla_lab/analysis/report_figures.py --runs ~/vla_lab_runs
```

- 평가 폴더 이름: `eval_baseline`, `eval_baseline_n10`, `eval_baseline_n25`, `eval_crop`, `eval_chunk100`, `eval_chunk300`, `eval_crop_chunk100`.
- 출력: `vla_lab/analysis/report/`의 그림 7개와 `stats.json` (같은 seed 쌍에 대한 정확 McNemar 검정).
