# team06 최종본 (S11): 언어 지시 기반 Piper 멀티태스크 pick-and-place

이 브랜치(`team06-final-s11`, [kyjhtwt/robot-learning](https://github.com/kyjhtwt/robot-learning)의 fork)는 team06이 RL 기말 프로젝트에서 만든 **최종 정책 S11**의 코드, 데이터 생성 도구,
평가 도구와 결과를 정리한 것입니다. 다른 팀이 참고하거나 재현할 수 있도록 실험 과정에서 배운 지침도 함께 적었습니다.

| 항목 | 값 |
|---|---|
| 공식 평가 (seed 7개 × 10 task × 50 ep) | **3,494 / 3,500 (99.83 %)** |
| 시각 교란 34개 조건 (조건당 200 ep, 같은 장면) | **97.6 %** (이전 모델 S9: 90.8 %) |
| 파라미터 | 32.71 M (frozen BN 포함), 학습 가능 32.67 M |
| 체크포인트 | 130.9 MB (safetensors + JSON, pickle 없음) |
| 추론 시간 | RTX A5000에서 12.9 ms/step (20 Hz 제어 한도 50 ms) |
| 학습 | RTX A5000 1장, 3단계, 총 16.5 GPU-시간, train seed 1 |

**다운로드**
- 모델 가중치: **https://huggingface.co/Seungeon2/piper-actplus-team06**
  - 저장소 루트: S11 최종본
  - `s9_mix10_ft/`: S9 (S11 직전 제출본, 자체 `model.py` 포함)
  - `intermediate/s8_mix9_seed1/`: stage 1 S8
- 학습 데이터 (직접 생성한 시연 88.5 GB)와 생성 코드: **https://huggingface.co/datasets/Seungeon2/piper-multitask-demos-team06**

---

## 1. 저장소 구성

과제에서 제공한 고정 파일(`train.py`, `policy.py`, `env.py`, `evaluate_multitask.py`, `artifacts.py` 등)은 **수정하지 않았습니다.**
`sha256sum -c PROTECTED.sha256`으로 확인할 수 있습니다. 바꾼 것은 `model.py`뿐이고, 나머지는 모두 새로 추가한 도구와 데이터입니다.

| 경로 | 내용 |
|---|---|
| `model.py` | `ActPlus` 모델과 실험에 쓴 모든 variant (`act_plus_cos268k` → `act_plus_ft93k` → `act_plus_rob62k`) |
| `submission/team06/` | 실제 제출 패키지: `model.py`(최종 variant만), `manifest.json`, `requirements-extra.txt`, `checkpoint/`(가중치 제외), `report.pdf` |
| `tools/expert.py` | 배포된 시연을 역설계한 스크립트 IK expert (+ 어떤 상태에서도 다시 계획하는 PlanExpert, 기운 grasp를 쓰는 TiltGraspExpert) |
| `tools/gen_*.py`, `mine_hard.py`, `make_*.py`, `scan_conflicts.py` | 데이터 생성, 어려운 장면 채굴, 라벨 충돌 제거, 학습 mix 구성 |
| `tools/rebuild_mix.py` | Hugging Face 데이터셋에서 `piper_data_mix9`/`mix10` 학습 루트를 다시 만듦 |
| `tools/eval_par.py`, `eval_scenes.py`, `repeat_scene.py`, `diag_scene.py` | 병렬 공식 평가, 장면 목록 평가, 같은 장면 반복 실행, 실패 장면 추적 |
| `tools/eval_robust.py` | **실환경 강건성 평가** (조명, 노이즈, 블러, 가림, 카메라 어긋남, 관절 오프셋, 지연, 지연 보상) |
| `tools/time_inference.py` | 1 step 추론 시간 측정 |
| `tools/check_model.py`, `qa_demos.py`, `qa_recovery.py` | 제출 규칙 점검, 생성 데이터 QA |
| `tools/sim_web.py`, `try_seed.py` | 웹 데모(Gradio), 공식 조건으로 한 seed를 실행하고 결과를 보는 도구 |
| `logs/*.json, *.txt` | 장면 seed 목록(어려운 장면, gate 세트), 충돌 제외 목록, mix 인덱스 CSV |
| `results/` | 공식 평가(seed별·task별), gate 세트, 강건성 59개 조건(S9, S11) 결과 |
| `notes/CONSTRAINTS.md`, `notes/MODEL_DESIGN.md` | 과제 규칙에서 정리한 설계 제약과 모델 설계 메모 |
| `slurm/`, `tools/eval_split.sh`, `tools/eval_tasks.py`, `tools/preflight.py` | main 브랜치에 있던 팀원의 Slurm 도구 (그대로 둠) |

---

## 2. 빠른 시작: 최종 모델 평가

```bash
conda env create -f environment.yml && conda activate piper_sim
pip install -U "huggingface_hub[cli]"

# 1) 가중치 받기 (S11 최종본: 루트의 4개 파일)
huggingface-cli download Seungeon2/piper-actplus-team06 --local-dir hf_actplus
mkdir -p checkpoint/s11_rob_ft
cp hf_actplus/{weights.safetensors,config.json,normalization.npz,vocab.json} checkpoint/s11_rob_ft/

# 2) 공식 평가 (네트워크 없이 동작)
MUJOCO_GL=egl python evaluate_multitask.py --ckpt-dir checkpoint/s11_rob_ft --seed 1231231545

# 3) 빠른 병렬 평가 (task마다 프로세스 1개, 결과는 공식 평가와 같은 에피소드 순서)
MUJOCO_GL=egl python tools/eval_par.py --ckpt-dir checkpoint/s11_rob_ft --seed 101 --gpus 0,1 --out runs/eval/s11_s101
```

S9는 `hf_actplus/s9_mix10_ft/`에 있습니다(S9 전용 제출 `model.py`와 `manifest.json` 포함).
중간 단계 S8은 `hf_actplus/intermediate/s8_mix9_seed1`에 있습니다.
S8·S9의 variant(`act_plus_cos268k`, `act_plus_ft93k`)는 이 브랜치 루트의 `model.py`에 모두 등록되어 있습니다
(`submission/team06/model.py`에는 최종 variant만 있음).
fine-tune variant는 `init_from="checkpoint/s8_mix9_seed1"`, `"checkpoint/s9_mix10_ft"` 경로를 읽으므로
재학습하려면 이 폴더들을 `checkpoint/` 아래로 복사하세요.

---

## 3. 전체 재현: 데이터 → 3단계 학습

### 3.1 데이터 받기와 학습 루트 구성

```bash
huggingface-cli download Seungeon2/piper-multitask-demos-team06 --repo-type dataset --local-dir hf_data
# 과제에서 배포한 piper_data/는 재배포하지 않으므로 직접 준비해야 합니다
python tools/rebuild_mix.py --hf-root hf_data --released piper_data --mix mix9 --mix mix10 --link-sources
# -> piper_data_mix9/ (7,104 ep, 1.19M frames), piper_data_mix10/ (7,163 ep, 1.10M frames)
```

`hf_data/mixes/<mix>_index.csv`에는 mix의 각 에피소드가 어느 소스의 어느 파일인지 적혀 있습니다.
`rebuild_mix.py`로 원래 mix를 파일 단위까지 똑같이 재구성할 수 있음을 확인했습니다.

### 3.2 학습 (고정된 `train.py` 그대로, 기본값 batch 32 / chunk 50)

```bash
# Stage 1 (S8): ImageNet ResNet18에서 시작, cosine LR 268k step       8.3 h
python train.py --model act_plus_cos268k --data piper_data_mix9  --out checkpoint/s8_mix9_seed1 --lr 1e-4 --epochs 8 --seed 1
# Stage 2 (S9): S8에서 fine-tune (TILT-R 데이터 추가)                  4.8 h
python train.py --model act_plus_ft93k   --data piper_data_mix10 --out checkpoint/s9_mix10_ft   --lr 5e-5 --epochs 3 --seed 1
# Stage 3 (S11, 최종): S9에서 fine-tune + 실환경 대비 증강              3.3 h
python train.py --model act_plus_rob62k  --data piper_data_mix10 --out checkpoint/s11_rob_ft    --lr 5e-5 --epochs 2 --seed 1
```

`train.py`는 val `action_mae`가 가장 좋은 epoch를 저장합니다. 우리 실험에서는 S8이 epoch 8, S9가 epoch 1,
S11이 epoch 2였습니다. GPU 비결정성 때문에 같은 명령이라도 가중치는 비트 단위로 같지 않습니다.

---

## 4. 모델 (`ActPlus`)

ACT의 핵심(50 step action chunk를 예측하는 transformer)은 유지했고, 인코더를 다시 설계하고 CVAE를 없앴습니다.
증강, LR 스케줄, EMA는 `model.py`의 hook으로 넣었습니다.

- **Vision:** 카메라(front, wrist)마다 ImageNet ResNet18 하나, FrozenBatchNorm, 240×320 원본 해상도.
  8×10 feature map이 카메라당 80 토큰이 되고, 셀별 위치 임베딩과 카메라 임베딩을 더합니다.
- **Language:** 단어 임베딩, CLS, 위치 임베딩 다음에 2층 transformer를 둡니다.
  task 5/7과 6/8은 같은 단어를 다른 순서로 쓰기 때문에 **어순을 아는 인코더가 필수**입니다.
  문장 벡터로 각 ResNet stage 뒤에 FiLM(0으로 초기화)을 적용합니다.
- **Fusion:** 이미지 토큰 160개, state 토큰 1개, 단어 토큰을 4층 encoder(d_model 256, 8 head)에 넣고,
  4층 decoder의 50개 query에서 (50, 7) chunk를 냅니다.
- **Loss:** masked L1, gripper 가중치 2. 결정적인 스크립트 expert의 시연이라 CVAE latent와 KL은 뺐습니다.
- **학습 hook:** AdamW, warmup 1k 뒤 cosine 5 %까지, EMA 0.9995(EMA 가중치를 저장), bf16 학습,
  backbone LR ×0.1. ImageNet 가중치는 학습 때만 호출되는 `configure_optimizer()`에서만 받습니다.
  그래서 **평가에는 네트워크가 필요 없습니다.**
- **추론:** 매 step 새 chunk를 예측하고 `ModelPolicy`의 temporal ensembling을 씁니다. 출력은 `nan_to_num`과
  ±20 clamp를 거칩니다.

### S11의 실환경 대비 증강 (`act_plus_rob62k`, 학습 때만 적용)

| 증강 | 범위 | 대응하는 실제 상황 |
|---|---|---|
| 밝기·대비 | ±40 % | 조명, 노출 변화 |
| 감마 | [1/1.5, 1.5] | 카메라 응답 곡선 |
| 채널별 gain | ±15 % | 화이트밸런스 |
| Gaussian blur | p 0.3, σ 0.5–2 px | 초점, 모션 블러 |
| 센서 노이즈 | σ ≤ 0.08 | 저조도 노이즈 |
| 회색 가림 박스 | p 0.3, 각 변의 15–35 % | 사람 손, 물체 가림 |
| front 카메라 회전 | ±4° | 카메라 장착 오차 |
| 관절 오프셋 | ±0.03 rad (샘플마다, 관절별 독립) | 엔코더 캘리브레이션 오차 |
| (S8/S9부터) 이동, state 노이즈 | ±8 px, 0.02 | |

색 구분(빨강/노랑)과 절대 위치가 task 정보를 담고 있으므로 **hue 변경, 좌우 반전, zoom은 쓰지 않았습니다.**

---

## 5. 데이터 (모두 제공된 시뮬레이터에서 직접 생성, 외부 데이터 없음)

배포된 시연을 역설계해 스크립트 expert(`tools/expert.py`)를 만들었습니다. pick-and-place 한 번은
187 step(task 4는 374 step)의 고정된 Cartesian smoothstep 경로이고, damped least-squares IK로 풉니다.
재현 가능한 배포 장면 9개에서 grasp/place 지점이 0.1 mm 이내로 일치합니다.
생성 장면은 모두 seed 10M 이상을 써서 **seed 0이나 평가 seed와 겹치지 않게** 했습니다.

| 소스 (HF 폴더) | mix9 (stage 1) | mix10 (stage 2·3) | 만든 방법과 목적 |
|---|---|---|---|
| `piper_data` (과제 배포본, 재배포 안 함) | 460 | 290 | 50/task에서 충돌 에피소드 제외 |
| `piper_data_aug` | 1,865 | 1,278 | Expert + DART: 200 장면/task, 40 %에 AR(1) 노이즈를 실행 명령에만 적용(σ 0.03, ρ 0.8), 라벨은 깨끗하게 유지 |
| `piper_data_aug2` | 930 | 639 | 강한 DART: 100/task, 60 %에 노이즈, σ 0.045, ρ 0.9 |
| `piper_data_rec` | 1,423 | 958 | Recovery: 기록하지 않는 교란(Cartesian push, joint push, grasp 실패, 떨어뜨림) 뒤 다시 계획한 회복 동작만 기록 |
| `piper_data_hard`, `piper_data_hard2` | 418 / 693 | 0 / 0 | 먼 위치 장면(위에서 잡으면 wrist joint 4가 한계에서 0.03 rad 이내)의 시연과 grasp clip |
| `piper_data_dagger`, `dagger2`, `dagger3` | 658 | 176 | DAgger 3회: 우리 정책을 실행하다 멈추거나 임의 시점에 PlanExpert가 넘겨받고, 넘겨받은 부분만 기록 |
| `piper_data_t4full`, `t4full2`, `t4c1`, `t4c2` | 657 | 657 | TILT-R(task 4): joint 4 여유를 0.08 rad 이상 남기는 가장 작은 기울기(0–0.4 rad)로 잡는 expert의 시연, grasp clip, 분기 회복 clip |
| `piper_data_xfull`, `xc1`, `xc2` | – | 3,165 | TILT-R(나머지 8개 task, stage 2): 채굴한 먼 위치 장면 약 190개/task(task 3은 189, task 9는 60). 시연 1,389, grasp clip 698, 분기 clip 1,078 |
| **합계** | **7,104** | **7,163** | |

- **라벨 충돌 제거:** 예전 recovery/DAgger 라벨은 "올라가서 다시 접근하라"고 했는데, 바로 그 상태에서 기울인 expert는
  "내려가라"고 합니다. 결정적 회귀 모델은 그 사이에서 진동합니다. `tools/scan_conflicts.py`로 stage 1(mix9)에서는
  task 4 에피소드 830개 중 629개를 뺐고, stage 2(mix10)에서는 나머지 task의 에피소드 3,106개를 더 뺐습니다.
  위 표는 각 mix에 실제로 들어간 개수입니다. HF 데이터셋에는 mix9 ∪ mix10의 생성 에피소드 9,809개가 모두 있습니다.
- 각 소스의 `manifest_taskXX.jsonl`에 에피소드별 생성 파라미터(장면 seed, DART σ/ρ, 교란 종류, expert 종류,
  성공 여부 등)가 있습니다.
- 생성 명령 예시 (`--help`와 각 파일 docstring에 전체 옵션이 있습니다):

```bash
MUJOCO_GL=egl python tools/gen_demos.py    --out piper_data_aug --n-per-task 200 --workers 32 --dart-frac 0.4 --dart-sigma 0.03
MUJOCO_GL=egl python tools/gen_recovery.py --out piper_data_rec --n-per-task 150 --workers 48
MUJOCO_GL=egl python tools/mine_hard.py    --out logs/hard_seeds.json --n-per-task 60 --workers 40
MUJOCO_GL=egl python tools/gen_dagger.py   --ckpt checkpoint/<policy> --out piper_data_dagger --seed-file logs/hard_seeds.json --n-per-task 60 --gpus 0,1
MUJOCO_GL=egl python tools/gen_branch.py   --out piper_data_t4c2 --seed-file logs/t4_seeds_c2.json --tasks 4 --n-per-task 300 --workers 40
python tools/scan_conflicts.py --tasks 4 --roots piper_data piper_data_aug ... --out logs/t4_exclude.txt
python tools/qa_demos.py --data piper_data_aug --ref piper_data
```

---

## 6. 결과

### 6.1 공식 프로토콜 (50 ep/task, max 500 step, 5 stable step)

| seed | 101 | 202 | 303 | 4242 | 583201947 | 1554884819 | 1231231545 | 합계 |
|---|---|---|---|---|---|---|---|---|
| S9 | 499 | 500 | 500 | 500 | 498 | 500 | 498 | 3,495 |
| **S11** | 496 | 500 | 500 | 499 | 500 | 499 | 500 | **3,494** |

| 어려운 장면 세트 (`tools/eval_scenes.py`) | S9 | S11 |
|---|---|---|
| 먼 위치 장면 953개 (`logs/x_gate_big.json`) | 953 | 952 |
| 중간 장면 480개 (`logs/x_gate_mid.json`) | 480 (2회 모두) | 480 |
| 무작위 장면 2,400개 (`logs/x_gate_rand.json`) | 2,399 | 2,399 |

seed별·task별 값은 `results/official_eval.json`에 있습니다. seed 1231231545는 과제 파일과 제출 패키지만 있는
새 디렉터리에서, 수정하지 않은 `evaluate_multitask.py`로 오프라인 실행해 500/500을 확인했습니다
(`results/eval_screenshot_s11_seed1231231545.png`). 7개 seed는 모델 선택
과정에서 이미 본 것이라 hold-out 추정치가 아닙니다. 새 seed에서는 99.7–99.9 % 정도를 예상합니다.

### 6.2 실환경 강건성 (`tools/eval_robust.py`)

공식 `run_episode`와 물리, 장면은 그대로 두고 정책의 입력(이미지, 관절 상태)과 출력(행동)만 교란합니다.
모든 조건에서 같은 장면을 쓰고, 에피소드마다 교란 난수를 고정해 **모델끼리 같은 에피소드로 비교**합니다.

```bash
MUJOCO_GL=egl python tools/eval_robust.py --ckpt-dir checkpoint/s11_rob_ft --seed 20261203 --episodes 20 \
    --conds all --gpus 0,1 --procs-per-gpu 8 --out runs/robust/s11_all      # 59개 조건 × 200 ep
```

| 교란 | 강도 | S9 | S11 |
|---|---|---|---|
| 가림 (front, 회색 패치) | 60 px / 90 px | 88.0 / 69.5 % | **95.5 / 88.5 %** |
| 어두움 | ×0.4 / ×0.25 | 93.0 / 71.5 % | **100 / 98.0 %** |
| 밝음 (과노출) | ×1.8 / ×2.4 | 91.0 / 56.5 % | **95.0 / 92.5 %** |
| 대비 감소 | ×0.3 | 95.0 % | **98.0 %** |
| 센서 노이즈 | σ 16 / 32 (255 기준) | 94.5 / 83.5 % | **100 / 100 %** |
| 블러 | σ 3 / 5 px | 92.5 / 38.5 % | **99.5 / 87.0 %** |
| JPEG | 품질 8 | 89.0 % | **97.0 %** |
| front 카메라 회전 | 6° / 10° | 97.0 / 77.5 % | **100 / 96.5 %** |
| front 카메라 이동 (8 px 넘게는 증강 안 함) | 24 px | 76.0 % | 74.5 % |
| 관절 오프셋 | 0.1 rad | 76.5 % | **89.0 %** |
| **시각 교란 34개 평균** | | 90.8 % | **97.6 %** |
| 현실적 수준 14개 평균 | | 98.6 % | **99.7 %** |
| 심한 수준 20개 평균 | | 85.2 % | **96.2 %** |

- 어두움 ×0.4 이하, 밝음 ×1.8 이상, 대비 ×0.3, 감마 2.2, 노이즈 σ24 이상, 블러 σ3 이상, JPEG, 회전 6° 이상, 관절 오프셋 0.05 rad 이상은
  **학습 증강 범위를 넘는** 조건입니다.
  S11은 이 조건들에서도 크게 좋아졌습니다.
- 카메라 이동은 S9와 같은 8 px로만 증강했고, 24 px에서는 개선이 없었습니다(76.0 → 74.5 %, 시각 조건 34개 중 유일하게 S11이 낮은 조건).
  16 px에서는 95.0 → 98.5 %로 조금 좋아졌습니다. 증강을 넓힌 항목은 크게 좋아졌으므로, 개선은 대부분 증강 덕분으로 보입니다.
- "현실적 수준 14개"는 `eval_robust.py`의 `BASIC` 목록에 있는 시각 조건입니다: dark, bright, low_contrast, gamma, warm/cool_wb, flicker,
  noise8, noise16, blur, jpeg30, front_shift, front_rot, occlusion. "심한 수준 20개"는 나머지 시각 조건입니다.
- 조건 정의는 `tools/eval_robust.py`의 `SPEC`, 전체 결과는 `results/robustness_s9.json`, `results/robustness_s11.json`에 있습니다.

### 6.3 실시간 지연과 지연 보상

| 지연 (1 step = 50 ms) | 보상 없음 | 보상 적용 |
|---|---|---|
| 1 step | 100 % | (측정 안 함) |
| 3 step | 100 % | 100 % |
| 5 step | 93 % (S9) / 92.5 % (S11) | **100 %** |
| 8–12 step | 90 % (task 4 0/20) | **100 %** |
| 8±1 step (jitter) | 90 % | **99.5 %** |

- 지연이 생기면 task 4(블록 2개)만 시간 초과로 실패합니다. max step을 1500으로 늘리면 8 step 지연에서도 성공했습니다
  (S9, task 4 4개 에피소드에서 4/4).
- **보상 방법:** 지연이 d step이면 chunk에서 `offset + d`번째 행동(실제로 실행될 시점의 행동)을 내보냅니다.
  재학습이 필요 없고, d=0이면 원래 `ModelPolicy`와 같습니다. `tools/eval_robust.py`의 `add_latency_shift`에 구현되어 있습니다.
- 공식 평가에는 지연이 없으므로 제출 패키지에는 넣지 않았습니다. 실제 로봇에 배포할 때 켜는 옵션입니다.

---

## 7. 다른 팀을 위한 지침 (우리가 배운 것)

**규칙과 제출**
1. 고정 파일은 건드리지 말고 `model.py`의 hook으로 해결하세요. 증강, 스케줄, EMA, 사전학습 가중치 로딩을 모두 hook으로 넣을 수 있습니다.
   제출 전에는 고정 파일 해시(`PROTECTED.sha256`)를 확인하세요.
2. `__init__` 인자는 JSON으로 저장되고 평가 때 다시 실행됩니다. `**kwargs`를 쓰지 말고, 네트워크 다운로드를 하지 말고,
   새 인자를 추가하면 기본값을 꺼진 상태로 두세요. 그래야 예전 체크포인트가 그대로 로드됩니다.
3. `num_parameters`는 frozen 가중치를 포함한 값입니다. FrozenBN의 weight와 bias는 buffer이므로 `state_dict` 전체의 numel로 세세요.
4. 제출 직전에 **과제 파일과 제출 패키지만 둔 새 디렉터리에서 네트워크 없이** 공식 `evaluate_multitask.py`를 돌려 보세요.

**성능**
5. **성능은 데이터가 좌우합니다.** 배포 체크포인트는 6.4 %였고, 구조를 바꾸면 37.8 %, expert 시연과 DART를 넣으면 95.5 %가 됐습니다.
   그 뒤로 recovery +1.2 pp, DAgger +2.1 pp가 올랐습니다. d_model을 384로 키웠을 때는 이득이 없었습니다.
6. 남은 실패를 장면 단위로 추적하세요(`diag_scene.py`). 우리 실패는 거의 모두 먼 위치에서 wrist joint 4가 한계에 걸리는 장면이었고,
   기울여 잡는 expert(TILT-R)로 해결했습니다.
7. **서로 모순되는 라벨을 제거하세요.** 같은 상태에서 "올라가라"와 "내려가라" 라벨이 섞이면 결정적 정책은 그 자리에서 머뭇거립니다.
8. 상수 LR은 70k–130k step 부근에서 학습이 불안정해졌습니다(train loss 상승). warmup 다음 cosine 감소와 EMA를 쓰세요.

**평가**
9. 체크포인트는 val loss가 아니라 **closed-loop 성공률로 고르세요.** 예를 들어 S11은 val `action_mae`가 S9보다 나쁜데(0.1793 vs 0.1604)
   공식 평가 성공률은 같고 교란 조건에서는 훨씬 좋습니다.
10. **평가 노이즈를 감안하세요.** GPU 비결정성 때문에 경계에 있는 에피소드는 결과가 뒤집힙니다. 한 seed에서 1–2개 차이는 노이즈이므로,
    같은 장면 반복 실행(`repeat_scene.py`)과 여러 seed, 채굴한 어려운 장면 세트로 판단하세요.
    선택에 쓴 seed의 점수는 낙관적으로 나옵니다.

**실제 배포**
11. 시뮬레이션 100 %가 실제 성능을 보장하지 않습니다. `eval_robust.py`로 조명, 가림, 노이즈, 지연에서 성능이 얼마나 떨어지는지 확인하고,
    떨어지는 항목을 학습 증강에 넣으세요. S11은 정상 성능은 그대로 두고 시각 교란 평균을 90.8 %에서 97.6 %로 올렸습니다.

---

## 8. 한계

- 모든 결과는 시뮬레이션 결과입니다. 강건성 평가는 렌더링된 이미지와 관절 상태를 교란한 것이라 실제 로봇 실험을 대신하지 못합니다.
- 남은 실패 유형은 다음과 같습니다.
  - 기울어진 채로 내려가며 그리퍼를 반쯤 닫고 머뭇거리는 경우
  - yaw가 45°에 가까워 expert의 grasp 각도가 90° 뒤집히는 블록
  - 24 px 이상의 큰 카메라 이동
