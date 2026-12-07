# 모델 설계 제약 조건 (Model Design Constraints)

> 근거: docx(Final_Project_RL) · SPEC.md · README.md · model.py / train.py / policy.py / artifacts.py / evaluate_multitask.py 정독.
> `[실측]` 항목은 Phase 0 측정 결과로 채움.

## A. 규칙상 Hard constraint (어기면 실격 또는 평가 불가)

| # | 제약 | 근거 | 설계에 미치는 영향 |
|---|---|---|---|
| A1 | **총 파라미터 ≤ 50M (frozen 포함)** | docx §3-3 Limit, SPEC §9 `num_parameters` | 백본+트랜스포머+헤드 합계 기준. 안전하게 **state_dict 전체 numel(BN buffer 포함)** 로 계산. `train.py:253`이 출력하는 값은 buffer를 빼고 셈 |
| A2 | **checkpoint 폴더 ≤ 250MB** | docx §3-3 | fp32 기준 약 62M elements. A1이 더 빡빡함. fp16 저장은 불필요 |
| A3 | 입력: `front`/`wrist` (B,3,240,320) [0,1] RGB, `state` (B,7) z-normalized, `instruction` list[str] | model.py:36-43 | 이미지 normalization·resize·augmentation은 모두 모델 안에서 처리 |
| A4 | **task_id 사용 금지** | SPEC §2, docx §3-3 | 언어 이해 필수. task 5/7, 6/8은 단어 집합이 같음 → **어순 인식 encoder 필수** |
| A5 | 출력: `predict` → (B, chunk_size, 7) **normalized** | model.py:45-46, policy.py:129 | action chunking 구조가 기본. chunk_size=1도 가능 |
| A6 | 추론은 `ModelPolicy`가 수행: 매 `replan_every` step마다 predict, **temporal ensembling tau=0.1 고정** | policy.py:85-149 | tau를 바꾸려면 custom_policy 필요(규칙상 애매). chunk_size·replan_every로 간접 조절 |
| A7 | **단일 프레임 입력** (history 없음). `ModelPolicy.reset()`은 모델에 전달되지 않음 | policy.py:108-124 | 프레임 스택이나 RNN 상태가 필요하면 custom_policy.py가 필요 → 기본은 **stateless 단일 프레임 모델** |
| A8 | 체크포인트 = safetensors + config.json + npz + vocab.json, **pickle 금지** | SPEC §7, docx §4 | 모든 상태는 state_dict 또는 JSON kwargs에 들어 있어야 함 |
| A9 | `__init__` kwargs는 **JSON 직렬화 가능**해야 하고, 모델은 kwargs만으로 **결정적으로 재구성**돼야 함 (strict load) | artifacts.py:35-55, model.py:122-132 | `**kwargs` 금지. subclass에서도 인자를 모두 명시 |
| A10 | **평가 시 `__init__`가 다시 실행됨** → 네트워크 다운로드 금지 | artifacts.py:52-53 | pretrained 가중치는 `configure_optimizer()`(학습 때만 호출)에서 로드 |
| A11 | 패키지: `requirements.txt`에 있는 것만 사용 (torch 2.11, torchvision 0.26, numpy, opencv...). 추가 패키지는 **승인 필요** | SPEC §9 requirements-extra | `timm`/`transformers` 사용 불가 → pretrained는 **torchvision 모델만** (또는 model.py에 직접 구현 후 가중치 이식) |
| A12 | tokenizer 상태는 `word2idx`/`max_len` 속성(vocab.json) 또는 state_dict에만 저장됨 | train.py:272-273, artifacts.py:61-64 | HF tokenizer 같은 외부 파일 의존 불가 |
| A13 | 학습은 **고정된 train.py** 사용: 단일 GPU, 상수 LR, augmentation 없음, 모든 프레임이 샘플, val=`action_mae`로 best 선택 | train.py 전체 | augmentation·scheduler·EMA는 model.py hook으로만 가능 |
| A14 | predict가 NaN/잘못된 shape을 내면 **전체 평가가 중단됨** | evaluate_multitask.py:66-69 | predict 출력에 `nan_to_num` guard 추가 |
| A15 | 확률적 정책(diffusion 등)은 평가 때 torch seed가 고정되지 않음 | evaluate_multitask.py:137 | 결과 분산 증가. predict 안에서 고정 noise나 결정적 샘플링을 고려 |

## B. 실용적 제약 (점수·일정에 영향)

| # | 제약 | 값 | 영향 |
|---|---|---|---|
| B1 | 평가 1회 = 10 task × 50 ep × 최대 500 step = **최대 250k회 predict (batch 1)** | 실측: baseline 전체 평가 **1h15m** (실패 ep 대부분이 500 step을 다 채움, ep당 약 9 s, step당 약 18 ms = render+physics+predict 7 ms) | 무거운 모델은 TA 평가와 로컬 개발이 모두 느려짐 → **predict 지연 ≤ ~15-20ms 목표** (A5000 기준) |
| B2 | 실제 로봇(상위 3팀) | 20Hz (sim 기준, 실제 값은 미정) | 추론 ≤ 50ms 필요 |
| B3 | 학습 데이터 | 원본 50 ep/task + **자체 생성 데모** (TA 데이터 없음) | 데이터가 늘수록 큰 모델이 유리. 50개만으로는 pretrained 백본이 필수 |
| B4 | 학습 하드웨어 | RTX A5000 24GB ×4 (병렬 실험 4개) | batch·해상도 상한 `[실측]` |
| B5 | TA가 train.py로 재현할 가능성 | `train_hours` 기록 | 학습 시간이 너무 길면 불리할 수 있음 (TA에게 문의 필요) |
| B6 | 이미지 캐시 | 원본 500ep ≈ 40GB, ep당 약 80MB | 생성 데이터가 2000ep이면 캐시 약 160GB (`/data2` 여유 630GB) |

## C. 과제 특성에서 오는 요구사항

| # | 요구 | 이유 |
|---|---|---|
| C1 | 색상 구분 (빨강/노랑) | 모든 task. **hue augmentation 금지** |
| C2 | 관계 이해 ("on the plate", "not in the basket") | task 5~8: 옮길 블록 색이 50/50 랜덤 → 이미지에서 위치 관계를 판별해야 함 |
| C3 | 어순 이해 | 5↔7, 6↔8은 단어 집합이 같음 |
| C4 | 정밀한 grasp | 5cm 큐브, 그리퍼 최대 7.5cm, 큐브 yaw 랜덤 → wrist camera 해상도와 정밀도가 중요 |
| C5 | 다단계 장기 task | task 4 (블록 2개, 약 374 step), 진행 단계를 단일 프레임으로 추론해야 함 |
| C6 | 확실한 release | 성공 판정 = 그리퍼가 열린 상태(>0.5)로 5 step 유지 |
| C7 | stacking 정밀도 | task 9: 수평 오차 < 5cm, 높이 오차 < 1.5cm |

## D. 사용 가능한 pretrained 백본 — 실측 (torchvision 0.26, RTX A5000, batch=2 (카메라 2개), classifier 제외)

| backbone | params (M) | out ch | 120×160 fp32/bf16 (ms) | 240×320 fp32/bf16 (ms) |
|---|---|---|---|---|
| resnet18 | 11.19 | 512 | 1.80 / 2.23 | 1.78 / 2.20 |
| resnet34 | 21.30 | 512 | 3.32 / 4.06 | 3.21 / 3.95 |
| resnet50 | 23.56 | 2048 | 4.56 / 5.65 | 4.52 / 5.64 |
| efficientnet_b0 | 4.05 | 1280 | 6.09 / 7.14 | 6.16 / 7.15 |
| efficientnet_b3 | 10.78 | 1536 | 10.19 / 11.78 | 10.08 / 11.68 |
| mobilenet_v3_large | 3.00 | 960 | 4.68 / 5.66 | 4.68 / 5.59 |
| regnet_y_800mf | 5.68 | 784 | 6.39 / 7.70 | 6.51 / 7.74 |
| regnet_y_3_2gf | 17.99 | 1512 | 9.61 / 11.77 | 9.66 / 11.68 |
| convnext_tiny | 27.82 | 768 | 4.05 / 4.79 | 4.45 / 4.75 |
| efficientnet_v2_s | 20.33 | 1280 | 14.50 / 16.65 | 13.94 / 16.26 |
| swin_t | 27.52 | 768 | 9.26 / 10.35 | 9.74 / 10.58 |
| **ACT baseline predict 전체** | 24.38 (state_dict) | – | fp32 **7.18** / bf16 9.14 | – |

**해석**
- batch 1 추론은 **kernel launch overhead가 지배적**이라 해상도를 올려도 latency가 거의 같음 → **추론 기준으로는 고해상도 입력이 공짜** (학습 throughput에는 영향 있음)
- batch 1에서는 bf16 autocast가 오히려 느림 → `autocast_bf16`은 학습 속도용으로만 판단 (평가 때도 켜지므로 주의)
- depthwise conv 계열(EfficientNet, MobileNet, RegNet)은 batch 1에서 느림. **ResNet 계열과 ConvNeXt-T가 latency 효율이 가장 좋음**
- 50M 예산: ResNet18 2개(22.4M) 또는 공유 1개(11.2M), ResNet34 공유(21.3M), ConvNeXt-T 공유(27.8M) + transformer(약 5~20M)

## E. 데이터 실측 (tools/inspect_demos.py → logs/demo_profile.json)

- 500 ep, **총 102,850 프레임** (train 92,565 / val 10,285, seed 0 split). 캐시 45GB
- **에피소드 길이 고정**: 187 step (task 4는 374). **시간표 고정 스크립트**:
  - 0~37 접근 (site z≈0.15, 큐브 위) → 37~64 하강 (site z = 큐브 중심) → **65~74 그리퍼 닫기 ramp** (10 step) → 75~100 들어 올림 (z≈0.15) → 100~135 이동 → 135~156 하강 (z≈0.063, task 9는 0.105) → **157~165 열기 ramp** → 166~186 후퇴 (z≈0.154)
  - 그리퍼 yaw = 큐브 yaw mod π/2. 높이 0.15에서는 joint5가 한계(1.22)에 걸려 z축이 약 10° 기울어짐
  - 그리퍼 action은 연속값 ramp (값 19종). 큐브를 잡은 상태의 grip state ≈ 0.70
- 초기 state는 항상 home `[0, 1.57, -1.3485, 0, 0, 0, gripper=0]` (손가락이 닫힌 상태로 시작)
- **episode_0000 = seed 0의 첫 reset과 픽셀 단위로 일치** → 데이터는 seed 0 계열로 생성됨. **로컬 평가와 생성에 seed 0 금지**
- 관절 추종 오차 평균 0.02 rad (state[t+1] vs action[t])

## F. Baseline 평가 실측 (seed 101, checkpoint/act_baseline)

| task | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 평균 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 성공률 % | 8 | 10 | 10 | 10 | 0 | 8 | 10 | 0 | 6 | 2 | **6.4** |

- 50ep/task 기준 95% CI 폭이 ±7%p 수준 → 개선 폭이 작을 때는 seed를 여러 개 써서 평가해야 함

## G. 자체 데이터 수집 (scripted IK expert) 실측

- 원본 expert 역추적 결과: 고정 시간표(187 step), smoothstep 직교 보간 + slerp, grasp = 큐브 중심, place = 목적지 중심 xy, 안착 z + 0.03, yaw = 큐브 yaw를 π/2 주기로 [3π/4, 5π/4)에 맞춤 (원본 550건 중 539건 일치), task 9의 place 쪽 상공 z = 0.20
- `tools/expert.py` 충실도: seed 0 장면 9개에서 9/9 성공, 첫 성공 step 161로 원본과 같음, site 평균 차이 4mm, 관절 평균 차이 0.018 rad
- 성공률 (task당 60 seed): clean 96.7% (fallback 적용 시 100%), DART σ=0.03 87.8% (fallback 적용 시 97.5%)
- 생성 속도: 44 worker 기준 0.25 s/ep (2000 ep ≈ 8.4분). 디스크: npz 11.5MB/ep, 캐시 약 80MB/ep

## H. act_plus closed-loop 평가 및 추가 데이터 (2026-11-28)

| 실험 | 데이터 | 평가 (seed 101 / 202 / 303) |
|---|---|---|
| baseline ACT | 원본 50/task | 6.4% (seed 101) |
| S1-G0 act_plus | 원본 50/task, 40 epoch (best ep24) | 37.8% (seed 101): t0~9 = 26/22/27/23/8/22/21/14/17/9 /50 |
| S2 act_plus | 원본 + aug 250/task, 10 epoch | **94.8 / 95.0 / 96.8%, 평균 95.5%** |

- S1은 ep25 이후 train loss가 발산 (0.17 → 0.49, 상수 LR 1e-4). 데이터가 5배인 S2는 145k step에서도 안정적이었음
- S2 seed 101에서 가장 약한 task: task 4 (두 block) 42/50, task 6/8 46/50
- 생성 데이터 (모두 seed 0 및 평가 seed와 겹치지 않음):

| root | seed_base | 내용 | 개수 | 디스크 (npz + 캐시) |
|---|---|---|---|---|
| piper_data_aug | 10M | clean 60%, DART σ=0.03 ρ=0.8 40% | 200/task | 23 + 177 GB |
| piper_data_aug2 | 20M | clean 40%, DART σ=0.045 ρ=0.9 60% | 100/task | 12 + 89 GB |
| piper_data_rec | 30M | 회복 데이터: cart/joint/miss/drop = 48/26/41/35, 25%는 DART σ=0.02 | 150/task | 약 14 + 101 GB |

- DART 강도에 따른 expert 성공률 (16 seed, task 0/4/6/9): σ=0.03 ρ=0.8에서 63/64, σ=0.045 ρ=0.9에서 48/64, σ=0.06에서 36~39/64 → σ=0.045를 채택 (noise 재시도 3회로 보완)
- 블록을 쥐고 있을 때 grip_state는 약 0.70 (손가락이 블록에 막힘), 비어 있는 채로 닫히면 약 0 → 회복 데이터에서 in-hand 판정의 기준

### H-2. 실패 분석과 어려운 장면 데이터 (2026-11-29)

| 실험 | seed 101 / 202 / 303 | 평균 |
|---|---|---|
| S3 act_plus (mix5 500/task, best ep4) | 97.0 / 95.6 / 97.4 | **96.7%** |
| S3-norec (350/task, best ep6) | 97.0 / 95.2 / 98.0 | **96.7%** |

- S3 실패 50건 / 1500 ep: **모두** canonical grasp의 j4 여유가 0.03 rad 미만인 장면에서 발생 (여유 <0.01: 244장면, 실패율 19% / 0.01~0.03: 83장면, 5% / ≥0.03: 1173장면, 0%)
- canonical expert가 실패하는 장면 61개 (4%) 중 정책 성공 37개. task 4가 13개 중 12개 실패로 가장 큼
- 90° 회전 grasp는 j4 여유를 늘리지 못함 (여유는 도달 거리로 결정됨). 해당 장면에서 expert는 방향을 희생하고 위치를 맞추는 방식(w_ori schedule)으로 성공
- 생성 데이터: piper_data_hard (40M, 477 ep), piper_data_dagger (45M, 366 ep, S3 정책 rollout + PlanExpert 인계)
- EGL renderer는 처음 렌더링한 프레임만 다르게 나옴 (픽셀의 61%, 최대 29 단계 차이) → 생성기에서 renderer를 만든 직후 한 번 미리 렌더링. 기존 데이터에는 worker·task마다 최대 1프레임 영향 (평가도 task마다 첫 프레임이 같은 조건)
- 디스크: /data2 여유 약 68GB (캐시 합계: aug 177 + aug2 89 + rec 101 + hard 44 + dagger 약 28 GB)

### H-3. cosine LR + 추가 데이터 결과 (2026-11-29)

| 실험 | 데이터 | seed 101 / 202 / 303 | 평균 |
|---|---|---|---|
| S4 act_plus_cos | mix5 (500/task, rec 포함) | 97.6 / 96.6 / 98.4 | 97.5% |
| S4-norec act_plus_cos | 350/task (rec 제외) | 96.0 / 95.6 / 97.4 | 96.3% |
| S5 act_plus_cos180k | mix6 (+hard +dagger) | 99.8 / 99.0 / 99.6 | **99.5%** |
| S5-nodagger | mix6nd (+hard) | 97.2 / 96.8 / 98.0 | 97.3% |

- cosine decay로 발산이 사라짐 (train/val 모두 끝까지 단조 감소)
- 효과 크기: 회복 데이터 +1.2%p (S4), DAgger 데이터 +2.1%p (S5). 모델당 1500 ep 기준 표준오차 약 0.4%p

### H-4. S6/S7 결과와 최종 데이터 구성 (2026-11-30)

| 실험 | 데이터 | seed 101 / 202 / 303 | 평균 | 실패 / 1500 |
|---|---|---|---|---|
| S5 act_plus_cos180k | mix6 | 99.8 / 99.0 / 99.6 | 99.47% | 8 |
| S6 act_plus_cos206k | mix7 (+hard2 +dagger2) | 100 / 100 / 99.2 | 99.73% | 4 |
| S6 d384 | mix7 | 99.8 / 99.6 / 99.8 | 99.73% | 4 |
| **S7 act_plus_cos278k** | **mix8 (+dagger3)** | **100 / 99.6 / 99.8** | **99.80%** | **3 (task 4)** |
| S7 d384 | mix8 | 99.8 / 99.6 / 99.6 | 99.67% | 5 |

최종 학습 세트 `piper_data_mix8` (7076 ep, 124만 frames)의 구성:

| root | 내용 | ep | 저장 위치 |
|---|---|---|---|
| piper_data | 공식 원본 | 500 | /data2 |
| piper_data_aug | clean + DART σ0.03 | 2000 | /data2 |
| piper_data_aug2 | clean + DART σ0.045 ρ0.9 | 1000 | /data2 |
| piper_data_rec | 회복 (cart/joint/miss/drop) | 1500 | /data2 |
| piper_data_hard | 어려운 장면 demo | 477 | **<data3>/rl_data** (symlink) |
| piper_data_dagger | DAgger 1차 (S3 정책) | 366 | /data2 |
| piper_data_hard2 | 어려운 장면 grasp clip | 849 | /data2 |
| piper_data_dagger2 | DAgger 2차 (S4 정책) | 232 | /data2 |
| piper_data_dagger3 | DAgger 3차 (S5 정책) | 152 | /data2 |

- 캐시 (`<root>_cache`)는 npz에서 다시 만들 수 있음 (`tools/make_mix.py --build-cache` 또는 train.py가 자동 생성)
- 합본을 다시 만들 때: `python tools/make_mix.py --out piper_data_mix8 --orig piper_data --aug piper_data_aug piper_data_aug2 piper_data_rec piper_data_hard piper_data_dagger piper_data_hard2 piper_data_dagger2 piper_data_dagger3`

### H-5. task 4 실패 분석과 TILT-R (2026-11-30)

**분석** (S7, task 4 새 seed 16개 × 50 = 800 ep → 791 성공, 98.9%; 실패 9건 재실행 기록, scratchpad t4diag_*.jsonl)
- 6/9: 두 번째 pick(노랑)이 먼 모서리(x 0.38-0.42, |y| 0.2-0.29)에 있을 때 z≈0.066에서 j4가 포화된 채 내려갔다 올라갔다를 반복 → 500 step 초과
- 2/9: 첫 pick(빨강)이 먼 모서리라 재시도에 240-280 step 소모 → 두 번째 carry 도중 시간 초과. 1/9: 두 블록 간격 7.7cm, 블록 위 z 0.13에서 정지
- 노랑 grasp j4 여유 <0.01인 장면의 실패율 4.1%, ≥0.03이면 0.3%. 실패 장면은 블록 간 거리 중앙값 0.46m (성공 장면 0.19m)
- 원인 (설계 workflow 3안 + 심사로 확인): (1) canonical top-down 하강 자체가 먼 위치에서 j4를 포화시켜 손가락이 블록 윗면에 걸림 (정책의 정지 지점과 같음), (2) label 충돌 — task 4의 낮은/열린/j4 포화 pre-grasp 상태에서 nominal 데이터는 100% '하강'인데 DAgger/회복 데이터(PlanExpert의 j4 규칙)는 '상승' 632/1846 → 결정적 회귀 모델이 진동, (3) task 4는 nominal 374 step이라 재시도할 여유가 126 step뿐

**TILT-R (DAgger 대체 알고리즘)**
- TiltGraspExpert: 하강 중 j4 여유 ≥0.08을 유지하는 가장 작은 기울기 beta*(손가락 닫힘 축 기준 바깥쪽, ≤0.4 rad)를 장면별 kinematic dry run으로 선택. 여유가 충분한 장면은 beta=0이라 기존 label과 완전히 같음. gate: S7 실패 장면 9/9 (canonical 5/9), 어려운 장면 40/40 (33/40), 무작위 30/30 (27/30)
- TiltPlanExpert: 낮은 위치에서 블록 4cm 이내·yaw 0.35 rad 이내이면 상승하지 않고 기울인 채 바로 재하강 (beta는 같은 장면 기준이라 nominal과 정확히 일치). 정지 상태 40개에서 회복 36/40, 총 389 step (기존 30/40, 437 step)
- 충돌 데이터 제외 (tools/scan_conflicts.py): pre-grasp label의 j4 여유 <0.08 (기울여야 할 하강) 또는 낮은 정렬 상태에서 상승 → task 4 830개 중 629개 제외, 해당 캐시 77GB 삭제 (npz는 유지)
- 새 데이터 (모두 정책 없이 생성, seed_base 90M):

| root | 내용 | ep | frames |
|---|---|---|---|
| piper_data_t4full | 어려운 장면(블록 간 거리 >0.4m 절반) 전체 에피소드, DART 40% | 140 | 52k |
| piper_data_t4full2 | 무작위 장면 전체 에피소드 | 100 | 37k |
| piper_data_t4c1 | 먼 pick의 grasp 구간 clip, DART 60% | 120 | 11k |
| piper_data_t4c2 | 시뮬레이터 분기 회복 clip (stall 118 / tilt_offset 75 / hover 61 / air 43), 총 길이 ≤490 step 검사 | 297 | 21k |

- 위 4개 root는 npz가 <data3>/rl_data/ (symlink), 캐시는 /data2
- 리뷰 workflow 2회로 결함 수정 (회복 시 beta가 시작 자세 때문에 항상 최대치가 되던 문제, 3cm funnel 경계의 상승/하강 분기, 제외 기준 0.02→0.08, make_mix --exclude 경로 매칭)
- 합본: piper_data_mix9 (7104 ep, 119만 frames, task 4 858 ep), ablation piper_data_mix9x (제외만, 6447 ep)
- 학습: S8 = act_plus_cos268k × seed 0/1/2 (mix9), S8-excl = act_plus_cos240k (mix9x), 각 8 epoch

**S8 결과 (2026-12-01)** — task 4 진단 800 ep (S7과 같은 16 seed) + 전체 10 task × seed 101/202/303 (1500 ep)

| 모델 | task 4 (800) | S7 실패→성공 / S7 성공→실패 | 전체 평균 | 실패 수 (task별) |
|---|---|---|---|---|
| S7 mix8 | 791 (98.88%) | – | 99.80% (100/99.6/99.8) | 3 (t4 3) |
| S8 seed0 (발산, ep4 best) | 795 (99.38%) | 8 / 4 | 99.60% (99.6/99.4/99.8) | 6 (t5 2, t6 1, t7 1, t9 2) |
| **S8 seed1** | **798 (99.75%)** | **8 / 1** | **99.93% (100/99.8/100)** | **1 (t5 1)** |
| S8 seed2 | 798 (99.75%) | 8 / 1 | 99.87% (99.8/99.8/100) | 2 (t2 1, t4 1) |
| S8-excl (제외만, TILT-R 데이터 없음) | 766 (95.75%) | 7 / 32 | 99.27% (99.6/98.8/99.4) | 11 (t0 1, t4 5, t5 2, t9 3) |

- task 4 합산 950 ep: S7 12 실패 → S8 seed1 2, seed2 3. S7 실패 9장면 중 8개를 세 seed 모두 성공
- ablation: 충돌 데이터만 제외하면 task 4가 오히려 크게 하락 (98.9→95.8%). 개선은 TILT-R 데이터(657 ep) 덕분이며, 제외는 대체 데이터와 함께여야 의미가 있음
- task 0/1 회귀 없음 (S8 세 seed 모두 task 0/1 실패 0)
- seed0은 ep4 이후 loss 발산 → 다른 task 실패가 늘어남. 안정적으로 학습된 seed1/2는 비슷한 수준
- 최종 checkpoint: `checkpoint/s8_mix9_seed1` (act_plus_cos268k, 130.9MB)
