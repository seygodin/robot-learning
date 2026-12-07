# 모델 재설계: `act_plus`

> 근거: docs/CONSTRAINTS.md의 제약을 바탕으로 설계안 4개를 독립적으로 만들고 실측함
> (act_plus-47M / generative(flow-matching) / LQ-Spatial(keypoint) / pragmatic).
> 이를 3개 관점(성공률 · 규칙 준수 · 엔지니어링)으로 심사한 뒤 종합함.
> 코드: `model.py` 하단 (`@register_model("act_plus")` 외 variant 6개). 검증 스크립트: `tools/check_model.py`.

## 1. 설계 원칙 (제약 → 결정)

| 제약 / 관찰 | 결정 |
|---|---|
| 50M 이하 (A1), batch-1 latency는 launch overhead가 지배 (D) | ImageNet **ResNet18 ×2** (카메라별), **240×320 원본 해상도** (추론 비용 거의 동일) |
| 데이터가 적음 (원본 50 ep/task) | **pretrained + FrozenBatchNorm2d**, trunk LR ×0.1 |
| pretrained 로드는 `__init__` 금지 (A10) | `configure_optimizer()`에서만 ImageNet 가중치 로드. eval 재구성 시 다운로드 0회 |
| task_id 금지, 5↔7 / 6↔8 단어 집합이 같음 (A4, C3) | **어순 인식 word transformer** (CLS + 학습형 절대 위치 임베딩) |
| task 5~8에서 블록 색이 랜덤이고 관계 이해 필요 (C2), baseline이 **잘못된 색을 집는** 실패 | 언어 CLS로 **ResNet 각 stage 뒤에 FiLM** (zero-init → step 0은 순수 pretrained). word token도 fusion에 투입 |
| expert가 결정적·시간 스크립트형 → 행동 분포가 unimodal | **CVAE 제거**, 결정적 L1 chunk 회귀 (A15 확률성 문제도 함께 해결) |
| 성공 판정 = 그리퍼 열림 유지 (C6) | 그리퍼 차원 loss 가중치 ×2 |
| train.py에 augmentation, scheduler, EMA가 없음 (A13) | 모두 model hook으로 구현: `compute_loss` (aug), optimizer step hook (warmup / cosine, EMA), `train()` override (EMA swap) |
| batch 1에서는 bf16이 더 느림 | `autocast_bf16` property = 학습 중에만 True. 평가는 fp32 |
| NaN 출력 시 평가 전체가 중단됨 (A14) | `nan_to_num` + clamp ±20 |

## 2. 구조 (core `act_plus`, d=256)

```
instruction ─► WordEncoder (Emb + CLS + abs pos, 2L pre-norm TF) ─► CLS ─┬─► FiLM γ,β (stage 1~4) ×2 cams
                                                                         └─► word tokens (L+1) ──────────┐
front 240×320 ─► ResNet18(FrozenBN)+FiLM ─► layer4 8×10 ─► 1×1 conv ─► 80 tok + pos/type ──────────────┤
wrist 240×320 ─► ResNet18(FrozenBN)+FiLM ─► layer4 8×10 ─► 1×1 conv ─► 80 tok + pos/type ──────────────┤
state (7) ─► MLP ─► 1 tok ───────────────────────────────────────────────────────────────────────────────┤
                         [optional] keypoint slots (언어 query → 카메라별 soft-argmax) 2K tok ──────────┤
                                                                                                         ▼
                                  Transformer Encoder 4L (d256, 8h, FF1024, pre-norm) ── memory
                                  Transformer Decoder 4L, chunk_size개 learned query ─► Linear ─► (B, 50, 7)
```

- chunk_size 50, `replan_every=1`. temporal ensembling은 ModelPolicy 기본값 (tau 0.1)
- 정규화 상수, ensemble 가중치, Piper FK 체인, 카메라 외부 파라미터는 **non-persistent buffer** → state_dict에 포함되지 않음
- `__init__`에서 state_dict 전체 numel이 49.5M 이하인지 assert

## 3. 학습 레시피 (모두 model.py 안에 있음)

- **Loss**: valid step에 대한 masked L1, 가중치 [1,1,1,1,1,1,2] (train.py `action_mae`와 같은 스케일)
  - 옵션: `fk_weight` (예측/정답 관절 → FK grasp-site 궤적 L1)
  - 옵션: `kp_weight` (pick/place 지점을 FK로 투영한 heatmap CE와 좌표 L1)
- **Augmentation** (`self.training`일 때만, GPU, 샘플마다): 카메라별 ±8 px 평행이동 (border padding), 밝기·대비 ±10%, state noise σ=0.02. **hue/saturation/zoom/반사는 사용 안 함** (색이 핵심 정보이고, front 화면의 위치가 곧 목표 좌표이기 때문)
- **Optimizer**: AdamW
  - trunk LR ×0.1, weight decay 1e-4 (bias / norm / embedding 제외)
  - warmup 1000 step 이후 상수 LR (`total_steps>0`이면 cosine)
  - EMA 0.9995 (`train(False)`일 때 EMA 가중치로 swap → val과 저장 모두 EMA 기준)
  - grad clip 1.0, 학습 중 bf16
- **TA가 hook 사용을 문제 삼을 경우의 fallback**: 코드 수정 없이 `ema_decay=0, warmup_steps=0`

## 4. 실측 (RTX A5000)

| variant | 설정 | state_dict numel | ckpt | predict eager (ms) | train step bf16 b32 |
|---|---|---|---|---|---|
| `act` (baseline) | ResNet18 scratch + CVAE | 24.38M | 97.5 MB | 7.2~8.9 | – |
| **`act_plus`** | core | **32.71M** | **130.9 MB** | 11.3~14.7 | ~100 ms, 3.1 GB |
| `act_plus_fk` | + FK loss | 32.71M | 130.9 MB | = | ~100 ms |
| `act_plus_kp` | + keypoint slots 4개 | 34.43M | 137.7 MB | 13~17 | ~115 ms |
| `act_plus_fkkp` | fk + kp | 34.43M | 137.7 MB | 13~17 | ~117 ms |
| `act_plus_half` | 입력 0.5배 해상도 | 32.68M | – | ~11.5 | ~70 ms |
| `act_plus_d384` | d=384 (데이터 확장용) | 44.61M | 178.5 MB | ~12~15 | ~102 ms |

- `tools/check_model.py` 독립 검증 결과:
  - 모든 variant가 50M / 250 MB 이하이고 파일 형식이 safetensors / json / npz
  - strict reload 결과 차이 0.0, 반복 출력 차이 0.0
  - NaN state를 넣어도 출력이 유한함 (baseline ACT는 NaN을 출력)
  - eval 시 fp32, `__init__`과 load 과정에서 hub 접근 0회
- CUDA graph (환경변수 `ACTPLUS_CUDA_GRAPH=1`일 때만 켜짐, 로컬 평가 가속용): 3.1 ms, eager와 출력 차이 0.0. TA 평가 경로(eager)에는 영향 없음
- 짧은 실데이터 학습 (10 demo/task, 6 epoch, 약 3.5k step), best val action_mae:
  - ACT 1.242 → act_plus **0.586 (−53%)**, fkkp 0.578
  - fingertip 오차 3.13 → 2.62 cm (fk loss 효과)
  - **closed-loop 성공률은 아직 측정하지 않음** → S1에서 측정

## 5. 채택하지 않은 아이디어

| 아이디어 | 이유 |
|---|---|
| Flow-matching / diffusion head | 결정적 ODE 샘플이면 결과가 L1 median과 사실상 같음. latency 위험 (eager ~45 ms). A/B 결과 이득 없음 |
| CVAE | expert가 결정적이고, 추론 시 z=0이라 학습/추론 불일치 |
| 학습형 BN + EMA | BN 통계 불일치로 val spike 발생 → FrozenBN이 더 안정적 |
| d384 / 47M를 기본값으로 | 여유가 2.7M뿐. 데이터 확장 단계 ablation으로 남김 |
| 큰 zoom/shift aug, reflection padding | 배치 정밀도 손상, 가장자리에 가짜 블록이 생김 |
| custom_policy.py (tau 변경, 프레임 히스토리) | 규칙상 애매함. stateless 단일 프레임 + 기본 ModelPolicy로 충분 |
| ResNet34 / ConvNeXt-T | 데이터 확장 후 성능이 정체될 때만 재검토 |

## 6. Ablation 계획 (GPU 4개, 각 GPU에 run 1개)

1. **S0 smoke** (30분): `tools/check_model.py`, mini 데이터로 train.py 1 epoch, ModelPolicy로 1 episode 영상
2. **S1** (원본 50 demo/task, 40 epoch ≈ 116k step, 각 3.5~4 h): G0 `act_plus` / G1 `_fk` / G2 `_kp` / G3 `_half`
   - seed 101로 1차 선별 → 상위 2개를 202, 303에서 재평가. 3 seed 평균 +3pp 이상이면 채택
3. **S2** (생성 데이터 포함 약 200 demo/task, 약 12 epoch, EMA 0.9998): S1 winner R
   - R + cosine
   - R + d384
   - R의 DART 데이터 vs clean 데이터 비교
4. **S3** 최종: 최대 데이터로 학습 seed 2개 → 3 seed closed-loop 성공률로 선택 → gate 통과 → manifest 작성

데이터 양에 따른 step 예산: S(E) = 116k × max(1, E/100)^0.25 (E = demo/task)

| demo/task | epoch | step |
|---|---|---|
| 50 | 40 | 116k |
| 100 | 20 | 116k |
| 200 | 12 | 139k |
| 300 | 9 | 156k |

## 7. 데이터 생성 요구사항 (→ Phase 4)

- 포맷: 원본과 같은 npz (front / wrist uint8, state / action float32, instruction, task_id)
  - 별도 root (`piper_data_aug`)에 저장하고, 학습할 때는 symlink로 합본 root를 만듦
- **Expert 충실도**: 원본과 같은 시간표 (187 / 374 step), 같은 gripper ramp 값, yaw 규칙, grasp / place 기준점. 이렇게 해야 L1 label이 unimodal로 유지됨
- 성공한 episode만 저장. seed는 0과 평가 seed(101 / 202 / 303)를 피함
- **DART**: episode의 30~50%에서 실행 명령에 σ 0.02~0.05 rad 잡음을 넣고, label은 clean expert 명령으로 기록 → 회복 상태를 학습 데이터에 포함 (baseline의 hovering / stall 실패에 대응)
- task 4·5~8·9는 S1 결과를 본 뒤 약 1.5배 oversample. task 5~8은 색 50/50

## 8. 남은 위험

- closed-loop 성공률을 아직 측정하지 않았음 (모든 근거가 오프라인 지표)
- EMA / LR hook의 규칙 해석 (TA 확인 필요, fallback 있음)
- 단일 프레임 phase 모호성 (task 4 0%) → 데이터(DART, oversampling)로 해결
- val action_mae는 checkpoint 선택 기준으로 약함 → snapshot watcher를 두고 rollout으로 선택
- 이미지 캐시 IO (ep당 약 80 MB; 200~300 demo/task 기준 약 160~240 GB)
