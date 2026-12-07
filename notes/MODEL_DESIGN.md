# Model redesign: `act_plus`

> Basis: we built 4 design proposals independently from the constraints in docs/CONSTRAINTS.md and measured each one
> (act_plus-47M / generative(flow-matching) / LQ-Spatial(keypoint) / pragmatic).
> We reviewed them from 3 viewpoints (success rate · rule compliance · engineering) and then merged them.
> Code: bottom of `model.py` (`@register_model("act_plus")` plus 6 variants). Verification script: `tools/check_model.py`.

## 1. Design principles (constraint → decision)

| Constraint / observation | Decision |
|---|---|
| At most 50M (A1). Batch-1 latency is dominated by launch overhead (D) | ImageNet **ResNet18 ×2** (one per camera), **240×320 native resolution** (inference cost is almost the same) |
| Little data (original 50 ep/task) | **pretrained + FrozenBatchNorm2d**, trunk LR ×0.1 |
| Pretrained loading is not allowed in `__init__` (A10) | Load ImageNet weights only in `configure_optimizer()`. 0 downloads when rebuilding for eval |
| task_id is not allowed. 5↔7 / 6↔8 use the same word set (A4, C3) | **Word-order-aware word transformer** (CLS + learned absolute position embedding) |
| In tasks 5~8 the block colors are random and the model must understand relations (C2). Baseline fails by **picking the wrong color** | Language CLS drives **FiLM after each ResNet stage** (zero-init → step 0 is pure pretrained). Word tokens also go into fusion |
| The expert is deterministic and time-scripted → the action distribution is unimodal | **Remove the CVAE**, deterministic L1 chunk regression (this also fixes the A15 stochasticity issue) |
| Success check = gripper stays open (C6) | Loss weight ×2 on the gripper dimension |
| train.py has no augmentation, scheduler or EMA (A13) | All implemented as model hooks: `compute_loss` (aug), optimizer step hook (warmup / cosine, EMA), `train()` override (EMA swap) |
| bf16 is slower at batch 1 | `autocast_bf16` property = True only during training. Evaluation runs in fp32 |
| A NaN output stops the whole evaluation (A14) | `nan_to_num` + clamp ±20 |

## 2. Architecture (core `act_plus`, d=256)

```
instruction ─► WordEncoder (Emb + CLS + abs pos, 2L pre-norm TF) ─► CLS ─┬─► FiLM γ,β (stage 1~4) ×2 cams
                                                                         └─► word tokens (L+1) ──────────┐
front 240×320 ─► ResNet18(FrozenBN)+FiLM ─► layer4 8×10 ─► 1×1 conv ─► 80 tok + pos/type ──────────────┤
wrist 240×320 ─► ResNet18(FrozenBN)+FiLM ─► layer4 8×10 ─► 1×1 conv ─► 80 tok + pos/type ──────────────┤
state (7) ─► MLP ─► 1 tok ───────────────────────────────────────────────────────────────────────────────┤
                         [optional] keypoint slots (language query → per-camera soft-argmax) 2K tok ─────┤
                                                                                                         ▼
                                  Transformer Encoder 4L (d256, 8h, FF1024, pre-norm) ── memory
                                  Transformer Decoder 4L, chunk_size learned queries ─► Linear ─► (B, 50, 7)
```

- chunk_size 50, `replan_every=1`. Temporal ensembling uses the ModelPolicy default (tau 0.1)
- Normalization constants, ensemble weights, the Piper FK chain and camera extrinsics are **non-persistent buffers** → they are not in the state_dict
- `__init__` asserts that the total state_dict numel is at most 49.5M

## 3. Training recipe (all inside model.py)

- **Loss**: masked L1 over valid steps, weights [1,1,1,1,1,1,2] (same scale as train.py `action_mae`)
  - Option: `fk_weight` (predicted/target joints → FK grasp-site trajectory L1)
  - Option: `kp_weight` (heatmap CE and coordinate L1 against pick/place points projected with FK)
- **Augmentation** (only when `self.training`, on GPU, per sample): per-camera ±8 px translation (border padding), brightness and contrast ±10%, state noise σ=0.02. **No hue/saturation/zoom/reflection** (color is key information, and the position in the front view is the target coordinate itself)
- **Optimizer**: AdamW
  - trunk LR ×0.1, weight decay 1e-4 (excluding bias / norm / embedding)
  - constant LR after 1000 warmup steps (cosine if `total_steps>0`)
  - EMA 0.9995 (swap to EMA weights on `train(False)` → both val and saving use EMA)
  - grad clip 1.0, bf16 during training
- **Fallback if the TA objects to the hooks**: `ema_decay=0, warmup_steps=0`, with no code changes

## 4. Measurements (RTX A5000)

| variant | setting | state_dict numel | ckpt | predict eager (ms) | train step bf16 b32 |
|---|---|---|---|---|---|
| `act` (baseline) | ResNet18 scratch + CVAE | 24.38M | 97.5 MB | 7.2~8.9 | – |
| **`act_plus`** | core | **32.71M** | **130.9 MB** | 11.3~14.7 | ~100 ms, 3.1 GB |
| `act_plus_fk` | + FK loss | 32.71M | 130.9 MB | = | ~100 ms |
| `act_plus_kp` | + 4 keypoint slots | 34.43M | 137.7 MB | 13~17 | ~115 ms |
| `act_plus_fkkp` | fk + kp | 34.43M | 137.7 MB | 13~17 | ~117 ms |
| `act_plus_half` | 0.5× input resolution | 32.68M | – | ~11.5 | ~70 ms |
| `act_plus_d384` | d=384 (for data scale-up) | 44.61M | 178.5 MB | ~12~15 | ~102 ms |

- Independent verification with `tools/check_model.py`:
  - Every variant is under 50M / 250 MB, and the file formats are safetensors / json / npz
  - Strict reload difference 0.0, repeated-output difference 0.0
  - Output stays finite even with a NaN state input (baseline ACT outputs NaN)
  - fp32 at eval, 0 hub accesses during `__init__` and loading
- CUDA graph (on only when the environment variable `ACTPLUS_CUDA_GRAPH=1` is set, to speed up local evaluation): 3.1 ms, output difference from eager 0.0. No effect on the TA evaluation path (eager)
- Short training on real data (10 demo/task, 6 epoch, about 3.5k step), best val action_mae:
  - ACT 1.242 → act_plus **0.586 (−53%)**, fkkp 0.578
  - fingertip error 3.13 → 2.62 cm (effect of the fk loss)
  - **Closed-loop success rate not measured yet** → measure in S1

## 5. Ideas not adopted

| Idea | Reason |
|---|---|
| Flow-matching / diffusion head | With deterministic ODE sampling the result is practically the same as the L1 median. Latency risk (eager ~45 ms). No gain in A/B |
| CVAE | The expert is deterministic, and z=0 at inference causes a train/inference mismatch |
| Learned BN + EMA | BN statistics mismatch causes val spikes → FrozenBN is more stable |
| d384 / 47M as the default | Only 2.7M of headroom. Kept as an ablation for the data scale-up stage |
| Large zoom/shift aug, reflection padding | Hurts placement precision, creates fake blocks at the edges |
| custom_policy.py (changing tau, frame history) | Ambiguous under the rules. Stateless single frame + default ModelPolicy is enough |
| ResNet34 / ConvNeXt-T | Revisit only if performance plateaus after the data scale-up |

## 6. Ablation plan (4 GPUs, 1 run per GPU)

1. **S0 smoke** (30 min): `tools/check_model.py`, train.py 1 epoch on mini data, 1 episode video with ModelPolicy
2. **S1** (original 50 demo/task, 40 epoch ≈ 116k step, 3.5~4 h each): G0 `act_plus` / G1 `_fk` / G2 `_kp` / G3 `_half`
   - First screening with seed 101 → re-evaluate the top 2 on 202 and 303. Adopt if the 3-seed mean is +3pp or more
3. **S2** (about 200 demo/task including generated data, about 12 epoch, EMA 0.9998): S1 winner R
   - R + cosine
   - R + d384
   - R on DART data vs clean data
4. **S3** final: train 2 seeds on the maximum data → pick by 3-seed closed-loop success rate → pass the gate → write the manifest

Step budget by data size: S(E) = 116k × max(1, E/100)^0.25 (E = demo/task)

| demo/task | epoch | step |
|---|---|---|
| 50 | 40 | 116k |
| 100 | 20 | 116k |
| 200 | 12 | 139k |
| 300 | 9 | 156k |

## 7. Data generation requirements (→ Phase 4)

- Format: same npz as the original (front / wrist uint8, state / action float32, instruction, task_id)
  - Store under a separate root (`piper_data_aug`). For training, build a merged root with symlinks
- **Expert fidelity**: same timetable as the original (187 / 374 step), same gripper ramp values, yaw rule, grasp / place reference points. This keeps the L1 labels unimodal
- Save only successful episodes. Seeds avoid 0 and the evaluation seeds (101 / 202 / 303)
- **DART**: in 30~50% of episodes, add σ 0.02~0.05 rad noise to the executed command, and record the clean expert command as the label → recovery states end up in the training data (addresses the baseline's hovering / stall failures)
- Oversample tasks 4 · 5~8 · 9 by about 1.5× after seeing the S1 results. Tasks 5~8 use a 50/50 color split

## 8. Remaining risks

- Closed-loop success rate not measured yet (all evidence is offline metrics)
- Rule interpretation of the EMA / LR hooks (needs TA confirmation; a fallback exists)
- Single-frame phase ambiguity (task 4 0%) → solve with data (DART, oversampling)
- val action_mae is a weak checkpoint selection criterion → run a snapshot watcher and select by rollout
- Image cache IO (about 80 MB per ep; about 160~240 GB at 200~300 demo/task)
