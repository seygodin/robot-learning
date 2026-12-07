# Model Design Constraints

> Sources: close reading of docx(Final_Project_RL) · SPEC.md · README.md · model.py / train.py / policy.py / artifacts.py / evaluate_multitask.py.
> `[measured]` items are filled with Phase 0 measurement results.

## A. Hard constraints from the rules (violation means disqualification or no evaluation)

| # | Constraint | Source | Design impact |
|---|---|---|---|
| A1 | **Total parameters ≤ 50M (including frozen)** | docx §3-3 Limit, SPEC §9 `num_parameters` | Counts the sum of backbone + transformer + heads. To be safe, count **numel of the whole state_dict (including BN buffers)**. The value printed by `train.py:253` excludes buffers |
| A2 | **checkpoint folder ≤ 250MB** | docx §3-3 | About 62M elements in fp32. A1 is tighter. fp16 saving is not needed |
| A3 | Inputs: `front`/`wrist` (B,3,240,320) [0,1] RGB, `state` (B,7) z-normalized, `instruction` list[str] | model.py:36-43 | Image normalization, resize and augmentation are all done inside the model |
| A4 | **No use of task_id** | SPEC §2, docx §3-3 | Language understanding is required. Tasks 5/7 and 6/8 have the same word sets → **a word-order-aware encoder is required** |
| A5 | Output: `predict` → (B, chunk_size, 7) **normalized** | model.py:45-46, policy.py:129 | Action chunking is the default structure. chunk_size=1 is also possible |
| A6 | Inference is run by `ModelPolicy`: predict every `replan_every` steps, **temporal ensembling tau=0.1 fixed** | policy.py:85-149 | Changing tau needs a custom_policy (unclear under the rules). Tune indirectly with chunk_size and replan_every |
| A7 | **Single-frame input** (no history). `ModelPolicy.reset()` is not passed to the model | policy.py:108-124 | Frame stacking or RNN state needs custom_policy.py → default is a **stateless single-frame model** |
| A8 | Checkpoint = safetensors + config.json + npz + vocab.json, **no pickle** | SPEC §7, docx §4 | All state must be in the state_dict or in JSON kwargs |
| A9 | `__init__` kwargs must be **JSON-serializable**, and the model must be **deterministically rebuilt** from the kwargs alone (strict load) | artifacts.py:35-55, model.py:122-132 | No `**kwargs`. Subclasses must also list every argument explicitly |
| A10 | **`__init__` runs again at evaluation** → no network downloads | artifacts.py:52-53 | Load pretrained weights in `configure_optimizer()` (called only during training) |
| A11 | Packages: only those in `requirements.txt` (torch 2.11, torchvision 0.26, numpy, opencv...). Extra packages **need approval** | SPEC §9 requirements-extra | `timm`/`transformers` cannot be used → pretrained means **torchvision models only** (or implement in model.py and port the weights) |
| A12 | Tokenizer state is saved only in the `word2idx`/`max_len` attributes (vocab.json) or in the state_dict | train.py:272-273, artifacts.py:61-64 | Cannot depend on external files such as an HF tokenizer |
| A13 | Training uses the **fixed train.py**: single GPU, constant LR, no augmentation, every frame is a sample, best chosen by val=`action_mae` | train.py whole file | Augmentation, scheduler and EMA are only possible through model.py hooks |
| A14 | If predict returns NaN or a wrong shape, **the whole evaluation stops** | evaluate_multitask.py:66-69 | Add a `nan_to_num` guard to the predict output |
| A15 | For stochastic policies (diffusion etc.) the torch seed is not fixed at evaluation | evaluate_multitask.py:137 | Higher result variance. Consider fixed noise or deterministic sampling inside predict |

## B. Practical constraints (affect score and schedule)

| # | Constraint | Value | Impact |
|---|---|---|---|
| B1 | One evaluation = 10 tasks × 50 ep × up to 500 steps = **up to 250k predict calls (batch 1)** | Measured: full baseline evaluation **1h15m** (most failed eps run the full 500 steps, about 9 s per ep, about 18 ms per step = render+physics+predict 7 ms) | A heavy model slows both TA evaluation and local development → **target predict latency ≤ ~15-20ms** (on A5000) |
| B2 | Real robot (top 3 teams) | 20Hz (sim value, real value not decided) | Inference must be ≤ 50ms |
| B3 | Training data | Original 50 ep/task + **self-generated demos** (no TA data) | More data favors larger models. With only 50, a pretrained backbone is required |
| B4 | Training hardware | RTX A5000 24GB ×4 (4 parallel experiments) | Batch and resolution limits `[measured]` |
| B5 | TA may reproduce with train.py | `train_hours` is recorded | Very long training time may be a disadvantage (need to ask the TA) |
| B6 | Image cache | Original 500ep ≈ 40GB, about 80MB per ep | 2000ep of generated data means a cache of about 160GB (`/data2` has 630GB free) |

## C. Requirements from the task properties

| # | Requirement | Reason |
|---|---|---|
| C1 | Color discrimination (red/yellow) | All tasks. **No hue augmentation** |
| C2 | Relation understanding ("on the plate", "not in the basket") | Tasks 5~8: the color of the block to move is random 50/50 → spatial relations must be read from the image |
| C3 | Word-order understanding | 5↔7 and 6↔8 have the same word sets |
| C4 | Precise grasp | 5cm cube, gripper max 7.5cm, random cube yaw → wrist camera resolution and precision matter |
| C5 | Multi-stage long-horizon task | Task 4 (2 blocks, about 374 steps), the progress stage must be inferred from a single frame |
| C6 | Reliable release | Success check = gripper held open (>0.5) for 5 steps |
| C7 | Stacking precision | Task 9: horizontal error < 5cm, height error < 1.5cm |

## D. Available pretrained backbones — measured (torchvision 0.26, RTX A5000, batch=2 (2 cameras), classifier excluded)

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
| **ACT baseline full predict** | 24.38 (state_dict) | – | fp32 **7.18** / bf16 9.14 | – |

**Interpretation**
- Batch-1 inference is **dominated by kernel launch overhead**, so latency stays almost the same at higher resolution → **for inference, high-resolution input is free** (it does affect training throughput)
- At batch 1, bf16 autocast is actually slower → judge `autocast_bf16` only for training speed (note that it is also on during evaluation)
- Depthwise-conv families (EfficientNet, MobileNet, RegNet) are slow at batch 1. **The ResNet family and ConvNeXt-T have the best latency efficiency**
- 50M budget: two ResNet18 (22.4M) or one shared (11.2M), shared ResNet34 (21.3M), shared ConvNeXt-T (27.8M) + transformer (about 5~20M)

## E. Data measurements (tools/inspect_demos.py → logs/demo_profile.json)

- 500 ep, **102,850 frames total** (train 92,565 / val 10,285, seed 0 split). Cache 45GB
- **Fixed episode length**: 187 steps (374 for task 4). **Fixed-timetable script**:
  - 0~37 approach (site z≈0.15, above the cube) → 37~64 descend (site z = cube center) → **65~74 gripper close ramp** (10 steps) → 75~100 lift (z≈0.15) → 100~135 move → 135~156 descend (z≈0.063, 0.105 for task 9) → **157~165 open ramp** → 166~186 retreat (z≈0.154)
  - Gripper yaw = cube yaw mod π/2. At height 0.15, joint5 hits its limit (1.22), so the z axis tilts by about 10°
  - The gripper action is a continuous ramp (19 distinct values). Grip state while holding a cube ≈ 0.70
- The initial state is always home `[0, 1.57, -1.3485, 0, 0, 0, gripper=0]` (starts with the fingers closed)
- **episode_0000 matches the first reset of seed 0 pixel for pixel** → the data was generated from the seed 0 family. **Do not use seed 0 for local evaluation or generation**
- Mean joint tracking error 0.02 rad (state[t+1] vs action[t])

## F. Baseline evaluation measurements (seed 101, checkpoint/act_baseline)

| task | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | Mean |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Success rate % | 8 | 10 | 10 | 10 | 0 | 8 | 10 | 0 | 6 | 2 | **6.4** |

- With 50ep/task, the 95% CI width is about ±7%p → when the improvement is small, evaluate with several seeds

## G. Own data collection (scripted IK expert) measurements

- Reverse-engineering of the original expert: fixed timetable (187 steps), smoothstep Cartesian interpolation + slerp, grasp = cube center, place = target center xy, settle z + 0.03, yaw = cube yaw wrapped with period π/2 into [3π/4, 5π/4) (matches 539 of 550 original cases), task 9 place-side hover z = 0.20
- `tools/expert.py` fidelity: 9/9 success on 9 seed-0 scenes, first success step 161, same as the original, mean site difference 4mm, mean joint difference 0.018 rad
- Success rate (60 seeds per task): clean 96.7% (100% with fallback), DART σ=0.03 87.8% (97.5% with fallback)
- Generation speed: 0.25 s/ep with 44 workers (2000 ep ≈ 8.4 min). Disk: npz 11.5MB/ep, cache about 80MB/ep

## H. act_plus closed-loop evaluation and extra data (2026-11-28)

| Experiment | Data | Evaluation (seed 101 / 202 / 303) |
|---|---|---|
| baseline ACT | Original 50/task | 6.4% (seed 101) |
| S1-G0 act_plus | Original 50/task, 40 epoch (best ep24) | 37.8% (seed 101): t0~9 = 26/22/27/23/8/22/21/14/17/9 /50 |
| S2 act_plus | Original + aug 250/task, 10 epoch | **94.8 / 95.0 / 96.8%, mean 95.5%** |

- In S1, train loss diverged after ep25 (0.17 → 0.49, constant LR 1e-4). S2, with 5x the data, stayed stable even at 145k steps
- Weakest tasks in S2 seed 101: task 4 (two blocks) 42/50, task 6/8 46/50
- Generated data (none overlaps with seed 0 or the evaluation seeds):

| root | seed_base | Content | Count | Disk (npz + cache) |
|---|---|---|---|---|
| piper_data_aug | 10M | clean 60%, DART σ=0.03 ρ=0.8 40% | 200/task | 23 + 177 GB |
| piper_data_aug2 | 20M | clean 40%, DART σ=0.045 ρ=0.9 60% | 100/task | 12 + 89 GB |
| piper_data_rec | 30M | Recovery data: cart/joint/miss/drop = 48/26/41/35, 25% with DART σ=0.02 | 150/task | about 14 + 101 GB |

- Expert success rate by DART strength (16 seeds, task 0/4/6/9): 63/64 at σ=0.03 ρ=0.8, 48/64 at σ=0.045 ρ=0.9, 36~39/64 at σ=0.06 → σ=0.045 adopted (compensated with 3 noise retries)
- grip_state is about 0.70 while holding a block (the fingers are stopped by the block), and about 0 when closed on nothing → the basis for the in-hand check in the recovery data

### H-2. Failure analysis and hard-scene data (2026-11-29)

| Experiment | seed 101 / 202 / 303 | Mean |
|---|---|---|
| S3 act_plus (mix5 500/task, best ep4) | 97.0 / 95.6 / 97.4 | **96.7%** |
| S3-norec (350/task, best ep6) | 97.0 / 95.2 / 98.0 | **96.7%** |

- S3 failures, 50 / 1500 ep: **all** occur in scenes where the j4 margin of the canonical grasp is below 0.03 rad (margin <0.01: 244 scenes, 19% failure / 0.01~0.03: 83 scenes, 5% / ≥0.03: 1173 scenes, 0%)
- 61 scenes (4%) where the canonical expert fails, of which the policy succeeds on 37. Task 4 is the largest, failing 12 of 13
- A 90°-rotated grasp does not increase the j4 margin (the margin is set by reach distance). In those scenes the expert succeeds by sacrificing orientation to match position (w_ori schedule)
- Generated data: piper_data_hard (40M, 477 ep), piper_data_dagger (45M, 366 ep, S3 policy rollout + PlanExpert takeover)
- The EGL renderer renders only the first frame differently (61% of pixels, up to 29 levels of difference) → the generator pre-renders once right after creating the renderer. Existing data is affected by at most 1 frame per worker and task (evaluation has the same condition for the first frame of each task)
- Disk: about 68GB free on /data2 (cache total: aug 177 + aug2 89 + rec 101 + hard 44 + dagger about 28 GB)

### H-3. cosine LR + extra data results (2026-11-29)

| Experiment | Data | seed 101 / 202 / 303 | Mean |
|---|---|---|---|
| S4 act_plus_cos | mix5 (500/task, with rec) | 97.6 / 96.6 / 98.4 | 97.5% |
| S4-norec act_plus_cos | 350/task (without rec) | 96.0 / 95.6 / 97.4 | 96.3% |
| S5 act_plus_cos180k | mix6 (+hard +dagger) | 99.8 / 99.0 / 99.6 | **99.5%** |
| S5-nodagger | mix6nd (+hard) | 97.2 / 96.8 / 98.0 | 97.3% |

- Cosine decay removed the divergence (train/val both decrease monotonically to the end)
- Effect sizes: recovery data +1.2%p (S4), DAgger data +2.1%p (S5). Standard error about 0.4%p at 1500 ep per model

### H-4. S6/S7 results and final data composition (2026-11-30)

| Experiment | Data | seed 101 / 202 / 303 | Mean | Failures / 1500 |
|---|---|---|---|---|
| S5 act_plus_cos180k | mix6 | 99.8 / 99.0 / 99.6 | 99.47% | 8 |
| S6 act_plus_cos206k | mix7 (+hard2 +dagger2) | 100 / 100 / 99.2 | 99.73% | 4 |
| S6 d384 | mix7 | 99.8 / 99.6 / 99.8 | 99.73% | 4 |
| **S7 act_plus_cos278k** | **mix8 (+dagger3)** | **100 / 99.6 / 99.8** | **99.80%** | **3 (task 4)** |
| S7 d384 | mix8 | 99.8 / 99.6 / 99.6 | 99.67% | 5 |

Composition of the final training set `piper_data_mix8` (7076 ep, 1.24M frames):

| root | Content | ep | Location |
|---|---|---|---|
| piper_data | Official original | 500 | /data2 |
| piper_data_aug | clean + DART σ0.03 | 2000 | /data2 |
| piper_data_aug2 | clean + DART σ0.045 ρ0.9 | 1000 | /data2 |
| piper_data_rec | Recovery (cart/joint/miss/drop) | 1500 | /data2 |
| piper_data_hard | Hard-scene demos | 477 | **<data3>/rl_data** (symlink) |
| piper_data_dagger | DAgger round 1 (S3 policy) | 366 | /data2 |
| piper_data_hard2 | Hard-scene grasp clips | 849 | /data2 |
| piper_data_dagger2 | DAgger round 2 (S4 policy) | 232 | /data2 |
| piper_data_dagger3 | DAgger round 3 (S5 policy) | 152 | /data2 |

- The cache (`<root>_cache`) can be rebuilt from npz (`tools/make_mix.py --build-cache`, or train.py builds it automatically)
- To rebuild the merged set: `python tools/make_mix.py --out piper_data_mix8 --orig piper_data --aug piper_data_aug piper_data_aug2 piper_data_rec piper_data_hard piper_data_dagger piper_data_hard2 piper_data_dagger2 piper_data_dagger3`

### H-5. Task 4 failure analysis and TILT-R (2026-11-30)

**Analysis** (S7, task 4 with 16 new seeds × 50 = 800 ep → 791 successes, 98.9%; replay logs of the 9 failures, scratchpad t4diag_*.jsonl)
- 6/9: when the second pick (yellow) is in a far corner (x 0.38-0.42, |y| 0.2-0.29), the arm goes down and up repeatedly at z≈0.066 with j4 saturated → exceeds 500 steps
- 2/9: the first pick (red) is in a far corner, so retries use 240-280 steps → time runs out during the second carry. 1/9: blocks 7.7cm apart, stops at z 0.13 above the block
- Failure rate 4.1% in scenes with yellow grasp j4 margin <0.01, 0.3% at ≥0.03. Failed scenes have a median inter-block distance of 0.46m (successful scenes 0.19m)
- Causes (confirmed by a design workflow with 3 proposals + review): (1) the canonical top-down descent itself saturates j4 at far positions, so the fingers catch on the top face of the block (same as where the policy stalls), (2) label conflict — in task 4's low/open/j4-saturated pre-grasp states, nominal data is 100% 'descend' while DAgger/recovery data (PlanExpert's j4 rule) is 'ascend' in 632/1846 → the deterministic regression model oscillates, (3) task 4 is nominally 374 steps, so only 126 steps are left for retries

**TILT-R (a replacement algorithm for DAgger)**
- TiltGraspExpert: picks, per scene by kinematic dry run, the smallest tilt beta* (outward along the finger-closing axis, ≤0.4 rad) that keeps the j4 margin ≥0.08 during descent. Scenes with enough margin get beta=0, so the labels are identical to the existing ones. Gate: S7 failure scenes 9/9 (canonical 5/9), hard scenes 40/40 (33/40), random 30/30 (27/30)
- TiltPlanExpert: when low, within 4cm of the block and within 0.35 rad yaw, it re-descends right away while tilted instead of ascending (beta is based on the same scene, so it matches nominal exactly). From 40 stalled states: 36/40 recovered, 389 steps total (previously 30/40, 437 steps)
- Conflict data exclusion (tools/scan_conflicts.py): pre-grasp labels with j4 margin <0.08 (a descent that should be tilted) or ascending from a low aligned state → 629 of 830 task 4 episodes excluded, their 77GB cache deleted (npz kept)
- New data (all generated without a policy, seed_base 90M):

| root | Content | ep | frames |
|---|---|---|---|
| piper_data_t4full | Full episodes of hard scenes (half with inter-block distance >0.4m), DART 40% | 140 | 52k |
| piper_data_t4full2 | Full episodes of random scenes | 100 | 37k |
| piper_data_t4c1 | Grasp-segment clips of far picks, DART 60% | 120 | 11k |
| piper_data_t4c2 | Simulator-branch recovery clips (stall 118 / tilt_offset 75 / hover 61 / air 43), checked for total length ≤490 steps | 297 | 21k |

- For the 4 roots above, npz is in <data3>/rl_data/ (symlink), cache in /data2
- Defects fixed through 2 review workflows (beta was always at its maximum during recovery because of the start pose, ascend/descend branching at the 3cm funnel boundary, exclusion threshold 0.02→0.08, make_mix --exclude path matching)
- Merged set: piper_data_mix9 (7104 ep, 1.19M frames, task 4 858 ep), ablation piper_data_mix9x (exclusion only, 6447 ep)
- Training: S8 = act_plus_cos268k × seed 0/1/2 (mix9), S8-excl = act_plus_cos240k (mix9x), 8 epochs each

**S8 results (2026-12-01)** — task 4 diagnostic 800 ep (same 16 seeds as S7) + all 10 tasks × seed 101/202/303 (1500 ep)

| Model | task 4 (800) | S7 fail→success / S7 success→fail | Overall mean | Failures (by task) |
|---|---|---|---|---|
| S7 mix8 | 791 (98.88%) | – | 99.80% (100/99.6/99.8) | 3 (t4 3) |
| S8 seed0 (diverged, ep4 best) | 795 (99.38%) | 8 / 4 | 99.60% (99.6/99.4/99.8) | 6 (t5 2, t6 1, t7 1, t9 2) |
| **S8 seed1** | **798 (99.75%)** | **8 / 1** | **99.93% (100/99.8/100)** | **1 (t5 1)** |
| S8 seed2 | 798 (99.75%) | 8 / 1 | 99.87% (99.8/99.8/100) | 2 (t2 1, t4 1) |
| S8-excl (exclusion only, no TILT-R data) | 766 (95.75%) | 7 / 32 | 99.27% (99.6/98.8/99.4) | 11 (t0 1, t4 5, t5 2, t9 3) |

- Task 4 over 950 ep combined: S7 12 failures → S8 seed1 2, seed2 3. All three seeds succeed on 8 of the 9 S7 failure scenes
- Ablation: excluding only the conflict data makes task 4 drop sharply (98.9→95.8%). The gain comes from the TILT-R data (657 ep). Exclusion only helps together with replacement data
- No regression on task 0/1 (0 task 0/1 failures in all three S8 seeds)
- seed0's loss diverged after ep4 → more failures on other tasks. seed1/2, which trained stably, are at a similar level
- Final checkpoint: `checkpoint/s8_mix9_seed1` (act_plus_cos268k, 130.9MB)
