# team06 final model (S11): language-conditioned multi-task pick-and-place for Piper

This branch (`team06-final-s11`, a fork of [kyjhtwt/robot-learning](https://github.com/kyjhtwt/robot-learning)) collects the code, data generation tools,
evaluation tools and results for **final policy S11**, which team06 built for the RL final project. We also wrote down the lessons we learned during the experiments, so that other teams can use them as a reference or reproduce our work.

| Item | Value |
|---|---|
| Official evaluation (7 seeds × 10 tasks × 50 ep) | **3,494 / 3,500 (99.83 %)** |
| 34 visual perturbation conditions (200 ep per condition, same scenes) | **97.6 %** (previous model S9: 90.8 %) |
| Parameters | 32.71 M (including frozen BN), 32.67 M trainable |
| Checkpoint | 130.9 MB (safetensors + JSON, no pickle) |
| Inference time | 12.9 ms/step on RTX A5000 (20 Hz control limit: 50 ms) |
| Training | 1× RTX A5000, 3 stages, 16.5 GPU-hours in total, train seed 1 |

**Downloads**
- Model weights: **https://huggingface.co/Seungeon2/piper-actplus-team06**
  - Repository root: final S11
  - `s9_mix10_ft/`: S9 (the submission before S11, includes its own `model.py`)
  - `intermediate/s8_mix9_seed1/`: stage 1 S8
- Training data (88.5 GB of demonstrations we generated) and generation code: **https://huggingface.co/datasets/Seungeon2/piper-multitask-demos-team06**

---

## 1. Repository layout

We did **not modify** the fixed files provided by the assignment (`train.py`, `policy.py`, `env.py`, `evaluate_multitask.py`, `artifacts.py`, etc.).
You can check this with `sha256sum -c PROTECTED.sha256`. The only file we changed is `model.py`. Everything else is newly added tools and data.

| Path | Contents |
|---|---|
| `model.py` | The `ActPlus` model and all variants used in the experiments (`act_plus_cos268k` → `act_plus_ft93k` → `act_plus_rob62k`) |
| `submission/team06/` | The actual submission package: `model.py` (final variant only), `manifest.json`, `requirements-extra.txt`, `checkpoint/` (without weights), `report.pdf` |
| `tools/expert.py` | Scripted IK expert reverse-engineered from the released demonstrations (+ PlanExpert, which replans from any state, and TiltGraspExpert, which uses tilted grasps) |
| `tools/gen_*.py`, `mine_hard.py`, `make_*.py`, `scan_conflicts.py` | Data generation, hard-scene mining, label conflict removal, training mix construction |
| `tools/rebuild_mix.py` | Rebuilds the `piper_data_mix9`/`mix10` training roots from the Hugging Face dataset |
| `tools/eval_par.py`, `eval_scenes.py`, `repeat_scene.py`, `diag_scene.py` | Parallel official evaluation, evaluation on a scene list, repeated runs of the same scene, failed-scene tracing |
| `tools/eval_robust.py` | **Real-world robustness evaluation** (lighting, noise, blur, occlusion, camera misalignment, joint offset, latency, latency compensation) |
| `tools/time_inference.py` | Measures the inference time of 1 step |
| `tools/check_model.py`, `qa_demos.py`, `qa_recovery.py` | Submission rule checks, QA of generated data |
| `tools/sim_web.py`, `try_seed.py` | Web demo (Gradio), a tool that runs one seed under official conditions and shows the result |
| `logs/*.json, *.txt` | Scene seed lists (hard scenes, gate sets), conflict exclusion lists, mix index CSVs |
| `results/` | Results of the official evaluation (per seed and per task), gate sets, 59 robustness conditions (S9, S11) |
| `notes/CONSTRAINTS.md`, `notes/MODEL_DESIGN.md` | Design constraints summarized from the assignment rules, and model design notes |
| `slurm/`, `tools/eval_split.sh`, `tools/eval_tasks.py`, `tools/preflight.py` | A teammate's Slurm tools from the main branch (left as is) |

---

## 2. Quick start: evaluate the final model

```bash
conda env create -f environment.yml && conda activate piper_sim
pip install -U "huggingface_hub[cli]"

# 1) Download the weights (final S11: the 4 files at the root)
huggingface-cli download Seungeon2/piper-actplus-team06 --local-dir hf_actplus
mkdir -p checkpoint/s11_rob_ft
cp hf_actplus/{weights.safetensors,config.json,normalization.npz,vocab.json} checkpoint/s11_rob_ft/

# 2) Official evaluation (works without network)
MUJOCO_GL=egl python evaluate_multitask.py --ckpt-dir checkpoint/s11_rob_ft --seed 1231231545

# 3) Fast parallel evaluation (1 process per task, results in the same episode order as the official evaluation)
MUJOCO_GL=egl python tools/eval_par.py --ckpt-dir checkpoint/s11_rob_ft --seed 101 --gpus 0,1 --out runs/eval/s11_s101
```

S9 is in `hf_actplus/s9_mix10_ft/` (including the S9-specific submission `model.py` and `manifest.json`).
The intermediate stage S8 is in `hf_actplus/intermediate/s8_mix9_seed1`.
The S8 and S9 variants (`act_plus_cos268k`, `act_plus_ft93k`) are all registered in `model.py` at the root of this branch
(`submission/team06/model.py` contains only the final variant).
The fine-tune variants read the paths `init_from="checkpoint/s8_mix9_seed1"` and `"checkpoint/s9_mix10_ft"`.
To retrain, copy these folders under `checkpoint/`.

---

## 3. Full reproduction: data → 3-stage training

### 3.1 Download the data and build the training roots

```bash
huggingface-cli download Seungeon2/piper-multitask-demos-team06 --repo-type dataset --local-dir hf_data
# piper_data/ released by the assignment is not redistributed, so you must provide it yourself
python tools/rebuild_mix.py --hf-root hf_data --released piper_data --mix mix9 --mix mix10 --link-sources
# -> piper_data_mix9/ (7,104 ep, 1.19M frames), piper_data_mix10/ (7,163 ep, 1.10M frames)
```

`hf_data/mixes/<mix>_index.csv` records, for each episode in the mix, which file of which source it comes from.
We confirmed that `rebuild_mix.py` reconstructs the original mix exactly, down to the file level.

### 3.2 Training (the fixed `train.py` as is, defaults batch 32 / chunk 50)

```bash
# Stage 1 (S8): start from ImageNet ResNet18, cosine LR 268k steps       8.3 h
python train.py --model act_plus_cos268k --data piper_data_mix9  --out checkpoint/s8_mix9_seed1 --lr 1e-4 --epochs 8 --seed 1
# Stage 2 (S9): fine-tune from S8 (TILT-R data added)                    4.8 h
python train.py --model act_plus_ft93k   --data piper_data_mix10 --out checkpoint/s9_mix10_ft   --lr 5e-5 --epochs 3 --seed 1
# Stage 3 (S11, final): fine-tune from S9 + real-world augmentation      3.3 h
python train.py --model act_plus_rob62k  --data piper_data_mix10 --out checkpoint/s11_rob_ft    --lr 5e-5 --epochs 2 --seed 1
```

`train.py` saves the epoch with the best val `action_mae`. In our experiments this was epoch 8 for S8, epoch 1 for S9,
and epoch 2 for S11. Because of GPU nondeterminism, the same command does not give bit-identical weights.

---

## 4. Model (`ActPlus`)

We kept the core of ACT (a transformer that predicts a 50-step action chunk). We redesigned the encoders and removed the CVAE.
Augmentation, the LR schedule and EMA are added through hooks in `model.py`.

- **Vision:** one ImageNet ResNet18 per camera (front, wrist), FrozenBatchNorm, native 240×320 resolution.
  The 8×10 feature map becomes 80 tokens per camera. We add a per-cell position embedding and a camera embedding.
- **Language:** word embeddings, CLS and position embeddings, followed by a 2-layer transformer.
  Tasks 5/7 and 6/8 use the same words in a different order, so **an encoder that knows word order is required**.
  The sentence vector applies FiLM (initialized to 0) after each ResNet stage.
- **Fusion:** 160 image tokens, 1 state token and the word tokens go into a 4-layer encoder (d_model 256, 8 heads).
  50 queries in a 4-layer decoder output a (50, 7) chunk.
- **Loss:** masked L1, gripper weight 2. The demonstrations come from a deterministic scripted expert, so we removed the CVAE latent and KL.
- **Training hooks:** AdamW, warmup 1k then cosine down to 5 %, EMA 0.9995 (the EMA weights are saved), bf16 training,
  backbone LR ×0.1. ImageNet weights are downloaded only in `configure_optimizer()`, which is called only during training.
  So **evaluation does not need the network.**
- **Inference:** a new chunk is predicted at every step, with the temporal ensembling of `ModelPolicy`. The output goes through `nan_to_num` and
  a ±20 clamp.

### S11 real-world augmentation (`act_plus_rob62k`, applied only during training)

| Augmentation | Range | Real-world situation it covers |
|---|---|---|
| Brightness, contrast | ±40 % | Lighting, exposure changes |
| Gamma | [1/1.5, 1.5] | Camera response curve |
| Per-channel gain | ±15 % | White balance |
| Gaussian blur | p 0.3, σ 0.5–2 px | Focus, motion blur |
| Sensor noise | σ ≤ 0.08 | Low-light noise |
| Gray occlusion box | p 0.3, 15–35 % of each side | Human hands, objects blocking the view |
| Front camera rotation | ±4° | Camera mounting error |
| Joint offset | ±0.03 rad (per sample, independent per joint) | Encoder calibration error |
| (since S8/S9) shift, state noise | ±8 px, 0.02 | |

Color (red/yellow) and absolute position carry task information, so **we did not use hue changes, horizontal flips or zoom.**

---

## 5. Data (all generated by us in the provided simulator, no external data)

We reverse-engineered the released demonstrations to build a scripted expert (`tools/expert.py`). One pick-and-place is
a fixed Cartesian smoothstep path of 187 steps (374 steps for task 4), solved with damped least-squares IK.
On the 9 released scenes that we could reproduce, the grasp/place points match within 0.1 mm.
All generated scenes use seeds of 10M or higher, so they **do not overlap with seed 0 or the evaluation seeds**.

| Source (HF folder) | mix9 (stage 1) | mix10 (stages 2 and 3) | How it was made and why |
|---|---|---|---|
| `piper_data` (released by the assignment, not redistributed) | 460 | 290 | 50/task, with conflicting episodes removed |
| `piper_data_aug` | 1,865 | 1,278 | Expert + DART: 200 scenes/task, AR(1) noise applied only to the executed commands in 40 % of them (σ 0.03, ρ 0.8), labels kept clean |
| `piper_data_aug2` | 930 | 639 | Strong DART: 100/task, noise in 60 %, σ 0.045, ρ 0.9 |
| `piper_data_rec` | 1,423 | 958 | Recovery: after an unrecorded perturbation (Cartesian push, joint push, failed grasp, drop), only the replanned recovery motion is recorded |
| `piper_data_hard`, `piper_data_hard2` | 418 / 693 | 0 / 0 | Demonstrations and grasp clips for far-position scenes (with a top-down grasp, wrist joint 4 is within 0.03 rad of its limit) |
| `piper_data_dagger`, `dagger2`, `dagger3` | 658 | 176 | 3 rounds of DAgger: while our policy runs, PlanExpert takes over when it stalls or at a random time, and only the taken-over part is recorded |
| `piper_data_t4full`, `t4full2`, `t4c1`, `t4c2` | 657 | 657 | TILT-R (task 4): demonstrations, grasp clips and branch recovery clips from an expert that grasps with the smallest tilt (0–0.4 rad) that leaves at least 0.08 rad of margin on joint 4 |
| `piper_data_xfull`, `xc1`, `xc2` | – | 3,165 | TILT-R (the other 8 tasks, stage 2): about 190 mined far-position scenes/task (189 for task 3, 60 for task 9). 1,389 demonstrations, 698 grasp clips, 1,078 branch clips |
| **Total** | **7,104** | **7,163** | |

- **Label conflict removal:** the older recovery/DAgger labels said "go up and approach again", but in that exact state the tilting expert
  says "go down". A deterministic regression model oscillates between the two. With `tools/scan_conflicts.py` we removed, in stage 1 (mix9),
  629 of the 830 task 4 episodes, and in stage 2 (mix10), 3,106 more episodes from the other tasks.
  The table above shows the counts actually included in each mix. The HF dataset contains all 9,809 generated episodes of mix9 ∪ mix10.
- Each source's `manifest_taskXX.jsonl` has the per-episode generation parameters (scene seed, DART σ/ρ, perturbation type, expert type,
  success, etc.).
- Example generation commands (`--help` and each file's docstring list all options):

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

## 6. Results

### 6.1 Official protocol (50 ep/task, max 500 steps, 5 stable steps)

| seed | 101 | 202 | 303 | 4242 | 583201947 | 1554884819 | 1231231545 | Total |
|---|---|---|---|---|---|---|---|---|
| S9 | 499 | 500 | 500 | 500 | 498 | 500 | 498 | 3,495 |
| **S11** | 496 | 500 | 500 | 499 | 500 | 499 | 500 | **3,494** |

| Hard scene set (`tools/eval_scenes.py`) | S9 | S11 |
|---|---|---|
| 953 far-position scenes (`logs/x_gate_big.json`) | 953 | 952 |
| 480 medium scenes (`logs/x_gate_mid.json`) | 480 (both runs) | 480 |
| 2,400 random scenes (`logs/x_gate_rand.json`) | 2,399 | 2,399 |

Per-seed and per-task values are in `results/official_eval.json`. For seed 1231231545 we confirmed 500/500 with an offline run of the unmodified
`evaluate_multitask.py` in a fresh directory that contained only the assignment files and the submission package
(`results/eval_screenshot_s11_seed1231231545.png`). We had already seen the 7 seeds during model
selection, so these are not hold-out estimates. On new seeds we expect about 99.7–99.9 %.

### 6.2 Real-world robustness (`tools/eval_robust.py`)

We keep the official `run_episode`, physics and scenes unchanged, and perturb only the policy's inputs (images, joint state) and outputs (actions).
All conditions use the same scenes, and the perturbation random numbers are fixed per episode, so **models are compared on the same episodes**.

```bash
MUJOCO_GL=egl python tools/eval_robust.py --ckpt-dir checkpoint/s11_rob_ft --seed 20261203 --episodes 20 \
    --conds all --gpus 0,1 --procs-per-gpu 8 --out runs/robust/s11_all      # 59 conditions × 200 ep
```

| Perturbation | Strength | S9 | S11 |
|---|---|---|---|
| Occlusion (front, gray patch) | 60 px / 90 px | 88.0 / 69.5 % | **95.5 / 88.5 %** |
| Dark | ×0.4 / ×0.25 | 93.0 / 71.5 % | **100 / 98.0 %** |
| Bright (overexposure) | ×1.8 / ×2.4 | 91.0 / 56.5 % | **95.0 / 92.5 %** |
| Lower contrast | ×0.3 | 95.0 % | **98.0 %** |
| Sensor noise | σ 16 / 32 (out of 255) | 94.5 / 83.5 % | **100 / 100 %** |
| Blur | σ 3 / 5 px | 92.5 / 38.5 % | **99.5 / 87.0 %** |
| JPEG | quality 8 | 89.0 % | **97.0 %** |
| Front camera rotation | 6° / 10° | 97.0 / 77.5 % | **100 / 96.5 %** |
| Front camera shift (no augmentation beyond 8 px) | 24 px | 76.0 % | 74.5 % |
| Joint offset | 0.1 rad | 76.5 % | **89.0 %** |
| **Mean of 34 visual perturbations** | | 90.8 % | **97.6 %** |
| Mean of 14 realistic-level conditions | | 98.6 % | **99.7 %** |
| Mean of 20 severe-level conditions | | 85.2 % | **96.2 %** |

- Dark ×0.4 or below, bright ×1.8 or above, contrast ×0.3, gamma 2.2, noise σ24 or above, blur σ3 or above, JPEG, rotation 6° or above, and joint offset 0.05 rad or above are
  conditions **beyond the training augmentation range**.
  S11 improved a lot on these conditions as well.
- Camera shift was augmented only up to 8 px, the same as S9, and there was no improvement at 24 px (76.0 → 74.5 %; this is the only one of the 34 visual conditions where S11 is lower).
  At 16 px it improved slightly, from 95.0 → 98.5 %. The items whose augmentation we widened improved a lot, so most of the improvement appears to come from the augmentation.
- The "14 realistic-level conditions" are the visual conditions in the `BASIC` list of `eval_robust.py`: dark, bright, low_contrast, gamma, warm/cool_wb, flicker,
  noise8, noise16, blur, jpeg30, front_shift, front_rot, occlusion. The "20 severe-level conditions" are the remaining visual conditions.
- The condition definitions are in `SPEC` in `tools/eval_robust.py`. The full results are in `results/robustness_s9.json` and `results/robustness_s11.json`.

### 6.3 Real-time latency and latency compensation

| Latency (1 step = 50 ms) | No compensation | With compensation |
|---|---|---|
| 1 step | 100 % | (not measured) |
| 3 steps | 100 % | 100 % |
| 5 steps | 93 % (S9) / 92.5 % (S11) | **100 %** |
| 8–12 steps | 90 % (task 4 0/20) | **100 %** |
| 8±1 steps (jitter) | 90 % | **99.5 %** |

- With latency, only task 4 (2 blocks) fails, by timing out. When we raised max steps to 1500, it succeeded even with 8 steps of latency
  (S9, 4/4 on 4 task 4 episodes).
- **Compensation method:** with a latency of d steps, we output the `offset + d`-th action in the chunk (the action for the time it will actually be executed).
  It needs no retraining, and with d=0 it is the same as the original `ModelPolicy`. It is implemented in `add_latency_shift` in `tools/eval_robust.py`.
- The official evaluation has no latency, so we did not include it in the submission package. It is an option to turn on when deploying to a real robot.

---

## 7. Guidelines for other teams (what we learned)

**Rules and submission**
1. Do not touch the fixed files. Solve things with the hooks in `model.py`. Augmentation, schedules, EMA and pretrained weight loading can all be added as hooks.
   Before submitting, check the hashes of the fixed files (`PROTECTED.sha256`).
2. The `__init__` arguments are saved as JSON and run again at evaluation time. Do not use `**kwargs`, do not download from the network,
   and when you add a new argument, make its default the "off" state. That way old checkpoints still load as they are.
3. `num_parameters` includes frozen weights. The FrozenBN weight and bias are buffers, so count the numel of the whole `state_dict`.
4. Right before submitting, run the official `evaluate_multitask.py` **without network, in a fresh directory that contains only the assignment files and the submission package**.

**Performance**
5. **Data drives performance.** The released checkpoint got 6.4 %. Changing the architecture gave 37.8 %, and adding expert demonstrations and DART gave 95.5 %.
   After that, recovery added +1.2 pp and DAgger added +2.1 pp. Increasing d_model to 384 gave no gain.
6. Trace the remaining failures scene by scene (`diag_scene.py`). Almost all our failures were far-position scenes where wrist joint 4 hits its limit.
   We solved them with an expert that grasps with a tilt (TILT-R).
7. **Remove contradicting labels.** If "go up" and "go down" labels are mixed for the same state, a deterministic policy hesitates in place.
8. With a constant LR, training became unstable around 70k–130k steps (train loss went up). Use warmup followed by cosine decay, and EMA.

**Evaluation**
9. **Choose checkpoints by closed-loop success rate, not by val loss.** For example, S11 has a worse val `action_mae` than S9 (0.1793 vs 0.1604),
   but the same official evaluation success rate, and much better results under perturbations.
10. **Account for evaluation noise.** Because of GPU nondeterminism, borderline episodes flip their outcome. A difference of 1–2 on one seed is noise,
    so judge with repeated runs of the same scene (`repeat_scene.py`), several seeds, and mined hard scene sets.
    Scores on seeds used for selection are optimistic.

**Real-world deployment**
11. 100 % in simulation does not guarantee real-world performance. Use `eval_robust.py` to check how much performance drops under lighting, occlusion, noise and latency,
    and add the items that drop to the training augmentation. S11 kept nominal performance unchanged and raised the mean over visual perturbations from 90.8 % to 97.6 %.

---

## 8. Limitations

- All results are simulation results. The robustness evaluation perturbs rendered images and joint states, so it does not replace real robot experiments.
- The remaining failure types are:
  - Descending while tilted, with the gripper half closed, and hesitating
  - Blocks with yaw close to 45°, where the expert's grasp angle flips by 90°
  - Large camera shifts of 24 px or more
