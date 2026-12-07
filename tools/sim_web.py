"""Web demo: pick a task, a seed and an episode index, and watch the final policy run that scene live on
this server's GPU. Gradio's share option gives a public https://*.gradio.live link (valid up to 1 week).

Scene equivalence: evaluate_multitask.py re-seeds `np.random.default_rng(seed)` per task, and inside
run_episode() the rng is only consumed by `task.reset(rng)`. So episode k of (seed, task) in the official
run is reproduced by calling `task.reset(rng)` k times on a fresh rng, then running the episode exactly as
run_episode() does (same build_obs, clipping, step, success / stable-step logic).

Simulation and inference run only in dedicated worker threads (each owns its policy and creates its own
MuJoCo EGL renderers), so GL contexts never hop between Gradio's handler threads.

Usage (overlay venv on top of piper_sim, with gradio installed):
  python tools/sim_web.py [--gpu 1] [--workers 2] [--port 7860]
      [--no-share] [--no-auth] [--ckpt-dir checkpoint/s8_mix9_seed1]
Login (unless --no-auth): user `piper`, password in runs/web/auth.txt (created on first start).
Only runs/web/videos is served (allowed_paths); auth.txt and logs stay outside it.
"""
import argparse
import os
import secrets
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FINAL_CKPT = "checkpoint/s8_mix9_seed1"
OUT_DIR = os.path.join(ROOT, "runs", "web")
VIDEO_DIR = os.path.join(OUT_DIR, "videos")    # the only directory Gradio may serve
PREVIEW_EVERY = 5          # live preview frame every N control steps (20 Hz -> 4 previews/s)
MAX_EPISODE_INDEX = 49     # official evaluation runs 50 episodes per task
MAX_STEPS_CAP = 1000       # public page: upper bound for the max-step input
KEEP_VIDEOS = 300          # newest videos kept in VIDEO_DIR


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt-dir", default=FINAL_CKPT)
    ap.add_argument("--policy", default="policy:ModelPolicy")
    ap.add_argument("--gpu", default="1", help="CUDA device index to use")
    ap.add_argument("--workers", type=int, default=2, help="episodes that can run at the same time")
    ap.add_argument("--port", type=int, default=7860)
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--no-share", action="store_true", help="no public gradio.live link (local only)")
    ap.add_argument("--no-auth", action="store_true", help="no login (anyone with the link can run)")
    return ap.parse_args()


ARGS = parse_args() if __name__ == "__main__" else None
if ARGS is not None:
    # must be set before torch / mujoco are imported
    os.environ["CUDA_VISIBLE_DEVICES"] = ARGS.gpu
    os.environ.setdefault("MUJOCO_GL", "egl")

sys.path.insert(0, ROOT)
os.chdir(ROOT)

import glob  # noqa: E402
import queue  # noqa: E402
import threading  # noqa: E402
import traceback  # noqa: E402
import uuid  # noqa: E402

import gl_select  # noqa: E402,F401  (before mujoco)
import imageio.v2 as imageio  # noqa: E402
import mujoco  # noqa: E402
import numpy as np  # noqa: E402

import env  # noqa: E402
import evaluate_multitask as ev  # noqa: E402
import policy as policy_lib  # noqa: E402


class Cancelled(Exception):
    pass


class Job:
    def __init__(self, tid, seed, ep, max_steps, stable_steps):
        self.tid, self.seed, self.ep = tid, seed, ep
        self.max_steps, self.stable_steps = max_steps, stable_steps
        self.out = queue.Queue()
        self.cancelled = threading.Event()


def run_scene(task, pol, job, emit, sink=None):
    """Reproduce episode `job.ep` of evaluate_multitask (seed, task) and run it like ev.run_episode().
    Frames go to `sink(frame)` when given (constant memory), otherwise they are returned as a list."""
    instruction = env.TASKS[job.tid]
    rng = np.random.default_rng(job.seed)
    for _ in range(job.ep):          # earlier episodes only consume the rng through task.reset()
        task.reset(rng)
    # ---- from here on: identical to evaluate_multitask.run_episode() (plus progress reporting) ----
    task.reset(rng)
    src_dest_list = task.source_dest_list()
    pol.reset()
    frames = []
    success = False
    stable_steps = 0
    steps = 0
    for _ in range(job.max_steps):
        if job.cancelled.is_set():
            raise Cancelled()
        obs = ev.build_obs(task, instruction)
        if steps == 0:
            emit(("start", np.concatenate([obs["front"], obs["wrist"]], axis=1)))
        action = np.asarray(pol.act(obs), dtype=np.float32)
        if action.shape != (7,):
            raise ValueError(f"policy.act() must return (7,) but returned {action.shape}")
        if not np.isfinite(action).all():
            raise ValueError(f"policy.act() returned NaN/Inf: {action}")
        arm_cmd = np.clip(action[:6], task.arm_range[:, 0], task.arm_range[:, 1])
        grip_cmd = float(np.clip(action[6], 0.0, 1.0))
        task.step(arm_cmd, grip_cmd)
        frame = np.concatenate([obs["front"], obs["wrist"]], axis=1)
        if sink is not None:
            sink(frame)
        else:
            frames.append(frame)
        steps += 1
        if env.task_success(task, src_dest_list):
            stable_steps += 1
        else:
            stable_steps = 0
        if stable_steps >= job.stable_steps:
            success = True
            break
        if steps % PREVIEW_EVERY == 0:
            emit(("progress", steps, frame))
    return success, steps, frames


class Worker(threading.Thread):
    def __init__(self, idx, jobs, ckpt_dir, policy_spec, ready):
        super().__init__(daemon=True, name=f"sim-worker-{idx}")
        self.idx, self.jobs, self.ready = idx, jobs, ready
        self.ckpt_dir, self.policy_spec = ckpt_dir, policy_spec
        self.busy = False
        self.error = None

    def run(self):
        try:
            self.pol = policy_lib.load_policy(self.policy_spec, ckpt_dir=self.ckpt_dir)
        except Exception as e:   # let main() exit with the reason instead of hanging on the semaphore
            self.error = f"{type(e).__name__}: {e}"
            self.ready.release()
            return
        self.ready.release()
        while True:
            job = self.jobs.get()
            if job.cancelled.is_set():
                continue
            self.busy = True
            try:
                self.run_job(job)
            except Cancelled:
                pass
            except Exception:  # details go to the server log only; the page gets a generic message
                traceback.print_exc()
                job.out.put(("error", "시뮬레이션 중 오류가 발생했습니다 (서버 로그 참조)."))
            finally:
                self.busy = False
                PENDING.discard(job)

    def run_job(self, job):
        t0 = time.time()
        os.makedirs(VIDEO_DIR, exist_ok=True)
        stem = f"{time.strftime('%Y%m%d_%H%M%S')}_task{job.tid:02d}_s{job.seed}_ep{job.ep:02d}_{uuid.uuid4().hex[:6]}"
        tmp = os.path.join(VIDEO_DIR, f".tmp_{stem}.mp4")
        # fresh model / task / renderer per job, exactly like a fresh evaluate_multitask task loop
        model = env.build_model_for_task(job.tid)
        task = env.MultiTask(model, job.tid)
        task.renderer = mujoco.Renderer(model, height=env.IMG_H, width=env.IMG_W)
        writer = imageio.get_writer(tmp, fps=env.CONTROL_HZ, codec="libx264", pixelformat="yuv420p",
                                    macro_block_size=1)
        try:
            success, steps, _ = run_scene(task, self.pol, job, job.out.put, sink=writer.append_data)
            writer.close()
        except BaseException:
            writer.close()
            if os.path.exists(tmp):
                os.remove(tmp)
            raise
        finally:
            task.renderer.close()
        path = os.path.join(VIDEO_DIR, f"{stem}_{'ok' if success else 'fail'}.mp4")
        os.replace(tmp, path)
        prune_videos()
        job.out.put(("done", {"success": success, "steps": steps, "sec": time.time() - t0, "video": path}))


def prune_videos():
    vids = sorted(glob.glob(os.path.join(VIDEO_DIR, "*.mp4")), key=os.path.getmtime)
    for f in vids[:-KEEP_VIDEOS]:
        try:
            os.remove(f)
        except OSError:
            pass


PENDING = set()        # jobs submitted and not finished/cancelled (for queue position)
PENDING_LOCK = threading.Lock()
ACTIVE_SESSIONS = set()


# ------------------------------------------------------------------------------------------------ UI
CSS = """
.result-ok {color: #1a7f37; font-weight: 700;}
.result-fail {color: #cf222e; font-weight: 700;}
#live img, #video video {image-rendering: auto;}
footer {display: none !important;}
"""

INTRO = """# Piper 다중 작업 시뮬레이터
최종 모델(`{ckpt}`)이 고른 작업·seed·에피소드 장면을 이 서버 GPU에서 실시간으로 수행합니다.

- **seed + 작업 + 에피소드 번호 k**가 같으면, 공식 평가(`evaluate_multitask.py --seed <seed>`)의 해당 작업 **k번째 에피소드와 같은 장면**입니다.
- 공식 조건: 최대 500 step, 5 step 연속 성공이면 성공. 바꾸면 결과에 "공식 조건 아님"이 표시됩니다.
- 장면은 같지만 GPU 부동소수점 연산(fp32)이 매번 미세하게 달라서, 같은 장면을 다시 돌려도 step 수가 조금 달라질 수 있고 성공/실패 경계에 있는 장면은 결과가 바뀔 수도 있습니다.
- 한 번에 한 실행만 할 수 있습니다 (사용자당 1개).
"""


def task_choices():
    return [(f"{i}. {t}", i) for i, t in enumerate(env.TASKS)]


def build_ui(jobs, workers, ckpt_dir):
    import gradio as gr

    def official(max_steps, stable):
        return int(max_steps) == 500 and int(stable) == ev.REQUIRED_STABLE_STEPS

    def run(tid, seed, ep, max_steps, stable, history, request: gr.Request):
        history = list(history or [])
        sess = getattr(request, "session_hash", None) or str(id(request))
        try:
            tid, seed, ep = int(tid), int(seed), int(ep)
            max_steps, stable = int(max_steps), int(stable)
        except (TypeError, ValueError):
            raise gr.Error("작업, seed, 에피소드 번호를 모두 입력하세요.")
        if not 0 <= tid < len(env.TASKS):
            raise gr.Error("작업 번호는 0~9입니다.")
        if not 1 <= seed <= 2**31 - 1:
            raise gr.Error("seed는 1 이상 2147483647 이하로 입력하세요. (0은 공식 안내상 사용 금지)")
        if not 0 <= ep <= MAX_EPISODE_INDEX:
            raise gr.Error(f"에피소드 번호는 0~{MAX_EPISODE_INDEX}입니다.")
        if not 1 <= max_steps <= MAX_STEPS_CAP or not 1 <= stable <= 50:
            raise gr.Error(f"최대 step은 1~{MAX_STEPS_CAP}, 연속 성공 step은 1~50입니다.")
        with PENDING_LOCK:
            if sess in ACTIVE_SESSIONS:
                raise gr.Error("이미 실행 중인 에피소드가 있습니다. 끝나거나 중지한 뒤 다시 실행하세요.")
            ACTIVE_SESSIONS.add(sess)
            job = Job(tid, seed, ep, max_steps, stable)
            job.t_submit = time.time()
            PENDING.add(job)
        jobs.put(job)
        head = f"**작업 {tid}** · seed `{seed}` · 에피소드 {ep}"
        started = False

        def wait_msg():
            ahead = sum(1 for j in list(PENDING) if j.t_submit < job.t_submit and not j.cancelled.is_set())
            busy = sum(w.busy for w in workers)
            waiting_ahead = max(0, ahead - busy)          # jobs ahead that have not reached a worker yet
            if waiting_ahead == 0 and busy < len(workers):
                return f"{head} — 장면 준비 중…"
            return f"{head} — 대기 중 (실행 중 {busy}개, 앞에 대기 {waiting_ahead}개)"

        try:
            yield wait_msg(), None, None, gr.update(), history
            while True:
                try:
                    kind, *payload = job.out.get(timeout=1.0)
                except queue.Empty:
                    # yield regularly so Stop / closed tabs can close this generator right away
                    yield (wait_msg() if not started else gr.update()), gr.update(), gr.update(), gr.update(), history
                    continue
                started = True
                if kind == "start":
                    yield f"{head} — 실행 중 (0 / {max_steps} step)", payload[0], None, gr.update(), history
                elif kind == "progress":
                    step, frame = payload
                    yield f"{head} — 실행 중 ({step} / {max_steps} step)", frame, None, gr.update(), history
                elif kind == "error":
                    raise gr.Error(f"실행 오류: {payload[0]}")
                elif kind == "done":
                    r = payload[0]
                    tag = ("<span class='result-ok'>성공</span>" if r["success"]
                           else "<span class='result-fail'>실패</span>")
                    cond = ("공식 평가 조건과 같음" if official(max_steps, stable)
                            else f"**공식 조건 아님** (최대 {max_steps} step, 연속 {stable} step)")
                    t_sim = r["steps"] / env.CONTROL_HZ
                    msg = (f"{head} — {tag} · {r['steps']} step (시뮬레이션 시간 {t_sim:.1f}초, "
                           f"실제 계산 {r['sec']:.1f}초)<br>{cond}")
                    history.insert(0, [tid, seed, ep, "성공" if r["success"] else "실패", r["steps"],
                                       "예" if official(max_steps, stable) else "아니오"])
                    yield msg, gr.update(), r["video"], history, history
                    return
        finally:
            job.cancelled.set()   # page closed / stopped -> worker abandons the episode
            PENDING.discard(job)
            with PENDING_LOCK:
                ACTIVE_SESSIONS.discard(sess)

    def random_seed():
        return secrets.randbelow(2**31 - 1) + 1

    with gr.Blocks(title="Piper 시뮬레이터", delete_cache=(1800, 3600)) as demo:
        gr.Markdown(INTRO.format(ckpt=ckpt_dir))
        with gr.Row():
            with gr.Column(scale=1, min_width=320):
                task_dd = gr.Dropdown(task_choices(), value=0, label="작업")
                with gr.Row():
                    seed_in = gr.Number(value=random_seed(), precision=0, minimum=1, maximum=2**31 - 1,
                                        label="seed", scale=3)
                    dice = gr.Button("무작위 seed", scale=1, min_width=90)
                ep_in = gr.Slider(0, MAX_EPISODE_INDEX, value=0, step=1,
                                  label="에피소드 번호 k (공식 평가의 k번째 장면)")
                with gr.Accordion("평가 조건 (기본값 = 공식 조건)", open=False):
                    max_in = gr.Number(value=500, precision=0, minimum=1, maximum=MAX_STEPS_CAP,
                                       label="최대 step")
                    stable_in = gr.Number(value=ev.REQUIRED_STABLE_STEPS, precision=0,
                                          label="연속 성공 step")
                run_btn = gr.Button("실행", variant="primary")
                stop_btn = gr.Button("중지")
            with gr.Column(scale=2):
                status = gr.Markdown("작업과 seed를 고르고 **실행**을 누르세요.")
                live = gr.Image(label="실시간 화면 (왼쪽: 정면 카메라, 오른쪽: 손목 카메라)",
                                format="jpeg", interactive=False, elem_id="live", height=300)
                video = gr.Video(label="에피소드 영상 (20 fps)", interactive=False, elem_id="video",
                                 autoplay=True, height=300)
        hist_state = gr.State([])
        hist = gr.Dataframe(headers=["작업", "seed", "에피소드", "결과", "step", "공식 조건"],
                            datatype=["number", "number", "number", "str", "number", "str"],
                            value=[], interactive=False, label="이번 접속에서 실행한 기록")

        dice.click(random_seed, outputs=seed_in)
        ev_run = run_btn.click(run, inputs=[task_dd, seed_in, ep_in, max_in, stable_in, hist_state],
                               outputs=[status, live, video, hist, hist_state],
                               concurrency_limit=len(workers) * 4)

        def stop_msg(cur):
            cur = cur or ""
            return "중지했습니다." if ("실행 중" in cur or "대기 중" in cur or "준비 중" in cur) else gr.update()
        stop_btn.click(stop_msg, inputs=status, outputs=status, cancels=[ev_run])
    return demo


def load_auth():
    path = os.path.join(OUT_DIR, "auth.txt")
    if not os.path.exists(path):
        os.makedirs(OUT_DIR, exist_ok=True)
        fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        with os.fdopen(fd, "w") as f:
            f.write(f"piper:{secrets.token_urlsafe(9)}\n")
    user, pw = open(path).read().strip().split(":", 1)
    return user, pw, path


def main():
    args = ARGS
    jobs = queue.Queue()
    ready = threading.Semaphore(0)
    workers = [Worker(i, jobs, args.ckpt_dir, args.policy, ready) for i in range(args.workers)]
    for w in workers:
        w.start()
    for _ in workers:
        ready.acquire()
    errs = [w.error for w in workers if w.error]
    if errs:
        raise SystemExit(f"[sim_web] policy load failed: {errs[0]}")
    print(f"[sim_web] {args.workers} worker(s) ready on GPU {args.gpu} with {args.ckpt_dir}", flush=True)

    demo = build_ui(jobs, workers, args.ckpt_dir)
    demo.queue(max_size=64)
    auth = None
    if not args.no_auth:
        user, pw, path = load_auth()
        auth = (user, pw)
        print(f"[sim_web] login: user '{user}', password in {path}", flush=True)
    demo.launch(server_name=args.host, server_port=args.port, share=not args.no_share, auth=auth,
                css=CSS, allowed_paths=[VIDEO_DIR], show_error=True)


if __name__ == "__main__":
    main()
