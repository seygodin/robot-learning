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
                job.out.put(("error", "An error occurred during the simulation (see the server log)."))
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

INTRO = """# Piper multi-task simulator
The final model (`{ckpt}`) runs the scene for the chosen task, seed and episode in real time on this server's GPU.

- With the same **seed + task + episode number k**, the scene is **the same as the k-th episode** of that task in the official evaluation (`evaluate_multitask.py --seed <seed>`).
- Official conditions: at most 500 steps; success means 5 consecutive success steps. If you change them, the result shows "Not official conditions".
- The scene is the same, but GPU floating-point math (fp32) differs slightly on every run. So rerunning the same scene can give a slightly different step count, and a scene on the success/failure boundary can change its result.
- You can run only one episode at a time (1 per user).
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
            raise gr.Error("Enter the task, seed and episode number.")
        if not 0 <= tid < len(env.TASKS):
            raise gr.Error("The task number must be 0~9.")
        if not 1 <= seed <= 2**31 - 1:
            raise gr.Error("Enter a seed from 1 to 2147483647. (0 is not allowed by the official instructions)")
        if not 0 <= ep <= MAX_EPISODE_INDEX:
            raise gr.Error(f"The episode number must be 0~{MAX_EPISODE_INDEX}.")
        if not 1 <= max_steps <= MAX_STEPS_CAP or not 1 <= stable <= 50:
            raise gr.Error(f"Max steps must be 1~{MAX_STEPS_CAP}, and consecutive success steps must be 1~50.")
        with PENDING_LOCK:
            if sess in ACTIVE_SESSIONS:
                raise gr.Error("An episode is already running. Wait for it to finish or stop it, then run again.")
            ACTIVE_SESSIONS.add(sess)
            job = Job(tid, seed, ep, max_steps, stable)
            job.t_submit = time.time()
            PENDING.add(job)
        jobs.put(job)
        head = f"**Task {tid}** · seed `{seed}` · episode {ep}"
        started = False

        def wait_msg():
            ahead = sum(1 for j in list(PENDING) if j.t_submit < job.t_submit and not j.cancelled.is_set())
            busy = sum(w.busy for w in workers)
            waiting_ahead = max(0, ahead - busy)          # jobs ahead that have not reached a worker yet
            if waiting_ahead == 0 and busy < len(workers):
                return f"{head} — preparing the scene…"
            return f"{head} — queued ({busy} running, {waiting_ahead} waiting ahead)"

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
                    yield f"{head} — running (0 / {max_steps} step)", payload[0], None, gr.update(), history
                elif kind == "progress":
                    step, frame = payload
                    yield f"{head} — running ({step} / {max_steps} step)", frame, None, gr.update(), history
                elif kind == "error":
                    raise gr.Error(f"Run error: {payload[0]}")
                elif kind == "done":
                    r = payload[0]
                    tag = ("<span class='result-ok'>Success</span>" if r["success"]
                           else "<span class='result-fail'>Failure</span>")
                    cond = ("Same as the official evaluation conditions" if official(max_steps, stable)
                            else f"**Not official conditions** (max {max_steps} step, {stable} consecutive step)")
                    t_sim = r["steps"] / env.CONTROL_HZ
                    msg = (f"{head} — {tag} · {r['steps']} step (simulated time {t_sim:.1f} s, "
                           f"actual compute {r['sec']:.1f} s)<br>{cond}")
                    history.insert(0, [tid, seed, ep, "Success" if r["success"] else "Failure", r["steps"],
                                       "Yes" if official(max_steps, stable) else "No"])
                    yield msg, gr.update(), r["video"], history, history
                    return
        finally:
            job.cancelled.set()   # page closed / stopped -> worker abandons the episode
            PENDING.discard(job)
            with PENDING_LOCK:
                ACTIVE_SESSIONS.discard(sess)

    def random_seed():
        return secrets.randbelow(2**31 - 1) + 1

    with gr.Blocks(title="Piper simulator", delete_cache=(1800, 3600)) as demo:
        gr.Markdown(INTRO.format(ckpt=ckpt_dir))
        with gr.Row():
            with gr.Column(scale=1, min_width=320):
                task_dd = gr.Dropdown(task_choices(), value=0, label="Task")
                with gr.Row():
                    seed_in = gr.Number(value=random_seed(), precision=0, minimum=1, maximum=2**31 - 1,
                                        label="seed", scale=3)
                    dice = gr.Button("Random seed", scale=1, min_width=90)
                ep_in = gr.Slider(0, MAX_EPISODE_INDEX, value=0, step=1,
                                  label="Episode number k (k-th scene of the official evaluation)")
                with gr.Accordion("Evaluation conditions (default = official conditions)", open=False):
                    max_in = gr.Number(value=500, precision=0, minimum=1, maximum=MAX_STEPS_CAP,
                                       label="Max steps")
                    stable_in = gr.Number(value=ev.REQUIRED_STABLE_STEPS, precision=0,
                                          label="Consecutive success steps")
                run_btn = gr.Button("Run", variant="primary")
                stop_btn = gr.Button("Stop")
            with gr.Column(scale=2):
                status = gr.Markdown("Choose a task and seed, then press **Run**.")
                live = gr.Image(label="Live view (left: front camera, right: wrist camera)",
                                format="jpeg", interactive=False, elem_id="live", height=300)
                video = gr.Video(label="Episode video (20 fps)", interactive=False, elem_id="video",
                                 autoplay=True, height=300)
        hist_state = gr.State([])
        hist = gr.Dataframe(headers=["Task", "seed", "Episode", "Result", "step", "Official conditions"],
                            datatype=["number", "number", "number", "str", "number", "str"],
                            value=[], interactive=False, label="Runs in this session")

        dice.click(random_seed, outputs=seed_in)
        ev_run = run_btn.click(run, inputs=[task_dd, seed_in, ep_in, max_in, stable_in, hist_state],
                               outputs=[status, live, video, hist, hist_state],
                               concurrency_limit=len(workers) * 4)

        def stop_msg(cur):
            cur = cur or ""
            return "Stopped." if ("— running (" in cur or "— queued (" in cur or "— preparing the scene" in cur) else gr.update()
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
