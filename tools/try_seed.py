"""Evaluate the final policy under the official assignment conditions and browse the result.

Official conditions (evaluate_multitask.py defaults): all 10 tasks x 50 episodes, a fresh random seed per run
(never 0), max 500 steps, success = criteria held for 5 consecutive steps, per-task 95% Wilson CI,
score = mean of the 10 per-task success rates.

Two modes, same scenes and same results:
  fast (default)  tools/eval_par.py: the official run_episode, one process per task over several GPUs
                  (~10 min). Prints the result in the exact evaluate_multitask.py output format.
  --official      runs the unmodified `python evaluate_multitask.py --ckpt-dir ... --seed ...` itself,
                  sequentially on one GPU (slow), and keeps its console output verbatim (for the report).

Both write <out>/eval_output.txt (official-format text) and <out>/index.html (summary table with 95% CI
+ videos, front | wrist camera). Fast mode saves the first --n-videos episodes of every task and every
failed episode; official mode saves what evaluate_multitask.py saves (the first --n-videos per task).

Usage:
  python tools/try_seed.py                          # random seed, official conditions
  python tools/try_seed.py --seed 4242              # your seed
  python tools/try_seed.py --official               # run evaluate_multitask.py itself (slow)
  python tools/try_seed.py --seed 77 --tasks 4 --episodes 10    # quick look (not the official condition)
  python tools/try_seed.py --seed 77 --serve 8765   # then open http://localhost:8765 (ssh -L 8765:localhost:8765 ...)
  python tools/try_seed.py --html-only runs/try/s77 # rebuild the page of an earlier run
"""
import argparse
import glob
import html
import json
import math
import os
import random
import re
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FINAL_CKPT = "checkpoint/s8_mix9_seed1"
PY = sys.executable  # python of the piper_sim environment
ALL_TASKS = "0,1,2,3,4,5,6,7,8,9"
sys.path.insert(0, ROOT)


def wilson_ci(n_success, n_total, z=1.96):
    """Same formula as evaluate_multitask.wilson_ci (copied so this file does not import mujoco)."""
    if n_total == 0:
        return 0.0, 0.0
    p = n_success / n_total
    denom = 1 + z**2 / n_total
    center = (p + z**2 / (2 * n_total)) / denom
    half = (z * math.sqrt(p * (1 - p) / n_total + z**2 / (4 * n_total**2))) / denom
    return max(0.0, center - half), min(1.0, center + half)


def task_list():
    import env
    return env.TASKS


def official_text(meta, res):
    """evaluate_multitask.py's console output for these results (same strings and formatting)."""
    tasks = task_list()
    lines = [f"=== Multi-task evaluation: {len(res)} tasks x {meta['episodes']} episodes, "
             f"seed={meta['seed']}, max_steps={meta['max_steps']} ===", ""]
    rates = []
    for tid in sorted(res):
        k, n = res[tid]["success"], res[tid]["n"]
        lo, hi = wilson_ci(k, n)
        rates.append(k / n)
        lines += [f"[task {tid}] {tasks[tid]!r}", f"    {k}/{n} succeeded ({k / n:.1%})  95% CI [{lo:.1%}, {hi:.1%}]"]
    lines += ["", f"=== Average success rate over the {len(res)} tasks: {sum(rates) / len(rates):.1%} ==="]
    return "\n".join(lines) + "\n"


def parse_official_log(text):
    res = {}
    for m in re.finditer(r"\[task (\d+)\] .*\n\s+(\d+)/(\d+) succeeded", text):
        res[int(m.group(1))] = {"success": int(m.group(2)), "n": int(m.group(3)), "episodes": None}
    m = re.search(r"seed=(\d+), max_steps=(\d+)", text)
    return res, (int(m.group(1)) if m else None), (int(m.group(2)) if m else None)


def collect_videos(out):
    """{tid: [(ep, ok, relpath)]} for both naming schemes (eval_par / evaluate_multitask)."""
    vids = {}
    for p in sorted(glob.glob(os.path.join(out, "**", "task*.mp4"), recursive=True)):
        name, rel = os.path.basename(p), os.path.relpath(p, out)
        m = re.fullmatch(r"task(\d+)_ep(\d+)_(ok|fail)\.mp4", name)            # eval_par: 0-based episode
        if m:
            vids.setdefault(int(m.group(1)), []).append((int(m.group(2)), m.group(3) == "ok", rel))
            continue
        m = re.fullmatch(r"task(\d+)_(\d+)_(success|fail)\.mp4", name)         # official: k-th saved = episode k-1
        if m:
            vids.setdefault(int(m.group(1)), []).append((int(m.group(2)) - 1, m.group(3) == "success", rel))
    return {t: sorted(v) for t, v in vids.items()}


def build_html(out):
    meta = json.load(open(os.path.join(out, "meta.json")))
    res = {int(k): v for k, v in json.load(open(os.path.join(out, "per_task.json"))).items()}
    tasks = task_list()
    vids = collect_videos(out)
    rates = [res[t]["success"] / res[t]["n"] for t in res]
    mean = sum(rates) / len(rates)
    tot_ok, tot_n = sum(r["success"] for r in res.values()), sum(r["n"] for r in res.values())
    official_cond = (meta["episodes"] == 50 and len(res) == 10 and meta["max_steps"] == 500
                     and meta["stable_steps"] == 5)
    rows, secs = [], []
    for t in sorted(res):
        k, n = res[t]["success"], res[t]["n"]
        lo, hi = wilson_ci(k, n)
        eps = res[t].get("episodes")
        fails = [e["ep"] for e in eps if not e["success"]] if eps else None
        fail_txt = ("–" if not fails else ", ".join(str(e) for e in fails)) if fails is not None else "(no record)"
        cls = " class='bad'" if k < n else ""
        rows.append(f"<tr{cls}><td>{t}</td><td>{html.escape(tasks[t])}</td><td class='num'>{k} / {n}</td>"
                    f"<td class='num'>{k / n:.1%}</td><td class='num'>[{lo:.1%}, {hi:.1%}]</td><td>{fail_txt}</td></tr>")
        cards = []
        for ep, ok, rel in vids.get(t, []):
            tag = "ok" if ok else "fail"
            cards.append(f"<figure class='{tag}'><video src='{html.escape(rel)}' controls preload='none' muted></video>"
                         f"<figcaption>ep {ep} · <b>{'Success' if ok else 'Failure'}</b></figcaption></figure>")
        if cards:
            secs.append(f"<section><h2>task {t} <span>{html.escape(tasks[t])}</span></h2>"
                        f"<div class='grid'>{''.join(cards)}</div></section>")
    text = open(os.path.join(out, "eval_output.txt")).read()
    mode = "evaluate_multitask.py run directly" if meta["mode"] == "official" else \
        "tools/eval_par.py parallel run (official run_episode, same scenes and same results)"
    cond = "Same as the official evaluation conditions" if official_cond else "<b class='warn'>Not official conditions (check the number of tasks, episodes and steps)</b>"
    vid_note = ("First {0} episodes of each task + all failed episodes" if meta["mode"] == "fast" and meta.get("fail_videos")
                else "First {0} episodes of each task").format(meta["n_videos"])
    page = f"""<!doctype html><html lang="ko"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1"><title>seed {meta['seed']} evaluation</title>
<style>
:root{{--bg:#fff;--fg:#1a1a1a;--mute:#666;--line:#e3e3e3;--ok:#1f7a3a;--fail:#b3261e;--code:#f5f5f5}}
@media (prefers-color-scheme:dark){{:root{{--bg:#151515;--fg:#eee;--mute:#aaa;--line:#333;--ok:#5cc27a;--fail:#ff8a80;--code:#222}}}}
body{{background:var(--bg);color:var(--fg);font:14px/1.5 system-ui,sans-serif;margin:0 auto;max-width:1400px;padding:16px}}
h1{{font-size:22px;margin:0 0 4px}} .sub{{color:var(--mute);margin-bottom:16px}} .warn{{color:var(--fail)}}
table{{border-collapse:collapse;margin-bottom:16px}} td,th{{border-bottom:1px solid var(--line);padding:4px 10px;text-align:left}}
tr.bad td{{color:var(--fail)}} .num{{text-align:right;font-variant-numeric:tabular-nums}}
pre{{background:var(--code);padding:12px;border-radius:8px;overflow-x:auto;font-size:12.5px}}
details{{margin-bottom:16px}} h2{{font-size:16px;margin:24px 0 8px}} h2 span{{color:var(--mute);font-weight:400;font-size:14px}}
.grid{{display:grid;grid-template-columns:repeat(auto-fill,minmax(420px,1fr));gap:12px}}
figure{{margin:0;border:2px solid var(--line);border-radius:8px;overflow:hidden}} figure.fail{{border-color:var(--fail)}}
video{{width:100%;display:block;background:#000;aspect-ratio:640/240}} figcaption{{padding:4px 8px}}
.ok b{{color:var(--ok)}} .fail b{{color:var(--fail)}} label{{display:inline-block;margin:8px 0}}
</style></head><body>
<h1>Mean success rate {mean:.1%} <span style="font-weight:400;font-size:16px">({tot_ok} / {tot_n} episodes)</span></h1>
<div class="sub">seed {meta['seed']} · {len(res)} task × {meta['episodes']} episodes · max {meta['max_steps']} step ·
success held for {meta['stable_steps']} consecutive steps · {cond}<br>checkpoint {html.escape(meta['ckpt'])} · {mode}</div>
<table><tr><th>task</th><th>instruction</th><th>Success</th><th>Success rate</th><th>95% CI (Wilson)</th><th>Failed episodes</th></tr>
{''.join(rows)}</table>
<details><summary>evaluate_multitask.py output format</summary><pre>{html.escape(text)}</pre></details>
<div class="sub">Videos: {vid_note} · left: front camera, right: wrist camera (20 fps)</div>
<label><input type="checkbox" id="onlyfail"> Show failed videos only</label>
{''.join(secs)}
<script>
document.getElementById('onlyfail').addEventListener('change', e => {{
  document.querySelectorAll('figure.ok').forEach(f => f.style.display = e.target.checked ? 'none' : '');
}});
</script></body></html>"""
    path = os.path.join(out, "index.html")
    with open(path, "w") as f:
        f.write(page)
    return path, mean


def run_fast(args, seed, out):
    cmd = [PY if os.path.exists(PY) else sys.executable, os.path.join(ROOT, "tools", "eval_par.py"),
           "--ckpt-dir", args.ckpt_dir, "--seed", str(seed), "--tasks", args.tasks, "--episodes", str(args.episodes),
           "--max-steps", str(args.max_steps), "--stable-steps", str(args.stable_steps),
           "--n-videos", str(args.n_videos), "--gpus", args.gpus, "--out", out]
    if not args.no_fail_videos:
        cmd.append("--fail-videos")
    rc = subprocess.call(cmd, cwd=ROOT, env=dict(os.environ, MUJOCO_GL="egl"))
    if rc != 0 or not os.path.exists(os.path.join(out, "results.json")):
        raise SystemExit(f"evaluation failed (exit {rc}); see {out}/task*.log")
    summ = json.load(open(os.path.join(out, "results.json")))
    if summ["failed_workers"]:
        raise SystemExit(f"workers failed for tasks {summ['failed_workers']}; see {out}/task*.log")
    res = {}
    for t in [int(x) for x in args.tasks.split(",")]:
        r = json.load(open(os.path.join(out, f"task{t:02d}.json")))
        res[t] = {"success": r["success"], "n": r["n"], "episodes": r["episodes"]}
    return res


def run_official(args, seed, out):
    if args.tasks != ALL_TASKS:
        raise SystemExit("--official always runs all 10 tasks (evaluate_multitask.py has no task option)")
    gpu = args.gpus.split(",")[0]
    cmd = [PY if os.path.exists(PY) else sys.executable, "evaluate_multitask.py", "--ckpt-dir", args.ckpt_dir,
           "--seed", str(seed), "--episodes", str(args.episodes), "--max-steps", str(args.max_steps),
           "--stable-steps", str(args.stable_steps), "--n-videos", str(args.n_videos),
           "--out", os.path.join(out, "videos")]
    print("$ " + " ".join(cmd[1:]), flush=True)
    log_path = os.path.join(out, "eval_output.txt")
    # stdout (the result lines) is kept verbatim; stderr (tqdm progress bars) goes to the terminal
    with open(log_path, "w") as log:
        p = subprocess.Popen(cmd, cwd=ROOT, stdout=subprocess.PIPE, text=True,
                             env=dict(os.environ, MUJOCO_GL="egl", CUDA_VISIBLE_DEVICES=gpu))
        for line in p.stdout:
            sys.stdout.write(line)
            sys.stdout.flush()
            log.write(line)
            log.flush()
        rc = p.wait()
    if rc != 0:
        raise SystemExit(f"evaluate_multitask.py failed (exit {rc}); see {log_path}")
    res, _, _ = parse_official_log(open(log_path).read())
    if len(res) != 10:
        raise SystemExit(f"could not parse 10 task results from {log_path}")
    return res


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--seed", type=int, default=None, help="evaluation seed (default: a fresh random one, printed)")
    ap.add_argument("--official", action="store_true", help="run evaluate_multitask.py itself (sequential, slow)")
    ap.add_argument("--ckpt-dir", default=FINAL_CKPT)
    ap.add_argument("--episodes", type=int, default=50, help="episodes per task (official: 50)")
    ap.add_argument("--max-steps", type=int, default=500, help="official: 500")
    ap.add_argument("--stable-steps", type=int, default=5, help="official: 5")
    ap.add_argument("--tasks", default=ALL_TASKS, help="fast mode only (official: all 10)")
    ap.add_argument("--n-videos", type=int, default=3, help="save the first N episodes of every task")
    ap.add_argument("--no-fail-videos", action="store_true", help="fast mode: do not save every failed episode")
    ap.add_argument("--gpus", default="1,2,3", help="fast mode: GPUs to spread tasks over; official: first one")
    ap.add_argument("--out", default=None)
    ap.add_argument("--serve", type=int, default=None, metavar="PORT", help="serve the page on this port afterwards")
    ap.add_argument("--html-only", default=None, metavar="DIR", help="only rebuild index.html of an earlier run")
    args = ap.parse_args()

    if args.html_only:
        out = os.path.abspath(args.html_only)
    else:
        seed = args.seed if args.seed is not None else random.SystemRandom().randint(1, 2**31 - 1)
        if seed == 0:
            raise SystemExit("seed 0 is the training-data seed; use another one")
        mode = "official" if args.official else "fast"
        out = os.path.abspath(args.out or os.path.join(ROOT, "runs", "try", f"s{seed}" + ("_official" if args.official else "")))
        os.makedirs(out, exist_ok=True)
        print(f"seed {seed} ({mode}) -> {out}", flush=True)
        meta = {"seed": seed, "mode": mode, "ckpt": args.ckpt_dir, "episodes": args.episodes,
                "max_steps": args.max_steps, "stable_steps": args.stable_steps, "n_videos": args.n_videos,
                "fail_videos": not args.no_fail_videos}
        res = run_official(args, seed, out) if args.official else run_fast(args, seed, out)
        with open(os.path.join(out, "meta.json"), "w") as f:
            json.dump(meta, f, indent=1)
        with open(os.path.join(out, "per_task.json"), "w") as f:
            json.dump(res, f)
        if not args.official:
            text = official_text(meta, res)
            with open(os.path.join(out, "eval_output.txt"), "w") as f:
                f.write(text)
            print("\n" + text, end="")
    path, mean = build_html(out)
    print(f"page: {path}")
    if args.serve:
        import functools
        import http.server
        handler = functools.partial(http.server.SimpleHTTPRequestHandler, directory=out)
        print(f"serving http://localhost:{args.serve}/  (Ctrl+C to stop; from your PC: "
              f"ssh -L {args.serve}:localhost:{args.serve} <server>)")
        http.server.ThreadingHTTPServer(("127.0.0.1", args.serve), handler).serve_forever()


if __name__ == "__main__":
    main()
