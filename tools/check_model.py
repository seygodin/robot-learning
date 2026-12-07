"""Submission gate for a registered model: rule compliance + size + latency.

Checks (A1/A8/A9/A10/A14 in docs/CONSTRAINTS.md):
  - full state_dict numel <= 50M, saved checkpoint folder <= 250MB, only safetensors/json/npz files
  - kwargs JSON-serialisable; save_artifacts -> load_artifacts strict round trip with identical outputs
  - no network / torch.hub access during __init__ or load (hub download functions patched to raise)
  - batch-1 predict: fp32 output (B, chunk, 7), deterministic, finite with NaN state
  - batch-1 predict latency via the real ModelPolicy-style autocast context

Usage: CUDA_VISIBLE_DEVICES=3 python tools/check_model.py act_plus [act_plus_fkkp ...]
"""
import json
import os
import sys
import tempfile
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import torch
import torch.hub

import artifacts
import model as M


def _forbid(*a, **k):
    raise RuntimeError("network/hub access during __init__/load is forbidden")


def bench(fn, n=100, warm=20):
    for _ in range(warm):
        fn()
    torch.cuda.synchronize()
    t0 = time.time()
    for _ in range(n):
        fn()
    torch.cuda.synchronize()
    return (time.time() - t0) / n * 1000


def check(name, dev="cuda"):
    out = {"model": name}
    orig = (torch.hub.load_state_dict_from_url, torch.hub.download_url_to_file)
    torch.hub.load_state_dict_from_url = _forbid
    torch.hub.download_url_to_file = _forbid
    try:
        kw = M.resolve_kwargs(name)
        json.dumps(kw)
        m = M.build_model(name, **kw).to(dev)
    except Exception:
        torch.hub.load_state_dict_from_url, torch.hub.download_url_to_file = orig
        raise
    sd = m.state_dict()
    out["state_dict_numel_M"] = round(sum(t.numel() for t in sd.values()) / 1e6, 3)
    out["params_M"] = round(sum(p.numel() for p in m.parameters()) / 1e6, 3)
    assert out["state_dict_numel_M"] <= 50.0, out

    stats = {k: np.zeros(7, np.float32) if "mean" in k else np.ones(7, np.float32)
             for k in ("state_mean", "state_std", "action_mean", "action_std")}
    with tempfile.TemporaryDirectory() as td:
        m.eval()
        cs = kw.pop("chunk_size")
        config = {"model_name": name, "chunk_size": cs, "model_kwargs": kw}
        vocab = {"word2idx": getattr(m, "word2idx", {}), "max_len": int(getattr(m, "max_len", 20))}
        artifacts.save_artifacts(m, config, stats, vocab, td)
        files = os.listdir(td)
        out["files"] = sorted(files)
        out["ckpt_MB"] = round(sum(os.path.getsize(os.path.join(td, f)) for f in files) / 1e6, 1)
        assert out["ckpt_MB"] <= 250
        assert all(f.endswith((".safetensors", ".json", ".npz")) for f in files), files
        loaded = artifacts.load_artifacts(td, dev)
        m2 = loaded[0] if isinstance(loaded, tuple) else loaded
    torch.hub.load_state_dict_from_url, torch.hub.download_url_to_file = orig

    obs = {"front": torch.rand(1, 3, 240, 320, device=dev), "wrist": torch.rand(1, 3, 240, 320, device=dev),
           "state": torch.randn(1, 7, device=dev), "instruction": [M.TASKS[6]]}
    m.eval(); m2.eval()
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16, enabled=bool(m2.autocast_bf16)):
        a = m.predict(obs)
        b = m2.predict(obs)
        c = m2.predict(obs)
        bad = dict(obs, state=torch.full((1, 7), float("nan"), device=dev))
        d = m2.predict(bad)
    out["out_shape"] = list(b.shape)
    out["out_dtype"] = str(b.dtype)
    out["reload_maxdiff"] = float((a - b).abs().max())
    out["repeat_maxdiff"] = float((b - c).abs().max())
    out["nan_state_finite"] = bool(torch.isfinite(d).all())
    out["autocast_bf16_at_eval"] = bool(m2.autocast_bf16)

    def run():
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16, enabled=bool(m2.autocast_bf16)):
            m2.predict(obs)
    out["predict_ms"] = round(bench(run), 2)
    return out


def _takes(fn, n):
    import inspect
    return len(inspect.signature(fn).parameters) >= n


if __name__ == "__main__":
    for nm in sys.argv[1:] or ["act_plus"]:
        print(json.dumps(check(nm)), flush=True)
