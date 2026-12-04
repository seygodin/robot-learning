"""Pre-flight check (Agent.md §3) + rule checks for a registered model.

Checks: predict shape (1, chunk, 7), params <= 50M, finite loss/grads/preds,
pretrained weights loaded at train time (spatial variants), safetensors save/load
roundtrip identical (incl. buffers), no .pth/.pt/.pkl/torch.load during the eval
rebuild, checkpoint folder <= 250MB.

Usage: python tools/preflight.py <model_name>
"""
import builtins
import os
import sys
import tempfile
import time

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import artifacts
import model as M
from tasks import TASKS

name = sys.argv[1]
dev = "cuda" if torch.cuda.is_available() else "cpu"
chunk = M.DEFAULT_CHUNK_SIZE
torch.manual_seed(0)
kw = M.resolve_kwargs(name, chunk_size=chunk)
kw.pop("chunk_size")
m = M.build_model(name, chunk_size=chunk, **kw).to(dev)
opt = m.configure_optimizer(1e-4)
n = sum(p.numel() for p in m.parameters())
B = 8


def mk():
    b = {"front": torch.rand(B, 3, 240, 320, device=dev), "wrist": torch.rand(B, 3, 240, 320, device=dev),
         "state": torch.randn(B, 7, device=dev), "instruction": [TASKS[i % 10] for i in range(B)],
         "actions": torch.randn(B, chunk, 7, device=dev),
         "is_pad": torch.zeros(B, chunk, dtype=torch.bool, device=dev)}
    # two-valued normalized gripper, like the real data
    b["actions"][..., 6] = torch.where(torch.rand(B, chunk, device=dev) > 0.5, 0.97, -1.03)
    b["is_pad"][:, -5:] = True
    return b


spatial = getattr(m, "spatial", False)
conv1_before = m.front_tok.net.conv1.weight.detach().clone() if spatial else None
m.train()
t0 = time.time()
for _ in range(3):
    batch = mk()
    with torch.autocast(dev, dtype=torch.bfloat16, enabled=m.autocast_bf16 and dev == "cuda"):
        loss, metrics = m.compute_loss(batch)
    opt.zero_grad()
    loss.backward()
    opt.step()
if dev == "cuda":
    torch.cuda.synchronize()
step_s = (time.time() - t0) / 3
grad_ok = all(torch.isfinite(p.grad).all() for p in m.parameters() if p.grad is not None)
pre_ok = True
if spatial and getattr(m, "_needs_pretrained", False) is False and kw.get("pretrained", False):
    import torchvision
    ref = torchvision.models.ResNet18_Weights.IMAGENET1K_V1.get_state_dict(progress=False)["conv1.weight"].to(dev)
    pre_ok = ((m.front_tok.net.conv1.weight - ref).abs().max().item() < 1e-3
              and not torch.equal(conv1_before, ref))

m.eval()
obs = {k: v[:1] for k, v in mk().items() if k not in ("actions", "is_pad")}
pred = m.predict(obs)

with tempfile.TemporaryDirectory() as d:
    norm = {k: np.zeros(7, np.float32) for k in ("state_mean", "action_mean")}
    norm.update({k: np.ones(7, np.float32) for k in ("state_std", "action_std")})
    artifacts.save_artifacts(m, {"model_name": name, "chunk_size": chunk, "model_kwargs": kw}, norm,
                             {"word2idx": m.word2idx, "max_len": m.max_len}, d)
    size_mb = sum(os.path.getsize(os.path.join(d, f)) for f in os.listdir(d)) / 1e6
    opened = []
    real_open, real_tload = builtins.open, torch.load

    def spy_open(f, *a, **k):
        opened.append(str(f))
        return real_open(f, *a, **k)

    def spy_tload(f, *a, **k):
        opened.append("torch.load:" + str(f))
        return real_tload(f, *a, **k)

    builtins.open, torch.load = spy_open, spy_tload
    try:
        m2, _, _ = artifacts.load_artifacts(d, dev)
    finally:
        builtins.open, torch.load = real_open, real_tload
    pred2 = m2.predict(obs)
    pth = [o for o in opened if o.endswith((".pth", ".pt", ".pkl", ".ckpt")) or o.startswith("torch.load")]

buf = {k: round(v.item(), 5) for k, v in m2.named_buffers() if k.startswith("grip_")}
checks = {
    f"predict shape (1,{chunk},7)": tuple(pred.shape) == (1, chunk, 7),
    f"params {n / 1e6:.2f}M <= 50M": n <= 50_000_000,
    f"loss finite {loss.item():.3f} {({k: round(v, 3) for k, v in metrics.items()})}": bool(torch.isfinite(loss)),
    "grads finite": grad_ok,
    "predict finite": bool(torch.isfinite(pred).all()),
    "pretrained weights loaded at train time (if used)": pre_ok,
    f"roundtrip predict identical (max diff {(pred - pred2).abs().max().item():.2e}) buffers={buf}":
        torch.allclose(pred, pred2, atol=1e-5),
    f"no .pth/.pt/.pkl/torch.load during eval rebuild {pth}": not pth,
    f"ckpt {size_mb:.1f}MB <= 250MB": size_mb <= 250,
}
for k, v in checks.items():
    print(("PASS " if v else "FAIL ") + k)
print(f"[{name}] ~{step_s:.3f}s/step (B={B}, first step includes any pretrained load)")
sys.exit(0 if all(checks.values()) else 1)
