"""Measure parameter counts (feature extractor only, no classifier) and batch-1 latency of
torchvision backbone candidates for 2 cameras, plus the baseline ACT predict latency.

Usage: CUDA_VISIBLE_DEVICES=2 python tools/measure_backbones.py
"""
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
import torch.nn as nn
import torchvision.models as tvm

import model as M


def features(name):
    net = getattr(tvm, name)(weights=None)
    if name.startswith("resnet") or name.startswith("regnet"):
        body = nn.Sequential(*list(net.children())[:-2])
    elif name.startswith("efficientnet") or name.startswith("mobilenet") or name.startswith("convnext"):
        body = net.features
    elif name.startswith("swin"):
        body = nn.Sequential(net.features, net.norm)
    else:
        raise ValueError(name)
    return body


@torch.no_grad()
def bench(fn, n=50, warm=10):
    for _ in range(warm):
        fn()
    torch.cuda.synchronize()
    t0 = time.time()
    for _ in range(n):
        fn()
    torch.cuda.synchronize()
    return (time.time() - t0) / n * 1000


def main():
    dev = "cuda"
    names = ["resnet18", "resnet34", "resnet50", "efficientnet_b0", "efficientnet_b3",
             "mobilenet_v3_large", "regnet_y_800mf", "regnet_y_1_6gf", "regnet_y_3_2gf",
             "convnext_tiny", "efficientnet_v2_s", "swin_t"]
    res = [(120, 160), (180, 240), (240, 320)]
    print(f"{'backbone':22s} {'params(M)':>9s} {'out_ch':>6s} " +
          " ".join(f"{h}x{w}:fp32/bf16(ms,2cams)" for h, w in res))
    for n in names:
        body = features(n).to(dev).eval()
        p = sum(t.numel() for t in body.state_dict().values() if t.dtype.is_floating_point) / 1e6
        cols = []
        out_ch = None
        for h, w in res:
            x = torch.randn(2, 3, h, w, device=dev)  # 2 cameras as a batch of 2 (shared weights)
            out_ch = body(x).shape[1] if not n.startswith("swin") else body(x).shape[-1]
            t32 = bench(lambda: body(x))
            with torch.autocast("cuda", dtype=torch.bfloat16):
                t16 = bench(lambda: body(x))
            cols.append(f"{t32:6.2f}/{t16:6.2f}")
        print(f"{n:22s} {p:9.2f} {out_ch:6d} " + "   ".join(cols), flush=True)

    # Baseline ACT end-to-end predict latency (batch 1)
    act = M.build_model("act").to(dev).eval()
    obs = {"front": torch.rand(1, 3, 240, 320, device=dev), "wrist": torch.rand(1, 3, 240, 320, device=dev),
           "state": torch.randn(1, 7, device=dev), "instruction": [M.TASKS[0]]}
    t32 = bench(lambda: act.predict(obs))
    with torch.autocast("cuda", dtype=torch.bfloat16):
        t16 = bench(lambda: act.predict(obs))
    n_sd = sum(t.numel() for t in act.state_dict().values())
    print(f"ACT baseline predict: fp32 {t32:.2f} ms, bf16 {t16:.2f} ms, state_dict numel {n_sd/1e6:.3f}M")


if __name__ == "__main__":
    main()
