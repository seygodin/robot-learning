"""
Save/load the checkpoints used for evaluation in a safe format.


    checkpoint/
    ├── weights.safetensors   # tensors of the model state_dict only (no pickle)
    ├── config.json           # values needed to rebuild the model (plain JSON)
    ├── normalization.npz     # normalization statistics (loadable with allow_pickle=False)
    └── vocab.json            # tokenizer vocabulary (plain JSON)


"""
import json
import os

import numpy as np
import torch
from safetensors.torch import load_file, save_file

import model as model_lib


def save_artifacts(model, config, norm_stats, vocab, out_dir):
    """model: nn.Module (only its state_dict at save time is used; optimizer etc. are ignored).
    config: only values that serialize directly to JSON (no tensors/numpy) - everything
            needed to rebuild the model (model_name, chunk_size, model_kwargs, etc.).
    norm_stats: {"state_mean":, "state_std":, "action_mean":, "action_std":} numpy.
    vocab: {"word2idx": {...}, "max_len": int} """
    os.makedirs(out_dir, exist_ok=True)

    state_dict = {k: v.detach().clone().contiguous().cpu()
                  for k, v in model.state_dict().items()}
    save_file(state_dict, os.path.join(out_dir, "weights.safetensors"))

    with open(os.path.join(out_dir, "config.json"), "w") as f:
        json.dump(config, f, indent=2, ensure_ascii=False)

    np.savez(os.path.join(out_dir, "normalization.npz"),
              **{k: np.asarray(v, dtype=np.float32) for k, v in norm_stats.items()})

    with open(os.path.join(out_dir, "vocab.json"), "w") as f:
        json.dump(vocab, f, indent=2, ensure_ascii=False)


def load_artifacts(ckpt_dir, device=None):
    """Returns: (model, norm_stats (dict of numpy), config)."""
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")

    with open(os.path.join(ckpt_dir, "config.json")) as f:
        config = json.load(f)

    model = model_lib.build_model(config["model_name"], chunk_size=config["chunk_size"],
                                   **config["model_kwargs"])
    state_dict = load_file(os.path.join(ckpt_dir, "weights.safetensors"), device=device)
    model.load_state_dict(state_dict)
    model.to(device)

    with np.load(os.path.join(ckpt_dir, "normalization.npz"), allow_pickle=False) as nz:
        norm_stats = {k: nz[k] for k in nz.files}

    with open(os.path.join(ckpt_dir, "vocab.json")) as f:
        vocab = json.load(f)
    model.word2idx = vocab["word2idx"]
    model.max_len = vocab["max_len"]

    model.eval()
    return model, norm_stats, config