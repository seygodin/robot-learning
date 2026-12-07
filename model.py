"""
The common spec every model follows (BaseModel) + model registry + built-in model (ACT).

How to add a new model (just add one class at the very bottom of this file):

    @register_model("my_model")
    class MyModel(BaseModel):
        def __init__(self, chunk_size=DEFAULT_CHUNK_SIZE, lr_scale=1.0):  # hyperparameters are free
            super().__init__(chunk_size)
            ...

        def compute_loss(self, batch):
            ...
            return loss, {"recon": recon.item()}      # (scalar loss tensor, dict for logging)

        @torch.no_grad()
        def predict(self, obs):
            ...
            return actions                             # (B, chunk_size, 7) normalized actions

Then you can immediately run:

    python train.py --model my_model --out checkpoint/my_model
    python evaluate_multitask.py --ckpt-dir checkpoint/my_model

There is no need to modify train.py / policy.py / evaluate_*.py (the model name and
constructor arguments are saved in the checkpoint, and policy.ModelPolicy uses them to
rebuild the model).

Input/output spec (batch / obs dictionaries)
--------------------------------------------
The batch of training `compute_loss(batch)` and the obs of inference `predict(obs)` use
the same keys (inference has no "actions" or "is_pad"). All tensors are already on the
same device as the model.

    "front":       (B, 3, 240, 320) float32, [0, 1] RGB front camera
    "wrist":       (B, 3, 240, 320) float32, [0, 1] RGB wrist camera
    "state":       (B, 7) float32, normalized (joint1~6 + gripper)
    "instruction": list[str], length B - the raw text as-is. The model handles
                   tokenization itself (the tokenizer/vocab must be built inside the
                   model so that the checkpoint alone can restore it)
    "actions":     (B, chunk_size, 7) float32, normalized ground-truth action chunk  [training only]
    "is_pad":      (B, chunk_size) bool, True = padding filled in past the end of the episode [training only]

The (B, chunk_size, 7) that `predict` returns is **normalized values**. De-normalization
(action_mean/std) and chunk stitching (temporal ensembling) are done by policy.ModelPolicy.
A model with chunk_size=1 (one that emits per step) can be used with the same spec.

Note: task_id is not passed in anywhere. Language conditioning comes only from the
instruction string (see text_utils.py). If a model is made to use task_id, evaluating
language understanding becomes meaningless.

The model arguments saved in the checkpoint (model_kwargs) are all of __init__'s
arguments (including defaults, excluding chunk_size). The values actually used for
training (including defaults you edited directly in this file) are recorded as-is
(see resolve_kwargs).
"""
import inspect

import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision

import text_utils as tu
from tasks import TASKS

DEFAULT_CHUNK_SIZE = 50  # predicts 2.5 s worth of actions at once (at 20Hz)
STATE_DIM = 7
ACTION_DIM = 7


# ---------------------------------------------------------------------------
# Common spec + registry
# ---------------------------------------------------------------------------
class BaseModel(nn.Module):
    """Parent of all student models. Only compute_loss / predict need to be implemented."""

    val_metric = "loss"
    # The next three are all optional - leaving the defaults makes the model behave like ACT.
    autocast_bf16 = False   # if True, the forward pass is automatically computed in bf16 during training (saves speed/memory)
    grad_clip_norm = None   # if set, gradients are clipped to this norm during training
    replan_every = 1        # during evaluation, call predict() again only once every this many steps (for slow models)

    def __init__(self, chunk_size=DEFAULT_CHUNK_SIZE):
        super().__init__()
        self.chunk_size = chunk_size

    def compute_loss(self, batch):
        """Returns: (loss: scalar tensor, metrics: {name: float})."""
        raise NotImplementedError

    @torch.no_grad()
    def predict(self, obs):
        """Returns: (B, chunk_size, 7) normalized actions. See the module docstring at the top."""
        raise NotImplementedError

    def configure_optimizer(self, lr):
        """Override if you need backbone freezing, per-layer lr, etc. Default is AdamW."""
        params = [p for p in self.parameters() if p.requires_grad]
        return torch.optim.AdamW(params, lr=lr, weight_decay=1e-4)


MODELS = {}


def register_model(name):
    def deco(cls):
        if name in MODELS:
            raise ValueError(f'Model name "{name}" is already registered')
        MODELS[name] = cls
        return cls
    return deco


def build_model(name, **kwargs):
    if name not in MODELS:
        raise KeyError(f'Model "{name}" not found. Registered models: {sorted(MODELS)}')
    return MODELS[name](**kwargs)


def resolve_kwargs(name, **kwargs):
    """Merge the values given explicitly in kwargs with the __init__ defaults and return
    all arguments that will actually apply. The model_kwargs that train.py saves in the
    checkpoint use this result - so that the hyperparameters actually used are always
    recorded as-is, even if you edited the __init__ defaults directly in the code."""
    sig = inspect.signature(MODELS[name].__init__)
    bound = sig.bind_partial(None, **kwargs)  # None: fills the self slot
    bound.apply_defaults()
    resolved = dict(bound.arguments)
    resolved.pop("self")
    return resolved


# ---------------------------------------------------------------------------
# Default model based on ACT (Action Chunking with Transformers, Zhao et al. 2023)
#
# In one sentence: a transformer model that looks at 2 cameras + the robot state +
# the instruction sentence and predicts chunk_size future actions at once.
#
# - Vision: the ResNet18 architecture, randomly initialized without ImageNet weights
#   (trained from scratch)
# - Language: the instruction sentence is split into words (text_utils.py) and read in
#   order by a GRU, which summarizes it into a single sentence vector (InstructionEncoder)
# - The 2 images + state + language + CVAE latent are all concatenated as tokens and fed
#   to a TransformerEncoder, and a TransformerDecoder extracts chunk_size future actions
#   at once using learned queries
# - CVAE latent z: during training only, it extracts "in what style this demonstration
#   moved" and feeds it to the decoder. At inference there are no ground-truth actions,
#   so z=0 is simply used.
# ---------------------------------------------------------------------------
def _resnet18_backbone():
    """Take only the torchvision ResNet18 "architecture" with weights=None (random
    initialization), so it is trained from scratch. avgpool/fc are removed and only
    the last conv feature map (512 channels) is used."""
    net = torchvision.models.resnet18(weights=None)
    return nn.Sequential(
        net.conv1, net.bn1, net.relu, net.maxpool,
        net.layer1, net.layer2, net.layer3, net.layer4,
    )  # (B, 512, H/32, W/32)


class VisionTokenizer(nn.Module):
    """Image -> (B, n_tokens, d_model) token sequence. A learned 2D positional embedding
    is added for each spatial position so the transformer can use "where" information."""

    def __init__(self, d_model, grid=(4, 5), cnn_dim=512):
        super().__init__()
        self.backbone = _resnet18_backbone()
        self.pool = nn.AdaptiveAvgPool2d(grid)
        self.proj = nn.Linear(cnn_dim, d_model)
        gh, gw = grid
        self.pos_embed = nn.Parameter(torch.randn(gh * gw, d_model) * 0.02)

    def forward(self, img):
        x = self.backbone(img)            # (B, cnn_dim, H', W')
        x = self.pool(x)                  # (B, cnn_dim, gh, gw)
        x = x.flatten(2).transpose(1, 2)  # (B, gh*gw, cnn_dim)
        x = self.proj(x) + self.pos_embed
        return x


class CVAEEncoder(nn.Module):
    """Used only during training: (state, ground-truth action chunk) -> (mu, logvar) of the
    latent z. Not called at inference; z=0 is substituted instead."""

    def __init__(self, d_model, state_dim, action_dim, latent_dim, chunk_size, nhead=4, num_layers=2):
        super().__init__()
        self.state_proj = nn.Linear(state_dim, d_model)
        self.action_proj = nn.Linear(action_dim, d_model)
        self.cls = nn.Parameter(torch.randn(1, 1, d_model) * 0.02)
        self.pos_embed = nn.Parameter(torch.randn(1 + 1 + chunk_size, d_model) * 0.02)
        layer = nn.TransformerEncoderLayer(d_model, nhead, dim_feedforward=4 * d_model,
                                            batch_first=True)
        self.encoder = nn.TransformerEncoder(layer, num_layers=num_layers)
        self.head = nn.Linear(d_model, 2 * latent_dim)
        self.latent_dim = latent_dim

    def forward(self, state, action_chunk, is_pad=None):
        """is_pad: (B, T) bool, marks padding (positions where the last action was
        repeated because the episode was short). Makes attention ignore those positions -
        otherwise the fake filled-in values would be attended to as if real, distorting
        the latent z."""
        B = state.shape[0]
        s = self.state_proj(state).unsqueeze(1)          # (B,1,d)
        a = self.action_proj(action_chunk)                # (B,T,d)
        cls = self.cls.expand(B, -1, -1)                  # (B,1,d)
        x = torch.cat([cls, s, a], dim=1) + self.pos_embed
        key_padding_mask = None
        if is_pad is not None:
            not_pad = torch.zeros(B, 2, dtype=torch.bool, device=x.device)  # cls and state are always valid
            key_padding_mask = torch.cat([not_pad, is_pad], dim=1)
        out = self.encoder(x, src_key_padding_mask=key_padding_mask)
        mu_logvar = self.head(out[:, 0])                  # use only the CLS token
        mu, logvar = mu_logvar.chunk(2, dim=-1)
        return mu, logvar


class InstructionEncoder(nn.Module):
    """Instruction token id sequence -> a single (B, d_model) sentence vector.
    A GRU (Gated Recurrent Unit) reads the sequence in order, only up to its true length,
    and the last hidden state is used - to distinguish sentences with the same word
    "composition" but a different order (e.g., task5 "pick up the block on the plate
    and put it in the basket" vs task7 "pick up the block in the basket and
    put it in the plate")."""

    def __init__(self, vocab_size, d_model):
        super().__init__()
        self.embed = nn.Embedding(vocab_size, d_model, padding_idx=0)
        self.gru = nn.GRU(input_size=d_model, hidden_size=d_model, batch_first=True)
        self.proj = nn.Linear(d_model, d_model)

    def forward(self, token_ids, token_mask):
        """token_ids, token_mask: (B, L) long/float, mask=1 means a real word."""
        lengths = token_mask.sum(dim=1).long().clamp_min(1).cpu()
        emb = self.embed(token_ids)
        packed = nn.utils.rnn.pack_padded_sequence(
            emb, lengths, batch_first=True, enforce_sorted=False)
        _, hidden = self.gru(packed)
        return self.proj(hidden[-1])


@register_model("act")
class ACT(BaseModel):
    # Uses "action_mae" as the validation metric - computed with predict() (z=0, inference
    # without ground-truth actions) so it sees the same conditions as actual evaluation.
    # The recon value in compute_loss() is computed with a z that the CVAE made after
    # "seeing" the ground-truth actions, so it is always better than reality (optimistic)
    # and cannot be used as a validation metric.
    val_metric = "action_mae"

    def __init__(self, chunk_size=DEFAULT_CHUNK_SIZE, d_model=128, latent_dim=32,
                 nhead=4, enc_layers=4, dec_layers=2, kl_weight=10.0, img_scale=0.5):
        """img_scale: downsamples front/wrist by this factor before they go into the
        backbone (ResNet18) to speed up training/inference. VisionTokenizer fixes the
        number of tokens with AdaptiveAvgPool2d so it accepts any resolution as-is;
        resizing only here means train.py/policy.py/env.py need no changes, and the
        same resolution always goes into training and inference (roll-out) (no
        mismatch). With img_scale=0.5 (default), 240x320 -> 120x160, and the ResNet
        compute drops to roughly 1/4. img_scale=1.0 disables resizing."""
        super().__init__(chunk_size)
        self.kl_weight = kl_weight
        self.img_scale = img_scale
        # Build the instruction vocabulary from the 10 task sentences (tasks.TASKS).
        # After training, this vocabulary is saved as-is in the checkpoint too, so that
        # even if the sentences in tasks.py change later, already-trained models are unaffected.
        self.word2idx = tu.build_vocab(TASKS)
        self.max_len = tu.MAX_LEN

        self.front_tok = VisionTokenizer(d_model)
        self.wrist_tok = VisionTokenizer(d_model)
        self.state_proj = nn.Linear(STATE_DIM, d_model)
        self.latent_proj = nn.Linear(latent_dim, d_model)
        self.latent_dim = latent_dim
        self.instr_encoder = InstructionEncoder(len(self.word2idx), d_model)

        self.cvae_encoder = CVAEEncoder(d_model, STATE_DIM, ACTION_DIM, latent_dim, chunk_size, nhead)

        enc_layer = nn.TransformerEncoderLayer(d_model, nhead, dim_feedforward=4 * d_model,
                                                batch_first=True)
        self.transformer_encoder = nn.TransformerEncoder(enc_layer, num_layers=enc_layers)

        self.query_embed = nn.Parameter(torch.randn(chunk_size, d_model) * 0.02)
        dec_layer = nn.TransformerDecoderLayer(d_model, nhead, dim_feedforward=4 * d_model,
                                                batch_first=True)
        self.transformer_decoder = nn.TransformerDecoder(dec_layer, num_layers=dec_layers)

        self.action_head = nn.Linear(d_model, ACTION_DIM)

    def _tokenize(self, instructions, device):
        ids, mask = zip(*(tu.encode(s, self.word2idx, self.max_len) for s in instructions))
        return (torch.tensor(ids, dtype=torch.long, device=device),
                torch.tensor(mask, dtype=torch.float32, device=device))

    def _resize(self, img):
        return F.interpolate(img, scale_factor=self.img_scale, mode="bilinear",
                              align_corners=False)

    def _forward(self, front, wrist, state, instructions, action_chunk=None, is_pad=None):
        if self.img_scale != 1.0:
            front, wrist = self._resize(front), self._resize(wrist)
        B = state.shape[0]
        if action_chunk is not None:
            mu, logvar = self.cvae_encoder(state, action_chunk, is_pad)
            std = torch.exp(0.5 * logvar)
            z = mu + std * torch.randn_like(std)
        else:
            mu = logvar = None
            z = torch.zeros(B, self.latent_dim, device=state.device, dtype=state.dtype)

        instr_ids, instr_mask = self._tokenize(instructions, state.device)
        src = torch.cat([
            self.front_tok(front),
            self.wrist_tok(wrist),
            self.state_proj(state).unsqueeze(1),
            self.latent_proj(z).unsqueeze(1),
            self.instr_encoder(instr_ids, instr_mask).unsqueeze(1),
        ], dim=1)
        memory = self.transformer_encoder(src)
        queries = self.query_embed.unsqueeze(0).expand(B, -1, -1)
        decoded = self.transformer_decoder(queries, memory)
        return self.action_head(decoded), mu, logvar

    def compute_loss(self, batch):
        target = batch["actions"]
        pred, mu, logvar = self._forward(batch["front"], batch["wrist"], batch["state"],
                                          batch["instruction"], action_chunk=target,
                                          is_pad=batch["is_pad"])
        # Default loss function based on the ACT paper: recon (L1) + kl_weight * kl.

        # recon: how much the predicted actions differ from the ground-truth actions
        # (L1 error) - this is the "ordinary" regression loss. Padding (is_pad) positions
        # are fake values, so they are excluded. (It sums over the 7 dimensions of a step,
        # so it is 7x larger than a per-dimension average.)

        # kl: a regularization term that keeps the CVAE latent z from straying away from
        # the neighborhood of z=0 (standard normal distribution) used at inference.
        valid = (~batch["is_pad"]).unsqueeze(-1).float()  # (B, chunk_size, 1)
        recon = (torch.abs(pred - target) * valid).sum() / valid.sum().clamp_min(1.0)
        kl = (-0.5 * (1 + logvar - mu.pow(2) - logvar.exp())).sum(-1).mean()
        return recon + self.kl_weight * kl, {"recon": recon.item(), "kl": kl.item()}

    @torch.no_grad()
    def predict(self, obs):
        pred, _, _ = self._forward(obs["front"], obs["wrist"], obs["state"], obs["instruction"])
        return pred


# ---------------------------------------------------------------------------
# Add new models below here as @register_model("name") classes
# ---------------------------------------------------------------------------

import math  # noqa: E402
import os  # noqa: E402
import types  # noqa: E402

from torchvision.ops.misc import FrozenBatchNorm2d  # noqa: E402

_IMNET_MEAN = [0.485, 0.456, 0.406]
_IMNET_STD = [0.229, 0.224, 0.225]

# Piper kinematics / cameras, extracted once from env.build_model() (MuJoCo) and hard-coded so the
# model never imports mujoco. Torch FK matches mj_forward to 1e-6 m (LQ-Spatial verify_fk.py).
_PIPER_BODY_POS = [[0.0, 0.0, 0.123], [0.0, 0.0, 0.0], [0.28358, 0.028726, 0.0],
                   [-0.24221, 0.068514, 0.0], [0.0, 0.0, 0.0], [0.0, 0.091, 0.001416]]
_PIPER_BODY_QUAT = [[0.707105, 0.0, 0.0, -0.707108], [0.499998, 0.5, -0.500002, -0.5],
                    [0.998726, 0.0, 0.0, 0.050454], [0.544767, -0.544769, -0.450809, 0.450808],
                    [0.707105, 0.707108, 0.0, 0.0], [0.0, 0.0, -0.707105, -0.707108]]
_GRASP_SITE = [0.0, 0.0, 0.12]
_WRIST_CAM_POS = [-0.0527, 0.0, 0.0279]
_WRIST_CAM_QUAT = [-0.15304134, -0.69034654, 0.69034654, 0.15304134]
_FRONT_CAM_POS = [1.1, 0.0, 0.55]
_FRONT_CAM_XMAT = [[0.0, -0.5665288228870653, 0.8240419241993676], [1.0, 0.0, 0.0],
                   [0.0, 0.8240419241993676, 0.5665288228870653]]
_CAM_FOVY_DEG = 43.0
# Exact train.py normalisation stats for the original 50 demos/task (seed-0 split, 92,565 frames),
# from compute_stats.py. ONLY used to map normalised chunks back to radians for the FK / keypoint
# aux losses (never touches the action target). Re-run compute_stats.py when the data changes.
_NORM_STATS_50 = {
    "state_mean": [-0.0073, 1.83933, -1.45369, 0.00111, 1.04009, -0.01968, 0.83257],
    "state_std": [0.57209, 0.2394, 0.29441, 0.1622, 0.30582, 0.69052, 0.16125],
    "action_mean": [-0.00777, 1.84019, -1.45565, 0.00126, 1.06562, -0.02081, 0.51097],
    "action_std": [0.57449, 0.23904, 0.29655, 0.16851, 0.277, 0.70524, 0.48984],
}


def _quat_to_mat(q):
    w, x, y, z = q
    n = math.sqrt(w * w + x * x + y * y + z * z)
    w, x, y, z = w / n, x / n, y / n, z / n
    return [[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]]


def _conv_out(n, n_halvings):
    for _ in range(n_halvings):
        n = (n + 1) // 2  # every ResNet stride-2 op (k3/p1 conv, maxpool) is ceil(n/2)
    return n


def _sincos_2d(h, w, dim):
    y, x = torch.meshgrid(torch.arange(h, dtype=torch.float32),
                          torch.arange(w, dtype=torch.float32), indexing="ij")
    d4 = dim // 4
    om = 1.0 / (10000 ** (torch.arange(d4, dtype=torch.float32) / d4))
    ox, oy = x.flatten()[:, None] * om, y.flatten()[:, None] * om
    return torch.cat([ox.sin(), ox.cos(), oy.sin(), oy.cos()], 1)


def _cell_grid(h, w):
    """Cell-centre coords in [-1, 1] (align_corners=False), (h*w, 2) as (x, y)."""
    xs = (torch.arange(w, dtype=torch.float32) + 0.5) / w * 2 - 1
    ys = (torch.arange(h, dtype=torch.float32) + 0.5) / h * 2 - 1
    gy, gx = torch.meshgrid(ys, xs, indexing="ij")
    return torch.stack([gx.flatten(), gy.flatten()], -1)


class FiLMResNet18(nn.Module):
    """torchvision ResNet18 trunk with FrozenBatchNorm2d (keys match torchvision -> ImageNet
    weights load directly) + language FiLM after each stage (layer1..4), zero-init = identity.
    Optional stride-16 dense map (layer3 + upsampled layer4) for the keypoint slots."""
    STAGE_CH = (64, 128, 256, 512)

    def __init__(self, d_cond, dense_dim=0):
        super().__init__()
        net = torchvision.models.resnet18(weights=None, norm_layer=FrozenBatchNorm2d)
        self.conv1, self.bn1, self.relu, self.maxpool = net.conv1, net.bn1, net.relu, net.maxpool
        self.layer1, self.layer2, self.layer3, self.layer4 = net.layer1, net.layer2, net.layer3, net.layer4
        self.film = nn.Linear(d_cond, 2 * sum(self.STAGE_CH))
        nn.init.zeros_(self.film.weight)
        nn.init.zeros_(self.film.bias)
        self.dense_dim = dense_dim
        if dense_dim:
            self.lat3 = nn.Conv2d(256, dense_dim, 1)
            self.lat4 = nn.Conv2d(512, dense_dim, 1)

    def trunk_parameters(self):
        return [p for n, p in self.named_parameters() if not n.startswith(("film.", "lat"))]

    def load_imagenet(self):
        sd = torchvision.models.ResNet18_Weights.IMAGENET1K_V1.get_state_dict(progress=False)
        sd = {k: v for k, v in sd.items()
              if not k.startswith("fc.") and not k.endswith("num_batches_tracked")}
        missing, unexpected = self.load_state_dict(sd, strict=False)
        assert not unexpected, unexpected
        assert all(k.startswith(("film.", "lat")) for k in missing), missing

    def forward(self, x, cond):
        x = self.maxpool(self.relu(self.bn1(self.conv1(x))))
        gb = self.film(cond)
        i, f3 = 0, None
        for li, layer in enumerate((self.layer1, self.layer2, self.layer3, self.layer4)):
            x = layer(x)
            c = x.shape[1]
            x = x * (1.0 + gb[:, i:i + c, None, None]) + gb[:, i + c:i + 2 * c, None, None]
            i += 2 * c
            if li == 2:
                f3 = x
        dense = None
        if self.dense_dim:
            dense = self.lat3(f3) + F.interpolate(self.lat4(x), size=f3.shape[-2:], mode="bilinear",
                                                  align_corners=False)
        return x, dense


class WordEncoder(nn.Module):
    """Word embedding + learned absolute positions + CLS + small pre-norm transformer.
    Order aware (task 5/7, 6/8). pad=None means no padding (batch-1 / equal-length batches)."""

    def __init__(self, vocab_size, max_len, d, nhead, layers, dropout):
        super().__init__()
        self.embed = nn.Embedding(vocab_size, d, padding_idx=0)
        self.cls = nn.Parameter(torch.randn(1, 1, d) * 0.02)
        self.pos = nn.Parameter(torch.randn(1, max_len + 1, d) * 0.02)
        layer = nn.TransformerEncoderLayer(d, nhead, 4 * d, dropout, batch_first=True,
                                           norm_first=True, activation="gelu")
        self.enc = nn.TransformerEncoder(layer, layers, norm=nn.LayerNorm(d), enable_nested_tensor=False)

    def forward(self, ids, pad):
        B, L = ids.shape
        x = torch.cat([self.cls.expand(B, -1, -1), self.embed(ids)], 1) + self.pos[:, :L + 1]
        return self.enc(x, src_key_padding_mask=pad)          # (B, L+1, d)


class KeypointSlots(nn.Module):
    """Language-queried keypoint slots (from LQ-Spatial). Slots read the sentence, then each slot
    does single-head softmax attention over a camera's stride-16 pixels -> attended feature +
    soft-argmax coordinate. Slot 0 = pick point, slot 1 = place point (supervised); rest free."""

    def __init__(self, d, nhead, n_slots, dropout, n_cams=2, dk=64):
        super().__init__()
        self.slots = nn.Parameter(torch.randn(1, n_slots, d) * 0.02)
        self.read = nn.TransformerDecoderLayer(d, nhead, 4 * d, dropout, batch_first=True,
                                               norm_first=True, activation="gelu")
        self.q = nn.ModuleList([nn.Linear(d, dk) for _ in range(n_cams)])
        self.k = nn.ModuleList([nn.Linear(d, dk) for _ in range(n_cams)])
        self.v = nn.ModuleList([nn.Linear(d, d) for _ in range(n_cams)])
        self.coord_mlp = nn.Sequential(nn.Linear(2, d), nn.GELU(), nn.Linear(d, d))
        self.cam_embed = nn.Parameter(torch.randn(n_cams, 1, n_slots, d) * 0.02)
        self.dk = dk

    def forward(self, lang_tok, lang_pad, dense_list, grid_list):
        B = lang_tok.shape[0]
        s = self.slots.expand(B, -1, -1) + lang_tok[:, :1]
        s = self.read(s, lang_tok, memory_key_padding_mask=lang_pad)
        toks, logits_all, coords_all = [], [], []
        for c, (dense, grid) in enumerate(zip(dense_list, grid_list)):
            with torch.autocast(dense.device.type, enabled=False):   # fp32 heatmap logits
                logits = torch.einsum("bsk,bnk->bsn", self.q[c](s.float()),
                                      self.k[c](dense.float())) / math.sqrt(self.dk)
                attn = logits.softmax(-1)
                coord = attn @ grid                                   # (B, S, 2)
            feat = torch.einsum("bsn,bnd->bsd", attn.to(dense.dtype), self.v[c](dense))
            toks.append(feat + self.coord_mlp(coord.to(feat.dtype)) + self.cam_embed[c])
            logits_all.append(logits)
            coords_all.append(coord)
        return toks, logits_all, coords_all


@register_model("act_plus")
class ActPlus(BaseModel):
    """See the module docstring. Every argument is explicit + JSON-serialisable (A9)."""
    val_metric = "action_mae"
    grad_clip_norm = 1.0
    replan_every = 1
    PARAM_CAP = 49.5e6                     # A1 safety margin (limit is 50M incl. buffers)

    def __init__(self, chunk_size=DEFAULT_CHUNK_SIZE, d_model=256, nhead=8, enc_layers=4,
                 dec_layers=4, lang_layers=2, ff_mult=4, dropout=0.1,
                 front_scale=1.0, wrist_scale=1.0,
                 gripper_weight=2.0, state_noise=0.02,
                 aug_shift_front=8, aug_shift_wrist=8, aug_bright=0.1, aug_contrast=0.1,
                 fk_weight=0.0, n_kp_slots=0, kp_weight=0.1,
                 pretrained=True, backbone_lr_mult=0.1, weight_decay=1e-4,
                 warmup_steps=1000, total_steps=0, min_lr_ratio=0.1, ema_decay=0.9995,
                 train_bf16=True, init_from="",
                 aug_gamma=0.0, aug_wb=0.0, aug_noise=0.0, aug_blur_p=0.0, aug_erase_p=0.0,
                 aug_rot_front=0.0, state_bias=0.0, norm_stats=None):
        super().__init__(chunk_size)
        self.d_model = d_model
        # sim-to-real augmentations (all off by default; only the act_plus_rob* variants turn them on)
        self.aug_gamma, self.aug_wb, self.aug_noise = aug_gamma, aug_wb, aug_noise
        self.aug_blur_p, self.aug_erase_p, self.aug_rot_front = aug_blur_p, aug_erase_p, aug_rot_front
        self.state_bias = state_bias
        self.init_from = init_from     # fine-tuning: parent checkpoint dir, loaded in configure_optimizer only
        self.front_scale, self.wrist_scale = front_scale, wrist_scale
        self.gripper_weight, self.state_noise = gripper_weight, state_noise
        self.aug_shift_front, self.aug_shift_wrist = aug_shift_front, aug_shift_wrist
        self.aug_bright, self.aug_contrast = aug_bright, aug_contrast
        self.fk_weight, self.n_kp_slots, self.kp_weight = fk_weight, n_kp_slots, kp_weight
        self.pretrained, self.backbone_lr_mult, self.weight_decay = pretrained, backbone_lr_mult, weight_decay
        self.warmup_steps, self.total_steps, self.min_lr_ratio = warmup_steps, total_steps, min_lr_ratio
        self.ema_decay, self.train_bf16 = ema_decay, train_bf16

        self.word2idx = tu.build_vocab(TASKS)
        self.max_len = tu.MAX_LEN
        d = d_model
        dense_dim = d if n_kp_slots > 0 else 0

        self.lang = WordEncoder(len(self.word2idx), self.max_len, d, nhead, lang_layers, dropout)
        self.front_cnn = FiLMResNet18(d, dense_dim)
        self.wrist_cnn = FiLMResNet18(d, dense_dim)
        self.front_proj = nn.Conv2d(512, d, 1)
        self.wrist_proj = nn.Conv2d(512, d, 1)
        hw = {}
        for cam, s in (("front", front_scale), ("wrist", wrist_scale)):
            H, W = round(240 * s), round(320 * s)
            hw[cam] = (H, W, _conv_out(H, 5), _conv_out(W, 5), _conv_out(H, 4), _conv_out(W, 4))
        self.front_pos = nn.Parameter(torch.randn(1, hw["front"][2] * hw["front"][3], d) * 0.02)
        self.wrist_pos = nn.Parameter(torch.randn(1, hw["wrist"][2] * hw["wrist"][3], d) * 0.02)
        self.state_proj = nn.Sequential(nn.Linear(STATE_DIM, d), nn.GELU(), nn.Linear(d, d))
        self.type_embed = nn.Parameter(torch.randn(4, d) * 0.02)   # front, wrist, state, lang
        if n_kp_slots > 0:
            self.kp = KeypointSlots(d, nhead, n_kp_slots, dropout)

        enc_layer = nn.TransformerEncoderLayer(d, nhead, ff_mult * d, dropout, batch_first=True,
                                               norm_first=True, activation="gelu")
        self.encoder = nn.TransformerEncoder(enc_layer, enc_layers, norm=nn.LayerNorm(d),
                                             enable_nested_tensor=False)
        dec_layer = nn.TransformerDecoderLayer(d, nhead, ff_mult * d, dropout, batch_first=True,
                                               norm_first=True, activation="gelu")
        self.decoder = nn.TransformerDecoder(dec_layer, dec_layers, norm=nn.LayerNorm(d))
        self.query = nn.Parameter(torch.randn(1, chunk_size, d) * 0.02)
        self.head = nn.Linear(d, ACTION_DIM)

        # ---- constants: non-persistent buffers (rebuilt from kwargs, never in the state_dict) ----
        def cb(name, v):
            self.register_buffer(name, v if torch.is_tensor(v) else torch.tensor(v, dtype=torch.float32),
                                 persistent=False)
        cb("img_mean", torch.tensor(_IMNET_MEAN).view(1, 3, 1, 1))
        cb("img_std", torch.tensor(_IMNET_STD).view(1, 3, 1, 1))
        w = torch.ones(ACTION_DIM)
        w[-1] = gripper_weight
        cb("dim_w", w)
        cb("ens_w", torch.exp(-0.1 * torch.arange(chunk_size, dtype=torch.float32)))  # ModelPolicy weights
        st = norm_stats or _NORM_STATS_50
        for k in ("state_mean", "state_std", "action_mean", "action_std"):
            cb(k, st[k])
        cb("kin_pos", _PIPER_BODY_POS)
        cb("kin_rot", [_quat_to_mat(q) for q in _PIPER_BODY_QUAT])
        cb("site_off", _GRASP_SITE)
        cb("wcam_pos", _WRIST_CAM_POS)
        cb("wcam_rot", _quat_to_mat(_WRIST_CAM_QUAT))
        cb("fcam_pos", _FRONT_CAM_POS)
        cb("fcam_rot", _FRONT_CAM_XMAT)
        if n_kp_slots > 0:
            for cam in ("front", "wrist"):
                h16, w16 = hw[cam][4], hw[cam][5]
                cb(f"{cam}_dpos", _sincos_2d(h16, w16, d))
                cb(f"{cam}_grid", _cell_grid(h16, w16))

        # channels_last conv weights at init -> training and eval-rebuild run the same kernels
        self.to(memory_format=torch.channels_last)

        n = sum(t.numel() for t in self.state_dict().values())
        assert n <= self.PARAM_CAP, f"state_dict numel {n / 1e6:.2f}M exceeds the A1 safety cap"

        # training/inference-only runtime state (plain attributes, never in the state_dict)
        self._ema = None
        self._ema_swapped = False
        self._step = 0
        self._tok_cache = {}
        self._graphs = {}
        self._graph_failed = False

    # ---- bf16 autocast ONLY while training (train.py + ModelPolicy read this attribute)
    @property
    def autocast_bf16(self):
        return bool(self.train_bf16 and self.training)

    # ------------------------------------------------------------------ kinematics / cameras
    def _fk_link6(self, q):
        R = torch.eye(3, device=q.device, dtype=q.dtype).expand(*q.shape[:-1], 3, 3)
        p = torch.zeros(*q.shape[:-1], 3, device=q.device, dtype=q.dtype)
        c, s = q.cos(), q.sin()
        z, o = torch.zeros_like(c), torch.ones_like(c)
        for i in range(6):
            p = p + (R @ self.kin_pos[i])
            R = R @ self.kin_rot[i]
            Rz = torch.stack([c[..., i], -s[..., i], z[..., i], s[..., i], c[..., i], z[..., i],
                              z[..., i], z[..., i], o[..., i]], -1).view(*q.shape[:-1], 3, 3)
            R = R @ Rz
        return R, p

    def _site(self, q):
        R, p = self._fk_link6(q)
        return p + R @ self.site_off

    @staticmethod
    def _project(pts, cam_R, cam_p):
        pc = (cam_R.transpose(-1, -2) @ (pts - cam_p).unsqueeze(-1)).squeeze(-1)   # MuJoCo cam looks -z
        depth = -pc[..., 2]
        f = 1.0 / math.tan(math.radians(_CAM_FOVY_DEG) / 2)
        u = f * pc[..., 0] / depth.clamp_min(1e-4) * (240.0 / 320.0)
        v = -f * pc[..., 1] / depth.clamp_min(1e-4)
        uv = torch.stack([u, v], -1)
        return uv, (depth > 0.02) & (uv.abs() <= 1.0).all(-1)

    @torch.no_grad()
    def _kp_targets(self, state_n, actions_n, is_pad):
        """Free labels from the GT chunk: grasp-site position at the first gripper close (pick) /
        open (place) crossing inside the chunk, projected into front (fixed) and wrist (FK of the
        current state) cameras."""
        a = actions_n.float() * self.action_std + self.action_mean
        st = state_n.float() * self.state_std + self.state_mean
        site = self._site(a[..., :6])
        g, valid = a[..., 6], ~is_pad
        B = g.shape[0]
        close = (g[:, :-1] >= 0.5) & (g[:, 1:] < 0.5) & valid[:, 1:]
        opn = (g[:, :-1] < 0.5) & (g[:, 1:] >= 0.5) & valid[:, 1:]
        R6, p6 = self._fk_link6(st[:, :6])
        cams = ((self.fcam_rot.expand(B, 3, 3), self.fcam_pos.expand(B, 3)),
                (R6 @ self.wcam_rot, p6 + R6 @ self.wcam_pos))
        ar = torch.arange(B, device=g.device)
        out = []
        for ev in (close, opn):
            has = ev.any(1)
            pt = site[ar, ev.float().argmax(1) + 1]
            out.append([(uv, ok & has) for uv, ok in (self._project(pt, R, p) for R, p in cams)])
        return out                         # [pick, place] x [front, wrist] x (uv, ok)

    # ------------------------------------------------------------------ inputs
    def _tokenize(self, instructions, device):
        rows = []
        for s in instructions:
            r = self._tok_cache.get(s)
            if r is None:
                ids, mask = tu.encode(s, self.word2idx, self.max_len)
                r = self._tok_cache[s] = ids[:max(1, sum(mask))]
            rows.append(r)
        L = max(len(r) for r in rows)
        ids = torch.tensor([r + [0] * (L - len(r)) for r in rows], dtype=torch.long, device=device)
        if all(len(r) == L for r in rows):
            return ids, None                # no padding -> no mask (batch-1 / CUDA-graph friendly)
        pad = torch.tensor([[False] * len(r) + [True] * (L - len(r)) for r in rows], device=device)
        return ids, pad

    def _augment(self, img, max_px, rot_deg=0.0):
        """Translation (+ optional small rotation) with border padding, then photometric changes. No zoom,
        no reflection, no hue rotation (red vs yellow, absolute image position = target position).
        The sim-to-real options (aug_gamma / aug_wb / aug_blur_p / aug_noise / aug_erase_p, rot_deg) model a
        real camera: exposure curve, white balance, defocus, sensor noise, partial occlusion, mount error.
        Returns the image and the shift t in normalised coords (object at u appears at u - t)."""
        B, _, H, W = img.shape
        dev = img.device
        t = torch.zeros(B, 2, device=dev)
        if max_px > 0 or rot_deg > 0:
            theta = torch.zeros(B, 2, 3, device=dev)
            theta[:, 0, 0] = 1.0
            theta[:, 1, 1] = 1.0
            if max_px > 0:
                sh = (torch.rand(B, 2, device=dev) * 2 - 1) * max_px
                t = torch.stack([sh[:, 0] * 2 / W, sh[:, 1] * 2 / H], -1)
                theta[:, :, 2] = t
            if rot_deg > 0:
                a = (torch.rand(B, device=dev) * 2 - 1) * math.radians(rot_deg)
                ca, sa = torch.cos(a), torch.sin(a)
                theta[:, 0, 0], theta[:, 0, 1] = ca, -sa * H / W     # pixel-space rotation in normalised coords
                theta[:, 1, 0], theta[:, 1, 1] = sa * W / H, ca
            grid = F.affine_grid(theta, img.shape, align_corners=False)
            img = F.grid_sample(img, grid, mode="bilinear", padding_mode="border", align_corners=False)
        if self.aug_wb > 0:                                   # per-channel gain (white balance)
            img = img * (1 + (torch.rand(B, 3, 1, 1, device=dev) * 2 - 1) * self.aug_wb)
        if self.aug_bright > 0 or self.aug_contrast > 0:
            b = 1 + (torch.rand(B, 1, 1, 1, device=dev) * 2 - 1) * self.aug_bright
            c = 1 + (torch.rand(B, 1, 1, 1, device=dev) * 2 - 1) * self.aug_contrast
            m = img.mean(dim=(1, 2, 3), keepdim=True)
            img = ((img - m) * c + m * b)
        img = img.clamp(0.0, 1.0)
        if self.aug_gamma > 0:                                # camera response curve, gamma in [1/(1+g), 1+g]
            lg = (torch.rand(B, 1, 1, 1, device=dev) * 2 - 1) * math.log1p(self.aug_gamma)
            img = img.clamp_min(1e-4) ** torch.exp(lg)
        if self.aug_blur_p > 0:                               # defocus / motion blur, sigma 0.5-2 px
            sig = 0.5 + 1.5 * float(torch.rand(()))
            k = torch.arange(-3, 4, device=dev, dtype=img.dtype)
            k = torch.exp(-0.5 * (k / sig) ** 2)
            k = k / k.sum()
            x = F.conv2d(F.pad(img, (3, 3, 0, 0), mode="replicate"), k.view(1, 1, 1, 7).expand(3, 1, 1, 7), groups=3)
            x = F.conv2d(F.pad(x, (0, 0, 3, 3), mode="replicate"), k.view(1, 1, 7, 1).expand(3, 1, 7, 1), groups=3)
            sel = (torch.rand(B, 1, 1, 1, device=dev) < self.aug_blur_p).to(img.dtype)
            img = sel * x + (1 - sel) * img
        if self.aug_noise > 0:                                # sensor noise, sigma ~ U(0, aug_noise)
            img = img + torch.randn_like(img) * torch.rand(B, 1, 1, 1, device=dev) * self.aug_noise
        if self.aug_erase_p > 0:                              # partial occlusion: one grey box, 15-35 % side
            ys = torch.arange(H, device=dev).view(1, H, 1)
            xs = torch.arange(W, device=dev).view(1, 1, W)
            h = (torch.rand(B, device=dev) * 0.2 + 0.15) * H
            w = (torch.rand(B, device=dev) * 0.2 + 0.15) * W
            y0 = torch.rand(B, device=dev) * (H - h)
            x0 = torch.rand(B, device=dev) * (W - w)
            box = ((ys >= y0.view(B, 1, 1)) & (ys < (y0 + h).view(B, 1, 1)) &
                   (xs >= x0.view(B, 1, 1)) & (xs < (x0 + w).view(B, 1, 1)))
            on = (torch.rand(B, device=dev) < self.aug_erase_p).view(B, 1, 1)
            m = (box & on).unsqueeze(1).to(img.dtype)
            fill = torch.rand(B, 1, 1, 1, device=dev)
            img = m * fill + (1 - m) * img
        return img.clamp(0.0, 1.0), t

    def _prep(self, img, scale):
        if scale != 1.0:
            img = F.interpolate(img, scale_factor=scale, mode="bilinear", align_corners=False,
                                antialias=True)
        img = (img - self.img_mean) / self.img_std
        return img.contiguous(memory_format=torch.channels_last)

    # ------------------------------------------------------------------ network
    def _forward(self, front, wrist, state, ids, pad):
        B = state.shape[0]
        lpad = None if pad is None else torch.cat(
            [torch.zeros(B, 1, dtype=torch.bool, device=ids.device), pad], 1)
        lang = self.lang(ids, lpad)                                    # (B, L+1, d), CLS first
        cond = lang[:, 0]
        f4, fd = self.front_cnn(self._prep(front, self.front_scale), cond)
        w4, wd = self.wrist_cnn(self._prep(wrist, self.wrist_scale), cond)
        f = self.front_proj(f4).flatten(2).transpose(1, 2) + self.front_pos + self.type_embed[0]
        w = self.wrist_proj(w4).flatten(2).transpose(1, 2) + self.wrist_pos + self.type_embed[1]
        s = (self.state_proj(state) + self.type_embed[2]).unsqueeze(1)
        toks = [f, w, s]
        extra = None
        if self.n_kp_slots > 0:
            dense = [fd.flatten(2).transpose(1, 2) + self.front_dpos.to(fd.dtype),
                     wd.flatten(2).transpose(1, 2) + self.wrist_dpos.to(wd.dtype)]
            kt, logits, coords = self.kp(lang, lpad, dense, [self.front_grid, self.wrist_grid])
            toks += kt
            extra = (logits, coords)
        toks.append(lang + self.type_embed[3])
        src = torch.cat(toks, 1)
        mpad = None
        if lpad is not None:
            n_fixed = src.shape[1] - lang.shape[1]
            mpad = torch.cat([torch.zeros(B, n_fixed, dtype=torch.bool, device=src.device), lpad], 1)
        mem = self.encoder(src, src_key_padding_mask=mpad)
        out = self.decoder(self.query.expand(B, -1, -1), mem, memory_key_padding_mask=mpad)
        return self.head(out), extra

    # ------------------------------------------------------------------ contract
    @staticmethod
    def _heatmap_ce(logits, grid, uv, ok, sigma=(0.1, 0.133)):
        sg = torch.tensor(sigma, device=uv.device)
        d2 = (((grid[None] - uv[:, None]) / sg) ** 2).sum(-1)
        ce = -(torch.softmax(-0.5 * d2, -1) * logits.log_softmax(-1)).sum(-1)
        return (ce * ok).sum() / ok.sum().clamp_min(1.0)       # no host sync on empty masks

    def compute_loss(self, batch):
        front, wrist, state = batch["front"], batch["wrist"], batch["state"]
        target, is_pad = batch["actions"], batch["is_pad"]
        clean_state = state
        shifts = (None, None)
        if self.training:
            with torch.autocast(state.device.type, enabled=False):
                front, tf = self._augment(front.float(), self.aug_shift_front, self.aug_rot_front)
                wrist, tw = self._augment(wrist.float(), self.aug_shift_wrist)
            shifts = (tf, tw)
            if self.state_noise > 0:
                state = state + self.state_noise * torch.randn_like(state)
            if self.state_bias > 0:                           # per-sample joint calibration offset, in rad
                off = (torch.rand_like(state) * 2 - 1) * self.state_bias / self.state_std
                off[..., 6:] = 0.0                            # joints only, not the gripper
                state = state + off
        ids, pad = self._tokenize(batch["instruction"], state.device)
        pred, extra = self._forward(front, wrist, state, ids, pad)
        pred = pred.float()
        valid = (~is_pad).unsqueeze(-1).float()
        denom = valid.sum().clamp_min(1.0)
        err = torch.abs(pred - target) * valid                          # (B,T,7)
        loss = (err * self.dim_w).sum() / denom
        mets = {"recon": err.sum() / denom,                             # == train.py action_mae
                "grip_l1": err[..., -1].sum() / denom,
                "ens_mae": (err.sum(-1) * self.ens_w).sum() / (valid[..., 0] * self.ens_w).sum().clamp_min(1e-6)}
        with torch.autocast(state.device.type, enabled=False):
            with torch.set_grad_enabled(torch.is_grad_enabled() and self.fk_weight > 0):
                a_p = pred * self.action_std + self.action_mean
                a_t = target.float() * self.action_std + self.action_mean
                fk = (self._site(a_p[..., :6]) - self._site(a_t[..., :6]).detach()).abs().sum(-1, keepdim=True)
                l_fk = (fk * 10.0 * valid).sum() / denom                # decimetres, summed over xyz
            mets["fk_cm"] = l_fk.detach() * 10.0
            if self.fk_weight > 0:
                loss = loss + self.fk_weight * l_fk
            if self.n_kp_slots > 0 and self.kp_weight > 0:
                logits, coords = extra
                labels = self._kp_targets(clean_state, target, is_pad)
                grids = (self.front_grid, self.wrist_grid)
                l_kp = 0.0
                for si in range(2):                                     # pick / place
                    for c in range(2):                                  # front / wrist
                        uv, ok = labels[si][c]
                        if shifts[c] is not None:
                            uv = uv - shifts[c]
                            ok = ok & (uv.abs() <= 1.0).all(-1)
                        okf = ok.float()
                        l_kp = l_kp + self._heatmap_ce(logits[c][:, si], grids[c], uv, okf)
                        l_kp = l_kp + ((coords[c][:, si] - uv).abs().sum(-1) * okf).sum() / okf.sum().clamp_min(1.0)
                loss = loss + self.kp_weight * l_kp
                mets["kp"] = l_kp.detach()
        keys = list(mets)
        vals = torch.stack([mets[k].detach().float() for k in keys]).tolist()   # one host sync
        return loss, dict(zip(keys, vals))

    @torch.no_grad()
    def predict(self, obs):
        dev = obs["state"].device
        with torch.autocast(dev.type, enabled=False):                   # batch-1 fp32 is fastest
            ids, pad = self._tokenize(obs["instruction"], dev)
            out = None
            if (dev.type == "cuda" and obs["state"].shape[0] == 1 and not self.training
                    and self._ema is None and not self._graph_failed
                    and os.environ.get("ACTPLUS_CUDA_GRAPH", "0") == "1"):
                try:
                    out = self._graphed(obs, ids)
                except Exception as e:                                  # never break evaluation
                    print(f"[act_plus] CUDA graph disabled, eager fallback: {e!r}")
                    self._graph_failed, self._graphs = True, {}
            if out is None:
                out, _ = self._forward(obs["front"].float(), obs["wrist"].float(),
                                       obs["state"].float(), ids, pad)
        return torch.nan_to_num(out.float(), nan=0.0, posinf=20.0, neginf=-20.0).clamp(-20.0, 20.0)

    def _graphed(self, obs, ids):
        """Batch-1 inference replayed from a CUDA graph (one per instruction length; ~4 graphs).
        Opt-in (env ACTPLUS_CUDA_GRAPH=1), eval-only (never during training: _ema is None),
        validated against eager once at capture. Weights are read in place at replay."""
        p0 = next(self.parameters())
        sig = (p0.device, p0.data_ptr())
        if getattr(self, "_graph_sig", None) != sig:
            self._graphs, self._graph_sig, self._graph_pool = {}, sig, None
        L = ids.shape[1]
        if L not in self._graphs:
            st = {"front": obs["front"].float().clone(), "wrist": obs["wrist"].float().clone(),
                  "state": obs["state"].float().clone(), "ids": ids.clone()}
            run = lambda: self._forward(st["front"], st["wrist"], st["state"], st["ids"], None)[0]  # noqa: E731
            ref = run()
            s = torch.cuda.Stream()
            s.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(s):
                for _ in range(3):
                    run()
            torch.cuda.current_stream().wait_stream(s)
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g, pool=self._graph_pool):
                st["out"] = run()
            self._graph_pool = g.pool()
            g.replay()
            diff = float((st["out"] - ref).abs().max())
            if not diff < 1e-3:
                raise RuntimeError(f"graph/eager mismatch {diff}")
            self._graphs[L] = (g, st)
        g, st = self._graphs[L]
        st["front"].copy_(obs["front"])
        st["wrist"].copy_(obs["wrist"])
        st["state"].copy_(obs["state"])
        st["ids"].copy_(ids)
        g.replay()
        return st["out"].clone()

    # ------------------------------------------------------------------ training-only hooks
    def configure_optimizer(self, lr):
        if self.pretrained:                       # ONLY here (eval re-runs __init__ offline)
            self.front_cnn.load_imagenet()
            self.wrist_cnn.load_imagenet()
            self.to(memory_format=torch.channels_last)
        if self.init_from:                        # fine-tuning; training only (eval never calls this)
            from safetensors.torch import load_file
            src = self.init_from if os.path.isabs(self.init_from) else \
                os.path.join(os.path.dirname(os.path.abspath(__file__)), self.init_from)
            dev = next(self.parameters()).device
            self.load_state_dict(load_file(os.path.join(src, "weights.safetensors"), device=str(dev)))
            print(f"[init_from] loaded parent weights from {src}", flush=True)
        trunk = {id(p) for p in self.front_cnn.trunk_parameters() + self.wrist_cnn.trunk_parameters()}
        groups = {"bb_decay": [], "bb_no": [], "decay": [], "no": []}
        for n, p in self.named_parameters():
            if not p.requires_grad:
                continue
            no_decay = (p.ndim < 2 or n.endswith(("_pos", ".pos", "query", "cls", "type_embed",
                                                  "cam_embed", "slots")) or "embed." in n)
            groups[("bb_" if id(p) in trunk else "") + ("no" if no_decay else "decay")].append(p)
        bl = lr * self.backbone_lr_mult
        pg = [{"params": groups["bb_decay"], "lr": bl, "weight_decay": self.weight_decay},
              {"params": groups["bb_no"], "lr": bl, "weight_decay": 0.0},
              {"params": groups["decay"], "lr": lr, "weight_decay": self.weight_decay},
              {"params": groups["no"], "lr": lr, "weight_decay": 0.0}]
        pg = [g for g in pg if g["params"]]
        for g in pg:
            g["base_lr"] = g["lr"]
        opt = torch.optim.AdamW(pg, lr=lr, betas=(0.9, 0.999))
        # EMA over parameters only: FrozenBN buffers are constants, so this is complete.
        self._ema_params = [p for p in self.parameters() if p.requires_grad]
        self._ema = [p.detach().clone() for p in self._ema_params] if self.ema_decay > 0 else None
        self._step = 0
        self._set_lr(opt)
        opt.register_step_post_hook(self._after_step)
        return opt

    def _lr_factor(self, step):
        if self.warmup_steps > 0 and step < self.warmup_steps:
            return (step + 1) / self.warmup_steps
        if self.total_steps and self.total_steps > self.warmup_steps:
            t = min(1.0, (step - self.warmup_steps) / (self.total_steps - self.warmup_steps))
            return self.min_lr_ratio + (1 - self.min_lr_ratio) * 0.5 * (1 + math.cos(math.pi * t))
        return 1.0                                 # default: constant after warmup (+ EMA)

    def _set_lr(self, opt):
        f = self._lr_factor(self._step)
        for g in opt.param_groups:
            g["lr"] = g["base_lr"] * f

    @torch.no_grad()
    def _after_step(self, opt, args, kwargs):
        self._step += 1
        if self._ema is not None:
            dcy = min(self.ema_decay, (1 + self._step) / (10 + self._step))
            torch._foreach_lerp_(self._ema, [p.detach() for p in self._ema_params], 1 - dcy)
        self._set_lr(opt)

    @torch.no_grad()
    def _swap_ema(self):
        for e, p in zip(self._ema, self._ema_params):
            tmp = p.detach().clone()
            p.copy_(e)
            e.copy_(tmp)
        self._ema_swapped = not self._ema_swapped

    def train(self, mode=True):
        """train.py: model.train(False) -> val predict + save_artifacts see EMA weights;
        model.train(True) swaps the raw weights back. Idempotent; no-op at eval (no EMA)."""
        super().train(mode)
        if getattr(self, "_ema", None) is not None:
            if (not mode) != self._ema_swapped:
                self._swap_ema()
        return self


def _register_variant(name, base, **overrides):
    """Register `name` as a subclass of `base` whose __init__ is base.__init__ with different
    DEFAULTS (train.py cannot pass model kwargs). The signature stays fully explicit, so
    resolve_kwargs / config.json / strict rebuild work exactly as for the base class (A9)."""
    f = base.__init__
    params = list(inspect.signature(f).parameters.values())[1:]
    unknown = set(overrides) - {p.name for p in params}
    assert not unknown, unknown
    defaults = tuple(overrides.get(p.name, p.default) for p in params)
    g = types.FunctionType(f.__code__, f.__globals__, f.__name__, defaults, f.__closure__)
    g.__kwdefaults__, g.__doc__ = f.__kwdefaults__, f.__doc__
    cls = type(f"{base.__name__}_{name}", (base,), {"__init__": g, "__module__": base.__module__})
    return register_model(name)(cls)


# Ablation variants (keep only the winner's defaults in the final submission's model.py).
_register_variant("act_plus_fk", ActPlus, fk_weight=1.0)
_register_variant("act_plus_kp", ActPlus, n_kp_slots=4, kp_weight=0.1)
_register_variant("act_plus_fkkp", ActPlus, fk_weight=1.0, n_kp_slots=4, kp_weight=0.1)
_register_variant("act_plus_half", ActPlus, front_scale=0.5, wrist_scale=0.5)
_register_variant("act_plus_d384", ActPlus, d_model=384)
_register_variant("act_plus_noaug", ActPlus, aug_shift_front=0, aug_shift_wrist=0,
                  aug_bright=0.0, aug_contrast=0.0, state_noise=0.0)
# Cosine LR decay to 5% over a fixed horizon. Constant LR became unstable after ~110-130k steps in S1/S3
# (train loss creeping up 0.28 -> 0.39 within an epoch). 161160 = 6 epochs of piper_data_mix5 (500/task,
# batch 32 -> 26860 steps/epoch); train with --epochs 6 so the horizon matches.
_register_variant("act_plus_cos", ActPlus, total_steps=161160, min_lr_ratio=0.05)
# 180k-step horizon for piper_data_mix6 (+hard +dagger, ~31.5k steps/epoch) / mix6nd (~29.7k), 6 epochs.
_register_variant("act_plus_cos180k", ActPlus, total_steps=180000, min_lr_ratio=0.05)
# piper_data_mix7 (mix6 + hard2 clips + dagger2, ~34.3k steps/epoch) x 6 epochs = ~206k steps.
_register_variant("act_plus_cos206k", ActPlus, total_steps=206000, min_lr_ratio=0.05)
_register_variant("act_plus_d384_cos206k", ActPlus, d_model=384, total_steps=206000, min_lr_ratio=0.05)
# piper_data_mix8 (mix7 + dagger3 from the S5 policy, ~34.75k steps/epoch) x 8 epochs = ~278k steps.
_register_variant("act_plus_cos278k", ActPlus, total_steps=278000, min_lr_ratio=0.05)
_register_variant("act_plus_d384_cos278k", ActPlus, d_model=384, total_steps=278000, min_lr_ratio=0.05)
# TILT-R (task-4 far-reach fix): piper_data_mix9 (~33.45k steps/epoch) and the exclusion-only ablation
# piper_data_mix9x (~30.04k steps/epoch), 8 epochs each.
_register_variant("act_plus_cos268k", ActPlus, total_steps=268000, min_lr_ratio=0.05)
_register_variant("act_plus_cos240k", ActPlus, total_steps=240000, min_lr_ratio=0.05)
# TILT-R for all far-reach picks (tasks 0-3,5,6,8,9; seed-4242 task-0 collision/retry failure): piper_data_mix10
# (~31.0k steps/epoch). Fine-tune of the S8 final model for 3 epochs (train.py --lr 5e-5 --epochs 3), and the
# from-scratch reference for 8 epochs.
_register_variant("act_plus_ft93k", ActPlus, init_from="checkpoint/s8_mix9_seed1", total_steps=93000,
                  min_lr_ratio=0.05)
_register_variant("act_plus_cos248k", ActPlus, total_steps=248000, min_lr_ratio=0.05)
# Conflict-free TILT-R v2: piper_data_mix11 (mix10 - low-start branch clips + post-grasp clips of the excluded
# episodes + new tilt demos/branch clips; ~47.75k steps/epoch). Fine-tune of S8 for 3 epochs (--lr 5e-5).
_register_variant("act_plus_ft143k", ActPlus, init_from="checkpoint/s8_mix9_seed1", total_steps=143000,
                  min_lr_ratio=0.05)
# Sim-to-real robustness fine-tune of S9 (piper_data_mix10, ~31k steps/epoch, 2 epochs, --lr 5e-5): wider
# exposure/contrast, gamma, white balance, blur, sensor noise, occlusion boxes, front-camera rotation, joint offsets.
_register_variant("act_plus_rob62k", ActPlus, init_from="checkpoint/s9_mix10_ft", total_steps=62000,
                  min_lr_ratio=0.05, aug_bright=0.4, aug_contrast=0.4, aug_gamma=0.5, aug_wb=0.15,
                  aug_noise=0.08, aug_blur_p=0.3, aug_erase_p=0.3, aug_rot_front=4.0, state_bias=0.03)
