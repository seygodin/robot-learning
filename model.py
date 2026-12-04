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

# ===========================================================================
# ACTPlus: ACT + optional
#   (1) spatial-aware visual encoder  (spatial=True)
#   (2) gripper-specific loss          (grip_loss=True)
# The baseline ACT class above is untouched. Variants are registered below as
# thin subclasses whose __init__ defaults select the features, because
# train.py cannot pass model kwargs from the command line.
# ===========================================================================
import math

from torchvision.ops.misc import FrozenBatchNorm2d

_IMG_HW = (240, 320)  # SPEC.md §2 camera resolution
_IMAGENET_MEAN = (0.485, 0.456, 0.406)
_IMAGENET_STD = (0.229, 0.224, 0.225)


def _sincos_2d(h, w, dim):
    """Fixed 2D sin-cos positional embedding, (h*w, dim)."""
    assert dim % 4 == 0, "d_model must be divisible by 4"
    ys, xs = torch.meshgrid(torch.arange(h, dtype=torch.float32),
                            torch.arange(w, dtype=torch.float32), indexing="ij")
    omega = 1.0 / (10000 ** (torch.arange(dim // 4, dtype=torch.float32) / (dim // 4)))
    x = xs.flatten()[:, None] * omega
    y = ys.flatten()[:, None] * omega
    return torch.cat([x.sin(), x.cos(), y.sin(), y.cos()], dim=1)


class SpatialSoftmax(nn.Module):
    """Feature map -> K keypoints: the softmax-weighted expected (x, y) image
    coordinate in [-1, 1] of each of K learned 1x1-conv attention maps."""

    def __init__(self, in_ch, num_kp):
        super().__init__()
        self.kp_conv = nn.Conv2d(in_ch, num_kp, kernel_size=1)
        self.log_temp = nn.Parameter(torch.zeros(()))

    def forward(self, f):
        x = self.kp_conv(f).float()                               # (B,K,H,W)
        B, K, H, W = x.shape
        attn = (x.flatten(2) / self.log_temp.exp()).softmax(-1)  # (B,K,H*W)
        gy, gx = torch.meshgrid(torch.linspace(-1, 1, H, device=f.device),
                                torch.linspace(-1, 1, W, device=f.device), indexing="ij")
        grid = torch.stack([gx.flatten(), gy.flatten()], dim=-1)  # (H*W,2) as (x,y)
        return attn @ grid                                        # (B,K,2)


class SpatialVisionTokenizer(nn.Module):
    """Spatial-aware image encoder.
    - ResNet18 with FrozenBatchNorm (ImageNet BN stats kept fixed; batch 32 is too
      small to re-estimate them reliably, and train/eval behave identically).
    - Keeps the full layer4 grid (8x10 at 240x320) instead of pooling to 4x5.
    - Grid tokens get learned + fixed 2D sin-cos positional embeddings.
    - Adds K spatial-softmax keypoint tokens (explicit x, y coordinates).
    ImageNet weights are NOT loaded here (see load_pretrained) so that rebuilding the
    model at evaluation time never touches a .pth file (Agent.md rule 5)."""

    def __init__(self, d_model, img_hw, num_kp=32, cnn_dim=512, frozen_bn=True):
        super().__init__()
        # frozen_bn=True: keep (ImageNet) BN stats fixed - for the pretrained backbone.
        # frozen_bn=False: ordinary trainable BatchNorm - for training from scratch, where
        # a frozen BN would be an identity (mean 0, var 1) and remove normalization.
        norm_layer = FrozenBatchNorm2d if frozen_bn else nn.BatchNorm2d
        net = torchvision.models.resnet18(weights=None, norm_layer=norm_layer)
        net.avgpool, net.fc = nn.Identity(), nn.Identity()
        self.net = net
        self.register_buffer("img_mean", torch.tensor(_IMAGENET_MEAN).view(1, 3, 1, 1), persistent=False)
        self.register_buffer("img_std", torch.tensor(_IMAGENET_STD).view(1, 3, 1, 1), persistent=False)
        was_training = net.training
        net.eval()  # probe the grid size without touching BN running stats
        with torch.no_grad():
            gh, gw = self._features(torch.zeros(1, 3, *img_hw)).shape[-2:]
        net.train(was_training)
        self.grid_hw = (gh, gw)
        self.proj = nn.Linear(cnn_dim, d_model)
        self.pos_embed = nn.Parameter(torch.randn(gh * gw, d_model) * 0.02)
        self.register_buffer("pos_fixed", _sincos_2d(gh, gw, d_model), persistent=False)
        self.keypoints = SpatialSoftmax(cnn_dim, num_kp)
        self.kp_proj = nn.Linear(2, d_model)
        self.kp_embed = nn.Parameter(torch.randn(num_kp, d_model) * 0.02)

    def _features(self, x):
        n = self.net
        x = n.maxpool(n.relu(n.bn1(n.conv1(x))))
        return n.layer4(n.layer3(n.layer2(n.layer1(x))))

    def load_pretrained(self):
        """torchvision ResNet18_Weights.IMAGENET1K_V1 (training-time init only)."""
        sd = torchvision.models.ResNet18_Weights.IMAGENET1K_V1.get_state_dict(progress=False)
        sd = {k: v for k, v in sd.items() if not k.startswith("fc.")}
        missing, unexpected = self.net.load_state_dict(sd, strict=False)
        if missing or unexpected:
            raise RuntimeError(f"pretrained load mismatch: missing={missing} unexpected={unexpected}")

    def forward(self, img):
        f = self._features((img - self.img_mean) / self.img_std)       # (B,512,gh,gw)
        grid = self.proj(f.flatten(2).transpose(1, 2)) + self.pos_embed + self.pos_fixed
        kp = self.kp_proj(self.keypoints(f).to(grid.dtype)) + self.kp_embed
        return torch.cat([grid, kp], dim=1)                            # (B, gh*gw+K, d)


def _init_kwargs(local_vars):
    return {k: v for k, v in local_vars.items() if k not in ("self", "__class__")}


class ACTPlus(BaseModel):
    """ACT with optional spatial-aware encoder and gripper-specific loss.

    grip_loss=True: joints 1-6 keep the L1 loss; the gripper gets its own head trained
    with BCE against a [0,1] soft target. The model only sees normalized actions, so the
    normalized values corresponding to raw gripper 0 (closed) and 1 (open) are tracked
    as persistent buffers (grip_lo/grip_hi, saved in weights.safetensors) and predict()
    maps sigmoid(logit) back to that normalized range. Steps within +-grip_trans_k of an
    open/close switch inside the target chunk get (1 + grip_trans_weight) weight, to
    counter the "copy the current gripper state" shortcut."""

    val_metric = "action_mae"

    def __init__(self, chunk_size=DEFAULT_CHUNK_SIZE, d_model=128, latent_dim=32, nhead=4,
                 enc_layers=4, dec_layers=2, kl_weight=10.0, img_scale=0.5,
                 spatial=False, pretrained=False, num_kp=32, backbone_lr_scale=1.0,
                 grip_loss=False, grip_weight=1.0, grip_trans_weight=4.0, grip_trans_k=3,
                 frozen_bn=True):
        super().__init__(chunk_size)
        self.kl_weight = kl_weight
        self.img_scale = img_scale
        self.spatial = spatial
        self.backbone_lr_scale = backbone_lr_scale
        self.grip_loss = grip_loss
        self.grip_weight = grip_weight
        self.grip_trans_weight = grip_trans_weight
        self.grip_trans_k = grip_trans_k
        self.word2idx = tu.build_vocab(TASKS)
        self.max_len = tu.MAX_LEN
        self.latent_dim = latent_dim

        if spatial and pretrained and not frozen_bn:
            raise ValueError("pretrained=True expects frozen_bn=True (ImageNet BN stats)")
        if spatial:
            hw = tuple(int(math.floor(s * img_scale)) for s in _IMG_HW)
            self.front_tok = SpatialVisionTokenizer(d_model, hw, num_kp, frozen_bn=frozen_bn)
            self.wrist_tok = SpatialVisionTokenizer(d_model, hw, num_kp, frozen_bn=frozen_bn)
        else:
            self.front_tok = VisionTokenizer(d_model)
            self.wrist_tok = VisionTokenizer(d_model)
        # Plain Python flag (not saved): weights are fetched lazily on the first training
        # step, so evaluation (which only calls predict) never loads a .pth file.
        self._needs_pretrained = bool(spatial and pretrained)

        self.state_proj = nn.Linear(STATE_DIM, d_model)
        self.latent_proj = nn.Linear(latent_dim, d_model)
        self.instr_encoder = InstructionEncoder(len(self.word2idx), d_model)
        self.cvae_encoder = CVAEEncoder(d_model, STATE_DIM, ACTION_DIM, latent_dim, chunk_size, nhead)
        enc_layer = nn.TransformerEncoderLayer(d_model, nhead, dim_feedforward=4 * d_model,
                                               batch_first=True)
        self.transformer_encoder = nn.TransformerEncoder(enc_layer, num_layers=enc_layers)
        self.query_embed = nn.Parameter(torch.randn(chunk_size, d_model) * 0.02)
        dec_layer = nn.TransformerDecoderLayer(d_model, nhead, dim_feedforward=4 * d_model,
                                               batch_first=True)
        self.transformer_decoder = nn.TransformerDecoder(dec_layer, num_layers=dec_layers)

        if grip_loss:
            self.action_head = nn.Linear(d_model, ACTION_DIM - 1)   # joints 1-6
            self.grip_head = nn.Linear(d_model, 1)                  # gripper logit
            self.register_buffer("grip_lo", torch.tensor(float("inf")))
            self.register_buffer("grip_hi", torch.tensor(float("-inf")))
        else:
            self.action_head = nn.Linear(d_model, ACTION_DIM)

    # --- shared pieces -----------------------------------------------------
    _tokenize = ACT._tokenize
    _resize = ACT._resize

    def _decode(self, front, wrist, state, instructions, action_chunk=None, is_pad=None):
        if self.img_scale != 1.0:
            front, wrist = self._resize(front), self._resize(wrist)
        B = state.shape[0]
        if action_chunk is not None:
            mu, logvar = self.cvae_encoder(state, action_chunk, is_pad)
            z = mu + torch.exp(0.5 * logvar) * torch.randn_like(mu)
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
        return self.transformer_decoder(queries, memory), mu, logvar

    def configure_optimizer(self, lr):
        if not self.spatial or self.backbone_lr_scale == 1.0:
            return super().configure_optimizer(lr)
        backbone = [p for m in (self.front_tok.net, self.wrist_tok.net)
                    for p in m.parameters() if p.requires_grad]
        ids = {id(p) for p in backbone}
        rest = [p for p in self.parameters() if p.requires_grad and id(p) not in ids]
        return torch.optim.AdamW([{"params": rest, "lr": lr},
                                  {"params": backbone, "lr": lr * self.backbone_lr_scale}],
                                 lr=lr, weight_decay=1e-4)

    def _maybe_load_pretrained(self):
        if self._needs_pretrained and self.training:
            # In-place copy into existing tensors, so the optimizer's param refs stay valid
            # (this runs before the first optimizer.step()).
            self.front_tok.load_pretrained()
            self.wrist_tok.load_pretrained()
            self._needs_pretrained = False

    def _grip_to_norm(self, logit):
        return self.grip_lo + torch.sigmoid(logit.float()) * (self.grip_hi - self.grip_lo)

    # --- BaseModel API -----------------------------------------------------
    def compute_loss(self, batch):
        self._maybe_load_pretrained()
        target = batch["actions"]
        valid = (~batch["is_pad"]).float()                      # (B,T)
        dec, mu, logvar = self._decode(batch["front"], batch["wrist"], batch["state"],
                                       batch["instruction"], action_chunk=target,
                                       is_pad=batch["is_pad"])
        kl = (-0.5 * (1 + logvar - mu.pow(2) - logvar.exp())).sum(-1).mean()
        n_valid = valid.sum().clamp_min(1.0)

        if not self.grip_loss:
            pred = self.action_head(dec)
            recon = (torch.abs(pred - target) * valid.unsqueeze(-1)).sum() / n_valid
            return recon + self.kl_weight * kl, {"recon": recon.item(), "kl": kl.item()}

        joints = self.action_head(dec)
        recon = (torch.abs(joints - target[..., :6]) * valid.unsqueeze(-1)).sum() / n_valid

        g = target[..., 6].float()
        if self.training:
            with torch.no_grad():
                gv = g[valid.bool()]
                if gv.numel():
                    self.grip_lo.copy_(torch.minimum(self.grip_lo, gv.min()))
                    self.grip_hi.copy_(torch.maximum(self.grip_hi, gv.max()))
        g01 = ((g - self.grip_lo) / (self.grip_hi - self.grip_lo).clamp_min(1e-6)).clamp(0.0, 1.0)

        with torch.no_grad():
            gb = (g01 > 0.5).float()
            change = torch.zeros_like(gb)
            change[:, 1:] = (gb[:, 1:] != gb[:, :-1]).float()
            k = self.grip_trans_k
            near = F.max_pool1d(change.unsqueeze(1), 2 * k + 1, stride=1, padding=k).squeeze(1)
            w = (1.0 + self.grip_trans_weight * near) * valid

        logit = self.grip_head(dec).squeeze(-1).float()
        bce = F.binary_cross_entropy_with_logits(logit, g01, reduction="none")
        grip = (bce * w).sum() / n_valid
        loss = recon + self.grip_weight * grip + self.kl_weight * kl
        return loss, {"recon": recon.item(), "grip_bce": grip.item(), "kl": kl.item()}

    @torch.no_grad()
    def predict(self, obs):
        dec, _, _ = self._decode(obs["front"], obs["wrist"], obs["state"], obs["instruction"])
        if not self.grip_loss:
            return self.action_head(dec)
        joints = self.action_head(dec).float()
        grip = self._grip_to_norm(self.grip_head(dec).squeeze(-1)).unsqueeze(-1)
        return torch.cat([joints, grip], dim=-1)


@register_model("act_spatial")   # E2: spatial-aware encoder only
class ACTSpatial(ACTPlus):
    def __init__(self, chunk_size=DEFAULT_CHUNK_SIZE, d_model=128, latent_dim=32, nhead=4,
                 enc_layers=4, dec_layers=2, kl_weight=10.0, img_scale=1.0,
                 spatial=True, pretrained=True, num_kp=32, backbone_lr_scale=0.1,
                 grip_loss=False, grip_weight=1.0, grip_trans_weight=4.0, grip_trans_k=3):
        super().__init__(**_init_kwargs(locals()))


@register_model("act_grip")      # E3: gripper-specific loss only
class ACTGrip(ACTPlus):
    def __init__(self, chunk_size=DEFAULT_CHUNK_SIZE, d_model=128, latent_dim=32, nhead=4,
                 enc_layers=4, dec_layers=2, kl_weight=10.0, img_scale=0.5,
                 spatial=False, pretrained=False, num_kp=32, backbone_lr_scale=1.0,
                 grip_loss=True, grip_weight=1.0, grip_trans_weight=4.0, grip_trans_k=3):
        super().__init__(**_init_kwargs(locals()))


@register_model("act_sg")        # E4: spatial-aware encoder + gripper-specific loss
class ACTSpatialGrip(ACTPlus):
    def __init__(self, chunk_size=DEFAULT_CHUNK_SIZE, d_model=128, latent_dim=32, nhead=4,
                 enc_layers=4, dec_layers=2, kl_weight=10.0, img_scale=1.0,
                 spatial=True, pretrained=True, num_kp=32, backbone_lr_scale=0.1,
                 grip_loss=True, grip_weight=1.0, grip_trans_weight=4.0, grip_trans_k=3):
        super().__init__(**_init_kwargs(locals()))


@register_model("act_sg_scratch")  # E5: E4 with the ResNet18 trained from scratch (no pretrained weights)
class ACTSpatialGripScratch(ACTPlus):
    """Same as act_sg except the backbone: random init (no ImageNet weights), ordinary
    trainable BatchNorm (frozen BN would be an identity without pretrained stats), and
    backbone lr x1.0 (the x0.1 only protected pretrained features)."""

    def __init__(self, chunk_size=DEFAULT_CHUNK_SIZE, d_model=128, latent_dim=32, nhead=4,
                 enc_layers=4, dec_layers=2, kl_weight=10.0, img_scale=1.0,
                 spatial=True, pretrained=False, num_kp=32, backbone_lr_scale=1.0,
                 grip_loss=True, grip_weight=1.0, grip_trans_weight=4.0, grip_trans_k=3,
                 frozen_bn=False):
        super().__init__(**_init_kwargs(locals()))


@register_model("act_spatial_scratch")  # E6: E2 with the ResNet18 trained from scratch
class ACTSpatialScratch(ACTPlus):
    """Same as act_spatial except the backbone: random init (no ImageNet weights),
    trainable BatchNorm, backbone lr x1.0."""

    def __init__(self, chunk_size=DEFAULT_CHUNK_SIZE, d_model=128, latent_dim=32, nhead=4,
                 enc_layers=4, dec_layers=2, kl_weight=10.0, img_scale=1.0,
                 spatial=True, pretrained=False, num_kp=32, backbone_lr_scale=1.0,
                 grip_loss=False, grip_weight=1.0, grip_trans_weight=4.0, grip_trans_k=3,
                 frozen_bn=False):
        super().__init__(**_init_kwargs(locals()))


@register_model("act_spatial_l")  # E7: act_spatial with a larger transformer (~44M params)
class ACTSpatialLarge(ACTPlus):
    """Same as act_spatial (pretrained ResNet18, spatial tokens, L1 gripper) but the
    transformer is scaled up: d_model 128->384, nhead 4->8, decoder 2->4 layers.
    The CVAE encoder and token projections scale with d_model."""

    def __init__(self, chunk_size=DEFAULT_CHUNK_SIZE, d_model=384, latent_dim=32, nhead=8,
                 enc_layers=4, dec_layers=4, kl_weight=10.0, img_scale=1.0,
                 spatial=True, pretrained=True, num_kp=32, backbone_lr_scale=0.1,
                 grip_loss=False, grip_weight=1.0, grip_trans_weight=4.0, grip_trans_k=3):
        super().__init__(**_init_kwargs(locals()))
