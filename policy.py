"""
The common way the evaluation harness (evaluate_multitask.py) calls a model = the
Policy interface. Usually you only need to register a model in model.py: ModelPolicy
loads the checkpoint and wraps it in this interface automatically (the default is
--policy policy:ModelPolicy), so there is no need to touch this file.

Exception: only if the model does not "predict an action chunk at once" (e.g., an RNN
that infers every step) or needs special inference logic, subclass Policy directly,
implement reset()/act(), and specify it with --policy module:ClassName. See SPEC.md
for the input/output spec.
"""
import abc
import importlib

import numpy as np
import torch

import artifacts


class Policy(abc.ABC):
    """The minimal interface every policy (model) must implement."""

    def reset(self):
        """Called once at the start of an episode. Initialize any internal state here
        (RNN hidden state, frame stack, etc.). By default does nothing."""
        pass

    @abc.abstractmethod
    def act(self, obs: dict) -> np.ndarray:
        """
        obs = {
            "front": (H, W, 3) uint8 RGB,
            "wrist": (H, W, 3) uint8 RGB,
            "state": (7,) float32,   # current joint1~6 angles (rad) + gripper (0~1)
        }
        Returns: (7,) float32 — target joint1~6 angles (rad) + gripper command (0~1)
                 (out-of-range values are clipped to the actuator ctrlrange by evaluate_multitask.py)
        """
        raise NotImplementedError


class RandomPolicy(Policy):
    """A dummy policy, with no model, just for checking that evaluate_multitask.py runs.
    Emits arbitrary random target angles within the joint limits at every step."""

    def __init__(self, model, seed=0):
        self.rng = np.random.default_rng(seed)
        self.arm_range = np.array(
            [model.actuator_ctrlrange[i] for i in range(6)]
        )
        self.grip_range = model.actuator_ctrlrange[6]

    def act(self, obs: dict) -> np.ndarray:
        arm = self.rng.uniform(self.arm_range[:, 0], self.arm_range[:, 1])
        grip = self.rng.uniform(0.0, 1.0)
        return np.concatenate([arm, [grip]]).astype(np.float32)


def load_policy(spec: str, **kwargs) -> Policy:

    module_path, _, class_name = spec.partition(":")
    if not class_name:
        raise ValueError(f'"{spec}" must be in "module:ClassName" format')
    module = importlib.import_module(module_path)
    cls = getattr(module, class_name)
    if not issubclass(cls, Policy):
        raise TypeError(f"{spec} does not subclass Policy")
    return cls(**kwargs)


class ModelPolicy(Policy):
    """Rebuilds the model.py model from the checkpoint saved by train.py and wraps it
    in the Policy interface.

    The chunk_size steps of actions the model emits at once are stitched together with
    temporal ensembling (an exponentially weighted average of the "current step"
    predictions from past chunks - more recent predictions get larger weights, with
    ensemble_tau controlling how much). With chunk_size=1, each step's prediction is
    emitted as-is.

    obs contains only the instruction string, not task_id - the model must read the
    sentence itself to tell the tasks apart."""

    def __init__(self, ckpt_dir, device=None, ensemble_tau=0.1):
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.net, norm_stats, config = artifacts.load_artifacts(ckpt_dir, self.device)
        self.chunk_size = config["chunk_size"]
        # Slow models predict a chunk only once every N steps (default 1 = every step, same as ACT)
        self.replan_every = getattr(self.net, "replan_every", 1)
        if not isinstance(self.replan_every, int):
            raise TypeError(f"replan_every must be an integer: {self.replan_every!r}")
        if not 1 <= self.replan_every <= self.chunk_size:
            raise ValueError(
                f"replan_every ({self.replan_every}) must be between 1 and chunk_size "
                f"({self.chunk_size}) - a larger value would leave steps where no new "
                "prediction is made after all past chunks have run out, leaving "
                "candidates empty in act() and crashing")

        self.state_mean = torch.tensor(norm_stats["state_mean"], device=self.device, dtype=torch.float32)
        self.state_std = torch.tensor(norm_stats["state_std"], device=self.device, dtype=torch.float32)
        self.action_mean = norm_stats["action_mean"]  # numpy; final de-normalization happens on CPU
        self.action_std = norm_stats["action_std"]

        self.ensemble_tau = ensemble_tau  # larger = forgets past predictions faster
        self.reset()

    def reset(self):
        self.t = 0
        self.history = []  # [(predict_t, chunk (chunk_size,7) numpy)]

    @torch.no_grad()
    def act(self, obs: dict) -> np.ndarray:
        def img(x):
            return (torch.from_numpy(x).unsqueeze(0).to(self.device)
                    .permute(0, 3, 1, 2).float() / 255.0)

        state = torch.from_numpy(obs["state"]).unsqueeze(0).to(self.device).float()
        batch = {
            "front": img(obs["front"]),
            "wrist": img(obs["wrist"]),
            "state": (state - self.state_mean) / self.state_std,
            "instruction": [obs["instruction"]],
        }
        if self.t % self.replan_every == 0:
            with torch.autocast(self.device, dtype=torch.bfloat16,
                                enabled=self.net.autocast_bf16 and self.device == "cuda"):
                pred_n = self.net.predict(batch)
            if pred_n.shape != (1, self.chunk_size, 7):
                raise ValueError(
                    f"model.predict() must return (1, {self.chunk_size}, 7) but "
                    f"returned {tuple(pred_n.shape)}")
            chunk = pred_n.squeeze(0).float().cpu().numpy() * self.action_std + self.action_mean  # (chunk_size,7)
            if not np.all(np.isfinite(chunk)):
                raise ValueError(f"model.predict() returned NaN/Inf: {chunk}")
            self.history.append((self.t, chunk))
        # Drop past predictions that no longer cover the current/future steps
        self.history = [(pt, c) for pt, c in self.history if pt + self.chunk_size > self.t]

        candidates, weights = [], []
        for predict_t, c in self.history:
            offset = self.t - predict_t
            if 0 <= offset < self.chunk_size:
                candidates.append(c[offset])
                weights.append(np.exp(-self.ensemble_tau * offset))

        weights = np.array(weights)
        weights /= weights.sum()
        action = np.sum(np.stack(candidates) * weights[:, None], axis=0)

        self.t += 1
        return action.astype(np.float32)