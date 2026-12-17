"""Pure PyTorch PPO (Decoupled Actor-Critic + GAE + Clipped Surrogate) agent for Super Mario."""

from dataclasses import asdict, dataclass
import math
import os
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Dict, Optional, Tuple

import numpy as np
import torch
from torch import nn
from torch.distributions import Categorical


@dataclass
class PPOConfig:
    """Hyperparameters for MarioPPOAgent."""

    grid_shape: Tuple[int, int, int] = (4, 13, 16)
    phys_dim: int = 16
    num_actions: int = 6
    gamma: float = 0.99
    gae_lambda: float = 0.95
    clip_eps: float = 0.2
    actor_lr: float = 3e-4
    critic_lr: float = 5e-4
    rollout_steps: int = 2048
    ppo_epochs: int = 4
    mini_batch_size: int = 256
    ent_coef_start: float = 0.025
    ent_coef_end: float = 0.002
    max_grad_norm: float = 0.5


def _ortho_init(layer: nn.Module, gain: float = math.sqrt(2.0)) -> nn.Module:
    nn.init.orthogonal_(layer.weight, gain=gain)
    nn.init.constant_(layer.bias, 0.0)
    return layer


class _Backbone(nn.Module):
    """Independent spatial CNN + 16-dim tactical radar MLP encoder."""

    def __init__(self, grid_shape: Tuple[int, int, int], phys_dim: int):
        super().__init__()
        channels, rows, cols = grid_shape
        self.conv = nn.Sequential(
            _ortho_init(nn.Conv2d(channels, 32, kernel_size=3, stride=2, padding=1)),
            nn.ReLU(inplace=True),
            _ortho_init(nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1)),
            nn.ReLU(inplace=True),
            nn.Flatten(),
        )
        conv_out_dim = 64 * ((rows + 3) // 4) * ((cols + 3) // 4)
        self.fc = nn.Sequential(
            _ortho_init(nn.Linear(conv_out_dim + phys_dim, 256)),
            nn.Tanh(),
            _ortho_init(nn.Linear(256, 128)),
            nn.Tanh(),
        )

    def forward(self, grid: torch.Tensor, phys: torch.Tensor) -> torch.Tensor:
        return self.fc(torch.cat((self.conv(grid), phys), dim=1))


class MarioActorCritic(nn.Module):
    """Decoupled Actor and Critic networks preventing value-loss gradient interference."""

    def __init__(
        self,
        grid_shape: Tuple[int, int, int] = (4, 13, 16),
        phys_dim: int = 16,
        num_actions: int = 6,
    ):
        super().__init__()
        self.actor_backbone = _Backbone(grid_shape, phys_dim)
        self.critic_backbone = _Backbone(grid_shape, phys_dim)
        self.actor = _ortho_init(nn.Linear(128, num_actions), gain=0.01)
        self.critic = _ortho_init(nn.Linear(128, 1), gain=1.0)

    def forward(self, grid: torch.Tensor, phys: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        logits = self.actor(self.actor_backbone(grid, phys))
        value = self.critic(self.critic_backbone(grid, phys)).squeeze(-1)
        return logits, value

    def actor_parameters(self):
        return list(self.actor_backbone.parameters()) + list(self.actor.parameters())

    def critic_parameters(self):
        return list(self.critic_backbone.parameters()) + list(self.critic.parameters())


class RolloutBuffer:
    """Fixed-horizon on-policy rollout storage with vectorized GAE computation."""

    def __init__(self, capacity: int, grid_shape: Tuple[int, int, int], phys_dim: int):
        self.capacity = int(capacity)
        self.grids = np.zeros((self.capacity, *grid_shape), dtype=np.float32)
        self.phys = np.zeros((self.capacity, phys_dim), dtype=np.float32)
        self.actions = np.zeros(self.capacity, dtype=np.int64)
        self.log_probs = np.zeros(self.capacity, dtype=np.float32)
        self.rewards = np.zeros(self.capacity, dtype=np.float32)
        self.dones = np.zeros(self.capacity, dtype=np.float32)
        self.values = np.zeros(self.capacity, dtype=np.float32)
        self.size = 0

    def add(
        self,
        grid: np.ndarray,
        phys: np.ndarray,
        action: int,
        log_prob: float,
        reward: float,
        done: bool,
        value: float,
    ) -> None:
        idx = self.size
        self.grids[idx] = grid
        self.phys[idx] = phys
        self.actions[idx] = action
        self.log_probs[idx] = log_prob
        self.rewards[idx] = reward
        self.dones[idx] = 1.0 if done else 0.0
        self.values[idx] = value
        self.size += 1

    def is_full(self) -> bool:
        return self.size >= self.capacity

    def clear(self) -> None:
        self.size = 0

    def compute_gae(
        self, last_value: float, last_done: bool, gamma: float, gae_lambda: float
    ) -> Tuple[np.ndarray, np.ndarray]:
        n = self.size
        advantages = np.zeros(n, dtype=np.float32)
        gae = 0.0
        for t in reversed(range(n)):
            if t == n - 1:
                next_non_terminal = 0.0 if last_done else 1.0
                next_value = last_value
            else:
                next_non_terminal = 1.0 - self.dones[t]
                next_value = self.values[t + 1]
            delta = self.rewards[t] + gamma * next_value * next_non_terminal - self.values[t]
            gae = delta + gamma * gae_lambda * next_non_terminal * gae
            advantages[t] = gae
        returns = advantages + self.values[:n]
        return advantages, returns


class MarioPPOAgent:
    """Decoupled Actor-Critic PPO agent with entropy/LR annealing."""

    def __init__(self, config: Optional[PPOConfig] = None, device: str = "auto"):
        self.config = config or PPOConfig()
        if device == "auto":
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        else:
            self.device = torch.device(device)

        self.net = MarioActorCritic(
            self.config.grid_shape, self.config.phys_dim, self.config.num_actions
        ).to(self.device)
        self.actor_optimizer = torch.optim.Adam(
            self.net.actor_parameters(), lr=self.config.actor_lr, eps=1e-5
        )
        self.critic_optimizer = torch.optim.Adam(
            self.net.critic_parameters(), lr=self.config.critic_lr, eps=1e-5
        )
        self.value_loss_fn = nn.SmoothL1Loss()
        self.buffer = RolloutBuffer(
            self.config.rollout_steps, self.config.grid_shape, self.config.phys_dim
        )
        self.total_steps = 0
        self.update_steps = 0
        self.ent_coef = self.config.ent_coef_start
        self.checkpoint_extra: Dict = {}

    def set_progress(self, frac: float) -> None:
        """Linearly anneal entropy bonus and learning rates with training progress in [0, 1]."""
        frac = min(1.0, max(0.0, float(frac)))
        cfg = self.config
        self.ent_coef = cfg.ent_coef_start + frac * (cfg.ent_coef_end - cfg.ent_coef_start)
        lr_scale = 1.0 - 0.8 * frac
        for group in self.actor_optimizer.param_groups:
            group["lr"] = cfg.actor_lr * lr_scale
        for group in self.critic_optimizer.param_groups:
            group["lr"] = cfg.critic_lr * lr_scale

    @torch.no_grad()
    def act_with_value(
        self, grid: np.ndarray, phys: np.ndarray, eval_mode: bool = False
    ) -> Tuple[int, np.ndarray, float, float]:
        """Return (action, action_probs, log_prob, state_value)."""
        grid_t = torch.as_tensor(grid, dtype=torch.float32, device=self.device).unsqueeze(0)
        phys_t = torch.as_tensor(phys, dtype=torch.float32, device=self.device).unsqueeze(0)
        logits, value = self.net(grid_t, phys_t)
        dist = Categorical(logits=logits[0])
        probs = dist.probs.detach().cpu().numpy()
        if eval_mode:
            action_t = torch.argmax(logits[0])
        else:
            action_t = dist.sample()
            self.total_steps += 1
        log_prob = float(dist.log_prob(action_t).item())
        return int(action_t.item()), probs, log_prob, float(value[0].item())

    def select_action(
        self, grid: np.ndarray, phys: np.ndarray, eval_mode: bool = False
    ) -> Tuple[int, np.ndarray]:
        """Drop-in compatible with MarioDDQNAgent.select_action -> (action, probs)."""
        action, probs, _, _ = self.act_with_value(grid, phys, eval_mode=eval_mode)
        return action, probs

    def store(
        self,
        grid: np.ndarray,
        phys: np.ndarray,
        action: int,
        log_prob: float,
        reward: float,
        done: bool,
        value: float,
    ) -> None:
        self.buffer.add(grid, phys, action, log_prob, reward, done, value)

    def update(self, last_grid: np.ndarray, last_phys: np.ndarray, last_done: bool) -> Tuple[float, float]:
        """Run separate Actor PPO-Clip and Critic Huber-Loss updates."""
        n = self.buffer.size
        if n == 0:
            return 0.0, 0.0

        with torch.no_grad():
            g_t = torch.as_tensor(last_grid, dtype=torch.float32, device=self.device).unsqueeze(0)
            p_t = torch.as_tensor(last_phys, dtype=torch.float32, device=self.device).unsqueeze(0)
            _, last_val_t = self.net(g_t, p_t)
            last_value = float(last_val_t[0].item())

        cfg = self.config
        advantages, returns = self.buffer.compute_gae(last_value, last_done, cfg.gamma, cfg.gae_lambda)
        advantages = (advantages - float(advantages.mean())) / (float(advantages.std()) + 1e-8)

        grids_t = torch.as_tensor(self.buffer.grids[:n], device=self.device)
        phys_t = torch.as_tensor(self.buffer.phys[:n], device=self.device)
        actions_t = torch.as_tensor(self.buffer.actions[:n], device=self.device)
        old_log_probs_t = torch.as_tensor(self.buffer.log_probs[:n], device=self.device)
        advantages_t = torch.as_tensor(advantages, device=self.device)
        returns_t = torch.as_tensor(returns, device=self.device)

        batch_size = min(cfg.mini_batch_size, n)
        losses = []
        mean_val = float(self.buffer.values[:n].mean())

        for _ in range(cfg.ppo_epochs):
            perm = torch.randperm(n, device=self.device)
            for start in range(0, n, batch_size):
                idx = perm[start : start + batch_size]
                logits, values = self.net(grids_t[idx], phys_t[idx])
                dist = Categorical(logits=logits)
                new_log_probs = dist.log_prob(actions_t[idx])
                entropy = dist.entropy().mean()

                ratio = torch.exp(new_log_probs - old_log_probs_t[idx])
                surr1 = ratio * advantages_t[idx]
                surr2 = torch.clamp(ratio, 1.0 - cfg.clip_eps, 1.0 + cfg.clip_eps) * advantages_t[idx]
                actor_loss = -torch.min(surr1, surr2).mean() - self.ent_coef * entropy
                critic_loss = self.value_loss_fn(values, returns_t[idx])

                self.actor_optimizer.zero_grad()
                actor_loss.backward()
                nn.utils.clip_grad_norm_(self.net.actor_parameters(), cfg.max_grad_norm)
                self.actor_optimizer.step()

                self.critic_optimizer.zero_grad()
                critic_loss.backward()
                nn.utils.clip_grad_norm_(self.net.critic_parameters(), cfg.max_grad_norm)
                self.critic_optimizer.step()

                losses.append(float(actor_loss.item() + critic_loss.item()))

        self.update_steps += 1
        self.buffer.clear()
        return float(np.mean(losses)) if losses else 0.0, mean_val

    def save_checkpoint(self, path: str | Path, extra: Optional[Dict] = None) -> Path:
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "algo": "ppo",
            "config": asdict(self.config),
            "state_dict": self.net.state_dict(),
            "actor_optimizer_state_dict": self.actor_optimizer.state_dict(),
            "critic_optimizer_state_dict": self.critic_optimizer.state_dict(),
            "total_steps": self.total_steps,
            "update_steps": self.update_steps,
            "ent_coef": self.ent_coef,
            "extra": extra or {},
        }
        with NamedTemporaryFile(dir=target.parent, suffix=".pt", delete=False) as output:
            staged = Path(output.name)
        try:
            torch.save(payload, staged)
            os.replace(staged, target)
        finally:
            staged.unlink(missing_ok=True)
        return target

    @classmethod
    def load_checkpoint(cls, path: str | Path, device: str = "auto") -> "MarioPPOAgent":
        payload = torch.load(path, map_location="cpu", weights_only=True)
        raw_cfg = dict(payload["config"])
        raw_cfg["grid_shape"] = tuple(raw_cfg["grid_shape"])
        agent = cls(PPOConfig(**raw_cfg), device=device)
        agent.net.load_state_dict(payload["state_dict"])
        if "actor_optimizer_state_dict" in payload:
            agent.actor_optimizer.load_state_dict(payload["actor_optimizer_state_dict"])
        if "critic_optimizer_state_dict" in payload:
            agent.critic_optimizer.load_state_dict(payload["critic_optimizer_state_dict"])
        agent.total_steps = int(payload.get("total_steps", 0))
        agent.update_steps = int(payload.get("update_steps", 0))
        agent.ent_coef = float(payload.get("ent_coef", agent.config.ent_coef_start))
        agent.checkpoint_extra = payload.get("extra", {})
        return agent
