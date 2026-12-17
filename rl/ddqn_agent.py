"""Double DQN / Vanilla DQN agent adapted from the PyTorch Mario RL tutorial."""

from dataclasses import asdict, dataclass
from functools import cached_property
import os
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Dict, Optional, Tuple

import numpy as np
import torch
from torch import nn


@dataclass
class AgentConfig:
    """Hyperparameters for MarioDDQNAgent."""

    grid_shape: Tuple[int, int, int] = (4, 13, 16)
    phys_dim: int = 16
    num_actions: int = 6
    use_double_dqn: bool = True
    gamma: float = 0.99
    lr: float = 2.5e-4
    batch_size: int = 64
    buffer_capacity: int = 80_000
    burnin: int = 1_000
    learn_every: int = 4
    sync_every: int = 1_000
    epsilon_start: float = 1.0
    epsilon_min: float = 0.05
    epsilon_decay: float = 0.99985
    grad_clip: float = 10.0


class MarioQNet(nn.Module):
    """Dual-branch Q-network fusing local semantic grid CNN features with Mario physics."""

    def __init__(
        self,
        grid_shape: Tuple[int, int, int] = (4, 13, 16),
        phys_dim: int = 16,
        num_actions: int = 6,
    ):
        super().__init__()
        channels, rows, cols = grid_shape
        self.conv = nn.Sequential(
            nn.Conv2d(channels, 32, kernel_size=3, stride=2, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1),
            nn.ReLU(inplace=True),
            nn.Flatten(),
        )
        # Each stride-two convolution rounds up when halving its input size.
        conv_out_dim = 64 * ((rows + 3) // 4) * ((cols + 3) // 4)

        self.head = nn.Sequential(
            nn.Linear(conv_out_dim + phys_dim, 256),
            nn.ReLU(inplace=True),
            nn.Linear(256, 128),
            nn.ReLU(inplace=True),
            nn.Linear(128, num_actions),
        )

    def forward(self, grid: torch.Tensor, phys: torch.Tensor) -> torch.Tensor:
        spatial = self.conv(grid)
        fused = torch.cat((spatial, phys), dim=1)
        return self.head(fused)


class ReplayBuffer:
    """Pre-allocated NumPy circular replay buffer for fast GPU mini-batch sampling."""

    def __init__(self, capacity: int, grid_shape: Tuple[int, int, int], phys_dim: int):
        self.capacity = int(capacity)
        if self.capacity <= 0:
            raise ValueError("Replay capacity must be positive")
        self.grids = np.zeros((self.capacity, *grid_shape), dtype=np.uint8)
        self.phys = np.zeros((self.capacity, phys_dim), dtype=np.float32)
        self.actions = np.zeros(self.capacity, dtype=np.int64)
        self.rewards = np.zeros(self.capacity, dtype=np.float32)
        self.next_grids = np.zeros((self.capacity, *grid_shape), dtype=np.uint8)
        self.next_phys = np.zeros((self.capacity, phys_dim), dtype=np.float32)
        self.dones = np.zeros(self.capacity, dtype=np.float32)
        self.ptr = 0
        self.size = 0

    def push(
        self,
        grid: np.ndarray,
        phys: np.ndarray,
        action: int,
        reward: float,
        next_grid: np.ndarray,
        next_phys: np.ndarray,
        done: bool,
    ) -> None:
        idx = self.ptr
        self.grids[idx] = grid
        self.phys[idx] = phys
        self.actions[idx] = action
        self.rewards[idx] = reward
        self.next_grids[idx] = next_grid
        self.next_phys[idx] = next_phys
        self.dones[idx] = 1.0 if done else 0.0
        self.ptr = (idx + 1) % self.capacity
        self.size = min(self.size + 1, self.capacity)

    def sample(self, batch_size: int, device: torch.device) -> Tuple[torch.Tensor, ...]:
        indices = np.random.randint(0, self.size, size=batch_size)
        return (
            torch.as_tensor(self.grids[indices], dtype=torch.float32, device=device),
            torch.as_tensor(self.phys[indices], device=device),
            torch.as_tensor(self.actions[indices], device=device),
            torch.as_tensor(self.rewards[indices], device=device),
            torch.as_tensor(self.next_grids[indices], dtype=torch.float32, device=device),
            torch.as_tensor(self.next_phys[indices], device=device),
            torch.as_tensor(self.dones[indices], device=device),
        )

    def __len__(self) -> int:
        return self.size


class MarioDDQNAgent:
    """PyTorch Double DQN / Vanilla DQN agent with epsilon-greedy exploration."""

    def __init__(self, config: Optional[AgentConfig] = None, device: str = "auto"):
        self.config = config or AgentConfig()
        cfg = self.config
        if min(cfg.batch_size, cfg.learn_every, cfg.sync_every) <= 0:
            raise ValueError("Batch size, update interval and sync interval must be positive")
        if not 0 <= cfg.burnin <= cfg.buffer_capacity or cfg.batch_size > cfg.buffer_capacity:
            raise ValueError("Replay capacity must cover both burn-in and batch size")
        if device == "auto":
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        else:
            self.device = torch.device(device)

        self.online_net = MarioQNet(
            self.config.grid_shape, self.config.phys_dim, self.config.num_actions
        ).to(self.device)
        self.target_net = MarioQNet(
            self.config.grid_shape, self.config.phys_dim, self.config.num_actions
        ).to(self.device)
        self.sync_target()
        for param in self.target_net.parameters():
            param.requires_grad = False

        self.optimizer = torch.optim.Adam(self.online_net.parameters(), lr=self.config.lr)
        self.loss_fn = nn.SmoothL1Loss()
        self.epsilon = self.config.epsilon_start
        self.curr_step = 0
        self.learn_steps = 0
        self.checkpoint_extra = {}

    @cached_property
    def memory(self) -> ReplayBuffer:
        # Greedy replay and the in-game agent only need the network.
        return ReplayBuffer(self.config.buffer_capacity, self.config.grid_shape, self.config.phys_dim)

    def sync_target(self) -> None:
        self.target_net.load_state_dict(self.online_net.state_dict())

    @torch.no_grad()
    def predict_q_values(self, grid: np.ndarray, phys: np.ndarray) -> np.ndarray:
        grid_t = torch.as_tensor(grid, dtype=torch.float32, device=self.device).unsqueeze(0)
        phys_t = torch.as_tensor(phys, dtype=torch.float32, device=self.device).unsqueeze(0)
        q_vals = self.online_net(grid_t, phys_t)[0]
        return q_vals.detach().cpu().numpy()

    def select_action(
        self, grid: np.ndarray, phys: np.ndarray, eval_mode: bool = False
    ) -> Tuple[int, np.ndarray]:
        """Select action via epsilon-greedy policy; returns (action_idx, q_values)."""
        q_values = self.predict_q_values(grid, phys)
        if not eval_mode and np.random.random() < self.epsilon:
            action = int(np.random.randint(0, self.config.num_actions))
        else:
            action = int(np.argmax(q_values))

        if not eval_mode:
            self.curr_step += 1
            self.epsilon = max(self.config.epsilon_min, self.epsilon * self.config.epsilon_decay)
        return action, q_values

    def cache(
        self,
        grid: np.ndarray,
        phys: np.ndarray,
        action: int,
        reward: float,
        next_grid: np.ndarray,
        next_phys: np.ndarray,
        done: bool,
    ) -> None:
        self.memory.push(grid, phys, action, reward, next_grid, next_phys, done)

    def learn(self) -> Optional[Tuple[float, float]]:
        """Sample a mini-batch and perform one TD gradient step. Returns (loss, mean_q)."""
        cfg = self.config
        if len(self.memory) < max(cfg.burnin, cfg.batch_size):
            return None
        if self.curr_step % cfg.learn_every != 0:
            return None

        grids, phys, actions, rewards, next_grids, next_phys, dones = self.memory.sample(
            cfg.batch_size, self.device
        )

        q_pred = self.online_net(grids, phys).gather(1, actions.unsqueeze(1)).squeeze(1)

        with torch.no_grad():
            if cfg.use_double_dqn:
                best_next_actions = self.online_net(next_grids, next_phys).argmax(dim=1, keepdim=True)
                next_q = self.target_net(next_grids, next_phys).gather(1, best_next_actions).squeeze(1)
            else:
                next_q = self.target_net(next_grids, next_phys).max(dim=1)[0]
            q_target = rewards + (1.0 - dones) * cfg.gamma * next_q

        loss = self.loss_fn(q_pred, q_target)
        self.optimizer.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(self.online_net.parameters(), cfg.grad_clip)
        self.optimizer.step()

        self.learn_steps += 1
        if self.learn_steps % cfg.sync_every == 0:
            self.sync_target()

        return float(loss.item()), float(q_pred.mean().item())

    def save_checkpoint(self, path: str | Path, extra: Optional[Dict] = None) -> Path:
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "config": asdict(self.config),
            "online_state_dict": self.online_net.state_dict(),
            "target_state_dict": self.target_net.state_dict(),
            "optimizer_state_dict": self.optimizer.state_dict(),
            "epsilon": self.epsilon,
            "curr_step": self.curr_step,
            "learn_steps": self.learn_steps,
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
    def load_checkpoint(cls, path: str | Path, device: str = "auto") -> "MarioDDQNAgent":
        payload = torch.load(path, map_location="cpu", weights_only=True)
        raw_cfg = dict(payload["config"])
        raw_cfg["grid_shape"] = tuple(raw_cfg["grid_shape"])
        agent = cls(AgentConfig(**raw_cfg), device=device)
        agent.online_net.load_state_dict(payload["online_state_dict"])
        agent.target_net.load_state_dict(payload["target_state_dict"])
        if "optimizer_state_dict" in payload:
            agent.optimizer.load_state_dict(payload["optimizer_state_dict"])
        agent.epsilon = float(payload.get("epsilon", agent.config.epsilon_min))
        agent.curr_step = int(payload.get("curr_step", 0))
        agent.learn_steps = int(payload.get("learn_steps", 0))
        agent.checkpoint_extra = payload.get("extra", {})
        return agent
