"""In-game RL AI autopilot controller with automatic per-level checkpoint switching."""

from __future__ import annotations

import os
from collections import deque
from pathlib import Path
from typing import Dict, Optional, Tuple

import numpy as np
import pygame as pg

from . import constants as c, setup


LEVEL_CHECKPOINTS = {
    c.LEVEL1: (
        Path(setup.PROJECT_ROOT) / "rl_runs" / "ppo_v5_l1_robust" / "best_model.pt",
        Path(setup.PROJECT_ROOT) / "rl_runs" / "ppo_v4_master" / "best_model.pt",
        Path(setup.PROJECT_ROOT) / "rl_runs" / "ppo_v2_clear" / "best_model.pt",
        Path(setup.PROJECT_ROOT) / "rl_runs" / "ddqn_main" / "best_model.pt",
    ),
    c.LEVEL2: (
        Path(setup.PROJECT_ROOT) / "rl_runs" / "ppo_v5_l2_master" / "best_model.pt",
        Path(setup.PROJECT_ROOT) / "rl_runs" / "ppo_v5_l1_robust" / "best_model.pt",
        Path(setup.PROJECT_ROOT) / "rl_runs" / "ppo_v4_master" / "best_model.pt",
    ),
}


class InGameAIController:
    """Lazily loads level-matched PPO/DDQN checkpoints and drives Mario frame-by-frame."""

    def __init__(self, checkpoint_path: str | Path | None = None, device: str = "auto"):
        self.checkpoint_path = Path(checkpoint_path) if checkpoint_path else None
        self.device = device
        self.enabled = False
        self.agent = None
        self.algo_label = "PPO"
        self.active_level: str = c.LEVEL1
        self.max_run_speed = 8.0

        self._agents: Dict[str, Tuple[object, bool, str]] = {}
        self.last_grid: Optional[np.ndarray] = None
        self.last_probs: Optional[np.ndarray] = None
        self.last_action: int = 0
        self.last_value: float = 0.0
        self.action_names: Tuple[str, ...] = ()

        self._current_action: int = 0
        self._frames_remaining: int = 0
        self._frame_idx: int = 0
        self._is_ppo: bool = True
        self.reset_macro()

    def _resolve_checkpoint(self, level_name: str) -> Optional[Path]:
        if self.checkpoint_path is not None:
            return self.checkpoint_path if self.checkpoint_path.exists() else None
        candidates = LEVEL_CHECKPOINTS.get(level_name, LEVEL_CHECKPOINTS[c.LEVEL1])
        for candidate in candidates:
            if candidate.exists():
                return candidate
        return None

    def ensure_loaded(self, level_name: str = c.LEVEL1) -> Tuple[bool, str]:
        if level_name in self._agents:
            self.agent, self._is_ppo, self.algo_label = self._agents[level_name]
            self.active_level = level_name
            return True, f"已加载 {self.algo_label}"

        ckpt = self._resolve_checkpoint(level_name)
        if ckpt is None:
            return False, "未找到已训练的 RL 权重文件 (rl_runs/*/best_model.pt)"

        os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
        import torch
        from rl.ddqn_agent import MarioDDQNAgent
        from rl.mario_env import ACTION_NAMES
        from rl.ppo_agent import MarioPPOAgent

        header = torch.load(ckpt, map_location="cpu", weights_only=True)
        if header.get("algo") == "ppo":
            agent = MarioPPOAgent.load_checkpoint(ckpt, device=self.device)
            is_ppo = True
            label = f"PPO ({ckpt.parent.name})"
        else:
            agent = MarioDDQNAgent.load_checkpoint(ckpt, device=self.device)
            is_ppo = False
            label = f"DDQN ({ckpt.parent.name})"

        self._agents[level_name] = (agent, is_ppo, label)
        self.agent = agent
        self._is_ppo = is_ppo
        self.algo_label = label
        self.active_level = level_name
        self.action_names = ACTION_NAMES
        self.reset_macro()
        return True, f"AI 托管已就绪: {self.algo_label}"

    def reset_macro(self) -> None:
        self._frames_remaining = 0
        self._frame_idx = 0
        self._recent_x = deque(maxlen=90)
        self._recovery_phase = None
        self._recovery_frames = 0
        self._recovery_cooldown = 0

    @staticmethod
    def _safe_retreat_position(level, rect: pg.Rect) -> bool:
        """Only back up on continuous floor, inside the camera, away from hazards."""
        if rect.left < level.viewport.left + 5:
            return False
        solids = [sprite.rect for group in (
            level.ground_step_pipe_group, level.brick_group, level.coin_box_group
        ) for sprite in group]
        if any(rect.colliderect(solid) for solid in solids):
            return False
        for x in (rect.left + 1, rect.right - 2):
            if not any(abs(solid.top - rect.bottom) <= 3
                       and solid.left <= x < solid.right for solid in solids):
                return False
        return not any(rect.inflate(16, 0).colliderect(sprite.rect)
                       for group in (level.enemy_group, level.shell_group)
                       for sprite in group)

    def _finish_recovery(self) -> None:
        self._recovery_phase = None
        self._recent_x.clear()
        self._frames_remaining = 0
        self._recovery_cooldown = 90

    def _recovery_keys(self, level) -> Optional[Dict[int, bool]]:
        """Escape repeated wall jumps by making space and taking a running jump."""
        mario = level.mario
        grounded = mario.state in (c.STAND, c.WALK) and mario.y_vel == 0
        if mario.dead or mario.in_transition_state or mario.state not in (
            c.STAND, c.WALK, c.JUMP, c.FALL
        ):
            if self._recovery_phase is not None:
                self._finish_recovery()
            self._recent_x.clear()
            return None

        if self._recovery_phase is None:
            if (self._recovery_cooldown or not grounded
                    or len(self._recent_x) < self._recent_x.maxlen
                    or max(self._recent_x) - min(self._recent_x) > 12
                    or self._current_action not in (0, 1, 2, 3)):
                return None
            obstacles = [sprite.rect for group in (
                level.pipe_group, level.step_group, level.brick_group, level.coin_box_group
            ) for sprite in group
                if -2 <= sprite.rect.left - mario.rect.right <= 12
                and sprite.rect.top < mario.rect.bottom - 16
                and sprite.rect.bottom > mario.rect.top]
            if not obstacles:
                return None
            distance = 0
            for offset in range(8, 161, 8):
                if not self._safe_retreat_position(level, mario.rect.move(-offset, 0)):
                    break
                distance = offset
            if distance < 80:
                self._recovery_cooldown = 90
                return None
            self._recovery_obstacle = min(obstacles, key=lambda rect: rect.left).copy()
            self._retreat_x = mario.rect.left - distance
            self._launch_gap = max(48, distance - 40)
            self._recovery_phase = "back_up"
            self._recovery_frames = 0
            self._frames_remaining = 0

        self._recovery_frames += 1
        if self._recovery_frames > 150:
            self._finish_recovery()
            return None

        if self._recovery_phase == "back_up":
            if not grounded:
                self._finish_recovery()
                return None
            if mario.rect.left > self._retreat_x:
                if not self._safe_retreat_position(level, mario.rect.move(-8, 0)):
                    self._finish_recovery()
                    return None
                self.last_action = 4
                return {pg.K_LEFT: True, pg.K_s: True}
            self._recovery_phase = "run_up"

        if self._recovery_phase == "run_up":
            if not grounded:
                self._finish_recovery()
                return None
            gap = self._recovery_obstacle.left - mario.rect.right
            if gap <= self._launch_gap and mario.x_vel > 4.5 and mario.allow_jump:
                self._recovery_phase = "jump"
            else:
                self.last_action = 1
                return {pg.K_RIGHT: True, pg.K_s: True}

        if self._recovery_phase == "jump":
            if mario.state == c.FALL or mario.rect.left >= self._recovery_obstacle.right:
                self._finish_recovery()
                return None
            self.last_action = 3
            return {pg.K_RIGHT: True, pg.K_s: True, pg.K_a: True}
        return None

    def toggle(self, level_name: str = c.LEVEL1) -> Tuple[bool, str]:
        if self.enabled:
            self.enabled = False
            self.reset_macro()
            return True, "已切换回玩家手动控制"
        ok, msg = self.ensure_loaded(level_name)
        if not ok:
            return False, msg
        self.enabled = True
        self.reset_macro()
        return True, f"AI 托管已开启 · {self.algo_label}"

    def next_keys(self, level) -> Dict[int, bool]:
        """Compute virtual keys for the current simulation frame."""
        from rl.mario_env import (
            ACTION_SPACE,
            HIGH_JUMP_ACTION,
            HIGH_JUMP_MAX_FRAMES,
            MarioObserver,
            SHORT_HOP_ACTIONS,
            SHORT_HOP_MAX_FRAMES,
        )

        lvl_name = getattr(level, "level_name", c.LEVEL1)
        if self.agent is None or self.active_level != lvl_name:
            ok, _ = self.ensure_loaded(lvl_name)
            if not ok:
                return {}

        recovery_keys = self._recovery_keys(level)
        if recovery_keys is not None:
            # Keep the radar current; probabilities still describe the model policy.
            self.last_grid, _ = MarioObserver.extract(level)
            return recovery_keys

        if self._frames_remaining <= 0:
            grid, phys = MarioObserver.extract(level)
            if self._is_ppo:
                action, probs, _, value = self.agent.act_with_value(grid, phys, eval_mode=True)
            else:
                action, q_vals = self.agent.select_action(grid, phys, eval_mode=True)
                exps = np.exp(q_vals - np.max(q_vals))
                probs = exps / np.sum(exps)
                value = float(np.max(q_vals))

            self.last_grid = grid
            self.last_probs = probs
            self.last_action = int(action)
            self.last_value = float(value)
            self._current_action = int(action)
            self._frame_idx = 0

            if action == HIGH_JUMP_ACTION:
                self._frames_remaining = HIGH_JUMP_MAX_FRAMES
            elif action in SHORT_HOP_ACTIONS:
                self._frames_remaining = SHORT_HOP_MAX_FRAMES
            else:
                self._frames_remaining = 4

        keys = ACTION_SPACE[self._current_action]
        step_keys = keys
        mario = level.mario
        if (
            self._frame_idx == 0
            and keys.get(pg.K_a)
            and not mario.allow_jump
            and mario.state in (c.STAND, c.WALK)
        ):
            step_keys = {k: v for k, v in keys.items() if k != pg.K_a}

        self._frame_idx += 1
        self._frames_remaining -= 1
        return step_keys

    def post_step(self, level) -> None:
        """Apply RL-consistent speed clamp and apex early-stop after one frame."""
        from rl.mario_env import HIGH_JUMP_ACTION, SHORT_HOP_ACTIONS

        if not self.enabled or self.agent is None:
            return
        mario = level.mario
        if self._recovery_cooldown:
            self._recovery_cooldown -= 1
        if self._recovery_phase is None:
            self._recent_x.append(mario.rect.x)
        if self.max_run_speed > 0:
            mario.x_vel = max(-self.max_run_speed, min(self.max_run_speed, mario.x_vel))
        if (
            self._current_action in (*SHORT_HOP_ACTIONS, HIGH_JUMP_ACTION)
            and self._frame_idx > 4
            and mario.y_vel >= 0
        ):
            self._frames_remaining = 0
