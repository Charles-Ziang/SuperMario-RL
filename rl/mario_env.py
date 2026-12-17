"""Pygame Super Mario Level 1 environment following the Gymnasium MDP protocol."""

from __future__ import annotations

from dataclasses import dataclass
import math
import operator
import os
from typing import Any, Dict, Optional, Tuple, TYPE_CHECKING

import numpy as np
import pygame as pg

from data import constants as c, tools

if TYPE_CHECKING:
    from data.states.level1 import Level1


ACTION_SPACE: Tuple[Dict[int, bool], ...] = (
    {pg.K_RIGHT: True},  # 0: RIGHT (controlled walk)
    {pg.K_RIGHT: True, pg.K_s: True},  # 1: RIGHT + RUN (sprint / run-up)
    {pg.K_RIGHT: True, pg.K_a: True},  # 2: SHORT_HOP (8 frames for bumping boxes / stomping)
    {pg.K_RIGHT: True, pg.K_s: True, pg.K_a: True},  # 3: HIGH_JUMP (macro up to 18 frames / apex)
    {pg.K_LEFT: True},  # 4: LEFT (brake / back up / catch mushroom)
    {pg.K_LEFT: True, pg.K_a: True},  # 5: LEFT + SHORT_HOP (8 frames adjust / dodge)
)

ACTION_NAMES: Tuple[str, ...] = (
    "RIGHT",
    "RIGHT+RUN",
    "SHORT_HOP",
    "HIGH_JUMP",
    "LEFT",
    "LEFT+HOP",
)

SHORT_HOP_ACTIONS = (2, 5)
SHORT_HOP_MAX_FRAMES = 8
HIGH_JUMP_ACTION = 3
HIGH_JUMP_MAX_FRAMES = 18
POWERUP_BOX_CONTENTS = ("mushroom", "fireflower", "1up_mushroom", c.STAR)

FLAGPOLE_X = 8505.0
CLEAR_STATES = (
    c.FLAGPOLE,
    c.BOTTOM_OF_POLE,
    c.WALKING_TO_CASTLE,
    c.END_OF_LEVEL_FALL,
)


@dataclass
class RewardConfig:
    """Reward shaping parameters for balanced clear-focused play."""

    progress_scale: float = 0.05
    step_penalty: float = -0.02
    score_scale: float = 0.002
    max_score_bonus: float = 3.0
    coin_bonus: float = 0.2
    box_bump_bonus: float = 0.0
    powerup_box_bonus: float = 0.0
    powerup_approach_scale: float = 0.0
    powerup_bonus: float = 5.0
    enemy_kill_bonus: float = 2.5
    short_hop_penalty: float = 0.0
    high_jump_penalty: float = 0.0
    death_penalty: float = -15.0
    stall_penalty: float = -8.0
    clear_bonus: float = 50.0
    max_stall_steps: int = 55
    max_episode_steps: int = 1500
    max_run_speed: float = 8.0

    @classmethod
    def for_mode(cls, mode: str = "speedrun") -> "RewardConfig":
        mode = mode.lower()
        if mode == "speedrun":
            return cls()
        if mode == "collector":
            return cls(
                progress_scale=0.05,
                step_penalty=-0.015,
                score_scale=0.004,
                max_score_bonus=6.0,
                coin_bonus=2.0,
                box_bump_bonus=2.5,
                powerup_bonus=25.0,
                enemy_kill_bonus=8.0,
                death_penalty=-15.0,
                stall_penalty=-8.0,
                clear_bonus=80.0,
                max_stall_steps=65,
                max_episode_steps=1600,
            )
        if mode == "master":
            return cls(
                progress_scale=0.05,
                step_penalty=-0.015,
                score_scale=0.002,
                max_score_bonus=4.0,
                coin_bonus=1.0,
                box_bump_bonus=1.5,
                powerup_box_bonus=6.0,
                powerup_approach_scale=0.04,
                powerup_bonus=35.0,
                enemy_kill_bonus=10.0,
                short_hop_penalty=-0.05,
                high_jump_penalty=-0.15,
                death_penalty=-15.0,
                stall_penalty=-8.0,
                clear_bonus=80.0,
                max_stall_steps=75,
                max_episode_steps=1800,
                max_run_speed=8.0,
            )
        raise ValueError(f"Unknown reward mode: {mode!r}")


class MarioObserver:
    """Extracts a 4x13x16 local semantic grid and 16-dim physics/radar vector from Level1."""

    GRID_CHANNELS = 4
    GRID_ROWS = 13
    GRID_COLS = 16
    PHYS_DIM = 16
    CELL_SIZE = 40
    ORIGIN_Y = 80
    LOOKBACK_COLS = 3
    RADAR_RANGE = 480.0

    @classmethod
    def extract(cls, level: Level1) -> Tuple[np.ndarray, np.ndarray]:
        grid = np.zeros((cls.GRID_CHANNELS, cls.GRID_ROWS, cls.GRID_COLS), dtype=np.float32)
        mario = level.mario
        origin_x = mario.rect.x - cls.LOOKBACK_COLS * cls.CELL_SIZE
        max_x = origin_x + cls.GRID_COLS * cls.CELL_SIZE
        max_y = cls.ORIGIN_Y + cls.GRID_ROWS * cls.CELL_SIZE

        # Channel 0: Solid terrain (ground, pipes, steps, bricks, coin boxes)
        for group in (
            level.ground_group,
            level.pipe_group,
            level.step_group,
            level.brick_group,
            level.coin_box_group,
        ):
            cls._paint_group(grid, 0, group, origin_x, max_x, max_y)

        # Channel 1: Hazards (active enemies and sliding/idle shells)
        for group in (level.enemy_group, level.shell_group):
            cls._paint_group(grid, 1, group, origin_x, max_x, max_y)

        # Channel 2: Unopened question boxes and special bricks
        for box in level.coin_box_group:
            if box.state == c.RESTING:
                cls._paint_rect(grid, 2, box.rect, origin_x, max_x, max_y)
        for brick in level.brick_group:
            if brick.contents in (c.SIXCOINS, c.STAR) and brick.state == c.RESTING:
                cls._paint_rect(grid, 2, brick.rect, origin_x, max_x, max_y)

        # Channel 3: Active powerups (mushroom/fireflower/star) and flagpole
        for powerup in level.powerup_group:
            if getattr(powerup, "name", None) != c.FIREBALL:
                cls._paint_rect(grid, 3, powerup.rect, origin_x, max_x, max_y)
        cls._paint_group(grid, 3, level.flag_pole_group, origin_x, max_x, max_y)

        on_ground = 1.0 if (mario.state in (c.STAND, c.WALK) and mario.y_vel == 0) else 0.0
        (
            dist_pit,
            dist_enemy,
            dist_obs,
            obs_height,
            powerup_dx,
            powerup_dy,
            box_dx,
            box_dy,
        ) = cls._extract_tactical_radar(level)
        flagpole_x = float(getattr(level, "flagpole_x", FLAGPOLE_X))
        phys = np.array(
            [
                mario.x_vel / 10.0,
                mario.y_vel / 12.0,
                on_ground,
                1.0 if mario.allow_jump else 0.0,
                1.0 if mario.big else 0.0,
                1.0 if mario.fire else 0.0,
                1.0 if mario.invincible else 0.0,
                mario.rect.x / flagpole_x,
                dist_pit,
                dist_enemy,
                dist_obs,
                obs_height,
                powerup_dx,
                powerup_dy,
                box_dx,
                box_dy,
            ],
            dtype=np.float32,
        )
        return grid, phys

    @classmethod
    def _extract_tactical_radar(
        cls, level: Level1
    ) -> Tuple[float, float, float, float, float, float, float, float]:
        """Compute normalized distances/offsets to pit, enemy, obstacle, powerup, and box."""
        mario = level.mario
        mario_left = mario.rect.left
        mario_right = mario.rect.right
        mario_cx = mario.rect.centerx
        mario_cy = mario.rect.centery
        max_r = cls.RADAR_RANGE

        # 1. Nearest pit (gap between consecutive ground segments)
        grounds = sorted((g.rect.left, g.rect.right) for g in level.ground_group)
        dist_pit = 1.0
        for (_, g_right), (next_left, _) in zip(grounds, grounds[1:]):
            if next_left > mario_left:
                dx = max(0.0, g_right - mario_right)
                dist_pit = min(dist_pit, min(1.0, dx / max_r))
                break

        # 2. Nearest enemy or shell ahead
        dist_enemy = 1.0
        for group in (level.enemy_group, level.shell_group):
            for enemy in group:
                if enemy.rect.right >= mario_left - 10:
                    dx = max(0.0, enemy.rect.left - mario_right)
                    dist_enemy = min(dist_enemy, min(1.0, dx / max_r))

        # 3. Nearest pipe or step obstacle ahead + its height
        dist_obs = 1.0
        obs_height = 0.0
        nearest_dx = max_r
        for group in (level.pipe_group, level.step_group):
            for obs in group:
                if obs.rect.right > mario_left and obs.rect.left >= mario_left - 10:
                    dx = max(0.0, obs.rect.left - mario_right)
                    if dx < nearest_dx:
                        nearest_dx = dx
                        dist_obs = min(1.0, dx / max_r)
                        obs_height = min(1.0, max(0.0, (c.GROUND_HEIGHT - obs.rect.top) / 200.0))

        # 4. Nearest active powerup (mushroom / fireflower / star)
        powerup_dx = 0.0
        powerup_dy = 0.0
        best_p_dist = max_r
        for powerup in level.powerup_group:
            if getattr(powerup, "name", None) == c.FIREBALL:
                continue
            dx = powerup.rect.centerx - mario_cx
            dy = powerup.rect.centery - mario_cy
            dist = math.hypot(dx, dy)
            if dist < best_p_dist:
                best_p_dist = dist
                powerup_dx = float(max(-1.0, min(1.0, dx / max_r)))
                powerup_dy = float(max(-1.0, min(1.0, dy / 300.0)))

        # 5. Nearest unopened question box / special brick ahead or overhead
        box_dx = 1.0
        box_dy = 0.0
        best_b_dist = max_r
        for box in level.coin_box_group:
            if box.state != c.RESTING:
                continue
            if box.rect.right < mario_left - 30:
                continue
            dx = box.rect.centerx - mario_cx
            if abs(dx) < best_b_dist:
                best_b_dist = abs(dx)
                box_dx = float(max(-1.0, min(1.0, dx / max_r)))
                box_dy = float(max(-1.0, min(1.0, (box.rect.centery - mario_cy) / 300.0)))
        for brick in level.brick_group:
            if brick.contents not in (c.SIXCOINS, c.STAR) or brick.state != c.RESTING:
                continue
            if brick.rect.right < mario_left - 30:
                continue
            dx = brick.rect.centerx - mario_cx
            if abs(dx) < best_b_dist:
                best_b_dist = abs(dx)
                box_dx = float(max(-1.0, min(1.0, dx / max_r)))
                box_dy = float(max(-1.0, min(1.0, (brick.rect.centery - mario_cy) / 300.0)))

        return dist_pit, dist_enemy, dist_obs, obs_height, powerup_dx, powerup_dy, box_dx, box_dy

    @classmethod
    def _paint_group(
        cls,
        grid: np.ndarray,
        channel: int,
        group: pg.sprite.Group,
        origin_x: int,
        max_x: int,
        max_y: int,
    ) -> None:
        for sprite in group:
            cls._paint_rect(grid, channel, sprite.rect, origin_x, max_x, max_y)

    @classmethod
    def _paint_rect(
        cls,
        grid: np.ndarray,
        channel: int,
        rect: pg.Rect,
        origin_x: int,
        max_x: int,
        max_y: int,
    ) -> None:
        if rect.right <= origin_x or rect.left >= max_x or rect.bottom <= cls.ORIGIN_Y or rect.top >= max_y:
            return
        c0 = max(0, (rect.left - origin_x) // cls.CELL_SIZE)
        c1 = min(cls.GRID_COLS - 1, (rect.right - 1 - origin_x) // cls.CELL_SIZE)
        r0 = max(0, (rect.top - cls.ORIGIN_Y) // cls.CELL_SIZE)
        r1 = min(cls.GRID_ROWS - 1, (rect.bottom - 1 - cls.ORIGIN_Y) // cls.CELL_SIZE)
        if r0 <= r1 and c0 <= c1:
            grid[channel, r0 : r1 + 1, c0 : c1 + 1] = 1.0


class MarioEnv:
    """Gymnasium-compatible RL wrapper around Super Mario Level1."""

    def __init__(
        self,
        frame_skip: int = 4,
        render_mode: bool = False,
        reward_config: Optional[RewardConfig] = None,
        initial_snapshot: Optional[Dict[str, Any]] = None,
        curriculum_slot: Optional[int] = None,
        saves_dir: Optional[str] = None,
        level_name: str = c.LEVEL1,
        random_noop_max: int = 0,
    ):
        if not render_mode and not pg.display.get_init():
            os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
            os.environ.setdefault("SDL_AUDIODRIVER", "dummy")

        from data import setup
        from data.save_manager import SaveManager
        from data.states import level1, level2, main_menu

        self.frame_skip = max(1, int(frame_skip))
        self.render_mode = render_mode
        self.reward_config = reward_config or RewardConfig()
        self.level_name = level_name.lower()
        if self.level_name not in (c.LEVEL1, c.LEVEL2):
            raise ValueError(f"Unknown level_name: {level_name!r}")
        self.random_noop_max = max(0, int(random_noop_max))
        self.num_actions = len(ACTION_SPACE)
        self.grid_shape = (
            MarioObserver.GRID_CHANNELS,
            MarioObserver.GRID_ROWS,
            MarioObserver.GRID_COLS,
        )
        self.phys_dim = MarioObserver.PHYS_DIM

        self.initial_snapshot = initial_snapshot
        if self.initial_snapshot is None and curriculum_slot is not None:
            manager = SaveManager(saves_dir or setup.SAVES_DIR)
            ok, msg, snapshot = manager.load_slot(curriculum_slot)
            if not ok or snapshot is None:
                raise ValueError(f"无法加载课程学习存档槽位 {curriculum_slot}: {msg}")
            self.initial_snapshot = snapshot

        self._menu_persist = main_menu.Menu().persist.copy()
        self.level = level2.Level2() if self.level_name == c.LEVEL2 else level1.Level1()
        self.flagpole_x = float(getattr(self.level, "flagpole_x", FLAGPOLE_X))
        self.control = tools.Control(setup.ORIGINAL_CAPTION, virtual_time_mode=True)
        self.control.setup_states({self.level_name: self.level}, self.level_name)
        self.control.overlay.show_hints = False

        self.step_count = 0
        self.stall_steps = 0
        self.max_x = 0
        self.prev_x = 0
        self.prev_score = 0
        self.prev_coins = 0
        self.prev_big = False
        self.prev_fire = False
        self.prev_invincible = False
        self._killed_enemy_ids = set()
        self._opened_box_ids = set()
        self._prev_powerup_dist: Optional[float] = None
        self.total_kills = 0
        self.ate_mushroom = False
        self.boxes_opened = 0
        self._episode_done = True
        self.np_random = np.random.default_rng()

    def reset(
        self, snapshot: Optional[Dict[str, Any]] = None, *,
        seed: Optional[int] = None, options: Optional[Dict[str, Any]] = None,
    ) -> Tuple[Tuple[np.ndarray, np.ndarray], Dict[str, Any]]:
        """Reset level to the start or to a saved snapshot."""
        if seed is not None:
            self.np_random = np.random.default_rng(seed)
        if snapshot is None and options is not None:
            snapshot = options.get("snapshot")
        self.control.virtual_frame = 0
        self.control.virtual_time_ms = 0.0
        self.control.current_time = 0.0
        self.control.paused = False
        self.control.done = False
        self.control.restored_this_frame = False

        persist = self._menu_persist.copy()
        active_snapshot = snapshot if snapshot is not None else self.initial_snapshot
        if active_snapshot is not None:
            persist[c.RESTORE_SAVE_DATA] = active_snapshot

        self.level.startup(0.0, persist)
        if self.random_noop_max > 0 and active_snapshot is None:
            noop_frames = int(self.np_random.integers(0, self.random_noop_max + 1))
            for _ in range(noop_frames):
                self.control.step_frame(override_keys={}, render=False)
        self.flagpole_x = float(getattr(self.level, "flagpole_x", FLAGPOLE_X))
        self.step_count = 0
        self.stall_steps = 0
        self.prev_x = int(self.level.mario.rect.x)
        self.max_x = self.prev_x
        self.prev_score = int(self.level.game_info[c.SCORE])
        self.prev_coins = int(self.level.game_info[c.COIN_TOTAL])
        self.prev_big = bool(self.level.mario.big or self.level.mario.state == c.SMALL_TO_BIG)
        self.prev_fire = bool(self.level.mario.fire or self.level.mario.state == c.BIG_TO_FIRE)
        self.prev_invincible = bool(self.level.mario.invincible)
        self._killed_enemy_ids = {
            id(s) for s in self.level.sprites_about_to_die_group
            if getattr(s, "name", None) in (c.GOOMBA, c.KOOPA)
        } | {id(s) for s in self.level.shell_group}
        self._opened_box_ids = set(self._current_opened_boxes().keys())
        self._prev_powerup_dist = self._nearest_powerup_distance()
        self.total_kills = 0
        self.ate_mushroom = False
        self.boxes_opened = 0
        self._episode_done = False
        if self.render_mode:
            self.level.blit_everything(self.control.screen)
            pg.display.flip()

        obs = MarioObserver.extract(self.level)
        cleared = self._is_cleared()
        info = self._build_info(cleared=cleared, dead=not cleared and self._is_dead(), stalled=False)
        return obs, info

    def step(
        self, action: int
    ) -> Tuple[Tuple[np.ndarray, np.ndarray], float, bool, bool, Dict[str, Any]]:
        """Execute one discrete action for frame_skip frames."""
        if self._episode_done:
            raise RuntimeError("Call reset() before starting another episode")
        try:
            action = operator.index(action)
        except TypeError as exc:
            raise ValueError(f"Invalid discrete action: {action!r}") from exc
        if not 0 <= action < self.num_actions:
            raise ValueError(f"Invalid action index: {action}")

        keys = ACTION_SPACE[action]
        truncated = False
        cleared = self._is_cleared()
        dead = not cleared and self._is_dead()
        previous_max_x = self.max_x

        is_high_jump = action == HIGH_JUMP_ACTION
        is_short_hop = action in SHORT_HOP_ACTIONS
        if is_high_jump:
            repeat_frames = HIGH_JUMP_MAX_FRAMES
        elif is_short_hop:
            repeat_frames = SHORT_HOP_MAX_FRAMES
        else:
            repeat_frames = self.frame_skip
        max_speed = self.reward_config.max_run_speed

        for frame_idx in range(repeat_frames):
            if cleared or dead or self.level.done:
                break
            step_keys = keys
            # Auto-release jump for 1 frame on landing so consecutive jump decisions register
            if (
                frame_idx == 0
                and keys.get(pg.K_a)
                and not self.level.mario.allow_jump
                and self.level.mario.state in (c.STAND, c.WALK)
            ):
                step_keys = {k: v for k, v in keys.items() if k != pg.K_a}
            self.control.step_frame(override_keys=step_keys, render=self.render_mode)
            if max_speed is not None and max_speed > 0:
                self.level.mario.x_vel = max(-max_speed, min(max_speed, self.level.mario.x_vel))
            if self.render_mode:
                self.control.clock.tick(self.control.fps)
            self.max_x = max(self.max_x, self.level.mario.rect.x)
            cleared = self._is_cleared()
            dead = not cleared and self._is_dead()
            if (is_high_jump or is_short_hop) and frame_idx >= self.frame_skip and self.level.mario.y_vel >= 0:
                break
        terminated = cleared or dead or self.level.done

        self.step_count += 1
        cfg = self.reward_config
        cur_x = int(self.level.mario.rect.x)
        cur_score = int(self.level.game_info[c.SCORE])
        cur_coins = int(self.level.game_info[c.COIN_TOTAL])
        cur_big = bool(self.level.mario.big or self.level.mario.state == c.SMALL_TO_BIG)
        cur_fire = bool(self.level.mario.fire or self.level.mario.state == c.BIG_TO_FIRE)
        cur_invincible = bool(self.level.mario.invincible)

        # Unclipped high-water-mark progress: identical per-pixel reward for walking or high-jumping
        progress_reward = float(max(0, self.max_x - previous_max_x) * cfg.progress_scale)
        score_bonus = float(min(cfg.max_score_bonus, max(0, cur_score - self.prev_score) * cfg.score_scale))
        coin_bonus = float(max(0, cur_coins - self.prev_coins) * cfg.coin_bonus)
        upgraded = (
            (cur_big and not self.prev_big)
            or (cur_fire and not self.prev_fire)
            or (cur_invincible and not self.prev_invincible)
        )
        if upgraded:
            self.ate_mushroom = True
        powerup_bonus = cfg.powerup_bonus if upgraded else 0.0
        killed_now = {
            id(s) for s in self.level.sprites_about_to_die_group
            if getattr(s, "name", None) in (c.GOOMBA, c.KOOPA)
        } | {id(s) for s in self.level.shell_group}
        new_kills = len(killed_now - self._killed_enemy_ids)
        self._killed_enemy_ids.update(killed_now)
        self.total_kills += new_kills
        kill_bonus = float(new_kills * cfg.enemy_kill_bonus)

        opened_now = self._current_opened_boxes()
        new_box_ids = set(opened_now.keys()) - self._opened_box_ids
        self._opened_box_ids.update(new_box_ids)
        self.boxes_opened += len(new_box_ids)
        box_bonus = 0.0
        for box_id in new_box_ids:
            if opened_now[box_id] and cfg.powerup_box_bonus > 0.0:
                box_bonus += cfg.powerup_box_bonus
            else:
                box_bonus += cfg.box_bump_bonus

        # Potential-based distance shaping toward active powerups (mushroom / fireflower / star)
        cur_powerup_dist = self._nearest_powerup_distance()
        powerup_approach_bonus = 0.0
        if cfg.powerup_approach_scale > 0.0 and cur_powerup_dist is not None and self._prev_powerup_dist is not None:
            delta_dist = self._prev_powerup_dist - cur_powerup_dist
            powerup_approach_bonus = float(max(-2.0, min(2.0, delta_dist * cfg.powerup_approach_scale)))
        self._prev_powerup_dist = cur_powerup_dist

        jump_penalty = 0.0
        if is_high_jump:
            jump_penalty = cfg.high_jump_penalty
        elif is_short_hop:
            jump_penalty = cfg.short_hop_penalty

        reward = (
            progress_reward
            + cfg.step_penalty
            + jump_penalty
            + score_bonus
            + coin_bonus
            + powerup_bonus
            + powerup_approach_bonus
            + kill_bonus
            + box_bonus
        )

        if self.max_x > previous_max_x:
            self.stall_steps = 0
        else:
            self.stall_steps += 1

        stalled = False
        if cleared:
            reward += cfg.clear_bonus
        elif dead:
            reward += cfg.death_penalty
        elif not terminated and self.stall_steps >= cfg.max_stall_steps:
            reward += cfg.stall_penalty
            truncated = True
            stalled = True
        elif not terminated and self.step_count >= cfg.max_episode_steps:
            truncated = True

        self._episode_done = terminated or truncated
        self.prev_x = cur_x
        self.prev_score = cur_score
        self.prev_coins = cur_coins
        self.prev_big = cur_big
        self.prev_fire = cur_fire
        self.prev_invincible = cur_invincible
        obs = MarioObserver.extract(self.level)
        info = self._build_info(cleared=cleared, dead=dead, stalled=stalled)
        return obs, reward, terminated, truncated, info

    def _current_opened_boxes(self) -> Dict[int, bool]:
        opened: Dict[int, bool] = {}
        for b in self.level.coin_box_group:
            if b.state != c.RESTING:
                opened[id(b)] = getattr(b, "contents", None) in POWERUP_BOX_CONTENTS
        for b in self.level.brick_group:
            if b.contents in (c.SIXCOINS, c.STAR) and b.state != c.RESTING:
                opened[id(b)] = b.contents == c.STAR
        return opened

    def _nearest_powerup_distance(self) -> Optional[float]:
        mario = self.level.mario
        best_dist: Optional[float] = None
        for powerup in self.level.powerup_group:
            if getattr(powerup, "name", None) == c.FIREBALL:
                continue
            dist = math.hypot(
                powerup.rect.centerx - mario.rect.centerx,
                powerup.rect.centery - mario.rect.centery,
            )
            if dist <= MarioObserver.RADAR_RANGE and (best_dist is None or dist < best_dist):
                best_dist = dist
        return best_dist

    def _is_dead(self) -> bool:
        mario = self.level.mario
        return bool(
            mario.dead
            or self.level.game_info.get(c.MARIO_DEAD, False)
            or (mario.rect.y > c.SCREEN_HEIGHT and not mario.in_castle)
            or self.level.overhead_info_display.time <= 0
        )

    def _is_cleared(self) -> bool:
        mario = self.level.mario
        # The same frame's ground collision can overwrite Mario's flagpole pose.
        return (self.level.flag.state in (c.SLIDE_DOWN, c.BOTTOM_OF_POLE)
                or mario.state in CLEAR_STATES or mario.in_castle)

    def _build_info(self, cleared: bool, dead: bool, stalled: bool) -> Dict[str, Any]:
        return {
            "x": int(self.level.mario.rect.x),
            "max_x": int(self.max_x),
            "progress": min(100.0, max(0.0, self.max_x / self.flagpole_x * 100.0)),
            "score": int(self.level.game_info[c.SCORE]),
            "coins": int(self.level.game_info[c.COIN_TOTAL]),
            "time_left": int(self.level.overhead_info_display.time),
            "steps": self.step_count,
            "frames": self.control.virtual_frame,
            "cleared": cleared,
            "dead": dead,
            "stalled": stalled,
            "kills": self.total_kills,
            "ate_mushroom": self.ate_mushroom,
            "boxes_opened": self.boxes_opened,
        }
