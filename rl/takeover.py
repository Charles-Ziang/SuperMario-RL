"""Reproducible headless takeover scenarios shared by training and benchmarks."""
from pathlib import Path
import random

import pygame as pg

from data import constants as c
from .mario_env import MarioEnv, RewardConfig

ROOT = Path(__file__).resolve().parents[1]
V5 = {"level1": "ppo_v5_l1_robust", "level2": "ppo_v5_l2_master"}
V6 = {"level1": "ppo_v6_l1_takeover", "level2": "ppo_v6_l2_takeover"}
INPUTS = {
    "right": {pg.K_RIGHT: True},
    "idle": {},
    "left": {pg.K_LEFT: True},
    "run": {pg.K_RIGHT: True, pg.K_s: True},
    "jump": {pg.K_RIGHT: True, pg.K_a: True},
}


def checkpoint(level, version):
    return ROOT / "rl_runs" / version[level] / "best_model.pt"


def environment(level):
    return MarioEnv(level_name=level, reward_config=RewardConfig.for_mode("master"))


def reference_states(env):
    """Sample a clean V5 trajectory at frame resolution, including mid-jump states."""
    env.reset()
    ctl = env.control
    ai = ctl.ai_controller
    ai.device = "cpu"
    ai.checkpoint_path = checkpoint(env.level_name, V5)
    ai.toggle(env.level_name)
    states = []
    for frame in range(2400):
        mario = env.level.mario
        if env._is_cleared() or env._is_dead():
            break
        if frame % 4 == 0 and mario.state in (c.STAND, c.WALK, c.JUMP, c.FALL):
            states.append((frame, env.level.export_state()))
        ctl.step_frame({})
    ai.enabled = False
    ai.reset_macro()
    if not env._is_cleared():
        raise RuntimeError("V5 reference trajectory did not clear")
    return states


def disturbed(env, states, count, seed):
    """Apply ordinary player inputs before the rollout, never label them as PPO actions."""
    if count == 0:
        return []
    rng = random.Random(seed)
    cases = []
    for _ in range(10 * count):
        frame, start = rng.choice(states)
        key = rng.choice(list(INPUTS))
        duration = rng.randint(5, 40)
        env.reset(snapshot=start)
        for _ in range(duration):
            env.control.step_frame(INPUTS[key])
            if env._is_dead() or env._is_cleared():
                break
        else:
            if env.level.mario.rect.bottom <= c.GROUND_HEIGHT and not env.level.mario.in_transition_state:
                cases.append((frame, key, duration, env.level.export_state()))
                if len(cases) == count:
                    return cases
    raise RuntimeError("Insufficient live handoffs")
