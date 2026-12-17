"""Fine-tune V5 PPO on mixed starts. V5 files and player saves are read-only."""
import argparse
import csv
import os
import random
from collections import deque
from pathlib import Path

if __name__ == "__main__":
    os.environ.update(SDL_VIDEODRIVER="dummy", SDL_AUDIODRIVER="dummy",
                      KMP_DUPLICATE_LIB_OK="TRUE", OMP_NUM_THREADS="1")

import torch

from .ppo_agent import MarioPPOAgent, RolloutBuffer
from .takeover import V5, V6, checkpoint, disturbed, environment, reference_states


def validate(env, agent, snapshots):
    successes = 0
    progress = 0
    for start in [None, *snapshots]:
        obs, _ = env.reset(snapshot=start)
        while True:
            action, _ = agent.select_action(*obs, eval_mode=True)
            obs, _, terminated, truncated, info = env.step(action)
            if terminated or truncated:
                break
        if start is None and not info["cleared"]:
            return False, 0, 0
        successes += int(start is not None and info["cleared"])
        progress += info["max_x"]
    return True, successes, progress


def train(level, updates, seed, out=None):
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    rng = random.Random(seed)
    target = (out / "best_model.pt") if out else checkpoint(level, V6)
    run = target.parent
    if target.exists() or (run / "training.csv").exists():
        raise FileExistsError(f"Run already exists: {run}. Choose an unused --out directory.")
    run.mkdir(parents=True, exist_ok=True)
    env = environment(level)
    trajectory = reference_states(env)
    # Disjoint start frames for training, validation and the benchmark.
    starts = [s for i, s in enumerate(trajectory) if i % 5 >= 2]
    validation = [s for i, s in enumerate(trajectory) if i % 5 == 1]
    pool = [s[-1] for s in disturbed(env, starts, 160, seed)]
    holdout = [s[-1] for s in disturbed(env, validation, 12, seed+1)]
    agent = MarioPPOAgent.load_checkpoint(checkpoint(level, V5), device="cpu")
    cfg = agent.config
    cfg.actor_lr, cfg.critic_lr = 0.000045, 0.00015
    cfg.rollout_steps, cfg.mini_batch_size = 512, 128
    cfg.ppo_epochs = 3
    cfg.ent_coef_start, cfg.ent_coef_end = 0.012, 0.003
    agent.buffer = RolloutBuffer(cfg.rollout_steps, cfg.grid_shape, cfg.phys_dim)
    failures = deque(maxlen=48)
    best = (-1, -1)
    with (run / "training.csv").open("w", newline="", encoding="utf8") as out:
        log = csv.writer(out)
        log.writerow(["update", "steps", "clears", "episodes", "loss", "normal", "validation", "sum_max_x"])
        for update in range(1, updates+1):
            agent.set_progress((update-1)/updates)
            episodes = clears = 0
            done = True
            while not agent.buffer.is_full():
                if done:
                    draw = rng.random()
                    if draw < .30:
                        start = None
                    elif draw < .50:
                        start = rng.choice(starts)[1]
                    elif draw < .70 and failures:
                        start = rng.choice(failures)
                    else:
                        start = rng.choice(pool)
                    obs, _ = env.reset(snapshot=start)
                    recent = deque(maxlen=5)
                if agent.buffer.size % 6 == 0 and not env.level.mario.in_transition_state:
                    recent.append(env.level.export_state())
                action, _, logp, value = agent.act_with_value(*obs)
                nxt, reward, terminal, truncated, info = env.step(action)
                done = terminal or truncated
                agent.store(*obs, action, logp, reward, done, value)
                obs = nxt
                if done:
                    episodes += 1
                    clears += int(info["cleared"])
                    if info["dead"] and len(recent) >= 3:
                        failures.append(recent[0])
            loss, _ = agent.update(*obs, done)
            result = ("", "", "")
            if update == 1 or update % 3 == 0 or update == updates:
                result = validate(env, agent, holdout)
                if result[0] and result[1:] > best:
                    best = result[1:]
                    agent.save_checkpoint(target, dict(
                        level_name=level, reward_mode="master", parent=V5[level],
                        takeover_version=6, seed=seed, update=update,
                        validation_clears=best[0], validation_count=len(holdout)))
                print(level, update, result, "best", best, flush=True)
            log.writerow([update, update * cfg.rollout_steps, clears, episodes, loss, *result])
            out.flush()
    if best[0] < 0:
        raise RuntimeError("No normal clear during validation")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("level", choices=V5)
    parser.add_argument("--updates", type=int, default=60)
    parser.add_argument("--seed", type=int, default=614)
    parser.add_argument("--out", type=Path, help="New run directory; existing runs are protected")
    args = parser.parse_args()
    train(args.level, args.updates, args.seed, args.out)
