"""Headless GPU training CLI for Super Mario Double DQN / Vanilla DQN."""

import argparse
from datetime import datetime
import os
from pathlib import Path
import random
import time

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
if __name__ == "__main__":
    os.environ["SDL_VIDEODRIVER"] = "dummy"
    os.environ["SDL_AUDIODRIVER"] = "dummy"
    os.environ.setdefault("OMP_NUM_THREADS", "1")

import numpy as np
import torch

from rl.ddqn_agent import AgentConfig, MarioDDQNAgent
from rl.logger import MetricLogger
from rl.mario_env import MarioEnv, RewardConfig
from rl.ppo_agent import MarioPPOAgent, PPOConfig


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def train(
    algo: str | None = None,
    episodes: int = 600,
    batch_size: int | None = None,
    burnin: int | None = None,
    curriculum_slot: int | None = None,
    resume: str | None = None,
    run_name: str | None = None,
    output_root: str | Path | None = None,
    device: str = "auto",
    seed: int = 42,
    save_every: int = 25,
    quiet: bool = False,
    epsilon: float | None = None,
    reward_mode: str = "speedrun",
    level_name: str = "level1",
    random_noop_max: int = 0,
    init_from: str | None = None,
) -> Path:
    if episodes <= 0 or save_every <= 0:
        raise ValueError("Episodes and save interval must be positive")
    if epsilon is not None and not 0.0 <= epsilon <= 1.0:
        raise ValueError("Epsilon must be in [0.0, 1.0]")
    if algo is not None:
        algo = algo.lower()
        if algo not in {"ddqn", "dqn", "ppo"}:
            raise ValueError(f"Unknown algorithm: {algo!r}")
    set_seed(seed)

    if resume:
        header = torch.load(resume, map_location="cpu", weights_only=True)
        if header.get("algo") == "ppo":
            if algo is not None and algo != "ppo":
                raise ValueError(f"Checkpoint uses ppo, received --algo {algo}")
            return _train_ppo(
                episodes=episodes,
                curriculum_slot=curriculum_slot,
                resume=resume,
                run_name=run_name,
                output_root=output_root,
                device=device,
                save_every=save_every,
                quiet=quiet,
                reward_mode=reward_mode,
                level_name=level_name,
                random_noop_max=random_noop_max,
                init_from=init_from,
            )
    if algo == "ppo":
        return _train_ppo(
            episodes=episodes,
            curriculum_slot=curriculum_slot,
            resume=None,
            run_name=run_name,
            output_root=output_root,
            device=device,
            save_every=save_every,
            quiet=quiet,
            reward_mode=reward_mode,
            level_name=level_name,
            random_noop_max=random_noop_max,
            init_from=init_from,
        )

    previous_episode = 0
    if resume:
        agent = MarioDDQNAgent.load_checkpoint(resume, device=device)
        checkpoint_algo = "ddqn" if agent.config.use_double_dqn else "dqn"
        if algo is not None and algo != checkpoint_algo:
            raise ValueError(f"Checkpoint uses {checkpoint_algo}, received --algo {algo}")
        algo = checkpoint_algo
        previous_episode = int(agent.checkpoint_extra.get("episode", 0))
        if curriculum_slot is None:
            curriculum_slot = agent.checkpoint_extra.get("curriculum_slot")
        if batch_size is not None:
            agent.config.batch_size = batch_size
        if burnin is not None:
            agent.config.burnin = burnin
        if not 0 < agent.config.batch_size <= agent.config.buffer_capacity:
            raise ValueError("Batch size must fit the checkpoint's replay capacity")
        if not 0 <= agent.config.burnin <= agent.config.buffer_capacity:
            raise ValueError("Burn-in must fit the checkpoint's replay capacity")
    else:
        algo = algo or "ddqn"

    env = MarioEnv(
        frame_skip=4,
        render_mode=False,
        reward_config=RewardConfig.for_mode(reward_mode),
        curriculum_slot=curriculum_slot,
        level_name=level_name,
        random_noop_max=random_noop_max,
    )
    if not resume:
        cfg = AgentConfig(
            grid_shape=env.grid_shape,
            phys_dim=env.phys_dim,
            num_actions=env.num_actions,
            use_double_dqn=(algo == "ddqn"),
            batch_size=64 if batch_size is None else batch_size,
            burnin=1000 if burnin is None else burnin,
        )
        agent = MarioDDQNAgent(cfg, device=device)

    if epsilon is not None:
        agent.epsilon = max(agent.config.epsilon_min, float(epsilon))
        if not resume:
            agent.config.epsilon_start = agent.epsilon

    stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    name = run_name or f"{algo}_{stamp}"
    runs_dir = Path(output_root) if output_root is not None else Path(__file__).resolve().parents[1] / "rl_runs"
    run_dir = runs_dir / name
    if (run_dir / "metrics.csv").exists() and not resume:
        raise ValueError(f"Run already exists: {run_dir}. Supply --resume or a different run name.")

    logger = MetricLogger(run_dir)
    is_master = reward_mode.lower() == "master"
    best_greedy = (-1, -1, -1, -1, float("-inf")) if is_master else (-1, -1, float("-inf"))
    if logger.history:
        if logger.history[-1]["episode"] != previous_episode:
            raise ValueError("Checkpoint episode does not match metrics.csv. Use a new run name to continue.")
        if Path(resume).resolve().parent != run_dir.resolve():
            raise ValueError("Use a checkpoint from this run or choose a new run name.")
        if is_master:
            best_greedy = max(
                (int(row["cleared"]), 0, 0, row["max_x"], row["reward"]) for row in logger.history
            )
        else:
            best_greedy = max((int(row["cleared"]), row["max_x"], row["reward"]) for row in logger.history)
    end_episode = previous_episode + episodes

    def _run_greedy_eval() -> tuple[int, int, int, int, int, float, int]:
        (eg, ep_phys), einfo = env.reset()
        etotal = 0.0
        edone = False
        while not edone:
            eact, _ = agent.select_action(eg, ep_phys, eval_mode=True)
            (eg, ep_phys), erew, eterm, etrunc, einfo = env.step(eact)
            etotal += erew
            edone = eterm or etrunc
        return (
            int(einfo["cleared"]),
            int(einfo.get("ate_mushroom", False)),
            int(einfo.get("kills", 0)),
            int(einfo.get("boxes_opened", 0)),
            int(einfo["max_x"]),
            float(etotal),
            int(einfo["score"]),
        )

    if not quiet:
        gpu_name = torch.cuda.get_device_name(agent.device) if agent.device.type == "cuda" else "CPU"
        print(
            f"[RL Train] algo={algo.upper()} | device={agent.device} ({gpu_name}) "
            f"| episodes={episodes} | epsilon={agent.epsilon:.5f} "
            f"| curriculum_slot={curriculum_slot} | run_dir={run_dir}"
        )

    for ep in range(previous_episode + 1, end_episode + 1):
        ep_start = time.perf_counter()
        (grid, phys), _ = env.reset()
        total_reward = 0.0
        losses = []
        q_vals = []
        done = False
        info = {}

        while not done:
            action, values = agent.select_action(grid, phys, eval_mode=False)
            q_vals.append(float(values.max()))
            (next_grid, next_phys), reward, terminated, truncated, info = env.step(action)
            done = terminated or truncated
            agent.cache(grid, phys, action, reward, next_grid, next_phys, terminated or info["stalled"])
            learn_res = agent.learn()
            if learn_res is not None:
                loss_val, _ = learn_res
                losses.append(loss_val)
            grid, phys = next_grid, next_phys
            total_reward += reward

        ep_elapsed = max(1e-6, time.perf_counter() - ep_start)
        fps = info["frames"] / ep_elapsed
        mean_loss = float(np.mean(losses)) if losses else 0.0
        mean_q = float(np.mean(q_vals)) if q_vals else 0.0

        row = logger.log_episode(
            episode=ep,
            steps=info.get("steps", 0),
            epsilon=agent.epsilon,
            reward=total_reward,
            max_x=info.get("max_x", 0),
            progress=info.get("progress", 0.0),
            score=info.get("score", 0),
            cleared=info.get("cleared", False),
            mean_loss=mean_loss,
            mean_q=mean_q,
            fps=fps,
        )

        checkpoint_metrics = {"episode": ep, "max_x": row["max_x"], "reward": row["reward"],
                              "curriculum_slot": curriculum_slot}
        should_eval = (ep == previous_episode + 1) or (ep % min(25, save_every) == 0) or (ep == end_episode)
        if should_eval:
            g_clear, g_big, g_kills, g_boxes, g_max_x, g_rew, g_score = _run_greedy_eval()
            if is_master:
                greedy_candidate = (g_clear, g_big, g_kills, g_max_x, g_rew)
            else:
                greedy_candidate = (g_clear, g_max_x, g_rew)
            if greedy_candidate > best_greedy:
                best_greedy = greedy_candidate
                agent.save_checkpoint(
                    run_dir / "best_model.pt",
                    extra={
                        "episode": ep,
                        "max_x": g_max_x,
                        "reward": round(g_rew, 3),
                        "score": g_score,
                        "cleared": bool(g_clear),
                        "ate_mushroom": bool(g_big),
                        "kills": g_kills,
                        "boxes_opened": g_boxes,
                        "reward_mode": reward_mode,
                        "level_name": level_name,
                        "random_noop_max": random_noop_max,
                        "curriculum_slot": curriculum_slot,
                    },
                )
                if not quiet and ep > previous_episode + 1:
                    print(
                        f"  [New Best Greedy @ Ep {ep}] Clears={g_clear}/{eval_runs} | Big={g_big}/{eval_runs} "
                        f"| Kills={g_kills} | Boxes={g_boxes} | Score={g_score} "
                        f"| MaxX={g_max_x} ({g_max_x/env.flagpole_x*100:.1f}%) | R={g_rew:.2f}"
                    )

        if ep % save_every == 0 or ep == end_episode:
            agent.save_checkpoint(run_dir / "latest_model.pt", extra=checkpoint_metrics)
            logger.save_plots()

        if not quiet and (ep == previous_episode + 1 or ep % 10 == 0 or ep == end_episode or info["cleared"]):
            if info["cleared"]:
                status = "CLEAR"
            elif info["dead"]:
                status = "DEAD"
            else:
                status = "STALL" if info["stalled"] else "LIMIT"
            print(
                f"Ep {ep:4d}/{end_episode} | {status:6s} | R={total_reward:7.2f} "
                f"| MaxX={row['max_x']:4d} ({row['progress']:5.1f}%) "
                f"| eps={agent.epsilon:.3f} | loss={mean_loss:.4f} | Q={mean_q:6.2f} | {fps:6.0f} FPS"
            )

    return run_dir


def _train_ppo(
    episodes: int,
    curriculum_slot: int | None,
    resume: str | None,
    run_name: str | None,
    output_root: str | Path | None,
    device: str,
    save_every: int,
    quiet: bool,
    reward_mode: str = "speedrun",
    level_name: str = "level1",
    random_noop_max: int = 0,
    init_from: str | None = None,
) -> Path:
    previous_episode = 0
    reward_cfg = RewardConfig.for_mode(reward_mode)
    if resume:
        agent = MarioPPOAgent.load_checkpoint(resume, device=device)
        previous_episode = int(agent.checkpoint_extra.get("episode", 0))
        if curriculum_slot is None:
            curriculum_slot = agent.checkpoint_extra.get("curriculum_slot")
        env = MarioEnv(
            frame_skip=4,
            render_mode=False,
            reward_config=reward_cfg,
            curriculum_slot=curriculum_slot,
            level_name=level_name,
            random_noop_max=random_noop_max,
        )
    else:
        env = MarioEnv(
            frame_skip=4,
            render_mode=False,
            reward_config=reward_cfg,
            curriculum_slot=curriculum_slot,
            level_name=level_name,
            random_noop_max=random_noop_max,
        )
        cfg = PPOConfig(
            grid_shape=env.grid_shape,
            phys_dim=env.phys_dim,
            num_actions=env.num_actions,
        )
        agent = MarioPPOAgent(cfg, device=device)
        if init_from:
            src = MarioPPOAgent.load_checkpoint(init_from, device=device)
            agent.net.load_state_dict(src.net.state_dict())

    stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    name = run_name or f"ppo_{stamp}"
    runs_dir = Path(output_root) if output_root is not None else Path(__file__).resolve().parents[1] / "rl_runs"
    run_dir = runs_dir / name
    if (run_dir / "metrics.csv").exists() and not resume:
        raise ValueError(f"Run already exists: {run_dir}. Supply --resume or a different run name.")

    logger = MetricLogger(run_dir)
    is_master = reward_mode.lower() == "master"
    best_greedy = (-1, -1, -1, -1, float("-inf")) if is_master else (-1, -1, float("-inf"))
    if logger.history:
        if logger.history[-1]["episode"] != previous_episode:
            raise ValueError("Checkpoint episode does not match metrics.csv. Use a new run name to continue.")
        if Path(resume).resolve().parent != run_dir.resolve():
            raise ValueError("Use a checkpoint from this run or choose a new run name.")
        if is_master:
            best_greedy = max(
                (int(row["cleared"]), 0, 0, row["max_x"], row["reward"]) for row in logger.history
            )
        else:
            best_greedy = max((int(row["cleared"]), row["max_x"], row["reward"]) for row in logger.history)
    end_episode = previous_episode + episodes

    eval_runs = 5 if random_noop_max > 0 else 1

    def _run_greedy_eval() -> tuple[int, int, int, int, int, float, int]:
        clears = 0
        bigs = 0
        kills_sum = 0
        boxes_sum = 0
        max_x_sum = 0
        rew_sum = 0.0
        score_sum = 0
        for eval_seed in range(eval_runs):
            (eg, ep_phys), einfo = env.reset(seed=1000 + eval_seed)
            etotal = 0.0
            edone = False
            while not edone:
                eact, _ = agent.select_action(eg, ep_phys, eval_mode=True)
                (eg, ep_phys), erew, eterm, etrunc, einfo = env.step(eact)
                etotal += erew
                edone = eterm or etrunc
            clears += int(einfo["cleared"])
            bigs += int(einfo.get("ate_mushroom", False))
            kills_sum += int(einfo.get("kills", 0))
            boxes_sum += int(einfo.get("boxes_opened", 0))
            max_x_sum += int(einfo["max_x"])
            rew_sum += float(etotal)
            score_sum += int(einfo["score"])
        return (
            clears,
            bigs,
            kills_sum // eval_runs,
            boxes_sum // eval_runs,
            max_x_sum // eval_runs,
            rew_sum / eval_runs,
            score_sum // eval_runs,
        )

    if not quiet:
        gpu_name = torch.cuda.get_device_name(agent.device) if agent.device.type == "cuda" else "CPU"
        print(
            f"[RL Train] algo=PPO | level={level_name} | reward_mode={reward_mode} "
            f"| noop_max={random_noop_max} | init_from={init_from} "
            f"| device={agent.device} ({gpu_name}) | episodes={episodes} | run_dir={run_dir}"
        )

    last_loss = 0.0
    for ep in range(previous_episode + 1, end_episode + 1):
        agent.set_progress((ep - previous_episode - 1) / max(1, episodes))
        ep_start = time.perf_counter()
        (grid, phys), _ = env.reset()
        total_reward = 0.0
        ep_values = []
        ep_losses = []
        done = False
        info = {}

        while not done:
            action, _, log_prob, value = agent.act_with_value(grid, phys, eval_mode=False)
            ep_values.append(value)
            (next_grid, next_phys), reward, terminated, truncated, info = env.step(action)
            done = terminated or truncated
            agent.store(grid, phys, action, log_prob, reward, terminated or info["stalled"], value)
            if agent.buffer.is_full():
                loss_val, _ = agent.update(next_grid, next_phys, terminated or info["stalled"])
                last_loss = loss_val
                ep_losses.append(loss_val)
            grid, phys = next_grid, next_phys
            total_reward += reward

        ep_elapsed = max(1e-6, time.perf_counter() - ep_start)
        fps = info["frames"] / ep_elapsed
        mean_loss = float(np.mean(ep_losses)) if ep_losses else last_loss
        mean_v = float(np.mean(ep_values)) if ep_values else 0.0

        row = logger.log_episode(
            episode=ep,
            steps=info.get("steps", 0),
            epsilon=0.0,
            reward=total_reward,
            max_x=info.get("max_x", 0),
            progress=info.get("progress", 0.0),
            score=info.get("score", 0),
            cleared=info.get("cleared", False),
            mean_loss=mean_loss,
            mean_q=mean_v,
            fps=fps,
        )

        checkpoint_metrics = {
            "episode": ep,
            "max_x": row["max_x"],
            "reward": row["reward"],
            "curriculum_slot": curriculum_slot,
        }
        should_eval = (ep == previous_episode + 1) or (ep % min(25, save_every) == 0) or (ep == end_episode)
        if should_eval:
            g_clear, g_big, g_kills, g_boxes, g_max_x, g_rew, g_score = _run_greedy_eval()
            if is_master:
                greedy_candidate = (g_clear, g_big, g_kills, g_max_x, g_rew)
            else:
                greedy_candidate = (g_clear, g_max_x, g_rew)
            if greedy_candidate > best_greedy:
                best_greedy = greedy_candidate
                agent.save_checkpoint(
                    run_dir / "best_model.pt",
                    extra={
                        "episode": ep,
                        "max_x": g_max_x,
                        "reward": round(g_rew, 3),
                        "score": g_score,
                        "cleared": bool(g_clear),
                        "ate_mushroom": bool(g_big),
                        "kills": g_kills,
                        "boxes_opened": g_boxes,
                        "reward_mode": reward_mode,
                        "level_name": level_name,
                        "random_noop_max": random_noop_max,
                        "curriculum_slot": curriculum_slot,
                    },
                )
                if not quiet and ep > previous_episode + 1:
                    print(
                        f"  [New Best Greedy @ Ep {ep}] Clears={g_clear}/{eval_runs} | Big={g_big}/{eval_runs} "
                        f"| Kills={g_kills} | Boxes={g_boxes} | Score={g_score} "
                        f"| MaxX={g_max_x} ({g_max_x/env.flagpole_x*100:.1f}%) | R={g_rew:.2f}"
                    )

        if ep % save_every == 0 or ep == end_episode:
            agent.save_checkpoint(run_dir / "latest_model.pt", extra=checkpoint_metrics)
            logger.save_plots()

        if not quiet and (ep == previous_episode + 1 or ep % 10 == 0 or ep == end_episode or info["cleared"]):
            if info["cleared"]:
                status = "CLEAR"
            elif info["dead"]:
                status = "DEAD"
            else:
                status = "STALL" if info["stalled"] else "LIMIT"
            print(
                f"Ep {ep:4d}/{end_episode} | {status:6s} | R={total_reward:7.2f} "
                f"| MaxX={row['max_x']:4d} ({row['progress']:5.1f}%) "
                f"| Big={int(info.get('ate_mushroom', False))} K={info.get('kills', 0)} B={info.get('boxes_opened', 0)} "
                f"| loss={mean_loss:.4f} | V={mean_v:6.2f} | {fps:6.0f} FPS"
            )

    if agent.buffer.size > 0:
        agent.update(grid, phys, True)
        agent.save_checkpoint(
            run_dir / "latest_model.pt",
            extra={"episode": end_episode, "curriculum_slot": curriculum_slot},
        )
    return run_dir


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train Super Mario Double DQN / Vanilla DQN / PPO agent")
    parser.add_argument("--algo", choices=("ddqn", "dqn", "ppo"), help="Defaults to DDQN for a new run")
    parser.add_argument("--episodes", type=int, default=600)
    parser.add_argument("--batch-size", type=int, help="Defaults to 64 for a new run")
    parser.add_argument("--burnin", type=int, help="Defaults to 1000 for a new run")
    parser.add_argument("--curriculum-slot", type=int, choices=(1, 2, 3), default=None)
    parser.add_argument("--resume", type=str, default=None)
    parser.add_argument("--run-name", type=str, default=None)
    parser.add_argument("--output-root", type=Path)
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--save-every", type=int, default=25)
    parser.add_argument("--epsilon", type=float,
                        help="Override starting or resumed exploration rate in [0.0, 1.0]")
    parser.add_argument("--reward-mode", choices=("speedrun", "collector", "master"), default="speedrun",
                        help="Reward shaping style: speedrun (default), collector, or master (human-like)")
    parser.add_argument("--level", choices=("level1", "level2"), default="level1",
                        help="Target level to train on: level1 (World 1-1) or level2 (World 1-2)")
    parser.add_argument("--random-noop-max", type=int, default=0,
                        help="Random idle frames (0..N) at reset for real-time phase robustness")
    parser.add_argument("--init-from", type=str, default=None,
                        help="Optional PPO checkpoint to initialize network weights for transfer learning")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    train(
        algo=args.algo,
        episodes=args.episodes,
        batch_size=args.batch_size,
        burnin=args.burnin,
        curriculum_slot=args.curriculum_slot,
        resume=args.resume,
        run_name=args.run_name,
        output_root=args.output_root,
        device=args.device,
        seed=args.seed,
        save_every=args.save_every,
        epsilon=args.epsilon,
        reward_mode=args.reward_mode,
        level_name=args.level,
        random_noop_max=args.random_noop_max,
        init_from=args.init_from,
    )
