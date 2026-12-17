"""Evaluate or visually replay a trained Super Mario RL checkpoint."""

import argparse
import os

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate a trained Super Mario DDQN/DQN checkpoint")
    parser.add_argument("--checkpoint", type=str, required=True, help="Path to .pt checkpoint")
    parser.add_argument("--episodes", type=int, help="Defaults to 10 headless or 1 with a window")
    display = parser.add_mutually_exclusive_group()
    display.add_argument("--render", action="store_true", help="Render a 60 FPS Pygame window")
    display.add_argument("--headless", action="store_true", help="Evaluate without a window (default)")
    parser.add_argument("--curriculum-slot", type=int, choices=(1, 2, 3), default=None)
    parser.add_argument("--level", choices=("level1", "level2"), default=None,
                        help="Level to evaluate on (defaults to checkpoint metadata or level1)")
    parser.add_argument("--random-noop-max", type=int, default=0,
                        help="Random idle frames (0..N) at reset to test real-time phase robustness")
    parser.add_argument("--device", type=str, default="auto")
    args = parser.parse_args()
    if args.episodes is None:
        args.episodes = 1 if args.render else 10
    if args.episodes <= 0:
        parser.error("--episodes must be positive")
    return args


def main() -> None:
    args = parse_args()
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    if args.render:
        for variable in ("SDL_VIDEODRIVER", "SDL_AUDIODRIVER"):
            if os.environ.get(variable) == "dummy":
                del os.environ[variable]
    else:
        os.environ["SDL_VIDEODRIVER"] = "dummy"
        os.environ["SDL_AUDIODRIVER"] = "dummy"

    import pygame as pg
    import torch
    from rl.ddqn_agent import MarioDDQNAgent
    from rl.mario_env import MarioEnv, RewardConfig
    from rl.ppo_agent import MarioPPOAgent

    try:
        header = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
        if header.get("algo") == "ppo":
            agent = MarioPPOAgent.load_checkpoint(args.checkpoint, device=args.device)
        else:
            agent = MarioDDQNAgent.load_checkpoint(args.checkpoint, device=args.device)
        reward_mode = agent.checkpoint_extra.get("reward_mode", "speedrun")
        level_name = args.level or agent.checkpoint_extra.get("level_name", "level1")
        env = MarioEnv(
            frame_skip=4,
            render_mode=args.render,
            reward_config=RewardConfig.for_mode(reward_mode),
            curriculum_slot=args.curriculum_slot,
            level_name=level_name,
            random_noop_max=args.random_noop_max,
        )
        evaluate(env, agent, args.episodes)
    finally:
        pg.quit()


def evaluate(env, agent, episodes):
    from collections import Counter
    import pygame as pg
    from rl.mario_env import ACTION_NAMES

    clears = 0
    bigs = 0
    kills_list = []
    boxes_list = []
    scores = []
    max_xs = []
    rewards = []
    action_counts = Counter()

    for ep in range(1, episodes + 1):
        (grid, phys), info = env.reset(seed=2000 + ep)
        total_reward = 0.0
        done = False
        user_quit = False

        while not done:
            if env.render_mode:
                for event in pg.event.get():
                    if event.type == pg.QUIT or (
                        event.type == pg.KEYDOWN and event.key == pg.K_ESCAPE
                    ):
                        user_quit = True
                        done = True
                        break
                if user_quit:
                    break

            action, _ = agent.select_action(grid, phys, eval_mode=True)
            action_counts[action] += 1
            (grid, phys), reward, terminated, truncated, info = env.step(action)
            total_reward += reward
            done = terminated or truncated

        if user_quit:
            break

        clears += int(info["cleared"])
        bigs += int(info.get("ate_mushroom", False))
        kills_list.append(int(info.get("kills", 0)))
        boxes_list.append(int(info.get("boxes_opened", 0)))
        scores.append(int(info["score"]))
        max_xs.append(info["max_x"])
        rewards.append(total_reward)
        if info["cleared"]:
            status = "CLEAR"
        elif info["dead"]:
            status = "DEAD"
        else:
            status = "STALL" if info["stalled"] else "LIMIT"
        print(
            f"[Eval {ep}/{episodes}] {status:6s} | Reward={total_reward:7.2f} "
            f"| MaxX={info['max_x']:4d} ({info['progress']:5.1f}%) | Score={info['score']:4d} "
            f"| Big={bool(info.get('ate_mushroom', False))} | Kills={info.get('kills', 0)} "
            f"| Boxes={info.get('boxes_opened', 0)}"
        )

    if max_xs:
        n = len(max_xs)
        total_acts = max(1, sum(action_counts.values()))
        dist_str = ", ".join(
            f"{ACTION_NAMES[a]}:{action_counts[a]}({action_counts[a]/total_acts:.0%})"
            for a in range(len(ACTION_NAMES))
            if action_counts[a] > 0
        )
        print(
            f"[Summary] ClearRate={clears}/{n} ({clears / n:.1%}) | BigRate={bigs}/{n} ({bigs / n:.1%}) "
            f"| AvgKills={sum(kills_list)/n:.1f} | AvgBoxes={sum(boxes_list)/n:.1f} "
            f"| AvgScore={sum(scores)/n:.0f} | AvgMaxX={sum(max_xs)/n:.1f} | AvgReward={sum(rewards)/n:.2f}"
        )
        print(f"[Actions] {dist_str}")


if __name__ == "__main__":
    main()
