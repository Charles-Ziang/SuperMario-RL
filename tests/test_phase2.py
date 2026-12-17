import csv
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
os.environ["SDL_VIDEODRIVER"] = "dummy"
os.environ["SDL_AUDIODRIVER"] = "dummy"

import numpy as np
import torch

from data import constants as c, setup
from data.save_manager import SaveManager
from rl.ddqn_agent import AgentConfig, MarioDDQNAgent
from rl.logger import MetricLogger
from rl.mario_env import MarioEnv, RewardConfig
from rl.train import train


class PhaseTwoRLTests(unittest.TestCase):
    def test_observer_and_env_step_shapes(self):
        env = MarioEnv(frame_skip=4, render_mode=False, reward_config=RewardConfig(max_stall_steps=5))
        (grid, phys), info = env.reset()
        self.assertEqual(grid.shape, (4, 13, 16))
        self.assertEqual(phys.shape, (16,))
        self.assertEqual(env.num_actions, 6)
        self.assertEqual(grid.dtype, np.float32)
        self.assertEqual(phys.dtype, np.float32)
        self.assertGreater(grid[0].sum(), 0.0)
        start_x = info["x"]
        self.assertIsNone(env.level.level)
        env.level.blit_everything(setup.SCREEN)
        background, canvas = env.level.background, env.level.level
        env.level.viewport.x = 1200
        env.reset()
        self.assertIs(env.level.background, background)
        self.assertIs(env.level.level, canvas)
        self.assertEqual(env.level.viewport.x, 0)

        # Action 0 (RIGHT+RUN) should advance Mario rightward
        for _ in range(5):
            (grid, phys), reward, terminated, truncated, info = env.step(0)
            self.assertTrue(np.isfinite(reward))
            self.assertFalse(terminated)
            self.assertFalse(truncated)
        self.assertGreater(info["x"], start_x)

        # Action 4 (LEFT) repeated should trigger stall truncation cleanly
        truncated = False
        for _ in range(10):
            _, _, _, truncated, info = env.step(4)
            if truncated:
                break
        self.assertTrue(truncated)
        self.assertTrue(info["stalled"])

        env.reset(seed=42)
        _, _, terminated, _, info = env.step(3)
        self.assertFalse(terminated)
        self.assertLess(env.level.mario.rect.bottom, c.GROUND_HEIGHT)
        env.level.mario.rect.y = c.SCREEN_HEIGHT + 1
        _, reward, terminated, truncated, info = env.step(0)
        self.assertTrue(terminated and info["dead"])
        self.assertFalse(truncated)
        self.assertLess(reward, -15)

        env.reset()
        env.level.mario.rect.x = 8490
        env.level.mario.rect.bottom = -20
        _, _, terminated, _, info = env.step(0)
        self.assertFalse(terminated or info["cleared"])
        env.level.mario.rect.bottom = c.GROUND_HEIGHT
        _, reward, terminated, truncated, info = env.step(0)
        self.assertTrue(terminated and info["cleared"])
        self.assertFalse(truncated)
        self.assertGreater(reward, 49)
        self.assertEqual(info["frames"], 5)
        with self.assertRaises(RuntimeError):
            env.step(0)

    def test_curriculum_reset_from_phase1_save(self):
        with TemporaryDirectory() as directory:
            base_env = MarioEnv(frame_skip=4, render_mode=False)
            base_env.reset()
            base_env.level.mario.rect.x = 1520
            base_env.level.viewport.x = 1200
            manager = SaveManager(directory)
            ok, msg, _ = manager.save_slot(1, base_env.level, setup.SCREEN)
            self.assertTrue(ok, msg)

            curr_env = MarioEnv(
                frame_skip=4,
                render_mode=False,
                curriculum_slot=1,
                saves_dir=directory,
            )
            _, info = curr_env.reset()
            self.assertEqual(info["x"], 1520)
            _, _, snapshot = manager.load_slot(1)
            _, info = MarioEnv(initial_snapshot=snapshot).reset()
            self.assertEqual(info["x"], 1520)

    def test_ddqn_and_vanilla_dqn_learn_and_checkpoint(self):
        with TemporaryDirectory() as directory:
            for use_double in (True, False):
                cfg = AgentConfig(
                    use_double_dqn=use_double,
                    batch_size=8,
                    buffer_capacity=200,
                    burnin=8,
                    learn_every=1,
                    sync_every=2,
                )
                agent = MarioDDQNAgent(cfg, device="auto")
                for step in range(12):
                    g = np.random.rand(4, 13, 16).astype(np.float32)
                    p = np.random.rand(16).astype(np.float32)
                    ng = np.random.rand(4, 13, 16).astype(np.float32)
                    np_vec = np.random.rand(16).astype(np.float32)
                    action, q_vals = agent.select_action(g, p)
                    self.assertEqual(q_vals.shape, (6,))
                    agent.cache(g, p, action, 1.0, ng, np_vec, step == 11)
                    res = agent.learn()
                    if step >= 7:
                        self.assertIsNotNone(res)
                        loss_val, mean_q = res
                        self.assertTrue(np.isfinite(loss_val))
                        self.assertTrue(np.isfinite(mean_q))

                ckpt = Path(directory) / f"model_{use_double}.pt"
                agent.save_checkpoint(ckpt)
                loaded = MarioDDQNAgent.load_checkpoint(ckpt, device="auto")
                self.assertEqual(loaded.config.use_double_dqn, use_double)
                sample_g = np.zeros((4, 13, 16), dtype=np.float32)
                sample_p = np.zeros((16,), dtype=np.float32)
                np.testing.assert_allclose(
                    agent.predict_q_values(sample_g, sample_p),
                    loaded.predict_q_values(sample_g, sample_p),
                    atol=1e-5,
                )

                fixed = MarioDDQNAgent(
                    AgentConfig(use_double_dqn=use_double, batch_size=1, burnin=1,
                                buffer_capacity=1, learn_every=1)
                )
                with torch.no_grad():
                    for network in (fixed.online_net, fixed.target_net):
                        for parameter in network.parameters():
                            parameter.zero_()
                    fixed.online_net.head[-1].bias[0] = 2
                    fixed.target_net.head[-1].bias[0] = 1
                    fixed.target_net.head[-1].bias[1] = 4
                fixed.cache(sample_g, sample_p, 2, 0, sample_g, sample_p, False)
                loss, _ = fixed.learn()
                expected = 0.5 * 0.99**2 if use_double else 0.99 * 4 - 0.5
                self.assertAlmostEqual(loss, expected, places=5)

    def test_training_loop_and_logger_outputs(self):
        with TemporaryDirectory() as directory:
            run_dir = train(
                algo="ddqn",
                episodes=3,
                batch_size=8,
                burnin=8,
                run_name="unit_smoke",
                output_root=directory,
                save_every=2,
                quiet=True,
            )
            self.assertTrue((run_dir / "best_model.pt").exists())
            self.assertTrue((run_dir / "latest_model.pt").exists())
            self.assertTrue((run_dir / "reward_curve.png").exists())
            self.assertTrue((run_dir / "max_x_curve.png").exists())
            self.assertTrue((run_dir / "loss_q_curve.png").exists())
            with (run_dir / "metrics.csv").open(encoding="utf-8") as fh:
                rows = list(csv.DictReader(fh))
            self.assertEqual(len(rows), 3)
            latest = run_dir / "latest_model.pt"
            train(episodes=1, resume=str(latest), run_name="unit_smoke",
                  output_root=directory, epsilon=0.25, quiet=True)
            with (run_dir / "metrics.csv").open(encoding="utf-8") as fh:
                rows = list(csv.DictReader(fh))
            self.assertEqual([int(row["episode"]) for row in rows], [1, 2, 3, 4])
            self.assertGreater(float(rows[-1]["fps"]), 0)
            self.assertAlmostEqual(float(rows[-1]["epsilon"]),
                                   0.25 * 0.99985 ** int(rows[-1]["steps"]), places=5)
            for invalid_epsilon in (-0.1, 1.5, float("nan")):
                with self.subTest(epsilon=invalid_epsilon), self.assertRaises(ValueError):
                    train(episodes=1, epsilon=invalid_epsilon)

            floor_run = train(episodes=1, resume=str(latest), run_name="epsilon_floor",
                              output_root=directory, epsilon=0, quiet=True)
            agent = MarioDDQNAgent.load_checkpoint(floor_run / "latest_model.pt")
            self.assertEqual(agent.epsilon, agent.config.epsilon_min)

            comp_png = MetricLogger.plot_comparison(
                [run_dir], ["Double DQN"], Path(directory) / "comparison.png"
            )
            self.assertTrue(comp_png.exists())

    def test_package_import_leaves_display_uninitialized(self):
        result = subprocess.run(
            [sys.executable, "-c",
             "import sys, rl; from rl import MarioObserver; "
             "assert 'data.setup' not in sys.modules and 'torch' not in sys.modules"],
            capture_output=True, text=True,
        )
        self.assertEqual(result.returncode, 0, result.stderr)

    def test_high_water_mark_reward_no_oscillation_exploit(self):
        cfg = RewardConfig(step_penalty=0.0, coin_bonus=0.0, enemy_kill_bonus=0.0, score_scale=0.0)
        env = MarioEnv(frame_skip=4, render_mode=False, reward_config=cfg)
        env.reset()
        # Move right then left then right back to same x: net reward after going back must be 0
        _, r_fwd, _, _, info1 = env.step(0)
        self.assertGreater(r_fwd, 0.0)
        _, r_back, _, _, _ = env.step(4)
        self.assertEqual(r_back, 0.0)
        _, r_retrace, _, _, info2 = env.step(0)
        if info2["max_x"] == info1["max_x"]:
            self.assertEqual(r_retrace, 0.0)

    def test_ppo_agent_update_and_checkpoint_roundtrip(self):
        from rl.ppo_agent import MarioPPOAgent, PPOConfig

        with TemporaryDirectory() as directory:
            cfg = PPOConfig(rollout_steps=16, mini_batch_size=8, ppo_epochs=2)
            agent = MarioPPOAgent(cfg, device="auto")
            for step in range(16):
                g = np.random.rand(4, 13, 16).astype(np.float32)
                p = np.random.rand(16).astype(np.float32)
                act, probs, logp, val = agent.act_with_value(g, p, eval_mode=False)
                self.assertEqual(probs.shape, (6,))
                self.assertAlmostEqual(float(probs.sum()), 1.0, places=5)
                agent.store(g, p, act, logp, 1.0, step == 15, val)
            loss, mean_v = agent.update(g, p, True)
            self.assertTrue(np.isfinite(loss) and np.isfinite(mean_v))

            ckpt = Path(directory) / "ppo_test.pt"
            agent.save_checkpoint(ckpt)
            loaded = MarioPPOAgent.load_checkpoint(ckpt, device="auto")
            sample_g = np.zeros((4, 13, 16), dtype=np.float32)
            sample_p = np.zeros((16,), dtype=np.float32)
            a1, p1 = agent.select_action(sample_g, sample_p, eval_mode=True)
            a2, p2 = loaded.select_action(sample_g, sample_p, eval_mode=True)
            self.assertEqual(a1, a2)
            np.testing.assert_allclose(p1, p2, atol=1e-5)

            run_dir = train(
                algo="ppo",
                episodes=2,
                reward_mode="master",
                run_name="ppo_unit_smoke",
                output_root=directory,
                save_every=2,
                quiet=True,
            )
            self.assertTrue((run_dir / "best_model.pt").exists())
            self.assertTrue((run_dir / "latest_model.pt").exists())

    def test_master_mode_speed_clamp_jump_cost_and_powerup_shaping(self):
        from data.components import powerups

        env = MarioEnv(frame_skip=4, render_mode=False, reward_config=RewardConfig.for_mode("master"))
        env.reset()
        # Speed clamp: sprinting for many steps must not exceed 8.0 px/frame
        for _ in range(15):
            _, _, _, _, info = env.step(1)
            self.assertLessEqual(abs(env.level.mario.x_vel), 8.0)

        # Jump energy cost: HIGH_JUMP in place costs more than RIGHT+RUN when progress is disabled
        cfg = RewardConfig.for_mode("master")
        cfg.progress_scale = 0.0
        cfg.step_penalty = 0.0
        cfg.score_scale = 0.0
        env2 = MarioEnv(frame_skip=4, render_mode=False, reward_config=cfg)
        env2.reset()
        _, r_run, _, _, _ = env2.step(1)
        env2.reset()
        _, r_hop, _, _, _ = env2.step(2)
        env2.reset()
        _, r_high, _, _, _ = env2.step(3)
        self.assertAlmostEqual(r_run, 0.0, places=5)
        self.assertAlmostEqual(r_hop, cfg.short_hop_penalty, places=5)
        self.assertAlmostEqual(r_high, cfg.high_jump_penalty, places=5)

        # Active powerup appears on Channel 3 and gives positive approach shaping when moving closer
        env2.reset()
        mushroom = powerups.Mushroom(env2.level.mario.rect.centerx + 160, env2.level.mario.rect.top)
        mushroom.state = c.SLIDE
        mushroom.direction = c.LEFT
        env2.level.powerup_group.add(mushroom)
        env2._prev_powerup_dist = env2._nearest_powerup_distance()
        (grid, phys), r_approach, _, _, info = env2.step(0)
        self.assertGreater(grid[3].sum(), 0.0)
        self.assertGreater(phys[12], 0.0)  # powerup_dx > 0 (ahead)
        self.assertGreater(r_approach, 0.0)
        self.assertIn("kills", info)
        self.assertIn("ate_mushroom", info)
        self.assertIn("boxes_opened", info)


if __name__ == "__main__":
    unittest.main()
