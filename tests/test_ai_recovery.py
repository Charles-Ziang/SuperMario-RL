"""Regression tests for enabling autopilot while pressed against a tall pipe."""

import os
import unittest

os.environ["SDL_VIDEODRIVER"] = "dummy"
os.environ["SDL_AUDIODRIVER"] = "dummy"

import numpy as np
import pygame as pg

from data import constants as c, setup, tools
from data.components.collider import Collider
from data.states import level1, main_menu
from rl.mario_env import ACTION_NAMES


class AlwaysJumpAgent:
    """Reproduce the policy's repeated forward jumps without model randomness."""

    def act_with_value(self, grid, phys, eval_mode=False):
        return 3, np.array([0., 0., 0., 1., 0., 0.]), 0., 0.


class AIRecoveryTests(unittest.TestCase):
    def make_control(self, pipe_index=2):
        level = level1.Level1()
        level.startup(0., main_menu.Menu().persist.copy())
        level.enemy_group.empty()
        pipe = list(level.pipe_group)[pipe_index]
        mario = level.mario
        mario.rect.bottom = c.GROUND_HEIGHT
        mario.rect.right = pipe.rect.left
        mario.x_vel = mario.y_vel = 0.
        mario.state = c.STAND
        level.viewport.x = mario.rect.x - 300
        control = tools.Control(setup.ORIGINAL_CAPTION, virtual_time_mode=True)
        control.setup_states({c.LEVEL1: level}, c.LEVEL1)
        ai = control.ai_controller
        ai.agent = AlwaysJumpAgent()
        ai._agents[c.LEVEL1] = (ai.agent, True, "TEST")
        ai.action_names = ACTION_NAMES
        control.handle_hotkey(pg.K_TAB)
        return control, level, pipe

    def test_midlevel_takeover_backs_up_and_clears_tall_pipes(self):
        for pipe_index, room in ((2, 300), (3, 300), (2, 110)):
            with self.subTest(pipe_index=pipe_index, retreat_room=room):
                control, level, pipe = self.make_control(pipe_index)
                start_x = min_x = level.mario.rect.x
                level.viewport.left = start_x - room
                for _ in range(420):
                    control.step_frame(render=False)
                    min_x = min(min_x, level.mario.rect.x)
                    if level.mario.rect.left >= pipe.rect.right or level.mario.dead:
                        break
                self.assertFalse(level.mario.dead)
                self.assertLess(min_x, start_x - 60, "AI must create room for a run-up")
                self.assertGreaterEqual(level.mario.rect.left, pipe.rect.right)

    def prime_stall(self, control, level):
        ai = control.ai_controller
        ai._current_action = 3
        ai._recent_x.extend([level.mario.rect.x] * 90)
        return ai

    def test_does_not_back_up_towards_pit_enemy_or_camera_edge(self):
        for hazard in ("pit", "enemy", "camera"):
            with self.subTest(hazard=hazard):
                control, level, _ = self.make_control()
                mario = level.mario
                if hazard == "pit":
                    level.ground_step_pipe_group.remove(*level.ground_group)
                    floor = Collider(mario.rect.left - 72, c.GROUND_HEIGHT, 1000, 60)
                    level.ground_step_pipe_group.add(floor)
                elif hazard == "enemy":
                    level.enemy_group.add(Collider(mario.rect.left - 50, mario.rect.top, 30, 40))
                else:
                    level.viewport.left = mario.rect.left - 40
                ai = self.prime_stall(control, level)
                self.assertIsNone(ai._recovery_keys(level))
                self.assertIsNone(ai._recovery_phase)

    def test_new_hazard_interrupts_retreat_and_tab_resets_recovery(self):
        control, level, _ = self.make_control()
        ai = self.prime_stall(control, level)
        self.assertTrue(ai._recovery_keys(level).get(pg.K_LEFT))
        level.enemy_group.add(Collider(level.mario.rect.left - 25, level.mario.rect.top, 20, 40))
        self.assertIsNone(ai._recovery_keys(level))
        self.assertIsNone(ai._recovery_phase)
        level.enemy_group.empty()
        ai._recovery_cooldown = 0
        self.prime_stall(control, level)
        self.assertTrue(ai._recovery_keys(level).get(pg.K_LEFT))
        control.handle_hotkey(pg.K_TAB)
        self.assertFalse(ai.enabled)
        self.assertIsNone(ai._recovery_phase)
        self.assertEqual(len(ai._recent_x), 0)
        control.handle_hotkey(pg.K_TAB)
        self.assertTrue(ai.enabled)
        self.assertIsNone(ai._recovery_phase)

    def test_normal_forward_motion_does_not_trigger_retreat(self):
        control, level, _ = self.make_control()
        level.mario.rect.x = 110
        level.viewport.x = 0
        for _ in range(100):
            control.step_frame(render=False)
            self.assertIsNone(control.ai_controller._recovery_phase)
        self.assertGreater(level.mario.rect.x, 110)


if __name__ == "__main__":
    unittest.main()
