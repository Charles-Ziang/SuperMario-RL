import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

os.environ["SDL_VIDEODRIVER"] = "dummy"
os.environ["SDL_AUDIODRIVER"] = "dummy"

import pygame as pg

from data import constants as c, setup, tools
from data.components import enemies, powerups
from data.save_manager import SaveManager
from data.screenshot_manager import ScreenshotManager
from data.states import level1, main_menu


class PhaseOneTests(unittest.TestCase):
    def setUp(self):
        self.menu = main_menu.Menu()
        self.level = level1.Level1()
        self.level.startup(0, self.menu.persist.copy())

    def test_dual_mode_virtual_clock(self):
        control = tools.Control(setup.ORIGINAL_CAPTION, virtual_time_mode=True)
        control.setup_states({c.LEVEL1: self.level}, c.LEVEL1)
        initial = self.level.overhead_info_display.time
        with patch.object(self.level, "blit_everything") as draw:
            for _ in range(600):
                control.step_frame()
            draw.assert_not_called()
        self.assertAlmostEqual(control.virtual_time_ms, 10000)
        self.assertEqual(self.level.overhead_info_display.time, initial - 25)

    def test_screenshot_capture_and_error_handling(self):
        with TemporaryDirectory() as directory:
            manager = ScreenshotManager(directory)
            success, message, path = manager.capture(setup.SCREEN)
            self.assertTrue(success, message)
            self.assertEqual(pg.image.load(path).get_size(), c.SCREEN_SIZE)
            self.assertNotEqual(path, manager.capture(setup.SCREEN)[2])
            self.assertFalse(ScreenshotManager(path).capture(setup.SCREEN)[0])

    def test_save_and_load_roundtrip(self):
        level = self.level
        level.mario.rect.x = 515
        level.mario.big = level.mario.fire = True
        level.mario.x_vel = 2.5
        level.brick_group.sprites()[0].kill()
        box = level.coin_box_group.sprites()[0]
        box.start_bump(level.moving_score_list)
        level.check_points_check()
        self.assertTrue(level.enemy_group)
        level.game_info[c.SCORE] = 750
        level.overhead_info_display.time = 342
        expected = level.export_state()
        with TemporaryDirectory() as directory:
            manager = SaveManager(directory)
            success, message, _ = manager.save_slot(2, level, setup.SCREEN)
            self.assertTrue(success, message)
            level.mario.rect.x = 300
            level.game_info[c.SCORE] = 0
            success, message, snapshot = manager.load_slot(2)
            self.assertTrue(success, message)
            level.import_state(snapshot)
            actual = level.export_state()
            self.assertEqual({**actual, "saved_at": expected["saved_at"]}, expected)
            self.assertEqual(level.mario.rect.x, 515)
            self.assertTrue(level.mario.fire)
            self.assertEqual(len(level.brick_group), 30)
            self.assertEqual(level.coin_box_group.sprites()[0].state, c.BUMPED)
            self.assertEqual(len(level.enemy_group), 1)
            self.assertEqual(manager.list_slots()[1]["thumbnail"].get_size(), (160, 120))

    def test_corrupted_and_empty_save_robustness(self):
        with TemporaryDirectory() as directory:
            manager = SaveManager(directory)
            self.assertEqual(manager.load_slot(1)[::2], (False, None))
            path = Path(directory) / "slot_1.json"
            path.write_text("{", encoding="utf-8")
            self.assertEqual(manager.load_slot(1)[::2], (False, None))
            snapshot = self.level.export_state()
            snapshot["mario"]["x"] = "bad"
            path.write_text(json.dumps(snapshot), encoding="utf-8")
            self.assertEqual(manager.load_slot(1)[::2], (False, None))
            self.assertEqual(manager.list_slots()[0]["status"], "invalid")

    def test_restore_rebases_timers_and_preserves_active_entities(self):
        level = self.level
        level.current_time = 8000
        level.overhead_info_display.current_time = 7750
        level.mario.state = c.BIG_TO_FIRE
        level.mario.in_transition_state = True
        level.state = level.game_info[c.LEVEL_STATE] = c.FROZEN
        level.mario.invincible = True
        level.mario.invincible_start_timer = 5000
        level.mario.hurt_invincible = True
        level.mario.hurt_invisible_timer2 = 7600
        shell = enemies.Koopa(x=240, direction=c.RIGHT)
        shell.state, shell.x_vel = c.SHELL_SLIDE, 10
        shell.jumped_on()
        shell.x_vel = 10
        level.shell_group.add(shell)
        level.powerup_group.add(powerups.FireBall(200, 440, True),
                                powerups.LifeMushroom(270, 360), powerups.Star(320, 360))

        snapshot = level.export_state()
        restored = level1.Level1()
        restored.startup(1000, {**self.menu.persist, c.RESTORE_SAVE_DATA: snapshot})
        self.assertEqual(restored.state, c.NOT_FROZEN)
        self.assertTrue(restored.mario.fire)
        self.assertEqual(restored.mario.invincible_start_timer, -2000)
        self.assertEqual(restored.mario.hurt_invisible_timer2, 600)
        self.assertEqual(restored.overhead_info_display.current_time, 750)
        self.assertEqual(restored.shell_group.sprites()[0].state, c.SHELL_SLIDE)
        self.assertEqual(restored.shell_group.sprites()[0].x_vel, 10)
        self.assertEqual([item.name for item in restored.powerup_group],
                         [c.FIREBALL, c.LIFE_MUSHROOM, c.STAR])
        self.assertNotIn(c.RESTORE_SAVE_DATA, restored.persist)

    def test_pause_screenshot_and_title_menu_load(self):
        control = tools.Control(setup.ORIGINAL_CAPTION, virtual_time_mode=True)
        control.setup_states({c.LEVEL1: self.level, c.MAIN_MENU: self.menu}, c.LEVEL1)
        with TemporaryDirectory() as directory:
            control.save_manager = SaveManager(Path(directory) / "saves")
            control.screenshot_manager = ScreenshotManager(Path(directory) / "screenshots")

            def press(key, mod=0):
                pg.event.post(pg.event.Event(pg.KEYDOWN, key=key, mod=mod))
                control.event_loop()

            control.step_frame(render=True)
            clean = pg.image.tobytes(control.clean_frame_surface, "RGB")
            press(pg.K_ESCAPE)
            press(pg.K_DOWN)
            self.assertEqual(control.modal.actions[control.modal.action_index][0], "resume")
            control.run_modal_action("save")
            self.assertEqual(control.active_slot, 2)
            paused_at = control.virtual_time_ms
            saved_x = self.level.mario.rect.x
            control.step_frame({pg.K_RIGHT: True}, render=True)
            self.assertEqual(control.virtual_time_ms, paused_at)
            window = pg.image.tobytes(control.screen, "RGB")
            self.assertNotEqual(window, clean)
            press(pg.K_F12)
            folder = Path(directory) / "screenshots"
            screenshot = next(folder.glob("*.png"))
            self.assertEqual(pg.image.tobytes(pg.image.load(str(screenshot)), "RGB"), window)
            press(pg.K_F12, pg.KMOD_SHIFT)
            pure = next(path for path in folder.glob("*.png") if path != screenshot)
            self.assertEqual(pg.image.tobytes(pg.image.load(str(pure)), "RGB"), clean)
            control.run_modal_action("menu")
            control.step_frame(render=True)
            self.assertEqual(control.state_name, c.MAIN_MENU)

            press(pg.K_DOWN)
            press(pg.K_DOWN)
            press(pg.K_RETURN)
            self.assertTrue(control.modal.load_only)
            press(pg.K_DOWN)
            press(pg.K_RETURN)
            self.assertFalse(control.overlay.toast[0])
            press(pg.K_UP)
            self.level.mario.rect.x = saved_x + 200
            press(pg.K_RETURN)
            control.step_frame(render=True)
            self.assertEqual(control.state_name, c.LEVEL1)
            self.assertEqual(self.level.mario.rect.x, saved_x)
            self.assertIsNone(control.modal)

    def test_jump_keys_space_up_and_a(self):
        for jump_key in (pg.K_a, pg.K_SPACE, pg.K_UP):
            level = level1.Level1()
            level.startup(0, self.menu.persist.copy())
            control = tools.Control(setup.ORIGINAL_CAPTION, virtual_time_mode=True)
            control.setup_states({c.LEVEL1: level}, c.LEVEL1)
            start_y = level.mario.rect.y
            control.step_frame({jump_key: True})
            control.step_frame({jump_key: True})
            self.assertLess(level.mario.rect.y, start_y)
            self.assertEqual(level.mario.state, c.JUMP)


if __name__ == "__main__":
    unittest.main()
