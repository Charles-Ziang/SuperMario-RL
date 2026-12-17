"""Unit tests for Phase 3: World 1-2 underground level, in-game AI autopilot, and cheat panel."""

import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
os.environ["SDL_VIDEODRIVER"] = "dummy"
os.environ["SDL_AUDIODRIVER"] = "dummy"

import pygame as pg

from data import constants as c, setup, tools
from data.ai_controller import InGameAIController
from data.save_manager import SaveManager
from data.states import level1, level2, load_screen, main_menu, results


class PhaseThreeTests(unittest.TestCase):
    def setUp(self):
        self.menu = main_menu.Menu()

    def test_level2_json_loading_tiles_and_save_roundtrip(self):
        lvl2 = level2.Level2()
        lvl2.startup(0.0, self.menu.persist.copy())
        self.assertEqual(lvl2.level_name, c.LEVEL2)
        self.assertGreater(len(lvl2.ground_group), 0)
        self.assertGreater(len(lvl2.pipe_group), 0)
        self.assertGreater(len(lvl2.brick_group), 0)
        self.assertGreater(len(lvl2.coin_box_group), 0)
        self.assertEqual(lvl2.flagpole_x, 6420)

        # Tile background lazily builds on blit_everything
        self.assertIsNone(lvl2.level)
        lvl2.blit_everything(setup.SCREEN)
        self.assertIsNotNone(lvl2.background)
        self.assertEqual(lvl2.background.get_size(), (7100, 600))

        # Save & cross-level load from main menu restores Level2 cleanly
        with TemporaryDirectory() as directory:
            mgr = SaveManager(Path(directory) / "saves")
            lvl2.mario.rect.x = 720
            lvl2.viewport.x = 400
            ok, msg, _ = mgr.save_slot(1, lvl2, setup.SCREEN)
            self.assertTrue(ok, msg)
            ok, msg, snap = mgr.load_slot(1)
            self.assertTrue(ok, msg)
            self.assertEqual(snap["level_name"], c.LEVEL2)

            menu = main_menu.Menu()
            menu.restore_from_slot(snap)
            self.assertEqual(menu.next, c.LEVEL2)
            self.assertEqual(menu.persist[c.CURRENT_LEVEL], c.LEVEL2)

            restored = level2.Level2()
            restored.startup(1000.0, menu.persist)
            self.assertEqual(restored.mario.rect.x, 720)
            self.assertEqual(restored.viewport.x, 400)

    def test_level1_to_level2_transition_and_menu_shortcut(self):
        lvl1 = level1.Level1()
        lvl1.startup(0.0, self.menu.persist.copy())
        lvl1.flag_timer = 100.0
        lvl1.current_time = 2500.0
        lvl1.end_game()
        self.assertTrue(lvl1.done)
        self.assertEqual(lvl1.next, c.LOAD_SCREEN)
        self.assertEqual(lvl1.persist[c.CURRENT_LEVEL], c.LEVEL2)

        loader = load_screen.LoadScreen()
        loader.startup(2500.0, lvl1.persist)
        self.assertEqual(loader.next, c.LEVEL2)

        # Pressing '2' on main menu jumps directly to World 1-2 via LoadScreen
        menu = main_menu.Menu()
        menu.get_event(pg.event.Event(pg.KEYDOWN, key=pg.K_2))
        self.assertTrue(menu.done)
        self.assertEqual(menu.game_info[c.CURRENT_LEVEL], c.LEVEL2)

    def test_slot_progress_and_overwrite_confirmation(self):
        level = level2.Level2()
        level.startup(0, self.menu.persist.copy())
        level.mario.rect.x = level.flagpole_x
        control = tools.Control(setup.ORIGINAL_CAPTION, virtual_time_mode=True)
        control.setup_states({c.LEVEL2: level}, c.LEVEL2)
        with TemporaryDirectory() as directory:
            control.save_manager = SaveManager(directory)
            control.update()
            control.handle_hotkey(pg.K_F6)
            entry = control.save_manager.list_slots()[0]
            self.assertEqual(entry["level_name"], c.LEVEL2)
            self.assertEqual(entry["progress"], 100)
            save = Path(directory) / "slot_1.json"
            preview = Path(directory) / "slot_1.png"
            original = (save.read_bytes(), preview.read_bytes())
            level.mario.rect.x = 700
            control.handle_hotkey(pg.K_F6)
            self.assertTrue(control.paused)
            control.handle_hotkey(pg.K_RETURN)
            self.assertFalse(control.paused)
            self.assertEqual((save.read_bytes(), preview.read_bytes()), original)
            control.handle_hotkey(pg.K_F6)
            control.handle_hotkey(pg.K_RIGHT)
            control.handle_hotkey(pg.K_RETURN)
            self.assertEqual(control.save_manager.load_slot(1)[2]["mario"]["x"], 700)

            save.write_text("{", encoding="utf-8")
            control.open_modal()
            control.run_modal_action("save")
            self.assertIsNotNone(control.overwrite_dialog)
            control.handle_hotkey(pg.K_ESCAPE)
            self.assertTrue(control.paused)
            self.assertIsNotNone(control.modal)
            self.assertEqual(save.read_text(encoding="utf-8"), "{")

    def test_run_history_survives_cross_level_save_and_controls_results(self):
        first, second = level1.Level1(), level2.Level2()
        first.startup(0, self.menu.persist.copy())
        control = tools.Control(setup.ORIGINAL_CAPTION, virtual_time_mode=True)
        control.setup_states({c.LEVEL1: first, c.LEVEL2: second, c.MAIN_MENU: self.menu,
                              c.LOAD_SCREEN: load_screen.LoadScreen(), c.RESULTS: results.Results()},
                             c.LEVEL1)
        control.handle_cheat_key(pg.K_1)
        control.handle_cheat_key(pg.K_1)
        first.run_history.ai_used = True
        first.current_time, first.flag_timer = 2500, 100
        first.end_game()
        second.startup(2500, first.persist)
        second.mario.rect.x = 720

        with TemporaryDirectory() as directory:
            manager = SaveManager(directory)
            control.save_manager = manager
            self.assertTrue(manager.save_slot(1, second)[0])
            # Preserve a playable 1-1 snapshot to exercise the reverse route.
            first.startup(0, self.menu.persist.copy())
            first.mario.rect.x = 480
            self.assertTrue(manager.save_slot(2, first)[0])
            control.handle_cheat_key(pg.K_3)
            control.handle_hotkey(pg.K_F9)
            control.step_frame()
            self.assertEqual(control.state_name, c.LEVEL2)
            self.assertEqual(second.mario.rect.x, 720)
            self.assertFalse(any(control.cheats.values()))
            self.assertTrue(second.run_history.ai_used and second.run_history.cheats_used)

            control.load_from_slot(2)
            control.step_frame()
            self.assertEqual(control.state_name, c.LEVEL1)
            self.assertEqual(first.mario.rect.x, 480)
            control.load_from_slot(1)
            control.step_frame()
            self.assertEqual(control.state_name, c.LEVEL2)

            second.current_time, second.flag_timer = 2500, 100
            second.end_game()
            control.step_frame(render=True)
            self.assertEqual(control.state_name, c.RESULTS)
            self.assertEqual(second.run_history.title, "两关通关")
            control.state.get_event(pg.event.Event(pg.KEYDOWN, key=pg.K_ESCAPE))
            control.step_frame()
            self.assertEqual(control.state_name, c.MAIN_MENU)
            control.cheats["god_mode"] = True
            self.menu.get_event(pg.event.Event(pg.KEYDOWN, key=pg.K_2))
            control.step_frame()
            self.assertEqual(control.state_name, c.LOAD_SCREEN)
            self.assertFalse(any(control.cheats.values()))
            self.assertEqual(self.menu.persist[c.RUN_HISTORY].cleared_levels, [])

            save = Path(directory) / "slot_1.json"
            old = json.loads(save.read_text(encoding="utf-8"))
            del old["run_history"], old["flagpole_x"]
            save.write_text(json.dumps(old), encoding="utf-8")
            control.setup_states(control.state_dict, c.LEVEL1)
            control.handle_hotkey(pg.K_F9)
            control.step_frame()
            self.assertIsNone(second.run_history.ai_used)
            self.assertIsNone(second.run_history.cheats_used)
            second.current_time, second.flag_timer = 2500, 100
            second.end_game()
            self.assertEqual(second.run_history.title, "关卡通关")
            self.assertEqual(second.run_history.cleared_levels, [c.LEVEL2])
            second.run_history.cleared_levels.insert(0, c.LEVEL1)
            second.run_history.warped = True
            self.assertEqual(second.run_history.title, "关卡通关")

    def test_ingame_ai_autopilot_tab_toggle_and_hud(self):
        ckpt = Path(setup.PROJECT_ROOT) / "rl_runs" / "ppo_v5_l1_robust" / "best_model.pt"
        if not ckpt.exists():
            self.skipTest("ppo_v5_l1_robust checkpoint not present")

        lvl1 = level1.Level1()
        lvl1.startup(0.0, self.menu.persist.copy())
        control = tools.Control(setup.ORIGINAL_CAPTION, virtual_time_mode=True)
        control.setup_states({c.LEVEL1: lvl1, c.LEVEL2: level2.Level2(), c.MAIN_MENU: self.menu}, c.LEVEL1)
        control.ai_controller = InGameAIController(checkpoint_path=ckpt)

        self.assertFalse(control.ai_controller.enabled)
        control.handle_hotkey(pg.K_TAB)
        self.assertTrue(control.ai_controller.enabled)

        start_x = lvl1.mario.rect.x
        for _ in range(25):
            control.step_frame(render=True)
        self.assertGreater(lvl1.mario.rect.x, start_x)
        self.assertIsNotNone(control.ai_controller.last_grid)
        self.assertEqual(control.ai_controller.last_grid.shape, (4, 13, 16))
        self.assertEqual(control.ai_controller.last_probs.shape, (6,))

        control.handle_hotkey(pg.K_TAB)
        self.assertFalse(control.ai_controller.enabled)
        self.assertTrue(lvl1.run_history.ai_used)

    def test_developer_cheat_panel_features(self):
        lvl1 = level1.Level1()
        lvl1.startup(0.0, self.menu.persist.copy())
        lvl2 = level2.Level2()
        control = tools.Control(setup.ORIGINAL_CAPTION, virtual_time_mode=True)
        control.setup_states({c.LEVEL1: lvl1, c.LEVEL2: lvl2, c.MAIN_MENU: self.menu}, c.LEVEL1)

        # Open cheat panel with C
        control.handle_hotkey(pg.K_c)
        self.assertTrue(control.show_cheat_panel)

        # 1: God Mode
        control.handle_hotkey(pg.K_1)
        self.assertTrue(control.cheats["god_mode"])
        control.step_frame(render=True)
        self.assertTrue(lvl1.mario.invincible)

        # 2: Fire Mario
        control.handle_hotkey(pg.K_2)
        self.assertTrue(lvl1.mario.big)
        self.assertTrue(lvl1.mario.fire)

        # 3: Air Jump
        control.handle_hotkey(pg.K_3)
        self.assertTrue(control.cheats["air_jump"])
        lvl1.mario.state = c.FALL
        lvl1.mario.y_vel = 4.0
        control.step_frame({pg.K_SPACE: True}, render=True)
        self.assertLess(lvl1.mario.y_vel, 0.0)

        # 4: Level warp 1-1 -> 1-2
        control.handle_hotkey(pg.K_4)
        control.step_frame(render=True)
        self.assertEqual(control.state_name, c.LEVEL2)

    def test_ui_review_help_pause_ai_demo_and_results_replay(self):
        from data.ai_controller import format_prob

        self.assertEqual(format_prob(0.0), "0%")
        self.assertEqual(format_prob(0.0035), "<1%")
        self.assertEqual(format_prob(1.0), "100%")

        # 01 & 02: Help pauses game, blocks state-changing hotkeys, preserves AI/cheat flags, and ignores H in pause modal
        lvl1 = level1.Level1()
        lvl1.startup(0.0, self.menu.persist.copy())
        control = tools.Control(setup.ORIGINAL_CAPTION, virtual_time_mode=True)
        control.setup_states(
            {c.MAIN_MENU: self.menu, c.LOAD_SCREEN: load_screen.LoadScreen(),
             c.LEVEL1: lvl1, c.LEVEL2: level2.Level2(), c.RESULTS: results.Results()},
            c.LEVEL1,
        )
        control.handle_hotkey(pg.K_c)
        self.assertTrue(control.show_cheat_panel)
        start_x = lvl1.mario.rect.x
        control.handle_hotkey(pg.K_h)
        self.assertTrue(control.overlay.show_hints)
        self.assertTrue(control.paused and control.help_paused)
        paused_time = control.virtual_time_ms
        # Hotkeys blocked during help
        control.handle_hotkey(pg.K_c)
        self.assertTrue(control.show_cheat_panel)
        control.step_frame({pg.K_RIGHT: True}, render=True)
        self.assertEqual(control.virtual_time_ms, paused_time)
        self.assertEqual(lvl1.mario.rect.x, start_x)
        # Esc closes help and resumes
        control.handle_hotkey(pg.K_ESCAPE)
        self.assertFalse(control.overlay.show_hints)
        self.assertFalse(control.paused)
        self.assertTrue(control.show_cheat_panel)
        # Pressing H inside pause modal must not open help
        control.open_modal()
        control.handle_hotkey(pg.K_h)
        self.assertFalse(control.overlay.show_hints)
        control.close_modal()
        self.assertFalse(control.overlay.show_hints)

        # 08: V cycles 0 -> 1 -> 2 -> 0
        self.assertEqual(control.overlay.ai_detail_mode, 0)
        self.assertEqual(control.overlay.cycle_ai_details(), 1)
        self.assertEqual(control.overlay.cycle_ai_details(), 2)
        self.assertEqual(control.overlay.cycle_ai_details(), 0)

        # 06: Main Menu AI AUTO PLAY sets AUTO_AI=True; 1 PLAYER GAME resets AUTO_AI=False
        menu = main_menu.Menu()
        menu.get_event(pg.event.Event(pg.KEYDOWN, key=pg.K_DOWN))
        self.assertEqual(menu.cursor.state, c.AI_DEMO)
        menu.get_event(pg.event.Event(pg.KEYDOWN, key=pg.K_RETURN))
        self.assertTrue(menu.done)
        self.assertTrue(menu.game_info[c.AUTO_AI])

        # 07: Results roll-up skip and Play Again reset
        res = results.Results()
        persist = self.menu.persist.copy()
        persist[c.SCORE] = 1500
        persist[c.COIN_TOTAL] = 8
        persist[c.LIVES] = 2
        persist[c.RUN_HISTORY] = lvl1.run_history
        res.startup(0.0, persist)
        self.assertFalse(res.score_settled)
        res.get_event(pg.event.Event(pg.KEYDOWN, key=pg.K_RETURN))
        self.assertTrue(res.score_settled)
        self.assertEqual(res.displayed_score, 1500)
        self.assertFalse(res.done)
        res.get_event(pg.event.Event(pg.KEYDOWN, key=pg.K_RETURN))
        self.assertTrue(res.done)
        self.assertEqual(res.next, c.LOAD_SCREEN)
        self.assertEqual(res.persist[c.SCORE], 0)
        self.assertEqual(res.persist[c.LIVES], 3)


if __name__ == "__main__":
    unittest.main()
