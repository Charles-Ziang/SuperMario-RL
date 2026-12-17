"""Game-level regression checks for V6. Use the shipped models without writing saves."""
import os
import unittest
from unittest.mock import patch

os.environ["SDL_VIDEODRIVER"] = "dummy"
os.environ["SDL_AUDIODRIVER"] = "dummy"
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import pygame as pg
import torch

from data import setup
from data.ai_controller import InGameAIController
from data.lookahead import SafetyPreview
from rl.evaluate_takeover import trial
from rl.takeover import V5, V6, checkpoint, environment


class TakeoverTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.threads = torch.get_num_threads()
        torch.set_num_threads(1)

    @classmethod
    def tearDownClass(cls):
        torch.set_num_threads(cls.threads)

    def game(self, level="level1"):
        env = environment(level)
        env.reset()
        ai = InGameAIController(checkpoint(level, V6), device="cpu")
        env.control.ai_controller = ai
        env.control.handle_hotkey(pg.K_TAB)
        self.assertTrue(ai.enabled and ai.enhanced)
        return env, ai

    def test_default_and_v5_opt_out(self):
        ai = InGameAIController()
        for level in V5:
            with patch.dict(os.environ, MARIO_AI_VERSION=""):
                self.assertEqual(ai._resolve_checkpoint(level), checkpoint(level, V6))
            with patch.dict(os.environ, MARIO_AI_VERSION="v5"):
                self.assertEqual(ai._resolve_checkpoint(level), checkpoint(level, V5))

    def test_no_tick_resume_and_manual_invalidation(self):
        env, ai = self.game()
        ctl = env.control
        ctl.step_frame({})
        macro = (ai._current_action, ai._frames_remaining, ai._frame_idx)
        self.assertGreater(ai._frames_remaining, 0)
        ctl.handle_hotkey(pg.K_TAB)
        ctl.handle_hotkey(pg.K_TAB)
        self.assertEqual((ai._current_action, ai._frames_remaining, ai._frame_idx), macro)
        ctl.handle_hotkey(pg.K_TAB)
        ctl.step_frame({pg.K_LEFT: True})
        ctl.handle_hotkey(pg.K_TAB)
        self.assertEqual(ai._frames_remaining, 0)
        self.assertIsNone(ai._preview)

    def test_preview_does_not_change_game_or_audio(self):
        env, ai = self.game()
        env.control.step_frame({})
        before = env.level.export_state()
        preview = SafetyPreview()
        with patch.object(setup, "AUDIO_ENABLED", True):
            sounds = setup.SFX
            preview.check(ai, env.level)
            self.assertTrue(setup.AUDIO_ENABLED)
            self.assertIs(setup.SFX, sounds)
        self.assertIsNotNone(preview.forecast)
        after = env.level.export_state()
        before.pop("saved_at")
        after.pop("saved_at")
        self.assertEqual(before, after)

    def test_both_worlds_clear_with_and_without_input(self):
        for name, frame in (("level1", 300), ("level2", 120)):
            with self.subTest(level=name):
                env, ai = self.game(name)
                clean = trial(env, "clean")
                self.assertEqual(clean["status"], "clear")
                restored = trial(env, "toggle", frame+24)
                self.assertEqual(restored["frames"], clean["frames"])
                self.assertEqual(restored["status"], "clear")
                result = trial(env, "right24", frame, "right", 24)
                self.assertEqual(result["status"], "clear")
                self.assertGreater(result["interventions"], 0)
                self.assertFalse(env.level.run_history.cheats_used)
