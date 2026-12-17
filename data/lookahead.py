"""Short-horizon safety checks for V6 using the game's own physics."""
from collections import deque
from contextlib import contextmanager
from copy import copy

from . import constants as c, setup, tools


@contextmanager
def _silent_simulation():
    # Simulations run synchronously on the Pygame thread, never across a yield.
    audio, sounds = setup.AUDIO_ENABLED, setup.SFX
    if audio:
        setup.AUDIO_ENABLED = False
        setup.SFX = dict.fromkeys(sounds, tools.SilentSound())
    try:
        yield
    finally:
        setup.AUDIO_ENABLED, setup.SFX = audio, sounds


def _signature(level):
    m = level.mario
    return (m.rect.x, m.rect.bottom, m.state, m.x_vel, m.y_vel, m.allow_jump,
            m.big, m.fire, m.invincible, len(level.enemy_group), len(level.shell_group))


def _trapped(level):
    """A narrow shaft with two high walls leaves no room for a running jump."""
    m = level.mario
    if m.state != c.FALL or m.y_vel <= 0 or m.rect.bottom < c.GROUND_HEIGHT - 110:
        return False
    walls = [s.rect for s in level.ground_step_pipe_group
             if s.rect.bottom >= c.GROUND_HEIGHT and s.rect.top < c.GROUND_HEIGHT - 150]
    return (any(0 <= m.rect.left - w.right < 70 for w in walls)
            and any(0 <= w.left - m.rect.right < 70 for w in walls))


class _Forecast:
    """Advance a detached level and controller. Only the read-only policy is shared."""

    def __init__(self, level, ai, snapshot):
        self.level = type(level)()
        self.level.startup(level.current_time, {c.RESTORE_SAVE_DATA: snapshot})
        self.ai = copy(ai)
        self.ai._preview = None
        self.ai._recent_x = ai._recent_x.copy()
        self.path = deque()
        self.finished = False
        self.unsafe = False

    def extend(self, frames):
        level = self.level
        for _ in range(frames):
            if self.finished:
                break
            keys = self.ai._policy_keys(level)
            level.update(None, tools._KeyOverrides(keys), level.current_time + 1000/60)
            self.ai.post_step(level)
            self.path.append(_signature(level))
            self.unsafe = (level.mario.dead or level.mario.rect.top > c.SCREEN_HEIGHT
                           or _trapped(level))
            self.finished = (self.unsafe or level.done or level.mario.in_castle
                             or level.flag.state in (c.SLIDE_DOWN, c.BOTTOM_OF_POLE))


class SafetyPreview:
    """Maintain one rolling forecast. Search alternatives only on an imminent death."""

    HORIZON = 56

    def __init__(self):
        self.forecast = None
        self.retry = 0

    def check(self, ai, level):
        m = level.mario
        if (m.state not in (c.WALK, c.STAND, c.JUMP, c.FALL) or m.dead
                or m.in_transition_state or ai._recovery_phase is not None):
            self.forecast = None
            return
        with _silent_simulation():
            try:
                self._advance(ai, level)
            except ValueError as error:
                # Some transient sprite states cannot round-trip through save files.
                if str(error) != "Invalid snapshot":
                    raise
                self.forecast = None

    def _advance(self, ai, level):
        f = self.forecast
        if not f or not f.path or f.path.popleft() != _signature(level):
            f = self.forecast = _Forecast(level, ai, level.export_state())
            self.retry = 0
        f.extend(min(8, self.HORIZON - len(f.path)))
        if not f.unsafe:
            return

        # Try one alternative per tick. Keep PPO in charge unless a branch
        # survives beyond the predicted collision and has room to continue.
        from rl.mario_env import MarioObserver
        actions = (3, 4, 1, 2, 5, 0)
        if self.retry >= len(actions):
            if len(f.path) > 28:
                return
            self.retry = 0
        action = actions[self.retry]
        self.retry += 1
        candidate = _Forecast(level, ai, level.export_state())
        candidate.ai.start_action(action)
        candidate.extend(max(48, len(f.path) + 18))
        if candidate.unsafe:
            return
        ai.last_grid, phys = MarioObserver.extract(level)
        model_act, ai.last_probs, _, ai.last_value = ai.agent.act_with_value(ai.last_grid, phys, eval_mode=True)
        ai.model_action = int(model_act)
        ai.start_action(action)
        ai.guarding = True
        ai.action_source = "guard"
        ai.record_intervention("安全干预", ai.model_action, action, ai.last_probs)
        ai.interventions += 1
        self.forecast = candidate
        self.retry = 0
