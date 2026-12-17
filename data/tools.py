__author__ = 'justinarmstrong'

import os
from collections.abc import Mapping
import pygame as pg
from . import constants as c

keybinding = {
    'action':pg.K_s,
    'jump':pg.K_a,
    'left':pg.K_LEFT,
    'right':pg.K_RIGHT,
    'down':pg.K_DOWN
}

keybindings = {
    'action': (pg.K_s, pg.K_LSHIFT, pg.K_RSHIFT),
    'jump': (pg.K_a, pg.K_SPACE, pg.K_UP),
    'left': (pg.K_LEFT,),
    'right': (pg.K_RIGHT,),
    'down': (pg.K_DOWN,),
}


def is_pressed(keys, action):
    """Return True if any key bound to action is currently pressed."""
    return any(keys[key] for key in keybindings.get(action, (keybinding[action],)))

class Control(object):
    """Control class for entire project. Contains the game loop, and contains
    the event_loop which passes events to States as needed. Logic for flipping
    states is also found here."""
    def __init__(self, caption, virtual_time_mode=False):
        from . import setup
        from .ai_controller import InGameAIController
        from .components.ui_overlay import UIOverlay
        from .save_manager import SaveManager
        from .screenshot_manager import ScreenshotManager

        self.screen = pg.display.get_surface()
        self.done = False
        self.clock = pg.time.Clock()
        self.caption = caption
        self.fps = 60
        self.show_fps = False
        self.current_time = 0.0
        self.virtual_time_mode = virtual_time_mode
        self.virtual_time_ms = 0.0
        self.virtual_frame = 0
        self.paused = False
        self.paused_duration = 0
        self.restored_this_frame = False
        self.keys = pg.key.get_pressed()
        self.state_dict = {}
        self.state_name = None
        self.state = None
        self.clean_frame_surface = self.screen.copy()
        self.save_manager = SaveManager(setup.SAVES_DIR)
        self.screenshot_manager = ScreenshotManager(setup.SCREENSHOTS_DIR)
        self.overlay = UIOverlay()
        self.modal = None
        self.overwrite_dialog = None
        self.help_paused = False
        self.active_slot = 1
        self.ai_controller = InGameAIController()
        self.cheats = {"god_mode": False, "air_jump": False}
        self.show_cheat_panel = False

    def is_gameplay_state(self):
        return self.state_name in (c.LEVEL1, c.LEVEL2)

    def apply_cheats(self):
        if not self.is_gameplay_state() or not hasattr(self.state, "mario"):
            return
        mario = self.state.mario
        if self.cheats["god_mode"] and not mario.dead:
            mario.invincible = True
            mario.invincible_start_timer = self.current_time
            mario.losing_invincibility = False
        if self.cheats["air_jump"] and not mario.dead:
            mario.allow_jump = True

    def grant_fire_mario(self):
        if not self.is_gameplay_state() or not hasattr(self.state, "mario"):
            return
        mario = self.state.mario
        bottom = mario.rect.bottom
        x = mario.rect.x
        mario.big = True
        mario.fire = True
        mario.in_transition_state = False
        mario.right_frames = mario.right_fire_frames
        mario.left_frames = mario.left_fire_frames
        mario.image = mario.right_frames[0] if mario.facing_right else mario.left_frames[0]
        mario.rect = mario.image.get_rect(x=x, bottom=bottom)

    def setup_states(self, state_dict, start_state):
        self.state_dict = state_dict
        self.state_name = start_state
        self.state = self.state_dict[self.state_name]

    def update(self, render=True):
        if not self.virtual_time_mode and not self.paused:
            self.current_time = pg.time.get_ticks() - self.paused_duration
        if self.state.quit:
            self.done = True
            return
        if self.paused:
            if render:
                self.draw_overlays()
            return
        if self.state.done and not self.restored_this_frame:
            self.flip_state()
        surface = self.screen if render else None
        if self.restored_this_frame:
            if render:
                self.state.blit_everything(surface)
            self.restored_this_frame = False
        else:
            active_keys = self.keys
            used_ai = False
            if self.is_gameplay_state():
                self.apply_cheats()
                if not self.ai_controller.enabled:
                    self.ai_controller.manual_frame()
                if self.ai_controller.enabled:
                    active_keys = _KeyOverrides(self.ai_controller.next_keys(self.state))
                    used_ai = True
                    self.state.run_history.ai_used = True
                elif (
                    self.cheats["air_jump"]
                    and is_pressed(active_keys, "jump")
                    and self.state.mario.state in (c.JUMP, c.FALL)
                    and self.state.mario.y_vel > -2.0
                ):
                    self.state.mario.y_vel = -10.5
                    self.state.mario.state = c.JUMP
            self.state.update(surface, active_keys, self.current_time)
            if used_ai:
                self.ai_controller.post_step(self.state)
        if render:
            self.clean_frame_surface.blit(surface, (0, 0))
            self.draw_overlays()

    def step_frame(self, override_keys=None, render=False):
        """Advance one simulation frame without polling events or waiting for the display."""
        if self.virtual_time_mode and not self.paused:
            self.virtual_frame += 1
            self.virtual_time_ms = self.virtual_frame * 1000.0 / 60
            self.current_time = self.virtual_time_ms
        live_keys = self.keys
        if isinstance(override_keys, Mapping):
            self.keys = _KeyOverrides(override_keys)
        elif override_keys is not None:
            self.keys = override_keys
        try:
            self.update(render)
        finally:
            self.keys = live_keys
        if render:
            pg.display.flip()

    def flip_state(self):
        previous, self.state_name = self.state_name, self.state.next
        persist = self.state.cleanup()
        self.restored_this_frame = c.RESTORE_SAVE_DATA in persist
        self.state = self.state_dict[self.state_name]
        self.state.startup(self.current_time, persist)
        self.state.previous = previous
        self.ai_controller.reset_macro()
        if previous == c.MAIN_MENU and not self.restored_this_frame:
            self.reset_cheats()
        if self.state_name in (c.MAIN_MENU, c.RESULTS):
            self.ai_controller.enabled = False
            self.show_cheat_panel = False
            self.close_help()
        elif self.is_gameplay_state() and persist.pop(c.AUTO_AI, False):
            ok, msg = self.ai_controller.toggle(self.state_name)
            if ok and self.ai_controller.enabled:
                self.state.run_history.ai_used = True
            self.overlay.notify(ok, msg)


    def event_loop(self):
        for event in pg.event.get():
            if event.type == pg.QUIT:
                self.done = True
                return
            elif event.type == pg.KEYDOWN:
                self.keys = pg.key.get_pressed()
                if self.handle_hotkey(event.key, getattr(event, "mod", 0)):
                    continue
            elif event.type == pg.KEYUP:
                self.keys = pg.key.get_pressed()
            self.state.get_event(event)
            if self.state_name == c.MAIN_MENU and self.state.load_requested:
                self.state.load_requested = False
                self.open_modal(load_only=True)
        self.keys = pg.key.get_pressed()

    def _pause_game(self):
        from . import setup

        if not self.paused:
            self.paused = True
            if setup.AUDIO_ENABLED:
                pg.mixer.pause()
                pg.mixer.music.pause()

    def _resume_game(self):
        from . import setup

        if self.paused:
            if not self.virtual_time_mode:
                self.paused_duration = pg.time.get_ticks() - self.current_time
            self.paused = False
            if setup.AUDIO_ENABLED:
                pg.mixer.unpause()
                pg.mixer.music.unpause()

    def open_help(self):
        if self.overlay.show_hints:
            return
        self.overlay.show_hints = True
        if not self.paused:
            self._pause_game()
            self.help_paused = True

    def close_help(self):
        if not self.overlay.show_hints:
            return
        self.overlay.show_hints = False
        if self.help_paused:
            self.help_paused = False
            if self.modal is None and self.overwrite_dialog is None:
                self._resume_game()

    def handle_hotkey(self, key, mod=0):
        if key == pg.K_F5:
            self.toggle_show_fps(key)
        elif key == pg.K_F12:
            self.capture(clean=bool(mod & pg.KMOD_SHIFT))
        elif self.overwrite_dialog is not None:
            decision = self.overwrite_dialog.handle_key(key)
            if decision is not None:
                self.finish_overwrite(decision)
        elif self.modal is not None:
            self.run_modal_action(self.modal.handle_key(key))
        elif self.is_gameplay_state() and self.overlay.show_hints:
            if key in (pg.K_h, pg.K_ESCAPE):
                self.close_help()
            return True
        elif self.is_gameplay_state() and key == pg.K_h:
            self.open_help()
        elif self.is_gameplay_state() and key == pg.K_F6:
            self.run_modal_action("save")
        elif self.is_gameplay_state() and key == pg.K_F9:
            self.run_modal_action("load")
        elif self.is_gameplay_state() and key == pg.K_TAB:
            ok, msg = self.ai_controller.toggle(self.state_name)
            if ok and self.ai_controller.enabled:
                self.state.run_history.ai_used = True
            self.overlay.notify(ok, msg)
        elif self.is_gameplay_state() and key == pg.K_v and self.ai_controller.enabled:
            self.overlay.cycle_ai_details()
        elif self.is_gameplay_state() and key == pg.K_c:
            self.show_cheat_panel = not self.show_cheat_panel
        elif self.is_gameplay_state() and self.show_cheat_panel and key in (pg.K_1, pg.K_2, pg.K_3, pg.K_4):
            self.handle_cheat_key(key)
        elif self.is_gameplay_state() and key in (pg.K_ESCAPE, pg.K_p):
            self.open_modal()
        else:
            return False
        return True

    def handle_cheat_key(self, key):
        if key == pg.K_1:
            self.cheats["god_mode"] = not self.cheats["god_mode"]
            if self.cheats["god_mode"]:
                self.state.run_history.cheats_used = True
            if not self.cheats["god_mode"] and hasattr(self.state, "mario"):
                self.state.mario.invincible = False
            self.overlay.notify(True, "无敌金身已开启" if self.cheats["god_mode"] else "无敌金身已关闭")
        elif key == pg.K_2:
            self.grant_fire_mario()
            self.state.run_history.cheats_used = True
            self.overlay.notify(True, "已变身火力马里奥 (按 S/Shift 发射火球)")
        elif key == pg.K_3:
            self.cheats["air_jump"] = not self.cheats["air_jump"]
            if self.cheats["air_jump"]:
                self.state.run_history.cheats_used = True
            self.overlay.notify(True, "空中无限连跳已开启" if self.cheats["air_jump"] else "空中无限连跳已关闭")
        elif key == pg.K_4:
            target = c.LEVEL2 if self.state_name == c.LEVEL1 else c.LEVEL1
            if target in self.state_dict:
                self.state.run_history.cheats_used = True
                self.state.run_history.warped = True
                self.state.persist[c.CURRENT_LEVEL] = target
                self.state.persist[c.CAMERA_START_X] = 0
                self.state.next = target
                self.state.done = True
                label = "World 1-2 地下关" if target == c.LEVEL2 else "World 1-1"
                self.overlay.notify(True, f"正在跳转至 {label}")

    def reset_cheats(self):
        self.cheats = {"god_mode": False, "air_jump": False}
        self.show_cheat_panel = False

    def pause_game(self):
        from . import setup

        if not self.paused:
            self.paused = True
            if setup.AUDIO_ENABLED:
                pg.mixer.pause()
                pg.mixer.music.pause()

    def open_modal(self, load_only=False):
        from .components.ui_overlay import SaveLoadModal

        if not load_only:
            self.pause_game()
        self.modal = SaveLoadModal(self.save_manager, self.active_slot, load_only)

    def close_modal(self):
        from . import setup

        self.modal = None
        self.overwrite_dialog = None
        if self.paused:
            # Resume at the last simulated instant.
            self.paused_duration = pg.time.get_ticks() - self.current_time
            self.paused = False
            if setup.AUDIO_ENABLED:
                pg.mixer.unpause()
                pg.mixer.music.unpause()

    def capture(self, *, clean=False):
        frame = self.clean_frame_surface if clean else self.screen
        success, message, _ = self.screenshot_manager.capture(frame)
        self.overlay.notify(success, message)

    def request_save(self, slot_id):
        from .components.ui_overlay import OverwriteDialog

        slot = self.save_manager.slot_summary(slot_id, with_preview=False)
        if slot["status"] == "empty":
            self.save_to_slot(slot_id)
        else:
            self.pause_game()
            self.overwrite_dialog = OverwriteDialog(slot, self.state_name)

    def finish_overwrite(self, confirmed):
        slot_id = self.overwrite_dialog.slot_id
        self.overwrite_dialog = None
        if confirmed:
            self.save_to_slot(slot_id)
        if self.modal is None:
            self.close_modal()

    def save_to_slot(self, slot_id):
        success, message, _ = self.save_manager.save_slot(slot_id, self.state, self.clean_frame_surface)
        if success:
            self.active_slot = slot_id
        if self.modal is not None:
            self.modal.refresh()
        self.overlay.notify(success, message)

    def load_from_slot(self, slot_id):
        success, message, snapshot = self.save_manager.load_slot(slot_id)
        if success:
            target = snapshot.get("level_name", c.LEVEL1)
            if target not in self.state_dict:
                self.overlay.notify(False, "当前模式无法读取此关卡")
                return
            self.reset_cheats()
            self.ai_controller.reset_macro()
            self.close_modal()
            if self.state_name == c.MAIN_MENU:
                self.state.restore_from_slot(snapshot)
            elif target != self.state_name:
                self.state.persist[c.CURRENT_LEVEL] = target
                self.state.persist[c.RESTORE_SAVE_DATA] = snapshot
                self.state.next = target
                self.state.done = True
            else:
                self.state.import_state(snapshot)
                self.state.blit_everything(self.clean_frame_surface)
                self.restored_this_frame = True
            self.active_slot = slot_id
        self.overlay.notify(success, message)

    def run_modal_action(self, action):
        if action == "resume":
            self.close_modal()
        elif action == "capture":
            self.capture()
        elif action == "menu":
            self.close_modal()
            self.state.next = c.MAIN_MENU
            self.state.done = True
        elif action == "save":
            self.request_save(self.modal.slot_id if self.modal else self.active_slot)
        elif action == "load":
            self.load_from_slot(self.modal.slot_id if self.modal else self.active_slot)

    def draw_overlays(self):
        self.screen.blit(self.clean_frame_surface, (0, 0))
        modal_open = self.modal is not None or self.overwrite_dialog is not None
        help_open = not modal_open and self.is_gameplay_state() and self.overlay.show_hints
        if help_open:
            self.overlay.draw_hints(self.screen, menu=False)
        else:
            if not modal_open and self.state_name == c.MAIN_MENU:
                cursor_state = getattr(getattr(self.state, "cursor", None), "state", None)
                self.overlay.draw_hints(self.screen, menu=True, menu_selection=cursor_state)
            elif not modal_open and self.is_gameplay_state():
                self.overlay.draw_hints(self.screen, menu=False)
                ai_bottom = self.overlay.draw_ai_hud(self.screen, self.ai_controller)
                cheat_top = ai_bottom + 8 if ai_bottom else 76
                self.overlay.draw_cheat_panel(self.screen, self.cheats, self.show_cheat_panel, top_y=cheat_top)
        if self.modal is not None:
            self.modal.draw(self.screen, self.overlay)
        if self.overwrite_dialog is not None:
            self.overwrite_dialog.draw(self.screen, self.overlay)
        self.overlay.draw_toast(self.screen, above_menu_hints=self.state_name == c.MAIN_MENU and not modal_open)


    def toggle_show_fps(self, key):
        if key == pg.K_F5:
            self.show_fps = not self.show_fps
            if not self.show_fps:
                pg.display.set_caption(self.caption)


    def main(self):
        """Main loop for entire program"""
        while not self.done:
            self.update()
            pg.display.update()
            self.event_loop()
            self.clock.tick(self.fps)
            if self.show_fps:
                fps = self.clock.get_fps()
                with_fps = "{} - {:.2f} FPS".format(self.caption, fps)
                pg.display.set_caption(with_fps)


class _KeyOverrides:
    def __init__(self, keys):
        self.keys = keys

    def __getitem__(self, key):
        return self.keys.get(key, False)


class _State(object):
    def __init__(self):
        self.start_time = 0.0
        self.current_time = 0.0
        self.done = False
        self.quit = False
        self.next = None
        self.previous = None
        self.persist = {}

    def get_event(self, event):
        pass

    def startup(self, current_time, persistant):
        self.persist = persistant
        self.start_time = current_time

    def cleanup(self):
        self.done = False
        return self.persist

    def update(self, surface, keys, current_time):
        pass



def load_all_gfx(directory, colorkey=(255,0,255), accept=('.png', 'jpg', 'bmp')):
    graphics = {}
    for pic in os.listdir(directory):
        name, ext = os.path.splitext(pic)
        if ext.lower() in accept:
            img = pg.image.load(os.path.join(directory, pic))
            if img.get_alpha():
                img = img.convert_alpha()
            else:
                img = img.convert()
                img.set_colorkey(colorkey)
            graphics[name]=img
    return graphics


def load_all_music(directory, accept=('.wav', '.mp3', '.ogg', '.mdi')):
    songs = {}
    for song in os.listdir(directory):
        name,ext = os.path.splitext(song)
        if ext.lower() in accept:
            songs[name] = os.path.join(directory, song)
    return songs


def load_all_fonts(directory, accept=('.ttf')):
    return load_all_music(directory, accept)


class SilentSound:
    def play(self):
        pass

    def stop(self):
        pass


def load_all_sfx(directory, accept=('.wav','.mpe','.ogg','.mdi'), enabled=True):
    effects = {}
    for fx in os.listdir(directory):
        name, ext = os.path.splitext(fx)
        if ext.lower() in accept:
            effects[name] = pg.mixer.Sound(os.path.join(directory, fx)) if enabled else SilentSound()
    return effects











