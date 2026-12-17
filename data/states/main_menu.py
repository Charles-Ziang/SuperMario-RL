__author__ = 'justinarmstrong'

import pygame as pg
from .. import setup, tools
from .. import constants as c
from ..run_history import RunHistory
from .. components import info, mario


class Menu(tools._State):
    def __init__(self):
        """Initializes the state"""
        tools._State.__init__(self)
        persist = {c.COIN_TOTAL: 0,
                   c.SCORE: 0,
                   c.LIVES: 3,
                   c.TOP_SCORE: 0,
                   c.CURRENT_TIME: 0.0,
                   c.LEVEL_STATE: None,
                   c.CAMERA_START_X: 0,
                   c.MARIO_DEAD: False,
                   c.CURRENT_LEVEL: c.LEVEL1}
        self.startup(0.0, persist)

    def startup(self, current_time, persist):
        """Called every time the game's state becomes this one.  Initializes
        certain values"""
        self.next = c.LOAD_SCREEN
        self.load_requested = False
        self.persist = persist
        self.game_info = persist
        self.overhead_info = info.OverheadInfo(self.game_info, c.MAIN_MENU)

        self.sprite_sheet = setup.GFX['title_screen']
        self.setup_background()
        self.setup_mario()
        self.setup_cursor()


    def setup_cursor(self):
        """Creates the mushroom cursor to select 1 or 2 player game"""
        self.cursor = pg.sprite.Sprite()
        dest = (220, 332)
        self.cursor.image, self.cursor.rect = self.get_image(
            24, 160, 8, 8, dest, setup.GFX['item_objects'])
        self.cursor.state = c.PLAYER1


    def setup_mario(self):
        """Places Mario at the beginning of the level"""
        self.mario = mario.Mario()
        self.mario.rect.x = 110
        self.mario.rect.bottom = c.GROUND_HEIGHT


    def setup_background(self):
        """Setup the background image to blit (auto-uses custom title_cover.png if present)."""
        self.custom_cover = 'title_cover' in setup.GFX
        if self.custom_cover:
            self.background = pg.transform.smoothscale(
                setup.GFX['title_cover'], setup.SCREEN_RECT.size
            )
            self.background_rect = self.background.get_rect()
            self.viewport = setup.SCREEN.get_rect()
            self.image_dict = {}
            return

        self.background = setup.GFX['level_1']
        self.background_rect = self.background.get_rect()
        self.background = pg.transform.scale(self.background,
                                   (int(self.background_rect.width*c.BACKGROUND_MULTIPLER),
                                    int(self.background_rect.height*c.BACKGROUND_MULTIPLER)))
        self.viewport = setup.SCREEN.get_rect(bottom=setup.SCREEN_RECT.bottom)

        self.image_dict = {}
        self.image_dict['GAME_NAME_BOX'] = self.get_image(
            1, 60, 176, 88, (170, 100), setup.GFX['title_screen'])



    def get_image(self, x, y, width, height, dest, sprite_sheet):
        """Returns images and rects to blit onto the screen"""
        image = pg.Surface([width, height])
        rect = image.get_rect()

        image.blit(sprite_sheet, (0, 0), (x, y, width, height))
        if sprite_sheet == setup.GFX['title_screen']:
            image.set_colorkey((255, 0, 220))
            image = pg.transform.scale(image,
                                   (int(rect.width*c.SIZE_MULTIPLIER),
                                    int(rect.height*c.SIZE_MULTIPLIER)))
        else:
            image.set_colorkey(c.BLACK)
            image = pg.transform.scale(image,
                                   (int(rect.width*3),
                                    int(rect.height*3)))

        rect = image.get_rect()
        rect.x = dest[0]
        rect.y = dest[1]
        return (image, rect)


    def update(self, surface, keys, current_time):
        """Updates the state every refresh"""
        self.current_time = current_time
        self.game_info[c.CURRENT_TIME] = self.current_time
        self.overhead_info.update(self.game_info)
        if surface is None:
            return

        surface.blit(self.background, self.viewport, self.viewport)
        if not getattr(self, 'custom_cover', False):
            box_img, box_rect = self.image_dict['GAME_NAME_BOX']
            surface.blit(box_img, box_rect)
            self._draw_rl_badge(surface, box_rect)
            surface.blit(self.mario.image, self.mario.rect)
        surface.blit(self.cursor.image, self.cursor.rect)
        self.overhead_info.draw(surface)

    def _draw_rl_badge(self, surface, box_rect):
        if not hasattr(self, '_badge_font'):
            from ..components.ui_overlay import _retro_font
            self._badge_font = _retro_font(13)
        text = "RL EDITION"
        tw, th = self._badge_font.size(text)
        badge = pg.Rect(box_rect.right - tw - 20, box_rect.bottom - 10, tw + 14, th + 7)
        pg.draw.rect(surface, (8, 9, 14), badge.inflate(4, 4))
        pg.draw.rect(surface, (14, 16, 26), badge)
        pg.draw.rect(surface, (228, 232, 240), badge, 1)
        fg = self._badge_font.render(text, True, (248, 204, 72))
        surface.blit(fg, (badge.x + 7, badge.y + 3))


    def get_event(self, event):
        if event.type != pg.KEYDOWN or self.done:
            return
        options = (c.PLAYER1, c.AI_DEMO, c.PLAYER2, c.LEVEL2)
        ys = (332, 364, 396, 428)
        cur_idx = options.index(self.cursor.state) if self.cursor.state in options else 0
        if event.key == pg.K_DOWN:
            cur_idx = (cur_idx + 1) % len(options)
            self.cursor.state = options[cur_idx]
            self.cursor.rect.y = ys[cur_idx]
        elif event.key == pg.K_UP:
            cur_idx = (cur_idx - 1) % len(options)
            self.cursor.state = options[cur_idx]
            self.cursor.rect.y = ys[cur_idx]
        elif event.key == pg.K_2:
            self.reset_game_info()
            self.game_info[c.CURRENT_LEVEL] = c.LEVEL2
            self.next = c.LOAD_SCREEN
            self.done = True
        elif event.key in (pg.K_RETURN, pg.K_KP_ENTER, pg.K_a, pg.K_s):
            if self.cursor.state == c.PLAYER1:
                self.reset_game_info()
                self.game_info[c.CURRENT_LEVEL] = c.LEVEL1
                self.next = c.LOAD_SCREEN
                self.done = True
            elif self.cursor.state == c.AI_DEMO:
                self.reset_game_info()
                self.game_info[c.CURRENT_LEVEL] = c.LEVEL1
                self.game_info[c.AUTO_AI] = True
                self.next = c.LOAD_SCREEN
                self.done = True
            elif self.cursor.state == c.LEVEL2:
                self.reset_game_info()
                self.game_info[c.CURRENT_LEVEL] = c.LEVEL2
                self.next = c.LOAD_SCREEN
                self.done = True
            else:
                self.load_requested = True

    def restore_from_slot(self, snapshot):
        target_level = snapshot.get("level_name", c.LEVEL1)
        self.persist[c.CURRENT_LEVEL] = target_level
        self.persist[c.RESTORE_SAVE_DATA] = snapshot
        self.next = target_level
        self.done = True


    def reset_game_info(self):
        """Resets the game info in case of a Game Over and restart"""
        self.game_info[c.COIN_TOTAL] = 0
        self.game_info[c.SCORE] = 0
        self.game_info[c.LIVES] = 3
        self.game_info[c.CURRENT_TIME] = 0.0
        self.game_info[c.LEVEL_STATE] = None
        self.game_info[c.CAMERA_START_X] = 0
        self.game_info[c.AUTO_AI] = False
        self.game_info[c.RUN_HISTORY] = RunHistory()

        self.persist = self.game_info
















