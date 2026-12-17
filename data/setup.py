__author__ = 'justinarmstrong'

"""
This module initializes the display and creates dictionaries of resources.
"""

import os
import pygame as pg
from . import tools
from .import constants as c

ORIGINAL_CAPTION = c.ORIGINAL_CAPTION


os.environ['SDL_VIDEO_CENTERED'] = '1'
os.environ.setdefault('SDL_IME_SHOW_UI', '0')
pg.init()
pg.event.set_allowed([pg.KEYDOWN, pg.KEYUP, pg.QUIT])
pg.display.set_caption(c.ORIGINAL_CAPTION)
SCREEN = pg.display.set_mode(c.SCREEN_SIZE)
pg.key.stop_text_input()
SCREEN_RECT = SCREEN.get_rect()

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SAVES_DIR = os.path.join(PROJECT_ROOT, "saves")
SCREENSHOTS_DIR = os.path.join(PROJECT_ROOT, "screenshots")
RESOURCES = os.path.join(PROJECT_ROOT, "resources")
AUDIO_ENABLED = bool(pg.mixer.get_init()) and os.environ.get("SDL_AUDIODRIVER") != "dummy"

FONTS = tools.load_all_fonts(os.path.join(RESOURCES, "fonts"))
MUSIC = tools.load_all_music(os.path.join(RESOURCES, "music"))
GFX = tools.load_all_gfx(os.path.join(RESOURCES, "graphics"))
SFX = tools.load_all_sfx(os.path.join(RESOURCES, "sound"), enabled=AUDIO_ENABLED)


