"""Summary shown once World 1-2's normal end sequence finishes."""

import pygame as pg

from .. import constants as c, tools
from ..components.ui_overlay import MARIO_GOLD, MUTED, NES_NAVY, UIOverlay, draw_panel


class Results(tools._State):
    def __init__(self):
        super().__init__()
        self.next = c.MAIN_MENU
        self.overlay = UIOverlay()

    def get_event(self, event):
        if event.type == pg.KEYDOWN and event.key in (pg.K_RETURN, pg.K_KP_ENTER, pg.K_ESCAPE):
            self.done = True

    def update(self, surface, keys, current_time):
        if surface is None:
            return
        surface.fill((10, 13, 24))
        panel = pg.Rect(0, 0, 560, 352)
        panel.center = surface.get_rect().center
        draw_panel(surface, panel)
        overlay = self.overlay
        history = self.persist[c.RUN_HISTORY]
        x, y = panel.x + 28, panel.y + 24
        overlay.label(surface, history.title, (x, y), MARIO_GOLD, overlay.title_font)
        completed = "  →  ".join(c.WORLD_LABELS[level] for level in history.cleared_levels)
        route = " · 使用过跳关" if history.warped else ""
        overlay.label(surface, completed + route, (x, y + 43), MUTED)

        for index, (label, value) in enumerate((
            ("总分", self.persist[c.SCORE]), ("金币", self.persist[c.COIN_TOTAL]),
            ("剩余生命", self.persist[c.LIVES]),
        )):
            tile = pg.Rect(x + index * 171, y + 91, 160, 71)
            pg.draw.rect(surface, (33, 41, 64), tile)
            overlay.label(surface, label, (tile.x + 13, tile.y + 8), MUTED, overlay.small_font)
            overlay.label(surface, str(value), (tile.x + 13, tile.y + 29),
                          MARIO_GOLD, overlay.title_font)

        assist = {True: "已使用", False: "未使用", None: "未记录"}
        overlay.label(surface, f"AI 托管  {assist[history.ai_used]}", (x, y + 186))
        overlay.label(surface, f"作弊功能  {assist[history.cheats_used]}", (x, y + 214))
        button = pg.Rect(x, panel.bottom - 60, 240, 33)
        pg.draw.rect(surface, MARIO_GOLD, button)
        overlay.label(surface, "Enter / Esc  返回主菜单", (button.x + 12, button.y + 5), NES_NAVY)
