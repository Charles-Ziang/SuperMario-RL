"""Summary shown once World 1-2's normal end sequence finishes."""

import pygame as pg

from .. import constants as c, tools
from ..components.ui_overlay import (
    LUIGI_GREEN,
    MARIO_GOLD,
    MARIO_RED,
    MUTED,
    NES_DIVIDER,
    UIOverlay,
    WHITE,
    draw_keycap,
    draw_nes_button,
    draw_panel,
)
from ..run_history import RunHistory


class Results(tools._State):
    ROLL_DURATION_MS = 850.0

    def __init__(self):
        super().__init__()
        self.next = c.MAIN_MENU
        self.overlay = UIOverlay()
        self.selected_action = 0  # 0: play again, 1: main menu
        self.score_settled = True
        self.displayed_score = 0

    def startup(self, current_time, persistant):
        super().startup(current_time, persistant)
        self.next = c.MAIN_MENU
        self.selected_action = 0
        target = int(self.persist.get(c.SCORE, 0))
        self.score_settled = target == 0
        self.displayed_score = 0 if target > 0 else target

    def _reset_for_replay(self):
        self.persist[c.COIN_TOTAL] = 0
        self.persist[c.SCORE] = 0
        self.persist[c.LIVES] = 3
        self.persist[c.CURRENT_TIME] = 0.0
        self.persist[c.LEVEL_STATE] = None
        self.persist[c.CAMERA_START_X] = 0
        self.persist[c.MARIO_DEAD] = False
        self.persist[c.CURRENT_LEVEL] = c.LEVEL1
        self.persist[c.AUTO_AI] = False
        self.persist[c.RUN_HISTORY] = RunHistory()

    def get_event(self, event):
        if event.type != pg.KEYDOWN or self.done:
            return
        if event.key == pg.K_ESCAPE:
            self.next = c.MAIN_MENU
            self.done = True
            return
        if event.key in (pg.K_LEFT, pg.K_RIGHT):
            self.selected_action = 1 - self.selected_action
            return
        if event.key in (pg.K_RETURN, pg.K_KP_ENTER, pg.K_SPACE):
            if not self.score_settled:
                # First press finishes roll-up without accidentally restarting
                self.displayed_score = int(self.persist.get(c.SCORE, 0))
                self.score_settled = True
                return
            if self.selected_action == 0:
                self._reset_for_replay()
                self.next = c.LOAD_SCREEN
            else:
                self.next = c.MAIN_MENU
            self.done = True

    def update(self, surface, keys, current_time):
        self.current_time = current_time
        target = int(self.persist.get(c.SCORE, 0))
        if not self.score_settled:
            elapsed = max(0.0, current_time - self.start_time)
            frac = min(1.0, elapsed / self.ROLL_DURATION_MS)
            self.displayed_score = int(round(target * frac))
            if frac >= 1.0:
                self.displayed_score = target
                self.score_settled = True

        if surface is None:
            return

        surface.fill((10, 12, 20))
        panel = pg.Rect(0, 0, 560, 392)
        panel.center = surface.get_rect().center
        draw_panel(surface, panel, body_alpha=242)
        overlay = self.overlay
        history = self.persist[c.RUN_HISTORY]

        # Centered prominent clear title + route
        title_font = overlay.hero_font if len(history.title) <= 4 else overlay.title_font
        tw = title_font.size(history.title)[0]
        overlay.label(surface, history.title, (panel.centerx - tw // 2, panel.y + 18), MARIO_GOLD, title_font, shadow=True)

        completed = "  →  ".join(c.WORLD_LABELS[level] for level in history.cleared_levels)
        route = completed + (" · 使用过跳关" if history.warped else "")
        rw = overlay.small_font.size(route)[0]
        overlay.label(surface, route, (panel.centerx - rw // 2, panel.y + 72), MUTED, overlay.small_font)
        pg.draw.line(surface, NES_DIVIDER, (panel.x + 28, panel.y + 98), (panel.right - 28, panel.y + 98), 1)

        # Hero Score centered
        score_lbl = "本局总分"
        slw = overlay.small_font.size(score_lbl)[0]
        overlay.label(surface, score_lbl, (panel.centerx - slw // 2, panel.y + 110), MUTED, overlay.small_font)
        score_str = f"{self.displayed_score:,}"
        scw = overlay.hero_font.size(score_str)[0]
        overlay.label(surface, score_str, (panel.centerx - scw // 2, panel.y + 132), WHITE, overlay.hero_font, shadow=True)

        # Compact inline Coins & Lives row
        coins_val = int(self.persist.get(c.COIN_TOTAL, 0))
        lives_val = int(self.persist.get(c.LIVES, 0))
        stat_y = panel.y + 196
        coin_box = pg.Rect(panel.centerx - 156, stat_y, 140, 34)
        life_box = pg.Rect(panel.centerx + 16, stat_y, 140, 34)
        for box, dot_col, lbl, val in (
            (coin_box, MARIO_GOLD, "金币", str(coins_val)),
            (life_box, MARIO_RED, "剩余生命", f"x{lives_val}"),
        ):
            pg.draw.rect(surface, (20, 24, 36), box)
            pg.draw.rect(surface, NES_DIVIDER, box, 1)
            pg.draw.rect(surface, dot_col, pg.Rect(box.x + 12, box.y + 13, 8, 8))
            overlay.label(surface, lbl, (box.x + 26, box.y + 7), MUTED, overlay.small_font)
            vw = overlay.font.size(val)[0]
            overlay.label(surface, val, (box.right - vw - 12, box.y + 5), WHITE, overlay.font, shadow=True)

        # Compact assist tags row
        assist_map = {True: "已使用", False: "未使用", None: "未记录"}
        tags = [
            (f"AI 托管: {assist_map[history.ai_used]}", LUIGI_GREEN if history.ai_used else NES_DIVIDER),
            (f"作弊: {assist_map[history.cheats_used]}", MARIO_GOLD if history.cheats_used else NES_DIVIDER),
        ]
        if history.warped:
            tags.append(("使用跳关", MARIO_RED))
        tag_widths = [overlay.small_font.size(t)[0] + 18 for t, _ in tags]
        total_tw = sum(tag_widths) + 10 * (len(tags) - 1)
        tx = panel.centerx - total_tw // 2
        ty = panel.y + 248
        for (txt, col), w in zip(tags, tag_widths):
            rect = pg.Rect(tx, ty, w, 24)
            pg.draw.rect(surface, (18, 21, 32), rect)
            pg.draw.rect(surface, col, rect, 1)
            overlay.label(surface, txt, (tx + 9, ty + 3), WHITE if col != NES_DIVIDER else MUTED, overlay.small_font)
            tx += w + 10

        # Action buttons: 再来一局 & 返回主菜单
        btn_y = panel.bottom - 94
        replay_btn = pg.Rect(panel.centerx - 156, btn_y, 144, 36)
        menu_btn = pg.Rect(panel.centerx + 12, btn_y, 144, 36)
        draw_nes_button(surface, replay_btn, "再来一局", overlay, selected=(self.selected_action == 0))
        draw_nes_button(surface, menu_btn, "返回主菜单", overlay, selected=(self.selected_action == 1))

        # Bottom keycap hint
        guides = (("←/→", "选择"), ("Enter", "跳过计分 / 确认"), ("Esc", "返回菜单"))
        gx = panel.x + 74
        for k_txt, desc in guides:
            gx += draw_keycap(surface, overlay, gx, panel.bottom - 34, k_txt, desc, height=18) + 16
